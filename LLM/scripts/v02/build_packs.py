#!/usr/bin/env python3
"""Delphyn v0.2: build the knowledge packs (docs/v0.2/RAG.md §4) from the license-checked downloads.

Only sources that fetch_sources.py recorded as "ok" are read. Each pack is one SQLite file,
data/v02/packs/<pack>.db:
  passages(id, source, title, text, url, license, attribution)    one retrievable passage each
  passages_fts                                                    FTS5 (BM25) index of title + text
  sources(id, title, license, attribution, url, commit_or_edition, checked, evidence, passages)
  meta(key, value)                                                pack name, build date, counts
The license texts that travel with the data (GPL, CC BY-SA, GFDL ...) are copied to
data/v02/packs/licenses/<source>/. Vectors are added later by the embedding step.

Usage: envs/train/bin/python scripts/v02/build_packs.py [--only id,id]
"""
import argparse
import hashlib
import html
import json
import re
import shutil
import sqlite3
import sys
import time
from pathlib import Path

from tqdm import tqdm

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import sources  # noqa: E402
import debianize  # noqa: E402  (project policy: terms never shipped)

RAW = ROOT / "data/v02/raw"
OUT = ROOT / "data/v02/packs"
STATUS = ROOT / "data/v02/sources_status.json"
MAX, MIN = 1600, 300  # characters per passage (~250-400 tokens); smaller pieces merge with the next


def log(msg):
    tqdm.write(f"[packs {time.strftime('%H:%M:%S')}] {msg}")


# --- splitting ----------------------------------------------------------------------------------------------
def pieces(text, max_len=MAX):
    """Paragraph-aligned pieces of at most ~max_len characters; a fenced code block is never split."""
    blocks, cur, fence = [], [], False
    for line in text.split("\n"):
        if line.lstrip().startswith(("```", "~~~")):
            fence = not fence
        cur.append(line)
        if not fence and not line.strip():
            blocks.append("\n".join(cur).strip())
            cur = []
    if cur:
        blocks.append("\n".join(cur).strip())
    out, buf = [], ""
    for b in (b for b in blocks if b):
        if buf and len(buf) + len(b) + 2 > max_len:
            out.append(buf)
            buf = ""
        while len(b) > max_len * 2 and "```" not in b:  # one huge paragraph: cut at line ends
            cut = b.rfind("\n", 0, max_len)
            cut = cut if cut > max_len // 3 else max_len
            out.append((buf + "\n\n" + b[:cut]).strip() if buf else b[:cut])
            buf, b = "", b[cut:].strip()
        buf = f"{buf}\n\n{b}" if buf else b
    if buf:
        out.append(buf)
    merged = []
    for p in out:  # too-small pieces join the previous one
        if merged and len(p) < MIN and len(merged[-1]) + len(p) < max_len * 1.3:
            merged[-1] += "\n\n" + p
        else:
            merged.append(p)
    return merged


def by_headings(text, rx):
    """[(heading path, body)] split where rx matches a heading line (group 1: level marks, group 2: title)."""
    secs, path, body = [], [], []
    for line in text.split("\n"):
        m = rx.match(line)
        if m:
            if "\n".join(body).strip():
                secs.append((" > ".join(t for _, t in path), "\n".join(body)))
            level, title = len(m.group(1)), m.group(2).strip()
            while path and path[-1][0] >= level:
                path.pop()
            path.append((level, title))
            body = [line]
        else:
            body.append(line)
    if "\n".join(body).strip():
        secs.append((" > ".join(t for _, t in path), "\n".join(body)))
    return secs


MD_H = re.compile(r"^(#{1,4})\s+(.+?)\s*#*\s*$")
ADOC_H = re.compile(r"^(={1,4})\s+(.+)$")


def front_title(text):
    m = re.match(r"---\n(.*?)\n---\n", text, re.S)
    t = re.search(r"^title:\s*['\"]?(.+?)['\"]?\s*$", m.group(1), re.M) if m else None
    return (t.group(1) if t else None), (text[m.end():] if m else text)


def clean_md(text):
    text = re.sub(r"\{\{\s*\w+\(\s*['\"]([^'\"]+)['\"][^}]*\)\s*\}\}", r"\1", text)  # MDN macros: keep the name
    text = re.sub(r"\{\{[^}]*\}\}", "", text)
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    text = re.sub(r"^\s*(import|export) .*$", "", text, flags=re.M)  # MDX
    text = re.sub(r"^\s*</?[A-Z][A-Za-z]*[^>]*>\s*$", "", text, flags=re.M)  # MDX components on their own line
    return text


def clean_rst(text):
    text = re.sub(r"^\.\. (?:_[^:]+|index|toctree|contents|redirect-from|highlight|currentmodule|module|"
                  r"sectionauthor|moduleauthor|testsetup|testcleanup|only|meta)::?.*?(?=\n\S|\Z)", "", text,
                  flags=re.S | re.M)
    text = re.sub(r":(?:\w+:)?\w+:`~?([^`<]+?)(?:\s*<[^>]+>)?`", r"\1", text)  # :func:`x` -> x
    text = re.sub(r"^(\s*)\.\. (?:method|function|class|attribute|data|exception|decorator|classmethod|"
                  r"staticmethod|coroutinemethod|coroutinefunction|envvar|option|describe|cmdoption)::\s*(.+)$",
                  r"\1\2", text, flags=re.M)
    text = re.sub(r"^(\s*)\.\. (versionadded|versionchanged|deprecated)::\s*(\S+)",
                  lambda m: f"{m.group(1)}({ {'versionadded': 'New', 'versionchanged': 'Changed', 'deprecated': 'Deprecated'}[m.group(2)]} in {m.group(3)})",
                  text, flags=re.M)
    text = re.sub(r"^(\s*)\.\. (note|warning|seealso|tip|important|caution)::", lambda m: f"{m.group(1)}{m.group(2).title()}:",
                  text, flags=re.M)
    text = re.sub(r"^(\s*)\.\. code-block::.*$|^(\s*)\.\. (?:literalinclude|image|figure)::.*$", "", text, flags=re.M)
    return text


def rst_sections(text):
    """rst: a title line followed by an underline of one punctuation character."""
    lines, secs, title, body, levels = text.split("\n"), [], "", [], []
    i = 0
    while i < len(lines):
        ln = lines[i]
        nx = lines[i + 1] if i + 1 < len(lines) else ""
        if (ln.strip() and nx and len(set(nx.strip())) == 1 and nx.strip()[0] in "=-~^*+#\"'`."
                and len(nx.strip()) >= max(3, len(ln.strip()) - 2) and not ln.startswith(" ")):
            if "\n".join(body).strip():
                secs.append((title, "\n".join(body)))
            ch = nx.strip()[0]
            if ch not in levels:
                levels.append(ch)
            title, body = ln.strip(), [ln.strip()]
            i += 2
            continue
        body.append(ln)
        i += 1
    if "\n".join(body).strip():
        secs.append((title, "\n".join(body)))
    return secs


def text_sections(text):
    """Plain-text manuals and RFCs: numbered headings at column 0 ("3.2 Title", optionally underlined)."""
    text = re.sub(r"\n[^\n]*\[Page \d+\]\n\f?\n?(RFC \d+[^\n]*\n)?", "\n", text)  # RFC page breaks
    text = text.replace("\f", "")
    lines, secs, title, body = text.split("\n"), [], "", []
    for i, ln in enumerate(lines):
        nx = lines[i + 1] if i + 1 < len(lines) else ""
        numbered = re.match(r"^(?:Appendix [A-Z]|[0-9A-Z]{1,2}(?:\.\d+)*\.?)\s+\S.{2,80}$", ln)
        underlined = nx.strip() and set(nx.strip()) <= set("=*-.") and len(nx.strip()) >= 3
        if numbered and (underlined or not ln.startswith(" ")) and not re.search(r"\.{4,}\s*\d+$", ln):
            if "\n".join(body).strip():
                secs.append((title, "\n".join(body)))
            title, body = ln.strip(), [ln]
        elif not (underlined is True and set(ln.strip()) <= set("=*-.") and ln.strip()):
            body.append(ln)
    if "\n".join(body).strip():
        secs.append((title, "\n".join(body)))
    return secs


def strip_xml(x):
    x = re.sub(r"<(programlisting|screen|computeroutput)[^>]*>(.*?)</\1>",
               lambda m: "\n```\n" + m.group(2) + "\n```\n", x, flags=re.S)
    x = re.sub(r"</?(para|title|listitem|row|entry|section|chapter|term|simpara)[^>]*>", "\n", x)
    x = re.sub(r"<[^>]+>", "", x)
    return html.unescape(re.sub(r"\n\s*\n\s*\n+", "\n\n", x)).strip()


# --- per-source readers: yield (title, text, relative path or url) -------------------------------------------
def files(d, exts, skip=("_copyright",)):
    for f in sorted(d.rglob("*")):
        rel = f.relative_to(d)
        if f.is_file() and (exts is None or f.suffix.lower() in exts or ("" in exts and not f.suffix)) \
                and not any(p in skip or p.startswith(".") for p in rel.parts[:-1]) and f.stat().st_size < 2_000_000:
            yield f, str(rel)


def read_docs(s, d):
    """Markdown / rst / asciidoc / text / html docs trees."""
    for f, rel in files(d, s["exts"] or sources.MD):
        if f.name.upper().startswith(("LICENSE", "COPYING", "CONTRIBUTING", "CODE_OF_CONDUCT", "SECURITY")):
            continue
        text = f.read_text(errors="replace")
        ext = f.suffix.lower()
        doc = f.stem.replace("_", " ").replace("-", " ")
        if ext in (".md", ".mdx", ""):
            t, text = front_title(text)
            doc = t or doc
            secs = by_headings(clean_md(text), MD_H)
        elif ext == ".rst":
            secs = rst_sections(clean_rst(text))
        elif ext in (".adoc", ".asciidoc"):
            secs = by_headings(re.sub(r"^(\[\[|ifdef|endif|include::|:\w+:).*$", "", text, flags=re.M), ADOC_H)
        elif ext == ".html":
            body = re.sub(r"<(script|style)[^>]*>.*?</\1>", "", text, flags=re.S | re.I)
            body = re.sub(r"<h([1-4])[^>]*>(.*?)</h\1>", lambda m: "\n" + "#" * int(m.group(1)) + " " +
                          re.sub(r"<[^>]+>", "", m.group(2)) + "\n", body, flags=re.S | re.I)
            body = re.sub(r"<pre[^>]*>(.*?)</pre>", lambda m: "\n```\n" + m.group(1) + "\n```\n", body, flags=re.S | re.I)
            body = html.unescape(re.sub(r"<[^>]+>", "", body))
            secs = by_headings(body, MD_H)
        elif ext in (".xml", ".rawxml"):
            secs = [(html.unescape(re.sub(r"<[^>]+>", "", t)).strip(), strip_xml(b)) for t, b in
                    re.findall(r"<title>(.*?)</title>(.*?)(?=<title>|\Z)", text, flags=re.S)]
        else:
            secs = text_sections(text)
        for head, body in secs:
            if len(body.strip()) < 80:
                continue
            title = doc if not head or head.lower() == doc.lower() else f"{doc} > {head}"
            yield title, body.strip(), rel


def read_tldr(s, d):
    for f, rel in files(d, {".md"}):
        yield f"tldr: {f.stem}", f.read_text(errors="replace").strip(), rel


def read_man(s, d):
    pk = {}
    for line in (d / "_pages.tsv").read_text().splitlines():
        page, pkg, _ = line.split("\t")
        pk[page] = pkg
    for f in sorted(d.glob("*.txt")):
        if f.name.startswith("_") or "." not in f.stem:  # the dump's own lists (_pages.tsv, _skipped_packages.txt)
            continue
        name, sec = f.stem.rsplit(".", 1)
        text = f.read_text(errors="replace")
        if len(text) < 200:
            continue
        pkg = pk.get(f.stem, "")
        for part in re.split(r"\n(?=[A-Z][A-Z0-9 /-]{2,}\n)", text):
            head = part.strip().splitlines()[0].strip() if part.strip() else ""
            yield (f"man {name}({sec}): {head.title()}", part.strip(),
                   f"https://manpages.debian.org/trixie/{pkg}/{name}.{sec}.en.html", f"code" if sec in "23" else None,
                   f"Debian package {pkg}; license in licenses/{s['id']}/{pkg}")


def read_textfiles(s, d):
    """GNU manuals, glibc, RFCs: numbered sections."""
    urls = {re.sub(r"[^A-Za-z0-9._-]", "_", u.split("/")[-1]).removesuffix(".gz"): u for u in s["url"]}
    for f in sorted(d.iterdir()):
        text = f.read_text(errors="replace")
        doc = f.stem.upper() if f.stem.startswith("rfc") else {"bash": "Bash manual", "coreutils": "GNU coreutils",
                                                             "find": "GNU findutils", "sed": "GNU sed",
                                                             "libc": "GNU C Library"}.get(f.stem, f.stem)
        for head, body in text_sections(text):
            if len(body.strip()) >= 80:
                yield (f"{doc} > {head}" if head else doc), body.strip(), urls.get(f.name, f.name)


def read_cfr(s, d):
    for f in sorted(d.iterdir()):
        x = f.read_text(errors="replace")
        part = f.name.rsplit("-", 1)[-1]
        for m in re.finditer(r'<DIV8 N="([^"]+)" TYPE="SECTION"[^>]*>(.*?)</DIV8>', x, flags=re.S):
            sec, body = m.group(1), m.group(2)
            head = re.search(r"<HEAD>(.*?)</HEAD>", body, flags=re.S)
            title = html.unescape(re.sub(r"<[^>]+>", "", head.group(1))).strip() if head else f"§ {sec}"
            paras = [html.unescape(re.sub(r"<[^>]+>", "", p)).strip() for p in re.findall(r"<P>(.*?)</P>", body, flags=re.S)]
            text = f"47 CFR {title}\n\n" + "\n\n".join(p for p in paras if p)
            yield f"47 CFR {title}", text, f"https://www.ecfr.gov/current/title-47/part-{part}/section-{sec}"


def read_ham(s, d):
    for q in json.loads((d / "pools.json").read_text()):
        opts = "\n".join(f"{k}. {v}" for k, v in q["options"].items())
        fig = f"\n(Refers to exam figure {q['figure']}, a diagram not included here.)" if q.get("figure") else ""
        text = (f"{q['id']} ({q['pool']} pool, {q['element']}; {q['subelement']}: {q['subelement_title']}; "
                f"{q['group']}: {q['group_title']})\n{q['question']}\n{opts}\n"
                f"Correct answer: {q['answer']}. {q['answer_text']}"
                + (f"\nRule reference: 47 CFR {q['ref']}" if q.get("ref") else "") + fig)
        yield f"Ham exam question {q['id']}", text, "https://ncvec.org/index.php/amateur-question-pools"


def read_attack(s, d):
    objs = json.loads((d / "enterprise-attack.json").read_text())["objects"]
    kinds = {"attack-pattern": "Technique", "malware": "Malware", "tool": "Tool", "intrusion-set": "Group",
             "course-of-action": "Mitigation", "campaign": "Campaign"}
    for o in objs:
        if o.get("type") not in kinds or o.get("revoked") or o.get("x_mitre_deprecated"):
            continue
        ref = next((r for r in o.get("external_references", []) if r.get("source_name") == "mitre-attack"), {})
        desc = re.sub(r"\(Citation:[^)]*\)", "", o.get("description", "")).strip()
        extra = []
        if o.get("kill_chain_phases"):
            extra.append("Tactics: " + ", ".join(p["phase_name"] for p in o["kill_chain_phases"]))
        if o.get("x_mitre_platforms"):
            extra.append("Platforms: " + ", ".join(o["x_mitre_platforms"]))
        if o.get("aliases"):
            extra.append("Aliases: " + ", ".join(o["aliases"]))
        title = f"ATT&CK {kinds[o['type']]} {ref.get('external_id', '')}: {o.get('name', '')}"
        yield title, f"{title}\n\n{desc}\n\n" + "\n".join(extra), ref.get("url", "https://attack.mitre.org/")


def read_kev(s, d):
    for v in json.loads((d / "known_exploited_vulnerabilities.json").read_text())["vulnerabilities"]:
        text = (f"{v['cveID']}: {v['vendorProject']} {v['product']}: {v['vulnerabilityName']}\n"
                f"Added to CISA KEV: {v['dateAdded']}. {v['shortDescription']}\n"
                f"Required action: {v['requiredAction']} (due {v['dueDate']}). "
                f"Known ransomware use: {v.get('knownRansomwareCampaignUse', 'Unknown')}.")
        yield f"CISA KEV {v['cveID']}", text, f"https://nvd.nist.gov/vuln/detail/{v['cveID']}"


def read_sigma(s, d):
    for f, rel in files(d, {".yml"}):
        y = f.read_text(errors="replace")
        t = re.search(r"^title:\s*(.+)$", y, re.M)
        yield f"Sigma rule: {t.group(1).strip() if t else f.stem}", "```yaml\n" + y.strip() + "\n```", rel


def read_gtfobins(s, d):
    for f, rel in files(d, {".md", ""}):
        yield f"GTFOBins: {f.stem}", f.read_text(errors="replace").strip(), f"https://gtfobins.github.io/gtfobins/{f.stem}/"


def read_wikipedia(s, d):
    """A Wikipedia article page: the article body only (no menus, footnote markers, references or navboxes)."""
    for f in sorted(x for x in d.iterdir() if x.is_file()):
        text = f.read_text(errors="replace")
        m = re.search(r'<div id="mw-content-text".*?(?=<div class="printfooter"|<div id="catlinks")', text, re.S)
        body = m.group(0) if m else text
        body = re.sub(r"<(script|style|sup|table)[^>]*>.*?</\1>", "", body, flags=re.S | re.I)  # footnotes, infobox
        body = re.sub(r'<div[^>]*class="[^"]*(reflist|navbox|mw-references|hatnote|refbegin|shortdescription|mbox|ambox)[^"]*".*?</div>', "",
                      body, flags=re.S | re.I)
        body = re.sub(r'<span class="mw-editsection">.*?</span></span>', "", body, flags=re.S)
        body = re.sub(r"<h([2-4])[^>]*>(.*?)</h\1>", lambda m: "\n" + "#" * int(m.group(1)) + " " +
                      re.sub(r"<[^>]+>", "", m.group(2)).strip() + "\n", body, flags=re.S | re.I)
        body = re.sub(r"<li[^>]*>", "\n- ", body)
        body = html.unescape(re.sub(r"<[^>]+>", "", body))
        body = re.sub(r"\n## (References|External links|See also|Further reading|Notes)\n.*", "\n", body, flags=re.S)
        body = re.sub(r"(?m)^[\s-]*\(Learn how and when to remove th\w+ message\)\s*$", "", body)
        body = re.sub(r"(?m)^[ \t]*(-[ \t]*)+$", "", body)  # empty list items left by removed boxes
        body = re.sub(r"\n{3,}", "\n\n", body)
        doc = "Simplified Technical English (Wikipedia)" if "Simplified_Technical" in s["url"][0] else s["title"]
        for head, b in by_headings(body, MD_H):
            if len(b.strip()) >= 80:
                yield (doc if not head else f"{doc} > {head}"), b.strip(), s["url"][0]


READERS = {"tldr": read_tldr, "man-debian": read_man, "man-debian-sec": read_man, "gnu-manuals": read_textfiles, "glibc-manual": read_textfiles,
           "rfcs": read_textfiles, "cfr47": read_cfr, "ham-pools": read_ham, "wikipedia-ste": read_wikipedia, "attack": read_attack,
           "cisa-kev": read_kev, "sigma": read_sigma, "gtfobins": read_gtfobins}


def page_url(s, st, rel):
    if rel.startswith("http"):
        return rel
    u, c = s["url"], st.get("commit", "HEAD")
    if u.startswith("https://github.com/"):
        return f"{u}/blob/{c}/{rel}"
    if "gitlab.com" in u or "salsa.debian.org" in u:
        return f"{u.removesuffix('.git')}/-/blob/{c}/{rel}"
    if "googlesource.com" in u:
        return f"{u}/+/{c}/{rel}"
    return u if isinstance(u, str) else u[0]


SCHEMA = """
CREATE TABLE IF NOT EXISTS passages(id INTEGER PRIMARY KEY, source TEXT, title TEXT, text TEXT, url TEXT,
                                    license TEXT, attribution TEXT);
CREATE VIRTUAL TABLE IF NOT EXISTS passages_fts USING fts5(title, text, content='passages', content_rowid='id',
                                                           tokenize='porter unicode61');
CREATE TABLE IF NOT EXISTS sources(id TEXT PRIMARY KEY, title TEXT, license TEXT, attribution TEXT, url TEXT,
                                   version TEXT, checked TEXT, evidence TEXT, passages INTEGER);
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
"""


def copy_licenses(s, st, d):
    dst = OUT / "licenses" / s["id"]
    shutil.rmtree(dst, ignore_errors=True)
    dst.mkdir(parents=True)
    if s["fetch"] == "man":
        shutil.copytree(d / "_copyright", dst, dirs_exist_ok=True)
        return
    ev = (st.get("evidence") or "").split(":", 1)[0]
    for f in [d / ev] + sorted(d.glob("LICENSE*")) + sorted(d.glob("COPYING*")) + sorted(d.glob("license*")):
        if f.is_file():
            shutil.copy2(f, dst / f.name)
    (dst / "SOURCE.txt").write_text(f"{s['title']}\nSource: {s['url'] if isinstance(s['url'], str) else ', '.join(s['url'])}\n"
                                    f"License: {s['license']}\nAttribution: {s['attribution']}\n"
                                    f"Version: {st.get('commit') or st.get('edition') or st.get('debian') or st['checked']}\n"
                                    f"License checked: {st['checked']}; evidence: {st.get('evidence', '')}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    status = json.loads(STATUS.read_text())
    todo = [s for s in sources.S if status.get(s["id"], {}).get("status") == "ok"
            and (not a.only or s["id"] in a.only.split(","))]
    skipped = [s["id"] for s in sources.S if status.get(s["id"], {}).get("status") != "ok"]
    if skipped:
        log(f"not packed (license not proven or download failed): {', '.join(skipped)}")
    OUT.mkdir(parents=True, exist_ok=True)
    dbs = {}

    def db(pack):
        if pack not in dbs:
            c = sqlite3.connect(OUT / f"{pack}.db")
            c.executescript(SCHEMA)
            dbs[pack] = c
        return dbs[pack]

    for s in tqdm(todo, desc="packs", unit="src", dynamic_ncols=True):
        st, d, t0 = status[s["id"]], RAW / s["id"], time.time()
        for c in {s["pack"], "code"} if s["fetch"] == "man" else {s["pack"]}:  # rebuild this source's rows
            con = db(c)
            ids = [r[0] for r in con.execute("SELECT id FROM passages WHERE source=?", (s["id"],))]
            for i in ids:
                con.execute("INSERT INTO passages_fts(passages_fts, rowid, title, text) SELECT 'delete', id, title, text "
                            "FROM passages WHERE id=?", (i,))
            con.execute("DELETE FROM passages WHERE source=?", (s["id"],))
        reader = READERS.get(s["id"], read_docs)
        n, seen, blocked, per_pack = 0, set(), 0, {}
        for item in reader(s, d):
            title, text, rel = item[:3]
            pack = (item[3] if len(item) > 3 and item[3] else s["pack"])
            lic = item[4] if len(item) > 4 else s["license"]
            if debianize.blocked(title) or debianize.blocked(text):
                blocked += 1
                continue
            url = page_url(s, st, rel)
            parts = pieces(text) if s["id"] not in ("sigma", "ham-pools", "cisa-kev") else [text]
            for i, part in enumerate(parts):
                h = hashlib.sha1(part.encode()).hexdigest()
                if h in seen:
                    continue
                seen.add(h)
                tt = title if i == 0 else f"{title} (part {i + 1})"
                cur = db(pack).execute("INSERT INTO passages(source, title, text, url, license, attribution) "
                                       "VALUES (?,?,?,?,?,?)", (s["id"], tt, part, url, lic, s["attribution"]))
                db(pack).execute("INSERT INTO passages_fts(rowid, title, text) VALUES (?,?,?)", (cur.lastrowid, tt, part))
                n += 1
                per_pack[pack] = per_pack.get(pack, 0) + 1
        for pack, k in per_pack.items():
            db(pack).execute("INSERT OR REPLACE INTO sources VALUES (?,?,?,?,?,?,?,?,?)",
                             (s["id"], s["title"], s["license"], s["attribution"],
                              s["url"] if isinstance(s["url"], str) else " ".join(s["url"]),
                              st.get("commit") or st.get("edition") or st.get("debian") or "", st["checked"],
                              st.get("evidence", ""), k))
            db(pack).commit()
        copy_licenses(s, st, d)
        log(f"{s['id']} -> {', '.join(f'{p}: {k}' for p, k in per_pack.items()) or 'nothing'} passages in "
            f"{time.time() - t0:.0f}s" + (f" ({blocked} blocked by policy)" if blocked else ""))
    for pack, con in dbs.items():
        cnt = con.execute("SELECT count(*), sum(length(text)) FROM passages").fetchone()
        for k, v in (("pack", pack), ("built", time.strftime("%Y-%m-%d")), ("passages", cnt[0]), ("chars", cnt[1])):
            con.execute("INSERT OR REPLACE INTO meta VALUES (?,?)", (k, str(v)))
        con.execute("INSERT INTO passages_fts(passages_fts) VALUES ('optimize')")
        con.commit()
        con.execute("VACUUM")
        con.close()
        log(f"pack {pack}: {cnt[0]} passages, {(OUT / f'{pack}.db').stat().st_size / 1e6:.0f} MB")
    print("done packs", flush=True)


if __name__ == "__main__":
    main()
