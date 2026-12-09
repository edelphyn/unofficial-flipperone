#!/usr/bin/env python3
"""Build the on-device knowledge base (tools/knowledge.py) from reference sources.

Sources (all redistributable for a non-commercial release):
  tldr  tldr-pages common+linux (CC BY 4.0)                      data/ref/tldr
  man   man pages (sections 1 and 8) of the Debian 13 lab image  rendered in flab-deb (stock
        Flipper OS packages + the security tools users install from Debian)
  fz    Flipper Zero CLI reference extracted from the firmware   data/ref/flipper_zero_cli.md
  nvd   NVD CVE records (US Government, public domain)           downloaded yearly JSON 2.0 feeds

Usage:
  envs/train/bin/python scripts/build_knowledge.py --out data/knowledge/knowledge.db --sources tldr,man,fz,nvd
Rebuilding a source replaces only that source's rows.
"""
import sys as _sys
_sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
import debianize  # noqa: E402
import argparse
import gzip
import html
import json
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import knowledge  # noqa: E402

CHUNK = 1500  # characters per stored passage


def chunks(text, size=CHUNK):
    """Split on blank lines into passages of at most ~size characters."""
    out, cur = [], ""
    for para in re.split(r"\n\s*\n", text):
        para = para.strip()
        if not para:
            continue
        if cur and len(cur) + len(para) > size:
            out.append(cur)
            cur = ""
        while len(para) > size:
            out.append(para[:size])
            para = para[size:]
        cur = f"{cur}\n\n{para}" if cur else para
    if cur:
        out.append(cur)
    return out


def src_tldr():
    for d in ("common", "linux"):
        for f in sorted((ROOT / "data/ref/tldr/pages" / d).glob("*.md")):
            yield f"tldr: {f.stem}", f.read_text(), f.stem


def src_fz():
    text = (ROOT / "data/ref/flipper_zero_cli.md").read_text()
    for sec in re.split(r"\n(?=## )", text):
        title = sec.splitlines()[0].lstrip("# ").strip()
        cmds = " ".join(re.findall(r"Commands: (.*)", sec))
        yield f"Flipper Zero CLI: {title}", sec, f"flipper zero cli {cmds}"


MAN_DUMP = r'''
set -e; out=/tmp/man_dump; rm -rf "$out"; mkdir -p "$out"
man -k . 2>/dev/null | sed -nE 's/^([^ ,]+)[^(]*\((1|8)\).*/\1 \2/p' | sort -u | while read -r name sec; do
  MANWIDTH=100 man -P cat "$sec" "$name" 2>/dev/null | col -bx > "$out/$name.$sec.txt" || true
done; ls "$out" | wc -l
'''


def src_man():
    # the container stops when the machine reboots and exec then fails (every build 2026-12-08 lost all sources)
    subprocess.run(["podman", "start", "flab-deb"], capture_output=True, check=True)
    n = subprocess.run(["podman", "exec", "flab-deb", "bash", "-c", MAN_DUMP],
                       capture_output=True, text=True, check=True).stdout.strip()
    dump = ROOT / "lab/captures/man_dump"
    shutil.rmtree(dump, ignore_errors=True)
    subprocess.run(["podman", "cp", "flab-deb:/tmp/man_dump", str(dump)], check=True)
    print(f"  rendered {n} man pages in flab-deb", flush=True)
    for f in sorted(dump.glob("*.txt")):
        name, sec = f.stem.rsplit(".", 1)
        text = f.read_text(errors="replace")
        if len(text) < 200:
            continue
        # One passage group per top-level man section (NAME, SYNOPSIS, OPTIONS, ...).
        parts = re.split(r"\n(?=[A-Z][A-Z /-]{2,}\n)", text)
        for part in parts:
            head = part.strip().splitlines()[0].strip() if part.strip() else ""
            yield f"man {name}({sec}): {head.title()}", part, name


def nvd_record(item):
    cve = item.get("cve", item)
    cid = cve["id"]
    desc = next((d["value"] for d in cve.get("descriptions", []) if d.get("lang") == "en"), "")
    if not desc or cve.get("vulnStatus") == "Rejected":
        return None
    metrics, sev = cve.get("metrics", {}), ""
    for key in ("cvssMetricV40", "cvssMetricV31", "cvssMetricV30", "cvssMetricV2"):
        if metrics.get(key):
            d = metrics[key][0]["cvssData"]
            sev = f"CVSS {d.get('version')} {d.get('baseScore')} {d.get('baseSeverity', metrics[key][0].get('baseSeverity', ''))}".strip()
            break
    cwes = sorted({w["value"] for p in cve.get("weaknesses", []) for w in p.get("description", [])
                   if w.get("value", "").startswith("CWE-")})
    products = sorted({":".join(m["criteria"].split(":")[3:5]) for c in cve.get("configurations", [])
                       for n in c.get("nodes", []) for m in n.get("cpeMatch", []) if m.get("vulnerable")})[:8]
    refs = [r["url"] for r in cve.get("references", [])][:4]
    text = (f"{cid} (published {cve.get('published', '')[:10]}). {sev}\n{desc}\n"
            + (f"Weakness: {', '.join(cwes)}\n" if cwes else "")
            + (f"Affected: {', '.join(products)}\n" if products else "")
            + (f"References: {' '.join(refs)}" if refs else ""))
    title = f"{cid}" + (f" ({products[0].replace(':', ' ')})" if products else "")
    return title, text, " ".join([cid] + cwes + [p.replace(":", " ") for p in products])


def src_nvd(first_year=2002):
    cache = ROOT / "data/raw/nvd"
    cache.mkdir(parents=True, exist_ok=True)
    for year in range(first_year, time.localtime().tm_year + 1):
        f = cache / f"nvdcve-2.0-{year}.json.gz"
        if not f.exists():
            url = f"https://nvd.nist.gov/feeds/json/cve/2.0/nvdcve-2.0-{year}.json.gz"
            urllib.request.urlretrieve(url, f)
            time.sleep(2)  # be polite to NVD
        data = json.load(gzip.open(f))
        n = 0
        for item in data.get("vulnerabilities", []):
            rec = nvd_record(item)
            if rec:
                n += 1
                yield rec
        print(f"  NVD {year}: {n} records", flush=True)


def src_f1docs():
    """Flipper One docs (github.com/flipperdevices/flipperone-docs). No license: local only."""
    base = ROOT / "data/ref/flipperone-docs/docs"
    for f in sorted(base.rglob("*.md")):
        text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", html.unescape(f.read_text(errors="replace")))
        rel = f.relative_to(base).with_suffix("")
        yield f"Flipper One docs: {' / '.join(rel.parts)}", text, " ".join(rel.parts)


def src_f0site():
    """Flipper Zero docs from docs.flipper.net (no license stated): local only."""
    for f in sorted((ROOT / "data/ref/flipperzero-site").glob("*.json")):
        d = json.loads(f.read_text())
        yield d["title"].replace(" - Flipper Zero Documentation", "").strip() + " (Flipper Zero docs)", \
            d["text"], d["url"]


CODE_EXT = {".md", ".rst", ".txt", ".adoc", ".c", ".h", ".cpp", ".hpp", ".py", ".go", ".kt", ".js",
            ".ts", ".proto", ".yaml", ".yml", ".toml", ".sh", ".fam", ".dts", ".dtsi", ".cmake"}
SKIP_DIRS = {".git", "node_modules", "third_party", "thirdparty", "vendor", "external", "build",
             "dist", "assets", "resources", "test_data", "testdata", ".github", "__pycache__",
             # vendored third-party code inside lib/ (Flipper's own lib/subghz, lib/nfc, ... stay)
             "cmsis_core", "fatfs", "freertos-kernel", "freertos_kernel", "freertos", "heatshrink",
             "libusb_stm32", "mbedtls", "microtar", "mjs", "mlib", "nanopb", "stm32wb_cmsis",
             "stm32wb_copro", "stm32wb_hal", "u8g2", "micro-ecc", "pico-kvstore", "sdk", "pico_sdk",
             "pico_dvi", "tusb", "rtt", "utz", "core"}


def src_repos(release=False):
    base = ROOT / "data/ref/flipper-repos"
    manifest = json.loads((base / "manifest.json").read_text())
    for name, meta in sorted(manifest.items()):
        if (release and meta["local_only"]) or name == "flipperone-docs":  # docs: own source
            continue
        for f in sorted((base / name).rglob("*")):
            rel = f.relative_to(base / name)
            if (not f.is_file() or f.suffix.lower() not in CODE_EXT or f.stat().st_size > 200_000
                    or any(part.lower() in SKIP_DIRS for part in rel.parts[:-1])):
                continue
            text = f.read_text(errors="replace")
            if f.suffix.lower() in (".md", ".rst", ".txt", ".adoc"):
                text = html.unescape(text)
            if text.count("\x00") or len(text) < 80:
                continue
            yield f"{name}/{rel}", text, f"{name} {' '.join(rel.parts)} {meta['license']}"


def src_ham():
    """US amateur radio exam pools (NCVEC, public domain) + FCC Part 97 (scripts/build_ham_pool.py)."""
    base = ROOT / "data/ref/ham"
    for q in json.loads((base / "pools.json").read_text()):
        opts = "\n".join(f"{k}. {v}" for k, v in q["options"].items())
        fig = f"\n(Refers to exam figure {q['figure']}, a diagram not included here.)" if q["figure"] else ""
        text = (f"{q['id']} ({q['pool']} pool, {q['element']}; {q['subelement']}: {q['subelement_title']}; "
                f"{q['group']}: {q['group_title']})\n{q['question']}\n{opts}\n"
                f"Correct answer: {q['answer']}. {q['answer_text']}"
                + (f"\nRule reference: 47 CFR {q['ref']}" if q["ref"] else "") + fig)
        yield f"Ham exam {q['id']}: {q['question'][:80]}", text, f"{q['id']} {q['pool']} {q['ref']} amateur exam question pool"
    for sec in json.loads((base / "part97.json").read_text()):
        yield f"47 CFR {sec['title']}", sec["text"], f"part 97 {sec['section']} amateur radio rules fcc"

CODE_DOCS = ROOT / "data/ref/code-docs"
# repo dir: (license, file suffixes, sub-paths to include (None = all), sub-paths to skip)
ROS_REPOS = {
    "ros2_documentation": ("CC-BY-4.0", {".rst", ".md", ".py", ".cpp", ".xml", ".yaml"}, ["source"],
                           ["source/Releases/Release-A", "source/Releases/Release-B", "source/Releases/Release-C",
                            "source/Releases/Release-D", "source/Releases/Release-E", "source/Releases/Release-F",
                            "source/Releases/Release-G", "source/_"]),
    "examples": ("Apache-2.0", {".md", ".rst", ".py", ".cpp", ".hpp", ".xml", ".txt"}, None, []),
    "common_interfaces": ("Apache-2.0/BSD", {".msg", ".srv", ".action", ".md"}, None, []),
    "rcl_interfaces": ("Apache-2.0", {".msg", ".srv", ".action", ".md"}, None, []),
    "example_interfaces": ("Apache-2.0", {".msg", ".srv", ".action", ".md"}, None, []),
    "ros2_rust": ("Apache-2.0", {".md", ".rs"}, ["docs", "README.md", "rclrs/src"], []),
    "ros2_rust_examples": ("Apache-2.0", {".md", ".rs", ".toml", ".xml", ".msg", ".srv"}, ["rclrs", "README.md"], []),
}
LANG_REPOS = {
    "book": ("MIT/Apache-2.0", {".md"}, ["src"], []),
    "rust-by-example": ("MIT/Apache-2.0", {".md"}, ["src"], []),
    "cpython": ("PSF-2.0 (docs)", {".rst"}, ["Doc/library", "Doc/tutorial", "Doc/reference", "Doc/howto",
                                            "Doc/c-api", "Doc/using", "Doc/faq", "Doc/whatsnew/3.14.rst"], []),
}
# micro-ROS docs are CC BY-ND 4.0 (no derivatives): built locally for lookups, never shipped.
MICROROS = {"micro-ros.github.io": ("CC-BY-ND-4.0", {".md"}, ["_docs"], [])}


def _doc_repos(repos, prefix):
    for name, (lic, exts, inc, skip) in repos.items():
        base = CODE_DOCS / name
        if not base.exists():
            continue
        roots = [base / i for i in inc] if inc else [base]
        for r in roots:
            files = [r] if r.is_file() else sorted(r.rglob("*")) if r.exists() else []
            for f in files:
                rel = str(f.relative_to(base))
                if (not f.is_file() or f.suffix.lower() not in exts or any(rel.startswith(s) for s in skip)
                        or any(p in SKIP_DIRS - {"core"} or p == "test" for p in f.relative_to(base).parts[:-1])
                        or f.stat().st_size > 300_000):
                    continue
                text = f.read_text(errors="replace")
                if len(text) < 60:
                    continue
                if f.suffix in (".rst", ".md"):
                    text = re.sub(r"\.\. (?:_[^:]+|index|toctree|contents|redirect-from)::?.*?(?=\n\S|\Z)", "", text, flags=re.S)
                yield f"{prefix}{name}/{rel}", text, f"{name} {' '.join(Path(rel).parts)} {lic}"


def src_ros():
    """ROS 2 Lyrical docs, examples and interface definitions; rclrs (Rust) docs and examples."""
    yield from _doc_repos(ROS_REPOS, "ROS 2: ")


def src_langdocs():
    """Language references: The Rust Book, Rust by Example, Python 3.14 docs."""
    yield from _doc_repos(LANG_REPOS, "")


def src_microros():
    yield from _doc_repos(MICROROS, "micro-ROS: ")


SOURCES = {"tldr": src_tldr, "man": src_man, "fz": src_fz, "nvd": src_nvd, "f1docs": src_f1docs,
           "f0site": src_f0site, "repos": src_repos, "ham": src_ham,
           "ros": src_ros, "langdocs": src_langdocs, "microros": src_microros}
SOURCE_LABEL = {"tldr": "tldr", "man": "man", "fz": "flipper-zero", "nvd": "cve",
                "f1docs": "flipper-one", "f0site": "flipper-zero", "repos": "flipper-code",
                "ham": "ham", "ros": "ros", "langdocs": "lang-docs", "microros": "ros"}
# Content without an open license: built on the user's machine, never shipped.
LOCAL_ONLY = {"f1docs", "f0site", "microros"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data/knowledge/knowledge.db"))
    ap.add_argument("--sources", default="tldr,man,fz,nvd,f1docs,f0site,repos,ham,ros,microros,langdocs")
    ap.add_argument("--release", action="store_true",
                    help="redistributable build: skip local-only sources and unlicensed repos")
    a = ap.parse_args()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    db = knowledge.connect(out)
    # Sources sharing a label (fz + f0site -> flipper-zero) are cleared once, then refilled.
    names = [n for n in a.sources.split(",") if not (a.release and n in LOCAL_ONLY)]
    for label in {SOURCE_LABEL[n] for n in names}:
        db.execute("DELETE FROM docs WHERE source = ?", (label,))
    for name in names:
        label = SOURCE_LABEL[name]
        t = time.time()
        rows = 0
        gen = SOURCES[name](release=a.release) if name == "repos" else SOURCES[name]()
        for title, text, tags in gen:
            if debianize.blocked(title) or debianize.blocked(text):  # project policy: terms never shipped
                continue
            for i, part in enumerate(chunks(text) if name != "nvd" else [text]):
                db.execute("INSERT INTO docs(source, title, text, tags) VALUES (?, ?, ?, ?)",
                           (label, title if i == 0 else f"{title} (cont. {i + 1})", part, tags))
                rows += 1
        db.commit()
        print(f"{name}: {rows} passages in {time.time() - t:.0f}s", flush=True)
    db.execute("INSERT INTO docs(docs) VALUES ('optimize')")
    db.commit()
    db.execute("VACUUM")
    total = db.execute("SELECT source, count(*) FROM docs GROUP BY source").fetchall()
    print("totals:", dict(total), f"| size {out.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
