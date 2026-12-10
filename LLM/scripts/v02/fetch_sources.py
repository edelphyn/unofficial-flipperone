#!/usr/bin/env python3
"""Delphyn v0.2: download every knowledge-pack source (scripts/v02/sources.py) and prove its license.

Each source goes to data/v02/raw/<id>/ (one folder per source; downloads are data, never run). The license
is checked on the downloaded copy itself; the result, with the evidence, goes to data/v02/sources_status.json:
  ok        license proven: may be packed and published
  excluded  the expected license was not found in the download: never packed
  failed    the download failed (retried on the next run)

Usage: envs/train/bin/python scripts/v02/fetch_sources.py [--only id,id] [--refresh]
"""
import argparse
import fnmatch
import gzip
import json
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from tqdm import tqdm

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
import sources  # noqa: E402

RAW = ROOT / "data/v02/raw"
STATUS = ROOT / "data/v02/sources_status.json"
UA = "delphyn-data-prep/0.2 (open-source dataset build)"

MAN_DUMP = r'''
set -e; out=/tmp/man_dump; rm -rf "$out"; mkdir -p "$out"
# only packages in Debian main: their Section has no "contrib/" or "non-free" prefix
dpkg-query -W -f='${Package}\t${Section}\n' | while IFS=$'\t' read -r pkg sec; do
  case "$sec" in contrib/*|non-free*) echo "$pkg" >> "$out/_skipped_packages.txt"; continue;; esac
  [ -f "/usr/share/doc/$pkg/copyright" ] || { echo "$pkg (no copyright file)" >> "$out/_skipped_packages.txt"; continue; }
  dpkg -L "$pkg" 2>/dev/null | grep -E '^/usr/share/man/man[123578]/[^/]+\.[123578][a-z]*(\.gz)?$' | while read -r f; do
    b=$(basename "$f" .gz); name=${b%.*}; s=${b##*.}; s=${s:0:1}
    [ -e "$out/$name.$s.txt" ] && continue
    MANWIDTH=100 man -P cat -l "$f" 2>/dev/null | col -bx > "$out/$name.$s.txt" || { rm -f "$out/$name.$s.txt"; continue; }
    printf '%s.%s\t%s\t%s\n' "$name" "$s" "$pkg" "$sec" >> "$out/_pages.tsv"
    [ -e "$out/_copyright/$pkg" ] || { mkdir -p "$out/_copyright"; cp "/usr/share/doc/$pkg/copyright" "$out/_copyright/$pkg"; }
  done
done; touch "$out/_skipped_packages.txt"; wc -l < "$out/_pages.tsv"
'''


def log(msg):
    tqdm.write(f"[fetch {time.strftime('%H:%M:%S')}] {msg}")


def run(cmd, cwd=None, timeout=3600):
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout)
    if r.returncode:
        raise RuntimeError(f"{' '.join(cmd[:4])}...: {(r.stderr or r.stdout).strip()[-300:]}")
    return r.stdout


def fetch_git(s, d):
    tmp = d.with_name(d.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    try:
        run(["git", "clone", "-q", "--depth", "1", "--filter=blob:none", "--no-checkout", s["url"], str(tmp)])
    except RuntimeError:  # servers without partial clone: a plain shallow clone
        shutil.rmtree(tmp, ignore_errors=True)
        run(["git", "clone", "-q", "--depth", "1", "--no-checkout", s["url"], str(tmp)])
    if s["paths"]:
        pats = ["/*", "!/*/"] + [f"/{p.strip('/')}" + ("" if "." in p.rsplit("/", 1)[-1] else "/") for p in s["paths"]]
        run(["git", "-C", str(tmp), "sparse-checkout", "set", "--no-cone", *pats])
    run(["git", "-C", str(tmp), "checkout", "-q"])
    commit = run(["git", "-C", str(tmp), "rev-parse", "HEAD"]).strip()
    shutil.rmtree(tmp / ".git")
    shutil.rmtree(d, ignore_errors=True)
    tmp.rename(d)
    return {"commit": commit}


def fetch_url(s, d):
    d.mkdir(parents=True, exist_ok=True)
    extra = {}
    for u in s["url"]:
        if "{date}" in u:  # eCFR: the current edition of the title
            req = urllib.request.Request("https://www.ecfr.gov/api/versioner/v1/titles.json",
                                         headers={"User-Agent": UA, "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=120) as r:
                t = next(t for t in json.load(r)["titles"] if t["number"] == int(re.search(r"title-(\d+)", u)[1]))
            extra["edition"] = t["up_to_date_as_of"]
            u = u.format(date=t["up_to_date_as_of"])
        name = re.sub(r"[^A-Za-z0-9._-]", "_", u.split("/")[-1].replace("?part=", "-part-"))
        req = urllib.request.Request(u, headers={"User-Agent": UA, "Accept-Encoding": "gzip"})
        with urllib.request.urlopen(req, timeout=300) as r:
            data = r.read()
            if r.headers.get("Content-Encoding") == "gzip":  # the eCFR only answers compressed
                data = gzip.decompress(data)
        if name.endswith(".gz"):
            data, name = gzip.decompress(data), name[:-3]
        (d / name).write_bytes(data)
        log(f"  {s['id']}: {name} {len(data) / 1e6:.1f} MB")
        time.sleep(1)  # polite to the servers
    return extra


def fetch_man(s, d):
    box = "flab-mansec" if s["id"] == "man-debian-sec" else "flab-deb"
    subprocess.run(["podman", "start", box], capture_output=True)
    n = run(["podman", "exec", box, "bash", "-c", MAN_DUMP], timeout=7200).strip()
    shutil.rmtree(d, ignore_errors=True)
    run(["podman", "cp", f"{box}:/tmp/man_dump", str(d)])
    ver = run(["podman", "exec", box, "cat", "/etc/debian_version"]).strip()
    if s["id"] != "man-debian":  # keep only pages the main man-debian dump doesn't have
        have = {f.name for f in (RAW / "man-debian").glob("*.txt")}
        rows = [l for l in (d / "_pages.tsv").read_text().splitlines() if l]
        keep = [l for l in rows if f"{l.split(chr(9))[0]}.txt" not in have]
        for l in rows:
            if l not in keep:
                (d / f"{l.split(chr(9))[0]}.txt").unlink(missing_ok=True)
        (d / "_pages.tsv").write_text("".join(l + "\n" for l in keep))
        used = {l.split("\t")[1] for l in keep}
        for f in (d / "_copyright").iterdir():
            if f.name not in used:
                f.unlink()
        n = len(keep)
    return {"pages": int(n), "debian": ver}


def fetch_local(s, d):
    src = ROOT / s["url"].split(" ")[0]
    d.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, d / src.name)
    return {"from": s["url"]}


def prove(s, d):
    """(ok, evidence) for the license of the downloaded copy."""
    kind = s["check"][0]
    if kind == "debmain":
        rows = [l.split("\t") for l in (d / "_pages.tsv").read_text().splitlines() if l]
        bad = [r for r in rows if r[2].startswith(("contrib/", "non-free"))]
        if bad or not rows:
            return False, f"{len(bad)} page(s) from contrib/non-free packages" if bad else "no pages"
        skipped = (d / "_skipped_packages.txt").read_text().split("\n")
        return True, (f"{len(rows)} pages from {len({r[1] for r in rows})} Debian main packages, each with "
                      f"/usr/share/doc/<package>/copyright; {len([x for x in skipped if x])} contrib/non-free or "
                      f"copyright-less packages skipped")
    if kind == "usgov":
        return True, s["check"][1]
    files = [f for f in sorted(d.rglob("*")) if f.is_file()]
    if kind == "file":
        _, glob, rx = s["check"]
        cand = [f for f in files if fnmatch.fnmatch(str(f.relative_to(d)), glob) or fnmatch.fnmatch(f.name, glob)]
    else:  # "text": every downloaded file must carry the notice itself
        rx = s["check"][1]
        bad = [f.name for f in files if not re.search(rx, f.read_text(errors="replace")[:2_000_000], re.I)]
        if bad:
            return False, f"no license notice /{rx}/ in {len(bad)} of {len(files)} file(s): {', '.join(bad[:8])}"
        cand = files
    for f in cand[:5000]:
        text = f.read_text(errors="replace")[:400_000]
        m = re.search(rx, text, re.I)
        if m:
            snip = re.sub(r"\s+", " ", text[max(0, m.start() - 40):m.end() + 40]).strip()
            return True, f"{f.relative_to(d)}: …{snip}…"
    return False, f"no match for /{rx}/ in {len(cand)} candidate file(s)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--refresh", action="store_true", help="download again even if already ok")
    a = ap.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    status = json.loads(STATUS.read_text()) if STATUS.exists() else {}
    todo = [s for s in sources.S if not a.only or s["id"] in a.only.split(",")]
    fetchers = {"git": fetch_git, "url": fetch_url, "man": fetch_man, "local": fetch_local}
    for s in tqdm(todo, desc="sources", unit="src", dynamic_ncols=True):
        d = RAW / s["id"]
        old = status.get(s["id"], {})
        key = repr((s["check"], s["url"], s["paths"]))  # a changed check or address: fetch and prove again
        if old.get("status") == "ok" and d.exists() and not a.refresh and old.get("key") == key:
            log(f"{s['id']}: already ok ({old.get('license')}), skipped")
            continue
        log(f"{s['id']}: fetching ({s['fetch']}) {s['url'] if isinstance(s['url'], str) else s['url'][0]}")
        t = time.time()
        rec = {"title": s["title"], "pack": s["pack"], "license": s["license"], "attribution": s["attribution"],
               "url": s["url"], "checked": time.strftime("%Y-%m-%d"), "key": key}
        try:
            rec.update(fetchers[s["fetch"]](s, d))
            ok, ev = prove(s, d)
            n = sum(1 for f in d.rglob("*") if f.is_file())
            mb = sum(f.stat().st_size for f in d.rglob("*") if f.is_file()) / 1e6
            rec.update(status="ok" if ok else "excluded", evidence=ev, files=n, mb=round(mb, 1))
            log(f"{s['id']}: {rec['status'].upper()} in {time.time() - t:.0f}s, {n} files, {mb:.0f} MB; license "
                f"{s['license']}; evidence: {ev[:200]}")
        except Exception as e:  # noqa: BLE001 (any failure: record it, go on with the next source)
            rec.update(status="failed", error=str(e)[:400])
            log(f"{s['id']}: FAILED: {str(e)[:300]}")
        status[s["id"]] = rec
        STATUS.write_text(json.dumps(status, indent=1, ensure_ascii=False))
    c = {}
    for r in status.values():
        c[r["status"]] = c.get(r["status"], 0) + 1
    print(f"done fetch: {c}" if not c.get("failed") else f"fetch FAILED for {c['failed']} source(s): {c}", flush=True)


if __name__ == "__main__":
    main()
