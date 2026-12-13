#!/usr/bin/env python3
"""v0.2 security database (docs/v0.2/SECURITY_DB.md §3): one SQLite file from abuse.ch's full dumps (CC0).

  malware_hash   MalwareBazaar  sha256 (+ md5, sha1) -> signature (family), file type, first seen, tags
  malicious_url  URLhaus        url, host            -> threat, status, first seen, tags
  ioc            ThreatFox      value (domain, ip:port, url, hash) -> type, malware, confidence, first seen, tags

Needs a free abuse.ch Auth-Key in ~/.config/abusech/auth_key (never copied anywhere else). Full dumps are fetched
at most once an hour (abuse.ch's limit); a dump newer than that is reused. The URLs in the dumps are stored as text
and never opened. Writes data/v02/secdb/security.db (+ meta table with each source's date). Prints "done secdb".
"""
import csv
import io
import json
import sqlite3
import subprocess
import sys
import time
import urllib.parse
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/v02/secdb"
RAW = OUT / "raw"
KEY = Path.home() / ".config/abusech/auth_key"
# since 2026-10-21 the exports carry the Auth-Key in the path ({key}); the URL is never printed or logged
DUMPS = {"malwarebazaar": "https://mb-api.abuse.ch/v2/files/exports/{key}/full.csv.zip",
         "urlhaus": "https://urlhaus-api.abuse.ch/v2/files/exports/{key}/full.csv.zip",
         "threatfox": "https://threatfox-api.abuse.ch/v2/files/exports/{key}/full.csv.zip"}
csv.field_size_limit(10 ** 8)


def fetch(name, url):
    path = RAW / f"{name}.zip"
    if path.exists() and time.time() - path.stat().st_mtime < 3600:
        print(f"[secdb] {name}: reusing the dump from {time.ctime(path.stat().st_mtime)}", flush=True)
        return path
    key = KEY.read_text().strip()
    part = path.with_suffix(".part")
    # curl with retries and resume; the URL (it holds the key) goes in on stdin, so it never shows in a process list
    cfg = (f'url = "{url.format(key=urllib.parse.quote(key))}"\noutput = "{part}"\n'
           'retry = 3\ncontinue-at = -\nfail\nsilent\nshow-error\nmax-time = 7200\n'
           'user-agent = "delphyn-secdb"\nhttp1.1\nspeed-limit = 1000\nspeed-time = 60\n')
    t0 = time.time()
    r = subprocess.run(["curl", "-K", "-"], input=cfg, text=True, capture_output=True)
    # a transfer cut off mid-way (18 partial file, 28 stalled, 56 receive error, 92 HTTP/2 stream reset) is not a refusal:
    # resume from the .part, one slow connection at a time (abuse.ch cuts each one after ~5 MB; 2026-12-12). An HTTP error (22, e.g. 429) still stops at the first attempt.
    for k in range(400):
        if r.returncode not in (18, 28, 56, 92):
            break
        if k % 10 == 0:
            print(f"[secdb] {name}: {part.stat().st_size / 1e6:.0f} MB so far (connection {k + 1} cut off, "
                  f"curl exit {r.returncode}); resuming", flush=True)
        time.sleep(60)
        r = subprocess.run(["curl", "-K", "-"], input=cfg, text=True, capture_output=True)
    if r.returncode:
        # no retry here on a refusal (e.g. 429: abuse.ch rate limit); the next scheduled build tries once again
        print(f"[secdb] {name}: download failed (curl exit {r.returncode}); building without it", flush=True)
        return path if path.exists() else None
    path.with_suffix(".part").rename(path)
    print(f"[secdb] {name}: {path.stat().st_size / 1e6:.1f} MB in {time.time() - t0:.0f} s", flush=True)
    return path


def rows(path):
    """Rows of the dump's CSV as dicts; the column names come from the last '#' comment line that lists them."""
    with zipfile.ZipFile(path) as z:
        member = max(z.infolist(), key=lambda i: i.file_size)
        text = io.TextIOWrapper(z.open(member), encoding="utf-8", errors="replace", newline="")
        header, body = None, []
        for line in text:
            if line.startswith("#"):
                h = line.lstrip("# ").strip()
                if "," in h and any(c in h for c in ("sha256", "url", "ioc")):
                    header = [c.strip().strip('"') for c in next(csv.reader([h]))]
                continue
            body.append(line)
            if len(body) >= 50000:
                yield from (dict(zip(header, r)) for r in csv.reader(body, skipinitialspace=True))
                body = []
        yield from (dict(zip(header, r)) for r in csv.reader(body, skipinitialspace=True))


def clean(v):
    v = (v or "").strip()
    return None if v in ("", "n/a", "None") else v


def main():
    if not KEY.exists():
        sys.exit("no abuse.ch Auth-Key in ~/.config/abusech/auth_key")
    RAW.mkdir(parents=True, exist_ok=True)
    tmp = OUT / "security.db.part"
    tmp.unlink(missing_ok=True)
    db = sqlite3.connect(tmp)
    db.executescript("""
        PRAGMA journal_mode=OFF; PRAGMA synchronous=OFF;
        CREATE TABLE meta(source TEXT PRIMARY KEY, fetched_utc TEXT, rows INTEGER, license TEXT);
        CREATE TABLE malware_hash(sha256 TEXT PRIMARY KEY, md5 TEXT, sha1 TEXT, signature TEXT, file_type TEXT,
                                  first_seen TEXT, tags TEXT);
        CREATE TABLE malicious_url(url TEXT, host TEXT, threat TEXT, status TEXT, first_seen TEXT, tags TEXT);
        CREATE TABLE ioc(value TEXT, ioc_type TEXT, threat_type TEXT, malware TEXT, confidence INTEGER,
                         first_seen TEXT, tags TEXT);
    """)
    fetched = {}
    for name, url in DUMPS.items():
        p = fetch(name, url)
        if p:
            fetched[name] = time.strftime("%Y-%m-%d %H:%M", time.gmtime(p.stat().st_mtime))
    n = 0
    for r in (rows(RAW / "malwarebazaar.zip") if "malwarebazaar" in fetched else []):
        if not clean(r.get("sha256_hash")):
            continue
        db.execute("INSERT OR IGNORE INTO malware_hash VALUES (?,?,?,?,?,?,?)",
                   (r["sha256_hash"].lower(), clean(r.get("md5_hash")), clean(r.get("sha1_hash")), clean(r.get("signature")),
                    clean(r.get("file_type_guess")), clean(r.get("first_seen_utc")), clean(r.get("tags"))))
        n += 1
    db.execute("INSERT INTO meta VALUES ('MalwareBazaar',?,?,'CC0')", (fetched.get("malwarebazaar"), n))
    print(f"[secdb] MalwareBazaar: {n} hashes", flush=True)
    n = 0
    for r in (rows(RAW / "urlhaus.zip") if "urlhaus" in fetched else []):
        u = clean(r.get("url"))
        if not u:
            continue
        host = urllib.parse.urlsplit(u if "://" in u else "http://" + u).hostname
        db.execute("INSERT INTO malicious_url VALUES (?,?,?,?,?,?)",
                   (u, host, clean(r.get("threat")), clean(r.get("url_status")), clean(r.get("dateadded")), clean(r.get("tags"))))
        n += 1
    db.execute("INSERT INTO meta VALUES ('URLhaus',?,?,'CC0')", (fetched.get("urlhaus"), n))
    print(f"[secdb] URLhaus: {n} URLs", flush=True)
    n = 0
    for r in (rows(RAW / "threatfox.zip") if "threatfox" in fetched else []):
        v = clean(r.get("ioc_value"))
        if not v:
            continue
        conf = clean(r.get("confidence_level"))
        db.execute("INSERT INTO ioc VALUES (?,?,?,?,?,?,?)",
                   (v, clean(r.get("ioc_type")), clean(r.get("threat_type")),
                    clean(r.get("malware_printable")) or clean(r.get("fk_malware")),
                    int(conf) if conf and conf.isdigit() else None, clean(r.get("first_seen_utc")), clean(r.get("tags"))))
        n += 1
    db.execute("INSERT INTO meta VALUES ('ThreatFox',?,?,'CC0')", (fetched.get("threatfox"), n))
    print(f"[secdb] ThreatFox: {n} IOCs", flush=True)
    db.executescript("""
        CREATE INDEX url_url ON malicious_url(url); CREATE INDEX url_host ON malicious_url(host);
        CREATE INDEX ioc_value ON ioc(value); CREATE INDEX hash_md5 ON malware_hash(md5);
        CREATE INDEX hash_sha1 ON malware_hash(sha1);
    """)
    db.commit()
    db.execute("VACUUM")
    db.close()
    tmp.rename(OUT / "security.db")
    meta = sqlite3.connect(OUT / "security.db").execute("SELECT * FROM meta").fetchall()
    (OUT / "security.json").write_text(json.dumps({"sources": meta, "size_mb": round((OUT / "security.db").stat().st_size / 1e6, 1)}, indent=1))
    print(f"[secdb] {OUT / 'security.db'}: {(OUT / 'security.db').stat().st_size / 1e6:.0f} MB", flush=True)
    print("done secdb", flush=True)


if __name__ == "__main__":
    main()
