#!/usr/bin/env python3
"""MalwareBazaar malware hashes, fetched slowly and continuously (user, 2026-12-13: keep it running so later
releases with tool calling don't wait for them). The only code that talks to MalwareBazaar.

abuse.ch's rules (bazaar.abuse.ch/export): the full dump is rebuilt every hour and may be fetched at most once an
hour; the "recent" export (the last 48 hours) is rebuilt every 5 minutes. Our earlier 2-minute resumes broke the
first rule and were rate-limited (429). So:

  --recent   the 48-hour export, meant to run every 6 hours (a 6-hour gap loses nothing from a 48-hour window):
             every hash goes into the store, which therefore grows from now on and never falls behind.
  --full     the history: ONE request (meant for once a day). It resumes the partial file only if the dump is
             unchanged (If-Range with the server's ETag / Last-Modified); a rebuilt dump restarts from byte 0,
             so pieces of two different dumps are never joined. When the zip is complete, its hashes go into the
             store too. Every answer (status, bytes, why it stopped) is logged, to see why connections get cut.

Both obey a 429: its Retry-After (or 24 h) is saved, and every run before then exits without a request.
Store: data/v02/secdb/mb_hashes.db (table malware_hash, the same columns as security.db; build_security_db.py
reads it). The Auth-Key stays in ~/.config/abusech/auth_key on this machine; the URL (it holds the key) is never
printed or logged.

  envs/train/bin/python scripts/v02/secdb_trickle.py --recent
  envs/train/bin/python scripts/v02/secdb_trickle.py --full
"""
import argparse
import csv
import io
import json
import sqlite3
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/v02/secdb"
RAW = OUT / "raw"
STORE = OUT / "mb_hashes.db"
STATE = OUT / "mb_trickle.json"
KEY = Path.home() / ".config/abusech/auth_key"
BASE = "https://mb-api.abuse.ch/v2/files/exports/{key}/"
UA = "delphyn-secdb"
csv.field_size_limit(10 ** 8)


def log(msg):
    print(f"[mb {time.strftime('%Y-%m-%d %H:%M')}] {msg}", flush=True)


def state():
    return json.loads(STATE.read_text()) if STATE.exists() else {}


def save(st):
    STATE.write_text(json.dumps(st, indent=1))


def url(name):
    return BASE.format(key=urllib.parse.quote(KEY.read_text().strip())) + name


def blocked(st):
    until = st.get("blocked_until", 0)
    if time.time() < until:
        log(f"rate-limited until {time.ctime(until)}; no request")
        return True
    return False


def on_429(st, e):
    wait = e.headers.get("Retry-After") if e.headers else None
    try:
        wait = int(wait)
    except (TypeError, ValueError):
        wait = 24 * 3600
    st["blocked_until"] = time.time() + wait + 300
    log(f"429 (rate limit): waiting {wait / 3600:.1f} h before any request")


def store():
    db = sqlite3.connect(STORE)
    db.execute("""CREATE TABLE IF NOT EXISTS malware_hash(sha256 TEXT PRIMARY KEY, md5 TEXT, sha1 TEXT, signature TEXT,
                  file_type TEXT, first_seen TEXT, tags TEXT)""")
    return db


def clean(v):
    v = (v or "").strip().strip('"')
    return None if v in ("", "n/a", "None") else v


def add_rows(lines):
    """CSV lines (abuse.ch layout: '#' comments, the last one naming the columns) into the store."""
    db, header, n = store(), None, 0
    body = []
    for line in lines:
        if line.startswith("#"):
            h = line.lstrip("# ").strip()
            if "," in h and "sha256" in h:
                header = [c.strip().strip('"') for c in next(csv.reader([h]))]
            continue
        body.append(line)
    for r in csv.reader(body, skipinitialspace=True):
        d = dict(zip(header or [], r))
        h = clean(d.get("sha256_hash"))
        if not h:
            continue
        cur = db.execute("INSERT OR IGNORE INTO malware_hash VALUES (?,?,?,?,?,?,?)",
                         (h.lower(), clean(d.get("md5_hash")), clean(d.get("sha1_hash")), clean(d.get("signature")),
                          clean(d.get("file_type_guess")), clean(d.get("first_seen_utc")), clean(d.get("tags"))))
        n += cur.rowcount
    db.commit()
    total = db.execute("SELECT COUNT(*) FROM malware_hash").fetchone()[0]
    return n, total


def recent(st):
    req = urllib.request.Request(url("recent.csv"), headers={"User-Agent": UA})
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            raw = r.read()
    except urllib.error.HTTPError as e:
        if e.code == 429:
            on_429(st, e)
        else:
            log(f"recent: HTTP {e.code}")
        return
    except OSError as e:
        log(f"recent: {type(e).__name__}: {str(e)[:120]}")
        return
    if raw[:2] == b"PK":  # a zip after all
        z = zipfile.ZipFile(io.BytesIO(raw))
        raw = z.read(max(z.infolist(), key=lambda i: i.file_size))
    text = raw.decode("utf-8", errors="replace")
    new, total = add_rows(text.splitlines())
    st["recent_ok"] = time.strftime("%Y-%m-%d %H:%M")
    log(f"recent: {new} new hashes; store {total}")


def full(st):
    part, done = RAW / "malwarebazaar.part", RAW / "malwarebazaar.zip"
    RAW.mkdir(parents=True, exist_ok=True)
    have = part.stat().st_size if part.exists() else 0
    val = st.get("full_validator")
    hdr = {"User-Agent": UA}
    if have and val:
        hdr["Range"] = f"bytes={have}-"
        hdr["If-Range"] = val  # unchanged dump: the rest (206); rebuilt dump: the whole new file (200)
    req = urllib.request.Request(url("full.csv.zip"), headers=hdr)
    got, why, total = 0, "complete", ""
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            v = r.headers.get("ETag") or r.headers.get("Last-Modified")
            if r.status == 200:
                if have:
                    log(f"full: the dump was rebuilt (or no resume possible); restarting from 0 (had {have / 1e6:.1f} MB)")
                mode, have = "wb", 0
            else:
                mode = "ab"
            total = r.headers.get("Content-Range", "").rsplit("/", 1)[-1]
            st["full_validator"] = v
            with open(part, mode) as f:
                while True:
                    try:
                        b = r.read(1 << 20)
                    except OSError as e:
                        why = f"cut off ({type(e).__name__}: {str(e)[:80]})"
                        break
                    if not b:
                        break
                    f.write(b)
                    got += len(b)
    except urllib.error.HTTPError as e:
        if e.code == 429:
            on_429(st, e)
        elif e.code == 416:  # the range is past the end: what we have is the whole file
            why = "complete (416)"
        else:
            log(f"full: HTTP {e.code}")
            return
        if e.code == 429:
            return
    except OSError as e:
        why = f"cut off before data ({type(e).__name__}: {str(e)[:80]})"
    size = part.stat().st_size if part.exists() else 0
    log(f"full: +{got / 1e6:.1f} MB this request, {size / 1e6:.1f} MB in the partial file"
        f"{f' of {int(total) / 1e6:.1f} MB' if total.isdigit() else ''}; {why}")
    if why.startswith("complete") and size:
        try:
            with zipfile.ZipFile(part) as z:
                m = max(z.infolist(), key=lambda i: i.file_size)
                lines = io.TextIOWrapper(z.open(m), encoding="utf-8", errors="replace", newline="")
                new, n = add_rows(lines)
        except zipfile.BadZipFile:
            log("full: the file is not a complete zip; starting over next time")
            part.unlink()
            st.pop("full_validator", None)
            return
        part.replace(done)
        st["full_ok"] = time.strftime("%Y-%m-%d %H:%M")
        log(f"full: complete; {new} new hashes; store {n}")


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--recent", action="store_true")
    g.add_argument("--full", action="store_true")
    a = ap.parse_args()
    if not KEY.exists():
        sys.exit("no abuse.ch Auth-Key in ~/.config/abusech/auth_key")
    OUT.mkdir(parents=True, exist_ok=True)
    st = state()
    if not blocked(st):
        last = st.get("last_request", 0)
        if time.time() - last < 3700:  # never two requests within an hour (their limit for the full dump)
            log("a request was made less than an hour ago; skipping")
        else:
            st["last_request"] = time.time()
            save(st)
            recent(st) if a.recent else full(st)
    save(st)


if __name__ == "__main__":
    main()
