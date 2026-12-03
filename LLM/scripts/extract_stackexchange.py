#!/usr/bin/env python3
"""Extract real human Q&A from Stack Exchange dumps into routed SFT pools.

Outputs (JSONL, one Q&A per line) under data/se/:
  quick.jsonl     -> candidate data for Gemma 4 E2B (short, simple answers)
  big.jsonl       -> candidate data for Inkling 2 Mini (long / multi-step / code-heavy)
  unanswered.jsonl-> real questions with no good answer (distillation-prompt pool)
Each record carries a `split` field ("train" or "val"; val is ~3% per site, min 50).

Sources:
  HuggingFaceTB/stackexchange_2025_md   (2025 dump, has titles/tags/dates)
  HuggingFaceH4/stack-exchange-preferences (older dump; used for security.SE only)
License of content: CC BY-SA (attribution kept in every record).

Usage:
  python extract_stackexchange.py --out data/se [--sites unix,serverfault] [--stackoverflow]
"""
import argparse
import hashlib
import json
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download
from markdownify import markdownify

SE25 = "HuggingFaceTB/stackexchange_2025_md"
H4 = "HuggingFaceH4/stack-exchange-preferences"

# site -> minimum question year (Linux tooling goes stale; theory ages well)
SITES_2025 = {
    "unix.stackexchange.com": 2016,
    "askubuntu.com": 2018,
    "superuser.com": 2016,
    "serverfault.com": 2016,
    "networkengineering.stackexchange.com": 2014,
    "raspberrypi.stackexchange.com": 2018,
    "reverseengineering.stackexchange.com": 2014,
    "electronics.stackexchange.com": 2014,
    "codereview.stackexchange.com": 2016,
    "devops.stackexchange.com": 2018,
    "iot.stackexchange.com": 2017,
    "ham.stackexchange.com": 2014,
    "arduino.stackexchange.com": 2016,
    "crypto.stackexchange.com": 2014,
}
SITES_H4 = {"security.stackexchange.com": 2014}

# Stack Overflow is ~90 GB; only keep questions carrying one of these tags.
SO_TAGS = {
    "bash", "shell", "linux", "sh", "zsh", "awk", "sed", "grep", "ssh", "iptables", "nftables",
    "networking", "sockets", "tcp", "udp", "scapy", "wireshark", "nmap", "wifi", "bluetooth",
    "bluetooth-lowenergy", "embedded", "embedded-linux", "arm", "gpio", "uart", "serial-port",
    "spi", "i2c", "raspberry-pi", "python", "c", "rust", "go", "systemd", "docker", "regex",
    "security", "cryptography", "openssl", "tls", "reverse-engineering", "assembly", "gdb",
}

MIN_ANSWER_CHARS = 60
VAL_FRAC = 0.03
VAL_MIN = 50


def html_to_md(html: str) -> str:
    if not html:
        return ""
    md = markdownify(html, heading_style="ATX", code_language="", bullets="-")
    md = re.sub(r"\n{3,}", "\n\n", md)
    return md.strip()


def stats(md: str) -> dict:
    code_blocks = md.count("```") // 2
    words = len(re.sub(r"```.*?```", " ", md, flags=re.S).split())
    return {"words": words, "code_blocks": code_blocks}


def route(q: dict, a: dict) -> str:
    """Heuristic routing on real signals: answer length, code, question length."""
    if a["words"] <= 150 and a["code_blocks"] <= 1 and q["words"] <= 220:
        return "quick"
    return "big"


def is_val(site: str, qid) -> bool:
    h = int(hashlib.sha1(f"{site}:{qid}".encode()).hexdigest(), 16)
    return (h % 10_000) < VAL_FRAC * 10_000


def int_or(v, d=0):
    try:
        return int(v)
    except (TypeError, ValueError):
        return d


def good_answer_2025(row):
    answers = row.get("Answers") or []
    acc_id = str(row.get("AcceptedAnswerId") or "")
    best = None
    for a in answers:
        score = int_or(a.get("Score"))
        accepted = str(a.get("IsAccepted")) == "True" or (acc_id and str(a.get("Id")) == acc_id)
        ok = (accepted and score >= 2) or score >= 5
        if not ok:
            continue
        key = (accepted, score)
        if best is None or key > best[0]:
            best = (key, a, accepted, score)
    return best


def process_2025(path, site, min_year, so_filter):
    out = {"quick": [], "big": [], "unanswered": []}
    table = pq.read_table(path, columns=[
        "Id", "Title", "Body", "Tags", "Score", "CreationDate", "ClosedDate",
        "AcceptedAnswerId", "Answers"])
    for row in table.to_pylist():
        year = int_or((row.get("CreationDate") or "0")[:4])
        if year < min_year or row.get("ClosedDate"):
            continue
        tags = re.findall(r"<([^>]+)>", row.get("Tags") or "") or \
            [t for t in (row.get("Tags") or "").strip("|").split("|") if t]
        if so_filter and not (set(tags) & SO_TAGS):
            continue
        body = row.get("Body") or ""
        if "<img" in body:  # depends on a screenshot we can't see
            continue
        q_md = f"{row.get('Title','').strip()}\n\n{html_to_md(body)}"
        qs = stats(q_md)
        base = {
            "source": SE25, "site": site, "id": row["Id"],
            "url": f"https://{site}/questions/{row['Id']}",
            "date": row.get("CreationDate"), "tags": tags,
            "q_score": int_or(row.get("Score")), "question": q_md,
            "license": "CC BY-SA 4.0",
        }
        best = good_answer_2025(row)
        if best is None:
            if int_or(row.get("Score")) >= 1:
                out["unanswered"].append({**base, "split": "train"})
            continue
        _, a, accepted, score = best
        if "<img" in (a.get("Body") or ""):
            continue
        a_md = html_to_md(a.get("Body"))
        if len(a_md) < MIN_ANSWER_CHARS:
            continue
        ast = stats(a_md)
        rec = {**base, "answer": a_md, "a_score": score, "accepted": accepted,
               "author": a.get("UserDisplayName"), "q_stats": qs, "a_stats": ast,
               "split": "val" if is_val(site, row["Id"]) else "train"}
        rec["route"] = route(qs, ast)
        out[rec["route"]].append(rec)
    return out


def process_h4(path, site, min_year):
    out = {"quick": [], "big": [], "unanswered": []}
    for row in pq.read_table(path).to_pylist():
        year = int_or((row.get("date") or "0")[:4])
        if year < min_year or "<img" in (row.get("question") or ""):
            continue
        q_md = html_to_md(row["question"])
        qs = stats(q_md)
        cands = []
        for a in row.get("answers") or []:
            s, sel = int_or(a.get("pm_score")), str(a.get("selected")) == "True"
            if (sel and s >= 2) or s >= 4:
                cands.append(((sel, s), a, sel, s))
        meta = row.get("metadata") or []
        base = {"source": H4, "site": site, "id": row["qid"],
                "url": meta[0] if meta else f"https://{site}/questions/{row['qid']}",
                "date": row.get("date"), "tags": [], "question": q_md,
                "license": "CC BY-SA 4.0"}
        if not cands:
            out["unanswered"].append({**base, "split": "train"})
            continue
        _, a, sel, s = max(cands, key=lambda c: c[0])
        if "<img" in (a.get("text") or ""):
            continue
        a_md = html_to_md(a["text"])
        if len(a_md) < MIN_ANSWER_CHARS:
            continue
        ast = stats(a_md)
        rec = {**base, "answer": a_md, "a_score": s, "accepted": sel,
               "author": a.get("author"), "q_stats": qs, "a_stats": ast,
               "split": "val" if is_val(site, row["qid"]) else "train"}
        rec["route"] = route(qs, ast)
        out[rec["route"]].append(rec)
    return out


def list_shards(repo, prefix):
    files = HfApi().list_repo_files(repo, repo_type="dataset")
    return sorted(f for f in files if f.startswith(prefix) and f.endswith(".parquet"))


def job(repo, fname, site, min_year, kind, so_filter, cache, delete_after):
    path = hf_hub_download(repo, fname, repo_type="dataset", cache_dir=cache)
    res = process_h4(path, site, min_year) if kind == "h4" else \
        process_2025(path, site, min_year, so_filter)
    if delete_after:  # Stack Overflow shards are huge; don't keep them
        os.remove(os.path.realpath(path))
    return site, fname, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/se")
    ap.add_argument("--cache", default="data/raw/hf")
    ap.add_argument("--sites", default="", help="comma list to limit sites")
    ap.add_argument("--stackoverflow", action="store_true", help="also stream-filter stackoverflow.com")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 4))
    args = ap.parse_args()

    only = set(filter(None, args.sites.split(",")))
    jobs = []
    for site, y in SITES_2025.items():
        if not only or site in only:
            jobs += [(SE25, f, site, y, "2025", False, args.cache, False)
                     for f in list_shards(SE25, site + "/")]
    for site, y in SITES_H4.items():
        if not only or site in only:
            jobs += [(H4, f, site, y, "h4", False, args.cache, False)
                     for f in list_shards(H4, f"data/{site}/")]
    if args.stackoverflow:
        jobs += [(SE25, f, "stackoverflow.com", 2016, "2025", True, args.cache, True)
                 for f in list_shards(SE25, "stackoverflow.com/")]
    print(f"{len(jobs)} shards, {args.workers} workers", flush=True)

    os.makedirs(args.out, exist_ok=True)
    fhs = {k: open(Path(args.out) / f"{k}.jsonl", "w") for k in ("quick", "big", "unanswered")}
    counts = {}
    with ProcessPoolExecutor(args.workers) as ex:
        futs = [ex.submit(job, *j) for j in jobs]
        for i, fu in enumerate(as_completed(futs), 1):
            try:
                site, fname, res = fu.result()
            except Exception as e:  # keep going; report at the end
                print(f"FAILED shard: {e!r}", file=sys.stderr, flush=True)
                continue
            c = counts.setdefault(site, {"quick": 0, "big": 0, "unanswered": 0, "val": 0})
            for k, recs in res.items():
                for r in recs:
                    fhs[k].write(json.dumps(r, ensure_ascii=False) + "\n")
                    c[k] += 1
                    c["val"] += r["split"] == "val"
            print(f"[{i}/{len(jobs)}] {fname}", flush=True)
    for f in fhs.values():
        f.close()

    # Guarantee a minimum validation size per site (deterministic top-up).
    for k in ("quick", "big"):
        p = Path(args.out) / f"{k}.jsonl"
        recs = [json.loads(l) for l in open(p)]
        by_site = {}
        for r in recs:
            by_site.setdefault(r["site"], []).append(r)
        for site, rs in by_site.items():
            nval = sum(r["split"] == "val" for r in rs)
            need = min(VAL_MIN, len(rs) // 5) - nval
            for r in sorted((r for r in rs if r["split"] == "train"),
                            key=lambda r: hashlib.sha1(str(r["id"]).encode()).hexdigest())[:max(0, need)]:
                r["split"] = "val"
        with open(p, "w") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {}
    for k in ("quick", "big"):
        for l in open(Path(args.out) / f"{k}.jsonl"):
            r = json.loads(l)
            s = summary.setdefault(r["site"], {"quick": 0, "big": 0, "val": 0})
            s[k] += 1
            s["val"] += r["split"] == "val"
    for site, c in counts.items():
        summary.setdefault(site, {"quick": 0, "big": 0, "val": 0})["unanswered"] = c["unanswered"]
    json.dump(summary, open(Path(args.out) / "summary.json", "w"), indent=1)
    print(f"{'site':40s} {'quick':>7s} {'big':>7s} {'val':>6s} {'unans':>7s}")
    for site, c in sorted(summary.items()):
        print(f"{site:40s} {c['quick']:7d} {c['big']:7d} {c['val']:6d} {c.get('unanswered',0):7d}")


if __name__ == "__main__":
    main()
