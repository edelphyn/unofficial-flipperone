#!/usr/bin/env python3
"""Delphyn v0.2: assemble the training mix and the public dataset from every generated and checked example.

  1. gather  (--sync) every machine's data/v02/train/*.jsonl onto this machine (newer local copies are kept)
  2. checks  the cheap checks again with today's code (gen_task_data.py), then the other-family checks: an example
             is kept only if every check of it says keep (check-task-*, check-rag-*, check-longdoc-*); code only if
             its tests passed in the lab sandbox (verify_code.py); long logs only if their known facts are in it
  3. privacy the private pattern list (~/.config/flipper-publish/deny_patterns, the same one publish_code.py
             uses): an example that matches is dropped, never published (user, 2026-12-13: the scan drops, it
             doesn't block)
  4. dedupe  the same user message at most 3 times (different answers to one question are useful variety; more
             would over-train it)
  5. split   3% of each area (by hash; at least 20) is held out for the per-skill evaluation
  6. balance no area is more than 20% of a mix (user, 2026-12-13: the small skills must not be drowned out);
             what is over the cap is kept in the dataset as split "extra" (not trained)
  7. write   data/v02/sft/standard.jsonl                  every non-long-context model
             data/v02/sft/indian-<K>k.jsonl              the long-context (Indian) models: standard + long documents,
                                                          each long_docqa rendered to fit K tokens
             data/v02/sft/heldout.jsonl
             data/v02/dataset/data/<split>.jsonl + README.md   the merged public dataset (all areas, with area,
                                                          writer, checker, license, attribution and split per example)
Every example keeps the licence of what it contains: knowledge-base answers and long documents carry their source
passages' licence; Flipper basics are built on the Flipper Zero firmware docs (GPL-3.0) and the Flipper One MCU
firmware docs (MIT); everything else is text written by the open teacher models (released as Apache-2.0).
Prints counts per area and "done assemble".

  envs/train/bin/python scripts/v02/assemble.py [--sync] [--cap 0.20]
"""
import argparse
import glob
import hashlib
import json
import re
import sqlite3
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/v02"))
TRAIN = ROOT / "data/v02/train"
PACKS = ROOT / "data/v02/packs"
SFT = ROOT / "data/v02/sft"
DS = ROOT / "data/v02/dataset"
DENY = Path.home() / ".config/flipper-publish/deny_patterns"
SSH = Path.home() / "flipper-one-llm/scripts/remote/ssh_config"
INDIAN_CTX = [128, 256]  # thousands of tokens: the 4/8/16 GB Indians train at 128K, Ultra Indian at 256K
AREA = {"rag_do": "rag", "rag_teach": "rag", "rag_not_covered": "rag", "rag_unanswerable": "rag",
        "cmd_do": "commands", "cmd_teach": "commands", "cmd_explain": "commands", "flipper": "flipper", "logs": "logs", "phish": "phishing",
        "secdb": "security_lookup", "ham": "ham_radio", "chat": "chat", "code_python": "code", "code_rust": "code",
        "code_c": "code", "long_docqa": "long_document", "long_logs": "long_document", "long_summary": "long_document"}
FLIPPER_LIC = ("GPL-3.0-or-later; MIT", "Built on the Flipper Zero firmware documentation (Flipper Devices, GPL-3.0) and the "
               "Flipper One MCU firmware documentation (Flipper Devices, MIT)")


def h(s):
    return int(hashlib.sha1(s.encode()).hexdigest()[:8], 16)


def sync():
    for host in ("mac", "laptop", "spark"):
        r = subprocess.run(["rsync", "-a", "--update", "--include=*.jsonl", "--exclude=*", "-e", f"ssh -F {SSH}",
                            f"{host}:flipper-one-v02/data/v02/train/", str(TRAIN) + "/"], capture_output=True, text=True)
        print(f"[gather] {host}: {'ok' if r.returncode == 0 else r.stderr.strip()[-200:]}", flush=True)


def checks():
    """id -> list of (checker, keep) from every other-family check file."""
    out = defaultdict(list)
    for f in glob.glob(str(TRAIN / "check-*.jsonl")):
        for l in open(f):
            try:
                r = json.loads(l)
            except ValueError:
                continue
            if "error" not in r and "keep" in r:
                out[r["id"]].append((r.get("checker", "?"), bool(r["keep"])))
    return out


def passage_license(cache, pack, pid):
    key = (pack, str(pid))
    if key not in cache:
        db = sqlite3.connect(f"file:{PACKS / f'{pack}.db'}?mode=ro", uri=True)
        row = db.execute("SELECT license, attribution, source FROM passages WHERE id = ?", (pid,)).fetchone()
        cache[key] = row or ("see pack", "", "")
    return cache[key]


def source_license(cache, src):
    if src not in cache:
        cache[src] = ("see pack", src)
        for db in PACKS.glob("*.db"):
            row = sqlite3.connect(f"file:{db}?mode=ro", uri=True).execute(
                "SELECT license, attribution FROM sources WHERE id = ?", (src,)).fetchone()
            if row:
                cache[src] = row
                break
    return cache[src]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sync", action="store_true")
    ap.add_argument("--cap", type=float, default=0.20)
    a = ap.parse_args()
    if a.sync:
        sync()
    import gen_task_data as T
    import gen_longdoc_data as L
    recheck = {"flipper": T.flipper_check, "logs": T.logs_check, "phish": T.phish_check, "secdb": T.secdb_check,
               "ham": T.ham_check, "chat": T.chat_check}
    ck = checks()
    deny = [re.compile(p, re.I) for p in (DENY.read_text().splitlines() if DENY.exists() else [])
            if p.strip() and not p.startswith("#")]
    if not deny:
        sys.exit("private pattern list missing: refusing to build a publishable dataset without the privacy scan")
    stats = defaultdict(Counter)
    ex, lic_cache, src_cache, longdoc = [], {}, {}, []

    def take(r, area, kind, messages, license_, attribution, teacher, need_check=True):
        cs = ck.get(r["id"], [])
        if need_check and not cs:
            stats[area]["unchecked"] += 1
            return
        if cs and not all(k for _, k in cs):
            stats[area]["checker rejected"] += 1
            return
        text = json.dumps(messages, ensure_ascii=False)
        if any(p.search(text) for p in deny):
            stats[area]["privacy scan"] += 1
            return
        rec = {"id": r["id"], "area": area, "task": kind, "teacher": teacher,
               "checker": ",".join(sorted({c for c, _ in cs})) or ("lab tests" if area == "code" else "automatic checks"),
               "license": license_, "attribution": attribution, "messages": messages}
        (longdoc if area == "long_document" else ex).append(rec)
        stats[area]["kept"] += 1

    files = sorted(f for f in glob.glob(str(TRAIN / "*.jsonl")) if not Path(f).name.startswith("check-"))
    for f in files:
        name = Path(f).name
        for l in open(f):
            try:
                r = json.loads(l)
            except ValueError:
                continue
            kind = r.get("task", "")
            area = AREA.get(kind)
            if not area:
                continue
            teacher = r.get("teacher", "")
            gen = f"Written by {teacher}" if teacher else "Generated"
            if kind == "long_docqa":
                if r.get("ok"):
                    lic = source_license(src_cache, r.get("source", ""))
                    longdoc.append({"_docqa": r, "id": r["id"], "area": area, "task": kind, "teacher": "",
                                    "checker": "checked as a RAG answer", "license": lic[0], "attribution": lic[1]})
                    stats[area]["kept"] += 1
                continue
            if "messages" not in r:
                continue
            msgs = r["messages"]
            if name.startswith("task-"):
                if area == "code":
                    if r.get("ok") is not True:
                        stats[area]["tests failed or not run"] += 1
                        continue
                    take(r, area, kind, msgs, "Apache-2.0", gen + "; tests passed in the lab sandbox", teacher, need_check=False)
                    continue
                ok, _ = recheck[kind]({"check": r["check"]}, T.clean(msgs[2]["content"]))
                if not ok:
                    stats[area]["automatic check"] += 1
                    continue
                msgs = [msgs[0], msgs[1], {"role": "assistant", "content": T.clean(msgs[2]["content"])}]
                lic = FLIPPER_LIC if kind == "flipper" else ("Apache-2.0", gen)
                take(r, area, kind, msgs, lic[0], lic[1] if kind != "flipper" else f"{lic[1]}; {gen}", teacher)
            elif not r.get("ok"):
                stats[area]["automatic check"] += 1
            elif name.startswith("rag-"):
                pl, pa, _ = passage_license(lic_cache, r["pack"], r["passage_id"])
                take(r, area, kind, msgs, pl, f"{pa}; {gen}", teacher)
            elif name.startswith("cmd-"):
                take(r, area, kind, msgs, "Apache-2.0", f"{gen}, from real command output in an isolated lab",
                     teacher, need_check=False)
            elif kind == "long_summary":
                sl = source_license(src_cache, r.get("source", ""))
                take(r, area, kind, msgs, sl[0], f"{sl[1]}; {gen}", teacher)
            elif kind == "long_logs":
                take(r, area, kind, msgs, "Apache-2.0", gen + "; generated log with known facts", teacher, need_check=False)

    # dedupe on the user message
    seen, uniq = Counter(), []
    for r in ex:
        k = re.sub(r"\s+", " ", r["messages"][1]["content"]).strip().lower()
        if seen[k] >= 3:
            stats[r["area"]]["duplicate"] += 1
            stats[r["area"]]["kept"] -= 1
            continue
        seen[k] += 1
        uniq.append(r)
    ex = uniq

    # split: 3% of each area held out (at least 20)
    by_area = defaultdict(list)
    for r in ex:
        by_area[r["area"]].append(r)
    for area, rs in by_area.items():
        # by the question's text, so copies of one question never sit on both sides (no eval leak)
        q = lambda r: h(re.sub(r"\s+", " ", r["messages"][1]["content"]).strip().lower())  # noqa: E731
        rs.sort(key=q)
        n_hold = max(20, round(0.03 * len(rs)))
        cut = q(rs[n_hold - 1]) if len(rs) >= n_hold else None
        for r in rs:
            r["split"] = "heldout" if cut is not None and q(r) <= cut else "train"
    # balance: no area over the cap of the standard mix
    train = [r for r in ex if r["split"] == "train"]
    cap = int(a.cap * len(train))
    counts = Counter(r["area"] for r in train)
    for area, n in counts.items():
        if n > cap:
            rs = sorted((r for r in train if r["area"] == area), key=lambda r: h("cap" + r["id"]))
            for r in rs[cap:]:
                r["split"] = "extra"
    standard = [r for r in ex if r["split"] == "train"]

    # long documents (Indian models only): long_docqa rendered for each context
    dbs = {}
    SFT.mkdir(parents=True, exist_ok=True)
    DS.joinpath("data").mkdir(parents=True, exist_ok=True)
    slim = lambda r: {k: v for k, v in r.items() if not k.startswith("_")}  # noqa: E731
    for k in INDIAN_CTX:
        rows = []
        for r in longdoc:
            if "_docqa" in r:
                rec = r["_docqa"]
                if rec.get("split") == "heldout":
                    continue
                msgs, n = L.render(rec, k * 1000, dbs)
                if any(p.search(json.dumps(msgs, ensure_ascii=False)) for p in deny):
                    continue
                rows.append({**slim(r), "messages": msgs, "split": "train", "tokens": n})
            elif r["messages"] and (r.get("tokens") or 0) <= k * 1000:
                rows.append({**r, "split": "train"})
        with open(SFT / f"indian-{k}k.jsonl", "w") as f:
            for r in standard + rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[assemble] indian-{k}k: {len(standard)} standard + {len(rows)} long-document examples", flush=True)
    with open(SFT / "standard.jsonl", "w") as f:
        for r in standard:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(SFT / "heldout.jsonl", "w") as f:
        for r in ex:
            if r["split"] == "heldout":
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    # the public dataset: every kept example, long documents as rendered for 128K
    for split in ("train", "heldout", "extra"):
        with open(DS / "data" / f"{split}.jsonl", "w") as f:
            for r in ex:
                if r["split"] == split:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            if split == "train":
                for line in open(SFT / "indian-128k.jsonl"):
                    r = json.loads(line)
                    if r["area"] == "long_document":
                        f.write(line)
    areas = sorted(stats)
    print("\n| Area | kept | trained | held out | over the cap | dropped |")
    print("|---|---|---|---|---|---|")
    table = []
    for ar in areas:
        st = stats[ar]
        tr = sum(1 for r in standard if r["area"] == ar)
        ho = sum(1 for r in ex if r["area"] == ar and r["split"] == "heldout")
        xt = sum(1 for r in ex if r["area"] == ar and r["split"] == "extra")
        dropped = ", ".join(f"{k} {v}" for k, v in st.items() if k != "kept" and v)
        line = f"| {ar} | {st['kept']} | {tr} | {ho} | {xt} | {dropped or '-'} |"
        print(line)
        table.append(line)
    (DS / "STATS.md").write_text("| Area | kept | trained | held out | over the cap | dropped |\n|---|---|---|---|---|---|\n"
                                 + "\n".join(table) + "\n")
    print(f"\nstandard mix: {len(standard)} examples", flush=True)
    print("done assemble", flush=True)


if __name__ == "__main__":
    main()
