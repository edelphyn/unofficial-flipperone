#!/usr/bin/env python3
"""A/B: re-run a stratified sample of Inkling's generated prompts with Laguna S 2.1 as teacher
(and tool simulator), same pipeline and acceptance checks as gen_tool_data.py, lab mode on.

  envs/train/bin/python scripts/laguna_ab.py --url http://127.0.0.1:8091 --n 30 \
      --out runs/validate/ab_laguna.jsonl
Each output record carries "source_id" = the Inkling sample it mirrors, so both can be validated
and compared side by side. Resumable.
"""
import argparse
import concurrent.futures as cf
import json
import random
import sys
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tools"))
sys.argv, _argv = sys.argv[:1], sys.argv
import gen_tool_data as G  # noqa: E402
import shell_tools  # noqa: E402
sys.argv = _argv
lock = threading.Lock()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8091")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--src", default=str(ROOT / "data/gen/genfull.jsonl"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-thinking", action="store_true")
    a = ap.parse_args()
    if not a.no_thinking:
        G.EXTRA_TEMPLATE_KW["enable_thinking"] = True
    G.LAB.update(on=True, ex=shell_tools.PodmanExec())
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["source_id"] for l in out.open()} if out.exists() else set()

    by_cat = defaultdict(list)
    for line in open(a.src):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        by_cat[r["category"]].append(r)
    rng = random.Random(7)
    picks = []
    cats = sorted(by_cat)
    while len(picks) < a.n and any(by_cat.values()):
        for c in cats:
            if by_cat[c] and len(picks) < a.n:
                picks.append(by_cat[c].pop(rng.randrange(len(by_cat[c]))))
    todo = [r for r in picks if r["id"] not in done]
    print(f"A/B: {len(todo)} prompts ({len(done)} done)", flush=True)
    stats = Counter()

    def work(r):
        user = next(m["content"] for m in r["messages"] if m["role"] == "user")
        t0 = time.time()
        try:
            rec, err = G.rollout(a.url, r["category"], user)
        except Exception as e:  # noqa: BLE001
            rec, err = None, f"exception {type(e).__name__}: {e}"
        with lock:
            stats["ok" if rec else "rejected"] += 1
            row = {"source_id": r["id"], "category": r["category"], "seconds": round(time.time() - t0, 1)}
            if rec:
                row.update(rec)
                row["id"] = r["id"] + ":laguna"
            else:
                row.update(id=r["id"] + ":laguna", error=err)
            with out.open("a") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"[{sum(stats.values())}/{len(todo)}] {dict(stats)} {r['category']}: "
                  f"{'OK' if rec else err} ({row['seconds']} s)", flush=True)

    with cf.ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(work, todo))
    print("done", dict(stats), flush=True)


if __name__ == "__main__":
    main()
