#!/usr/bin/env python3
"""Delphyn v0.2: realistic search queries for the embedder test (short, vague, user-typed; not copied from the text).

The teacher questions (gen_questions.py) are written while reading the passage, so they reuse its words and flatter
keyword search. These are written in three steps by a different model (Laguna S 2.1, not the question writer):
  1. with the passage: describe the situation of a user who needs it, in everyday words, no terms from the passage
  2. WITHOUT the passage: type what that user would type into the assistant (3-12 words, casual)
  3. with the passage: does it actually answer that query? (kept only if yes)
Default: held-out passages only (the test set; the embedder fine-tune never trains on them). --split train writes
a separate set from training passages (real_queries-train.jsonl) for a later retrieval fine-tune or reranker.
Output: data/v02/gen/real_queries.jsonl {pack, passage_id, source, situation, query}. Prints "done real".

Usage: envs/train/bin/python scripts/v02/gen_real_queries.py [--n 400] [--model laguna-s-2.1]
"""
import argparse
import json
import random
import sqlite3
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts/v02"))
import llm_server  # noqa: E402

GEN = ROOT / "data/v02/gen"
PACKS = ROOT / "data/v02/packs"
OUT = GEN / "real_queries.jsonl"

SITUATION = """Here is a passage from the documentation a handheld Linux computer's assistant can search:
<passage title="{title}">
{text}
</passage>

Describe, in one or two sentences, a concrete situation of a person who would need this passage: what they are \
doing and what went wrong or what they want. Use everyday words; do NOT use the passage's technical terms, \
option names, function names or exact phrases. Reply with the situation only."""

QUERY = """You are this person: {situation}

Type the message you would send to your device's assistant to get help. Write it the way people really type: \
3 to 12 words, casual, often lowercase, maybe a missing word. No greeting. Reply with the message only."""

CHECK = """Passage:
<passage title="{title}">
{text}
</passage>

Someone asked: "{query}"

Does this passage contain the information needed to answer them (even if more context would help)? \
Reply with JSON only: {{"answers": true/false}}"""


def passages(split="heldout"):
    seen, out = set(), []
    for f in sorted(GEN.glob("questions-*.jsonl")):
        for l in open(f):
            r = json.loads(l)
            k = (r["pack"], r["passage_id"])
            if r.get("split") == split and r.get("usable") and k not in seen:
                seen.add(k)
                out.append(r)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--model", default="laguna-s-2.1")
    ap.add_argument("--split", default="heldout", choices=["heldout", "train"])
    ap.add_argument("--port", type=int, default=8194)
    a = ap.parse_args()
    out = OUT if a.split == "heldout" else GEN / "real_queries-train.jsonl"
    cands = passages(a.split)
    random.Random(11).shuffle(cands)
    done = {(json.loads(l)["pack"], json.loads(l)["passage_id"]) for l in open(out)} if out.exists() else set()
    tried = GEN / ("real_queries.tried.json" if a.split == "heldout" else "real_queries-train.tried.json")
    skip = set(map(tuple, json.loads(tried.read_text()))) if tried.exists() else set()
    todo = [c for c in cands if (c["pack"], c["passage_id"]) not in done | skip][: max(0, a.n - len(done))]
    print(f"{len(cands)} {a.split} passages; {len(done)} queries done; {len(todo)} to write", flush=True)
    lock = threading.Lock()

    def one(c):
        db = sqlite3.connect(PACKS / f"{c['pack']}.db")
        title, text = db.execute("SELECT title, text FROM passages WHERE id=?", (c["passage_id"],)).fetchone()
        sit, _ = srv.chat([{"role": "user", "content": SITUATION.format(title=title, text=text[:3500])}], max_tokens=1500)
        q, _ = srv.chat([{"role": "user", "content": QUERY.format(situation=sit.strip())}], max_tokens=800, temperature=0.9)
        q = q.strip().strip('"').splitlines()[0].strip() if q.strip() else ""
        ok, _ = srv.chat([{"role": "user", "content": CHECK.format(title=title, text=text[:3500], query=q)}], max_tokens=800, temperature=0.0)
        j = llm_server.first_json(ok) or {}
        return c, sit.strip(), q, bool(j.get("answers")) and 2 <= len(q.split()) <= 20

    with llm_server.Server(a.model, port=a.port, log=GEN / f"real_queries-{a.split}.server.log") as srv, open(out, "a") as f, \
            ThreadPoolExecutor(srv.cfg["slots"]) as ex:
        futs = [ex.submit(one, c) for c in todo]
        kept = 0
        for fu in tqdm(as_completed(futs), total=len(futs), desc="real queries", unit="q", dynamic_ncols=True):
            try:
                c, sit, q, ok = fu.result()
            except Exception as e:  # noqa: BLE001
                print(f"[real] error: {e}", flush=True)
                continue
            with lock:
                if ok:
                    kept += 1
                    f.write(json.dumps({"pack": c["pack"], "passage_id": c["passage_id"], "source": c["source"],
                                        "situation": sit, "query": q}, ensure_ascii=False) + "\n")
                    f.flush()
                else:
                    skip.add((c["pack"], c["passage_id"]))
                    tried.write_text(json.dumps(sorted(skip)))
    print(f"kept {kept} of {len(todo)}", flush=True)
    print("done real", flush=True)


if __name__ == "__main__":
    main()
