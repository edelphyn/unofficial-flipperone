#!/usr/bin/env python3
"""Delphyn v0.2: find near-duplicate teacher questions (so the training set doesn't repeat itself).

Embeds every usable question in data/v02/gen/questions-*.jsonl with stock EmbeddingGemma 300M (the deduplication embedder;
query prompt) and groups questions whose cosine similarity is >= --threshold (default 0.92). In each group the
first question (file order) is kept; the others are marked duplicates. Held-out and train questions are compared
too: a train question that near-duplicates a held-out one is marked "leak" (it would let the test set into training).
Output: data/v02/gen/dedupe.jsonl {pack, passage_id, question, split, dup_of (question) | null, sim, leak}.
Prints a few example pairs and "done dedupe". Runs on a GPU machine (envs-v02).

Usage: envs-v02/bin/python scripts/v02/dedupe_questions.py [--threshold 0.92]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts/v02"))
GEN = ROOT / "data/v02/gen"
OUT = GEN / "dedupe.jsonl"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threshold", type=float, default=0.92)
    ap.add_argument("--device", default="cuda", help="cpu when the GPU is busy (300M embedder: minutes on a CPU)")
    a = ap.parse_args()
    import check_questions
    import embed_packs
    from sentence_transformers import SentenceTransformer
    qs = check_questions.questions()
    repo, qpre, _, max_len = embed_packs.MODELS["gemma-300m"]
    model = SentenceTransformer(repo, device=a.device)
    model.max_seq_length = max_len
    v = model.encode([qpre + q["question"] for q in qs], batch_size=128, normalize_embeddings=True,
                     convert_to_numpy=True, show_progress_bar=True).astype(np.float32)
    n = len(qs)
    dup = [None] * n
    sim_of = [0.0] * n
    for i in range(n):  # blocks of the similarity matrix; earlier questions win
        if dup[i] is not None:
            continue
        s = v[i + 1:] @ v[i]
        for j in np.nonzero(s >= a.threshold)[0]:
            k = i + 1 + int(j)
            if dup[k] is None:
                dup[k], sim_of[k] = i, float(s[j])
    leak = 0
    with open(OUT, "w") as f:
        for k, q in enumerate(qs):
            d = dup[k]
            lk = d is not None and q.get("split") != qs[d].get("split")
            leak += lk
            f.write(json.dumps({"pack": q["pack"], "passage_id": str(q["passage_id"]), "question": q["question"],
                                "split": q.get("split"), "dup_of": qs[d]["question"] if d is not None else None,
                                "sim": round(sim_of[k], 3), "leak": lk}, ensure_ascii=False) + "\n")
    nd = sum(d is not None for d in dup)
    print(f"{n} questions; {nd} near-duplicates at >= {a.threshold} ({nd / n:.1%}); {leak} cross train/held-out", flush=True)
    for k in [k for k in range(n) if dup[k] is not None][:8]:
        print(f"  {sim_of[k]:.3f}  {qs[k]['question'][:70]!r}  ~  {qs[dup[k]]['question'][:70]!r}", flush=True)
    print("done dedupe", flush=True)


if __name__ == "__main__":
    main()
