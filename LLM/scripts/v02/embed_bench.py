#!/usr/bin/env python3
"""Delphyn v0.2: pick the embedding model by a retrieval test on the knowledge packs.

Every held-out teacher question (data/v02/gen/questions-*.jsonl, split "heldout", grounded) was written from one
known pack passage; a retriever scores a hit when that passage comes back. Compared, per pack and over all packs:
  bm25           FTS5 keyword search already in the packs (no model, the baseline)
  <model>        each candidate embedder (data/v02/emb/<model>/<pack>.npy from embed_packs.py), fp16 vectors
  <model>+bm25   both, fused by reciprocal rank (what the device would run)
  <model>@int8   the same vectors stored as int8 (4x smaller than fp32, 2x smaller than fp16), for the device
Measures: recall@1/5/10 (exact passage), MRR@10, query encoding speed, vector bytes per passage.
Writes data/v02/emb/bench.json and docs/v0.2/EMBEDDER_BENCH.md. Prints "done bench".

Usage: envs-v02/bin/python scripts/v02/embed_bench.py
"""
import json
import re
import sqlite3
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts/v02"))
import embed_packs as E  # noqa: E402

GEN = ROOT / "data/v02/gen"
DOC = ROOT / "docs/v0.2/EMBEDDER_BENCH.md"
K = 10


def question_sets():
    """teacher: held-out teacher questions (written reading the passage); real: realistic user-typed queries
    (gen_real_queries.py). Each item: (pack, passage_id, text)."""
    sets = {"teacher": []}
    for f in sorted(GEN.glob("questions-*.jsonl")):
        for l in open(f):
            r = json.loads(l)
            if r.get("split") == "heldout" and r.get("usable") and r.get("grounded") and r.get("question"):
                sets["teacher"].append((r["pack"], r["passage_id"], r["question"]))
    real = GEN / "real_queries.jsonl"
    if real.exists():
        sets["real"] = [(r["pack"], r["passage_id"], r["query"]) for r in map(json.loads, open(real))]
    return sets


def bm25(pack, q, n=50):
    db = sqlite3.connect(E.PACKS / f"{pack}.db")
    words = re.findall(r"[A-Za-z0-9_.-]{3,}", q)[:16]
    m = " OR ".join(f'"{w}"' for w in words) or '"linux"'
    return [r[0] for r in db.execute("SELECT rowid FROM passages_fts WHERE passages_fts MATCH ? "
                                     "ORDER BY bm25(passages_fts, 5, 1) LIMIT ?", (m, n))]


def int8(v):
    """Symmetric per-vector int8 (what the pack would store), returned dequantized for scoring."""
    s = np.abs(v).max(axis=1, keepdims=True) / 127.0
    return (np.round(v / s).astype(np.int8).astype(np.float32) * s)


def rrf(*lists, k=60):
    sc = defaultdict(float)
    for lst in lists:
        for r, x in enumerate(lst):
            sc[x] += 1.0 / (k + r + 1)
    return [x for x, _ in sorted(sc.items(), key=lambda t: -t[1])]


def metrics(ranks):
    n = len(ranks)
    return {"n": n, **{f"r@{k}": round(sum(r is not None and r < k for r in ranks) / n, 3) for k in (1, 5, 10)},
            "mrr@10": round(sum(1 / (r + 1) for r in ranks if r is not None and r < K) / n, 3)}


def rank_of(lst, gold):
    try:
        return lst.index(gold)
    except ValueError:
        return None


def main():
    sets = question_sets()
    print({k: len(v) for k, v in sets.items()}, "questions", flush=True)
    items = [(name, *x) for name, xs in sets.items() for x in xs]  # (set, pack, pid, text)
    ranks = defaultdict(list)  # (method, set, scope) -> ranks; scope = pack name or "all"
    lex = [bm25(p, t) for _, p, _, t in items]
    for n, (sname, p, gold, _) in enumerate(items):
        ranks[("bm25", sname, p)].append(rank_of(lex[n], gold))
    info = {}
    for key, (repo, qpre, _, _) in E.MODELS.items():
        if not (E.OUT / key / "core.npy").exists():
            print(f"[bench] {key}: packs not embedded yet, skipped", flush=True)
            continue
        model = E.load(key)
        model.encode([qpre + t for *_, t in items[:128]], batch_size=64, show_progress_bar=False)  # warm-up
        torch.cuda.synchronize()
        t1 = time.time()
        qv = model.encode([qpre + t for *_, t in items], batch_size=64, normalize_embeddings=True,
                          convert_to_numpy=True, show_progress_bar=False).astype(np.float32)
        qps = len(items) / (time.time() - t1)
        del model
        torch.cuda.empty_cache()
        vec = {p: np.load(E.OUT / key / f"{p}.npy").astype(np.float32) for p in E.PACK_NAMES}
        ids = {p: np.load(E.OUT / key / f"{p}.ids.npy") for p in E.PACK_NAMES}
        v8 = {p: int8(vec[p]) for p in E.PACK_NAMES}
        allv = np.concatenate([vec[p] for p in E.PACK_NAMES])
        allk = [(p, int(x)) for p in E.PACK_NAMES for x in ids[p]]
        for n, (sname, p, gold, _) in enumerate(items):
            top = ids[p][np.argsort(-(vec[p] @ qv[n]))[:50]].tolist()
            top8 = ids[p][np.argsort(-(v8[p] @ qv[n]))[:50]].tolist()
            ranks[(key, sname, p)].append(rank_of(top, gold))
            ranks[(f"{key}@int8", sname, p)].append(rank_of(top8, gold))
            ranks[(f"{key}+bm25", sname, p)].append(rank_of(rrf(top, lex[n]), gold))
            ga = [allk[j] for j in np.argsort(-(allv @ qv[n]))[:K]]
            ranks[(key, sname, "all")].append(rank_of(ga, (p, gold)))
        info[key] = {"repo": repo if not repo.startswith("/") else "fine-tuned: data/v02/emb-ft/" + key[:-3],
                     "dim": int(allv.shape[1]), "query_per_s": round(qps, 1),
                     "int8_bytes_per_passage": int(allv.shape[1]) + 4}
        print(f"[bench] {key}: {info[key]}", flush=True)
    res = {"sets": {k: len(v) for k, v in sets.items()}, "packs": sorted({p for _, p, _, _ in items}),
           "models": info, "results": {}}
    for (m, sname, scope), rs in sorted(ranks.items()):
        res["results"].setdefault(m, {}).setdefault(sname, {})[scope] = metrics(rs)
    for m, d in res["results"].items():  # pooled over packs (each question searched in its own pack)
        for sname in d:
            d[sname]["pooled"] = metrics([r for (mm, ss, sc), rs in ranks.items() if mm == m and ss == sname
                                          and sc != "all" for r in rs])
    (E.OUT / "bench.json").write_text(json.dumps(res, indent=1))
    write_doc(res)
    print(json.dumps({m: {s: d[s]["pooled"] for s in d} for m, d in res["results"].items()}), flush=True)
    print("done bench", flush=True)


def write_doc(res):
    R = res["results"]
    L = ["# Delphyn v0.2: embedding model test", "",
         "A hit means the exact passage a question was written from came back (its neighbouring chunks don't count, "
         "so these numbers are a floor). Each question is searched in its own pack, as the device does after picking "
         "the pack. `+bm25` fuses the embedder with the packs' keyword index by reciprocal rank; `@int8` stores the "
         "vectors in 8 bits; `-ft` is the model fine-tuned on the teacher's training questions (`embed_finetune.py`; "
         "the test passages are never trained on). Generated by `scripts/v02/embed_bench.py`.", "",
         "Test sets: **teacher** = held-out teacher questions, written while reading the passage (they reuse its "
         "words, which flatters keyword search); **real** = short user-typed queries written by a different model "
         "without the passage in view (`gen_real_queries.py`), the better guide to real use.", ""]
    for sname in sorted(res["sets"], key=lambda x: x != "real"):
        ms = [m for m in R if sname in R[m]]
        order = sorted(ms, key=lambda m: -R[m][sname]["pooled"]["mrr@10"])
        L += [f"## {sname} ({res['sets'][sname]} questions)", "",
              "| Method | recall@1 | recall@5 | recall@10 | MRR@10 | " + " | ".join(res["packs"]) + " (r@5) |",
              "|---|---|---|---|---|" + "---|" * len(res["packs"])]
        for m in order:
            p = R[m][sname]["pooled"]
            L.append(f"| {m} | {p['r@1']:.2f} | {p['r@5']:.2f} | {p['r@10']:.2f} | {p['mrr@10']:.2f} | "
                     + " | ".join(f"{R[m][sname][s]['r@5']:.2f}" if s in R[m][sname] else "—" for s in res["packs"]) + " |")
        L += ["", "Searching all packs at once (no pack routing), recall@10: "
              + ", ".join(f"{m} {R[m][sname]['all']['r@10']:.2f}" for m in order if "all" in R[m][sname]) + ".", ""]
    L += ["| Model | from | dim | int8 bytes/passage | queries/s (laptop RTX 5070) |", "|---|---|---|---|---|"]
    for k, i in res["models"].items():
        L.append(f"| {k} | {i['repo']} | {i['dim']} | {i['int8_bytes_per_passage']} | {i['query_per_s']} |")
    DOC.write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
