#!/usr/bin/env python3
"""Delphyn v0.2: fine-tune the candidate embedders on the knowledge packs (then embed_packs + embed_bench test them).

Training pairs: every grounded teacher question of the TRAIN split (data/v02/gen/questions-*.jsonl) with the passage
it was written from; one hard negative per pair (the best keyword-search hit that isn't that passage, same pack).
Held-out passages never appear (the teacher split is per passage), so the bench's two test sets stay unseen.
Loss: in-batch negatives + the hard negative (CachedMultipleNegativesRankingLoss: big batch, small GPU).
Saves data/v02/emb-ft/<model>/ and registers it for embed_packs.py / embed_bench.py as "<model>-ft".
Prints "done finetune".

Usage: envs-v02/bin/python scripts/v02/embed_finetune.py [--models arctic-xs,arctic-s,e5-small,gemma-300m]
"""
import argparse
import json
import random
import re
import sqlite3
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts/v02"))
import embed_packs as E  # noqa: E402

GEN = ROOT / "data/v02/gen"
FT = ROOT / "data/v02/emb-ft"
# per model: epochs, learning rate, batch (in-batch negatives), cached loss mini-batch
# (cached loss everywhere: the laptop GPU has 8 GB; the big batch keeps its many in-batch negatives)
HP = {"arctic-xs": (3, 5e-5, 128, 16), "arctic-s": (3, 4e-5, 128, 16), "e5-small": (3, 4e-5, 128, 16),
      "gemma-300m": (2, 2e-5, 64, 4)}


def pairs():
    rows, seen = [], set()
    for f in sorted(GEN.glob("questions-*.jsonl")):
        for l in open(f):
            r = json.loads(l)
            if r.get("split") == "train" and r.get("usable") and r.get("grounded") and r.get("question"):
                k = (r["question"].strip().lower(), r["passage_id"])
                if k not in seen:
                    seen.add(k)
                    rows.append(r)
    return rows


def real_pairs():
    """Realistic search queries written for TRAIN-split passages (gen_real_queries.py --split train); the held-out
    set (real_queries.jsonl) is the test and is never trained on."""
    f = GEN / "real_queries-train.jsonl"
    return [{"question": r["query"], "pack": r["pack"], "passage_id": int(r["passage_id"])}
            for r in map(json.loads, open(f))] if f.exists() else []


def hard_negative(db, q, gold):
    words = re.findall(r"[A-Za-z0-9_.-]{3,}", q)[:16]
    m = " OR ".join(f'"{w}"' for w in words) or '"linux"'
    for (pid,) in db.execute("SELECT rowid FROM passages_fts WHERE passages_fts MATCH ? ORDER BY bm25(passages_fts, 5, 1) "
                             "LIMIT 8", (m,)):
        if pid != gold:
            return pid
    return None


def main():
    from datasets import Dataset
    from sentence_transformers import SentenceTransformerTrainer, SentenceTransformerTrainingArguments, losses
    from sentence_transformers.training_args import BatchSamplers

    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(HP))
    ap.add_argument("--data", default="teacher", choices=["teacher", "real", "both"],
                    help="teacher questions, realistic queries (real_queries-train.jsonl), or both")
    a = ap.parse_args()
    tag = "" if a.data == "teacher" else f"-{a.data}"  # saved as <model><tag>, benchmarked as <model><tag>-ft
    rows = (pairs() if a.data != "real" else []) + (real_pairs() if a.data != "teacher" else [])
    print(f"{len(rows)} training pairs from the train split ({a.data})", flush=True)
    dbs = {p: sqlite3.connect(E.PACKS / f"{p}.db") for p in E.PACK_NAMES}

    def passage(pack, pid):
        return dbs[pack].execute("SELECT title, text FROM passages WHERE id=?", (pid,)).fetchone()

    trip = []
    for r in rows:
        neg = hard_negative(dbs[r["pack"]], r["question"], r["passage_id"])
        if neg is not None:
            trip.append((r["question"], passage(r["pack"], r["passage_id"]), passage(r["pack"], neg)))
    random.Random(5).shuffle(trip)
    print(f"{len(trip)} triplets (question, passage, keyword look-alike)", flush=True)
    for key in a.models.split(","):
        out = FT / f"{key}{tag}"
        if (out / "config.json").exists():
            print(f"[ft] {key}: already trained", flush=True)
            continue
        ep, lr, bs, mini = HP[key]
        _, qpre, dpre, _ = E.MODELS[key]
        ds = Dataset.from_dict({"anchor": [qpre + q for q, _, _ in trip],
                                "positive": [E.doc_text(dpre, *p) for _, p, _ in trip],
                                "negative": [E.doc_text(dpre, *n) for _, _, n in trip]})
        model = E.load(key).float() if key != "gemma-300m" else E.load(key)  # train small models in fp32 + amp
        loss = (losses.CachedMultipleNegativesRankingLoss(model, mini_batch_size=mini) if mini
                else losses.MultipleNegativesRankingLoss(model))
        args = SentenceTransformerTrainingArguments(
            output_dir=str(FT / f"{key}{tag}.run"), num_train_epochs=ep, per_device_train_batch_size=bs, learning_rate=lr,
            warmup_ratio=0.1, bf16=True, batch_sampler=BatchSamplers.NO_DUPLICATES, logging_steps=20,
            save_strategy="no", report_to=[], seed=5, dataloader_drop_last=True)
        t0 = time.time()
        SentenceTransformerTrainer(model=model, args=args, train_dataset=ds, loss=loss).train()
        model.save(str(out))
        (out / "delphyn_ft.json").write_text(json.dumps({"base": E.MODELS[key][0], "pairs": len(trip), "epochs": ep,
                                                         "lr": lr, "batch": bs}))
        print(f"[ft {time.strftime('%H:%M:%S')}] {key}: trained in {(time.time() - t0) / 60:.1f} min -> {out}", flush=True)
        del model, loss
        torch.cuda.empty_cache()
    print("done finetune", flush=True)


if __name__ == "__main__":
    main()
