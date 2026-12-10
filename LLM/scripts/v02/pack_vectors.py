#!/usr/bin/env python3
"""Delphyn v0.2: put the chosen embedder's vectors into the knowledge packs (docs/v0.2/RAG.md).

Embedder (user, 2026-12-10): EmbeddingGemma 300M fine-tuned on the train split's teacher questions + realistic
queries (gemma-300m-both-ft; stock gemma-300m still selectable), 768 dimensions. The vectors come from
embed_packs.py (data/v02/emb/<model>/<pack>.npy + <pack>.ids.npy, float16, L2-normalized) and are
stored per passage as symmetric int8 with one float scale: the retrieval test measured no loss against float
(EMBEDDER_BENCH.md, "@int8" rows). Table added to each pack:
  vectors(id INTEGER PRIMARY KEY  -- the passage id
          scale REAL              -- value = int8 * scale
          v BLOB)                 -- 768 int8 values
plus meta rows embedder, embedder_dim, embedder_query_prefix, embedder_doc_prefix. Every passage must have a
vector (refuses otherwise, e.g. if the pack changed after embedding). Prints "done vectors".

Usage: envs/train/bin/python scripts/v02/pack_vectors.py [--model gemma-300m-both-ft] [--packs core,code,...]
"""
import argparse
import sqlite3
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts/v02"))
PACKS = ROOT / "data/v02/packs"
EMB = ROOT / "data/v02/emb"
PACK_NAMES = ["core", "code", "net", "radio", "security"]
INFO = {"gemma-300m": ("google/embeddinggemma-300m", "task: search result | query: ", "title: {title} | text: "),
        # chosen 2026-12-10 (user: "do whatever gives the best result"): EmbeddingGemma fine-tuned on the teacher
        # questions + realistic queries of the train split (embed_finetune.py --data both); the model ships with the packs
        "gemma-300m-both-ft": ("delphyn/embeddinggemma-300m-ft (data/v02/emb-ft/gemma-300m-both, base google/embeddinggemma-300m)",
                               "task: search result | query: ", "title: {title} | text: ")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gemma-300m-both-ft")
    ap.add_argument("--packs", default=",".join(PACK_NAMES))
    a = ap.parse_args()
    repo, qpre, dpre = INFO[a.model]
    try:  # the prefixes actually used by embed_packs.py, if it can be imported here
        import embed_packs
        _, qpre, dpre, _ = embed_packs.MODELS[a.model]
    except Exception:  # noqa: BLE001 (torch-free machine: the copy above)
        pass
    for pack in a.packs.split(","):
        vec = np.load(EMB / a.model / f"{pack}.npy").astype(np.float32)
        ids = np.load(EMB / a.model / f"{pack}.ids.npy")
        con = sqlite3.connect(PACKS / f"{pack}.db")
        have = {r[0] for r in con.execute("SELECT id FROM passages")}
        missing = have - set(int(i) for i in ids)
        extra = set(int(i) for i in ids) - have
        if missing or extra:
            sys.exit(f"{pack}: {len(missing)} passages without a vector, {len(extra)} vectors without a passage: "
                     "embed this pack again (embed_packs.py) first")
        scale = np.abs(vec).max(axis=1) / 127.0
        scale[scale == 0] = 1.0
        q = np.round(vec / scale[:, None]).clip(-127, 127).astype(np.int8)
        err = np.abs(q.astype(np.float32) * scale[:, None] - vec).max()
        con.execute("DROP TABLE IF EXISTS vectors")
        con.execute("CREATE TABLE vectors(id INTEGER PRIMARY KEY, scale REAL NOT NULL, v BLOB NOT NULL)")
        con.executemany("INSERT INTO vectors VALUES (?,?,?)",
                        ((int(i), float(s), r.tobytes()) for i, s, r in zip(ids, scale, q)))
        for k, v in (("embedder", repo), ("embedder_dim", str(vec.shape[1])), ("embedder_dtype", "int8 + per-vector scale"),
                     ("embedder_query_prefix", qpre), ("embedder_doc_prefix", dpre)):
            con.execute("INSERT OR REPLACE INTO meta VALUES (?,?)", (k, v))
        con.commit()
        con.execute("VACUUM")
        con.close()
        print(f"{pack}: {len(ids)} vectors ({vec.shape[1]} dims) as int8, max error {err:.4f}, "
              f"{(PACKS / f'{pack}.db').stat().st_size / 1e6:.0f} MB", flush=True)
    print("done vectors", flush=True)


if __name__ == "__main__":
    main()
