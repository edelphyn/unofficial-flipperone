#!/usr/bin/env python3
"""Delphyn v0.2: embed every knowledge-pack passage with each candidate embedding model (docs/v0.2/RAG.md §6).

Candidates (none Chinese): Snowflake arctic-embed-xs / -s (Apache-2.0), Microsoft e5-small-v2 (MIT), Google
EmbeddingGemma-300m (Gemma terms). Nomic embed v1.5 is left out: it needs code from its model repo to run.

Output, per model and pack: data/v02/emb/<model>/<pack>.npy (float16, L2-normalized, one row per passage in
passage-id order) and <pack>.ids.npy. bench_embed.py then scores each model on the held-out questions; the
winner's vectors go into the packs as int8.

Usage (on a GPU machine): envs-v02/bin/python scripts/v02/embed_packs.py [--models a,b] [--packs core,code]
"""
import argparse
import sqlite3
import time
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent.parent
PACKS = ROOT / "data/v02/packs"
OUT = ROOT / "data/v02/emb"
# key: (HF repo, query prefix, document prefix (gets the title), max tokens)
MODELS = {
    "arctic-xs": ("Snowflake/snowflake-arctic-embed-xs", "Represent this sentence for searching relevant passages: ", "", 512),
    "arctic-s": ("Snowflake/snowflake-arctic-embed-s", "Represent this sentence for searching relevant passages: ", "", 512),
    "e5-small": ("intfloat/e5-small-v2", "query: ", "passage: ", 512),
    "gemma-300m": ("google/embeddinggemma-300m", "task: search result | query: ", "title: {title} | text: ", 1024),
}
PACK_NAMES = ["core", "code", "net", "radio", "security"]
# fine-tuned versions (embed_finetune.py) join the candidates as "<model>-ft", same prefixes, local folder
# (embed_finetune.py --data real|both saves "<model>-real" / "<model>-both", registered as "<model>-real-ft" etc.)
for _k in list(MODELS):
    for _tag in ("", "-real", "-both"):
        _d = ROOT / "data/v02/emb-ft" / f"{_k}{_tag}"
        if (_d / "config.json").exists():
            MODELS[f"{_k}{_tag}-ft"] = (str(_d), *MODELS[_k][1:])


def doc_text(prefix, title, text):
    if "{title}" in prefix:
        return prefix.format(title=title) + text
    return f"{prefix}{title}\n{text}"


def load(key):
    repo, _, _, max_len = MODELS[key]
    kw = {"model_kwargs": {"torch_dtype": torch.bfloat16}} if key.startswith("gemma") else {}  # Gemma: no fp16
    m = SentenceTransformer(repo, device="cuda", **kw)
    m.max_seq_length = max_len
    if not key.startswith("gemma"):
        m.half()
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--packs", default=",".join(PACK_NAMES))
    ap.add_argument("--batch", type=int, default=128)
    a = ap.parse_args()
    jobs = [(m, p) for m in a.models.split(",") for p in a.packs.split(",")]
    todo = [(m, p) for m, p in jobs if not (OUT / m / f"{p}.npy").exists()]
    print(f"{len(jobs)} model x pack embeddings, {len(jobs) - len(todo)} already done", flush=True)
    bar = tqdm(total=len(todo), desc="embeddings", unit="pack", dynamic_ncols=True)
    cur, model = None, None
    for key, pack in todo:
        if key != cur:
            del model
            torch.cuda.empty_cache()
            model, cur = load(key), key
            print(f"[embed] loaded {key} ({MODELS[key][0]})", flush=True)
        db = sqlite3.connect(PACKS / f"{pack}.db")
        rows = db.execute("SELECT id, title, text FROM passages ORDER BY id").fetchall()
        texts = [doc_text(MODELS[key][2], t, x) for _, t, x in rows]
        order = np.argsort([len(t) for t in texts])[::-1]  # long first: fewer padding steps, early OOM if any
        t0 = time.time()
        vecs = model.encode([texts[i] for i in order], batch_size=a.batch, normalize_embeddings=True,
                            convert_to_numpy=True, show_progress_bar=False)
        emb = np.empty_like(vecs)
        emb[order] = vecs
        (OUT / key).mkdir(parents=True, exist_ok=True)
        np.save(OUT / key / f"{pack}.ids.npy", np.array([r[0] for r in rows], dtype=np.int64))
        np.save(OUT / key / f"{pack}.npy", emb.astype(np.float16))
        dt = time.time() - t0
        print(f"[embed {time.strftime('%H:%M:%S')}] {key}/{pack}: {len(rows)} passages, dim {emb.shape[1]}, "
              f"{dt:.0f}s ({len(rows) / dt:.0f}/s)", flush=True)
        bar.update(1)
    bar.close()
    print("done embed", flush=True)


if __name__ == "__main__":
    main()
