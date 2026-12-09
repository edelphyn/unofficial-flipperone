#!/usr/bin/env python3
"""Tokenize Delphyn Ultra's training data exactly like train_sft.py does, for the MLX trainer on the Mac.

train_sft.py's own encoder (chat template, tools, loss only on the assistant turns, thinking off) and
its own split: same seed shuffle, 60 held-out examples, then the same 25% sample as the other v0.1
models. The result is one compact file that train_ultra.py reads without needing PyTorch:

  envs/train/bin/python scripts/encode_ultra.py     # data/sft/ultra.jsonl -> data/sft/ultra.tokens.npz
  envs/train/bin/python scripts/encode_ultra.py --model ultra_pacific   # -> data/sft/ultra_pacific.tokens.npz
All three Ultra models (ultra_spec.py) train on the same conversations (data/sft/ultra.jsonl), each in its
own chat template.
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_sft as T  # noqa: E402


def pack(examples):
    ids = np.concatenate([np.asarray(e["input_ids"], dtype=np.uint32) for e in examples])
    train = np.concatenate([np.asarray(e["labels"]) != -100 for e in examples]).astype(np.uint8)
    offsets = np.cumsum([0] + [len(e["input_ids"]) for e in examples]).astype(np.int64)
    return ids, train, offsets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample-frac", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-n", type=int, default=60)
    ap.add_argument("--model", default="ultra", choices=["ultra", "ultra_pacific", "ultra_indian"])
    a = ap.parse_args()
    c = T.CFG[a.model]
    T.TEMPLATE_KW.clear()
    T.TEMPLATE_KW.update(c.get("template_kwargs", {}))  # thinking off, as train_sft.main() sets it
    T.TURN_END["swap"] = c.get("turn_end")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(c["base"])
    data = T.ROOT / "data/sft/ultra.jsonl"
    t, examples, skipped, stats = time.time(), [], 0, {}
    with data.open() as f:
        for line in f:
            e = T.encode(tok, json.loads(line), c["max_len"], False, stats)
            if e is None:
                skipped += 1
            else:
                examples.append({"input_ids": list(e["input_ids"]), "labels": list(e["labels"])})
    print(f"[encode] {len(examples)} examples ({skipped} skipped, {stats}) in {time.time() - t:.0f}s", flush=True)
    random.Random(a.seed).shuffle(examples)  # as train_sft.py: same seed, eval first, then the sample
    n_eval = min(a.eval_n, len(examples) // 10)
    eval_set, train_set = examples[:n_eval], examples[n_eval:]
    train_set = train_set[:max(1, round(len(train_set) * a.sample_frac))]
    out = T.ROOT / f"data/sft/{a.model}.tokens.npz"
    tr, ev = pack(train_set), pack(eval_set)
    np.savez_compressed(out, train_ids=tr[0], train_mask=tr[1], train_offsets=tr[2],
                        eval_ids=ev[0], eval_mask=ev[1], eval_offsets=ev[2],
                        meta=np.frombuffer(json.dumps({
                            "source": data.name, "base": c["base"].name, "max_len": c["max_len"],
                            "sample_frac": a.sample_frac, "seed": a.seed, "eval_n": n_eval,
                            "train_examples": len(train_set), "train_tokens": int(len(tr[0])),
                            "train_loss_tokens": int(tr[1].sum()),
                            "template_kwargs": c.get("template_kwargs", {})}).encode(), dtype=np.uint8))
    print(f"[encode] train {len(train_set)} ({len(tr[0]) / 1e6:.1f}M tokens, {tr[1].sum() / 1e6:.1f}M trained), "
          f"eval {n_eval} -> {out.relative_to(T.ROOT)} ({out.stat().st_size / 1e6:.0f} MB)", flush=True)
    print("done encode", flush=True)


if __name__ == "__main__":
    main()
