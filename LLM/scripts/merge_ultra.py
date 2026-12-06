#!/usr/bin/env python3
"""Merge Delphyn Ultra's LoRA adapters (train_ultra.py, MLX) into Laguna S 2.1's original safetensors.

The result is the Hugging Face checkpoint layout (same tensor names, shards and index as the base), so
llama.cpp's converter and transformers read it like the original. Every adapted layer maps to one tensor
of the checkpoint by name (attention q/k/v/o, the dense first-layer MLP, each MoE layer's shared expert):
  W' = W + scale * (lora_a @ lora_b)^T      (computed in fp32, stored in bf16 like the base)
Then --verify loads the merged checkpoint and the base + adapters and compares their logits.

  envs/mac/bin/python scripts/merge_ultra.py --base models/laguna-s-2.1 --adapters runs/ultra-sft \
      --out runs/ultra-sft/merged --verify
"""
import argparse
import json
import shutil
import time
from pathlib import Path

import mlx.core as mx


def merge(base, adapters, out):
    cfg = json.loads((adapters / "adapter_config.json").read_text())["lora_parameters"]
    scale = cfg["scale"]
    ad = mx.load(str(adapters / "adapters.safetensors"))
    deltas = {}
    for k in ad:
        if k.endswith(".lora_a"):
            name = k[: -len(".lora_a")]
            deltas[name + ".weight"] = (ad[k], ad[name + ".lora_b"])
    index = json.loads((base / "model.safetensors.index.json").read_text())
    missing = [k for k in deltas if k not in index["weight_map"]]
    assert not missing, f"adapter layers not in the checkpoint: {missing[:5]}"
    out.mkdir(parents=True, exist_ok=True)
    done = 0
    for shard in sorted(set(index["weight_map"].values())):
        t = time.time()
        w = mx.load(str(base / shard))
        for k in [k for k in w if k in deltas]:
            a, b = deltas[k]
            d = (a.astype(mx.float32) @ b.astype(mx.float32)).T * scale
            assert d.shape == w[k].shape, (k, d.shape, w[k].shape)
            w[k] = (w[k].astype(mx.float32) + d).astype(w[k].dtype)
            done += 1
        mx.save_safetensors(str(out / shard), w, metadata={"format": "pt"})
        print(f"[merge] {shard} ({time.time() - t:.0f}s)", flush=True)
        del w
    assert done == len(deltas), (done, len(deltas))
    for f in base.iterdir():
        if f.is_file() and not f.name.endswith(".safetensors") and not f.name.startswith("."):
            shutil.copy2(f, out / f.name)
    print(f"[merge] {done} layers merged into {out}", flush=True)


def verify(base, adapters, out):
    from mlx_lm import load
    from mlx_lm.tuner.utils import linear_to_lora_layers
    prompts = ["Scan 192.168.1.0/24 for hosts with SSH open and list them.",
               "What's the difference between TCP and UDP?"]
    res = {}
    for name in ("adapters", "merged"):
        model, tok = load(str(out if name == "merged" else base))
        if name == "adapters":
            cfg = json.loads((adapters / "adapter_config.json").read_text())
            model.freeze()
            linear_to_lora_layers(model, cfg["num_layers"], cfg["lora_parameters"])
            model.load_weights(str(adapters / "adapters.safetensors"), strict=False)
        model.eval()
        res[name] = []
        for p in prompts:
            ids = mx.array(tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True,
                                                   enable_thinking=False))[None] % model.args.vocab_size  # no-op for Laguna S; small test models
            lg = model(ids).astype(mx.float32)[0]
            mx.eval(lg)
            res[name].append(lg)
        del model
        mx.clear_cache()
    agree = total = 0
    kls = []
    for a, b in zip(res["adapters"], res["merged"]):
        agree += (a.argmax(-1) == b.argmax(-1)).sum().item()
        total += a.shape[0]
        pa, pb = a - mx.logsumexp(a, -1, keepdims=True), b - mx.logsumexp(b, -1, keepdims=True)
        kls.append((mx.exp(pa) * (pa - pb)).sum(-1).mean().item())
    r = {"top1_agree": agree / total, "mean_kl": sum(kls) / len(kls), "tokens": total}
    print(f"[merge] verify: {r}", flush=True)
    (out / "merge_check.json").write_text(json.dumps(r, indent=1))
    assert r["top1_agree"] > 0.97 and r["mean_kl"] < 1e-3, "merged model does NOT match base + adapters"
    print("[merge] OK: merged checkpoint matches base + adapters", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapters", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    base, adapters, out = Path(a.base), Path(a.adapters), Path(a.out)
    if not (out / "MERGED").exists():
        merge(base, adapters, out)
        (out / "MERGED").write_text(time.strftime("%Y-%m-%d %H:%M:%S") + "\n")
    if a.verify:
        verify(base, adapters, out)


if __name__ == "__main__":
    main()
