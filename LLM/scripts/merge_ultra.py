#!/usr/bin/env python3
"""Merge a Delphyn Ultra model's LoRA adapters (train_ultra.py, MLX) into its base model's original safetensors.

The result is the Hugging Face checkpoint layout (same tensor names, shards and index as the base), so
llama.cpp's converter and transformers read it like the original. Every adapted layer maps to one tensor
of the checkpoint by name (attention q/k/v/o, the dense first-layer MLP, each MoE layer's shared expert):
  W' = W + scale * (lora_a @ lora_b)^T      (computed and stored in fp32: the LoRA change, ~1e-4, is below
                                             bf16's step at these weights; rounding lost 15-70% of it)
FP8 checkpoints (Mistral Small 4): a merged layer is dequantized (weight x weight_scale_inv), merged and
stored in fp32, its FP8 scales dropped and its name added to the config's modules_to_not_convert (rounding
back to FP8 would erase most of the small LoRA change); every other tensor is copied unchanged, FP8 included.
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
    fp8 = any(k[: -len(".weight")] + ".weight_scale_inv" in index["weight_map"] for k in deltas)
    if fp8:
        return merge_fp8(base, out, index, deltas, scale)
    done = 0
    for shard in sorted(set(index["weight_map"].values())):
        t = time.time()
        w = mx.load(str(base / shard))
        for k in [k for k in w if k in deltas]:
            a, b = deltas[k]
            d = (a.astype(mx.float32) @ b.astype(mx.float32)).T * scale
            assert d.shape == w[k].shape, (k, d.shape, w[k].shape)
            w[k] = w[k].astype(mx.float32) + d
            done += 1
        mx.save_safetensors(str(out / shard), w, metadata={"format": "pt"})
        print(f"[merge] {shard} ({time.time() - t:.0f}s)", flush=True)
        del w
    assert done == len(deltas), (done, len(deltas))
    for f in base.iterdir():
        if f.is_file() and not f.name.endswith(".safetensors") and not f.name.startswith("."):
            shutil.copy2(f, out / f.name)
    print(f"[merge] {done} layers merged into {out}", flush=True)


def merge_fp8(base, out, index, deltas, scale):
    """Same merge with torch's safetensors, which keeps float8_e4m3fn tensors as they are (MLX reads them as bytes)."""
    import numpy as np
    import torch
    from safetensors.torch import load_file, save_file
    wm = dict(index["weight_map"])
    done, merged_modules = 0, []
    for shard in sorted(set(wm.values())):
        t = time.time()
        w = load_file(str(base / shard))
        for k in [k for k in w if k in deltas]:
            a, b = deltas[k]
            d = torch.from_numpy(np.array((a.astype(mx.float32) @ b.astype(mx.float32)).T * scale))
            mod = k[: -len(".weight")]
            si = mod + ".weight_scale_inv"
            if si in wm:
                s_inv = w[si] if si in w else load_file(str(base / wm[si]))[si]
                assert s_inv.numel() == 1, f"{si}: only per-tensor FP8 scales are handled ({tuple(s_inv.shape)})"
                full = w[k].to(torch.float32) * s_inv.to(torch.float32)
                for extra in (si, mod + ".activation_scale"):
                    w.pop(extra, None)
                    wm.pop(extra, None)
                merged_modules.append(mod)
            else:
                full = w[k].to(torch.float32)
            assert d.shape == full.shape, (k, tuple(d.shape), tuple(full.shape))
            w[k] = full + d
            done += 1
        # scales that live in another shard than their (merged) weight
        for extra in [x for x in w if x not in wm]:
            w.pop(extra)
        save_file(w, str(out / shard), metadata={"format": "pt"})
        print(f"[merge] {shard} ({time.time() - t:.0f}s)", flush=True)
        del w
    assert done == len(deltas), (done, len(deltas))
    for f in base.iterdir():
        if f.is_file() and not f.name.endswith(".safetensors") and not f.name.startswith(".") \
                and f.name not in ("model.safetensors.index.json", "config.json"):
            shutil.copy2(f, out / f.name)
    (out / "model.safetensors.index.json").write_text(json.dumps(dict(index, weight_map=wm), indent=2))
    cfg = json.loads((base / "config.json").read_text())
    qc = cfg.get("quantization_config") or {}
    qc["modules_to_not_convert"] = sorted(set(qc.get("modules_to_not_convert") or []) | set(merged_modules))
    cfg["quantization_config"] = qc
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    print(f"[merge] {done} layers merged into {out} ({len(merged_modules)} FP8 layers now fp32)", flush=True)


KW = {"enable_thinking": False}  # chat template options (main() sets the model's)


def VOCAB(model):
    a = model.args
    return getattr(a, "vocab_size", None) or a.text_config["vocab_size"]


def verify(base, adapters, out):
    from mlx_lm import load
    from mlx_lm.tuner.lora import LoRALinear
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
            # reference at fp32 in the adapted layers, like the merged checkpoint: in bf16 the small LoRA term is
            # rounded away when added to the layer output (gpt-oss-120b: bf16 reference vs fp32 KL 0.014, top-1
            # 92.7%; fp32 reference vs merged KL 0.0001, top-1 100%; the fine-tune itself moves KL 2.3 from the base)
            for _, m in model.named_modules():
                if isinstance(m, LoRALinear) and m.linear.weight.dtype in (mx.bfloat16, mx.float16):
                    m.linear.weight = m.linear.weight.astype(mx.float32)
                    if "bias" in m.linear:
                        m.linear.bias = m.linear.bias.astype(mx.float32)
                    m.lora_a, m.lora_b = m.lora_a.astype(mx.float32), m.lora_b.astype(mx.float32)
        model.eval()
        res[name] = []
        for p in prompts:
            ids = mx.array(tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True,
                                                   **KW))[None] % VOCAB(model)  # no-op for the real models; small test models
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
    ap.add_argument("--template-kwargs", default='{"enable_thinking": false}')
    a = ap.parse_args()
    KW.clear()
    KW.update(json.loads(a.template_kwargs))
    base, adapters, out = Path(a.base), Path(a.adapters), Path(a.out)
    if not (out / "MERGED").exists():
        merge(base, adapters, out)
        (out / "MERGED").write_text(time.strftime("%Y-%m-%d %H:%M:%S") + "\n")
    if a.verify:
        verify(base, adapters, out)


if __name__ == "__main__":
    main()
