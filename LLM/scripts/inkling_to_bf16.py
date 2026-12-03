#!/usr/bin/env python3
"""Convert the NVFP4/MXFP8 Inkling 2 Mini checkpoint to a plain bf16 checkpoint for training.

Why not just let transformers dequantize on load: its loader casts the scale tensors (incl.
the per-expert amax) to bf16 *before* dequantizing, which perturbs every expert by up to ~0.2%.
Instead the experts are dequantized here in float32 with the scheme validated against
llama.cpp's NVFP4 reference (E2M1 codes, even element in the low nibble, one FP8 scale per 16
values, per-expert factor amax / outer_scale_denominator), rounded once to bf16, and staged
under their original names without scale tensors. transformers' conversion mapping passes a
lone tensor through unchanged and only renames / de-interleaves w13 -> gate_up_proj.

Usage: envs/train/bin/python scripts/inkling_to_bf16.py models/inkling-2-mini models/inkling-2-mini-bf16
"""
import json
import os
import shutil
import sys
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoModelForImageTextToText, AutoProcessor, AutoTokenizer

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
stage = dst.with_name(dst.name + ".stage")
if stage.exists():
    shutil.rmtree(stage)
stage.mkdir(parents=True)

E2M1 = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6])
SUFFIXES = ("_scale", "_amax", "_outer_scale_denominator")


def dequant_nvfp4(f, base):
    w, sc = f.get_tensor(base), f.get_tensor(base + "_scale")
    factor = (f.get_tensor(base + "_amax").double() / f.get_tensor(base + "_outer_scale_denominator").double())
    out = torch.empty(w.shape[0], w.shape[1], w.shape[2] * 2, dtype=torch.bfloat16)
    for e in range(w.shape[0]):
        codes = w[e].to(torch.int64)
        v = torch.stack([E2M1[codes & 0xF], E2M1[codes >> 4]], -1).reshape(w.shape[1], -1).double()
        out[e] = (v * sc[e].double().repeat_interleave(16, 1) * factor[e]).to(torch.bfloat16)
    return out


def dequant_mxfp8(f, base):
    w, sc = f.get_tensor(base).double(), f.get_tensor(base + "_scale").double()
    return (w.view(*sc.shape, 32) * torch.exp2(sc - 127)[..., None]).reshape(w.shape).to(torch.bfloat16)


# 1. Stage: copy every tensor, replacing quantized experts with exact bf16 dequantizations.
src_files = sorted(src.glob("*.safetensors"))
index, shard, shard_bytes, n_shard = {}, {}, 0, 0
t = time.time()


def flush():
    global shard, shard_bytes, n_shard
    if shard:
        name = f"model-{n_shard:05d}.safetensors"
        save_file(shard, str(stage / name), metadata={"format": "pt"})
        index.update({k: name for k in shard})
        n_shard += 1
        shard, shard_bytes = {}, 0


n_experts = 0
for sf in src_files:
    with safe_open(str(sf), "pt") as f:
        keys = set(f.keys())
        for k in sorted(keys):
            if any(k.endswith(s) and k[: -len(s)] in keys for s in SUFFIXES):
                continue  # scale companions are folded into the bf16 tensor
            if k + "_amax" in keys:
                tensor = dequant_nvfp4(f, k)
                n_experts += 1
            elif k + "_scale" in keys and f.get_slice(k).get_dtype() == "F8_E4M3":
                tensor = dequant_mxfp8(f, k)
                n_experts += 1
            else:
                tensor = f.get_tensor(k)
            shard[k] = tensor.contiguous()
            shard_bytes += tensor.numel() * tensor.element_size()
            if shard_bytes > 5e9:
                flush()
flush()
(stage / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": index}))
print(f"staged {len(index)} tensors ({n_experts} dequantized expert tensors) in {time.time() - t:.0f}s",
      flush=True)
for f in src.iterdir():
    if f.suffix == ".safetensors" or f.name in ("config.json", "hf_quant_config.json",
                                                "model.safetensors.index.json") or f.name.startswith("."):
        continue
    os.symlink(f.resolve(), stage / f.name)
cfg = json.loads((src / "config.json").read_text())
cfg.pop("quantization_config", None)
(stage / "config.json").write_text(json.dumps(cfg, indent=2))

# 2. Load through transformers (renames + de-interleave only), verify bit-exact, save.
t = time.time()
model = AutoModelForImageTextToText.from_pretrained(stage, dtype=torch.bfloat16, device_map="cpu")
print(f"loaded {type(model).__name__} in {time.time() - t:.0f}s", flush=True)
with safe_open(str(src_files[0]), "pt") as f:
    p = "model.llm.layers.0.mlp.experts."
    ref_down = dequant_nvfp4(f, p + "w2_weight")
    w13 = dequant_nvfp4(f, p + "w13_weight")
ref_gate_up = torch.cat([w13[:, 0::2], w13[:, 1::2]], dim=1)  # interleaved -> [gate; up]
experts = [m for n, m in model.named_modules() if n.endswith("layers.0.mlp.experts")]
assert len(experts) == 1, [n for n, _ in model.named_modules() if n.endswith("mlp.experts")][:5]
for name, ref in (("down_proj", ref_down), ("gate_up_proj", ref_gate_up)):
    same = torch.equal(getattr(experts[0], name).data, ref)
    print(f"check {name}: bit-exact = {same}", flush=True)
    assert same, f"{name} differs from the reference dequantization"

t = time.time()
model.save_pretrained(dst, safe_serialization=True, max_shard_size="5GB")
for loader in (AutoTokenizer, AutoProcessor):
    try:
        loader.from_pretrained(stage).save_pretrained(dst)
    except Exception as ex:  # noqa: BLE001
        print(f"{loader.__name__}: {type(ex).__name__}: {ex}")
for extra in ("chat_template.jinja", "generation_config.json"):
    if (src / extra).exists() and not (dst / extra).exists():
        shutil.copy(src / extra, dst / extra)
assert "quantization_config" not in json.loads((dst / "config.json").read_text())
shutil.rmtree(stage)
size = sum(x.stat().st_size for x in dst.glob("*.safetensors")) / 1e9
print(f"saved bf16 checkpoint to {dst} ({size:.1f} GB) in {time.time() - t:.0f}s", flush=True)
