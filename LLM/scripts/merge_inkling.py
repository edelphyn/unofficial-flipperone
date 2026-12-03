#!/usr/bin/env python3
"""Merge an Inkling LoRA adapter back into the ORIGINAL checkpoint (NVFP4 experts untouched).

LoRA only trains non-expert bf16 layers (attention q/k/v/o + output gate). Those tensors are
copied unchanged between the original checkpoint and the bf16 training checkpoint, so each
trained module is mapped to its original tensor name by exact content match instead of
guessing transformers' renaming rules. Each matched tensor gets W + (alpha/r) * B @ A; all
other tensors (NVFP4/MXFP8 experts, DSpark drafter, vision) are copied byte for byte.
The result converts with llama.cpp's convert_hf_to_gguf.py (conversion/inkling2.py).

Usage: envs/train/bin/python scripts/merge_inkling.py runs/inkling-sft/adapter models/inkling-2-mini-sft
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parent.parent
ORIG = ROOT / "models/inkling-2-mini"
BF16 = ROOT / "models/inkling-2-mini-bf16"
adapter, dst = Path(sys.argv[1]), Path(sys.argv[2])

cfg = json.loads((adapter / "adapter_config.json").read_text())
scale = cfg["lora_alpha"] / cfg["r"]
lora = {}
with safe_open(str(adapter / "adapter_model.safetensors"), "pt") as f:
    for k in f.keys():
        # base_model.model.<module>.lora_A.weight
        mod, part = k.removeprefix("base_model.model.").rsplit(".lora_", 1)
        lora.setdefault(mod, {})[part.split(".")[0]] = f.get_tensor(k).float()
print(f"adapter: {len(lora)} modules, r={cfg['r']}, alpha={cfg['lora_alpha']}")


def digest(t):
    return hashlib.sha1(t.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


# Hash the trained modules' base weights. transformers saves the bf16 checkpoint under the
# original names, so take them from the loaded model rather than by module name from files.
# (Verified 2026-11-30: all 120 targets match uniquely, e.g. q_proj.linear -> attn.wq_du.)
from transformers import AutoModelForImageTextToText  # noqa: E402

base = AutoModelForImageTextToText.from_pretrained(BF16, dtype=torch.bfloat16, device_map="cpu")
modules = dict(base.named_modules())
want = {}
for mod in lora:
    name = mod.removesuffix(".base_layer")
    want[digest(modules[name].weight.detach())] = mod
del base, modules

# Find each one in the original checkpoint by content.
orig_files = sorted(ORIG.glob("*.safetensors"))
target = {}
for sf in orig_files:
    with safe_open(str(sf), "pt") as f:
        for k in f.keys():
            if f.get_slice(k).get_dtype() != "BF16":
                continue
            h = digest(f.get_tensor(k))
            if h in want:
                assert want[h] not in target.values(), f"duplicate match for {want[h]}"
                target[k] = want.pop(h)
assert not want, f"{len(want)} trained modules have no identical tensor in the original: {list(want.values())[:3]}"
print(f"matched all {len(target)} trained modules to original tensor names")

# Write the merged original-format checkpoint.
dst.mkdir(parents=True, exist_ok=True)
for sf in orig_files:
    out = {}
    with safe_open(str(sf), "pt") as f:
        meta = f.metadata()
        for k in f.keys():
            t = f.get_tensor(k)
            if k in target:
                ab = lora[target[k]]
                t = (t.float() + scale * (ab["B"] @ ab["A"])).to(torch.bfloat16)
            out[k] = t
    save_file(out, str(dst / sf.name), metadata=meta)
for f in ORIG.iterdir():
    if f.suffix != ".safetensors" and not f.name.startswith(".") and f.is_file():
        shutil.copy(f, dst / f.name)
print(f"wrote merged checkpoint to {dst} ({len(target)} tensors updated)")
