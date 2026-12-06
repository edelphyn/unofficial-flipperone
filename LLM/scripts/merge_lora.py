#!/usr/bin/env python3
"""Merge a LoRA adapter from train_sft.py into its base model (any CFG entry, or any HF base).

  envs/train/bin/python scripts/merge_lora.py --model qwen runs/qwen-sft/adapter runs/qwen-sft/merged
  envs/train/bin/python scripts/merge_lora.py --base models/some-base runs/x/adapter runs/x/merged
The merged folder is a normal Hugging Face checkpoint (bf16 safetensors + tokenizer + chat
template), ready for llama.cpp's convert_hf_to_gguf.py or an RKLLM conversion.
"""
import argparse
import shutil
import sys
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.argv, _argv = sys.argv[:1], sys.argv
import train_sft  # noqa: E402
sys.argv = _argv

ap = argparse.ArgumentParser()
ap.add_argument("--model", choices=train_sft.CFG, help="CFG entry in train_sft.py (base + loader)")
ap.add_argument("--base", help="base model folder (instead of --model)")
ap.add_argument("adapter")
ap.add_argument("dst")
a = ap.parse_args()
if not (a.model or a.base):
    ap.error("give --model or --base")
c = train_sft.CFG.get(a.model, {})
base = Path(a.base or c["base"])
loader = c.get("loader") or train_sft.AutoModelForCausalLM

model = loader.from_pretrained(base, dtype=torch.bfloat16, device_map="cpu")
model = PeftModel.from_pretrained(model, a.adapter).merge_and_unload()
model.save_pretrained(a.dst, safe_serialization=True)
AutoTokenizer.from_pretrained(base).save_pretrained(a.dst)
for extra in ("chat_template.jinja", "processor_config.json", "preprocessor_config.json", "generation_config.json"):
    if (base / extra).exists():
        shutil.copy(base / extra, Path(a.dst) / extra)
import dory_layout  # noqa: E402  (Dory: back to the checkpoint's two-block layout; other models: no-op)
dory_layout.convert(a.dst)
print("merged ->", a.dst)
