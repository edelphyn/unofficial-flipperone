#!/usr/bin/env python3
"""Merge a Gemma 4 E2B LoRA adapter into the base model for RKLLM conversion.

Usage: envs/train/bin/python scripts/merge_gemma.py runs/gemma-sft/adapter runs/gemma-sft/merged
Then:  envs/rkllm/bin/python scripts/convert_e2b.py runs/gemma-sft/merged runs/gemma-sft/rkllm
"""
import shutil
import sys
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "models/gemma-4-E2B-it"
adapter, dst = Path(sys.argv[1]), Path(sys.argv[2])

model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16, device_map="cpu")
model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
model.save_pretrained(dst, safe_serialization=True)
AutoTokenizer.from_pretrained(BASE).save_pretrained(dst)
for extra in ("chat_template.jinja", "processor_config.json", "generation_config.json"):
    if (BASE / extra).exists():
        shutil.copy(BASE / extra, dst / extra)
print(f"merged model saved to {dst}")
