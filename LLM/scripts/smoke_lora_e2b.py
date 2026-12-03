#!/usr/bin/env python3
"""Smoke test: short LoRA run on Gemma 4 E2B to validate the ROCm training pipeline.

Not the real fine-tune. Trains a few hundred steps on a small Stack Exchange
"quick" sample, checks that the chat template renders our tool schemas, then
merges the adapter and saves a full model that convert_e2b.py can take.

Usage: envs/train/bin/python scripts/smoke_lora_e2b.py [steps]
"""
import json
import random
import sys
import time
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer
import trl.kernels.chunked_logprob as _trl_chunked

# SteamOS has no C compiler, so Triton can't build its HIP launcher. TRL ships a
# pure-PyTorch fallback for its chunked log-prob kernel; force it.
_trl_chunked._TRITON_AVAILABLE = False

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "models/gemma-4-E2B-it"
OUT = ROOT / "runs/smoke-e2b"
STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 300
N_EXAMPLES = 3000
MAX_LEN = 1024

print("torch", torch.__version__, "hip", torch.version.hip, "gpu", torch.cuda.get_device_name(0), flush=True)

tok = AutoTokenizer.from_pretrained(BASE)

# 1. Template check: render one tool-calling exchange with our real schemas.
tools = json.loads((ROOT / "data/tools/tools.json").read_text())
demo = [
    {"role": "user", "content": "What Wi-Fi networks are around me on 5 GHz?"},
    {"role": "assistant", "tool_calls": [{"type": "function", "function": {
        "name": "wifi_scan", "arguments": {"band": "5"}}}]},
    {"role": "tool", "name": "wifi_scan", "content": json.dumps(
        [{"ssid": "HomeNet", "channel": 36, "signal": -48, "security": "WPA3"}])},
    {"role": "assistant", "content": "One network: HomeNet on channel 36 (WPA3, -48 dBm)."},
]
rendered = tok.apply_chat_template(demo, tools=tools, tokenize=False)
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "template_check.txt").write_text(rendered)
assert "wifi_scan" in rendered and "escalate" in rendered, "tools not rendered"
print("template check OK:", len(tok(rendered)["input_ids"]), "tokens incl. tool schemas", flush=True)

# 2. Small data sample (prompt/completion so loss is on the answer only).
rows = []
with open(ROOT / "data/se/quick.jsonl") as f:
    for line in f:
        r = json.loads(line)
        if r.get("split") == "train" and r.get("answer"):
            rows.append(r)
random.Random(0).shuffle(rows)
data = [{"prompt": [{"role": "user", "content": r["question"]}],
         "completion": [{"role": "assistant", "content": r["answer"]}]}
        for r in rows[:N_EXAMPLES]]
ds = Dataset.from_list(data)
print("examples", len(ds), flush=True)

# 3. Model + LoRA on the text decoder only.
t = time.time()
model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16, device_map={"": 0})
print("loaded", type(model).__name__, f"{time.time()-t:.0f}s",
      f"{torch.cuda.memory_allocated()/1e9:.1f} GB", flush=True)

lora = LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
    target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)",
)
cfg = SFTConfig(
    output_dir=str(OUT), max_steps=STEPS, per_device_train_batch_size=2,
    gradient_accumulation_steps=4, learning_rate=1e-4, lr_scheduler_type="cosine",
    warmup_steps=20, logging_steps=10, save_strategy="no", bf16=True,
    gradient_checkpointing=True, max_length=MAX_LEN, completion_only_loss=True,
    report_to="none", dataloader_num_workers=2,
)
trainer = SFTTrainer(model=model, args=cfg, train_dataset=ds, processing_class=tok, peft_config=lora)
trainer.model.print_trainable_parameters()
t = time.time()
trainer.train()
print(f"train done {time.time()-t:.0f}s, peak {torch.cuda.max_memory_allocated()/1e9:.1f} GB", flush=True)

# 4. Quick generation sanity check, then merge + save.
trainer.model.eval()
msgs = [{"role": "user", "content": "How do I list I2C devices on bus 2 from Linux?"}]
ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt",
                              return_dict=True).to(0)
with torch.no_grad():
    out = trainer.model.generate(**ids, max_new_tokens=150, do_sample=False)
print("SAMPLE:", tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True), flush=True)

merged = trainer.model.merge_and_unload()
merged.save_pretrained(OUT / "merged", safe_serialization=True)
tok.save_pretrained(OUT / "merged")
print("saved merged model to", OUT / "merged", flush=True)
