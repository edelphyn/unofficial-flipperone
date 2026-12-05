"""Convert a Hugging Face checkpoint to RKLLM (W4A16, grouped). Written for Gemma 4 E2B, used for
every NPU model (Granite via granite_to_llama.py first). RK_PLATFORM=RK3576 (default) or RK3588."""
import json
import os
import sys
import time

import inspect

import torch.optim.lr_scheduler as _lrs
from transformers import AutoTokenizer

# RKLLM 1.3.1 targets torch 2.6 and passes `verbose=` to LR schedulers; newer torch
# (the gfx1151 ROCm builds are 2.12) removed that argument. Drop it transparently.
for _name in dir(_lrs):
    _cls = getattr(_lrs, _name)
    if isinstance(_cls, type) and issubclass(_cls, _lrs.LRScheduler) and \
            "verbose" not in inspect.signature(_cls.__init__).parameters:
        def _wrap(orig):
            def __init__(self, *a, verbose=None, **kw):
                orig(self, *a, **kw)
            return __init__
        _cls.__init__ = _wrap(_cls.__init__)

from rkllm.api import RKLLM

MODEL = sys.argv[1]
OUT_DIR = sys.argv[2]
QDTYPE = sys.argv[3] if len(sys.argv) > 3 else "w4a16_g64"
os.makedirs(OUT_DIR, exist_ok=True)

# Small generic calibration set, formatted with the real chat template.
# Replace with in-domain prompts once the dataset exists.
pairs = [
    ("What is the capital of France?", "The capital of France is Paris."),
    ("Explain what a subnet mask does in one sentence.",
     "A subnet mask separates an IP address into its network and host parts."),
    ("Write a Python one-liner that reverses a string s.", "s[::-1]"),
    ("Summarize: The meeting moved from Tuesday to Thursday at 3pm.",
     "The meeting is now Thursday at 3pm."),
    ("Is this request simple or complex: 'Design a distributed cache with failover'?",
     "Complex."),
    ("Convert 72 degrees Fahrenheit to Celsius.", "72°F is about 22.2°C."),
    ("List three uses of the ping command.",
     "Checking reachability, measuring round-trip latency, and detecting packet loss."),
    ("What does 'chmod 755 file' do?",
     "It gives the owner read/write/execute and everyone else read/execute permission."),
    ("Translate 'good morning' into Spanish.", "Buenos días."),
    ("Give me a one-line definition of a mixture-of-experts model.",
     "A model that routes each token to a few specialized sub-networks instead of all of them."),
]
tok = AutoTokenizer.from_pretrained(MODEL)
data = []
for q, a in pairs:
    prompt = tok.apply_chat_template(
        [{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)
    data.append({"input": prompt, "target": a})
# In-domain calibration: RK_CALIB=data/sft/<model>.jsonl adds up to RK_CALIB_N real training
# conversations (prompt = everything before the last assistant turn, target = that turn).
if os.environ.get("RK_CALIB"):
    import random
    rows = [json.loads(l) for l in open(os.environ["RK_CALIB"]) if l.strip()]
    random.Random(0).shuffle(rows)
    want, max_chars = int(os.environ.get("RK_CALIB_N", "48")), 12000
    for r in rows:
        if len(data) >= want + len(pairs):
            break
        msgs = r["messages"]
        if not msgs or msgs[-1]["role"] != "assistant" or not msgs[-1].get("content"):
            continue
        try:
            prompt = tok.apply_chat_template(msgs[:-1], tools=r.get("tools") or None, tokenize=False,
                                             add_generation_prompt=True)
        except Exception:  # noqa: BLE001 (template rejects this record's shape)
            continue
        if len(prompt) + len(msgs[-1]["content"]) <= max_chars:
            data.append({"input": prompt, "target": msgs[-1]["content"]})
    print(f"calibration: {len(data)} samples ({len(data) - len(pairs)} in-domain)", flush=True)
calib = os.path.join(OUT_DIR, "calib.json")
with open(calib, "w") as f:
    json.dump(data, f, ensure_ascii=False, indent=1)
print("calibration prompt example:\n", data[0]["input"])

llm = RKLLM()
t = time.time()
ret = llm.load_huggingface(model=MODEL, device=os.environ.get("RK_DEVICE", "cuda"), dtype=os.environ.get("RK_DTYPE", "bfloat16"))
print(f"load ret={ret} ({time.time()-t:.0f}s)")
if ret != 0:
    sys.exit(ret)

t = time.time()
ret = llm.build(do_quantization=True, optimization_level=1, quantized_dtype=QDTYPE,
                quantized_algorithm="grq", target_platform=os.environ.get("RK_PLATFORM", "RK3576"), num_npu_core=3 if os.environ.get("RK_PLATFORM", "RK3576") == "RK3588" else 2,
                dataset=calib, max_context=int(os.environ.get("RK_MAX_CONTEXT", "16384")))  # RKLLM 1.3.1 cap: 16384
print(f"build ret={ret} ({time.time()-t:.0f}s)")
if ret != 0:
    sys.exit(ret)

out = os.path.join(OUT_DIR, f"{os.path.basename(os.path.normpath(MODEL))}_{QDTYPE}_{os.environ.get('RK_PLATFORM', 'RK3576')}.rkllm")
# RK_EXPORT_EMBEDDING=0 leaves the embedding tables out of the .rkllm file (the app then
# supplies embeddings itself): the route to fit E2B's NPU model on 8 GB / 4 GB Flipper Ones.
export_emb = os.environ.get("RK_EXPORT_EMBEDDING", "1") != "0"
if not export_emb:
    out = out.replace(".rkllm", "_noemb.rkllm")
ret = llm.export_rkllm(out, export_embedding=export_emb)
print(f"export ret={ret}")
if ret == 0:
    print(f"OUTPUT {out} {os.path.getsize(out)/1e9:.2f} GB")
sys.exit(ret)
