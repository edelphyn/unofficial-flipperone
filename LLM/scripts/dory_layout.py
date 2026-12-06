#!/usr/bin/env python3
"""Put a saved Dory model back into the checkpoint's own two-block layout.

Transformers (5.24) loads Dory checkpoints, which keep each decoder layer as an attention block
`layers.{2i}` and an MLP block `layers.{2i+1}`, by folding every pair into one layer
(LayerPairCollapse), but save_pretrained doesn't fold them back (upstream TODO). The llama.cpp Dory
converter, and anything else that reads the official layout, only knows the two-block names:

  layers.i.self_attn.X -> layers.{2i}.mixer.X        layers.i.lambda_1 -> layers.{2i}.attn_alpha
  layers.i.mlp.X       -> layers.{2i+1}.mixer.X      layers.i.lambda_2 -> layers.{2i+1}.mlp_alpha

Only the names change; every tensor is copied as it is. Transformers still loads the result. Running it
on a folder that already has the two-block layout changes nothing.

  python3 scripts/dory_layout.py runs/dory-sft/merged
"""
import json
import re
import sys
from pathlib import Path

PAT = re.compile(r"layers\.(\d+)\.(self_attn|mlp|lambda_1|lambda_2)(?=\.|$)")


def rename(key):
    m = PAT.search(key)
    if not m:
        return key
    i, part = int(m[1]), m[2]
    new = {"self_attn": f"layers.{2 * i}.mixer", "lambda_1": f"layers.{2 * i}.attn_alpha",
           "mlp": f"layers.{2 * i + 1}.mixer", "lambda_2": f"layers.{2 * i + 1}.mlp_alpha"}[part]
    return key[:m.start()] + new + key[m.end():]


def convert(folder):
    from safetensors import safe_open
    from safetensors.torch import save_file
    folder = Path(folder)
    cfg = json.loads((folder / "config.json").read_text())
    if cfg.get("model_type") != "dory" and "DoryForCausalLM" not in cfg.get("architectures", []):
        print(f"{folder}: not a Dory model; nothing to do")
        return
    files = sorted(folder.glob("*.safetensors"))
    index = folder / "model.safetensors.index.json"
    changed = 0
    for f in files:
        with safe_open(f, "pt") as s:
            keys, meta = list(s.keys()), s.metadata() or {}
            if not any(PAT.search(k) for k in keys):
                continue
            tensors = {rename(k): s.get_tensor(k) for k in keys}
        if len(tensors) != len(keys):
            sys.exit(f"{f}: renaming would merge tensors; stopped")
        tmp = f.with_suffix(".tmp")
        save_file(tensors, tmp, metadata={**meta, "format": "pt"})
        tmp.replace(f)
        changed += len(keys)
    if index.exists():
        idx = json.loads(index.read_text())
        idx["weight_map"] = {rename(k): v for k, v in idx["weight_map"].items()}
        index.write_text(json.dumps(idx, indent=2))
    print(f"{folder}: {changed} tensors renamed to the two-block layout" if changed
          else f"{folder}: already in the two-block layout")


if __name__ == "__main__":
    for d in sys.argv[1:]:
        convert(d)
