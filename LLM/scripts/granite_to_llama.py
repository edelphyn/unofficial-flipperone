#!/usr/bin/env python3
"""Convert an IBM Granite (GraniteForCausalLM) checkpoint into an equivalent Llama checkpoint.

RKLLM 1.3.1 (the latest toolkit) has no Granite support but converts Llama. Granite 4.1 dense is
Llama plus four scalar multipliers, which fold into the weights exactly. Also accepted: Granite 4.0
Micro (model_type granitemoehybrid with ONLY attention layers and no experts; its fused
shared_mlp.input_linear is [gate; up] and is split into gate_proj/up_proj). Granite 4.0 H models
(Mamba-2 layers) cannot be converted: RKLLM has no Mamba support.

  inputs_embeds * embedding_multiplier      -> embed_tokens *= embedding_multiplier
  logits / logits_scaling                   -> lm_head = original embedding / logits_scaling
                                               (the tied table is untied: input and output differ)
  residual + h * residual_multiplier        -> o_proj *= m, down_proj *= m (both sublayer outputs)
  attention scale = attention_multiplier    -> q_proj *= attention_multiplier * sqrt(head_dim)
                    (Llama uses 1/sqrt(head_dim); RoPE is linear, so scaling q before it is exact)

Folding is done in float32 and saved in bfloat16. Then the script checks equivalence on CPU:
both models run the same prompts and must agree on the next token almost everywhere with a tiny
KL divergence (only bf16 rounding of the scaled weights differs).

  envs/train/bin/python scripts/granite_to_llama.py models/granite-4.1-3b models/granite-4.1-3b-llama
  (also used on the merged fine-tune before the RKLLM export)
"""
import json
import math
import shutil
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

SRC, DST = Path(sys.argv[1]), Path(sys.argv[2])
torch.set_num_threads(8)


def convert():
    cfg = json.loads((SRC / "config.json").read_text())
    hybrid = cfg["model_type"] == "granitemoehybrid"
    assert cfg["model_type"] == "granite" or hybrid, cfg["model_type"]
    if hybrid:
        assert set(cfg.get("layer_types") or ["attention"]) == {"attention"}, "has Mamba layers: not convertible"
        assert not cfg.get("num_local_experts"), "MoE: not convertible"
        assert cfg.get("position_embedding_type", "rope") == "rope"
        cfg["intermediate_size"] = cfg.get("shared_intermediate_size") or cfg["intermediate_size"]
    assert not cfg.get("attention_bias") and not cfg.get("mlp_bias")
    head_dim = cfg.get("head_dim") or cfg["hidden_size"] // cfg["num_attention_heads"]
    emb_m, res_m = cfg["embedding_multiplier"], cfg["residual_multiplier"]
    att_m, logit_s = cfg["attention_multiplier"], cfg["logits_scaling"]
    q_scale = att_m * math.sqrt(head_dim)

    sd = {}
    for f in sorted(SRC.glob("*.safetensors")):
        sd.update(load_file(f))
    out = {}
    for k, v in sd.items():
        w = v.float()
        if k.endswith("embed_tokens.weight"):
            out[k] = w * emb_m
            if cfg.get("tie_word_embeddings", False) or "lm_head.weight" not in sd:
                out["lm_head.weight"] = w / logit_s
        elif k == "lm_head.weight":
            out[k] = w / logit_s
        elif k.endswith("self_attn.q_proj.weight"):
            out[k] = w * q_scale
        elif k.endswith("self_attn.o_proj.weight") or k.endswith("mlp.down_proj.weight"):
            out[k] = w * res_m
        elif k.endswith("shared_mlp.input_linear.weight"):  # granite 4.0 micro: [gate; up]
            gate, up = w.chunk(2, dim=0)
            out[k.replace("shared_mlp.input_linear", "mlp.gate_proj")] = gate
            out[k.replace("shared_mlp.input_linear", "mlp.up_proj")] = up
        elif k.endswith("shared_mlp.output_linear.weight"):
            out[k.replace("shared_mlp.output_linear", "mlp.down_proj")] = w * res_m
        else:
            out[k] = w
    DST.mkdir(parents=True, exist_ok=True)
    save_file({k: v.to(torch.bfloat16).contiguous() for k, v in out.items()}, DST / "model.safetensors",
              metadata={"format": "pt"})

    llama = {k: cfg[k] for k in ("hidden_size", "intermediate_size", "num_attention_heads",
                                 "num_hidden_layers", "num_key_value_heads", "rms_norm_eps",
                                 "rope_theta", "max_position_embeddings", "vocab_size",
                                 "bos_token_id", "eos_token_id", "pad_token_id", "hidden_act")
             if k in cfg}
    llama.update(architectures=["LlamaForCausalLM"], model_type="llama", head_dim=head_dim,
                 tie_word_embeddings=False, attention_bias=False, mlp_bias=False,
                 rope_scaling=cfg.get("rope_scaling"), torch_dtype="bfloat16",
                 converted_from=f"granite ({SRC.name}): multipliers folded into weights")
    (DST / "config.json").write_text(json.dumps(llama, indent=1))
    for f in SRC.iterdir():
        if f.suffix not in (".safetensors",) and f.name not in ("config.json", "model.safetensors.index.json") \
                and f.is_file():
            shutil.copy(f, DST / f.name)
    print(f"wrote {DST} (q_scale={q_scale}, emb x{emb_m}, residual x{res_m}, logits /{logit_s})")


def verify():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(SRC)
    prompts = ["Scan 192.168.1.0/24 for hosts with SSH open and list them.",
               "What's the difference between TCP and UDP?",
               "def fibonacci(n):\n    "]
    msgs = [{"role": "user", "content": "Use nmap to find open ports on 10.0.0.5"}]
    prompts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
    logits = {}
    for name, path in (("granite", SRC), ("llama", DST)):
        m = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float32).eval()
        logits[name] = []
        with torch.no_grad():
            for p in prompts:
                ids = tok(p, return_tensors="pt").input_ids
                logits[name].append(m(ids).logits[0].float())
        del m
    agree = total = 0
    kls, maxdiff = [], 0.0
    for a, b in zip(logits["granite"], logits["llama"]):
        agree += (a.argmax(-1) == b.argmax(-1)).sum().item()
        total += a.shape[0]
        pa, pb = a.log_softmax(-1), b.log_softmax(-1)
        kls.append((pa.exp() * (pa - pb)).sum(-1).mean().item())
        maxdiff = max(maxdiff, (a - b).abs().max().item())
    res = {"top1_agree": agree / total, "mean_kl": sum(kls) / len(kls), "max_logit_diff": maxdiff,
           "tokens": total}
    print("verify:", res)
    assert res["top1_agree"] > 0.97 and res["mean_kl"] < 1e-3, "conversion is NOT equivalent"
    (DST / "conversion_check.json").write_text(json.dumps(res, indent=1))
    print("OK: Llama checkpoint matches Granite")


if __name__ == "__main__":
    convert()
    verify()
