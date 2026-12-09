#!/usr/bin/env python3
"""The three Delphyn Ultra models (80 GB machines such as a Tiiny; not Flipper One tiers), user 2026-12-07.

Each is a LoRA fine-tune with MLX, released and evaluated (fine-tune vs its untouched base, quantized the same
way). v0.1 capped training at 2 hours; v0.2 trains the full schedule with no time cap (user 2026-12-09):

  Atlantic  Laguna S 2.1 (Poolside)    118B MoE, ~8B active   bf16 -> IQ4_XS (imatrix)
  Pacific   gpt-oss-120b (OpenAI)      117B MoE, ~5B active   MXFP4 experts kept as shipped -> MXFP4_MOE
  Indian    Mistral Small 4 (Mistral)  119B MoE, ~6B active   FP8 -> bf16 -> IQ4_XS (imatrix)

Key = the card / build_cards.REPOS key; "ultra" stays Laguna's key (its files and runs already use it).
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

ULTRA = {
    "ultra": dict(
        ocean="Atlantic", label="Laguna S 2.1", maker="Poolside",
        base_repo="poolside/Laguna-S-2.1", base_rev="0f573140834b11cfac0c2af97a101a7a69a13e22",
        base="models/laguna-s-2.1", run="runs/ultra-sft", base_tag="laguna",
        raw="flipper-one-assistant-laguna-s-2.1", upstream_license="LICENSE.md",
        upstream_license_name="OpenMDW License 1.1",
        # attention, the dense first-layer MLP and each MoE layer's shared expert; routed experts frozen
        keys=["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
              "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
              "mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj", "mlp.shared_expert.down_proj"],
        template_kwargs={"enable_thinking": False}, quants=("IQ4_XS", "IQ3_M"), imatrix=True,
        sampling={"temperature": 1.0, "top_k": 20, "top_p": 1.0},  # Poolside's generation_config
        weights_gb=235),
    "ultra_pacific": dict(
        ocean="Pacific", label="gpt-oss-120b", maker="OpenAI",
        base_repo="openai/gpt-oss-120b", base_rev="b5c939de8f754692c1647ca79fbf85e8c1e70f8a",
        base="models/gpt-oss-120b", run="runs/ultra_pacific-sft", base_tag="gptoss",
        raw="flipper-one-assistant-gpt-oss-120b", upstream_license="LICENSE",
        upstream_license_name="Apache License 2.0",
        # the checkpoint keeps attention in bf16 and the experts in MXFP4: LoRA on attention only, so the
        # merge touches bf16 tensors and the experts ship bit-exact as OpenAI released them
        keys=["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj"],
        # harmony format: trained answers go straight to the final channel (no analysis), "low" effort
        template_kwargs={"reasoning_effort": "low"}, quants=("MXFP4_MOE",), imatrix=False,
        sampling={"temperature": 1.0, "top_p": 1.0},  # OpenAI's recommendation
        weights_gb=65),
    "ultra_indian": dict(
        ocean="Indian", label="Mistral Small 4", maker="Mistral AI",
        base_repo="mistralai/Mistral-Small-4-119B-2603", base_rev="7ecb947bde3885a67436a956c76681660eb32456",
        base="models/mistral-small-4", run="runs/ultra_indian-sft", base_tag="mistral4",
        raw="flipper-one-assistant-mistral-small-4", upstream_license=None,
        upstream_license_name="Apache License 2.0",
        # MLA attention projections (kv_b_proj is folded into MLX's embed_q/unembed_out, so it stays frozen)
        # and each MoE layer's shared expert; routed experts and the router frozen
        keys=["self_attn.q_a_proj", "self_attn.q_b_proj", "self_attn.kv_a_proj_with_mqa", "self_attn.o_proj",
              "mlp.shared_experts.gate_proj", "mlp.shared_experts.up_proj", "mlp.shared_experts.down_proj"],
        template_kwargs={"reasoning_effort": "none"}, quants=("IQ4_XS", "IQ3_M"), imatrix=True,
        sampling={"temperature": 0.7, "top_p": 1.0},
        weights_gb=120),
}
ORDER = ["ultra", "ultra_pacific", "ultra_indian"]


def spec(key):
    s = dict(ULTRA[key], key=key)
    s["base_path"], s["run_path"] = ROOT / s["base"], ROOT / s["run"]
    s["tokens"] = ROOT / f"data/sft/{key}.tokens.npz"
    s["calib"] = ROOT / f"data/calib/{key}"
    s["title"] = f"Delphyn Ultra {s['ocean']}"
    return s
