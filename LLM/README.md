---
license: apache-2.0
tags:
- flipper-one
- kali-linux
- tool-calling
- code
---

# Flipper One assistant: training and release code

This repo holds the code that builds the on-device assistant models for the Flipper One (RK3576, Kali Linux). The models are in the [Flipper One assistant collections](https://huggingface.co/espressocheese).

**Docs website:** https://espressocheese-flipper-one-assistant-docs.static.hf.space

**Want to train a different base model (Qwen, Llama, ...)?** See [docs/CUSTOM_MODELS.md](docs/CUSTOM_MODELS.md).

**Where the training data comes from:** [docs/DATA_SOURCES.md](docs/DATA_SOURCES.md) lists every source, how it was made and its license.

## Contents

| Path | What it is |
|---|---|
| `data/tools/` | Tool definitions (`tools.json`) and the script that builds them |
| `tools/` | Tool runtimes: shell (lab sandbox), Flipper Zero CLI, knowledge base, loop guard |
| `scripts/gen_tool_data.py` | Synthetic conversation generator (teacher model, simulated hardware, real shell tools in an isolated lab) |
| `scripts/prompt_index.py` | Cross-round prompt dedup (embedding similarity) |
| `scripts/validate_samples.py` | Second-model validation of generated samples |
| `scripts/build_sft_mix.py` | Builds the SFT mix (generated data, public datasets, do/teach modes) |
| `scripts/train_sft.py` | LoRA fine-tuning |
| `scripts/granite_to_llama.py` | Granite → Llama weight fold for RKLLM (NPU) export |
| `scripts/build_knowledge.py`, `build_ham_pool.py` | On-device knowledge base (incl. NCVEC ham pools, 47 CFR Part 97) |
| `scripts/eval_harness.py` | Evaluation |
| `scripts/build_cards.py`, `release/cards/` | Model card sources |
| `lab/` | Podman lab: Kali container and intentionally vulnerable targets used for real tool runs |
| `docs/` | Model plan, SFT mix notes, quantization notes |

Training data, model weights and environments are not included. Several scripts assume the local layout (`models/`, `data/`, `envs/`) and llama.cpp / RKLLM toolkits installed separately.

## License

The code is Apache-2.0 (see `LICENSE`). The model weights are licensed separately; see each model card (the fine-tunes are CC BY-NC 4.0).

The lab targets in `lab/targets/` are deliberately insecure; run them only in an isolated network.
