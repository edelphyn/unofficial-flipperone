---
license: apache-2.0
tags:
- flipper-one
- debian
- rag
- code
---

# Flipper One assistant: training and release code (v0.2, work in progress)

> **Branch `llm_0.2`: the Delphyn v0.2 rewrite, in progress.** v0.2 removes tool calling (each model runs on
> its own), keeps the *do* and *teach* modes, and adds retrieval from public knowledge packs, phishing/spam/
> malware identification, coding, and log/radio-data analysis. The design is in
> [`docs/v0.2/`](docs/v0.2/PLAN.md). The released v0.1 code is on the `LLM` branch; until v0.2 ships, the code
> below is partly v0.1's and changes often.


This repo holds the code that builds the on-device assistant models for the Flipper One (RK3576, Debian 13). The models are in the [Flipper One assistant collections](https://huggingface.co/espressocheese).

**Docs website:** https://espressocheese-flipper-one-assistant-docs.static.hf.space

## Run the models on your computer (one script)

The Delphyn app sets up everything on a new computer and opens a chat window: the llama.cpp engine
for your system (NVIDIA, Vulkan, Apple Metal or CPU), the models you choose (GGUF files, with a short
description of each before anything downloads) and the knowledge base the models search. No admin
rights needed; everything lives in one folder (`~/.delphyn`, or `%LOCALAPPDATA%\Delphyn` on Windows).

Linux and macOS:

```sh
curl -LsSf https://raw.githubusercontent.com/Ethereal-Delphyn-Development/unofficial-flipperone/LLM/LLM/app/install.sh | sh
```

Windows (x64 and ARM64), in PowerShell:

```powershell
powershell -ExecutionPolicy Bypass -c "irm https://raw.githubusercontent.com/Ethereal-Delphyn-Development/unofficial-flipperone/LLM/LLM/app/install.ps1 | iex"
```

Afterwards:

| Command | What it does |
|---|---|
| `delphyn start` | Checks everything is installed (fixes what's missing), starts the model, opens the chat window |
| `delphyn stop` | Stops it (Ctrl+C in its terminal, or Quit in the window, does the same) |
| `delphyn models` | Add or remove models |
| `delphyn check` / `delphyn update` | Look for newer models, engine, knowledge base or app / install them (asks first) |
| `delphyn login` | Log in to Hugging Face, for knowledge datasets that need you to accept their terms |

On Windows, use the **Delphyn Chat** Start menu entry, or `%LOCALAPPDATA%\Delphyn\delphyn.cmd start`.

This is a preview for trying the models on a PC: only the `knowledge` tool works (the model is told the
other tools aren't available yet). All twelve Delphyn models are listed: models still in training show
"coming soon", and the Dory-based models are unavailable for inference until llama.cpp supports them.
The app's code is in [`app/`](app/).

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
| `lab/` | Podman lab: Debian 13 containers shaped like a Flipper One, and intentionally vulnerable targets used for real tool runs |
| `docs/` | Model plan, SFT mix notes, quantization notes |

Training data, model weights and environments are not included. Several scripts assume the local layout (`models/`, `data/`, `envs/`) and llama.cpp / RKLLM toolkits installed separately.

## License

The code is Apache-2.0 (see `LICENSE`). The model weights are licensed separately; see each model card (the fine-tunes are CC BY-NC 4.0).

The lab targets in `lab/targets/` are deliberately insecure; run them only in an isolated network.
