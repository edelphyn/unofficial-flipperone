---
license: apache-2.0
base_model: thinkingmachines/Inkling-2-Mini
tags: [flipper-one, flipper-one-16gb, escalation-model, cpu, tool-calling, debian, gguf, quantization, work-in-progress]
---
# Delphyn Mini Antarctic

Delphyn Mini Antarctic is the Flipper One Assistant's Inkling 2 Mini release: [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)
packaged for the **16 GB Flipper One** as an **escalation option** (the other is [Delphyn Mini Arctic](https://huggingface.co/espressocheese/delphyn-mini-arctic)). It runs on the CPU
with llama.cpp and answers instead when the default model ([Delphyn Mini Pacific](https://huggingface.co/espressocheese/delphyn-mini-pacific) or [Delphyn Mini Atlantic](https://huggingface.co/espressocheese/delphyn-mini-atlantic)) calls `escalate`.
v0.1 is the Flipper One fine-tune. The stock preview file from before it (Unsloth's quantization, below) stays in this repo.

## Stock preview file (before v0.1)

| File | Size | sha256 |
|---|---|---|
| `Inkling-2-Mini-UD-IQ3_XXS.gguf` | 11.66 GB | `fd9ccedae17c1bb89744612fbb46730b5275f2a342133d0419776bd1ae311657` |

This is **[Unsloth's](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) UD-IQ3_XXS quantization,
mirrored unmodified** (revision `8078d14`), so a Flipper One can download its whole model set
from this project. Credit for the quantization goes to Unsloth. Weights are stock Inkling 2 Mini:
the Flipper One fine-tune is the v0.1 file.

**Why this file.** We built three custom quantizations under the same 12.3 GB weight budget,
guided by an importance matrix from Flipper One tool conversations, and compared them with
Unsloth's file. We measured KL divergence from the effectively lossless Q8_K_XL on held-out
in-domain text (20 × 2,048 tokens). Unsloth's file was the smallest and the most accurate, so we
ship it:

| Candidate | Size | Mean KLD ↓ | 99th pct KLD ↓ | Same top token ↑ | PPL |
|---|---|---|---|---|---|
| **Unsloth UD-IQ3_XXS (shipped)** | **11.66 GB** | **0.0362** | **0.477** | **94.9%** | **2.287** |
| Ours D3: IQ3_XXS gate/up, IQ4_XS down, Q6_K attention | 12.09 GB | 0.0415 | 0.551 | 94.7% | 2.306 |
| Ours D1b: loop blocks IQ3_S, IQ4_XS down, Q5_K attention | 12.26 GB | 0.0407 | 0.528 | 94.6% | 2.315 |
| Ours D2: loop blocks IQ3_S, outer blocks IQ2_S | 11.96 GB | 0.0420 | 0.548 | 94.5% | 2.312 |
| llama.cpp automatic allocation to 12.3 GB | 12.29 GB | 0.0471 | 0.616 | 94.2% | 2.333 |

The likely reason: Unsloth keeps the down-projection experts in their released NVFP4 format,
while our recipes re-quantized them. We used that lesson when quantizing the v0.1 fine-tune (expert weights kept in NVFP4).

## Running it on the Flipper One

Fits the 16 GB model with a 64K context. Measured peak 13.22 GB with:

```bash
llama-server -m Inkling-2-Mini-UD-IQ3_XXS.gguf --jinja -c 65536 \
  --cache-type-k q8_0 --cache-type-v q4_0 -fa on
```

Only one large model is loaded at a time: the runtime unloads the default model before loading this one.

{common}

**Upstream:** Inkling 2 Mini by Thinking Machines Lab, released under Apache 2.0. Its
[Model Acceptable Use Policy](https://thinkingmachines.ai/model-acceptable-use-policy/) also applies. Quantization by
[Unsloth](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) (Apache 2.0).
