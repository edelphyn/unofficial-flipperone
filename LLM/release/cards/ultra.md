---
license: cc-by-nc-4.0
base_model: poolside/Laguna-S-2.1
tags: [flipper-one, delphyn-ultra, tiiny, mixture-of-experts, tool-calling, debian, gguf, work-in-progress]
---
# Delphyn Ultra

Delphyn Ultra is the largest Flipper One Assistant model: a fine-tune of [poolside/Laguna-S-2.1](https://huggingface.co/poolside/Laguna-S-2.1)
for a **Tiiny with 80 GB of memory**. It doesn't run on the Flipper One itself; it is the
Delphyn family's biggest model, for the same Flipper One work on a much larger machine.

## The base model

Laguna S 2.1 by Poolside is a mixture-of-experts model with **118B parameters**, of which about
**8B are active** for each token (10 of 256 experts plus a shared expert, 48 layers). It is built
for agentic coding and long, multi-step tool use, with a context window of up to 1M tokens.

## Training

Delphyn Ultra is trained on the same Flipper One data as the rest of the Delphyn family (tool
calls on the device, Debian and Linux commands, networking and hardware work, and when to ask
before acting), with LoRA adapters merged into the weights afterwards.

Training time is **capped at 2 hours**, with the learning-rate schedule fitted to that window. The
other Delphyn models train on their full data sample without a time limit, so Delphyn Ultra sees
far fewer examples than they do: it is a light fine-tune that mostly teaches the Flipper One's
tools, conventions and system prompt to a model that is already strong. We compare it with the
untouched Laguna S 2.1 on the same tests as the other models and publish the results here.

Planned files:
- A GGUF for llama.cpp sized for the Tiiny's 80 GB (weights, context cache and the operating
  system together). At 118B parameters, 4-bit quantization is about 65 GB; we measure quality
  and memory before choosing the exact quantization.
- The merged full-precision weights, in a separate repository.

{common}

**Upstream:** Laguna S 2.1 by Poolside, released under the
[OpenMDW License 1.1](https://huggingface.co/poolside/Laguna-S-2.1/blob/main/LICENSE.md); a copy of the license and
Poolside's notices ship with the weights.
