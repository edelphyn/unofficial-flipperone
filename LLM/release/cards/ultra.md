---
license: cc-by-nc-4.0
base_model: poolside/Laguna-S-2.1
tags: [flipper-one, delphyn-ultra, tiiny, mixture-of-experts, tool-calling, debian, gguf, work-in-progress]
---
# Delphyn Ultra Atlantic

Delphyn Ultra Atlantic is one of the three largest Flipper One Assistant models: a fine-tune of
[poolside/Laguna-S-2.1](https://huggingface.co/poolside/Laguna-S-2.1) for machines with **80 GB of memory**, such as a Tiiny.
Its training time is **strictly capped at 2 hours**.

## The base model

Laguna S 2.1 by Poolside is a mixture-of-experts model with **118B parameters**, of which about
**8B are active** for each token (10 of 256 experts plus a shared expert, 48 layers). It is built
for agentic coding and long, multi-step tool use, with a context window of up to 1M tokens.

## Training: strictly 2 hours

**Every Delphyn Ultra model trains for 2 hours at most, strictly.** The cap counts only time spent in
training steps. It is saved after every step, so a crash or restart continues with whatever is left
of the 2 hours instead of starting a new 2 hours, and no step starts unless the time left covers it.
The learning-rate schedule is fitted to the steps that fit in the window. Loading the model,
measuring held-out loss before and after, merging, quantizing and evaluating are outside the cap.

Training uses the same Flipper One data as the rest of the Delphyn family (tool calls on the device,
Debian and Linux commands, networking and hardware work, and when to ask before acting). LoRA
adapters (rank 16 on attention, the dense first-layer MLP and each layer's shared expert; the routed experts and router stay frozen) are merged into the weights afterwards. The other Delphyn models train on their
full data sample without a time limit, so a Delphyn Ultra model sees far fewer examples than they do:
it is a light fine-tune that mostly teaches the Flipper One's tools, conventions and system prompt to
a model that is already strong. We compare it with the untouched Laguna S 2.1 on the same tests as the other
models, quantized the same way, and publish the results here.

## Delphyn Ultra

Three models for machines with **80 GB of memory**, such as a Tiiny. They don't run on the Flipper One
itself: they are the Delphyn family's biggest models, for the same Flipper One work on a much larger machine.

| Model | Base | Size |
|---|---|---|
| [Delphyn Ultra Atlantic](https://huggingface.co/espressocheese/delphyn-ultra-atlantic) | Laguna S 2.1 (Poolside) | 118B mixture of experts, ~8B active |
| [Delphyn Ultra Pacific](https://huggingface.co/espressocheese/delphyn-ultra-pacific) | gpt-oss-120b (OpenAI) | 117B mixture of experts, ~5B active |
| [Delphyn Ultra Indian](https://huggingface.co/espressocheese/delphyn-ultra-indian) | Mistral Small 4 (Mistral AI) | 119B mixture of experts, ~6B active |

Planned files:
- A GGUF for llama.cpp sized for 80 GB (weights, context cache and the operating system
  together). At 118B parameters, 4-bit quantization is about 65 GB; we measure quality and memory
  before choosing the exact quantization.
- The merged full-precision weights, in a separate repository.

{common}

**Upstream:** Laguna S 2.1 by Poolside, released under the
[OpenMDW License 1.1](https://huggingface.co/poolside/Laguna-S-2.1/blob/main/LICENSE.md); a copy of the license and
Poolside's notices ship with the weights.
