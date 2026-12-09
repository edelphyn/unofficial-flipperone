---
license: cc-by-nc-4.0
base_model: openai/gpt-oss-120b
tags: [flipper-one, delphyn-ultra, tiiny, mixture-of-experts, tool-calling, debian, gguf, work-in-progress]
---
# Delphyn Ultra Pacific

Delphyn Ultra Pacific is one of the three largest Flipper One Assistant models: a fine-tune of
[openai/gpt-oss-120b](https://huggingface.co/openai/gpt-oss-120b) for machines with **80 GB of memory**, such as a Tiiny.
Its training time is **strictly capped at 2 hours**.

## The base model

gpt-oss-120b by OpenAI is a mixture-of-experts model with **117B parameters**, of which about
**5B are active** for each token (4 of 128 experts, 36 layers). It ships with its experts already in
4-bit MXFP4, so it fits in about 63 GB, and it uses OpenAI's harmony chat format with built-in tool calling.
Delphyn Ultra Pacific answers in harmony's final channel directly (reasoning effort "low", no long thinking).

## Training: strictly 2 hours

**Every Delphyn Ultra model trains for 2 hours at most, strictly.** The cap counts only time spent in
training steps. It is saved after every step, so a crash or restart continues with whatever is left
of the 2 hours instead of starting a new 2 hours, and no step starts unless the time left covers it.
The learning-rate schedule is fitted to the steps that fit in the window. Loading the model,
measuring held-out loss before and after, merging, quantizing and evaluating are outside the cap.

Training uses the same Flipper One data as the rest of the Delphyn family (tool calls on the device,
Debian and Linux commands, networking and hardware work, and when to ask before acting). LoRA
adapters (rank 16 on attention; the MXFP4 experts and the router stay frozen and ship exactly as OpenAI released them) are merged into the weights afterwards. The other Delphyn models train on their
full data sample without a time limit, so a Delphyn Ultra model sees far fewer examples than they do:
it is a light fine-tune that mostly teaches the Flipper One's tools, conventions and system prompt to
a model that is already strong. We compare it with the untouched gpt-oss-120b on the same tests as the other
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
- A GGUF for llama.cpp with the experts in MXFP4 as OpenAI released them (about 63 GB), which fits
  80 GB with room for the context cache and the operating system.
- The merged weights in the original checkpoint layout, in a separate repository.

{common}

**Upstream:** gpt-oss-120b by OpenAI, released under the
[Apache License 2.0](https://huggingface.co/openai/gpt-oss-120b/blob/main/LICENSE) together with OpenAI's
[gpt-oss usage policy](https://huggingface.co/openai/gpt-oss-120b/blob/main/USAGE_POLICY); copies of both ship with the weights.
