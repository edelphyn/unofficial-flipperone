---
license: cc-by-nc-4.0
base_model: google/gemma-4-E4B-it
tags: [flipper-one, flipper-one-8gb, escalation-model, cpu, tool-calling, debian, gguf, work-in-progress]
---
# Delphyn Micro Arctic

Delphyn Micro Arctic is a Flipper One Assistant model: a fine-tune of
[google/gemma-4-E4B-it](https://huggingface.co/google/gemma-4-E4B-it) packaged for the **8 GB Flipper One** as an
**escalation option** (the other is [Delphyn Micro Antarctic](https://huggingface.co/espressocheese/delphyn-micro-antarctic)). It runs on the CPU and is swapped in when the default
model ([Delphyn Micro Pacific](https://huggingface.co/espressocheese/delphyn-micro-pacific) or [Delphyn Micro Atlantic](https://huggingface.co/espressocheese/delphyn-micro-atlantic)) calls `escalate`, so only one model is loaded at a time.

Planned file: a q4_0 GGUF for llama.cpp, starting from Google's quantization-aware checkpoint
(about 6 GB peak at 32K context; being measured).

It is the same fine-tune as [Delphyn Mini Atlantic](https://huggingface.co/espressocheese/delphyn-mini-atlantic), which the 16 GB Flipper One runs on the NPU.

{common}

**Upstream:** Gemma 4 by Google, released under the [Apache License 2.0](https://ai.google.dev/gemma/docs/gemma_4_license).
This is a modified version of Gemma 4 E4B; a copy of the license and Google's notices ship with the weights.
