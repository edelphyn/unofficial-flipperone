---
license: cc-by-nc-4.0
base_model: google/gemma-4-26B-A4B-it
tags: [flipper-one, flipper-one-16gb, escalation-model, cpu, tool-calling, debian, gguf, mixture-of-experts, work-in-progress]
---
# Delphyn Mini Arctic

Delphyn Mini Arctic is a Flipper One Assistant model: a fine-tune of [google/gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it)
packaged for the **16 GB Flipper One** as an **escalation option** (the other is [Delphyn Mini Antarctic](https://huggingface.co/espressocheese/delphyn-mini-antarctic)). It runs
on the CPU with llama.cpp and is swapped in when the default model ([Delphyn Mini Pacific](https://huggingface.co/espressocheese/delphyn-mini-pacific) or [Delphyn Mini Atlantic](https://huggingface.co/espressocheese/delphyn-mini-atlantic) on the NPU)
calls `escalate`, so only one model is loaded at a time.

It's a mixture-of-experts model: 26B parameters, about 4B active per token, so it runs at small-model
speed on the CPU. It's too large for the NPU in 16 GB.

Planned files: a ~3-bit GGUF for llama.cpp (about 11.4 GB, the same size class as Inkling's file),
picked by measured peak RAM and quality loss. It is fine-tuned in v0.1, like Inkling.

{common}

**Upstream:** Gemma 4 by Google, released under the [Apache License 2.0](https://ai.google.dev/gemma/docs/gemma_4_license).
This is a modified version of Gemma 4 26B A4B; a copy of the license and Google's notices ship with the weights.
