---
license: cc-by-nc-4.0
base_model: google/gemma-4-E2B-it
tags: [flipper-one, flipper-one-4gb, escalation-model, cpu, tool-calling, debian, gguf, work-in-progress]
---
# Delphyn Nano Arctic

Delphyn Nano Arctic is a Flipper One Assistant model: a fine-tune of
[google/gemma-4-E2B-it](https://huggingface.co/google/gemma-4-E2B-it) packaged for the **4 GB Flipper One** as an
**escalation option** (the other is [Delphyn Nano Antarctic](https://huggingface.co/espressocheese/delphyn-nano-antarctic)). It runs on the CPU and is swapped
in when the default model ([Delphyn Nano Pacific](https://huggingface.co/espressocheese/delphyn-nano-pacific) or [Delphyn Nano Atlantic](https://huggingface.co/espressocheese/delphyn-nano-atlantic)) calls
`escalate`, so only one model is loaded at a time.

Planned file: a ~4-bit GGUF for llama.cpp, **if it fits**. Gemma's per-layer embedding tables are
lookups that can stay in storage (memory-mapped), so far less than the file size needs to be in RAM.
We're measuring this before we commit.

It is the same fine-tune as [Delphyn Mini Pacific](https://huggingface.co/espressocheese/delphyn-mini-pacific) (16 GB Flipper One) and [Delphyn Micro Atlantic](https://huggingface.co/espressocheese/delphyn-micro-atlantic) (8 GB), quantized
for the 4 GB model.

{common}

**Upstream:** Gemma 4 by Google, released under the [Apache License 2.0](https://ai.google.dev/gemma/docs/gemma_4_license).
This is a modified version of Gemma 4 E2B; a copy of the license and Google's notices ship with the weights.
