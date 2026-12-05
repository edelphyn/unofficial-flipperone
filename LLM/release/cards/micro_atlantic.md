---
license: cc-by-nc-4.0
base_model: google/gemma-4-E2B-it
tags: [flipper-one, flipper-one-8gb, default-model, cpu, tool-calling, debian, gguf, work-in-progress]
---
# Delphyn Micro Atlantic

Delphyn Micro Atlantic is a Flipper One Assistant model: a fine-tune of
[google/gemma-4-E2B-it](https://huggingface.co/google/gemma-4-E2B-it) for the Flipper One's 8 GB model:
**a default option on the CPU**, next to [Delphyn Micro Pacific](https://huggingface.co/espressocheese/delphyn-micro-pacific) on the NPU. Hard requests escalate to [Delphyn Micro Arctic](https://huggingface.co/espressocheese/delphyn-micro-arctic) or
[Delphyn Micro Antarctic](https://huggingface.co/espressocheese/delphyn-micro-antarctic) on the CPU.

Planned file: a Q8_0 GGUF for llama.cpp (measured peak 5.38 GB at 32K context). Gemma 4 E2B can't
use the NPU on the 8 GB model: the NPU toolkit keeps its per-layer embedding tables at 16-bit,
which makes a 7.3 GB file.

It is the same fine-tune as [Delphyn Mini Pacific](https://huggingface.co/espressocheese/delphyn-mini-pacific), which the 16 GB Flipper One runs on the NPU,
and [Delphyn Nano Arctic](https://huggingface.co/espressocheese/delphyn-nano-arctic) on the 4 GB model.

{common}

**Upstream:** Gemma 4 by Google, released under the [Apache License 2.0](https://ai.google.dev/gemma/docs/gemma_4_license).
This is a modified version of Gemma 4 E2B; a copy of the license and Google's notices ship with the weights.
