---
license: cc-by-nc-4.0
base_model: google/gemma-4-E2B-it
tags: [flipper-one, flipper-one-16gb, default-model, npu, tool-calling, debian, rkllm, gguf, work-in-progress, cpu]
---
# Delphyn Mini Pacific

Delphyn Mini Pacific is a Flipper One Assistant model: a fine-tune of [google/gemma-4-E2B-it](https://huggingface.co/google/gemma-4-E2B-it)
for the Flipper One's 16 GB model: the **faster default option, on the NPU**. The other option is
[Delphyn Mini Atlantic](https://huggingface.co/espressocheese/delphyn-mini-atlantic), which is smarter but slower. Hard requests escalate to [Delphyn Mini Arctic](https://huggingface.co/espressocheese/delphyn-mini-arctic) or [Delphyn Mini Antarctic](https://huggingface.co/espressocheese/delphyn-mini-antarctic) on the CPU.

Planned files:
- `rkllm/`: RKLLM w4a16 for the RK3576 NPU (Flipper One) and the RK3588 NPU (other boards).
- GGUF for llama.cpp on the CPU:
  - The **8 GB Flipper One** gets the same fine-tune as a separate Q8_0 release, [Delphyn Micro Atlantic](https://huggingface.co/espressocheese/delphyn-micro-atlantic).
  - The **4 GB Flipper One** gets it as a separate ~4-bit release,
    [Delphyn Nano Arctic](https://huggingface.co/espressocheese/delphyn-nano-arctic). Gemma's per-layer embedding tables are lookups
    that can stay in storage (memory-mapped), so far less than the file size needs to be in RAM.
    We're measuring this before we commit.

{common}

**Upstream:** Gemma 4 by Google, released under the [Apache License 2.0](https://ai.google.dev/gemma/docs/gemma_4_license).
This is a modified version of Gemma 4 E2B; a copy of the license and Google's notices ship with the weights.
