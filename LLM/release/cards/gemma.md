---
license: cc-by-nc-4.0
base_model: google/gemma-4-E2B-it
tags: [flipper-one, flipper-one-4gb, flipper-one-8gb, flipper-one-16gb, default-model, npu, tool-calling, kali-linux, rkllm, gguf, work-in-progress, cpu]
---
# Flipper One Assistant: Gemma 4 E2B

Fine-tune of [google/gemma-4-E2B-it](https://huggingface.co/google/gemma-4-E2B-it): the
**faster default option on the 16 GB Flipper One**, running on the NPU. The other option is
[Gemma 4 E4B](https://huggingface.co/espressocheese/flipper-one-assistant-gemma-4-e4b), which is smarter but slower.

Planned files:
- `rkllm/`: RKLLM w4a16 for the RK3576 NPU (Flipper One) and the RK3588 NPU (other boards).
- GGUF for llama.cpp on the CPU:
  - Q8_0 for the **8 GB Flipper One** (a default option next to the NPU models; measured peak 5.38 GB at 32K context).
  - ~4-bit for the **4 GB Flipper One**, if it fits. Gemma's per-layer embedding tables are lookups
    that can stay in storage (memory-mapped), so far less than the file size needs to be in RAM.
    We're measuring this before we commit.

{common}

**Upstream:** Gemma 4 by Google, released under Apache 2.0. Use of Gemma is also subject to
Google's terms for Gemma.
