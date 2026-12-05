---
license: cc-by-nc-4.0
base_model: LiquidAI/LFM3-1.7B
tags: [flipper-one, flipper-one-4gb, default-model, cpu, tool-calling, debian, gguf, work-in-progress]
---
# Delphyn Nano Atlantic

Delphyn Nano Atlantic is a Flipper One Assistant model: a fine-tune of [LiquidAI/LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B) for the
Flipper One's 4 GB model, run on the CPU with llama.cpp (thinking mode off). It is one of the two
4 GB defaults; the other is [Delphyn Nano Pacific](https://huggingface.co/espressocheese/delphyn-nano-pacific) on the NPU.

Planned files: GGUF (Q4_K_M) for llama.cpp.

{common}

**Upstream:** LFM3 by Liquid AI, released under the
[LFM Open License v1.0](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/main/LICENSE). This is a modified
version of LFM3-1.7B; Liquid AI's license and notices are retained and apply to this derivative.
