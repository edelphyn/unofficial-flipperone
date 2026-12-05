---
license: cc-by-nc-4.0
base_model: LiquidAI/LFM2.5-1.2B-Instruct
tags: [flipper-one, flipper-one-4gb, default-model, npu, tool-calling, debian, rkllm, gguf, work-in-progress]
---
# Delphyn Nano Pacific

Delphyn Nano Pacific is a Flipper One Assistant model: a fine-tune of [LiquidAI/LFM2.5-1.2B-Instruct](https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct)
for the Flipper One's 4 GB model: **a default option on the NPU**, next to
[Delphyn Nano Atlantic](https://huggingface.co/espressocheese/delphyn-nano-atlantic) on the CPU (newer and larger, but
the NPU toolkit doesn't support it yet). Hard requests escalate to [Delphyn Nano Arctic](https://huggingface.co/espressocheese/delphyn-nano-arctic) or [Delphyn Nano Antarctic](https://huggingface.co/espressocheese/delphyn-nano-antarctic) on the CPU.

Planned files:
- `rkllm/`: RKLLM w4a16 for the RK3576 NPU (Flipper One) and the RK3588 NPU (other boards).
- A GGUF for llama.cpp on the CPU.

{common}

**Upstream:** LFM2.5 by Liquid AI, released under the
[LFM Open License v1.0](https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct/blob/main/LICENSE). This is a modified
version of LFM2.5-1.2B-Instruct. Liquid AI's license and notices are retained and apply to this
derivative.
