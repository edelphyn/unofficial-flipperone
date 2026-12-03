---
license: cc-by-nc-4.0
base_model: LiquidAI/LFM2.5-1.2B-Instruct
tags: [flipper-one, flipper-one-8gb, default-model, npu, tool-calling, kali-linux, rkllm, gguf, work-in-progress]
---
# Flipper One Assistant: LFM2.5-1.2B

Fine-tune of [LiquidAI/LFM2.5-1.2B-Instruct](https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct)
for the Flipper One's 8 GB model: **a default option on the NPU**, the lighter and faster of
the two NPU choices.

Planned files:
- `rkllm/`: RKLLM w4a16 for the RK3576 NPU (Flipper One) and the RK3588 NPU (other boards).
- A GGUF for llama.cpp on the CPU.

{common}

**Upstream:** LFM2.5 by Liquid AI, released under the LFM Open License v1.0. This is a modified
version of LFM2.5-1.2B-Instruct. Liquid AI's license and notices are retained and apply to this
derivative.
