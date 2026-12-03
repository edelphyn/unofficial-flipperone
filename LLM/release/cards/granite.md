---
license: cc-by-nc-4.0
base_model: ibm-granite/granite-4.1-3b
tags: [flipper-one, flipper-one-8gb, default-model, npu, tool-calling, kali-linux, rkllm, gguf, work-in-progress]
---
# Flipper One Assistant: Granite 4.1 3B

Fine-tune of [ibm-granite/granite-4.1-3b](https://huggingface.co/ibm-granite/granite-4.1-3b) for
the Flipper One's 8 GB model: **a default option on the NPU**, the more capable (and larger) of the two NPU choices.

Planned files:
- `rkllm/`: RKLLM w4a16 for the RK3576 NPU (Flipper One) and the RK3588 NPU (other boards).
- A GGUF for llama.cpp on the CPU.

RKLLM doesn't support Granite's architecture, so the NPU files are built from an exactly
equivalent Llama form of the weights. Granite's four scaling constants are folded into the weights,
and we verify that the outputs match before exporting.

{common}

**Upstream:** Granite 4.1 by IBM, released under Apache 2.0.
