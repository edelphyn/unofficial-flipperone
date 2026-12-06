---
license: cc-by-nc-4.0
base_model: ibm-granite/granite-4.2-8b
tags: [flipper-one, flipper-one-8gb, default-model, npu, tool-calling, debian, rkllm, gguf, work-in-progress]
---
# Delphyn Micro Pacific

Delphyn Micro Pacific is a Flipper One Assistant model: a fine-tune of [ibm-granite/granite-4.2-8b](https://huggingface.co/ibm-granite/granite-4.2-8b)
for the Flipper One's 8 GB model: **a default option on the NPU**, next to [Delphyn Micro Atlantic](https://huggingface.co/espressocheese/delphyn-micro-atlantic) on the CPU.
Hard requests escalate to [Delphyn Micro Arctic](https://huggingface.co/espressocheese/delphyn-micro-arctic) or [Delphyn Micro Antarctic](https://huggingface.co/espressocheese/delphyn-micro-antarctic) on the CPU.

Planned files:
- `rkllm/`: RKLLM w4a16 for the RK3576 NPU (Flipper One) and the RK3588 NPU (other boards).
- A GGUF for llama.cpp on the CPU.

RKLLM doesn't support Granite's architecture, so the NPU files are built from an exactly
equivalent Llama form of the weights. Granite's attention scaling constant is folded into the weights,
and we verify that the outputs match before exporting.

{common}

**Upstream:** Granite 4.2 by IBM, released under the Apache License 2.0. This is a modified version of
Granite 4.2 8B; a copy of the license and IBM's notices ship with the weights.
