---
license: cc-by-nc-4.0
base_model: google/gemma-4-E4B-it
tags: [flipper-one, flipper-one-8gb, flipper-one-16gb, escalation-model, default-model, cpu, npu, tool-calling, kali-linux, rkllm, gguf, work-in-progress]
---
# Flipper One Assistant: Gemma 4 E4B

Fine-tune of [google/gemma-4-E4B-it](https://huggingface.co/google/gemma-4-E4B-it), used in two roles:
- **8 GB Flipper One: escalation option** (the other is the smaller Dory 1.0 4B). It runs on the CPU and is swapped in when the NPU
  default calls `escalate`, so only one model is loaded at a time.
- **16 GB Flipper One: default option, on the NPU.** It's the smarter, slower alternative to
  Gemma 4 E2B. The estimated file is about 10.5 GB (RKLLM keeps Gemma's embedding tables at 16-bit),
  about 11.5 GB in use at the 16K NPU context.

Planned files:
- A GGUF (q4_0, starting from Google's quantization-aware checkpoint) for llama.cpp on the CPU.
- `rkllm/`: RKLLM w4a16 for the RK3576 NPU (Flipper One) and the RK3588 NPU (other boards).

{common}

**Upstream:** Gemma 4 by Google, released under Apache 2.0. Use of Gemma is also subject to
Google's terms for Gemma.
