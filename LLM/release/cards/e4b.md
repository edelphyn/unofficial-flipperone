---
license: cc-by-nc-4.0
base_model: google/gemma-4-E4B-it
tags: [flipper-one, flipper-one-16gb, default-model, npu, tool-calling, debian, rkllm, gguf, work-in-progress]
---
# Delphyn Mini Atlantic

Delphyn Mini Atlantic is a Flipper One Assistant model: a fine-tune of [google/gemma-4-E4B-it](https://huggingface.co/google/gemma-4-E4B-it)
for the Flipper One's 16 GB model: a **default option on the NPU**, the smarter, slower alternative to
[Delphyn Mini Pacific](https://huggingface.co/espressocheese/delphyn-mini-pacific). Hard requests escalate to [Delphyn Mini Arctic](https://huggingface.co/espressocheese/delphyn-mini-arctic) or [Delphyn Mini Antarctic](https://huggingface.co/espressocheese/delphyn-mini-antarctic) on the CPU. The 8 GB Flipper
One gets the same fine-tune as a separate CPU escalation release, [Delphyn Micro Arctic](https://huggingface.co/espressocheese/delphyn-micro-arctic). The estimated file is about 10.5 GB (RKLLM keeps Gemma's embedding tables at 16-bit),
  about 11.5 GB in use at the 16K NPU context.

Planned files:
- A GGUF (q4_0, starting from Google's quantization-aware checkpoint) for llama.cpp on the CPU (the same file as Delphyn Micro Arctic).
- `rkllm/`: RKLLM w4a16 for the RK3576 NPU (Flipper One) and the RK3588 NPU (other boards).

{common}

**Upstream:** Gemma 4 by Google, released under the [Apache License 2.0](https://ai.google.dev/gemma/docs/gemma_4_license).
This is a modified version of Gemma 4 E4B; a copy of the license and Google's notices ship with the weights.
