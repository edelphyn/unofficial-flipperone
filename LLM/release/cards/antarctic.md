---
license: cc-by-nc-4.0
base_model: nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16
tags: [flipper-one, flipper-one-4gb, escalation-model, cpu, tool-calling, debian, gguf, looped-transformer, work-in-progress]
---
# Delphyn Nano Antarctic

Delphyn Nano Antarctic is a Flipper One Assistant model: a fine-tune of
[NVIDIA Nemotron Labs Dory 1.0 4B](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16) packaged for
the **4 GB Flipper One** as an **escalation option** (the other is [Delphyn Nano Arctic](https://huggingface.co/espressocheese/delphyn-nano-arctic)). It runs on the
CPU and is swapped in when the default model ([Delphyn Nano Pacific](https://huggingface.co/espressocheese/delphyn-nano-pacific) or
[Delphyn Nano Atlantic](https://huggingface.co/espressocheese/delphyn-nano-atlantic)) calls `escalate`, so only one model is loaded at a time.

Dory is a looped model: a middle block of layers runs several times per token. That gives a
small 4B model more reasoning depth, at the cost of more compute per token. Expect escalated
answers to be thorough but slow on the Flipper One's CPU.

Planned file: a ~3-bit GGUF for llama.cpp, sized to fit the ~3 GB left after the OS and tool headroom
(exact type picked by measured peak RAM and quality loss). It is the same fine-tune as
[Delphyn Micro Antarctic](https://huggingface.co/espressocheese/delphyn-micro-antarctic), which the 8 GB Flipper One uses at higher precision.

**Runtime note:** Dory needs a llama.cpp build with Dory support. Until
[ggml-org/llama.cpp#30306](https://github.com/ggml-org/llama.cpp/pull/30306) is merged, use the
Dory-enabled build referenced in NVIDIA's model card.

{common}

**Upstream:** Dory 1.0 by NVIDIA (Nemotron Labs), released under the
[OpenMDW License Agreement 1.1](https://openmdw.ai/license/1-1/). This is a modified version of Dory 1.0 4B;
a copy of that license and NVIDIA's notices ship with the weights.
