---
license: cc-by-nc-4.0
base_model: nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16
tags: [flipper-one, flipper-one-4gb, flipper-one-8gb, escalation-model, cpu, tool-calling, kali-linux, gguf, looped-transformer, work-in-progress]
---
# Flipper One Assistant: Dory 1.0 4B

Fine-tune of [NVIDIA Nemotron Labs Dory 1.0 4B](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16)
as the **escalation model for the 4 GB and 8 GB Flipper One**. It runs on the CPU and is swapped
in when the default model calls `escalate`, so only one model is loaded at a time.

Dory is a looped model: a middle block of layers runs several times per token. That gives a
small 4B model more reasoning depth, at the cost of more compute per token. Expect escalated
answers to be thorough but slow on the Flipper One's CPU.

Planned files, GGUF for llama.cpp at one quantization per tier (exact types picked by measured
peak RAM and quality loss):

| Flipper One | Quantization | Target |
|---|---|---|
| 4 GB | ~3-bit | fits the ~3 GB left after the OS and tool headroom |
| 8 GB | ~4–5-bit | higher quality, still under the 8 GB model budget |

**Runtime note:** Dory needs a llama.cpp build with Dory support. Until
[ggml-org/llama.cpp#30306](https://github.com/ggml-org/llama.cpp/pull/30306) is merged, use the
Dory-enabled build referenced in NVIDIA's model card.

{common}

**Upstream:** Dory 1.0 by NVIDIA (Nemotron Labs), released under the
[OpenMDW License Agreement 1.1](https://openmdw.ai/license/1-1/). A copy of that license and
NVIDIA's notices ship with the weights.
