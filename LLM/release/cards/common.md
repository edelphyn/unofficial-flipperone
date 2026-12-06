## Status

**Work in progress.** v0.1 is being released one model at a time; check this repo's
files for what is uploaded so far. Expect frequent updates.

## Project

A small family of local assistants for the [Flipper One](https://flipper.net/pages/flipper-one)
(Rockchip RK3576, Debian 13), sized per RAM tier:

| Flipper One | Default model (always loaded) | Escalation model (swapped in on `escalate`) |
|---|---|---|
| 4 GB | your choice: [Delphyn Nano Pacific](https://huggingface.co/espressocheese/delphyn-nano-pacific) (LFM2.5-1.2B, NPU) or [Delphyn Nano Atlantic](https://huggingface.co/espressocheese/delphyn-nano-atlantic) (LFM3-1.7B, CPU) | your choice: [Delphyn Nano Arctic](https://huggingface.co/espressocheese/delphyn-nano-arctic) (Gemma 4 E2B, CPU, ~4-bit) or [Delphyn Nano Antarctic](https://huggingface.co/espressocheese/delphyn-nano-antarctic) (Dory 1.0 4B, CPU, ~3-bit), if the RAM measurement confirms they fit |
| 8 GB | your choice: [Delphyn Micro Pacific](https://huggingface.co/espressocheese/delphyn-micro-pacific) (Granite 4.2 8B, NPU) or [Delphyn Micro Atlantic](https://huggingface.co/espressocheese/delphyn-micro-atlantic) (Gemma 4 E2B, CPU, Q8_0) | your choice: [Delphyn Micro Arctic](https://huggingface.co/espressocheese/delphyn-micro-arctic) (Gemma 4 E4B, CPU) or [Delphyn Micro Antarctic](https://huggingface.co/espressocheese/delphyn-micro-antarctic) (Dory 1.0 4B, CPU) |
| 16 GB | your choice: [Delphyn Mini Pacific](https://huggingface.co/espressocheese/delphyn-mini-pacific) (Gemma 4 E2B, faster) or [Delphyn Mini Atlantic](https://huggingface.co/espressocheese/delphyn-mini-atlantic) (Gemma 4 E4B, smarter) (NPU) | your choice: [Delphyn Mini Arctic](https://huggingface.co/espressocheese/delphyn-mini-arctic) (Gemma 4 26B A4B) or [Delphyn Mini Antarctic](https://huggingface.co/espressocheese/delphyn-mini-antarctic) (Inkling 2 Mini) (CPU) |

Only one model is loaded at a time: when the default calls `escalate`, the runtime swaps in the
bigger model, which answers the user directly. Any tier can point `escalate` at another model
instead. NPU builds (`rkllm/`) target the RK3576 in the Flipper One; RK3588 builds (8-bit, as that
chip has no 4-bit weights) come in a later release. Every model also has a GGUF for llama.cpp on the CPU.

All models share one tool set (shell and security tools, Wi-Fi/BLE scans, GPIO/UART/I2C/SPI/CAN,
M.2 modules, a USB Flipper Zero, web search, an on-device knowledge base, and a generic
`escalate` tool). Hazardous actions are confirmed by the user in the runtime. The full tool list is under
[Tools](#tools).

**Known limitation (v0.1):** the device hasn't shipped yet, so hardware, module and Flipper Zero
tool behavior is trained on simulated tool outputs. Shell, knowledge-base and web behavior is
trained on real outputs.

This is an independent community project. It is **not affiliated with or endorsed by Flipper
Devices**. "Flipper" and "Flipper One" are used only to describe the target hardware. Base model names (Gemma,
Granite, LFM, Dory, Inkling) only say where the weights come from: Google, IBM, Liquid AI, NVIDIA and
Thinking Machines do not endorse this project. "Delphyn Nano", "Delphyn Micro" and "Delphyn Mini" are this project's own names for its 4 GB, 8 GB and 16 GB models.

**Docs website:** https://espressocheese-flipper-one-assistant-docs.static.hf.space

**Source code:** [unofficial-flipperone on GitHub (LLM folder)](https://github.com/Ethereal-Delphyn-Development/unofficial-flipperone/tree/LLM/LLM)
(Apache-2.0): data generator, validation, training and export scripts. To fine-tune a different
base model yourself, see
[docs/CUSTOM_MODELS.md](https://github.com/Ethereal-Delphyn-Development/unofficial-flipperone/blob/LLM/LLM/docs/CUSTOM_MODELS.md).
Every training data source, how it was generated and its license:
[docs/DATA_SOURCES.md](https://github.com/Ethereal-Delphyn-Development/unofficial-flipperone/blob/LLM/LLM/docs/DATA_SOURCES.md).

{tools}

## License

{license}
