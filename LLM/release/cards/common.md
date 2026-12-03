## Status

**Work in progress.** v0.1 is being released one model at a time; check this repo's
files for what is uploaded so far. Expect frequent updates.

## Project

A small family of local assistants for the [Flipper One](https://flipper.net/pages/flipper-one)
(Rockchip RK3576, Kali Linux), sized per RAM tier:

| Flipper One | Default model (always loaded) | Escalation model (swapped in on `escalate`) |
|---|---|---|
| 4 GB | [LFM3-1.7B](https://huggingface.co/espressocheese/flipper-one-assistant-lfm3-1.7b) (CPU); [Gemma 4 E2B](https://huggingface.co/espressocheese/flipper-one-assistant-gemma-4-e2b) (CPU, ~4-bit) if it fits, being measured | [Dory 1.0 4B](https://huggingface.co/espressocheese/flipper-one-assistant-dory-1.0-4b) (CPU, ~3-bit) |
| 8 GB | your choice: [LFM2.5-1.2B](https://huggingface.co/espressocheese/flipper-one-assistant-lfm2.5-1.2b) or [Granite 4.1 3B](https://huggingface.co/espressocheese/flipper-one-assistant-granite-4.1-3b) (NPU), or [Gemma 4 E2B](https://huggingface.co/espressocheese/flipper-one-assistant-gemma-4-e2b) (CPU, Q8_0) | your choice: [Dory 1.0 4B](https://huggingface.co/espressocheese/flipper-one-assistant-dory-1.0-4b) or [Gemma 4 E4B](https://huggingface.co/espressocheese/flipper-one-assistant-gemma-4-e4b) (CPU) |
| 16 GB | your choice: [Gemma 4 E2B](https://huggingface.co/espressocheese/flipper-one-assistant-gemma-4-e2b) (faster) or [Gemma 4 E4B](https://huggingface.co/espressocheese/flipper-one-assistant-gemma-4-e4b) (smarter) (NPU) | [Inkling 2 Mini](https://huggingface.co/espressocheese/flipper-one-assistant-inkling-2-mini-gguf) (CPU) |

Only one model is loaded at a time: when the default calls `escalate`, the runtime swaps in the
bigger model, which answers the user directly. Any tier can point `escalate` at another model
instead. NPU builds (`rkllm/`) target the RK3576 in the Flipper One, with RK3588 builds for
other boards. Every model also has a GGUF for llama.cpp on the CPU.

All models share one tool set (shell and Kali tools, Wi-Fi/BLE scans, GPIO/UART/I2C/SPI/CAN,
M.2 modules, a USB Flipper Zero, web search, an on-device knowledge base, and a generic
`escalate` tool). Hazardous actions are confirmed by the user in the runtime. The full tool list is under
[Tools](#tools).

**Known limitation (v0.1):** the device hasn't shipped yet, so hardware, module and Flipper Zero
tool behavior is trained on simulated tool outputs. Shell, knowledge-base and web behavior is
trained on real outputs.

This is an independent community project. It is **not affiliated with or endorsed by Flipper
Devices**. "Flipper" and "Flipper One" are used only to describe the target hardware.

**Docs website:** https://espressocheese-flipper-one-assistant-docs.static.hf.space

**Source code:** [espressocheese/flipper-one-llm](https://huggingface.co/espressocheese/flipper-one-llm)
(Apache-2.0): data generator, validation, training and export scripts. To fine-tune a different
base model yourself, see
[docs/CUSTOM_MODELS.md](https://huggingface.co/espressocheese/flipper-one-llm/blob/main/docs/CUSTOM_MODELS.md).
Every training data source, how it was generated and its license:
[docs/DATA_SOURCES.md](https://huggingface.co/espressocheese/flipper-one-llm/blob/main/docs/DATA_SOURCES.md).

{tools}

## License

{license}
