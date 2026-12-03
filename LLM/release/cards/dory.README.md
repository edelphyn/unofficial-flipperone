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

## Tools

Every model uses the same **23 tools**, as OpenAI-style function definitions. The model only emits tool calls. The runtime on the Flipper One executes them and returns JSON results. The exact JSON schemas (`tools.json`) and the system prompt will ship with the v0.1 runtime files. Pass them unchanged, because the models were trained on exactly these definitions.

In the tables, `name?` marks an optional parameter. **Confirm** lists what the runtime asks the user to approve before running. If the user declines, the tool returns `{"error": "user_denied"}` and the model is trained to accept that and offer alternatives.

### Shell and Kali

| Tool | What it does | Parameters | Confirm |
|---|---|---|---|
| `linux_command` | Run any shell command line on the Flipper One (Kali Linux, bash). Pipes and scripts allowed. Prefer kali_tool for a single security tool. Long output is truncated and saved to a file. | `command` (string)<br>`timeout_s`? (integer; Default 30, max 600) | commands that change the system (rm, mv, dd, package installs, service and network changes, redirects to files...) or start an active security tool |
| `kali_tool` | Run a Kali Linux security tool (nmap, tshark, tcpdump, binwalk, aircrack-ng, sqlmap...). Long output is truncated and saved to a file. | `tool` (string; Executable name, e.g. nmap)<br>`args` (string; Arguments, shell-quoted)<br>`timeout_s`? (integer; Default 60, max 3600) | always |
| `tool_help` | Look up how to use a command. brief = common examples (tldr); full = its --help / man page. Use only when unsure of a tool or option. | `tool` (string)<br>`detail`? (string; one of `brief`, `full`)<br>`grep`? (string; full: only lines matching this regex) | no |

### Knowledge and web

| Tool | What it does | Parameters | Confirm |
|---|---|---|---|
| `knowledge` | Search the on-device knowledge base (man pages, tldr, Flipper docs, CVE records, US ham radio exam questions and FCC Part 97 rules, saved notes) for exact reference details, or save a finding as a note for later. Search before answering detailed questions you are unsure about. | `action` (string; one of `search`, `add`)<br>`query`? (string; search: keywords, e.g. 'nmap udp top ports')<br>`source`? (string; one of `man`, `tldr`, `flipper-zero`, `flipper-one`, `cve`, `ham`, `notes`; search: limit to one source)<br>`limit`? (integer; search: default 5, max 10)<br>`title`? (string; add: short note title)<br>`text`? (string; add: note body)<br>`tags`? (array; add: optional tags) | no |
| `web_search` | Search the web for current facts, CVEs or documentation. | `query` (string)<br>`max_results`? (integer; Default 5, max 10) | no |
| `fetch_url` | Fetch a web page and return its main text. | `url` (string) | no |

### Networking and radios

| Tool | What it does | Parameters | Confirm |
|---|---|---|---|
| `net_info` | List network interfaces (2x Gigabit Ethernet, Wi-Fi, USB, cellular) with link state, addresses, routes and DNS. | none | no |
| `wifi_scan` | Scan Wi-Fi networks (built-in MT7921, 2.4/5/6 GHz). | `band`? (string; one of `2.4`, `5`, `6`, `all`) | no |
| `ble_scan` | Scan for Bluetooth LE advertisers (BT 5.2). | `duration_s`? (integer; Default 10, max 60) | no |

### Header pins and buses

| Tool | What it does | Parameters | Confirm |
|---|---|---|---|
| `gpio_read` | Read a header GPIO pin (3.3 V logic). | `pin` (string; one of `B0`, `B1`, `B2`, `B3`, `B4`, `B5`, `A2`, `A3`, `A4`, `A5`, `A6`, `A7`) | no |
| `gpio_write` | Drive a header GPIO pin high or low (3.3 V logic). | `pin` (string; one of `B0`, `B1`, `B2`, `B3`, `B4`, `B5`, `A2`, `A3`, `A4`, `A5`, `A6`, `A7`)<br>`value` (integer; one of `0`, `1`) | always |
| `uart_transfer` | Open a header UART, optionally send data, and read the reply. | `port` (string; one of `UART2`, `UART5`, `UART6`)<br>`baud` (integer; e.g. 115200)<br>`send`? (string; Data to send; \r\n escapes allowed)<br>`read_ms`? (integer; Default 1000) | when `send` is set |
| `i2c_transfer` | Scan a header I2C bus, or read/write a device register. | `bus` (string; one of `I2C2`, `I2C3`, `I2C4`)<br>`action` (string; one of `scan`, `read`, `write`)<br>`address`? (string; 7-bit, hex, e.g. 0x3c)<br>`register`? (string; hex)<br>`data`? (string; hex bytes to write)<br>`length`? (integer; bytes to read) | `write` |
| `spi_transfer` | Full-duplex SPI transfer on a header bus. | `bus` (string; one of `SPI3`, `SPI4`)<br>`data` (string; hex bytes to send)<br>`speed_hz`? (integer)<br>`mode`? (integer; one of `0`, `1`, `2`, `3`) | always |
| `can_send` | Send one CAN frame. | `bus` (string; one of `CAN0`, `CAN1`)<br>`id` (string; hex)<br>`data` (string; up to 8 bytes, hex)<br>`bitrate`? (integer; e.g. 500000) | always |
| `can_dump` | Capture CAN frames for a period. | `bus` (string; one of `CAN0`, `CAN1`)<br>`bitrate` (integer)<br>`duration_s`? (integer; Default 10, max 120)<br>`filter_id`? (string; hex) | no |

### M.2 and USB modules

| Tool | What it does | Parameters | Confirm |
|---|---|---|---|
| `modules_info` | List installed add-on modules (M.2 and USB): cellular modem, SDR, GNSS, LoRa, storage, with driver status. | none | no |
| `cellular` | Control the M.2 cellular modem (ModemManager). | `action` (string; one of `status`, `signal`, `connect`, `disconnect`, `sms_list`, `sms_send`, `at`)<br>`apn`? (string; connect)<br>`number`? (string; sms_send)<br>`text`? (string; sms_send)<br>`command`? (string; at: raw AT command) | `connect`, `sms_send`, `at` |
| `gnss` | Get a position fix or satellite view from a GNSS receiver (gpsd). | `action` (string; one of `fix`, `satellites`)<br>`timeout_s`? (integer; Default 30) | no |
| `sdr` | Use an SDR module (SoapySDR): device info, power sweep over a frequency range, IQ capture to a file, decode known protocols (rtl_433), or transmit an IQ file. | `action` (string; one of `info`, `sweep`, `capture`, `decode`, `transmit`)<br>`freq_hz`? (integer; Center frequency (capture/decode/transmit))<br>`start_hz`? (integer)<br>`stop_hz`? (integer)<br>`bin_hz`? (integer; sweep resolution)<br>`sample_rate`? (integer)<br>`gain_db`? (number)<br>`duration_s`? (integer; Default 10)<br>`file`? (string; IQ file to write (capture) or send (transmit)) | `transmit` |
| `lora` | Use a LoRa mesh module (Meshtastic): node info, list mesh nodes, send a text message, or listen for messages. | `action` (string; one of `info`, `nodes`, `send`, `listen`)<br>`text`? (string)<br>`channel`? (integer; Channel index, default 0)<br>`dest`? (string; Node ID, default broadcast)<br>`duration_s`? (integer; listen: default 60) | `send` |

### Flipper Zero

| Tool | What it does | Parameters | Confirm |
|---|---|---|---|
| `send_to_flipper_zero` | Run a CLI command on a USB-connected Flipper Zero, which adds Sub-GHz, NFC, 125 kHz RFID, IR and iButton. If none is connected the user is asked to plug one in, so don't check first. Errors 'user_cancelled' / 'connect_timeout': tell the user, don't retry. | `command` (string; e.g. 'device_info')<br>`timeout_s`? (integer; Default 15, max 300)<br>`connect_wait_s`? (integer; Default 120) | transmit, emulate, write, delete/rename/format storage, `gpio set`, update, factory reset |

### Escalation

| Tool | What it does | Parameters | Confirm |
|---|---|---|---|
| `escalate` | Hand the request to a more capable model the user has configured: for multi-step tasks, long or tricky code, deep analysis, or anything you can't answer well. Its answer goes straight to the user. | `task` (string; The full request, restated)<br>`context`? (string; Relevant findings and tool output so far) | no |

**Conventions:**

- Long shell output is truncated (`"truncated": true`, head and tail kept) and the full text is saved to the file named in `full_output`, which the model can search with `linux_command`.
- `send_to_flipper_zero` passes one Flipper Zero CLI command (for example `subghz rx 433920000 0`, `rfid read`, `storage list /ext/subghz`). Files on the Zero live under `/ext/...`. If no Zero is plugged in, the runtime asks the user to connect one. `user_cancelled` and `connect_timeout` are reported to the user, not retried.
- `escalate` is only offered when the user has configured a bigger model (Inkling 2 Mini on the 16 GB Flipper One, or another model the user chooses). The bigger model's answer goes straight to the user. The fine-tuned models are trained both with and without it, so they work either way.
- Inkling 2 Mini v0.1 is stock weights: it gets the same tools and system prompt at runtime but isn't fine-tuned on them until v0.2.
- Pin, bus and port names (`B0`–`B5`, `A2`–`A7`, `UART2`, `I2C2`, `SPI3`, `CAN0`, ...) follow the Flipper One header. Hardware, module and Flipper Zero results in the v0.1 training data are simulated (see the known limitation above).

**System prompt** (keep identical at runtime):

```text
You are the assistant on a Flipper One, a pocket ARM Linux computer for networking, hardware hacking and security work. Use the tools to act on the device; answer directly when no tool is needed. Be concise. Only scan, capture, transmit or emulate against networks and devices the user is authorized to test.
```

## License

These weights are released under **CC BY-NC 4.0** (non-commercial use, attribution required).
The upstream model's own license and terms also apply and are reproduced or linked below.


**Upstream:** Dory 1.0 by NVIDIA (Nemotron Labs), released under the
[OpenMDW License Agreement 1.1](https://openmdw.ai/license/1-1/). A copy of that license and
NVIDIA's notices ship with the weights.
