---
license: apache-2.0
base_model: thinkingmachines/Inkling-2-Mini
tags: [flipper-one, flipper-one-16gb, escalation-model, cpu, tool-calling, kali-linux, gguf, quantization, work-in-progress]
---
# Flipper One Assistant: Inkling 2 Mini (GGUF)

The escalation model for the 16 GB Flipper One: [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)
running on the CPU with llama.cpp. When the default model (Gemma 4 E2B or E4B) calls `escalate`, this model
answers instead.

## v0.1 file

| File | Size | sha256 |
|---|---|---|
| `Inkling-2-Mini-UD-IQ3_XXS.gguf` | 11.66 GB | `fd9ccedae17c1bb89744612fbb46730b5275f2a342133d0419776bd1ae311657` |

This is **[Unsloth's](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) UD-IQ3_XXS quantization,
mirrored unmodified** (revision `8078d14`), so a Flipper One can download its whole model set
from this project. Credit for the quantization goes to Unsloth. Weights are stock Inkling 2 Mini:
the Flipper One fine-tune follows in v0.2.

**Why this file.** We built three custom quantizations under the same 12.3 GB weight budget,
guided by an importance matrix from Flipper One tool conversations, and compared them with
Unsloth's file. We measured KL divergence from the effectively lossless Q8_K_XL on held-out
in-domain text (20 × 2,048 tokens). Unsloth's file was the smallest and the most accurate, so we
ship it:

| Candidate | Size | Mean KLD ↓ | 99th pct KLD ↓ | Same top token ↑ | PPL |
|---|---|---|---|---|---|
| **Unsloth UD-IQ3_XXS (shipped)** | **11.66 GB** | **0.0362** | **0.477** | **94.9%** | **2.287** |
| Ours D3: IQ3_XXS gate/up, IQ4_XS down, Q6_K attention | 12.09 GB | 0.0415 | 0.551 | 94.7% | 2.306 |
| Ours D1b: loop blocks IQ3_S, IQ4_XS down, Q5_K attention | 12.26 GB | 0.0407 | 0.528 | 94.6% | 2.315 |
| Ours D2: loop blocks IQ3_S, outer blocks IQ2_S | 11.96 GB | 0.0420 | 0.548 | 94.5% | 2.312 |
| llama.cpp automatic allocation to 12.3 GB | 12.29 GB | 0.0471 | 0.616 | 94.2% | 2.333 |

The likely reason: Unsloth keeps the down-projection experts in their released NVFP4 format,
while our recipes re-quantized them. We'll use that lesson when quantizing the v0.2 fine-tune.

## Running it on the Flipper One

Fits the 16 GB model with a 64K context. Measured peak 13.22 GB with:

```bash
llama-server -m Inkling-2-Mini-UD-IQ3_XXS.gguf --jinja -c 65536 \
  --cache-type-k q8_0 --cache-type-v q4_0 -fa on
```

Only one large model is loaded at a time: the runtime unloads Gemma before loading Inkling.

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

The v0.1 file is Unsloth's unmodified quantization of Inkling 2 Mini and stays under the **Apache License 2.0** (copy in `LICENSE`). Inkling's acceptable-use policy also applies. The fine-tuned weights planned for v0.2 will be released under **CC BY-NC 4.0**, like the other models in this family.


**Upstream:** Inkling 2 Mini by Thinking Machines Lab, released under Apache 2.0. Its
[acceptable-use policy](https://thinkingmachines.ai) also applies. Quantization by
[Unsloth](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) (Apache 2.0).
