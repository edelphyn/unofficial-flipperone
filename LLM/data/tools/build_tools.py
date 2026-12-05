#!/usr/bin/env python3
"""Tool schemas for the Flipper One assistant (Debian 13 "trixie" on RK3576, like Flipper OS).

Hardware grounding: https://docs.flipper.net/one/general/tech-specs and
https://docs.flipper.net/one/hardware/m2-port/modules (fetched 2026-11-30).
Not on the device natively: Sub-GHz, NFC, RFID, IR, iButton (only via a USB Flipper Zero);
cellular, SDR, GNSS and LoRa need an add-on module.

Writes tools.json: one tool set for every released model, plus a generic `escalate` that the
runtime offers only when the user has configured an escalation target.

Descriptions are kept short on purpose: every schema is sent with every prompt
(~120 tokens/tool in Gemma's template). Authorization and safety live in the system prompt
and in the runtime's confirmation UI, not in each description.
"""
import json
from pathlib import Path

GPIO_PINS = ["B0", "B1", "B2", "B3", "B4", "B5", "A2", "A3", "A4", "A5", "A6", "A7"]


def fn(name, description, properties, required):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties, "required": required}}}


S = {"type": "string"}
I = {"type": "integer"}

# --- General / shell ------------------------------------------------------------------------
# Long output: the runtime keeps the first and last lines and saves the rest to a file whose
# path is returned as "full_output", so the model can filter it or pass the path to escalate.
GENERAL = [
    fn("web_search", "Search the web for current facts, CVEs or documentation.",
       {"query": S, "max_results": {"type": "integer", "description": "Default 5, max 10"}},
       ["query"]),
    fn("fetch_url", "Fetch a web page and return its main text.", {"url": S}, ["url"]),
    # Same semantics as the former run_shell: any bash command line, as root.
    fn("linux_command", "Run any shell command line on the Flipper One (Debian 13, bash, as root). "
       "Pipes and scripts allowed. Prefer security_tool for a single security tool. Long output is "
       "truncated and saved to a file.",
       {"command": S, "timeout_s": {"type": "integer", "description": "Default 30, max 600"}},
       ["command"]),
    fn("security_tool", "Run one security tool (nmap, tshark, tcpdump, binwalk, aircrack-ng, "
       "sqlmap...). Tools come from Debian's repositories; if one is missing the result says which "
       "package to install. Long output is truncated and saved to a file.",
       {"tool": {"type": "string", "description": "Executable name, e.g. nmap"},
        "args": {"type": "string", "description": "Arguments, shell-quoted"},
        "timeout_s": {"type": "integer", "description": "Default 60, max 3600"}},
       ["tool", "args"]),
    fn("tool_help", "Look up how to use a command. brief = common examples (tldr); "
       "full = its --help / man page. Use only when unsure of a tool or option.",
       {"tool": S, "detail": {"type": "string", "enum": ["brief", "full"]},
        "grep": {"type": "string", "description": "full: only lines matching this regex"}},
       ["tool"]),
    fn("write_file", "Create or overwrite a text file (source code, config, script) with exactly "
       "this content; parent folders are created. Read files with linux_command (cat, sed -n).",
       {"path": {"type": "string", "description": "Absolute, or relative to the home directory"},
        "content": {"type": "string", "description": "The complete file content"},
        "append": {"type": "boolean", "description": "Add to the end instead of overwriting"}},
       ["path", "content"]),
    fn("edit_file", "Change part of a text file: replace old_text (exact match, including "
       "indentation; must occur once unless replace_all) with new_text. Returns the edited lines.",
       {"path": S, "old_text": S, "new_text": S,
        "replace_all": {"type": "boolean", "description": "Replace every occurrence"}},
       ["path", "old_text", "new_text"]),
]

# On-device knowledge base (tools/knowledge.py): SQLite FTS5 over man pages, tldr, Flipper
# docs, CVE records, plus notes the assistant saves. Keyword (BM25) search, so exact terms work.
KNOWLEDGE = [
    # Static checks only: links are never visited, files never opened or run. Pages are fetched
    # once without running scripts when given a URL.
    fn("inspect_suspicious", "Check a suspicious email, link, web page or file for phishing and "
       "malware warning signs (sender and authentication, look-alike domains, forms, macros, "
       "auto-run actions, disguised file types). Static checks only; nothing is opened or run.",
       {"kind": {"type": "string", "enum": ["email", "url", "page", "file"]},
        "target": {"type": "string", "description": "email: the raw message (headers and body) or "
                   "a path to an .eml file; url: the link; page: a URL or a saved .html path; "
                   "file: a path on the device"}},
       ["kind", "target"]),
    fn("knowledge", "Search the on-device knowledge base (man pages, tldr, Flipper docs, CVE "
       "records, US ham radio exam questions and FCC Part 97 rules, saved notes) for exact reference details, or save a finding as a note for "
       "later. Search before answering detailed questions you are unsure about.",
       {"action": {"type": "string", "enum": ["search", "add"]},
        "query": {"type": "string", "description": "search: keywords, e.g. 'nmap udp top ports'"},
        "source": {"type": "string", "enum": ["man", "tldr", "flipper-zero", "flipper-one", "cve",
                                              "ham", "notes"], "description": "search: limit to one source"},
        "limit": {"type": "integer", "description": "search: default 5, max 10"},
        "title": {"type": "string", "description": "add: short note title"},
        "text": {"type": "string", "description": "add: note body"},
        "tags": {"type": "array", "items": S, "description": "add: optional tags"}},
       ["action"]),
]

# --- Built-in radios and network ------------------------------------------------------------
NETWORK = [
    fn("net_info", "List network interfaces (2x Gigabit Ethernet, Wi-Fi, USB, cellular) with "
       "link state, addresses, routes and DNS.", {}, []),
    fn("wifi_scan", "Scan Wi-Fi networks (built-in MT7921, 2.4/5/6 GHz).",
       {"band": {"type": "string", "enum": ["2.4", "5", "6", "all"]}}, []),
    fn("ble_scan", "Scan for Bluetooth LE advertisers (BT 5.2).",
       {"duration_s": {"type": "integer", "description": "Default 10, max 60"}}, []),
]

# --- GPIO header ----------------------------------------------------------------------------
HEADER = [
    fn("gpio_read", "Read a header GPIO pin (3.3 V logic).",
       {"pin": {"type": "string", "enum": GPIO_PINS}}, ["pin"]),
    fn("gpio_write", "Drive a header GPIO pin high or low (3.3 V logic).",
       {"pin": {"type": "string", "enum": GPIO_PINS},
        "value": {"type": "integer", "enum": [0, 1]}}, ["pin", "value"]),
    fn("uart_transfer", "Open a header UART, optionally send data, and read the reply.",
       {"port": {"type": "string", "enum": ["UART2", "UART5", "UART6"]},
        "baud": {"type": "integer", "description": "e.g. 115200"},
        "send": {"type": "string", "description": "Data to send; \\r\\n escapes allowed"},
        "read_ms": {"type": "integer", "description": "Default 1000"}},
       ["port", "baud"]),
    fn("i2c_transfer", "Scan a header I2C bus, or read/write a device register.",
       {"bus": {"type": "string", "enum": ["I2C2", "I2C3", "I2C4"]},
        "action": {"type": "string", "enum": ["scan", "read", "write"]},
        "address": {"type": "string", "description": "7-bit, hex, e.g. 0x3c"},
        "register": {"type": "string", "description": "hex"},
        "data": {"type": "string", "description": "hex bytes to write"},
        "length": {"type": "integer", "description": "bytes to read"}},
       ["bus", "action"]),
    fn("spi_transfer", "Full-duplex SPI transfer on a header bus.",
       {"bus": {"type": "string", "enum": ["SPI3", "SPI4"]},
        "data": {"type": "string", "description": "hex bytes to send"},
        "speed_hz": I, "mode": {"type": "integer", "enum": [0, 1, 2, 3]}},
       ["bus", "data"]),
    fn("can_send", "Send one CAN frame.",
       {"bus": {"type": "string", "enum": ["CAN0", "CAN1"]},
        "id": {"type": "string", "description": "hex"},
        "data": {"type": "string", "description": "up to 8 bytes, hex"},
        "bitrate": {"type": "integer", "description": "e.g. 500000"}},
       ["bus", "id", "data"]),
    fn("can_dump", "Capture CAN frames for a period.",
       {"bus": {"type": "string", "enum": ["CAN0", "CAN1"]}, "bitrate": I,
        "duration_s": {"type": "integer", "description": "Default 10, max 120"},
        "filter_id": {"type": "string", "description": "hex"}},
       ["bus", "bitrate"]),
]

# --- Modules (M.2 Key B and USB add-ons) ------------------------------------------------------
# docs.flipper.net/one/hardware/m2-port/modules (2026-11-30): cellular 4G/5G, SDR (e.g. Wavelet
# Lab sSDR; also a USB SDR add-on), GNSS, NTN satellite (not available yet), NVMe, AI accel.
# LoRa (Meshtastic/MeshCore/Reticulum) is only mentioned in press, so specs are unknown.
# Tools use vendor-neutral stacks: ModemManager, gpsd, SoapySDR, Meshtastic CLI. A missing
# module returns {"error": "no_module"}.
MODULES = [
    fn("modules_info", "List installed add-on modules (M.2 and USB): cellular modem, SDR, "
       "GNSS, LoRa, storage, with driver status.", {}, []),
    fn("cellular", "Control the M.2 cellular modem (ModemManager).",
       {"action": {"type": "string", "enum": ["status", "signal", "connect", "disconnect",
                                              "sms_list", "sms_send", "at"]},
        "apn": {"type": "string", "description": "connect"},
        "number": {"type": "string", "description": "sms_send"},
        "text": {"type": "string", "description": "sms_send"},
        "command": {"type": "string", "description": "at: raw AT command"}},
       ["action"]),
    fn("gnss", "Get a position fix or satellite view from a GNSS receiver (gpsd).",
       {"action": {"type": "string", "enum": ["fix", "satellites"]},
        "timeout_s": {"type": "integer", "description": "Default 30"}},
       ["action"]),
    fn("sdr", "Use an SDR module (SoapySDR): device info, power sweep over a frequency range, "
       "IQ capture to a file, decode known protocols (rtl_433), or transmit an IQ file.",
       {"action": {"type": "string", "enum": ["info", "sweep", "capture", "decode", "transmit"]},
        "freq_hz": {"type": "integer", "description": "Center frequency (capture/decode/transmit)"},
        "start_hz": I, "stop_hz": I,
        "bin_hz": {"type": "integer", "description": "sweep resolution"},
        "sample_rate": I, "gain_db": {"type": "number"},
        "duration_s": {"type": "integer", "description": "Default 10"},
        "file": {"type": "string", "description": "IQ file to write (capture) or send (transmit)"}},
       ["action"]),
    fn("lora", "Use a LoRa mesh module (Meshtastic): node info, list mesh nodes, send a text "
       "message, or listen for messages.",
       {"action": {"type": "string", "enum": ["info", "nodes", "send", "listen"]},
        "text": S, "channel": {"type": "integer", "description": "Channel index, default 0"},
        "dest": {"type": "string", "description": "Node ID, default broadcast"},
        "duration_s": {"type": "integer", "description": "listen: default 60"}},
       ["action"]),
]

# --- Flipper Zero over USB ------------------------------------------------------------------
# Runtime: tools/flipper_zero.py. If none is attached the runtime asks the user to plug one in
# and waits. NOTE: CLI syntax differs between F0 firmware versions; generated samples are
# tagged has_fz so simulated outputs can be replaced with real recorded transcripts.
FLIPPER_ZERO = [
    fn("send_to_flipper_zero", "Run a CLI command on a USB-connected Flipper Zero, which adds "
       "Sub-GHz, NFC, 125 kHz RFID, IR and iButton. If none is connected the user is asked to "
       "plug one in, so don't check first. Errors 'user_cancelled' / 'connect_timeout': tell "
       "the user, don't retry.",
       {"command": {"type": "string", "description": "e.g. 'device_info'"},
        "timeout_s": {"type": "integer", "description": "Default 15, max 300"},
        "connect_wait_s": {"type": "integer", "description": "Default 120"}},
       ["command"]),
]

COMMON = GENERAL + KNOWLEDGE + NETWORK + HEADER + MODULES + FLIPPER_ZERO

# Generic escalation. The target (a larger local model, a Tiiny, a cloud API...) is set by the
# user in the runtime, so the model never names it. Runtime contract: the escalated model's
# answer is shown to the user directly and ends the turn; the calling model never relays it,
# so training samples end at the escalate call.
ESCALATE = fn(
    "escalate",
    "Hand the request to a more capable model the user has configured: for multi-step tasks, "
    "long or tricky code, deep analysis, or anything you can't answer well. Its answer goes "
    "straight to the user.",
    {"task": {"type": "string", "description": "The full request, restated"},
     "context": {"type": "string", "description": "Relevant findings and tool output so far"}},
    ["task"])

if __name__ == "__main__":
    out = Path(__file__).parent
    names = [t["function"]["name"] for t in COMMON + [ESCALATE]]
    assert len(names) == len(set(names)), "duplicate tool name"
    tools = COMMON + [ESCALATE]
    json.dump(tools, open(out / "tools.json", "w"), indent=1)
    print(f"tools.json: {len(tools)} tools ({len(COMMON)} + escalate)")
