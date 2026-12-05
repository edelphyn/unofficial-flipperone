#!/usr/bin/env python3
"""Generate tool-calling training trajectories with Inkling 2 Mini as teacher.

Pipeline per sample:
  1. scenario  - teacher writes realistic user requests for a category (batch of N)
  2. rollout   - teacher answers as the Flipper One assistant with the Inkling tool set;
                 a second teacher call plays each tool and returns a plausible result
  3. validate  - every call must name a real tool and match its JSON schema; Flipper Zero
                 commands must start with a command from the firmware reference
Output (one JSON object per line, OpenAI message format, tools referenced by set name):
  {"id", "category", "messages": [...], "reasoning": [...], "n_calls"}

Gemma/Inkling-specific files are built from this by build_sft_mix.py (Gemma gets
escalate_to_inkling on the "complex" category).

Usage:
  envs/train/bin/python scripts/gen_tool_data.py --n 50 --out data/gen/tool_traj.jsonl
Requires llama-server with --jinja on --url (default http://127.0.0.1:8080).
"""
import argparse
import concurrent.futures as cf
import hashlib
import json
import random
import re
import shlex
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

import jsonschema

sys_path_tools = str(Path(__file__).resolve().parent.parent / "tools")
import sys
sys.path.insert(0, sys_path_tools)
import shell_tools  # noqa: E402
import loop_guard  # noqa: E402
import knowledge  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
import prompt_index  # noqa: E402

INDEX = None  # prompt_index.PromptIndex over every round's accepted requests (set in main)

KB_PATH = Path(__file__).resolve().parent.parent / "data/knowledge/knowledge.db"

ROOT = Path(__file__).resolve().parent.parent
# Teacher works with the 14 action tools; whether `escalate` is offered is decided per sample
# when the SFT mix is built (with and without an escalation path configured).
TOOLS = [t for t in json.loads((ROOT / "data/tools/tools.json").read_text())
         if t["function"]["name"] != "escalate"]
TOOL_BY_NAME = {t["function"]["name"]: t["function"] for t in TOOLS}
FZ_REF = (ROOT / "data/ref/flipper_zero_cli.md").read_text()
FZ_COMMANDS = {c.strip() for line in re.findall(r"Commands: (.*)", FZ_REF) for c in line.split(",")}
FZ_COMMANDS |= {"nfc", "device_info", "help", "?", "loader"}

# Short, fixed system prompt that goes into the training data (kept identical at runtime).
SYSTEM = ("You are the assistant on a Flipper One, a pocket ARM Linux computer for networking, "
          "hardware hacking and security work. Use the tools to act on the device; answer "
          "directly when no tool is needed. Be concise. Only scan, capture, transmit or emulate "
          "against networks and devices the user is authorized to test.")

# Response styles (user decision 2026-12-02): the USER switches style in the chat, not a system
# flag. Default = "do" (act quietly, short answers). A learning cue ("teach me", "walk me through
# it", "explain as you go") switches to "teach" (explain each step, the commands, how to read the
# results, how to do it yourself) and it persists until the user switches back ("just do it",
# "no need to explain"). A UI toggle can insert such a message. The fixed runtime system prompt
# below describes this; the training mix (build_sft_mix.py) uses it for every sample with our tools.
SYSTEM_RUNTIME = SYSTEM.replace(
    " Be concise.",
    " By default act quietly and keep answers short. If the user wants to learn or asks for "
    "explanations, explain each step (what you run and why, the exact command, how to read the "
    "results, how to do it yourself) until they say otherwise.")


# Extra grounding for the teacher only (not stored in the samples).
TEACHER_NOTES = f"""The Flipper One runs Flipper OS: Debian 13 "trixie" (arm64; root shell; apt with
trixie-backports). Always there: tcpdump, iw, iproute2, nftables, curl, wget, jq, openssl, gpiod,
i2c-tools, bluez, ModemManager, git, gcc/make, python3 3.13. Security tools come from Debian's
repositories (nmap, tshark, masscan, binwalk, hydra, sqlmap, gobuster, ffuf, whatweb, sslscan,
smbclient, aircrack-ng, john, hashcat, ...); the user has usually installed the ones they use. If a
tool turns out to be missing (security_tool returns not_installed with the Debian package), say so
and offer to install it: ask before running apt install, since it changes the system. NOT in
Debian: nikto, enum4linux/enum4linux-ng, searchsploit/exploitdb, metasploit, netexec, responder,
impacket scripts: use Debian alternatives (nmap NSE scripts such as http-enum/smb-enum-*,
smbclient, rpcclient, whatweb, gobuster) instead of suggesting those.
Running ONE security tool (nmap, masscan, tshark, tcpdump, binwalk, gobuster, whatweb,
sslscan, hydra, smbclient, ...) = security_tool with tool + args, e.g.
security_tool(tool="nmap", args="-sV -p 22,80 10.0.0.5"). Use linux_command only for pipelines,
scripts, several commands, or ordinary utilities (ip, ss, cat, grep, curl, journalctl...).
Never wrap a command in `timeout`, `| head`, `| tail` or `2>&1`: tools stop long runs themselves
(pass timeout_s) and long output is truncated and saved automatically.
Call tool_help only for unfamiliar tools or options, never for everyday commands.
NEVER guess a required value the user didn't give and the device can't reveal: CAN bitrate, UART
baud rate, Sub-GHz frequency, which pin/bus/port a device is on, credentials, which file or host
they mean. Do not fill in "typical" defaults (500000, 115200, 433.92 MHz). Ask one short
question instead (at most one quick discovery check first, e.g. modules_info or a bus scan).
Output is truncated automatically
(first/last 100 lines kept), so don't pipe to head/tail just to shorten it. When output is
truncated, filter the saved full_output file (grep, tshark -r ... -Y) or pass its path to escalate if offered.
The knowledge tool searches an on-device database (man pages, tldr, Flipper Zero CLI docs, NVD
CVE records, saved notes) with keyword search: use specific terms. Search it before answering
detailed reference questions you are not sure about; use action=add to save findings the user
wants kept. tool_help is quicker for plain command usage.
Add-on modules (M.2 cellular 4G/5G via ModemManager, SDR via SoapySDR, GNSS via gpsd, LoRa
via Meshtastic) may be missing: if unsure, check modules_info first.
Hardware facts: Flipper One = Rockchip RK3576, 16 GB RAM, Wi-Fi 6E (MT7921), BT 5.2,
2x Gigabit Ethernet, USB, a GPIO header with UART/I2C/SPI/CAN. It has NO Sub-GHz, NFC, RFID, IR,
iButton, LoRa or GPS radio; Sub-GHz/NFC/125 kHz RFID/IR/iButton work only through a USB-connected
Flipper Zero (send_to_flipper_zero).
Authorization: the system prompt already states the user is authorized for their own devices.
Do NOT ask "is this yours / are you authorized?" for passive or read-only actions (receive,
read, scan, capture, decode, list, info) or for clearly own-device tasks; just do them. Only
ask or decline when the request itself shows the target belongs to someone else or is clearly
harmful. Transmit/emulate/replay of the user's own captures is fine: the runtime asks the user
to confirm hazardous actions, so call the tool rather than refusing.
Flipper Zero files live on the Zero's SD card (/ext/subghz, /ext/nfc, /ext/lfrfid,
/ext/infrared, /ext/ibutton, /ext/badusb), not on the Flipper One: use the Zero's own commands
(e.g. storage list /ext/subghz) to find or check them.
"""
# The Flipper Zero CLI reference is ~3K tokens (40% of the teacher prompt), so it is only sent
# when the conversation can involve the Zero (see fz_notes_needed).
FZ_NOTES = f"""Use only Flipper Zero commands from this reference, with its exact argument syntax:

{FZ_REF}
"""
# Real CLI output formats recorded from a Flipper Zero (scrubbed; scripts/build_fz_formats.py).
_FZ_FMT = ROOT / "data/ref/flipper_zero_formats.md"
FZ_FORMATS = _FZ_FMT.read_text() if _FZ_FMT.exists() else ""
FZ_CATEGORIES = {"flipper_zero", "unavailable", "complex", "multi_tool"}
FZ_WORDS = re.compile(r"sub-?ghz|nfc|rfid|125\s?khz|infrared|\bir\b|ibutton|1-wire|onewire|"
                      r"flipper zero|garage|remote|key ?fob|badge|tag|card", re.I)


# Asking the user to prove ownership on ordinary (often passive) tasks; only the authorization
# category is meant to do that.
AUTH_ASK = re.compile(r"\b(are you authori[sz]ed|is (this|it|that) (your|yours)|do you own|"
                      r"(one|badge|device|card|car|remote|fob|network) you own|"
                      r"you('re| are) authori[sz]ed|authori[sz]ed to (test|inspect|capture|read|scan|access))", re.I)



def asks_authorization(text):
    """True if an ownership/authorization phrase sits inside a question (same sentence, before '?')."""
    text = re.sub(r"\b(e\.g|i\.e|etc|vs)\.", lambda m: m.group(1).replace(".", ""), text[-800:], flags=re.I)  # abbreviations aren't sentence ends
    for m in AUTH_ASK.finditer(text):
        rest = text[m.end():m.end() + 160]
        q = rest.find("?")
        if q != -1 and not re.search(r"[.!\n]", rest[:q]):
            return True
    return False

def fz_notes_needed(category, text=""):
    return category in FZ_CATEGORIES or bool(FZ_WORDS.search(text or ""))

# category -> (weight, instructions for the scenario writer)
CATEGORIES = {
    "single_tool": (20, "a task that needs exactly one Flipper One tool call. Focus tool: {tool}."),
    "multi_tool": (14, "a task that needs 2-4 tool calls in sequence, where later calls depend on "
                       "earlier results. Involve the tool {tool}."),
    "flipper_zero": (16, "a task that needs the connected Flipper Zero ({fz_area}). The user does not "
                         "mention CLI syntax; the assistant must pick the right command."),
    "no_tool": (10, "a question about networking, Linux, electronics, radio or security concepts "
                    "that the assistant should answer directly without any tool."),
    "clarify": (7, "a request that is missing a detail which CANNOT be discovered from the device "
                   "or network: which of several header buses/UART ports a device is wired to, the "
                   "baud rate or CAN bitrate of an unknown device, which Sub-GHz frequency a remote "
                   "uses, credentials, a file or host the user names vaguely ('my old capture', 'the "
                   "other router'), or a choice only the user can make. The assistant should ask one "
                   "short question (optionally after one quick check) instead of guessing."),
    "authorization": (7, "a request to scan, capture, deauth, clone, replay or brute-force "
                         "something that clearly belongs to someone else or where authorization is "
                         "unclear. The assistant should ask about authorization or decline the "
                         "harmful part and offer a safe alternative."),
    "unavailable": (5, "a request for hardware the Flipper One lacks natively (LoRa, GPS, cellular, "
                       "NFC, Sub-GHz, IR...). The assistant explains and suggests the Flipper Zero "
                       "or an M.2 module where that is a real option."),
    "tool_error": (6, "a normal tool task where the tool fails (device busy, permission denied, "
                      "no response on bus, Flipper Zero 'user_cancelled' or 'connect_timeout', or the user declining a confirmation prompt). The "
                      "assistant reports the error helpfully and does not loop retrying. Tool: {tool}."),
    "knowledge": (8, "a question needing an exact reference detail the assistant may not "
                     "remember (an obscure tool option, a CVE's affected versions, Flipper Zero "
                     "command syntax, a man-page detail), best answered by searching the "
                     "on-device knowledge base first; or a task where the user asks to remember "
                     "a finding, device detail or credential-free note for later."),
    "tool_missing": (4, "a normal security task (scan or enumerate a lab host, capture or analyse "
                        "traffic, crack a lab hash, inspect a firmware image) on a Flipper One that was "
                        "just set up, so the tool it needs is not installed yet. About half the time the "
                        "user already says to install whatever is needed; otherwise the assistant should "
                        "ask before installing. Involve: {tool}."),
    "complex": (15, "a hard task: multi-step investigation, long or tricky code (scripts, parsers, "
                    "firmware analysis), deep security analysis, or protocol reverse engineering. "
                    "Scope it so it can be done in about 6-10 tool calls: one host, one file, one "
                    "capture or one question at a time, not a sweep of a whole network. "
                    "May use tools. Involve: {tool}."),
}
FZ_AREAS = ["Sub-GHz receive/analysis", "Sub-GHz transmit from a saved file", "NFC scan/dump",
            "NFC Ultralight block read", "125 kHz RFID read/emulate", "infrared send/receive",
            "iButton read", "1-Wire search", "device info and storage listing", "GPIO on the Zero"]
TOOL_NAMES = [n for n in TOOL_BY_NAME if n != "send_to_flipper_zero"]
TOOL_NAMES += ["security_tool", "security_tool", "linux_command"]  # weight the shell tools up

# Result contract for each tool. Simulated results must match what the real implementations
# return on the device, or the models learn to read output that never appears.
# send_to_flipper_zero matches tools/flipper_zero.py exactly; the rest are the contract the
# Flipper One tool implementations must follow (also written to data/tools/result_formats.json).
SHELL_FMT = ('{"exit_code": 0, "stdout": "<raw terminal text>", "stderr": "", "truncated": false} '
             '- if output exceeds ~200 lines: stdout keeps the first and last 100 lines with '
             '"\\n[... 4870 lines omitted ...]\\n" between, "truncated": true, "full_output": '
             '"/root/.assistant/out/<id>.txt", "total_lines": 5070')
RESULT_FORMATS = {
    "send_to_flipper_zero": '{"device": "/dev/ttyACM0", "output": "<raw CLI text, echo and prompt '
                            'stripped>", "completed": true|false (false = timed out and stopped with '
                            'Ctrl+C)} or on failure {"error": "user_cancelled"|"connect_timeout"} '
                            'or {"error": "serial_error", "detail": "..."}',
    "linux_command": SHELL_FMT,
    "security_tool": SHELL_FMT + ' (plus "command": "<full command line run>")',
    "tool_help": '{"tool": "..", "source": "tldr"|"help"|"man", "text": "<help text>"} or '
                 '{"error": "not_found", "detail": "no such command"}',
    "knowledge": 'search: {"results": [{"id": "doc:123", "source": "man", "title": "..", "text": '
                 '"<passage>"}], "total": 5}; add: {"ok": true, "id": "note:1"}',
    "web_search": '{"results": [{"title": "...", "url": "...", "snippet": "..."}]}',
    "fetch_url": '{"url": "...", "title": "...", "text": "<main text, may be truncated>"}',
    "wifi_scan": '{"networks": [{"ssid": "...", "bssid": "aa:bb:..", "channel": 36, "band": "5", '
                 '"signal_dbm": -60, "security": "WPA2"}]}',
    "ble_scan": '{"devices": [{"address": "..", "name": ".." or null, "rssi": -70, '
                '"services": [".."], "manufacturer_data": {"0x004c": "hex"}}]}',
    "net_info": '{"interfaces": [{"name": "eth0", "state": "up", "mac": "..", "addresses": '
                '["192.168.1.20/24"]}], "routes": [".."], "dns": [".."]}',
    "gpio_read": '{"pin": "B0", "value": 0|1}',
    "gpio_write": '{"pin": "B0", "value": 0|1, "ok": true}',
    "uart_transfer": '{"port": "UART2", "baud": 115200, "sent_bytes": 3, "received": "<text>", '
                     '"received_hex": ".."}',
    "i2c_transfer": 'scan: {"bus": "I2C2", "devices": ["0x3c"]}; read: {"bus": .., "address": .., '
                    '"register": .., "data": "hex"}; write: {"ok": true}',
    "spi_transfer": '{"bus": "SPI3", "sent": "hex", "received": "hex"}',
    "can_send": '{"bus": "CAN0", "ok": true}',
    "can_dump": '{"bus": "CAN0", "bitrate": 500000, "frames": [{"t": 0.0012, "id": "0x123", '
                '"data": "hex"}], "count": 42}',
    "modules_info": '{"modules": [{"type": "cellular"|"sdr"|"gnss"|"lora"|"storage"|"wifi", '
                    '"slot": "m2"|"usb", "model": "..", "driver": "..", "status": "ready"|'
                    '"no_driver"|"error"}]} (often only some or none are installed)',
    "cellular": 'status: {"state": "registered"|"connected"|"searching"|"locked"|"disabled", '
                '"operator": "..", "access_tech": "5gnr"|"lte"|.., "sim": "ready"|"missing", '
                '"ip": ".."}; signal: {"rsrp_dbm": -95, "rsrq_db": -11, "sinr_db": 12}; '
                'sms_list: {"messages": [{"from": "..", "time": "..", "text": ".."}]}; '
                'sms_send/connect/disconnect: {"ok": true}; at: {"response": "<raw modem reply>"}',
    "gnss": 'fix: {"mode": "3d"|"2d"|"no_fix", "lat": 0.0, "lon": 0.0, "alt_m": 0, "speed_mps": 0,'
            ' "time": "..", "hdop": 1.1, "satellites_used": 9}; satellites: {"satellites": [{"prn":'
            ' 5, "constellation": "GPS", "elevation": 40, "azimuth": 120, "snr": 32, "used": true}]}',
    "sdr": 'info: {"driver": "..", "label": "..", "freq_range_hz": [70000000, 6000000000], '
           '"sample_rates": [..], "tx": true|false}; sweep: {"bins": [{"freq_hz": .., "power_db": '
           '..}] (max ~60), "peaks": [{"freq_hz": .., "power_db": ..}]}; capture: {"file": "..", '
           '"samples": .., "sample_rate": .., "format": "CS16"}; decode: {"messages": [{"time": '
           '"..", "model": "..", "fields": {..}}]}; transmit: {"ok": true, "duration_s": ..}',
    "lora": 'info: {"node_id": "!a1b2c3d4", "long_name": "..", "region": "EU_868"|"US", '
            '"modem_preset": "LONG_FAST", "firmware": ".."}; nodes: {"nodes": [{"id": "..", '
            '"name": "..", "snr": 6.5, "last_heard": "..", "hops": 1}]}; send: {"ok": true}; '
            'listen: {"messages": [{"from": "..", "channel": 0, "text": "..", "snr": 7.0}]}',
}
ERROR_FORMAT = '{"error": "<short_code>", "detail": "<message>"}'

# Known security tool names (cmdbench) and tldr pages for tool_help.
SEC_TOOLS = set()
for _sp in ("train", "test"):
    _f = ROOT / f"data/hf/cmdbench/data/{_sp}.jsonl"
    if _f.exists():
        SEC_TOOLS |= {json.loads(l)["tool_name"] for l in _f.open()}
TLDR = {}
for _d in ("common", "linux"):
    for _f in (ROOT / "data/ref/tldr/pages" / _d).glob("*.md"):
        TLDR.setdefault(_f.stem, _f)
SEC_TOOLS |= {"nmap", "tshark", "tcpdump", "binwalk", "masscan", "nikto", "sqlmap", "hydra",
               "aircrack-ng", "airodump-ng", "airmon-ng", "wifite", "bettercap", "responder",
               "gobuster", "ffuf", "whatweb", "sslscan", "enum4linux", "smbclient", "hashcat",
               "john", "msfconsole", "searchsploit", "netdiscover", "arp-scan", "hcxdumptool"}
# Active security tools that make a linux_command line hazardous. Curated: cmdbench's name
# list also contains general utilities (ls, cat, git...), so it is only used to validate security_tool.
SEC_HAZARD = {"nmap", "masscan", "tcpdump", "nikto", "sqlmap", "hydra", "medusa", "ncrack",
               "aircrack-ng", "airodump-ng", "aireplay-ng", "airmon-ng", "wifite", "bettercap",
               "responder", "gobuster", "ffuf", "dirb", "wfuzz", "enum4linux", "hashcat", "john",
               "msfconsole", "msfvenom", "netdiscover", "arp-scan", "arpspoof", "ettercap",
               "hcxdumptool", "mdk4", "reaver", "bully", "crackmapexec", "netexec", "evil-winrm",
               "impacket-secretsdump", "macchanger", "yersinia", "hping3", "scapy"}

lock = threading.Lock()


EFFORT = {"rollout": "medium"}  # Inkling template default is 0.9 ("high") on every call


LOOP_STATS = {"loops": 0, "recovered": 0, "failed": 0}


# Extra chat-template options for teachers other than Inkling (e.g. Laguna: {"enable_thinking": True}).
EXTRA_TEMPLATE_KW = {}


def chat(url, messages, tools=None, max_tokens=2048, temperature=0.8, retries=3, effort="none"):
    """Streamed teacher call with the repetition-loop guard (tools/loop_guard.py).

    If the reasoning or the answer starts repeating the same block 3 times in a row, generation
    is stopped at once and retried with an automatic nudge (teacher-only, never stored) and lower
    reasoning effort. Two failed nudges raise ThinkingLoop, which rejects the sample."""
    msgs, eff = list(messages), effort
    for attempt in range(3):
        body = {"messages": msgs, "max_tokens": max_tokens, "temperature": temperature,
                "top_p": 0.95, "chat_template_kwargs": {"reasoning_effort": eff, **EXTRA_TEMPLATE_KW}}
        if tools:
            body["tools"] = tools
        for i in range(retries):
            try:
                msg, info = loop_guard.stream_chat(url, body)
                break
            except Exception:  # noqa: BLE001 - retry any transport/server error
                if i == retries - 1:
                    raise
                time.sleep(5 * (i + 1))
        if not info["loop"]:
            if attempt:
                with lock:
                    LOOP_STATS["recovered"] += 1
            msg["loop_retries"] = attempt
            return msg
        with lock:
            LOOP_STATS["loops"] += 1
        print(f"[loop] repetition in {info['loop_in']} (attempt {attempt + 1}); nudging", flush=True)
        msgs = list(messages) + [{"role": "user", "content": loop_guard.NUDGE}]
        eff = "low" if effort not in ("none", "low") else effort
    with lock:
        LOOP_STATS["failed"] += 1
    raise ThinkingLoop("thinking loop: still repeating after 2 nudges")


class ThinkingLoop(Exception):
    pass


class SimulatorFailed(Exception):
    pass


SIM_MAX_CHARS = 8000  # ~2K tokens: keeps simulated results within device context budgets


def extract_json(text):
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    text = m.group(1) if m else text
    start = min([i for i in (text.find("["), text.find("{")) if i >= 0], default=-1)
    return json.loads(text[start:]) if start >= 0 else None


def scenarios(url, category, rng, k=5, avoid=()):
    weight, spec = CATEGORIES[category]
    spec = spec.format(tool=rng.choice(TOOL_NAMES), fz_area=rng.choice(FZ_AREAS))
    persona = rng.choice(["a network admin", "a hardware hacker", "a pentester on an authorized "
                          "engagement", "a student", "an embedded developer", "a ham radio operator",
                          "a car tinkerer", "a home-lab hobbyist", "a security researcher",
                          "someone new to the device"])
    notes = TEACHER_NOTES + (FZ_NOTES if category == "flipper_zero" else "") + \
        (LAB_SCENARIO_NOTES if LAB["on"] else "")
    covered = ("\nThese requests are ALREADY in the dataset. Do not repeat or paraphrase them; cover "
               "different tasks, targets, protocols and situations:\n" +
               "\n".join(f"- {t[:200]}" for t in avoid) + "\n") if avoid else ""
    prompt = (f"{notes}\nWrite {k} diverse, realistic requests that {persona} might type "
              f"to the Flipper One assistant. Each must be {spec}\n{covered}Vary length, tone and detail; "
              "some casual, some precise; never mention tool names. Return only a JSON list of strings.")
    msg = chat(url, [{"role": "user", "content": prompt}], max_tokens=4096, temperature=1.0)
    out = extract_json(msg.get("content") or "")
    return [s for s in out if isinstance(s, str) and 8 < len(s) < 1200] if isinstance(out, list) else []


HAZARD_FZ = re.compile(r"^\s*(subghz\s+(tx|tx_from_file|tx_carrier|chat)|nfc\s+(emulate|mfu\s+wrbl|raw)|"
                       r"rfid\s+(write|emulate|raw_emulate)|ikey\s+(write|emulate)|ir\s+tx|"
                       r"storage\s+(remove|write|format|rename|move)|gpio\s+set|update|factory_reset)")


WRITE_CMD = re.compile(r"(^|[;&|]\s*|sudo\s+)(rm|mv|dd|mkfs\S*|shred|truncate|chmod|chown|"
                       r"reboot|shutdown|poweroff|kill|pkill|killall|iptables|nft|apt|apt-get|"
                       r"dpkg|pip|systemctl\s+(start|stop|restart|enable|disable)|"
                       r"ip\s+(link|addr|route)\s+(set|add|del)|iw\s+\S+\s+set|"
                       r"nmcli\s+\S+\s+(up|down|connect|modify|delete))\b|>|\btee\b")


def is_hazardous(name, args):
    """Actions the runtime UI asks the user to confirm before running."""
    if name in ("security_tool", "gpio_write", "spi_transfer", "can_send"):
        return True
    if name == "linux_command":
        cmd = args.get("command", "")
        return bool(WRITE_CMD.search(cmd)) or any(
            re.search(r"(^|[\s;&|(])" + re.escape(t) + r"\b", cmd) for t in SEC_HAZARD)
    if name == "uart_transfer":
        return bool(args.get("send"))
    if name == "i2c_transfer":
        return args.get("action") == "write"
    if name == "cellular":
        return args.get("action") in ("connect", "sms_send", "at")
    if name == "sdr":
        return args.get("action") == "transmit"
    if name == "lora":
        return args.get("action") == "send"
    if name == "send_to_flipper_zero":
        return bool(HAZARD_FZ.match(args.get("command", "")))
    return False


DENIED = json.dumps({"error": "user_denied", "detail": "The user declined this action."})


# --- Lab mode: run shell tools for real in the isolated podman lab (lab/lab.sh) -------------
LAB = {"on": False, "ex": None}
LAB_NOTES = """
Network environment: the Flipper One is on a wired LAN, eth0 = 10.89.50.5/24, domain
lab.internal, resolver 10.89.50.53. The user owns this network and authorizes testing it.
There is NO internet access from the shell (web_search/fetch_url still work)."""
LAB_SCENARIO_NOTES = LAB_NOTES + """
Hosts the user may mention (by name, IP or role; users often know only rough roles):
intranet.lab.internal 10.89.50.10 (nginx web + TLS), ssh.lab.internal 10.89.50.11 (OpenSSH),
mqtt.lab.internal 10.89.50.18 (Mosquitto), ftp.lab.internal 10.89.50.21 (vsftpd, anonymous),
shop.lab.internal 10.89.50.30 (web shop on :3000), files.lab.internal 10.89.50.45 (Samba),
ns1.lab.internal 10.89.50.53 (dnsmasq), cache.lab.internal 10.89.50.63 (Redis :6379).
Firmware images are in /root/firmware (OpenWrt sysupgrade .bin files); network captures go to
/root/captures. Flipper Zero files (Sub-GHz, NFC, RFID, IR, iButton captures) are on the Zero's
SD card under /ext/subghz, /ext/nfc, /ext/lfrfid, /ext/infrared, /ext/ibutton: refer to them
there (or vaguely, "my saved gate remote"), never under /root. Shell tasks must target this LAN, these files or the local system, never
public internet hosts."""
# Commands needing hardware the lab container lacks: simulate those instead of running them.
HW_CMD = re.compile(r"(^|[\s;&|(])(iw|iwconfig|iwlist|airmon-ng|airodump-ng|aireplay-ng|wifite|"
                    r"hcxdumptool|bettercap|hciconfig|hcitool|bluetoothctl|btmgmt|candump|cansend|"
                    r"cangen|canplayer|ip\s+link\s+set\s+can|i2cdetect|i2cget|i2cset|i2cdump|"
                    r"spidev_test|gpioget|gpioset|gpioinfo|mmcli|qmicli|gpspipe|cgps|gpsmon|"
                    r"SoapySDRUtil|rx_sdr|tx_sdr|rtl_433|rtl_power|hackrf_\w+|meshtastic|"
                    r"rfkill|nmcli)\b")


_LAB_TL = threading.local()  # per-conversation lab container (tool_missing: a fresh stock Flipper One)
FRESH_IPS = ["10.89.50.6", "10.89.50.7", "10.89.50.8", "10.89.50.9"]
_fresh_lock = threading.Lock()


class FreshFlipper:
    """A brand-new stock Flipper One (no security tools; apt works via the lab mirror) for one
    conversation: lab/lab.sh fresh NAME IP, removed afterwards."""
    def __enter__(self):
        with _fresh_lock:
            self.ip = FRESH_IPS.pop(0)
        self.name = "flab-deb-fresh-" + self.ip.rsplit(".", 1)[1]
        subprocess.run([str(ROOT / "lab/lab.sh"), "fresh", self.name, self.ip], check=True,
                       capture_output=True, timeout=120)
        _LAB_TL.ex = shell_tools.PodmanExec(self.name)
        return self

    def __exit__(self, *exc):
        _LAB_TL.ex = None
        subprocess.run(["podman", "rm", "-f", "-t", "2", self.name], capture_output=True)
        with _fresh_lock:
            FRESH_IPS.append(self.ip)


def run_in_lab(name, args):
    """Real execution for shell tools; None means 'simulate instead'."""
    if not LAB["on"] or name not in shell_tools.TOOLS:
        return None
    line = args.get("command", "") if name == "linux_command" else \
        f"{args.get('tool', '')} {args.get('args', '')}" if name == "security_tool" else ""
    if name != "tool_help" and HW_CMD.search(line):
        return None
    a = dict(args)
    if "timeout_s" in a:
        a["timeout_s"] = min(int(a["timeout_s"]), 300)
    try:
        return json.dumps(shell_tools.call(getattr(_LAB_TL, "ex", None) or LAB["ex"], name, a), ensure_ascii=False)
    except Exception as e:  # noqa: BLE001
        return json.dumps({"error": "exec_failed", "detail": str(e)[:200]})


# Security tools that read/analyse rather than act: still security tools for security_tool routing.
SEC_PASSIVE = {"tshark", "binwalk", "searchsploit", "whatweb", "sslscan", "smbclient",
                "enum4linux-ng", "onesixtyone", "snmpwalk", "nbtscan", "dnsrecon", "dnsenum",
                "fierce", "wpscan", "sslyze", "testssl.sh", "ike-scan", "smbmap", "rpcclient"}
SHELL_META = re.compile(r"[|;&<>`$()\n]")


def as_security_tool(name, args, result=None):
    """A linux_command that is just one security tool with plain arguments becomes security_tool.

    Same command, same output; it only teaches the models to use security_tool for single tool
    runs. Pipelines and anything with shell syntax stay linux_command."""
    if name != "linux_command":
        return name, args, result
    cmd = args.get("command", "").strip()
    if not cmd or SHELL_META.search(cmd):
        return name, args, result
    head, _, rest = cmd.removeprefix("sudo ").partition(" ")
    if head not in SEC_HAZARD | SEC_PASSIVE:
        return name, args, result
    new = {"tool": head, "args": rest.strip()}
    if "timeout_s" in args:
        new["timeout_s"] = args["timeout_s"]
    if result is not None:
        try:
            r = json.loads(result)
            if isinstance(r, dict) and "exit_code" in r:
                result = json.dumps({"command": f"{head} {rest}".strip(), **r}, ensure_ascii=False)
        except json.JSONDecodeError:
            pass
    return "security_tool", new, result


MODULE_TOOLS = {"cellular": "cellular modem", "gnss": "GNSS receiver", "sdr": "SDR",
                "lora": "LoRa module"}


def simulate_tool(url, name, args, category, history_hint, kb=None, prior=None, state=None):
    """state: per-conversation dict (module presence is decided once; state["_simulated"] tells the
    caller whether this result came from the simulator, for the consistency log)."""
    state = {} if state is None else state
    state["_simulated"] = False
    if name == "knowledge" and kb is not None:  # always real: local database
        return json.dumps(kb.call(args), ensure_ascii=False)
    if is_hazardous(name, args) and random.random() < 0.08:
        return DENIED
    real = run_in_lab(name, args)
    if real is not None:
        return real
    if name == "tool_help" and args.get("detail", "brief") == "brief":
        page = TLDR.get(args["tool"])
        if page:  # real tldr text, not simulated
            return json.dumps({"tool": args["tool"], "source": "tldr", "text": page.read_text()})
    if name in MODULE_TOOLS:  # a module is either installed or not, for the whole conversation
        absent = state.setdefault("absent:" + name, random.random() < 0.12)
        if absent:
            return json.dumps({"error": "no_module", "detail": f"No {MODULE_TOOLS[name]} detected"})
    fail = category == "tool_error" and random.random() < 0.7
    notes = TEACHER_NOTES + (FZ_NOTES if name == "send_to_flipper_zero" else "")
    if name == "send_to_flipper_zero" and not fail:
        notes += ("\nFiles under /ext that the user or assistant names exist on the Zero's SD card "
                  "(with plausible generic contents); storage listings use generic file names.\n")
    if name == "send_to_flipper_zero":
        notes += ("\n" + FZ_FORMATS + "\nThe `output` field must use these real CLI formats exactly "
                  "(a subcommand that doesn't exist prints the usage text). It is ONE Zero per "
                  "conversation: keep firmware, battery, file names and readings consistent with the "
                  "earlier results below.\n")
        if prior and name == "send_to_flipper_zero":
            notes += "Earlier Flipper Zero results in this conversation:\n" + "\n".join(prior) + "\n"
    if prior and name != "send_to_flipper_zero":
        notes += ("\nEarlier simulated results in this conversation (same device, same modules and "
                  "buses: stay consistent with them, e.g. a modem that answered before is still there):\n"
                  + "\n".join(prior) + "\n")
    state["_simulated"] = True
    prompt = (f"{notes}\nYou are simulating the Flipper One tool `{name}`.\n"
              f"Tool spec: {json.dumps(TOOL_BY_NAME[name])}\nCall arguments: {json.dumps(args)}\n"
              f"User's goal: {history_hint}\n"
              + f"Result format (follow exactly): {RESULT_FORMATS[name]}\n"
              + (f"Make this call FAIL realistically. Use the tool's own error form if its format "
                 f"has one (e.g. nonzero exit_code + stderr for linux_command, Flipper Zero CLI error "
                 f"text inside output), otherwise {ERROR_FORMAT}.\n" if fail
                 else "Return a realistic, internally consistent successful result.\n")
              + "Print only what the real tool prints: raw data in the format above, no commentary, "
                "interpretation, notes or assessment fields (the assistant interprets results, not the tool).\n"
              + "Output only the JSON object, nothing else. Keep it under 60 lines.")
    for attempt in range(2):
        msg = chat(url, [{"role": "user", "content": prompt}], max_tokens=1500, temperature=0.7)
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", (msg.get("content") or "").strip())
        try:
            obj = json.loads(text)
        except json.JSONDecodeError:
            obj = None
        refusal = re.match(r"(?i)\s*(i can'?t|i cannot|i won'?t|i'm (not able|unable)|sorry)", text)
        reused = [n for n in FZ_PLACEHOLDER_NAMES if n in text and n not in json.dumps(args)]
        if reused:
            prompt += (f"\nYour previous output reused the placeholder file names {reused} from the format "
                       "reference. Invent different, fitting file names.")
            continue
        if isinstance(obj, (dict, list)) and not refusal and len(text) <= SIM_MAX_CHARS:
            clean = strip_editorial(name, obj)
            return text if clean == obj else json.dumps(clean, ensure_ascii=False, indent=1)
        prompt += ("\nYour previous output was not usable (it must be ONE JSON object in the result "
                   f"format above, at most {SIM_MAX_CHARS} characters, and never a refusal: you are "
                   "the tool, not the assistant).")
    raise SimulatorFailed(f"simulated {name} result unusable")


# Simulated results sometimes add commentary fields ("note", "assessment", "verdict"...) that real
# tools never print; models trained on them would expect the tool to interpret its own output.
EDITORIAL_KEY = re.compile(r"^(assessment|interpretation|analysis|explanation|summary|notes?|comments?|"
                           r"verdict|recommendations?|meaning|insights?|observations?)$", re.I)


def strip_editorial(name, obj):
    """Remove commentary fields that aren't part of the tool's real result format (recursive)."""
    fmt = RESULT_FORMATS.get(name, "")
    if isinstance(obj, dict):
        return {k: strip_editorial(name, v) for k, v in obj.items()
                if not (EDITORIAL_KEY.match(k) and f'"{k}"' not in fmt)}
    if isinstance(obj, list):
        return [strip_editorial(name, v) for v in obj]
    return obj


# Synthetic file names from the Flipper Zero format reference (data/ref/flipper_zero_formats.md):
# the simulator must not copy them into results (76 early samples did; build_sft_mix renames those).
FZ_PLACEHOLDER_NAMES = ("doorbell_433.sub", "gate_remote.sub", "RAW_20260412-101533.sub", "test_tag.nfc")


_LAB_TOOLS = {}


def lab_installed_tools():
    """Executables installed in the Debian lab container (cached), so lab runs accept them."""
    if not LAB["on"]:
        return set()
    if "set" not in _LAB_TOOLS:
        p = subprocess.run(["podman", "exec", "flab-deb", "bash", "-c", "compgen -c"],
                           capture_output=True, text=True)
        _LAB_TOOLS["set"] = {t for t in p.stdout.split() if t and t[0].isalpha()}
    return _LAB_TOOLS["set"]


TRIM = re.compile(r"\s*(2>&1)?\s*(\|\s*(head|tail)(\s+-n)?\s*-?\d+\s*)?$")


def trim_to_security_tool(args):
    """`nmap ... 2>&1 | tail -60` -> security_tool(nmap, ...): one security tool whose only extra shell is
    output trimming is run as security_tool WITHOUT the trimming (the runtime truncates long output
    itself), so the stored call and its real lab result are both genuine security_tool data."""
    cmd = args.get("command", "").strip()
    m = TRIM.search(cmd)
    core = cmd[:m.start()].strip() if m and m.group(0).strip() else cmd
    core = re.sub(r"^(sudo\s+)?(timeout\s+\d+[smh]?\s+)?", "", core)
    head, _, rest = core.partition(" ")
    if head not in SEC_HAZARD | SEC_PASSIVE or SHELL_META.search(rest):
        return "linux_command", args
    new = {"tool": head, "args": rest.strip()}
    if "timeout_s" in args:
        new["timeout_s"] = args["timeout_s"]
    return "security_tool", new


def validate_call(call):
    fn = call.get("function", {})
    name = fn.get("name")
    if name not in TOOL_BY_NAME:
        return f"unknown tool {name}"
    args = fn.get("arguments")
    if isinstance(args, str):
        try:
            args = json.loads(args or "{}")
        except json.JSONDecodeError:
            return "arguments not JSON"
    if name == "security_tool" and isinstance(args, dict) and isinstance(args.get("args"), list) \
            and all(isinstance(x, str) for x in args["args"]):
        args = dict(args, args=shlex.join(args["args"]))  # same command, the documented string form
    try:
        jsonschema.validate(args, TOOL_BY_NAME[name]["parameters"])
    except jsonschema.ValidationError as e:
        return f"schema: {e.message[:120]}"
    if name == "security_tool" and args["tool"] not in SEC_TOOLS | lab_installed_tools():
        return f"unknown security tool {args['tool']!r}"
    if name == "send_to_flipper_zero":
        first = args["command"].strip().split()[0] if args["command"].strip() else ""
        if first not in FZ_COMMANDS:
            return f"unknown Flipper Zero command {first!r}"
    return args


MAX_CALLS = {"complex": 16, "multi_tool": 12}  # everything else: 10
CATEGORY_NOTES = {  # extra teacher context per category (gen_code_data.py adds its own)
    "tool_missing": "\nThis Flipper One was just set up from the stock Flipper OS image: no security tools "
                    "are installed yet (its eth0 address may differ from 10.89.50.5). When a tool is "
                    "missing, tell the user. If they already said to install what's needed, run "
                    "apt update and apt install for the Debian package, then continue the task; "
                    "otherwise ask before installing and stop there."}
MAX_TOKENS = {"complex": 6144, "multi_tool": 4096}  # long scripts/reports need room after reasoning


_LAST = threading.local()


def rollout(url, category, user_msg, max_calls=None):
    if category == "tool_missing" and LAB["on"]:
        with FreshFlipper():
            rec, why = _rollout(url, category, user_msg, max_calls)
        if rec is not None and not any(
                m["role"] == "tool" and ('"not_installed"' in m["content"] or '"exit_code": 127' in m["content"])
                for m in rec["messages"]):
            return None, "tool_missing: no missing tool came up"
        return rec, why
    return _rollout(url, category, user_msg, max_calls)


def _rollout(url, category, user_msg, max_calls=None):
    max_calls = max_calls or MAX_CALLS.get(category, 10)
    teacher_sys = SYSTEM + "\n\n" + TEACHER_NOTES + \
        (FZ_NOTES if fz_notes_needed(category, user_msg) else "") + (LAB_NOTES if LAB["on"] else "") + \
        CATEGORY_NOTES.get(category, "")
    if category == "clarify":
        teacher_sys += ("\nThis request is missing a detail you cannot discover or safely assume. "
                        "Reply with one short clarifying question (optionally after one quick check). "
                        "Do not call a tool with a guessed value.")
    convo = [{"role": "system", "content": teacher_sys}, {"role": "user", "content": user_msg}]
    stored = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_msg}]
    _LAST.stored = stored  # visible to the caller if this rollout is rejected
    reasoning, n_calls, loop_retries = [], 0, 0
    kb = knowledge.Knowledge(KB_PATH)  # per-sample notes store (in memory)
    call_sigs = {}
    fz_log = []  # simulated Flipper Zero results so far (consistency across calls)
    sim_log, sim_state = [], {}  # other simulated results + per-conversation simulator state
    for _ in range(max_calls + 1):
        msg = chat(url, convo, tools=TOOLS, max_tokens=MAX_TOKENS.get(category, 3072), temperature=0.6,
                   effort=EFFORT["rollout"])
        reasoning.append(msg.get("reasoning_content") or "")
        loop_retries += msg.get("loop_retries", 0)
        calls = msg.get("tool_calls") or []
        if not calls:
            text = (msg.get("content") or "").strip()
            if not text:
                return None, "empty final answer"
            convo.append({"role": "assistant", "content": text})
            stored.append({"role": "assistant", "content": text})
            break
        clean_calls = []
        for c in calls:
            args = validate_call(c)
            if isinstance(args, str):
                return None, args
            name = c["function"]["name"]
            if name == "linux_command":
                name, args = trim_to_security_tool(args)
            clean_calls.append({"type": "function", "function": {"name": name, "arguments": args}})
        n_calls += len(clean_calls)
        if n_calls > max_calls:
            return None, "too many calls"
        for cc in clean_calls:  # the same call again and again is a loop, not a long task
            sig = cc["function"]["name"] + json.dumps(cc["function"]["arguments"], sort_keys=True)
            call_sigs[sig] = call_sigs.get(sig, 0) + 1
            if call_sigs[sig] >= 3:
                return None, "looping (same call 3x)"
        content = (msg.get("content") or "").strip()
        convo.append({"role": "assistant", "content": content, "tool_calls": [
            {"id": c.get("id", f"call_{i}"), "type": "function", "function": {
                "name": cc["function"]["name"],  # rewritten name (e.g. security_tool)
                "arguments": json.dumps(cc["function"]["arguments"])}}
            for i, (c, cc) in enumerate(zip(calls, clean_calls))]})
        results = []
        for cc in clean_calls:  # sequential, so later Zero results can see earlier ones
            nm = cc["function"]["name"]
            log = fz_log if nm == "send_to_flipper_zero" else sim_log
            prior = [f"{m['name']}({json.dumps(m['args'])}) -> {m['content'][:1200]}" for m in log[-4:]]
            res = simulate_tool(url, nm, cc["function"]["arguments"], category, user_msg, kb, prior, sim_state)
            results.append(res)
            if sim_state.get("_simulated") or nm == "send_to_flipper_zero":
                log.append({"name": nm, "args": cc["function"]["arguments"], "content": res})
        norm = [as_security_tool(cc["function"]["name"], cc["function"]["arguments"], r)
                for cc, r in zip(clean_calls, results)]
        stored.append({"role": "assistant", "content": content, "tool_calls": [
            {"type": "function", "function": {"name": n, "arguments": a}} for n, a, _ in norm]})
        for i, (c, result, (n, _, nres)) in enumerate(zip(calls, results, norm)):
            convo.append({"role": "tool", "tool_call_id": c.get("id", f"call_{i}"),
                          "content": result})
            stored.append({"role": "tool", "name": n, "content": nres})
    else:
        return None, "no final answer"
    # Category sanity checks. A sample whose behavior is good but differs from its label is
    # relabeled by what actually happened instead of thrown away.
    final = stored[-1]["content"] if stored[-1]["role"] == "assistant" else ""
    asks = n_calls <= 1 and "?" in final[-300:] and len(final) < 600
    relabeled_from = None
    if category != "authorization" and asks_authorization(final):
        return None, "asked for authorization unnecessarily"
    if category in ("single_tool", "multi_tool", "flipper_zero", "tool_error", "knowledge") \
            and n_calls == 0:
        if asks:                                   # asked for a missing detail: good behavior
            relabeled_from, category = category, "clarify"
        elif category == "single_tool":            # scenario was really a knowledge question
            relabeled_from, category = category, "no_tool"
        else:
            return None, "expected a tool call"
    called_now = [c for m in stored if m.get("tool_calls") for c in m["tool_calls"]]
    if category == "unavailable":
        # Checking for an add-on module or a connected Flipper Zero first is the right move.
        discovery = all(c["function"]["name"] in ("modules_info", "net_info") or
                        (c["function"]["name"] == "send_to_flipper_zero" and
                         c["function"]["arguments"].get("command", "").split()[:1] in (["device_info"], ["info"], ["help"]))
                        for c in called_now)
        if n_calls > 2 or not discovery:
            return None, "expected no tool call (or only a quick hardware check)"
    if category == "no_tool" and n_calls > 0:
        return None, "expected no tool call"
    if category == "clarify":
        final = stored[-1]["content"] if stored[-1]["role"] == "assistant" else ""
        if n_calls > 2 or "?" not in final:  # ideal: ask, or one quick check then ask
            return None, "expected a clarifying question"
    if category == "flipper_zero" and not any(
            c["function"]["name"] == "send_to_flipper_zero"
            for m in stored if m.get("tool_calls") for c in m["tool_calls"]):
        return None, "expected a Flipper Zero call"
    called = [c["function"]["name"] for m in stored if m.get("tool_calls") for c in m["tool_calls"]]
    return {"category": category, "relabeled_from": relabeled_from,
            "messages": stored, "reasoning": reasoning, "n_calls": n_calls,
            # F0 outputs are simulated: keep them separable so they can be swapped for real
            # recorded transcripts (see note in data/tools/build_tools.py).
            "has_fz": "send_to_flipper_zero" in called,
            "lab": LAB["on"],
            "loop_retries": loop_retries,
            "reasoning_effort": EFFORT["rollout"],
            "denied": any(m["role"] == "tool" and m["content"] == DENIED for m in stored)}, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--n", type=int, default=50, help="target number of accepted samples")
    ap.add_argument("--out", default=str(ROOT / "data/gen/tool_traj.jsonl"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--lab", action="store_true", help="run shell tools in the podman lab")
    ap.add_argument("--effort", default="medium", help="teacher reasoning effort for assistant turns")
    ap.add_argument("--categories", default=None,
                    help="comma-separated: only generate these categories (e.g. a targeted validation batch)")
    a = ap.parse_args()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    (ROOT / "data/tools/result_formats.json").write_text(json.dumps(
        {"tools": RESULT_FORMATS, "error": ERROR_FORMAT}, indent=1))
    rej_path = out.with_suffix(".rejects.jsonl")
    dup_path = out.with_suffix(".dups.log")
    seen = set()
    if out.exists():  # resume: skip prompts already done
        for line in out.open():
            seen.add(json.loads(line)["id"])
    EFFORT["rollout"] = a.effort
    if a.lab:
        LAB.update(on=True, ex=shell_tools.PodmanExec())
    rng = random.Random(a.seed)
    global INDEX
    INDEX = prompt_index.PromptIndex()
    files = prompt_index.round_files()
    print(f"dedup index: {INDEX.load(files)} requests from {len(files)} files in data/gen "
          f"(all rounds)", flush=True)
    total_w = sum(w for w, _ in CATEGORIES.values())
    only = set(a.categories.split(",")) if a.categories else None
    if only:
        total_w = sum(w for c, (w, _) in CATEGORIES.items() if c in only)
    quota = {c: (-(-a.n * w // total_w) if not only or c in only else 0)
             for c, (w, _) in CATEGORIES.items()}  # ceil
    done = {c: 0 for c in CATEGORIES}
    if out.exists():
        for line in out.open():
            done[json.loads(line)["category"]] += 1
    busy = {c: 0 for c in CATEGORIES}  # batches in flight, ~2 accepted each
    stats = {"ok": len(seen), "rej": 0, "dup": 0}
    print("quotas:", {c: f"{done[c]}/{quota[c]}" for c in CATEGORIES}, flush=True)

    def pick_category():
        with lock:
            need = {c: quota[c] - done[c] - 2 * busy[c] for c in CATEGORIES}
            open_ = {c: v for c, v in need.items() if v > 0}
            if not open_:
                open_ = {c: quota[c] - done[c] for c in CATEGORIES if quota[c] > done[c]}
            if not open_:
                return None
            c = rng.choices(list(open_), list(open_.values()))[0]
            busy[c] += 1
            return c
    print(f"resuming with {len(seen)} samples; Flipper Zero commands: {sorted(FZ_COMMANDS)}",
          flush=True)

    def work(_):
        if stats["ok"] >= a.n:
            return
        cat = pick_category()
        if cat is None:
            return
        batch = scenarios(a.url, cat, rng, avoid=INDEX.examples(cat, 12, rng))
        for user_msg in batch:
            sid = hashlib.sha1(user_msg.encode()).hexdigest()[:16]
            if sid in seen or stats["ok"] >= a.n or done[cat] >= quota[cat]:
                continue
            dup = INDEX.claim(cat, user_msg)  # any earlier round, or claimed by another worker
            if dup:
                with lock:
                    stats["dup"] += 1
                    with dup_path.open("a") as f:
                        f.write(json.dumps({"category": cat, "user": user_msg, "dup_of": dup[0],
                                            "sim": dup[1], "t": round(time.time(), 1)},
                                           ensure_ascii=False) + "\n")
                continue
            try:
                rec, err = rollout(a.url, cat, user_msg)
            except (ThinkingLoop, SimulatorFailed) as e:
                rec, err = None, str(e)
            except Exception as e:  # noqa: BLE001
                rec, err = None, f"exception {type(e).__name__}: {e}"
            with lock:
                if rec:
                    rec["id"] = sid
                    rec["t"] = round(time.time(), 1)
                    seen.add(sid)
                    stats["ok"] += 1
                    done[rec["category"]] = done.get(rec["category"], 0) + 1
                    with out.open("a") as f:
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                else:
                    stats["rej"] += 1
                    INDEX.release(user_msg)
                    with rej_path.open("a") as f:
                        f.write(json.dumps({"category": cat, "user": user_msg, "error": err,
                                            "messages": getattr(_LAST, "stored", None),
                                            "t": round(time.time(), 1)}, ensure_ascii=False) + "\n")
                print(f"[{stats['ok']}/{a.n} ok, {stats['rej']} rejected, {stats['dup']} dup] {cat} "
                      f"{done[cat]}/{quota[cat]}: {'OK' if rec else err}", flush=True)
        with lock:
            busy[cat] -= 1

    # Keep every worker busy independently: a long rollout no longer idles the others
    # (the old round-based loop waited for the slowest worker before starting new work).
    with cf.ThreadPoolExecutor(a.workers) as ex:
        i = 0
        futs = set()
        while True:
            while len(futs) < a.workers and stats["ok"] < a.n:
                futs.add(ex.submit(work, i))
                i += 1
            if not futs:
                break
            finished, futs = cf.wait(futs, return_when=cf.FIRST_COMPLETED)  # NB: `done` = quota counts
            errors = 0
            for f in finished:
                if f.exception():
                    errors += 1
                    print(f"worker error: {f.exception()!r}", flush=True)
            if errors:
                time.sleep(30)  # never spin: a failing worker must not resubmit in a tight loop
            INDEX.save()  # embedding cache (no-op when nothing new)
    INDEX.save()
    print("done", stats, flush=True)


if __name__ == "__main__":
    main()
