#!/usr/bin/env python3
"""Turn recorded Flipper Zero transcripts into a scrubbed output-format reference for the simulator.

Input: data/ref/flipper_zero_transcripts.jsonl (scripts/record_fz_transcripts.py, from the user's
own Zero). Output: data/ref/flipper_zero_formats.md, which the teacher's tool simulator uses so
simulated Flipper Zero results follow the real CLI formats.

Privacy: the user's storage listings are NOT copied (their file names are personal); only a
synthetic listing in the same format is shown. Device identifiers (UID, name, provisioning
timestamp, serial-like values) are replaced with placeholders.
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data/ref/flipper_zero_transcripts.jsonl"
OUT = ROOT / "data/ref/flipper_zero_formats.md"
ANSI = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")

USAGE = ["help", "subghz", "rfid", "ir", "ikey", "onewire", "storage", "gpio", "loader", "power",
         "bt", "crypto", "js", "input"]
PASSIVE = ["subghz rx 433920000 0", "subghz rx_raw 433920000", "rfid read", "ir rx", "ikey read",
           "onewire search", "i2c", "uptime", "free", "power info", "storage info /ext"]
SCRUB_KEYS = {"hardware_uid": "<16 hex digits, unique per device>", "hardware_name": "<device name>",
              "hardware_timestamp": "<unix time>", "radio_ble_mac": "<MAC>", "radio_ble_pubkey": "<hex>"}

SYNTHETIC_LISTING = """storage list /ext/subghz
\t[D] assets
\t[F] doorbell_433.sub 412b
\t[F] gate_remote.sub 1204b
\t[F] RAW_20260412-101533.sub 18850b
storage list /ext/nfc
\t[D] assets
\t[F] test_tag.nfc 1530b
Missing directory:
\tStorage error: file/dir not exist"""


def text(rec):
    r = rec["result"]
    t = ANSI.sub("", r.get("output") or r.get("error") or "").strip("\n")
    return re.sub(r"SN:\S+", "SN:<serial>", t)  # SD card serial


def scrub_device_info(t):
    out = []
    for line in t.splitlines():
        k = line.split(":")[0].strip()
        out.append(f"{k:30s}: {SCRUB_KEYS[k]}" if k in SCRUB_KEYS else line)
    return "\n".join(out)


def main():
    recs = {json.loads(l)["command"]: json.loads(l) for l in open(SRC)}
    parts = ["# Real Flipper Zero CLI output formats",
             "Recorded from a real Flipper Zero (Momentum firmware mntm-012). Simulated results must "
             "use these formats; values (versions, names, sizes, readings) vary per device. Other "
             "firmwares (official, Unleashed, RogueMaster) use the same CLI formats with different "
             "firmware_* values. A command sent without arguments prints its usage text.", ""]
    parts += ["## device_info (key : value lines, identifiers replaced)", "```",
              scrub_device_info(text(recs["device_info"])), "```", ""]
    if "info" in recs:
        parts += ["## info (Momentum: needs an argument)", "```", text(recs["info"]), "```", ""]
    parts += ["## storage list format (synthetic example; [D] = directory, [F] = file with size). The file "
              "names here are placeholders: NEVER reuse them, invent names that fit the user's request.",
              "```", SYNTHETIC_LISTING, "```", ""]
    parts += ["## Passive reads with nothing in range (stopped with Ctrl+C after the timeout)"]
    for c in PASSIVE:
        if c in recs:
            parts += [f"### {c}", "```", text(recs[c]), "```"]
    parts += ["", "## Usage texts"]
    for c in USAGE:
        if c in recs:
            parts += [f"### {c}", "```", text(recs[c]), "```"]
    parts += ["### nfc", "nfc with no arguments opens an interactive NFC shell (prints an ASCII-art "
              "banner); subcommands: nfc scanner, nfc apdu, nfc mfu ..., nfc mfc ..."]
    OUT.write_text("\n".join(parts) + "\n")
    print(f"wrote {OUT} ({len(OUT.read_text())} chars)")


if __name__ == "__main__":
    main()
