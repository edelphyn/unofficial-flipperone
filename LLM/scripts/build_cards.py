#!/usr/bin/env python3
"""Assemble the Hugging Face model cards (release/cards/<model>.README.md).

<model>.md is the per-model template; {common} is replaced with common.md, and {tools} inside
common.md with a Tools section generated from data/tools/tools.json (the exact schemas the
models are trained on), so the cards can't drift from the training data.

  python3 scripts/build_cards.py
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CARDS = ROOT / "release/cards"
sys.path.insert(0, str(ROOT / "scripts"))
SYSTEM = re.search(r'SYSTEM = \((.*?)\)\n', (ROOT / "scripts/gen_tool_data.py").read_text(), re.S)
SYSTEM = "".join(re.findall(r'"([^"]*)"', SYSTEM.group(1)))

GROUPS = [
    ("Shell and security tools", ["linux_command", "security_tool", "tool_help", "write_file", "edit_file"]),
    ("Knowledge and web", ["knowledge", "web_search", "fetch_url"]),
    ("Phishing and malware checks", ["inspect_suspicious"]),
    ("Networking and radios", ["net_info", "wifi_scan", "ble_scan"]),
    ("Header pins and buses", ["gpio_read", "gpio_write", "uart_transfer", "i2c_transfer",
                               "spi_transfer", "can_send", "can_dump"]),
    ("M.2 and USB modules", ["modules_info", "cellular", "gnss", "sdr", "lora"]),
    ("Flipper Zero", ["send_to_flipper_zero"]),
    ("Escalation", ["escalate"]),
]
# What the runtime asks the user to confirm before running (mirrors is_hazardous() in
# scripts/gen_tool_data.py, which decides where training samples contain confirmations).
CONFIRM = {
    "linux_command": "commands that change the system (rm, mv, dd, package installs, service and "
                     "network changes, redirects to files...) or start an active security tool",
    "security_tool": "always",
    "gpio_write": "always", "spi_transfer": "always", "can_send": "always",
    "uart_transfer": "when `send` is set",
    "i2c_transfer": "`write`",
    "cellular": "`connect`, `sms_send`, `at`",
    "sdr": "`transmit`",
    "lora": "`send`",
    "send_to_flipper_zero": "transmit, emulate, write, delete/rename/format storage, `gpio set`, "
                            "update, factory reset",
}


def param_cell(name, p, required):
    bits = [f"`{name}`" + ("" if name in required else "?"), p.get("type", "")]
    if "enum" in p:
        bits.append("one of " + ", ".join(f"`{v}`" for v in p["enum"]))
    if p.get("description"):
        bits.append(p["description"])
    return bits[0] + " (" + "; ".join(b for b in bits[1:] if b) + ")"


def tools_section():
    tools = {t["function"]["name"]: t["function"] for t in json.loads((ROOT / "data/tools/tools.json").read_text())}
    listed = [n for _, ns in GROUPS for n in ns]
    assert sorted(listed) == sorted(tools), set(listed) ^ set(tools)
    out = [
        "## Tools",
        "",
        f"Every model uses the same **{len(tools)} tools**, as OpenAI-style function definitions. The model "
        "only emits tool calls. The runtime on the Flipper One executes them and returns JSON results. "
        "The exact JSON schemas (`tools.json`) and the system prompt will ship with the v0.1 runtime "
        "files. Pass them unchanged, because the models were trained on exactly these definitions.",
        "",
        "In the tables, `name?` marks an optional parameter. **Confirm** lists what the runtime asks "
        "the user to approve before running. If the user declines, the tool returns "
        "`{\"error\": \"user_denied\"}` and the model is trained to accept that and offer alternatives.",
        "",
    ]
    for title, names in GROUPS:
        out += [f"### {title}", "", "| Tool | What it does | Parameters | Confirm |", "|---|---|---|---|"]
        for n in names:
            f = tools[n]
            props = f.get("parameters", {}).get("properties", {})
            req = f.get("parameters", {}).get("required", [])
            params = "<br>".join(param_cell(k, v, req) for k, v in props.items()) or "none"
            desc = f["description"].replace("|", "\\|")
            out.append(f"| `{n}` | {desc} | {params.replace('|', chr(92) + '|')} | {CONFIRM.get(n, 'no')} |")
        out.append("")
    out += [
        "**Conventions:**",
        "",
        "- Long shell output is truncated (`\"truncated\": true`, head and tail kept) and the full text "
        "is saved to the file named in `full_output`, which the model can search with `linux_command`.",
        "- `send_to_flipper_zero` passes one Flipper Zero CLI command (for example `subghz rx 433920000 0`, "
        "`rfid read`, `storage list /ext/subghz`). Files on the Zero live under `/ext/...`. If no Zero "
        "is plugged in, the runtime asks the user to connect one. `user_cancelled` and `connect_timeout` "
        "are reported to the user, not retried.",
        "- `escalate` is only offered when the user has configured a bigger model (Inkling 2 Mini on the "
        "16 GB Flipper One, or another model the user chooses). The bigger model's answer goes straight "
        "to the user. The fine-tuned models are trained both with and without it, so they work either way.",
        "- Inkling 2 Mini's stock preview file (before v0.1) isn't fine-tuned on these tools; the v0.1 "
        "file is.",
        "- Pin, bus and port names (`B0`–`B5`, `A2`–`A7`, `UART2`, `I2C2`, `SPI3`, `CAN0`, ...) follow the "
        "Flipper One header. Hardware, module and Flipper Zero results in the v0.1 training data are "
        "simulated (see the known limitation above).",
        "",
        "**System prompt** (keep identical at runtime):",
        "",
        "```text",
        SYSTEM,
        "```",
    ]
    return "\n".join(out)


NC_LICENSE = ("These weights are released under **CC BY-NC 4.0** (non-commercial use, attribution "
              "required).\nThe upstream model's own license and terms also apply and are reproduced or "
              "linked below.")
LICENSE = {
    "gemma": NC_LICENSE, "lfm3": NC_LICENSE, "granite": NC_LICENSE, "lfm25": NC_LICENSE, "e4b": NC_LICENSE, "dory": NC_LICENSE, "gemma26": NC_LICENSE, "arctic": NC_LICENSE, "antarctic": NC_LICENSE, "micro_atlantic": NC_LICENSE, "micro_arctic": NC_LICENSE, "ultra": NC_LICENSE,
    "ultra_pacific": NC_LICENSE, "ultra_indian": NC_LICENSE,
    # The preview file mirrors Unsloth's unmodified Apache-2.0 file, which we can't relicense as
    # non-commercial. The fine-tuned v0.1 weights are CC BY-NC 4.0 like the other models.
    "inkling": ("The stock preview file is Unsloth's unmodified quantization of Inkling 2 Mini and stays under "
                "the **Apache License 2.0** (copy in `LICENSE`). Thinking Machines' "
                "[Model Acceptable Use Policy](https://thinkingmachines.ai/model-acceptable-use-policy/) also applies, "
                "to the stock and the fine-tuned weights alike. The fine-tuned v0.1 weights are released under **CC BY-NC 4.0** "
                "(copy in `LICENSE-CC-BY-NC`), like the other models in this family."),
}

# card template -> Hugging Face repo
REPOS = {"gemma": "delphyn-mini-pacific", "lfm3": "delphyn-nano-atlantic",
         "inkling": "delphyn-mini-antarctic", "gptoss20": "delphyn-mini-indian",
         "granite": "delphyn-micro-pacific", "lfm25": "delphyn-nano-pacific",
         "e4b": "delphyn-mini-atlantic", "dory": "delphyn-micro-antarctic",
         "gemma26": "delphyn-mini-arctic",
         "arctic": "delphyn-nano-arctic", "antarctic": "delphyn-nano-antarctic",
         "micro_atlantic": "delphyn-micro-atlantic", "micro_arctic": "delphyn-micro-arctic",
         # Delphyn Ultra (80 GB machines such as a Tiiny, not Flipper One tiers; ultra_spec.py); v0.2: full training, no time cap
         "ultra": "delphyn-ultra-atlantic", "ultra_pacific": "delphyn-ultra-pacific",
         "ultra_indian": "delphyn-ultra-indian"}


def main():
    common = (CARDS / "common.md").read_text().replace("{tools}", tools_section())
    for m in REPOS:
        out = CARDS / f"{m}.README.md"
        card = (CARDS / f"{m}.md").read_text()
        files = ROOT / "release/files" / f"{m}.md"
        if files.exists():  # released: the measured file list replaces the "Planned file(s)" paragraph
            sec = files.read_text().strip() + "\n"
            card, n = re.subn(r"Planned files?:.*?(?=\n\n)", lambda _: sec.rstrip(), card, count=1, flags=re.S)
            if not n:
                card = card.replace("{common}", sec + "\n{common}", 1)
        out.write_text(card.replace("{common}", common.replace("{license}", LICENSE[m])))
        print(f"wrote {out.relative_to(ROOT)} ({len(out.read_text())} chars)")


if __name__ == "__main__":
    main()
