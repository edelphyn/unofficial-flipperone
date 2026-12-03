#!/usr/bin/env python3
"""Build a Flipper Zero CLI reference from the official firmware source.

Collects, per CLI source file, the text of its *usage* functions (printf literals)
and every cli_print_usage("cmd", "args") call. The result grounds the teacher model
so generated send_to_flipper_zero calls use real command syntax.

Usage: python3 scripts/extract_fz_cli.py data/ref/flipperzero-firmware data/ref/flipper_zero_cli.md
"""
import re
import subprocess
import sys
from pathlib import Path

src, out = Path(sys.argv[1]), Path(sys.argv[2])
STR = r'"((?:[^"\\]|\\.)*)"'


def literals(text):
    """Concatenate adjacent C string literals, unescape the common escapes."""
    s = "".join(m.group(1) for m in re.finditer(STR, text))
    return s.replace("\\r", "").replace("\\n", "\n").replace('\\"', '"').replace("\\t", "\t")


def func_bodies(code, name_re):
    for m in re.finditer(r"\b(\w*" + name_re + r"\w*)\s*\([^;{)]*\)\s*\{", code):
        depth, i = 1, m.end()
        while depth and i < len(code):
            depth += {"{": 1, "}": -1}.get(code[i], 0)
            i += 1
        yield m.group(1), code[m.end():i - 1]


files = sorted(set(subprocess.run(
    ["grep", "-rlE", r"cli_print_usage|print_usage|CLI_COMMAND_INTERFACE|cli_registry_add_command",
     str(src / "applications")], capture_output=True, text=True).stdout.split()))
files = [f for f in files if "/debug/" not in f and "unit_tests" not in f]

sections = []
for f in files:
    code = Path(f).read_text(errors="replace")
    parts = []
    for name, body in func_bodies(code, "usage"):
        text = "\n".join(literals(line) for line in re.findall(r"printf\s*\((.*?)\);", body, re.S))
        if text.strip():
            parts.append(text.strip())
    calls = sorted({f"{a} {b}".strip() for a, b in
                    re.findall(r'cli_print_usage\(\s*' + STR + r'\s*,\s*' + STR, code)})
    if calls:
        parts.append("Argument forms:\n" + "\n".join(calls))
    regs = re.findall(r'cli_registry_add_command\(\s*\w+\s*,\s*"([^"]+)"', code)
    regs += re.findall(r'CLI_COMMAND_INTERFACE\(\s*(\w+)', code)
    if regs:
        parts.insert(0, "Commands: " + ", ".join(dict.fromkeys(regs)))
    if parts:
        sections.append(f"## {Path(f).relative_to(src)}\n\n```\n" + "\n\n".join(parts) + "\n```\n")

# NFC uses descriptor structs instead of usage printfs: nfc <command> [<action>] [-k|--key value]
FIELD = lambda body, k: (re.search(r"\." + k + r"\s*=\s*" + STR, body) or [None, ""])[1]
nfc_lines = []
for f in sorted((src / "applications/main/nfc/cli/commands").rglob("*.c")):
    code = f.read_text(errors="replace")
    keys = {}
    for var, body in re.findall(r"NfcCliKeyDescriptor\s+(\w+)(?:\[\])?\s*=\s*\{(.*?)\n\};", code, re.S):
        for item in re.findall(r"\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}", body) or [body]:
            if ".long_name" in item or ".short_name" in item:
                req = "required" if re.search(r"\.required\s*=\s*true", item) else "optional"
                val = " <value>" if re.search(r"\.parameter\s*=\s*true", item) else ""
                keys.setdefault(var, []).append(
                    f"-{FIELD(item, 'short_name')}|--{FIELD(item, 'long_name')}{val} ({req}): "
                    f"{FIELD(item, 'description')}")
    for body in re.findall(r"NfcCliActionDescriptor\s+\w+\s*=\s*\{(.*?)\n\};", code, re.S):
        kv = re.search(r"\.keys\s*=\s*&?(\w+)", body)
        nfc_lines.append(f"action {FIELD(body, 'name')}: {FIELD(body, 'description')}")
        nfc_lines += ["    " + k for k in keys.get(kv.group(1), [])] if kv else []
    for cmd, desc in re.findall(r'ADD_NFC_CLI_COMMAND\(\s*(\w+)\s*,\s*' + STR, code):
        nfc_lines.append(f"=> command: nfc {cmd}  {desc}".rstrip())
if nfc_lines:
    sections.append("## NFC (applications/main/nfc/cli/commands)\n\nSyntax: nfc <command> [<action>] "
                    "[keys]. Actions are listed before the command that owns them; a command whose "
                    "only action has its own name takes no action word.\n\n```\n"
                    + "\n".join(nfc_lines) + "\n```\n")

commit = subprocess.run(["git", "-C", str(src), "log", "-1", "--format=%h %cs"],
                        capture_output=True, text=True).stdout.strip()
out.write_text(f"# Flipper Zero CLI reference\n\nExtracted from flipperzero-firmware {commit}.\n\n"
               + "\n".join(sections))
print(f"{len(sections)} sections, {out.stat().st_size // 1024} KB -> {out}")
