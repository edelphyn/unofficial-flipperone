#!/usr/bin/env python3
"""Shell tools for the Flipper One assistant: linux_command, kali_tool, tool_help.

Implements the result contract in data/tools/result_formats.json. The same code runs on the
device (LocalExec) and in the training lab (PodmanExec into the flab-kali container), so
recorded training outputs match what the released models will see.

  python3 tools/shell_tools.py --lab linux_command '{"command": "ip -br addr"}'
"""
import json
import re
import shlex
import subprocess
import sys
import time
import uuid
from pathlib import Path

MAX_LINES = 200           # above this, keep HEAD + TAIL lines and save the rest
HEAD = TAIL = 100
MAX_LINE_CHARS = 2000     # very long single lines (minified JSON, hex) are clipped too
MAX_CHARS = 16000         # ~4K tokens: total stdout kept inline (head + tail), rest in the file
OUT_DIR = "/root/.assistant/out"
TLDR_DIRS = [Path(__file__).resolve().parent.parent / "data/ref/tldr/pages" / d
             for d in ("linux", "common")]


class LocalExec:
    """Run on the device itself."""
    def run(self, command, timeout_s):
        return subprocess.run(["timeout", "--signal=INT", "--kill-after=5", str(timeout_s),
                               "bash", "-c", command], capture_output=True, timeout=timeout_s + 15)

    def write_file(self, path, data):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_bytes(data)


class PodmanExec(LocalExec):
    """Run inside a lab container (default: flab-kali)."""
    def __init__(self, container="flab-kali"):
        self.c = container

    def run(self, command, timeout_s):
        return subprocess.run(["podman", "exec", self.c, "timeout", "--signal=INT",
                               "--kill-after=5", str(timeout_s), "bash", "-c", command],
                              capture_output=True, timeout=timeout_s + 30)

    def write_file(self, path, data):
        subprocess.run(["podman", "exec", "-i", self.c, "sh", "-c",
                        f"mkdir -p {shlex.quote(str(Path(path).parent))} && cat > {shlex.quote(path)}"],
                       input=data, check=True)


ANSI = re.compile(rb"\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b[()][A-Za-z0-9]|\r(?!\n)")


def _shape(ex, stdout, stderr, exit_code, extra=None):
    # Colour codes and carriage-return progress bars are noise for the model.
    stdout, stderr = ANSI.sub(b"", stdout), ANSI.sub(b"", stderr)
    out = stdout.decode(errors="replace")
    err = stderr.decode(errors="replace")
    lines = out.split("\n")
    res = dict(extra or {})
    res.update({"exit_code": exit_code})
    long_line = any(len(line) > MAX_LINE_CHARS for line in lines)
    if len(lines) > MAX_LINES or long_line or len(out) > MAX_CHARS:
        path = f"{OUT_DIR}/{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}.txt"
        ex.write_file(path, stdout)
        clip = [line if len(line) <= MAX_LINE_CHARS else line[:MAX_LINE_CHARS] + " [...]"
                for line in lines]
        if len(clip) > MAX_LINES:
            clip = clip[:HEAD] + [f"[... {len(clip) - HEAD - TAIL} lines omitted ...]"] + clip[-TAIL:]
        text = "\n".join(clip)
        if len(text) > MAX_CHARS:  # many long lines: also cap total size
            half = MAX_CHARS // 2
            text = text[:half] + f"\n[... {len(text) - MAX_CHARS} characters omitted ...]\n" + text[-half:]
        res.update({"stdout": text, "stderr": err[-4000:], "truncated": True,
                    "full_output": path, "total_lines": len(lines)})
    else:
        res.update({"stdout": out, "stderr": err[-4000:], "truncated": False})
    return res


def linux_command(ex, command, timeout_s=30):
    timeout_s = max(1, min(int(timeout_s), 600))
    try:
        p = ex.run(command, timeout_s)
    except subprocess.TimeoutExpired:
        return {"error": "timeout", "detail": f"no exit after {timeout_s}s"}
    return _shape(ex, p.stdout, p.stderr, p.returncode)


def kali_tool(ex, tool, args, timeout_s=60):
    timeout_s = max(1, min(int(timeout_s), 3600))
    if not tool or any(c in tool for c in " ;|&$`'\"<>()"):
        return {"error": "bad_tool", "detail": "tool must be a single executable name"}
    command = f"{tool} {args}".strip()
    which = ex.run(f"command -v {shlex.quote(tool)}", 10)
    if which.returncode != 0:
        return {"error": "not_installed", "detail": f"{tool} is not installed"}
    try:
        p = ex.run(command, timeout_s)
    except subprocess.TimeoutExpired:
        return {"error": "timeout", "detail": f"no exit after {timeout_s}s", "command": command}
    return _shape(ex, p.stdout, p.stderr, p.returncode, {"command": command})


def tool_help(ex, tool, detail="brief", grep=None):
    if not tool or any(c in tool for c in " ;|&$`'\"<>()/"):
        return {"error": "not_found", "detail": "invalid tool name"}
    if detail == "brief":
        for d in TLDR_DIRS:
            page = d / f"{tool}.md"
            if page.exists():
                return {"tool": tool, "source": "tldr", "text": page.read_text()}
        detail = "full"  # no tldr page: fall back to --help
    q = shlex.quote(tool)
    filt = f" | grep -E -i -- {shlex.quote(grep)}" if grep else ""
    for source, cmd in (("help", f"{q} --help 2>&1"), ("help", f"{q} -h 2>&1"),
                        ("man", f"MANWIDTH=100 man -P cat {q} 2>/dev/null")):
        p = ex.run(f"command -v {q} >/dev/null || man -w {q} >/dev/null 2>&1 || exit 127; "
                   f"{cmd}{filt} | head -n 400", 20)
        text = p.stdout.decode(errors="replace").strip()
        if p.returncode == 127 and not text:
            return {"error": "not_found", "detail": f"no such command: {tool}"}
        if len(text.splitlines()) >= 3 and "unrecognized option" not in text[:200]:
            return {"tool": tool, "source": source, "text": text}
    return {"error": "not_found", "detail": f"no help available for {tool}"}


TOOLS = {"linux_command": linux_command, "kali_tool": kali_tool, "tool_help": tool_help}


def call(ex, name, args):
    return TOOLS[name](ex, **args)


if __name__ == "__main__":
    argv = sys.argv[1:]
    ex = PodmanExec() if argv and argv[0] == "--lab" else LocalExec()
    if argv and argv[0] == "--lab":
        argv = argv[1:]
    print(json.dumps(call(ex, argv[0], json.loads(argv[1])), indent=1))
