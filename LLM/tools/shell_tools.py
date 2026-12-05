#!/usr/bin/env python3
"""Shell tools for the Flipper One assistant: linux_command, security_tool, tool_help, write_file,
edit_file.

Implements the result contract in data/tools/result_formats.json. The same code runs on the
device (LocalExec) and in the training lab (PodmanExec into the flab-deb container), so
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
    """Run inside a lab container (default: flab-deb, the Debian 13 lab Flipper One)."""
    def __init__(self, container="flab-deb", cpus=None):
        self.c = container
        # cpus="0-7": run on 8 CPUs like the RK3576 (the lab's fake /proc and /sys say 8; see
        # lab/debian/fakehw.py), so nproc, make -j and thread pools see the device's count
        self.pin = ["taskset", "-c", cpus] if cpus else []

    def run(self, command, timeout_s):
        return subprocess.run(["podman", "exec", self.c, *self.pin, "timeout", "--signal=INT",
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


# Command -> Debian package, where the names differ. None = not packaged in Debian.
DEBIAN_PACKAGE = {"dig": "bind9-dnsutils", "nslookup": "bind9-dnsutils", "host": "bind9-dnsutils",
                  "exiftool": "libimage-exiftool-perl", "lnkinfo": "liblnk-utils", "nc": "netcat-openbsd",
                  "ftp": "tnftp", "mosquitto_sub": "mosquitto-clients", "mosquitto_pub": "mosquitto-clients",
                  "redis-cli": "redis-tools", "snmpwalk": "snmp", "snmpget": "snmp", "aireplay-ng": "aircrack-ng",
                  "airodump-ng": "aircrack-ng", "airmon-ng": "aircrack-ng", "candump": "can-utils",
                  "cansend": "can-utils", "i2cdetect": "i2c-tools", "iwconfig": "wireless-tools",
                  "unsquashfs": "squashfs-tools", "strings": "binutils", "objdump": "binutils",
                  "readelf": "binutils", "testssl": "testssl.sh", "nikto": None, "enum4linux": None,
                  "enum4linux-ng": None, "searchsploit": None, "msfconsole": None, "msfvenom": None,
                  "netexec": None, "nxc": None, "crackmapexec": None, "responder": None}


def security_tool(ex, tool, args, timeout_s=60):
    timeout_s = max(1, min(int(timeout_s), 3600))
    if not tool or any(c in tool for c in " ;|&$`'\"<>()"):
        return {"error": "bad_tool", "detail": "tool must be a single executable name"}
    command = f"{tool} {args}".strip()
    which = ex.run(f"command -v {shlex.quote(tool)}", 10)
    if which.returncode != 0:
        pkg = DEBIAN_PACKAGE.get(tool, tool)
        if pkg is None:
            return {"error": "not_installed", "detail": f"{tool} is not installed and is not in Debian's "
                    "repositories", "debian_package": None}
        return {"error": "not_installed", "detail": f"{tool} is not installed", "debian_package": pkg,
                "install": f"apt install {pkg}"}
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


MAX_FILE_CHARS = 200_000  # write_file/edit_file: plain text source files, not binaries


def _abs(path):
    """Relative paths are relative to the home directory, like the shell's working directory."""
    return path if path.startswith("/") else f"/root/{path}"


def _read(ex, path):
    p = ex.run(f"cat -- {shlex.quote(path)}", 15)
    return None if p.returncode != 0 else p.stdout.decode("utf-8", errors="replace")


def write_file(ex, path, content, append=False):
    """Creates or overwrites (or appends to) a text file; parent folders are created."""
    if not path or "\0" in path:
        return {"error": "bad_path", "detail": "path is empty or invalid"}
    if len(content) > MAX_FILE_CHARS:
        return {"error": "too_large", "detail": f"content over {MAX_FILE_CHARS} characters"}
    path = _abs(path)
    existed = ex.run(f"test -e {shlex.quote(path)}", 10).returncode == 0
    data = content.encode()
    if append and existed:
        old = _read(ex, path)
        if old is None:
            return {"error": "unreadable", "detail": f"cannot read {path} to append"}
        data = old.encode() + data
    try:
        ex.write_file(path, data)
    except Exception as e:  # noqa: BLE001
        return {"error": "write_failed", "detail": str(e)[:200]}
    return {"path": path, "bytes": len(data), "lines": data.count(b"\n") + (0 if data.endswith(b"\n") or not data else 1),
            "created": not existed, "appended": bool(append and existed)}


def edit_file(ex, path, old_text, new_text, replace_all=False):
    """Replaces exact text in a file. old_text must match exactly (whitespace included) and,
    unless replace_all, occur exactly once."""
    path = _abs(path)
    cur = _read(ex, path)
    if cur is None:
        return {"error": "not_found", "detail": f"cannot read {path}"}
    if not old_text:
        return {"error": "bad_args", "detail": "old_text is empty"}
    n = cur.count(old_text)
    if n == 0:
        return {"error": "no_match", "detail": "old_text not found (it must match exactly, including indentation)"}
    if n > 1 and not replace_all:
        return {"error": "ambiguous", "detail": f"old_text occurs {n} times; add surrounding lines or set replace_all"}
    new = cur.replace(old_text, new_text) if replace_all else cur.replace(old_text, new_text, 1)
    try:
        ex.write_file(path, new.encode())
    except Exception as e:  # noqa: BLE001
        return {"error": "write_failed", "detail": str(e)[:200]}
    # a few lines around the (first) change, numbered, so the result can be checked
    start = new[: new.find(new_text)].count("\n") if new_text else cur[: cur.find(old_text)].count("\n")
    lines = new.split("\n")
    lo, hi = max(0, start - 3), min(len(lines), start + new_text.count("\n") + 4)
    return {"path": path, "replacements": n if replace_all else 1,
            "snippet": "\n".join(f"{i + 1:>5}  {lines[i]}" for i in range(lo, hi))}


TOOLS = {"linux_command": linux_command, "security_tool": security_tool, "tool_help": tool_help,
         "write_file": write_file, "edit_file": edit_file}


def call(ex, name, args):
    return TOOLS[name](ex, **args)


if __name__ == "__main__":
    argv = sys.argv[1:]
    ex = PodmanExec() if argv and argv[0] == "--lab" else LocalExec()
    if argv and argv[0] == "--lab":
        argv = argv[1:]
    print(json.dumps(call(ex, argv[0], json.loads(argv[1])), indent=1))
