#!/usr/bin/env python3
"""Runtime for the `send_to_flipper_zero` tool (runs on the Flipper One).

Behaviour:
  1. Look for a Flipper Zero on USB (CDC serial, /dev/ttyACM*).
  2. If none is found, ask the user to connect one and wait (default 120 s).
     The user can cancel. Only then is an error returned.
  3. Send the CLI command, read until the CLI prompt returns, return the output.

Untested: written before the hardware is available. Verify the USB IDs and the
prompt string against a real Flipper Zero (`lsusb`, then `screen /dev/ttyACM0`).

Requires: pyserial (`pip install pyserial`).
"""
import json
import sys
import threading
import time

import serial
from serial.tools import list_ports

# Flipper Zero enumerates as an STMicroelectronics virtual COM port. VERIFY on hardware.
F0_VID, F0_PID = 0x0483, 0x5740
CLI_PROMPT = b">: "
POLL_S = 0.5


def find_flipper_zero():
    for p in list_ports.comports():
        if p.vid == F0_VID and p.pid == F0_PID:
            return p.device
        if p.product and "flipper" in p.product.lower():
            return p.device
    return None


class UserPrompt:
    """How the user is asked to connect the device.

    Replace `show`/`hide` with the Flipper One UI (screen + buttons) once its app API is
    known. This default works on any terminal: Enter = keep waiting, 'c' = cancel.
    """

    def __init__(self):
        self.cancelled = threading.Event()

    def show(self, wait_s):
        print(f"[flipper-one] Please connect a Flipper Zero over USB (USB-A or USB-C2). "
              f"Waiting {wait_s}s. Type 'c' + Enter to cancel.", file=sys.stderr, flush=True)
        if sys.stdin and sys.stdin.isatty():
            threading.Thread(target=self._watch_stdin, daemon=True).start()

    def _watch_stdin(self):
        for line in sys.stdin:
            if line.strip().lower() in ("c", "cancel", "q"):
                self.cancelled.set()
                return

    def hide(self, connected):
        msg = "Flipper Zero connected." if connected else "Stopped waiting for Flipper Zero."
        print(f"[flipper-one] {msg}", file=sys.stderr, flush=True)


def wait_for_flipper_zero(wait_s, prompt):
    dev = find_flipper_zero()
    if dev:
        return dev, None
    prompt.show(wait_s)
    deadline = time.monotonic() + wait_s
    while time.monotonic() < deadline:
        if prompt.cancelled.is_set():
            prompt.hide(False)
            return None, "user_cancelled"
        dev = find_flipper_zero()
        if dev:
            time.sleep(1.0)  # let the CDC port settle after enumeration
            prompt.hide(True)
            return dev, None
        time.sleep(POLL_S)
    prompt.hide(False)
    return None, "connect_timeout"


def run_cli(dev, command, timeout_s):
    with serial.Serial(dev, 230400, timeout=0.2) as s:
        s.reset_input_buffer()
        s.write(b"\r\n")  # wake the CLI and sync to a prompt
        _read_until_prompt(s, 3)
        s.write(command.encode() + b"\r\n")
        out, done = _read_until_prompt(s, timeout_s)
        if not done:  # long-running command (e.g. receive): stop it with Ctrl+C
            s.write(b"\x03")
            more, _ = _read_until_prompt(s, 3)
            out += more
    text = out.decode(errors="replace").replace("\r\n", "\n")
    lines = text.split("\n")
    if lines and lines[0].strip() == command.strip():  # drop the echoed command
        lines = lines[1:]
    text = "\n".join(lines).rsplit(CLI_PROMPT.decode(), 1)[0].strip()
    return text, done


def _read_until_prompt(s, timeout_s):
    buf, deadline = b"", time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        buf += s.read(4096)
        if buf.rstrip(b"\r\n ").endswith(CLI_PROMPT.strip()):
            return buf, True
    return buf, False


def send_to_flipper_zero(command, timeout_s=15, connect_wait_s=120, prompt=None):
    timeout_s = max(1, min(int(timeout_s), 300))
    connect_wait_s = max(0, min(int(connect_wait_s), 600))
    dev, err = wait_for_flipper_zero(connect_wait_s, prompt or UserPrompt())
    if err:
        return {"error": err}
    try:
        output, completed = run_cli(dev, command, timeout_s)
    except serial.SerialException as e:
        return {"error": "serial_error", "detail": str(e)}
    return {"device": dev, "output": output, "completed": completed}


if __name__ == "__main__":
    args = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {"command": "device_info"}
    print(json.dumps(send_to_flipper_zero(**args), indent=1))
