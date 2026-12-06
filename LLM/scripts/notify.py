#!/usr/bin/env python3
"""Phone alerts for the cluster: e-mail through Gmail (SMTP over SSL, an app password).

Private settings (scripts/remote, never published):
  scripts/remote/notify.json          {"to": "...", "from": "..."}  (from defaults to to)
  scripts/remote/gmail_app_password   the 16-character app password, mode 600
Messages that can't be sent yet (no password, no network) wait in runs/cluster/outbox.jsonl and go out
with the next send. Every message is also a desktop notification where one can be shown.

  python3 scripts/notify.py "subject" "body"     # send one
  python3 scripts/notify.py --flush              # send what waits in the outbox
"""
import json
import smtplib
import socket
import ssl
import subprocess
import sys
import time
from email.message import EmailMessage
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CFG = ROOT / "scripts/remote/notify.json"
PASSWORD = ROOT / "scripts/remote/gmail_app_password"
OUTBOX = ROOT / "runs/cluster/outbox.jsonl"


def _desktop(subject, body):
    try:
        subprocess.run(["notify-send", "-a", "Flipper One LLM", "-u", "critical", subject, body],
                       timeout=10, capture_output=True)
    except (OSError, subprocess.TimeoutExpired):
        pass


def _smtp(msgs):
    cfg = json.loads(CFG.read_text())
    pw = PASSWORD.read_text().strip().replace(" ", "")
    to, frm = cfg["to"], cfg.get("from", cfg["to"])
    with smtplib.SMTP_SSL("smtp.gmail.com", 465, context=ssl.create_default_context(), timeout=30) as s:
        s.login(frm, pw)
        for m in msgs:
            em = EmailMessage()
            em["From"], em["To"] = f"Flipper cluster <{frm}>", to
            em["Subject"] = f"[flipper] {m['subject']}"
            em.set_content(f"{m['body']}\n\n{m['time']} · sent by {m['host']}")
            s.send_message(em)


def _pending():
    try:
        return [json.loads(l) for l in OUTBOX.read_text().splitlines() if l.strip()]
    except OSError:
        return []


def flush(extra=()):
    """Send everything waiting plus extra; whatever fails stays in the outbox. True if all went out."""
    msgs = _pending() + list(extra)
    if not msgs:
        return True
    try:
        if not (CFG.exists() and PASSWORD.exists()):
            raise RuntimeError("e-mail not set up yet (scripts/remote/notify.json + gmail_app_password)")
        _smtp(msgs)
        OUTBOX.unlink(missing_ok=True)
        return True
    except Exception as e:  # noqa: BLE001 (keep it for the next try)
        OUTBOX.parent.mkdir(parents=True, exist_ok=True)
        OUTBOX.write_text("".join(json.dumps(m) + "\n" for m in msgs[-200:]))
        print(f"[notify] not sent now ({type(e).__name__}: {e}); {len(msgs)} waiting", file=sys.stderr, flush=True)
        return False


def send(subject, body=""):
    _desktop(subject, body)
    return flush([{"subject": subject, "body": body, "time": time.strftime("%a %Y-%m-%d %H:%M %Z"),
                   "host": socket.gethostname().split(".")[0]}])


if __name__ == "__main__":
    if sys.argv[1:] == ["--flush"]:
        sys.exit(0 if flush() else 1)
    send(sys.argv[1], " ".join(sys.argv[2:]))
