#!/usr/bin/env python3
"""Record real Flipper Zero CLI transcripts with READ-ONLY commands (fixed allowlist).

Nothing here transmits, emulates, writes, deletes or changes settings: usage text (commands
sent without arguments), device/power/storage/Bluetooth info, and passive receives with short
timeouts (stopped with Ctrl+C by tools/flipper_zero.py). The transcripts ground the tool
simulator in this firmware's real output format and feed the knowledge base.

  envs/train/bin/python scripts/record_fz_transcripts.py      # -> data/ref/flipper_zero_transcripts.jsonl
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import flipper_zero  # noqa: E402

# (command, timeout_s). Usage text first, then info, then passive reads.
ALLOWLIST = [
    ("help", 10), ("device_info", 10), ("info", 10), ("uptime", 5), ("date", 5), ("free", 5),
    ("free_blocks", 5), ("loader list", 10), ("power info", 10), ("bt hci_info", 10),
    ("storage info /int", 10), ("storage info /ext", 10), ("storage list /ext", 15),
    ("storage list /ext/subghz", 10), ("storage list /ext/nfc", 10), ("storage list /ext/lfrfid", 10),
    ("storage list /ext/infrared", 10), ("storage list /ext/ibutton", 10), ("storage list /ext/badusb", 10),
    # usage text: the command alone prints its help on this CLI
    ("subghz", 10), ("nfc", 10), ("rfid", 10), ("ir", 10), ("ikey", 10), ("onewire", 10),
    ("storage", 10), ("gpio", 10), ("i2c", 10), ("loader", 10), ("power", 10), ("bt", 10), ("crypto", 10),
    ("js", 10), ("input", 10),
    # passive receives (nothing nearby is the expected, realistic result)
    ("subghz rx 433920000 0", 15), ("subghz rx 315000000 0", 15), ("subghz rx_raw 433920000", 10),
    ("nfc scanner", 12), ("rfid read", 12), ("ir rx", 12), ("ikey read", 12), ("onewire search", 10),
    ("i2c", 10),
]
FORBIDDEN = ("tx", "emulate", "write", "remove", "delete", "format", "rename", "move", "copy", "mkdir",
             "set", "factory_reset", "update", "reboot", "off", "sleep", "vibro", "buzzer", "led", "chat",
             "raw_emulate", "install", "start_rpc_session")


def main():
    out = ROOT / "data/ref/flipper_zero_transcripts.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    seen = set()
    with out.open("w") as f:
        for cmd, timeout in ALLOWLIST:
            words = cmd.split()
            assert not any(w in FORBIDDEN for w in words[1:]) and words[0] not in FORBIDDEN, cmd
            if cmd in seen:
                continue
            seen.add(cmd)
            t = time.time()
            res = flipper_zero.send_to_flipper_zero(cmd, timeout_s=timeout, connect_wait_s=0)
            rec = {"command": cmd, "result": res, "seconds": round(time.time() - t, 1),
                   "recorded": time.strftime("%Y-%m-%d %H:%M")}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            first = (res.get("output") or res.get("error") or "").strip().splitlines()[:1]
            print(f"{cmd:32s} {rec['seconds']:5.1f}s  {first[0][:70] if first else '(no output)'}", flush=True)
            time.sleep(0.5)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
