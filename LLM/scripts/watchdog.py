#!/usr/bin/env python3
"""Keep an eye on every machine of the cluster: notice reboots, crashes and dropouts, and say why.

Every minute each machine (this one and scripts/remote/machines.json) reports its boot id. Then:
  * a new boot id      -> incident "rebooted": when it was last seen, and the evidence left behind by the
                          previous boot (the kernel log: out-of-memory kills, GPU hangs and errors, blocked
                          tasks; logs/memlog.tsv: RAM / GPU memory just before), with a likely cause;
  * no answer for 5 min -> incident "unreachable" (once), then "back" when it answers again.
Incidents go to runs/cluster/incidents.jsonl (the dashboard shows them) and to a desktop notification here.
The jobs themselves come back by scripts/jobctl.sh boot (flipper-boot at every boot). Runs on every cluster
manager (scripts/mesh.py); only the current leader watches and alerts.

  envs/train/bin/python scripts/watchdog.py [--once]
"""
import argparse
import json
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cluster  # noqa: E402  (node list and SSH helper)

ROOT = cluster.ROOT
STATE = ROOT / "runs/cluster/watch.json"
INCIDENTS = ROOT / "runs/cluster/incidents.jsonl"
DOWN_AFTER = 300  # seconds without an answer before "unreachable"

PROBE = ("if [ -r /proc/sys/kernel/random/boot_id ]; then echo linux $(cat /proc/sys/kernel/random/boot_id) "
         "$(cut -d' ' -f1 /proc/uptime); else b=$(sysctl -n kern.boottime | sed 's/^{ sec = \\([0-9]*\\),.*/\\1/'); "
         "echo mac $b $(( $(date +%s) - b )); fi")

# kernel messages that explain a crash, most telling first
SIGNS = [("out of memory", "out-of-memory kill"), ("killed process", "out-of-memory kill"),
         ("blocked for more than", "tasks hung (on the Z13 this was GPU memory full: desktop blocked on eviction)"),
         ("ring gfx", "GPU hang / reset"), ("gpu reset", "GPU hang / reset"), ("amdgpu: gpu fault", "GPU fault"),
         ("xid", "NVIDIA GPU error (Xid)"), ("nvrm", "NVIDIA driver error"), ("critical temperature", "overheating"), ("thermal shutdown", "overheating"),
         ("temperature above threshold", "overheating (CPU throttled)"),
         ("kernel panic", "kernel panic"), ("watchdog: bug", "CPU lockup")]
# Each machine reports its own boot time (its own clock and time zone, like its memlog), then the evidence.
EVIDENCE = {
    "linux": (r"uptime -s; echo ===; journalctl -b -1 -k --no-pager -o short-iso 2>/dev/null | grep -i -E "
              r"'out of memory|killed process|blocked for more than|ring gfx|gpu reset|gpu fault|xid|nvrm|critical temperature|thermal shutdown|temperature above threshold|"
              r"kernel panic|watchdog: bug' | tail -n 8; echo ===; journalctl -b -1 -n 1 --no-pager -o short-iso "
              r"2>/dev/null | tail -n 1; echo ===; tail -n 1500 logs/memlog.tsv 2>/dev/null"),
    # macOS: the hardware's "previous shutdown cause" (logged at boot) and panic reports; no sudo needed
    "mac": (r"b=$(sysctl -n kern.boottime | sed 's/^{ sec = \([0-9]*\),.*/\1/'); date -r $b '+%Y-%m-%d %H:%M:%S'; "
            r"echo ===; log show --start \"$(date -r $((b - 120)) '+%Y-%m-%d %H:%M:%S')\" --end "
            r"\"$(date -r $((b + 900)) '+%Y-%m-%d %H:%M:%S')\" --style compact --predicate "
            r"'eventMessage CONTAINS \"shutdown cause\"' 2>/dev/null | grep -i 'shutdown cause' | tail -n 2; "
            r"ls -t /Library/Logs/DiagnosticReports 2>/dev/null | grep -i -E 'panic|reset|watchdog|stacks' | head -n 3; "
            r"echo ===; echo; echo ===; tail -n 1500 logs/memlog.tsv 2>/dev/null"),
}
# macOS "Previous shutdown cause" codes (Apple's own logging; the common ones)
MAC_CAUSES = {"5": "normal shutdown / restart", "3": "forced shutdown (power button held) or hard reset",
              "0": "power loss", "-3": "overheating (several temperature sensors over the limit)",
              "-60": "disk error", "-61": "the watchdog timer: the system stopped responding",
              "-62": "the watchdog timer: the system stopped responding", "-128": "unknown cause (often a kernel panic)"}


def log(msg):
    print(f"[watchdog {time.strftime('%a %H:%M')}] {msg}", flush=True)


def notify(title, body):
    """Desktop notification here + e-mail to the phone (scripts/notify.py)."""
    try:
        import notify as N
        N.send(title, body)
    except Exception as e:  # noqa: BLE001 (an alert must never stop the watching)
        log(f"alert not sent: {type(e).__name__}: {e}")


def evidence(node, kind):
    """What the previous boot left: likely cause, kernel / system lines, its last log time, memory just before."""
    rc, out = cluster.run_on(node, EVIDENCE[kind], timeout=180)
    parts = (out.split("===") + ["", "", "", ""])[:4]
    booted = parts[0].strip()[:19]
    kern = [l.strip() for l in parts[1].strip().splitlines() if l.strip()]
    last = parts[2].strip()[:25]
    rows = [l.split("\t") for l in parts[3].strip().splitlines()[1:] if "\t" in l and booted and l[:19] < booted]
    mem = None
    if rows:
        recent = rows[-20:]
        mem = {"last_row": rows[-1], "peak_gpu_mem_gib": max(float(r[4]) for r in recent if len(r) > 4),
               "min_ram_avail_gib": min(float(r[2]) for r in recent if len(r) > 2)}
        if len(rows[-1]) > 7:  # macOS columns: memory-pressure level, thermal CPU speed limit
            mem.update(max_pressure_level=max(float(r[6]) for r in recent),
                       min_cpu_speed_limit_pct=min(float(r[7]) for r in recent))
    cause = None
    low = " ".join(kern).lower()
    code = re.search(r"shutdown cause:\s*(-?\d+)", low)
    if code:
        cause = f"macOS shutdown cause {code[1]}: {MAC_CAUSES.get(code[1], 'see Apple shutdown cause codes')}"
        if any(k in low for k in ("panic",)):
            cause += "; a panic report was written"
    for key, what in SIGNS:
        if not cause and key in low:
            cause = what
    if not cause and mem:
        if mem["min_ram_avail_gib"] < 3 or mem["peak_gpu_mem_gib"] > 100 or mem.get("max_pressure_level", 0) >= 4:
            cause = "memory nearly full just before (likely memory exhaustion)"
        elif mem.get("min_cpu_speed_limit_pct", 100) < 80:
            cause = "CPU was thermally throttled just before (overheating?)"
    if not cause:
        cause = "no kernel or memory evidence: power loss, a hard freeze, or a normal restart"
    return {"likely_cause": cause, "kernel": kern[-6:], "booted_local": booted, "last_log_line_at": last,
            "memory_before": mem}


def record(inc):
    INCIDENTS.parent.mkdir(parents=True, exist_ok=True)
    with open(INCIDENTS, "a") as f:
        f.write(json.dumps(inc) + "\n")


def cycle(state):
    now = time.time()
    try:  # machines the user took out of service (queue.json "paused_nodes", e.g. the Mac's stopped VM): no alarms
        paused = set(json.loads((ROOT / "release/queue.json").read_text()).get("paused_nodes", []))
    except (OSError, ValueError):
        paused = set()
    for name, node in cluster.nodes().items():
        if name in paused or node.get("via"):  # via: a device on another machine (its host is watched)
            state.pop(name, None)
            continue
        st = state.setdefault(name, {})
        rc, out = cluster.run_on(node, PROBE, timeout=30)
        f = out.split()
        if rc != 0 or len(f) < 3:
            st.setdefault("down_since", now)
            if now - st["down_since"] > DOWN_AFTER and not st.get("alerted"):
                st["alerted"] = True
                since = time.strftime("%a %H:%M", time.localtime(st.get("last_ok", st["down_since"])))
                record({"time": time.strftime("%Y-%m-%d %H:%M"), "node": name, "label": node["label"],
                        "kind": "unreachable", "detail": f"no answer since {since}"})
                log(f"{name}: unreachable since {since}")
                notify(f"{node['label']} is not answering", f"No answer since {since}.")
            continue
        boot_id, uptime = f[1], float(f[2])
        if st.get("alerted"):
            down = time.strftime("%a %H:%M", time.localtime(st.get("down_since", now)))
            record({"time": time.strftime("%Y-%m-%d %H:%M"), "node": name, "label": node["label"],
                    "kind": "back", "detail": f"answering again (down since {down})"})
            log(f"{name}: back")
        st.pop("down_since", None)
        st.pop("alerted", None)
        if st.get("boot_id") and st["boot_id"] != boot_id:
            boot_ts = now - uptime
            ev = evidence(node, f[0])
            if f[0] == "mac":
                ev["likely_cause"] += " (FileVault: after a restart it waits for the password before anything runs)"
            inc = {"time": time.strftime("%Y-%m-%d %H:%M"), "node": name, "label": node["label"], "kind": "rebooted",
                   "booted": time.strftime("%Y-%m-%d %H:%M", time.localtime(boot_ts)),
                   "last_seen": time.strftime("%Y-%m-%d %H:%M", time.localtime(st.get("last_ok", boot_ts))), **ev}
            record(inc)
            log(f"{name}: rebooted at {inc['booted']} ({ev['likely_cause']})")
            notify(f"{node['label']} rebooted", f"At {inc['booted']}. Likely cause: {ev['likely_cause']}. "
                   "Its jobs restart automatically.")
        st.update(boot_id=boot_id, last_ok=now)
    STATE.write_text(json.dumps(state, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args()
    try:
        state = json.loads(STATE.read_text())
    except (OSError, ValueError):
        state = {}
    while True:
        try:
            hb = json.loads((ROOT / "runs/cluster/heartbeat.json").read_text()) if (ROOT / "runs/cluster/heartbeat.json").exists() else {}
            if hb.get("role") != "leader" and not a.once:  # every manager runs this; only the leader watches
                time.sleep(60)
                try:  # the leader's copy of what it saw, so a takeover starts from it
                    state = json.loads(STATE.read_text())
                except (OSError, ValueError):
                    pass
                continue
            cycle(state)
        except Exception as e:  # noqa: BLE001 (keep watching)
            log(f"cycle failed: {type(e).__name__}: {e}")
        if a.once:
            return
        time.sleep(60)


if __name__ == "__main__":
    main()
