#!/usr/bin/env python3
"""Restart this machine's userspace Tailscale when it silently stops passing traffic.

The leader machine's tailscaled (userspace networking, a systemd --user service) once kept reporting "running" while no
other machine answered for over 20 minutes, which stalled every checkpoint copy and job start (2026-12-07);
a restart fixed it at once. Every minute this pings the other online cluster machines over Tailscale; if none
answers for 3 checks in a row it restarts the service (at most once per 10 min) and logs it.

  envs/train/bin/python scripts/tailscale_heal.py
"""
import json
import subprocess
import time
from pathlib import Path

HOME = Path.home()
SOCK = next((HOME / ".local/share/tailscale").glob("*.sock"), None)  # the userspace daemon's control socket
TS = [str(HOME / ".local/opt/tailscale/tailscale")] + ([f"--socket={SOCK}"] if SOCK else [])
FAILS_BEFORE_RESTART = 3
MIN_GAP_S = 600


def ts(*args, timeout=30):
    return subprocess.run(TS + list(args), capture_output=True, text=True, timeout=timeout)


def peers():
    """Tailnet IPs of the online peers that are cluster machines (tagged devices), from tailscale status."""
    try:
        st = json.loads(ts("status", "--json").stdout)
    except (ValueError, subprocess.TimeoutExpired):
        return []
    tags = lambda p: p.get("Tags") or []  # noqa: E731
    return [p["TailscaleIPs"][0] for p in (st.get("Peer") or {}).values()
            if p.get("Online") and tags(p) and p.get("TailscaleIPs")]


def any_answers(ips):
    for ip in ips:
        try:
            if "pong" in ts("ping", "-c", "1", "--timeout", "10s", ip, timeout=20).stdout:
                return True
        except subprocess.TimeoutExpired:
            pass
    return False


def main():
    fails, last_restart = 0, 0.0
    print("[tsheal] watching Tailscale reachability every 60 s", flush=True)
    while True:
        ips = peers()
        ok = not ips or any_answers(ips)  # nobody online: nothing to judge
        fails = 0 if ok else fails + 1
        if fails >= FAILS_BEFORE_RESTART and time.time() - last_restart > MIN_GAP_S:
            print(f"[tsheal] {time.strftime('%a %H:%M')} no cluster machine answered for {fails} min; "
                  "restarting tailscaled", flush=True)
            subprocess.run(["systemctl", "--user", "restart", "tailscaled.service"], timeout=60)
            last_restart, fails = time.time(), 0
        time.sleep(60)


if __name__ == "__main__":
    main()
