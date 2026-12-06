#!/usr/bin/env python3
"""Download a Hugging Face model repo with byte-level progress, an ETA and a stall watchdog.

Prints one line a minute, which the dashboard and the cluster scheduler read (scripts/eta.py):
  [download] 120.3/235.0 GB (51%) · 45 MB/s · ~43 min left
Progress is what is on disk (finished files + partial downloads). The Xet backend keeps data in memory
and writes it in bursts, so the rate is averaged over the last 10 minutes. If nothing arrives (no disk
growth and next to no network traffic) for --stall-min minutes, the download is restarted in-process;
finished files are kept.

  envs/train/bin/python scripts/fetch_model.py REPO --rev REV --dir models/NAME [--name LABEL]
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import psutil
from huggingface_hub import HfApi

WORKER = ("import sys; from huggingface_hub import snapshot_download as d; "
          "d(sys.argv[1], revision=sys.argv[2] or None, local_dir=sys.argv[3], max_workers=8)")


def on_disk(d):
    """Finished files plus partial downloads written in the last 15 minutes (older .incomplete files are
    leftovers of interrupted runs and are not counted)."""
    tot, now = 0, time.time()
    for root, _, files in os.walk(d):
        cache = ".cache" in Path(root).parts
        for f in files:
            if f.endswith(".lock") or (cache and not f.endswith(".incomplete")):
                continue
            try:
                st = os.stat(os.path.join(root, f))
            except OSError:
                continue
            if f.endswith(".incomplete") and now - st.st_mtime > 900:
                continue
            tot += st.st_size
    return tot


def fmt_left(s):
    if s is None:
        return "?"
    m = int(s // 60)
    return f"{m // 60} h {m % 60} min" if m >= 60 else f"{m} min"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("repo")
    ap.add_argument("--rev", default="")
    ap.add_argument("--dir", required=True)
    ap.add_argument("--name", default=None)
    ap.add_argument("--stall-min", type=float, default=10)
    a = ap.parse_args()
    name = a.name or Path(a.dir).name
    info = HfApi().model_info(a.repo, revision=a.rev or None, files_metadata=True)
    total = sum(s.size or 0 for s in info.siblings)
    print(f"[download] {a.repo} @ {info.sha[:12]}: {len(info.siblings)} files, {total / 1e9:.1f} GB", flush=True)
    attempt = 0
    while True:
        attempt += 1
        p = subprocess.Popen([sys.executable, "-c", WORKER, a.repo, a.rev, a.dir])
        hist = []  # (time, bytes on disk, network bytes received)
        last_change = time.time()
        while p.poll() is None:
            time.sleep(60)
            now, disk, net = time.time(), on_disk(a.dir), psutil.net_io_counters().bytes_recv
            if hist and (disk > hist[-1][1] or net - hist[-1][2] > 1e6 * 60):  # >1 MB/s counts as alive
                last_change = now
            hist = [h for h in hist if now - h[0] <= 600] + [(now, disk, net)]
            t0, d0, n0 = hist[0]
            # rate: network bytes over the window (disk grows in bursts with Xet), capped by what is left
            rate = (net - n0) / (now - t0) if now > t0 else 0
            left = max(0, total - disk)
            eta = left / rate if rate > 1e5 else None
            print(f"[download] {name}: {min(disk, total) / 1e9:.1f}/{total / 1e9:.1f} GB "
                  f"({100 * min(disk, total) / max(total, 1):.0f}%) · {rate / 1e6:.0f} MB/s · ~{fmt_left(eta)} left",
                  flush=True)
            if now - last_change > a.stall_min * 60:
                print(f"[download] {name}: nothing received for {a.stall_min:.0f} min; restarting the download "
                      f"(finished files are kept)", flush=True)
                p.kill()
                p.wait()
                break
        if p.returncode == 0:
            print(f"done download {name} ({total / 1e9:.1f} GB)", flush=True)
            return
        if attempt >= 20:
            print(f"FAILED download {name} after {attempt} attempts", flush=True)
            sys.exit(1)
        time.sleep(30)


if __name__ == "__main__":
    main()
