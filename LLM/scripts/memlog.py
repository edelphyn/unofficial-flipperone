#!/usr/bin/env python3
"""Every 30 s, append system RAM / swap / GPU (GTT, VRAM) use to logs/memlog.tsv and force it to disk,
so the minutes before a hard freeze can be read back after the reboot (out of memory or not?).
Keeps the last ~3 days (rotates to memlog.prev.tsv)."""
import glob
import os
import time
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "logs/memlog.tsv"


def meminfo():
    d = {}
    for ln in open("/proc/meminfo"):
        k, v = ln.split(":", 1)
        d[k] = int(v.split()[0]) / 2**20  # GiB
    return d


def gpu(name):
    tot = 0
    for p in glob.glob(f"/sys/class/drm/card*/device/{name}"):
        try:
            tot += int(Path(p).read_text()) / 2**30
        except (OSError, ValueError):
            pass
    return tot


def main():
    OUT.parent.mkdir(exist_ok=True)
    while True:
        if OUT.exists() and OUT.stat().st_size > 2_000_000:
            OUT.replace(OUT.with_name("memlog.prev.tsv"))
        new = not OUT.exists()
        m = meminfo()
        row = [time.strftime("%Y-%m-%d %H:%M:%S"), m["MemTotal"] - m["MemAvailable"], m["MemAvailable"],
               m["SwapTotal"] - m["SwapFree"], gpu("mem_info_gtt_used"), gpu("mem_info_vram_used")]
        with open(OUT, "a") as f:
            if new:
                f.write("time\tram_used_gib\tram_avail_gib\tswap_used_gib\tgpu_gtt_used_gib\tgpu_vram_used_gib\n")
            f.write("\t".join(row[:1] + [f"{x:.1f}" for x in row[1:]]) + "\n")
            f.flush()
            os.fsync(f.fileno())
        time.sleep(30)


if __name__ == "__main__":
    main()
