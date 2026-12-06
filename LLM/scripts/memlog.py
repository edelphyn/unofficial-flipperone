#!/usr/bin/env python3
"""Every 30 s, append system RAM / swap / GPU memory use to logs/memlog.tsv and force it to disk,
so the minutes before a hard freeze can be read back after the reboot (out of memory or not?).
Linux: GPU = amdgpu GTT / VRAM. macOS (no sudo needed): GPU memory in use and utilization from the GPU
driver's statistics (Apple silicon: unified memory), the kernel's memory-pressure level (1 normal, 2 warning,
4 critical) and the thermal CPU speed limit (100 = not throttled).
Keeps the last ~3 days (rotates to memlog.prev.tsv)."""
import glob
import os
import re
import subprocess
import sys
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


def sh(*cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=20).stdout
    except (OSError, subprocess.TimeoutExpired):
        return ""


def mac_row():
    """macOS: (ram_used, ram_avail, swap_used, gpu_mem, gpu_util_pct, pressure_level, cpu_speed_limit)."""
    import psutil
    vm, sw = psutil.virtual_memory(), psutil.swap_memory()
    stats = sh("ioreg", "-r", "-c", "AGXAccelerator", "-d", "1")
    num = lambda k: float((re.search(rf'"{k}"=(\d+)', stats) or [0, 0])[1])
    pressure = sh("sysctl", "-n", "kern.memorystatus_vm_pressure_level").strip() or "0"
    limit = re.search(r"CPU_Speed_Limit\s*=\s*(\d+)", sh("pmset", "-g", "therm"))
    return [(vm.total - vm.available) / 2**30, vm.available / 2**30, sw.used / 2**30,
            num("In use system memory") / 2**30, num("Device Utilization %"), float(pressure),
            float(limit[1]) if limit else 100.0]


def main():
    OUT.parent.mkdir(exist_ok=True)
    while True:
        if OUT.exists() and OUT.stat().st_size > 2_000_000:
            OUT.replace(OUT.with_name("memlog.prev.tsv"))
        new = not OUT.exists()
        if sys.platform == "darwin":
            row = [time.strftime("%Y-%m-%d %H:%M:%S")] + mac_row()
            header = ("time\tram_used_gib\tram_avail_gib\tswap_used_gib\tgpu_mem_used_gib\tgpu_util_pct"
                      "\tmem_pressure\tcpu_speed_limit_pct\n")
        else:
            m = meminfo()
            row = [time.strftime("%Y-%m-%d %H:%M:%S"), m["MemTotal"] - m["MemAvailable"], m["MemAvailable"],
                   m["SwapTotal"] - m["SwapFree"], gpu("mem_info_gtt_used"), gpu("mem_info_vram_used")]
            header = "time\tram_used_gib\tram_avail_gib\tswap_used_gib\tgpu_gtt_used_gib\tgpu_vram_used_gib\n"
        with open(OUT, "a") as f:
            if new:
                f.write(header)
            f.write("\t".join(row[:1] + [f"{x:.1f}" for x in row[1:]]) + "\n")
            f.flush()
            os.fsync(f.fileno())
        time.sleep(30)


if __name__ == "__main__":
    main()
