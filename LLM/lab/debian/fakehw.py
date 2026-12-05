#!/usr/bin/env python3
"""Make the lab containers look like a Flipper One (RK3576) instead of the training machine.

The lab runs on an amd64 host with 32 threads and 128 GB, and a container sees the host's /proc and
/sys. Generated conversations that read hardware (system monitors, FlipCTL apps, sysfs code) would
teach the model the wrong machine. This builds a Flipper-shaped tree under lab/run/fakehw and keeps
it live; lab containers bind-mount it over the real paths (see MOUNTS / podman_args()).

  cpu      4x Cortex-A53 (cpu0-3) + 4x Cortex-A72 (cpu4-7): /proc/cpuinfo, /sys/devices/system/cpu
           (online/possible/present, cpufreq policy0 + policy4), /proc/stat with 8 cpu lines whose
           counters advance from the host's real load (scaled), so busy % is plausible and changes
  memory   /proc/meminfo for the RAM tier (MEM_GB, default 8), usage following the host's ratio
  load     /proc/loadavg scaled to 8 cores, ~140-180 processes; /proc/uptime from a fake boot ~2 days ago
  thermal  package-thermal, bigcore0/1, littlecore, gpu, npu, ddr and the gauge's bq28z610-0 zone
           (names from flipctl-slint status.rs), temperatures drifting around real-looking values
  power    bq28z620-0 (type Battery, uevent + attributes) and bq257xx-charger (flipctl reads both)
  leds     flipper-one:rgb:eth0/eth1/status (multicolor class shape)

Values are written in place (truncate + write), so the bind-mounted inodes stay valid.

  python3 lab/debian/fakehw.py            # build once and keep updating (run in the background)
  python3 lab/debian/fakehw.py --once     # build/refresh once
  python3 lab/debian/fakehw.py --args     # print the podman arguments for a lab container
"""
import math
import os
import pathlib
import random
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[2] / "lab" / "run" / "fakehw"
MEM_GB = float(os.environ.get("FAKEHW_MEM_GB", "8"))
CORES = [("0xd03", "Cortex-A53", 2208000)] * 4 + [("0xd08", "Cortex-A72", 2304000)] * 4
ZONES = [("package-thermal", 44000), ("bigcore0-thermal", 46000), ("bigcore1-thermal", 45500),
         ("littlecore-thermal", 43000), ("gpu-thermal", 42000), ("npu-thermal", 41500),
         ("ddr-thermal", 40500), ("bq28z610-0", 31000)]
# host path in the container -> path under ROOT (files are bind-mounted one by one where the
# directory itself must stay real)
MOUNTS = {"/proc/cpuinfo": "proc/cpuinfo", "/proc/uptime": "proc/uptime", "/proc/stat": "proc/stat", "/proc/meminfo": "proc/meminfo",
          "/proc/loadavg": "proc/loadavg", "/sys/devices/system/cpu": "sys/devices/system/cpu",
          "/sys/class/thermal": "sys/class/thermal", "/sys/class/power_supply": "sys/class/power_supply",
          "/sys/class/leds": "sys/class/leds"}
# the host's own devices: hidden, not faked (a USB/PCI/input lister finds nothing attached)
MASKS = ["/sys/class/hwmon", "/sys/devices/virtual/thermal", "/sys/class/drm", "/sys/firmware/dmi",
         "/sys/devices/virtual/dmi", "/sys/class/dmi", "/sys/bus/usb/devices", "/sys/bus/pci/devices",
         "/sys/class/input", "/sys/class/sound", "/sys/class/bluetooth", "/sys/class/ieee80211",
         "/sys/class/nvme", "/proc/bus/input", "/proc/bus/pci", "/proc/asound"]


def put(rel, text):
    p = ROOT / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    data = text if text.endswith("\n") else text + "\n"
    if not p.exists() or p.read_text() != data:
        with open(p, "r+" if p.exists() else "w") as f:  # in place: keep the inode bind mounts hold
            f.seek(0)
            f.write(data)
            f.truncate()


def build_static():
    info = []
    for i, (part, _, _) in enumerate(CORES):
        info.append(f"processor\t: {i}\nBogoMIPS\t: 48.00\nFeatures\t: fp asimd evtstrm aes pmull sha1 sha2 "
                    f"crc32 cpuid\nCPU implementer\t: 0x41\nCPU architecture: 8\nCPU variant\t: "
                    f"{'0x0' if part == '0xd03' else '0x0'}\nCPU part\t: {part}\nCPU revision\t: "
                    f"{'4' if part == '0xd03' else '2'}\n")
    put("proc/cpuinfo", "\n".join(info))
    cpu = "sys/devices/system/cpu"
    for f in ("online", "possible", "present"):
        put(f"{cpu}/{f}", "0-7")
    put(f"{cpu}/offline", "")
    put(f"{cpu}/kernel_max", "7")
    for i, (_, _, maxf) in enumerate(CORES):
        policy = 0 if i < 4 else 4
        put(f"{cpu}/cpu{i}/online", "1")
        put(f"{cpu}/cpu{i}/topology/cluster_id", str(policy // 4))
        put(f"{cpu}/cpu{i}/topology/core_id", str(i % 4))
        put(f"{cpu}/cpu{i}/cpufreq/related_cpus", "0 1 2 3" if i < 4 else "4 5 6 7")
        put(f"{cpu}/cpu{i}/cpufreq/cpuinfo_max_freq", str(maxf))
    for policy, (_, _, maxf) in ((0, CORES[0]), (4, CORES[4])):
        d = f"{cpu}/cpufreq/policy{policy}"
        put(f"{d}/affected_cpus", "0 1 2 3" if policy == 0 else "4 5 6 7")
        put(f"{d}/related_cpus", "0 1 2 3" if policy == 0 else "4 5 6 7")
        put(f"{d}/cpuinfo_min_freq", "408000")
        put(f"{d}/cpuinfo_max_freq", str(maxf))
        put(f"{d}/scaling_min_freq", "408000")
        put(f"{d}/scaling_max_freq", str(maxf))
        put(f"{d}/scaling_governor", "schedutil")
        put(f"{d}/scaling_available_governors", "conservative ondemand userspace powersave performance schedutil")
        put(f"{d}/scaling_driver", "cpufreq-dt")
    for n, (name, _) in enumerate(ZONES):
        put(f"sys/class/thermal/thermal_zone{n}/type", name)
        put(f"sys/class/thermal/thermal_zone{n}/policy", "step_wise")
        put(f"sys/class/thermal/thermal_zone{n}/mode", "enabled")
    ps = "sys/class/power_supply"
    put(f"{ps}/bq28z620-0/type", "Battery")
    put(f"{ps}/bq28z620-0/technology", "Li-ion")
    put(f"{ps}/bq28z620-0/manufacturer", "Texas Instruments")
    put(f"{ps}/bq28z620-0/model_name", "bq28z620")
    put(f"{ps}/bq28z620-0/present", "1")
    put(f"{ps}/bq257xx-charger/type", "USB")
    put(f"{ps}/bq257xx-charger/manufacturer", "Texas Instruments")
    for led in ("eth0", "eth1", "status"):
        d = f"sys/class/leds/flipper-one:rgb:{led}"
        put(f"{d}/max_brightness", "255")
        put(f"{d}/multi_index", "red green blue")
        put(f"{d}/trigger", "[none] timer heartbeat netdev default-on")
        if not (ROOT / d / "brightness").exists():
            put(f"{d}/brightness", "0")
            put(f"{d}/multi_intensity", "0 0 0")


_prev = {}
_fake = [0] * (8 * 10)  # 8 cpus x 10 jiffy counters
_boot = time.time() - 86400 * 2.3


def update(t):
    # /proc/stat: advance 8 fake CPUs from the host's real per-cpu busy fraction (first 8 host cpus)
    host = [l.split() for l in open("/proc/stat") if l.startswith("cpu") and l[3].isdigit()]
    for i in range(8):
        cur = [int(x) for x in host[i][1:11]]
        prev = _prev.get(i, cur)
        _prev[i] = cur
        d = [c - p for c, p in zip(cur, prev)]
        tot = sum(d)
        busy = (tot - d[3] - d[4]) / tot if tot else 0.1
        ticks = 100  # 1 s of USER_HZ ticks per update
        b = int(ticks * min(1.0, busy * 0.8 + random.uniform(0, 0.03)))
        _fake[i * 10 + 0] += int(b * 0.7)
        _fake[i * 10 + 2] += b - int(b * 0.7)
        _fake[i * 10 + 3] += ticks - b
        _fake[i * 10 + 6] += random.randint(0, 1)
    rows = [_fake[i * 10:(i + 1) * 10] for i in range(8)]
    total = [sum(r[k] for r in rows) for k in range(10)]
    host_rest = [l for l in open("/proc/stat") if not l.startswith("cpu")]
    ctxt = {"ctxt", "btime", "processes", "procs_running", "procs_blocked"}
    rest = []
    for l in host_rest:
        k = l.split()[0]
        if k == "btime":
            rest.append(f"btime {int(_boot)}\n")
        elif k == "processes":
            rest.append(f"processes {int(40000 + (t - _boot) * 0.4)}\n")
        elif k == "procs_running":
            rest.append(f"procs_running {random.randint(1, 3)}\n")
        elif k in ctxt:
            rest.append(l)
        elif k in ("intr", "softirq"):
            rest.append(" ".join(l.split()[:2]) + "\n")
    put("proc/stat", "cpu  " + " ".join(map(str, total)) + "\n" +
        "".join(f"cpu{i} " + " ".join(map(str, r)) + "\n" for i, r in enumerate(rows)) + "".join(rest))

    up = t - _boot
    put("proc/uptime", f"{up:.2f} {up * 8 * 0.86 + sum(r[3] for r in rows) / 100:.2f}")

    # loadavg / meminfo, scaled from the host
    la = open("/proc/loadavg").read().split()
    ncpu = os.cpu_count() or 8
    procs = random.randint(140, 180)
    sc = lambda v: f"{float(v) * 8 / ncpu * 0.8:.2f}"  # noqa: E731
    put("proc/loadavg", f"{sc(la[0])} {sc(la[1])} {sc(la[2])} {random.randint(1, 3)}/{procs} {la[4]}")
    hm = {l.split(":")[0]: int(l.split()[1]) for l in open("/proc/meminfo") if l.split()[1].isdigit()}
    used = 1 - hm["MemAvailable"] / hm["MemTotal"]
    total_kb = int(MEM_GB * 1024 * 1024 * 0.955)  # minus firmware/CMA reservations
    used = min(0.85, 0.18 + used * 0.5)
    avail = int(total_kb * (1 - used))
    free = int(avail * 0.55)
    cached = int(avail * 0.38)
    put("proc/meminfo", "\n".join(f"{k + ':':<16}{v:>8} kB" for k, v in [
        ("MemTotal", total_kb), ("MemFree", free), ("MemAvailable", avail), ("Buffers", int(avail * 0.02)),
        ("Cached", cached), ("SwapCached", 0), ("Active", int(total_kb * used * 0.6)),
        ("Inactive", int(cached * 0.7)), ("Shmem", 18432), ("SwapTotal", 0), ("SwapFree", 0),
        ("Dirty", random.randint(0, 400)), ("AnonPages", int(total_kb * used * 0.5)),
        ("Mapped", 98304), ("Slab", 65536), ("KernelStack", 6144), ("PageTables", 9216),
        ("CommitLimit", total_kb // 2), ("Committed_AS", int(total_kb * used * 1.3)),
        ("VmallocTotal", 133141626880), ("CmaTotal", 65536), ("CmaFree", 61440)]))

    # thermal + battery drift
    load = float(la[0]) / ncpu
    for n, (name, base) in enumerate(ZONES):
        temp = base + (0 if name.startswith("bq") else load * 9000) + 600 * math.sin(t / 97 + n) \
            + random.randint(-150, 150)
        put(f"sys/class/thermal/thermal_zone{n}/temp", str(int(temp) // 50 * 50))
    cap = 87 - int(((t - _boot) / 600) % 60)
    status = "Discharging"
    power = -int(2100000 + load * 2500000 + random.randint(-80000, 80000))
    volt = 3500000 + cap * 7000
    ps = "sys/class/power_supply/bq28z620-0"
    vals = {"status": status, "capacity": cap, "voltage_now": volt, "current_now": int(power / volt * 1e6),
            "power_avg": power, "temp": 300 + random.randint(0, 20), "capacity_level": "Normal",
            "charge_full": 4800000, "charge_full_design": 5000000, "cycle_count": 37, "health": "Good"}
    for k, v in vals.items():
        put(f"{ps}/{k}", str(v))
    put(f"{ps}/uevent", "POWER_SUPPLY_NAME=bq28z620-0\nPOWER_SUPPLY_TYPE=Battery\n" +
        "".join(f"POWER_SUPPLY_{k.upper()}={v}\n" for k, v in vals.items()))
    ch = "sys/class/power_supply/bq257xx-charger"
    put(f"{ch}/online", "0")
    put(f"{ch}/status", "Discharging")
    put(f"{ch}/voltage_now", str(volt))
    put(f"{ch}/current_now", str(vals["current_now"]))
    put(f"{ch}/uevent", "POWER_SUPPLY_NAME=bq257xx-charger\nPOWER_SUPPLY_TYPE=USB\nPOWER_SUPPLY_ONLINE=0\n")


def podman_args():
    args = []
    for dst, rel in MOUNTS.items():
        args += ["-v", f"{ROOT / rel}:{dst}:ro"]
    args += ["--security-opt", "mask=" + ":".join(MASKS)]
    return args


if __name__ == "__main__":
    if "--args" in sys.argv:
        print(" ".join(podman_args()))
        sys.exit()
    build_static()
    update(time.time())
    if "--once" in sys.argv:
        sys.exit()
    while True:
        time.sleep(1)
        update(time.time())
