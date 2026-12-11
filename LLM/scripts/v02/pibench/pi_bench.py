#!/usr/bin/env python3
"""Runs ON the Raspberry Pi 4: Delphyn Nano (4 GB tier) benchmarks under Flipper One-like conditions.

Three conditions per model:
  idle     nothing else running beyond the Pi's own desktop session.
  flipper  the 4 GB Flipper One's load, as budgeted for the tier (the main numbers):
           - live packet capture and dissection (tshark on wlan0) of the normal traffic, the "router + tshark" case;
           - a memory ballast so that only the 4 GB tier's model budget (2.1 GB) + 0.25 GB kernel slack is
             available when the model starts (OS + services + RAG hold the rest on the Flipper).
  traffic  separate test (llama-bench only): flipper + a steady ~16 Mbit/s download through the Wi-Fi, which
           costs the Pi 4 real CPU time (network stack, Wi-Fi interrupts, tshark dissecting every packet).
           Kept apart so the network does not muddy the main numbers; it shows what heavy traffic costs.
Swap stays on (no root needed); every run records pages swapped in/out, and a model that swapped is flagged.
Needs no sudo: tshark captures as a member of the wireshark group (Debian's dumpcap setup); a preflight check
fails the job at once if capture does not work.

Per model and condition:
  1. llama-bench, 4 threads, pp512 / tg128, mmap (as the app runs it): the standard comparable numbers.
  2. The app's real request, served exactly as app/delphyn.py starts llama-server (8K context, one slot, CPU,
     mmap; Dory: 2 loops + NVIDIA's flags): system prompt + all 25 tools + a question, then a follow-up that
     reuses the cached prefix. Records prompt/generation speed, time to first token, peak RSS, lowest free RAM,
     temperature and throttling.
Results: ~/pibench/results/<board>.json, pi4.json for the Pi 4 4 GB (rewritten after every run); see board(). Ends with "done bench".
"""
import argparse
import json
import os
import signal
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

H = Path.home()
W = H / "pibench"
OUT = W / "results"


def board():
    """(tag, generation, nominal RAM GB). The same SD card moves between boards (Pi 4 4 GB, Pi 5 8 GB, Pi 5 16 GB):
    each board gets its own llama.cpp builds (a Pi 5 build won't run on a Pi 4) and its own results file.
    The Pi 4 4 GB keeps the original names (build/, pi4.json)."""
    model = Path("/proc/device-tree/model").read_text().strip("\0 \n")
    total = next(int(l.split()[1]) * 1024 for l in open("/proc/meminfo") if l.startswith("MemTotal:"))
    gb = next(n for n in (1, 2, 4, 8, 16, 32, 64) if total <= n * 2**30)
    if "RK3588" in model:  # e.g. the MNT Pocket Reform's RCORE RK3588 module: a Rockchip board, not a Pi
        return f"rk3588-{gb}gb", "rk3588", gb
    gen = 5 if "Pi 5" in model else 4
    return ("pi4" if gen == 4 and gb == 4 else f"pi{gen}-{gb}gb"), f"pi{gen}", gb


BOARD, GEN, BOARD_GB = board()
BUILD = "build" if GEN == "pi4" else f"build-{GEN}"
IS_PI = GEN.startswith("pi")
# RK3588: 4 big (A76) + 4 little (A55) cores. The 4 threads go on the big cores, like the RK3576's 4 A72s (cpus 4-7).
PIN = ["taskset", "-c", "4-7"] if GEN == "rk3588" else []
# Cool-down before each run. The passively cooled Pocket Reform idles at ~63 C and reached 89 C (throttled) in one
# llama-bench run, so off the Pi every prompt/generation repetition runs on its own, each after a cool-down (user
# 2026-12-11: longer cool-downs), and the wait may take up to 30 min.
COOL_C = 55 if IS_PI else 66
COOL_MAXWAIT = 600 if IS_PI else 1800
SPLIT_REPS = not IS_PI
WIFI = next((d.name for d in sorted(Path("/sys/class/net").iterdir()) if (d / "wireless").exists()), "wlan0")
MAIN = W / "llama.cpp" / BUILD / "bin"
DORY = W / "llama.cpp-dory" / BUILD / "bin"
TIER_GB = {"nano": 4, "micro": 8, "mini": 16}         # Flipper One RAM per tier
BUDGETS = {"nano": 2.1, "micro": 5.3, "mini": 13.0}   # model-process budget per tier
BUDGET_GB = 2.1     # 4 GB tier model-process budget
SLACK_GB = 0.25
MODELS = {  # id: file, engine, label
    "nano-pacific": ("Delphyn-Nano-Pacific-v0.1-Q4_K_M.gguf", "main", "Nano Pacific (LFM2.5-1.2B, Q4_K_M)"),
    "nano-atlantic": ("Delphyn-Nano-Atlantic-v0.1-Q4_K_M.gguf", "main", "Nano Atlantic (LFM3-1.7B, Q4_K_M)"),
    "nano-arctic": ("Delphyn-Nano-Arctic-v0.1-Q4_K_M.gguf", "main", "Nano Arctic (Gemma 4 E2B, Q4_K_M)"),
    "nano-antarctic": ("Delphyn-Nano-Antarctic-v0.1-Q3_K_M.gguf", "dory", "Nano Antarctic (Dory 1.0 4B, Q3_K_M, 2 loops)"),
}
MICRO = {  # 8 GB models; on the 4 GB Pi only the first two run (speed only: the 8 GB Flipper has more RAM)
    "micro-antarctic": ("Delphyn-Micro-Antarctic-v0.1-Q4_K_M.gguf", "dory", "Micro Antarctic (Dory 1.0 4B, Q4_K_M, 2 loops)"),
    "micro-arctic": ("Delphyn-Micro-Arctic-v0.1-Q4_0.gguf", "main", "Micro Arctic (Gemma 4 E4B, Q4_0)"),
    "micro-pacific": ("Delphyn-Micro-Pacific-v0.1-Q4_K_M.gguf", "main", "Micro Pacific (Granite 4.2 8B, Q4_K_M)"),
    "micro-atlantic": ("Delphyn-Micro-Atlantic-v0.1-Q8_0.gguf", "main", "Micro Atlantic, now Micro Indian's base (Gemma 4 E2B, Q8_0)"),
}
MICRO_ON_4GB = ["micro-antarctic", "micro-arctic"]
MINI = {  # 16 GB models with a CPU GGUF on the card
    "mini-antarctic": ("Delphyn-Mini-Antarctic-v0.1-IQ3_XXS.gguf", "main", "Mini Antarctic (Inkling 2 Mini, IQ3_XXS)"),
}
QUESTIONS = ["Which processes are listening on network ports right now, and is anything unusual?",
             "In two sentences: what is the difference between WPA2 and WPA3?"]
DORY_FLAGS = ["--override-kv", "dory.num_loops=int:2,dory.recurrent_kv_cache_mode=str:per_loop",
              "--flash-attn", "off", "--no-context-shift"]


def log(*a):
    print("[bench]", *a, flush=True)


def sh(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout.strip()


def meminfo(key="MemAvailable"):
    for l in open("/proc/meminfo"):
        if l.startswith(key + ":"):
            return int(l.split()[1]) * 1024
    return 0


def swapio():
    """Pages swapped in and out since boot (/proc/vmstat)."""
    v = dict(l.split() for l in open("/proc/vmstat"))
    return int(v.get("pswpin", 0)), int(v.get("pswpout", 0))


def preflight():
    """The load must be real: tshark has to capture on wlan0 without root (wireshark group)."""
    r = subprocess.run(["tshark", "-i", WIFI, "-a", "duration:3", "-q"], capture_output=True, text=True)
    if r.returncode != 0:
        log("FAILED preflight: tshark cannot capture on wlan0 as this user. On the Pi run: echo "
            "'wireshark-common wireshark-common/install-setuid boolean true' | sudo debconf-set-selections && "
            "sudo dpkg-reconfigure -f noninteractive wireshark-common && sudo usermod -aG wireshark $USER")
        log(r.stderr.strip()[-300:])
        raise SystemExit(1)
    log(f"preflight: tshark captures on {WIFI}")


def temp():
    if IS_PI:
        return float(sh("vcgencmd measure_temp").split("=")[1].rstrip("'C"))
    return max(int(z.read_text()) for z in Path("/sys/class/thermal").glob("thermal_zone*/temp")) / 1000


def throttled():
    """Pi: vcgencmd flags. Other boards: 0x8 (soft temperature limit) at 85 C and up, where RK3588 kernels cap the clock."""
    if IS_PI:
        return int(sh("vcgencmd get_throttled").split("=")[1], 16)
    return 0x8 if temp() >= 85 else 0


def sysinfo():
    return {"board": Path("/proc/device-tree/model").read_text().strip("\0 \n"),
            "arm_mhz": (int(sh("vcgencmd measure_clock arm").split("=")[1]) // 1_000_000 if IS_PI else
                        max(int(f.read_text()) for f in Path("/sys/devices/system/cpu").glob("cpu*/cpufreq/cpuinfo_max_freq")) // 1000),
            "arm_freq_config": sh("vcgencmd get_config arm_freq").split("=")[-1] if IS_PI else "",
            "governor": sh("cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"),
            "kernel": sh("uname -r"), "mem_total_gb": round(meminfo("MemTotal") / 1e9, 2),
            "os": sh(". /etc/os-release; echo $PRETTY_NAME"),
            "llama_cpp": sh(f"{MAIN}/llama-server --version 2>&1 | grep -m1 version"),
            "llama_cpp_dory": sh(f"{DORY}/llama-server --version 2>&1 | grep -m1 version")}


def membw():
    """sysbench memory bandwidth, 4 threads, 1 MiB blocks (read and write), MiB/s -> GB/s."""
    out = {}
    for op in ("read", "write"):
        r = sh(f"sysbench memory --threads=4 --memory-block-size=1M --memory-total-size=32G --memory-oper={op} run")
        for l in r.splitlines():
            if "MiB/sec" in l:
                out[op + "_gbs"] = round(float(l.split("(")[1].split()[0]) * 1048576 / 1e9, 2)
        log(f"memory bandwidth {op}: {out.get(op + '_gbs')} GB/s")
    return out


class Load:
    """The flipper condition: tshark + memory ballast; with traffic=True also a steady download."""

    def __init__(self):
        self.procs = []

    def start(self, traffic=False):
        self.procs.append(subprocess.Popen(["tshark", "-i", WIFI, "-n", "-q", "-z", "io,stat,30"],
                                           stdout=open(OUT / "tshark.log", "w"), stderr=subprocess.STDOUT,
                                           start_new_session=True))
        url = ("https://huggingface.co/espressocheese/delphyn-mini-antarctic/resolve/main/"
               "Delphyn-Mini-Antarctic-v0.1-IQ3_XXS.gguf")  # 11.7 GB: never finishes at 2 MB/s within a run
        if traffic:
            self.procs.append(subprocess.Popen(["bash", "-c", f"while true; do curl -sL --limit-rate 2M -o /dev/null '{url}'; sleep 1; done"],
                                               start_new_session=True))
        time.sleep(20)  # let tshark (and the stream) settle before sizing the ballast
        want = meminfo() - (BUDGET_GB + SLACK_GB) * 1e9
        if want > 64e6:
            code = (f"import time,sys\nb=bytearray({int(want)})\n"
                    "for i in range(0,len(b),4096): b[i]=1\nprint('ballast ready',flush=True)\ntime.sleep(10**9)")
            p = subprocess.Popen(["python3", "-c", code], stdout=subprocess.PIPE, text=True, start_new_session=True)
            p.stdout.readline()
            self.procs.append(p)
        self.ballast_gb = round(max(want, 0) / 1e9, 2)
        log(f"flipper load on: tshark on {WIFI}{', ~16 Mbit/s download' if traffic else ''}, ballast {self.ballast_gb} GB -> "
            f"{meminfo() / 1e9:.2f} GB available")
        return {"traffic_mbit": 16 if traffic else 0, "ballast_gb": self.ballast_gb, "available_gb_at_start": round(meminfo() / 1e9, 2)}

    def stop(self):
        for p in self.procs:
            try:
                os.killpg(p.pid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError):
                pass
        sh("pkill -u $(id -u) -x tshark; pkill -u $(id -u) -x dumpcap")
        self.procs = []
        self.procs = []


class Sampler(threading.Thread):
    """Lowest free RAM, highest temperature and any throttling while a run goes on."""

    def __init__(self):
        super().__init__(daemon=True)
        self.min_avail, self.max_temp, self.thr, self.go = 1e18, 0.0, 0, True
        self.swap0 = swapio()

    def run(self):
        while self.go:
            self.min_avail = min(self.min_avail, meminfo())
            self.max_temp = max(self.max_temp, temp())
            self.thr |= throttled() & 0xF  # current flags (under-voltage, freq capped, throttled, soft temp limit)
            time.sleep(0.5)

    def result(self):
        self.go = False
        sin, sout = (b - a for a, b in zip(self.swap0, swapio()))
        return {"min_available_gb": round(self.min_avail / 1e9, 2), "max_temp_c": self.max_temp,
                "throttle_flags": hex(self.thr), "swap_in_mb": round(sin * 4096 / 1e6, 1),
                "swap_out_mb": round(sout * 4096 / 1e6, 1), "swapped": sin + sout > 256}  # > 1 MB: real swapping


def bench(mid, path, engine, reps):
    binp = (DORY if engine == "dory" else MAIN) / "llama-bench"
    base = PIN + [str(binp), "-m", str(path), "-t", "4", "-o", "json"]
    runs = ([["-p", "512", "-n", "128", "-r", str(reps)]] if not SPLIT_REPS else
            [["-p", "512", "-n", "0", "-r", "1"]] * reps + [["-p", "0", "-n", "128", "-r", "1"]] * reps)
    log(f"{mid}: llama-bench pp512/tg128 x{reps}" + (", each repetition after a cool-down" if SPLIT_REPS else ""))
    s = Sampler(); s.start()
    speeds = {"pp512_tps": [], "tg128_tps": []}
    for i, extra in enumerate(runs):
        if SPLIT_REPS:
            cool(quiet=True)
        p = subprocess.run(base + extra, capture_output=True, text=True, timeout=7200)
        if p.returncode != 0:
            env = s.result()
            log(f"{mid}: llama-bench FAILED (exit code {p.returncode}): {p.stderr[-400:]}")
            return {"error": p.stderr[-400:], **env}
        for r in json.loads(p.stdout):
            if SPLIT_REPS:
                speeds["pp512_tps" if r["n_prompt"] else "tg128_tps"].append(r["avg_ts"])
            else:
                key = "pp512_tps" if r["n_prompt"] else "tg128_tps"
                speeds[key] = [r["avg_ts"]]
                speeds[key.replace("tps", "sd")] = r["stddev_ts"]
    env = s.result()
    out = {**env}
    for key in ("pp512_tps", "tg128_tps"):
        v = speeds[key]
        if v:
            mean = sum(v) / len(v)
            out[key] = round(mean, 2)
            sd = speeds.get(key.replace("tps", "sd"))
            out[key.replace("tps", "sd")] = round(sd if sd is not None else (sum((x - mean) ** 2 for x in v) / max(len(v) - 1, 1)) ** 0.5, 2)
    log(f"{mid}: pp512 {out.get('pp512_tps')} t/s, tg128 {out.get('tg128_tps')} t/s, "
        f"{env['max_temp_c']} C max, throttle {env['throttle_flags']}")
    return out


def post(port, body, timeout=3600):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t0 = time.time()
    r = json.load(urllib.request.urlopen(req, timeout=timeout))
    return r, time.time() - t0


class RssSplit(threading.Thread):
    """Peak working memory (RssAnon: KV cache, buffers; must stay resident) and peak mapped model file (RssFile:
    the kernel can drop these pages under pressure and re-read them from storage) of one process, every 0.5 s."""
    def __init__(self, pid):
        super().__init__(daemon=True)
        self.pid, self.anon, self.file, self.stop = pid, 0, 0, False

    def run(self):
        while not self.stop:
            try:
                for l in open(f"/proc/{self.pid}/status"):
                    if l.startswith("RssAnon:"):
                        self.anon = max(self.anon, int(l.split()[1]) * 1024)
                    elif l.startswith("RssFile:"):
                        self.file = max(self.file, int(l.split()[1]) * 1024)
            except OSError:
                return
            time.sleep(0.5)


def hwm(pid):
    for l in open(f"/proc/{pid}/status"):
        if l.startswith("VmHWM:"):
            return int(l.split()[1]) * 1024
    return 0


def serve(mid, path, engine, manifest, sampling):
    """The app's own request path (app/delphyn.py Engine.start + chat)."""
    port = 8181
    cmd = PIN + [str((DORY if engine == "dory" else MAIN) / "llama-server"), "-m", str(path), "--jinja", "-c", "8192",
           "--port", str(port), "--host", "127.0.0.1", "-np", "1", "--no-webui", "-ngl", "0", "-t", "4"]
    if engine == "dory":
        cmd += DORY_FLAGS
    log(f"{mid}: app request test (llama-server, 8K context, mmap)")
    s = Sampler(); s.start()
    t0 = time.time()
    p = subprocess.Popen(cmd, stdout=open(OUT / f"server-{mid}.log", "w"), stderr=subprocess.STDOUT)
    split = RssSplit(p.pid); split.start()
    out = {}
    try:
        while True:
            if p.poll() is not None:
                raise RuntimeError(f"server exited (code {p.returncode}) while loading: did not fit or failed")
            try:
                if json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5)).get("status") == "ok":
                    break
            except Exception:  # noqa: BLE001
                pass
            if time.time() - t0 > 900:
                raise RuntimeError("server not ready after 15 min")
            time.sleep(1)
        out["load_s"] = round(time.time() - t0, 1)
        convo = [{"role": "system", "content": manifest["system_prompt"]}]
        for i, q in enumerate(QUESTIONS):
            convo.append({"role": "user", "content": q})
            body = {"messages": convo, "tools": manifest["tools"], "max_tokens": 256, "stream": False, **sampling}
            if engine == "dory":
                body["chat_template_kwargs"] = {"enable_thinking": False}
            r, wall = post(port, body)
            tm = r.get("timings", {})
            k = "first" if i == 0 else "followup"
            out[k] = {"prompt_tokens": tm.get("prompt_n"), "cached_tokens": tm.get("cache_n"),
                      "prompt_tps": round(tm.get("prompt_per_second") or 0, 2),
                      "gen_tokens": tm.get("predicted_n"), "gen_tps": round(tm.get("predicted_per_second") or 0, 2),
                      "ttft_s": round((tm.get("prompt_ms") or 0) / 1000, 1), "wall_s": round(wall, 1)}
            log(f"{mid}: {k} request: {out[k]['prompt_tokens']} new prompt tokens "
                f"({out[k]['cached_tokens']} cached) at {out[k]['prompt_tps']} t/s -> first token after "
                f"{out[k]['ttft_s']} s; {out[k]['gen_tokens']} tokens at {out[k]['gen_tps']} t/s")
            msg = r["choices"][0]["message"]
            log(f"{mid}: answer: {(msg.get('content') or json.dumps(msg.get('tool_calls')))[:300]!r}")
            convo.append({"role": "assistant", "content": msg.get("content") or ""})
        out["peak_rss_gb"] = round(hwm(p.pid) / 1e9, 2)
        split.stop = True
        out["peak_anon_gb"], out["peak_file_gb"] = round(split.anon / 1e9, 2), round(split.file / 1e9, 2)
        out["page_kb"] = os.sysconf("SC_PAGE_SIZE") // 1024
        out["fits_budget"] = out["peak_rss_gb"] <= BUDGET_GB
    except Exception as ex:  # noqa: BLE001
        out["error"] = str(ex)[:400]
        log(f"{mid}: app request test FAILED: {out['error']}")
        out["oom_killed"] = "Out of memory" in sh("journalctl -k -n 50 --no-pager -q")
    finally:
        p.terminate()
        try:
            p.wait(30)
        except subprocess.TimeoutExpired:
            p.kill()
    out.update(s.result())
    log(f"{mid}: peak RSS {out.get('peak_rss_gb')} GB (budget {BUDGET_GB}), lowest free RAM "
        f"{out['min_available_gb']} GB, {out['max_temp_c']} C max, throttle {out['throttle_flags']}")
    return out


def cool(limit=None, maxwait=None, quiet=False):
    limit, maxwait = limit or COOL_C, maxwait or COOL_MAXWAIT
    t0 = time.time()
    t_start = temp()
    while temp() > limit and time.time() - t0 < maxwait:
        time.sleep(10)
    waited = time.time() - t0
    if not quiet or waited > 30:
        log(f"temperature {temp()} C, starting" + (f" (cooled from {t_start} C for {waited / 60:.1f} min)" if waited > 30 else ""))


def make_room(path, keep, spare_gb=2.0):
    """Delete GGUFs under ~/models that this run doesn't use until the next download fits (largest first)."""
    import pi_download
    need = pi_download.size_of(pi_download.REPO[path.name], path.name) + spare_gb * 1e9
    others = sorted((g for g in (H / "models").glob("*/*.gguf") if g not in keep), key=lambda g: -g.stat().st_size)
    import shutil
    while shutil.disk_usage(H).free < need and others:
        g = others.pop(0)
        log(f"card space: deleting {g.parent.name}/{g.name} ({g.stat().st_size / 1e9:.2f} GB; re-downloadable)")
        g.unlink()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--conditions", default="idle,flipper",
                    help="idle,flipper[,traffic]: the traffic test (a ~16 Mbit/s download) knocked the Pi 4 off Wi-Fi twice")
    ap.add_argument("--fetch", action="store_true",
                    help="download each missing model just before its runs, first deleting GGUFs this run doesn't use "
                         "when the card is short of space (the same card serves every board and can't hold every tier)")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--tier", choices=["nano", "micro", "mini"], default="nano",
                    help="a tier whose Flipper One has more RAM than this board runs idle only, no ballast, speed only "
                         "(e.g. micro on the 4 GB Pi 4: condition micro-idle)")
    ap.add_argument("--board", default="", help="expected board tag (pi4, pi5-8gb, pi5-16gb): stop at once if another is in")
    a = ap.parse_args()
    if a.board and a.board != BOARD:
        log(f"FAILED: this job is for the {a.board} board, but the card is in the {BOARD}")
        raise SystemExit(1)
    global BUDGET_GB
    table = {"nano": MODELS, "micro": MICRO, "mini": MINI}[a.tier]
    BUDGET_GB = BUDGETS[a.tier]  # the ballast leaves this much (+ slack) for the model
    if a.models == ",".join(MODELS):
        a.models = ",".join(MICRO_ON_4GB if a.tier == "micro" and BOARD_GB < 8 else table)
    if BOARD_GB < TIER_GB[a.tier]:  # fits_budget is informational then: the board has less RAM than the tier's Flipper
        a.conditions = "idle"
    log(f"board {BOARD} ({BOARD_GB} GB), tier {a.tier}, budget {BUDGET_GB} GB, builds in {BUILD}/")
    OUT.mkdir(parents=True, exist_ok=True)
    rf = OUT / f"{BOARD}.json"
    res = json.loads(rf.read_text()) if rf.exists() else {}
    manifest = json.loads((W / "manifest.json").read_text())
    samp = {m["id"]: m.get("sampling", {}) for m in manifest["models"]}
    res["system"] = sysinfo()
    log(json.dumps(res["system"]))
    res["memory_bandwidth"] = membw()
    preflight()
    log(f"swap stays on ({', '.join(l.split()[0] for l in open('/proc/swaps').read().splitlines()[1:]) or 'none'}); "
        "swapping is recorded per run")
    load = Load()
    mids = a.models.split(",")
    try:
        for mid in mids:  # model by model (each condition in turn), so --fetch keeps one tier's files at a time
            f, engine, label = table[mid]
            path = H / "models" / a.tier / f
            if not path.exists() and a.fetch:
                make_room(path, {H / "models" / a.tier / table[m][0] for m in mids})
                import pi_download
                pi_download.fetch(a.tier, pi_download.REPO[f], f)
            if not path.exists():
                log(f"{mid}: {path} missing, skipped")
                continue
            for cond in a.conditions.split(","):
                cinfo = load.start(traffic=cond == "traffic") if cond in ("flipper", "traffic") else {}
                key = cond if a.tier == "nano" else f"{a.tier}-{cond}"
                res.setdefault("runs", {}).setdefault(key, {"condition": cinfo})["condition"] = cinfo
                cool()
                r = {"label": label, "file": f, "size_gb": round(path.stat().st_size / 1e9, 2),
                     "bench": bench(mid, path, engine, a.reps)}
                if cond != "traffic":  # the traffic test only measures the speed cost of the network
                    cool()
                    r["app"] = serve(mid, path, engine, manifest, samp.get(mid, {}))
                res["runs"][key][mid] = r
                res["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
                rf.write_text(json.dumps(res, indent=1))
                load.stop()
    finally:
        load.stop()
    log(f"results in {rf}")
    print("done bench", flush=True)


if __name__ == "__main__":
    main()
