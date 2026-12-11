#!/usr/bin/env python3
"""Local dashboard for every long-running Flipper One LLM job: http://127.0.0.1:8099

Shows jobctl jobs, machine load (GPU/CPU/RAM/disk/temps), the teacher server's slots,
data-generation progress (accepted/rejected, per-category quotas, tool usage, rate, ETA),
the quantization search, training status files, the lab containers and recent log lines.
Server-rendered, refreshes every 30 s in place (scroll position kept), reads only local files and localhost endpoints.

  envs/train/bin/python scripts/dashboard.py            # serve on 127.0.0.1:8099
  envs/train/bin/python scripts/dashboard.py --once     # print a text summary
"""
import importlib.util as _ilu
import argparse
import collections
import glob
import html
import json
import os
import re
import shutil
import subprocess
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))

ROOT = Path(__file__).resolve().parent.parent
_spec = _ilu.spec_from_file_location("eta", ROOT / "scripts/eta.py")
ETA = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(ETA)
JOBLOGS = ROOT / "logs/jobs"
DRM = Path("/sys/class/drm/card0/device")


def fmt_dur(hours):
    """0.2 -> '12 min', 1.38 -> '1 h 23 min', 30.5 -> '1 d 6 h 30 min'."""
    if hours is None:
        return "—"
    m = max(0, int(round(hours * 60)))
    if m < 1:
        return "under a minute"
    d, rem = divmod(m, 24 * 60)
    h, mins = divmod(rem, 60)
    parts = ([f"{d} d"] if d else []) + ([f"{h} h"] if h else []) + ([f"{mins} min"] if mins and d < 2 else [])
    return " ".join(parts)


def fmt_finish(hours):
    """Expected wall-clock finish, e.g. 'done ~21:57' or 'done ~Tue 09:10'."""
    if hours is None:
        return ""
    t = time.time() + hours * 3600
    same_day = time.strftime("%Y%m%d", time.localtime(t)) == time.strftime("%Y%m%d")
    return "done ~" + time.strftime("%H:%M" if same_day else "%a %H:%M", time.localtime(t))


def fmt_eta(hours):
    return f"{fmt_dur(hours)} left, {fmt_finish(hours)}" if hours is not None else "—"


def sh(*cmd, timeout=10):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout).stdout
    except Exception:  # noqa: BLE001
        return ""


def safe(fn):
    def wrap(*a, **k):
        try:
            return fn(*a, **k)
        except Exception as e:  # noqa: BLE001 - one broken panel must not break the page
            return {"error": f"{type(e).__name__}: {e}"}
    return wrap


JOB_INFO = {  # one sentence per job, shown on the dashboard
    # running and queued
    "teacher": ("Serves Inkling 2 Mini (Q8_K_XL) on the GPU at :8090 (3 slots x 48K) for every data-generation job.",
                ["logs/jobs/teacher.log"]),
    "genfull": ("Generates the main round of 3,000 tool-use training conversations: real lab tools, simulated "
                "hardware, every sample checked and deduplicated against all earlier rounds.", ["data/gen/genfull.jsonl"]),
    "teachvar": ("Rewrites 1,300 generated conversations in teach style (explains each command and how to read the "
                 "output) with tool calls and results left byte-identical.", ["data/teach/teach.jsonl"]),
    "qashort": ("Condenses 800 long Q&A answers into short result-mode answers, rejecting any that add a fact "
                "the original doesn't contain.", ["data/teach/qa_short.jsonl"]),
    "hamexplain": ("Writes tutor-style explanations for the 1,389 ham radio exam questions without diagrams, each "
                   "checked against the official answer key and the cited FCC rule.", ["data/teach/ham_explain.jsonl"]),
    "codegen": ("Writes v0.2 coding conversations, each built and run for real in the Debian coding lab "
                "(made to look like a Flipper One): C/C++, Python, Rust, JavaScript, Go, Bash, web pages, ROS 2 "
                "and every FlipCTL component (panel apps, D-Bus, sysfs, GPIO, MCU protobuf, .deb packaging). "
                "Teacher: Laguna S 2.1. Starts after phishgen.", ["logs/jobs/codegen.log"]),
    "phishgen": ("Writes phishing-check samples: real phishing emails, links and pages plus written legitimate "
                 "ones and harmless test attachments, each answer checked against the known verdict.",
                 ["data/gen_phish/phish.jsonl"]),
    "release-ultra": ("Delphyn Ultra Atlantic (Laguna S 2.1, 118B MoE) for 80 GB machines, on the Mac with MLX. STRICT "
                      "2-hour training cap. Starts only when the Mac Studio has nothing left to do for the 12 Flipper One "
                      "models; then trains, merges, quantizes for 80 GB, evaluates against the base model and uploads.",
                      ["runs/ultra-sft", "runs/eval"]),
    "release-ultra-pacific": ("Delphyn Ultra Pacific (gpt-oss-120b, 117B MoE, MXFP4 experts) for 80 GB machines, on the Mac "
                              "with MLX. STRICT 2-hour training cap. After Ultra Atlantic; same steps.",
                              ["runs/ultra_pacific-sft", "runs/eval"]),
    "release-ultra-indian": ("Delphyn Ultra Indian (Mistral Small 4, 119B MoE) for 80 GB machines, on the Mac with MLX. "
                             "STRICT 2-hour training cap. After Ultra Pacific; same steps.",
                             ["runs/ultra_indian-sft", "runs/eval"]),
    "release": ("v0.1 release: trains every Delphyn fine-tune one at a time (Gemma 4 E2B, LFM2.5, Granite 4.1 3B, "
                "LFM3, Gemma 4 E4B, Dory, Gemma 4 26B A4B, Inkling 2 Mini), exports GGUF + RKLLM, writes the cards "
                "and uploads to Hugging Face. Step markers in runs/release/, step logs in logs/release/.",
                ["logs/jobs/release.log"]),
    "dashboard": ("Serves this dashboard at http://127.0.0.1:8099 (no wake lock).", []),
    "backup": ("Every hour, backs up the generated data and project code to the private Hugging Face dataset "
               "repo (no wake lock).", ["logs/jobs/backup.log"]),
    "kbdaily": ("Daily at 04:30, pulls every knowledge-base source from upstream and rebuilds the RAG database.",
                ["logs/jobs/kbdaily.log"]),
    "kbwatch": ("Hourly, rebuilds the RAG database if any of its sources on disk changed (silent otherwise).",
                ["logs/jobs/kbwatch.log"]),
    "codepush": ("Hourly, publishes the code and docs site to Hugging Face if they changed, after a scan for "
                 "personal identifiers, secrets and local paths (refuses on any hit).", ["logs/jobs/codepush.log"]),
    "codepush.timer": ("Triggers codepush every hour.", []),
    "kbdaily.timer": ("Triggers kbdaily every day at 04:30.", []),
    "kbwatch.timer": ("Triggers kbwatch every hour.", []),
    "rejectreport": ("Every 30 min, rebuilds the rejection report (reasons and categories) shown on each "
                     "generation run's page.", ["data/gen/reports"]),
    # finished
    "val150": ("Generated the 150-conversation held-out eval set, which is never trained on.", ["data/gen/val150.jsonl"]),
    "valfix": ("Regenerated eval-style samples for the categories that failed the first validation pass.",
               ["data/gen/valfix.jsonl"]),
    "quantsearch": ("Compared custom Inkling quantizations against Unsloth's by KL divergence (Unsloth's "
                    "UD-IQ3_XXS won and was released).", ["runs/quant"]),
    "chain": ("After the quant search, tried an RKLLM export of Gemma 4 E2B without embedding tables for the "
              "8 GB NPU (crashed in the toolkit), then restarted the teacher and generator.", []),
    "rkllm-noemb": ("Second attempt at the RKLLM export of E2B without embedding tables (same toolkit crash).",
                    ["runs/rkllm-noemb"]),
    "compare8gb": ("Measured base Gemma 4 E2B Q8_0 vs E4B Q4_K_M on the CPU for the 8 GB tier: peak RAM, "
                   "the command benchmark and the tool eval.", ["runs/eval/8gb-e2b-q8", "runs/eval/8gb-e4b-q4"]),
    "npu8eval": ("Base-model evals on the CPU for the 8 GB lineup (Granite, E4B QAT, now also Gemma 4 "
                 "26B); paused for the generator, reruns during training.", ["runs/eval"]),
    "benchteacher": ("Speed-tested teacher setups (container vs host driver, 8 vs 4 slots, speculative "
                     "decoding) on real generator requests.", ["logs/bench_teacher.jsonl"]),
    "lagunatrial": ("Trial of Laguna S 2.1: speed, validating 100 Inkling samples, and an A/B as teacher "
                    "(kept Inkling as teacher, Laguna as validator).", ["runs/validate"]),
    "dllaguna": ("Downloaded Laguna S 2.1 (UD-IQ4_XS, 57.6 GB) for validation and judging.", ["models/laguna-s-2.1-gguf"]),
    "dlbases": ("Downloaded the base weights for Granite 4.1 3B and the other new lineup models.", ["models"]),
    "dlgemma26": ("Downloaded Gemma 4 26B A4B UD-IQ3_XXS (11.4 GB) for the 16 GB RAM test and base eval.",
                  ["models/gemma-4-26B-A4B-it-gguf"]),
    "dlgemma26bf16": ("Downloaded the full-precision Gemma 4 26B A4B weights (51.6 GB) for fine-tuning.",
                      ["models/gemma-4-26B-A4B-it"]),
    "granitellama": ("Folded Granite 4.1 3B's scaling multipliers into its weights so it converts as Llama for "
                     "the NPU (98.3% top-1 agreement).", ["models/granite-4.1-3b-llama"]),
    "upload-inkling": ("Uploaded the v0.1 Inkling 2 Mini GGUF, license and card to Hugging Face after a "
                       "checksum check.", []),
    "kbupdate": ("Refreshes the on-device knowledge base from upstream (tldr, Flipper One docs, Flipper Zero "
                 "firmware, Flipper repos, recent NVD CVEs), rebuilt on a copy and swapped in.",
                 ["data/knowledge/knowledge.db"]),
    "backup.timer": ("Triggers the backup job every hour.", []),
    "selftest": ("Tested that jobctl stops a training job gracefully (checkpoint saved on SIGTERM).", []),
    "lidtest": ("Tested that jobs keep the machine awake with the lid closed.", []),
}
# Jobs that must not appear in the published code (private projects) are described in a local
# file outside the repository: {"job": ["description", ["log paths"]]}.
_PRIVATE_JOBS = Path.home() / ".config/flipper-dashboard/private_jobs.json"
if _PRIVATE_JOBS.exists():
    JOB_INFO.update({k: (v[0], v[1]) for k, v in json.loads(_PRIVATE_JOBS.read_text()).items()})
GEN_DESC = ("Generates tool-use training conversations (real lab tools, simulated hardware, every call "
            "schema-validated) into data/gen/{name}.jsonl.")
_CPU = {}


def unit_props(unit):
    keys = "ActiveState,SubState,MainPID,ActiveEnterTimestamp,NRestarts,ControlGroup,ExecStart"
    out = {}
    for l in sh("systemctl", "--user", "show", unit, "-p", keys).splitlines():
        if "=" in l:
            k, v = l.split("=", 1)
            out[k] = v
    return out


def cgroup_stats(cg):
    base = Path("/sys/fs/cgroup" + cg)
    try:
        mem = int((base / "memory.current").read_text()) / 2**30
        usage = int(next(l.split()[1] for l in (base / "cpu.stat").read_text().splitlines()
                         if l.startswith("usage_usec")))
        procs = len((base / "cgroup.procs").read_text().split())
    except (OSError, StopIteration, ValueError):
        return None, None, 0
    now = time.time()
    prev = _CPU.get(cg)
    _CPU[cg] = (now, usage)
    cpu = (usage - prev[1]) / 1e6 / (now - prev[0]) * 100 if prev and now > prev[0] else None
    return mem, cpu, procs


def command_of(exec_start):
    m = re.search(r"argv\[\]=(.*?) ;", exec_start)
    argv = m.group(1) if m else exec_start
    argv = re.sub(r"^.*?kde-inhibit --power --screenSaver ", "", argv)  # drop the wake-lock wrappers
    return argv.strip()


def job_progress(name, log):
    """(phase, short progress text, detail dict) for a job, by job type."""
    if name in HIDDEN_JOBS:  # infrastructure: its log quotes other jobs' progress bars (the scheduler's "last:" lines)
        return "running", "", {}
    gen = ROOT / f"data/gen/{name}.jsonl"
    if gen.exists():
        g = generation(name)
        if "error" in g:
            return "running", "", g
        eta = f" · {fmt_eta(g['eta_h'])}" if g.get("eta_h") is not None else ""
        return "generating", f"{g['accepted']}/{g['target']} accepted, {g['rejected']} rejected{eta}", g
    if name == "teacher":
        t = teacher()
        if "error" in t:
            return "down", "", t
        tps = f" · {t['gen_tps_per_slot']:.1f} tok/s/slot" if t.get("gen_tps_per_slot") else ""
        return "serving", f"{t['busy']}/{t['slots']} slots busy{tps}", t
    if name == "quantsearch":
        q = quant()
        done = len(q.get("results", {}))
        cur = q.get("current") or ""
        return q.get("phase", "?"), f"{done}/5 candidates scored{(' · now ' + cur) if cur else ''}", q
    if name == "benchteacher":
        script = (ROOT / "scripts/bench_teacher_configs.sh").read_text()
        configs = re.findall(r"^run (\S+)", script, re.M)
        srv = sorted((ROOT / "logs").glob("bench_srv_*.log"), key=lambda p: p.stat().st_mtime)
        started = sh("systemctl", "--user", "show", "flipper-benchteacher", "-p", "ActiveEnterTimestamp", "--value").strip()
        t0 = int(sh("date", "-d", started, "+%s").strip() or 0) if started else 0
        res = [json.loads(l) for l in (ROOT / "logs/bench_teacher.jsonl").read_text().splitlines()] \
            if (ROOT / "logs/bench_teacher.jsonl").exists() else []
        res = [r for r in res if r.get("label") in configs][-len(configs):]
        current = next((p.stem.removeprefix("bench_srv_") for p in reversed(srv) if p.stat().st_mtime >= t0), None)
        done = {r["label"] for r in res}
        return ("benchmarking", f"{len(done)}/{len(configs)} configs done" + (f" · now {current}" if current and current not in done else ""),
                {"configs": configs, "results": res, "current": current})
    if name == "compare8gb":
        stages = re.findall(r"^== (\S+): (\w+)", log, re.M)
        if stages:
            m, st = stages[-1]
            return st, f"{m}: {st}", {"stages": stages}
        return "starting", "", {}
    if name == "rkllm-noemb":
        steps = [("export", r"export ret"), ("optimizing", r"Optimizing model:\s+\d+%\|[^|]*\|\s*(\d+/\d+)"),
                 ("building", r"Building model"), ("loading", r"load ret|rkllm-toolkit version")]
        if "OUTPUT" in log:
            out = re.findall(r"OUTPUT (\S+) ([\d.]+ GB)", log)
            return "done", f"file {out[-1][1]}" if out else "done", {}
        for phase, pat in steps:
            ms = re.findall(pat, log)
            if ms:
                return phase, (ms[-1] if isinstance(ms[-1], str) and "/" in ms[-1] else ""), {}
        return "starting", "", {}
    if name.startswith("release-ultra"):  # a Delphyn Ultra model on the Mac (ultra_spec.py): STRICT 2-hour training cap
        key = {"release-ultra": "ultra"}.get(name, name.replace("release-ultra-", "ultra_"))
        st = ROOT / f"runs/{key}-sft/status.json"
        if st.exists() and "[ultra-train]" in log[-3000:]:
            d = json.loads(st.read_text())
            return (d["phase"], f"step {d['step']}/{d['max_steps'] or '?'} · loss {fmt_num(d['loss']) if d.get('loss') else '—'}"
                    f" · {d.get('minutes_used', 0):.0f}/{d.get('minutes_cap', 120):.0f} min of training (strict cap)", d)
        stage = re.findall(rf"\[{key}\] (.+)", log)
        steps = re.findall(rf"\[{key}-(\w+)\]", log[-3000:]) or re.findall(r"\[ultra-(\w+)\]", log[-3000:])
        if stage and stage[-1].startswith("waiting for v0.1"):
            return "waiting for v0.1", stage[-1].removeprefix("waiting for v0.1: ")[:120], {}
        return (steps[-1] if steps else "starting"), (stage[-1][:120] if stage else ""), {}
    run = (name[6:] + "-sft" if name.startswith("train-") else
           name[8:] + "-sft" if name.startswith("release-") else name)
    st = ROOT / f"runs/{run}/status.json"
    if st.exists() and (not name.startswith("release-") or "-train]" in log[-3000:]):
        d = json.loads(st.read_text())
        eta = train_eta(ROOT / f"runs/{run}", d, log)
        if eta is not None:
            d["eta_h"] = eta
        return (d["phase"], f"step {d['step']}/{d['max_steps']} · loss {fmt_num(d['loss']) if d.get('loss') else '—'}"
                + (f" · {fmt_eta(eta)}" if eta is not None else ""), d)
    dl = ETA.last_download(log)  # scripts/fetch_model.py downloads: bytes, speed, time left
    if dl:
        return ("downloading", f"{dl['done_gb']:.1f}/{dl['total_gb']:.1f} GB ({dl['pct']}%) · {dl['mb_s']:.0f} MB/s"
                + (f" · {fmt_eta(dl['left_h'])}" if dl["left_h"] is not None else ""), {"download": dl})
    bar = ETA.last_bar(log)  # any other job with a progress bar: conversion stages
    if bar:
        what = " ".join(x for x in (bar["tag"], bar["label"]) if x)
        left = (f" · stage {fmt_eta(bar['left_h'])}" if bar["left_h"] is not None and not bar["label"].startswith("Fetching")
                else "")
        return "running", f"{what}: {bar['n']}/{bar['total']}{left}", {"bar": bar}
    return "running", "", {}


def train_eta(run_dir, status, log=""):
    """Hours left (scripts/eta.py, the same estimate the cluster scheduler uses)."""
    return ETA.training(run_dir, log).get("hours_left")


NOISE = re.compile(r"slot (print_timing|update_slots|launch_slot|release)|srv\s+log_server|^\s*$")


def last_line(log):
    lines = [l for l in log.splitlines()[-200:] if not NOISE.search(l)]
    return lines[-1][:160] if lines else ""


def finished_record(name):
    """Synthesized record for a job whose systemd unit is gone (units are --collect)."""
    logf = JOBLOGS / f"{name}.log"
    log = logf.read_text(errors="replace")[-400_000:]
    j = sh("journalctl", "--user", "-u", f"flipper-{name}", "-o", "cat", "--no-pager", "-n", "300")
    # systemd names the unit in some lines and uses its description ("[systemd-run] ...") in others
    mine = [l for l in j.splitlines() if f"flipper-{name}.service" in l or
            l.startswith(("Started ", "Stopping ", "Stopped ", "Failed "))]
    tail = mine[-6:]
    dur = re.findall(r"over (.+?) wall clock time", "\n".join(mine))
    last_run = mine[max((i for i, l in enumerate(mine) if l.startswith("Started")), default=0):]
    failed = any("Failed with result" in l for l in last_run)
    stopped = any(l.startswith("Stopping ") for l in last_run)  # jobctl stop / systemctl stop
    outcome = "failed" if failed else "stopped" if stopped else "completed"
    desc = JOB_INFO.get(name, (GEN_DESC.format(name=name) if (ROOT / f"data/gen/{name}.jsonl").exists() else "", []))
    phase, prog, detail = job_progress(name, log)
    return {"job": name, "state": "finished", "sub": outcome, "outcome": outcome, "paused": False,
            "since": "", "ended": time.strftime("%m-%d %H:%M", time.localtime(logf.stat().st_mtime)),
            "ended_ts": logf.stat().st_mtime, "duration": dur[-1].split(" CPU")[0] if dur else "—",
            "restarts": "—", "wake_lock": False, "runtime_h": None, "mem_gb": None, "cpu_pct": None,
            "procs": 0, "phase": outcome, "progress": prog or last_line(log), "detail": detail,
            "command": "", "description": desc[0], "outputs": desc[1], "deps": [], "level": 0,
            "last": last_line(log)}


@safe
def finished_jobs(active):
    out = []
    for f in sorted(JOBLOGS.glob("*.log"), key=lambda x: -x.stat().st_mtime):
        if f.stem in active or f.stem == "dashboard":
            continue
        try:
            out.append(finished_record(f.stem))
        except Exception:  # noqa: BLE001
            continue
        if len(out) >= 15:
            break
    return out


def mac_jobs():
    """jobs() on macOS: launchd agents made by jobctl_mac.sh (~/Library/LaunchAgents/flipper-*.plist)."""
    rows = []
    dom = f"gui/{os.getuid()}"
    for pl in sorted(Path.home().glob("Library/LaunchAgents/flipper-*.plist")):
        name = pl.stem.removeprefix("flipper-")
        info = dict(re.findall(r"^\t([a-z ]+) = (.*)$", sh("launchctl", "print", f"{dom}/flipper-{name}"), re.M))
        state = {"running": "active"}.get(info.get("state", ""), "inactive")
        logf = JOBLOGS / f"{name}.log"
        log = logf.read_text(errors="replace")[-400_000:] if logf.exists() else ""
        cmdf, startf = JOBLOGS / f"{name}.cmd", JOBLOGS / f"{name}.started"
        cmd = cmdf.read_text().strip() if cmdf.exists() else ""
        since = startf.read_text().strip() if startf.exists() else ""
        pid = info.get("pid", "")
        mem = None
        if pid.isdigit():  # resident memory of the job's whole process tree
            tree, todo = {pid}, [pid]
            while todo:
                kids = sh("pgrep", "-P", todo.pop()).split()
                todo += [k for k in kids if k not in tree]
                tree |= set(kids)
            mem = sum(int(x) for x in sh("ps", "-o", "rss=", "-p", ",".join(tree)).split() if x.isdigit()) / 2**20
        phase, prog, detail = job_progress(name, log)
        t0 = startf.stat().st_mtime if startf.exists() else None
        desc = JOB_INFO.get(name, ("", []))
        rows.append({"job": name, "state": state, "sub": info.get("state", ""), "paused": False,
                     "since": since[4:20], "restarts": info.get("runs"), "wake_lock": state == "active",
                     "runtime_h": (time.time() - t0) / 3600 if t0 and state == "active" else None,
                     "mem_gb": mem, "cpu_pct": None, "procs": 0, "phase": phase, "progress": prog,
                     "detail": detail, "command": cmd, "description": desc[0], "outputs": desc[1], "deps": [], "level": 0})
    return rows


@safe
def jobs():
    if sys.platform == "darwin":
        return mac_jobs()
    rows = []
    units = sh("systemctl", "--user", "list-units", "--all", "--plain", "--no-legend", "flipper-*")
    locks = sh("systemd-inhibit", "--list", "--no-legend")
    for line in units.splitlines():
        unit = line.split()[0].removesuffix(".service")
        props = unit_props(unit)
        pid = props.get("MainPID", "0")
        paused = any("T (stopped)" in Path(f"/proc/{c}/status").read_text()
                     for c in [pid] + sh("pgrep", "-P", pid).split() if c != "0" and Path(f"/proc/{c}").exists())
        name = unit.removeprefix("flipper-")
        logf = JOBLOGS / f"{name}.log"
        log = logf.read_text(errors="replace")[-400_000:] if logf.exists() else ""
        cmd = command_of(props.get("ExecStart", ""))
        waits = re.findall(r"is-active --quiet flipper-([\w-]+)", cmd) + re.findall(r"after\.sh ([\w-]+)", cmd)
        # Uses the teacher if the command (or the script it runs) talks to its port 8090.
        script = re.search(r"(scripts/[\w./-]+\.(?:sh|py))", cmd)
        script_text = (ROOT / script.group(1)).read_text(errors="replace") if script and (ROOT / script.group(1)).exists() else ""
        uses_teacher = name not in ("teacher", "dashboard") and ("8090" in cmd or "8090" in script_text)
        deps = list(dict.fromkeys(waits + (["teacher"] if uses_teacher else [])))
        waiting = [w for w in waits if sh("systemctl", "--user", "is-active", f"flipper-{w}").strip() == "active"]
        mem, cpu, procs = cgroup_stats(props.get("ControlGroup", "")) if props.get("ControlGroup") else (None, None, 0)
        if waiting:
            phase, prog, detail = f"waiting for {', '.join(waiting)}", "", {}
        else:
            phase, prog, detail = job_progress(name, log)
        t0 = sh("date", "-d", props.get("ActiveEnterTimestamp", ""), "+%s").strip()
        runtime = (time.time() - int(t0)) / 3600 if t0.isdigit() and props.get("ActiveState") == "active" else None
        desc = JOB_INFO.get(name, (GEN_DESC.format(name=name) if (ROOT / f"data/gen/{name}.jsonl").exists() else "", []))
        rows.append({"job": name, "state": props.get("ActiveState"), "sub": props.get("SubState"),
                     "paused": paused, "since": props.get("ActiveEnterTimestamp", "")[4:20],
                     "restarts": props.get("NRestarts"), "wake_lock": unit in locks, "runtime_h": runtime,
                     "mem_gb": mem, "cpu_pct": cpu, "procs": procs, "phase": phase, "progress": prog,
                     "detail": detail, "command": cmd, "description": desc[0], "outputs": desc[1],
                     "deps": deps})
    # Dependency order: jobs with no dependencies first, then each job after everything it needs.
    names = {r["job"] for r in rows}
    level = {}

    def lvl(n, seen=()):
        if n in level:
            return level[n]
        if n in seen:  # cycle guard
            return 0
        r = next(x for x in rows if x["job"] == n)
        known = [d for d in r["deps"] if d in names]
        level[n] = 0 if not known else 1 + max(lvl(d, seen + (n,)) for d in known)
        return level[n]
    for r in rows:
        r["level"] = lvl(r["job"])
    rows.sort(key=lambda r: (r["level"], r["job"]))
    # Expected start of waiting jobs = latest ETA among what they wait for (rows are in dependency order).
    # finish[job] = (hours until done, exact?) ; a waiting job of unknown length only gives a lower bound
    finish = {}
    for r in rows:
        d = r["detail"] if isinstance(r["detail"], dict) else {}
        if r["phase"].startswith("waiting for"):
            waits = [w.strip() for w in r["phase"][len("waiting for"):].split(",")]
            if all(w in finish for w in waits):
                start = max(finish[w][0] for w in waits)
                exact = all(finish[w][1] for w in waits)
                at = fmt_finish(start).replace("done ~", "")
                r["progress"] = (f"starts in ~{fmt_dur(start)} (~{at})" if exact else
                                 f"starts after {', '.join(w for w in waits if not finish[w][1])} finishes "
                                 f"(not before ~{at}; that job's length is unknown)")
                finish[r["job"]] = (start, False)  # its own duration isn't known yet
            else:
                unknown = [w for w in waits if w not in finish]
                r["progress"] = f"after {', '.join(unknown)} finishes (no time estimate yet)"
        elif d.get("eta_h") is not None:
            finish[r["job"]] = (d["eta_h"], True)
    return rows


@safe
def machine():
    r = lambda f: int((DRM / f).read_text())
    mem = dict((l.split(":")[0], int(l.split()[1])) for l in open("/proc/meminfo"))
    temps = {}
    for line in sh("sensors").splitlines():
        m = re.match(r"(Tctl|edge|junction|Composite|temp1):\s+\+?([\d.]+)", line.strip())
        if m:
            temps.setdefault(m.group(1), float(m.group(2)))
    du = shutil.disk_usage(ROOT)
    return {"gpu_busy": r("gpu_busy_percent"), "gtt_used": r("mem_info_gtt_used") / 2**30,
            "gtt_total": r("mem_info_gtt_total") / 2**30, "load": os.getloadavg(),
            "ram_used": (mem["MemTotal"] - mem["MemAvailable"]) / 2**20, "ram_total": mem["MemTotal"] / 2**20,
            "disk_free": du.free / 1e9, "disk_total": du.total / 1e9, "temps": temps,
            "battery": sh("cat", *glob.glob("/sys/class/power_supply/BAT*/capacity")).strip(),
            "ac": "1" in sh("cat", *glob.glob("/sys/class/power_supply/AC*/online"))}


@safe
def teacher():
    slots = json.load(urllib.request.urlopen("http://127.0.0.1:8090/slots", timeout=3))
    busy = [s for s in slots if s.get("is_processing")]
    log = (JOBLOGS / "teacher.log").read_text(errors="replace")[-200_000:]
    speeds = [float(x) for x in re.findall(r"eval time =.*?([\d.]+) tokens per second\)", log)
              if "prompt" not in x][-40:]
    gen = [float(m) for m in re.findall(r"\n[^\n]*?\|\s+eval time = [^\n]*?([\d.]+) tokens per second", log)][-40:]
    return {"slots": len(slots), "busy": len(busy), "ctx_per_slot": slots[0]["n_ctx"] if slots else None,
            "gen_tps_per_slot": sum(gen) / len(gen) if gen else None,
            "prompts": [s.get("n_prompt_tokens") for s in busy]}


@safe
def generation(name):
    out = ROOT / f"data/gen/{name}.jsonl"
    rej = out.with_suffix(".rejects.jsonl")
    log = JOBLOGS / f"{name}.log"
    recs = [json.loads(l) for l in out.open()] if out.exists() else []
    rejects = [json.loads(l) for l in rej.open()] if rej.exists() else []
    text = log.read_text(errors="replace") if log.exists() else ""
    target = int(re.findall(r"/(\d+) ok", text)[-1]) if re.findall(r"/(\d+) ok", text) else None
    quotas = {}
    for c, d, q in re.findall(r"\] (\w+) (\d+)/(\d+):", text):
        quotas[c] = (int(d), int(q))
    if not quotas and (m := re.findall(r"quotas: (\{.*\})", text)):
        quotas = {k: tuple(map(int, v.split("/"))) for k, v in json.loads(m[-1].replace("'", '"')).items()}
    tools = collections.Counter(c["function"]["name"] for r in recs for m in r["messages"]
                                if m.get("tool_calls") for c in m["tool_calls"])
    # rate from file mtimes of the last accepted samples (wall-clock), fallback: whole run
    stamps = [m.group(1) for m in re.finditer(r"\[(\d+)/\d+ ok", text)]
    rate = None
    stamped = sorted(r["t"] for r in recs if r.get("t"))
    if len(stamped) >= 3:  # exact: per-sample timestamps (newer runs)
        recent = stamped[-30:]
        rate = (len(recent) - 1) / max(1e-6, (recent[-1] - recent[0]) / 3600)
    else:  # since the job (re)started: samples added / hours running
        started = sh("systemctl", "--user", "show", f"flipper-{name}", "-p", "ActiveEnterTimestamp",
                     "--value").strip()
        t0 = int(sh("date", "-d", started, "+%s").strip() or 0) if started else 0
        resumed = re.findall(r"resuming with (\d+) samples", text)
        base = int(resumed[-1]) if resumed else 0
        if t0 and len(recs) > base:
            rate = (len(recs) - base) / max(1e-6, (time.time() - t0) / 3600)
    eta = (target - len(recs)) / rate if rate and target else None
    return {"accepted": len(recs), "target": target, "rejected": len(rejects),
            "reject_reasons": collections.Counter(r["error"].split(":")[0][:40] for r in rejects).most_common(6),
            "quotas": quotas, "tools": tools.most_common(12), "rate_per_h": rate, "eta_h": eta,
            "lab_share": sum(bool(r.get("lab")) for r in recs), "denied": sum(r.get("denied", 0) for r in recs),
            "updated": time.strftime("%H:%M", time.localtime(out.stat().st_mtime)) if out.exists() else None}


@safe
def quant():
    res = ROOT / "runs/quant/results.json"
    log = (JOBLOGS / "quantsearch.log").read_text(errors="replace") if (JOBLOGS / "quantsearch.log").exists() else ""
    files = {p.name: time.strftime("%H:%M", time.localtime(p.stat().st_mtime))
             for p in (ROOT / "runs/quant").glob("*") if p.suffix in (".gguf", ".kld", ".log")}
    qdir = ROOT / "runs/quant"
    started = (qdir / "imatrix.log").exists()
    phase = ("waiting" if not started else
             # imatrix.gguf is saved periodically while it runs; the reference step starts after it
             "importance matrix" if not (qdir / "kld-base.log").exists() else
             "reference log-probs" if not (qdir / "base.kld").exists() or not any(
                 (qdir / f"{c}.kld.log").exists() for c in ("A", "B", "D1b", "D2", "D3")) and
             "Final" not in (qdir / "kld-base.log").read_text(errors="replace") else "candidates")
    if phase == "importance matrix":
        chunks = re.findall(r"\[(\d+)\]", (qdir / "imatrix.log").read_text(errors="replace"))
        if chunks:
            phase = f"importance matrix {chunks[-1]}/200 chunks"
    logs = sorted((ROOT / "runs/quant").glob("*.log"), key=lambda p: p.stat().st_mtime)
    current = logs[-1].name.split(".")[0] if logs and phase == "candidates" else None
    return {"phase": phase, "results": json.loads(res.read_text()) if res.exists() else {}, "files": files,
            "current": current}


@safe
def training():
    out = {}
    for s in glob.glob(str(ROOT / "runs/*/status.json")):
        out[Path(s).parent.name] = json.loads(Path(s).read_text())
    return out


@safe
def lab():
    rows = sh("podman", "ps", "-a", "--filter", "name=flab-", "--format", "{{.Names}}\t{{.Status}}")
    return [l.split("\t") for l in rows.splitlines() if l]


def tails(n=8):
    out = {}
    logs = [f for f in JOBLOGS.glob("*.log") if f.stem not in HIDDEN_JOBS]  # primary jobs only, like the job list
    for f in sorted(logs, key=lambda p: -p.stat().st_mtime)[:6]:
        lines = [l for l in f.read_text(errors="replace").splitlines()[-200:]
                 if l.strip() and not re.search(r"slot (print_timing|update_slots|launch_slot)|srv\s+log_server", l)]
        out[f.stem] = lines[-n:]
    return out


def collect():
    gens = [Path(p).stem for p in glob.glob(str(ROOT / "data/gen/*.jsonl"))
            if "rejects" not in p and (JOBLOGS / f"{Path(p).stem}.log").exists()]
    jl = jobs()
    if isinstance(jl, list):
        for r in jl:
            r["machine"] = "local"
    remote_err = {}
    for name, cfg in machines().get("remote", {}).items():
        rows = remote_jobs(name, cfg)
        if isinstance(rows, list):
            jl = (jl if isinstance(jl, list) else []) + rows
        else:
            remote_err[name] = rows.get("error", "unreachable")
    # jobs for an attached device (the Tiiny on the Mac's USB) run their client on the host: list them under the
    # device, while their job pages stay on the host (its logs are mirrored there)
    dev = device_jobs()
    if isinstance(jl, list):
        for r in jl:
            d = dev.get(r.get("job"))
            if d:
                r.setdefault("link_machine", r.get("machine", "local"))  # cached rows come back already moved
                r["machine"] = d
    return {"remote_errors": remote_err, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "jobs": jl, "machine": machine(),
            "finished": [f for f in finished_jobs({r["job"] for r in jl} if isinstance(jl, list) else set())
                         if primary_job(f)] if isinstance(jl, list) else [],
            "teacher": teacher(), "generation": {g: generation(g) for g in gens}, "quant": quant(),
            "training": training(), "lab": lab(), "logs": tails()}


# --- Other machines -------------------------------------------------------------------------
# Jobs can also run on other machines (scripts/remote/machines.json, private): the dashboard asks each one's
# copy of this script for its job list over SSH (--jobs-json) and mirrors its job logs and training metrics
# into remote/<machine>/ for the job pages.
MACHINES_FILE = ROOT / "scripts/remote/machines.json"
sys.path.insert(0, str(ROOT / "scripts"))
import mesh as MESH  # noqa: E402
SSH_CONFIG = MESH.ssh_config()
_REMOTE = {}  # machine -> (time, rows or error)
# times on remote job rows are shown in this machine's time zone
LOCAL_TZ = sh("timedatectl", "show", "-p", "Timezone", "--value").strip() or "UTC"  # "" where there is none (macOS)


def machines():
    """This machine as "local", the others under "remote" (scripts/mesh.py: the same names everywhere)."""
    try:
        return MESH.view()
    except (OSError, ValueError, KeyError):
        return {"self": "local", "local": "this machine", "remote": {}}


def remote_jobs(name, cfg, refresh=False):
    """Cached job list of another machine; refreshed by mirror_loop so page loads never wait on SSH."""
    t, val = _REMOTE.get(name, (0, None))
    if not refresh:
        if val is None:
            return {"error": "connecting..."}
        if time.time() - t > 180:
            return {"error": f"no answer for {int(time.time() - t)} s"}
        return val
    try:
        out = subprocess.run(["ssh", "-F", str(SSH_CONFIG), "-o", "ConnectTimeout=15", cfg["ssh_host"],
                              f"cd {cfg['root']} && TZ={LOCAL_TZ} envs/train/bin/python scripts/dashboard.py --jobs-json"],
                             capture_output=True, text=True, timeout=40)
        rows = json.loads(out.stdout) if out.returncode == 0 else {"error": (out.stderr or "ssh failed")[-300:]}
    except (subprocess.TimeoutExpired, ValueError, OSError) as ex:
        rows = {"error": str(ex)[:300]}
    if isinstance(rows, list):
        for r in rows:
            r["machine"] = name
        _REMOTE[name] = (time.time(), rows)
    elif name not in _REMOTE:
        _REMOTE[name] = (0, None)
    return rows


def device_jobs():
    """job id -> device node (machines.json caps "via") for queue jobs pinned to or running on a device."""
    try:
        caps = json.loads(MACHINES_FILE.read_text()).get("caps", {})
        q = json.loads((ROOT / "release/queue.json").read_text())
    except (OSError, ValueError):
        return {}
    devs = {n for n, c in caps.items() if c.get("via")}
    return {t["id"]: (t.get("node") or t.get("pin")) for t in q.get("tasks", [])
            if (t.get("node") or t.get("pin")) in devs}


def device_labels():
    try:
        m = json.loads(MACHINES_FILE.read_text())
    except (OSError, ValueError):
        return {}
    labels = {n: m["nodes"][n].get("label", n) for n, c in m.get("caps", {}).items() if c.get("via") and n in m["nodes"]}
    if "pi4" in labels:  # one SD card moves between the Pi 4 and the two Pi 5s: name the board that is in now
        labels["pi4"] = pi_label(labels["pi4"])
    return labels


def pi_label(default):
    """'Raspberry Pi 5 (8 GB) · Flipper One stand-in' from the Pi probe's status ("Pi 5 (8 GB board), ..."), else default."""
    try:
        st = json.loads((ROOT / "runs/cluster/state.json").read_text())["nodes"]["pi4"].get("_status") or ""
    except (OSError, ValueError, KeyError):
        return default
    mt = re.match(r"(Pi \d+) \((\d+) GB board\)", st)
    return f"Raspberry {mt.group(1)} ({mt.group(2)} GB) · SD-card benchmark board" if mt else default


def mirror_dir(name):
    return ROOT / "remote" / name


def mirror_once():
    for name, cfg in machines().get("remote", {}).items():
        dst = mirror_dir(name)
        (dst / "logs/jobs").mkdir(parents=True, exist_ok=True)
        (dst / "runs").mkdir(parents=True, exist_ok=True)
        rsh = f"ssh -F {SSH_CONFIG} -o ConnectTimeout=15"
        sh("rsync", "-a", "-e", rsh, f"{cfg['ssh_host']}:{cfg['root']}/logs/jobs/", f"{dst}/logs/jobs/", timeout=120)
        sh("rsync", "-a", "-e", rsh, "--include=*/", "--include=status.json", "--include=metrics.jsonl",
           "--include=DONE", "--include=STOPPED", "--include=timebox.json", "--exclude=*", "--prune-empty-dirs",
           f"{cfg['ssh_host']}:{cfg['root']}/runs/", f"{dst}/runs/", timeout=120)


def mirror_loop():
    n = 0
    while True:
        for name, cfg in machines().get("remote", {}).items():
            try:
                remote_jobs(name, cfg, refresh=True)
            except Exception:  # noqa: BLE001
                pass
        if n % 2 == 0:  # logs and metrics every minute
            try:
                mirror_once()
            except Exception:  # noqa: BLE001
                pass
        n += 1
        time.sleep(30)


# --- HTML ------------------------------------------------------------------------------------
CSS = """
:root{--bg:#f6f7f9;--card:#fff;--fg:#1d2430;--muted:#667085;--line:#e4e7ec;--ok:#12a150;--warn:#d98a00;
--bad:#d92d20;--bar:#3b82f6;--barbg:#e8eefc;--gap:clamp(10px,1.4vw,18px)}
@media (prefers-color-scheme:dark){:root{--bg:#0f1218;--card:#171b23;--fg:#e6e9ef;--muted:#98a2b3;
--line:#283041;--barbg:#1f2a44}}
*{box-sizing:border-box}html{-webkit-text-size-adjust:100%}
body{margin:0;background:var(--bg);color:var(--fg);font:clamp(13px,0.35vw + 11px,15px)/1.45 system-ui,sans-serif;overflow-x:hidden}
header{padding:12px var(--gap);border-bottom:1px solid var(--line);display:flex;flex-wrap:wrap;gap:4px 16px;
justify-content:space-between;align-items:baseline;position:sticky;top:0;z-index:20;background:var(--bg)}
html{scroll-padding-top:64px}
h1{font-size:clamp(16px,1vw + 12px,20px);margin:0}
h2{font-size:.86em;margin:0 0 10px;color:var(--muted);text-transform:uppercase;letter-spacing:.04em}
main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,360px),1fr));gap:var(--gap);padding:var(--gap);
max-width:2400px;margin:0 auto}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:clamp(10px,1vw,16px);min-width:0}
.wide{grid-column:1/-1}
.tw{overflow-x:auto;-webkit-overflow-scrolling:touch;max-width:100%}
table{width:100%;border-collapse:collapse}
td,th{padding:4px 6px;border-bottom:1px solid var(--line);text-align:left;font-variant-numeric:tabular-nums;vertical-align:top}
th{color:var(--muted);font-weight:500;white-space:nowrap}
.pill{padding:1px 8px;border-radius:99px;font-size:.85em;color:#fff;white-space:nowrap}
.ok{background:var(--ok)}.warn{background:var(--warn)}.bad{background:var(--bad)}.muted{color:var(--muted)}
.rel{font-size:.72em;padding:0 6px;vertical-align:1px}.rel.r1{background:#64748b}.rel.r2{background:#7c3aed}
.bar{height:8px;background:var(--barbg);border-radius:4px;overflow:hidden;min-width:60px}.bar>i{display:block;height:100%;background:var(--bar)}
.big{font-size:clamp(20px,1.6vw + 12px,28px);font-weight:600}
pre{margin:0;font-size:.85em;white-space:pre-wrap;word-break:break-word;overflow-wrap:anywhere;color:var(--muted);max-height:70vh;overflow:auto}
.kv{display:grid;grid-template-columns:minmax(110px,auto) 1fr;gap:3px 12px;align-items:center}
.kv>span{min-width:0;overflow-wrap:anywhere}
a{color:var(--bar)}
@media (max-width:600px){:root{--gap:16px}.kv{grid-template-columns:1fr}.kv>span:nth-child(odd){color:var(--muted);margin-top:6px}
td,th{padding:4px}}
"""


def e(x):
    return html.escape(str(x))


def bar(frac):
    frac = max(0.0, min(1.0, frac or 0))
    return f'<div class="bar"><i style="width:{frac * 100:.0f}%"></i></div>'


def card(title, body, wide=False):
    return f'<section class="card{" wide" if wide else ""}"><h2>{e(title)}</h2>{body}</section>'


def err(d):
    return f'<p class="muted">unavailable: {e(d["error"])}</p>' if isinstance(d, dict) and "error" in d else None


# Housekeeping the job list leaves out (timers and small periodic jobs): only primary work is shown,
# meaning training / release / eval / conversion / generation jobs and model downloads.
HIDDEN_JOBS = {"dashboard", "scheduler", "tsheal", "memlog", "watchdog", "public-live", "tunnel", "backup", "codepush", "kbdaily", "kbwatch", "physics-backup"}


def primary_job(r):
    n = r.get("job", "")
    return not n.endswith(".timer") and n not in HIDDEN_JOBS


def incidents_card(mlabel):
    """Machine crashes, reboots and dropouts from scripts/watchdog.py (last 7 days, newest first)."""
    try:
        rows = [json.loads(l) for l in (ROOT / "runs/cluster/incidents.jsonl").read_text().splitlines() if l.strip()]
    except (OSError, ValueError):
        return None
    cutoff = time.strftime("%Y-%m-%d %H:%M", time.localtime(time.time() - 7 * 86400))
    rows = [r for r in rows if r.get("time", "") >= cutoff][::-1]
    if not rows:
        return None
    down = {}
    for r in reversed(rows):  # oldest first: is a machine still unreachable?
        if r["kind"] == "unreachable":
            down[r["node"]] = r
        elif r["kind"] in ("back", "rebooted"):
            down.pop(r["node"], None)
    pills = {"rebooted": "bad", "unreachable": "bad", "back": "ok"}
    trs = "".join(
        f'<tr><td>{e(r["time"])}</td><td>{e(mlabel.get(r["node"], r.get("label", r["node"])))}</td>'
        f'<td><span class="pill {pills.get(r["kind"], "warn")}">{e(r["kind"])}</span></td>'
        f'<td>{e(r.get("likely_cause") or r.get("detail") or "")}'
        + (f'<br><span class="muted">last seen {e(r["last_seen"])}, booted {e(r["booted"])}</span>' if r.get("booted") else "")
        + "".join(f'<br><span class="muted" style="font-size:90%">{e(k[:160])}</span>' for k in r.get("kernel", [])[:3])
        + '</td></tr>' for r in rows[:15])
    head = (f'<p><span class="pill bad">down now</span> ' + ", ".join(e(mlabel.get(n, n)) for n in down) + "</p>" if down else "")
    return card(f"Incidents: machine crashes and dropouts ({len(rows)} in 7 days)",
                head + f'<table><tr><th>when</th><th>machine</th><th>what</th><th>likely cause / evidence</th></tr>{trs}</table>'
                '<p class="muted" style="margin:6px 0 0">Watched every minute (scripts/watchdog.py). Jobs cut off by a '
                'reboot restart by themselves (flipper-boot); the Mac needs its password after a restart (FileVault).</p>',
                wide=True)


_QCACHE = {"t": 0.0, "m": {}}


def release_of(job):
    """'v0.1' / 'v0.2' for a queue job (its "release" field; queue jobs without one are v0.1), None otherwise
    (services, ad-hoc jobs)."""
    if time.time() - _QCACHE["t"] > 10:
        try:
            q = json.loads((ROOT / "release/queue.json").read_text())
            _QCACHE["m"] = {t["id"]: t for t in q.get("tasks", []) + q.get("downloads", [])}
        except (OSError, ValueError):
            pass
        _QCACHE["t"] = time.time()
    t = _QCACHE["m"].get(job)
    return None if t is None else (t.get("release", "v0.1") or None)  # "" = machine upkeep, no release


def rel_pill(job):
    r = release_of(job)
    if not r:
        return ""
    return f' <span class="pill rel {"r2" if r == "v0.2" else "r1"}" title="part of the {e(r)} release">{e(r[1:])}</span>'


QSTATE_PILL = {"done": "ok", "stopped": "warn", "cancelled": "warn"}
# The Mac's Linux VM only ever runs the Rockchip (RKLLM) builds, which are postponed (user, 2026-12-09): it is
# shown only while a queue job runs, waits or is planned on it
HIDE_WHEN_IDLE = {"mac"}


def hidden_node(name):
    if name not in HIDE_WHEN_IDLE:
        return False
    try:
        tasks = json.loads((ROOT / "runs/cluster/state.json").read_text()).get("tasks", [])
    except (OSError, ValueError):
        return False
    return not any(t["state"] in ("running", "pending") and name in (t.get("node"), t.get("pin"), (t.get("plan") or {}).get("node"))
                   for t in tasks)


def cluster_html(mlabel):
    """The cluster queue (scripts/cluster.py): per machine what runs now and until when, then every
    queued job with the machine it is planned on and its planned start / finish (re-planned each minute)."""
    try:
        st = json.loads((ROOT / "runs/cluster/state.json").read_text())
    except (OSError, ValueError):
        return ""
    tasks = st.get("tasks", [])
    now = time.time()
    nrows = ""
    for n, node in st.get("nodes", {}).items():
        if hidden_node(n):
            continue
        mine = [t for t in tasks if t["state"] == "running" and t.get("node") == n]
        nxt = [t for t in tasks if t["state"] == "pending" and (t.get("plan") or {}).get("node") == n]
        cur = "; ".join(f'<b>{e(t["id"])}</b>{rel_pill(t["id"])} ({e(t.get("progress") or "")}'
                        + (f', {"~" if t.get("eta_kind") == "measured" else "est. "}'
                           f'{time.strftime("%a %H:%M", time.localtime(now + 3600 * t["remaining_h"]))}'
                           if t.get("remaining_h") is not None else "") + ")" for t in mine) or '<span class="muted">idle</span>'
        nrows += (f'<tr><td><b>{e(mlabel.get(n, node.get("label", n)))}</b>'
                  + ('<br><span class="pill bad">unreachable</span>' if node.get("_unreachable") else "")
                  + (f'<br><span class="muted">{e(node["_status"])}</span>' if node.get("_status") else "")
                  + f'</td><td>{cur}</td><td>{len(nxt)}</td></tr>')
    pend = [t for t in tasks if t["state"] == "pending"]
    prow = ""
    for t in pend:
        pl = t.get("plan") or {}
        prow += (f'<tr><td><b>{e(t["id"])}</b>{rel_pill(t["id"])}' + (f' <span class="muted">{e(t["group"])}</span>' if t.get("group") else "")
                 + f'</td><td>{e(mlabel.get(pl.get("node"), pl.get("node") or "—"))}</td>'
                 f'<td>{e(pl.get("start") or "—")}</td><td>{e(pl.get("finish") or "—")}</td>'
                 f'<td class="muted">{e(", ".join(t.get("after", [])) or "—")}</td><td class="muted">{e("; ".join(x for x in (t.get("note"), pl.get("note")) if x))}</td></tr>')
    done = [t for t in tasks if t["state"] in ("done", "stopped", "cancelled")]
    return (f'<h2 style="margin-top:14px">Cluster: machines</h2><table><tr><th>machine</th><th>running now (ends ~)</th>'
            f'<th>queued here</th></tr>{nrows}</table><p class="muted" style="margin:4px 0 0">~ = measured from the job'
            f' progress so far; est. = planning estimate (no progress measure yet).</p>'
            f'<h2 style="margin-top:14px">Cluster queue ({len(pend)}): planned where it finishes first</h2>'
            f'<table><tr><th>job</th><th>planned on</th><th>start</th><th>finish</th><th>after</th><th></th></tr>{prow}</table>'
            + (f'<details style="margin-top:8px"><summary class="muted" style="cursor:pointer">Finished queue jobs: '
               f'{len(done)} (most recent first)</summary><table><tr><th>job</th><th>release</th><th>outcome</th>'
               f'<th>ended</th><th>note</th></tr>'
               + "".join(f'<tr><td><b>{e(t["id"])}</b></td><td>{rel_pill(t["id"]).strip() or "—"}</td>'
                         f'<td><span class="pill {QSTATE_PILL.get(t["state"], "")}">{e(t["state"])}</span></td>'
                         f'<td class="muted">{e(t.get("ended") or "—")}</td><td class="muted">{e(t.get("note") or "")}</td></tr>'
                         for t in sorted(done, key=lambda t: t.get("ended") or "", reverse=True))
               + '</table></details>' if done else "")
            + f'<p class="muted" style="margin:6px 0 0">Planned jobs move freely until they start; a running job stays '
              f'on its machine unless that machine dies (then it resumes elsewhere from its newest copied checkpoint). '
              f'Plan updated {e(st.get("updated", ""))} by {e(mlabel.get(st.get("leader"), st.get("leader") or "?"))}.</p>')


def releases_card():
    """Both releases at a glance: v0.1's released count and the v0.2 line-up (scripts/public_status.py)."""
    try:
        import public_status as PS
        st = PS.build()
    except Exception as ex:  # noqa: BLE001
        return card("Releases", f'<p class="muted">not available: {e(str(ex)[:120])}</p>')
    v2 = st.get("v02_models", [])
    tiers = {}
    for r in v2:
        tiers.setdefault(r["memory"], []).append(r["model"].replace("Delphyn ", ""))
    lines = "".join(f'<tr><td>{e(m)}</td><td>{e(", ".join(ms))}</td></tr>' for m, ms in tiers.items())
    return card("Releases",
                f'<p><b>v0.1:</b> {st["released"]} / {st["total"]} models released. '
                f'<b>v0.2:</b> {st.get("v02_total", 0)} models planned, {st.get("v02_released", 0)} released '
                f'(one long-context Indian per tier: Nano = LFM3 1.7B, Micro = Gemma 4 E2B, Mini = Gemma 4 26B A4B, '
                f'Ultra = Mistral Small 4; Mini Arctic = gpt-oss-20b). Trained smallest first.</p>'
                f'<table><tr><th>memory</th><th>v0.2 models</th></tr>{lines}</table>')


def render(s):
    parts = [releases_card()]
    # Jobs
    j = s["jobs"]
    if isinstance(j, list):
        j = [r for r in j if primary_job(r)]
    if err(j):
        parts.append(card("Jobs", err(j)))
    else:
        def pill(r):
            if r["paused"]:
                return '<span class="pill warn">paused</span>'
            if r["phase"].startswith("waiting"):
                return '<span class="pill" style="background:var(--muted)">waiting</span>'
            return f'<span class="pill {"ok" if r["state"] == "active" else "bad"}">{e(r["state"])}</span>'
        def num(v, fmt, none="—"):
            return format(v, fmt) if v is not None else none

        def desc(r):
            d = r.get("description") or ""
            return (f'<div class="muted" style="font-size:12px;white-space:normal;max-width:420px">{e(d)}</div>'
                    if d else "")

        def link(r):
            m = r.get("link_machine", r.get("machine", "local"))
            return f'/job/{e(r["job"])}' if m == "local" else f'/job/{e(m)}/{e(r["job"])}'

        mcfg = machines()
        mlabel = {"local": mcfg.get("local", "this machine"), mcfg.get("self", "local"): mcfg.get("local", "this machine"),
                  **{k: v.get("label", k) for k, v in mcfg.get("remote", {}).items()}}
        mlabel.update(device_labels())
        morder = ["local"] + list(mcfg.get("remote", {})) + list(device_labels())

        def grouped(rs, render_row, ncols):
            """Rows under one heading per machine (only machines with rows, plus unreachable ones)."""
            out = ""
            for m in morder:
                mine = [r for r in rs if r.get("machine", "local") == m]
                bad = s.get("remote_errors", {}).get(m)
                if not mine and (not bad or hidden_node(m)):
                    continue
                out += (f'<tr><td colspan={ncols} style="padding-top:10px"><b>{e(mlabel.get(m, m))}</b>'
                        + (f' <span class="pill bad">unreachable</span> <span class="muted">{e(bad[:160])}</span>' if bad else "")
                        + '</td></tr>' + "".join(render_row(r) for r in mine))
            return out

        def row(r):
            runtime = num(r["runtime_h"], ".1f") + (" h" if r["runtime_h"] is not None else "")
            cpu = num(r["cpu_pct"], ".0f", "…") + ("%" if r["cpu_pct"] is not None else "")
            ram = num(r["mem_gb"], ".1f") + (" GiB" if r["mem_gb"] is not None else "")
            flags = ("🔒" if r["wake_lock"] else "") + (f" ↻{r['restarts']}" if r["restarts"] not in ("0", None) else "")
            indent = f'<span class="muted" style="padding-left:{(r.get("level", 1) - 1) * 14}px">↳ </span>' if r.get("level") else ""
            deps = ", ".join(d for d in r["deps"] if d in active_names) or "—"
            return (f'<tr><td style="white-space:nowrap">{indent}<a href="{link(r)}"><b>{e(r["job"])}</b></a>{rel_pill(r["job"])}{desc(r)}</td>'
                    f'<td class="muted">{e(deps)}</td><td>{pill(r)}</td>'
                    f'<td>{e(r["phase"])}</td><td>{e(r["progress"])}</td><td>{runtime}</td><td>{cpu}</td>'
                    f'<td>{ram}</td><td>{e(flags)}</td></tr>')
        # Main table: only jobs doing work right now. Waiting jobs go to a collapsed "Queued" list;
        # stopped jobs and the dashboard itself are left out.
        running = [r for r in j if r["state"] == "active" and not r["phase"].startswith("waiting")
                   and r["job"] != "dashboard"]
        active_names = {r["job"] for r in j if r["state"] == "active"}
        queued = [r for r in j if r["state"] == "active" and r["phase"].startswith("waiting")]
        rows = grouped(running, row, 9)
        qrows = grouped(queued, lambda r: (f'<tr><td><a href="{link(r)}"><b>{e(r["job"])}</b></a>{rel_pill(r["job"])}{desc(r)}</td>'
                        f'<td class="muted">{e(", ".join(d for d in r["deps"] if d in active_names) or "—")}</td><td>{e(r["progress"]) or "—"}</td></tr>'), 3)
        queued_html = (f'<h2 style="margin-top:14px">Queued ({len(queued)})</h2>'
                       f'<table><tr><th>job</th><th>waits for</th><th>expected start</th></tr>{qrows}</table>'
                       if queued else "") + cluster_html(mlabel)
        try:  # steps after the queue that can't be scheduled yet (docs/model_plan.json "pipeline")
            plan = json.loads((ROOT / "docs/model_plan.json").read_text()).get("pipeline", [])
        except (OSError, ValueError):
            plan = []
        plan = [p for p in plan if p.get("status") != "done"]
        if plan:
            prow = "".join(f'<tr><td><b>{e(p["step"])}</b></td><td class="muted">{e(p.get("model", ""))}</td>'
                           f'<td>{e(p.get("status", ""))}</td><td class="muted">{e(p.get("note", ""))}</td></tr>' for p in plan)
            queued_html += (f'<h2 style="margin-top:14px">Planned next, not scheduled yet ({len(plan)})</h2>'
                            f'<table><tr><th>step</th><th>runs on</th><th>status</th><th>note</th></tr>{prow}</table>')
        fin = s.get("finished") if isinstance(s.get("finished"), list) else []
        pill_fin = {"completed": "ok", "failed": "bad", "stopped": "warn"}
        frows = "".join(f'<tr><td><a href="/job/{e(r["job"])}"><b>{e(r["job"])}</b></a>{rel_pill(r["job"])}{desc(r)}</td>'
                        f'<td><span class="pill {pill_fin[r["outcome"]]}">{e(r["outcome"])}</span></td>'
                        f'<td>{e(r["ended"])}</td><td>{e(r["duration"])}</td><td class="muted">{e(r["last"])}</td></tr>'
                        for r in fin)
        finished_html = (f'<details style="margin-top:12px"><summary class="muted" style="cursor:pointer">'
                         f'Finished: {len(fin)} job{"s" if len(fin) != 1 else ""} (most recent first)</summary>'
                         f'<table><tr><th>job</th><th>outcome</th><th>ended</th><th>ran for</th><th>last log line</th></tr>'
                         f'{frows}</table></details>' if fin else "")
        parts.append(card(f"Running jobs ({len(running)}): click a job for details",
                          '<table><tr><th>job</th><th>depends on</th><th>state</th><th>phase</th><th>progress</th><th>runtime</th>'
                          f'<th>CPU</th><th>RAM</th><th></th></tr>{rows or "<tr><td colspan=9 class=muted>nothing running</td></tr>"}</table>'
                          + queued_html + finished_html +
                          '<p class="muted" style="margin:8px 0 0">↳ marks a job that uses the jobs above it. CPU and RAM '
                          'are per job (its systemd cgroup, children included); GPU memory is under Machine. '
                          '🔒 = holds a wake lock.</p>', wide=True))
    inc = incidents_card(locals().get("mlabel", {}))  # shown last (bottom of the page)
    parts.append(history_card())
    for run, d in training_runs().items():
        parts.append(card(f"Training: {run}", training_detail(d), wide=True))
    # Machine
    m = s["machine"]
    if err(m):
        parts.append(card("Machine", err(m)))
    else:
        t = ", ".join(f"{k} {v:.0f}°C" for k, v in m["temps"].items())
        parts.append(card("Machine", f'''<div class="kv">
<span>GPU busy</span><span>{m["gpu_busy"]}% {bar(m["gpu_busy"] / 100)}</span>
<span>GPU memory (GTT)</span><span>{m["gtt_used"]:.1f} / {m["gtt_total"]:.1f} GiB {bar(m["gtt_used"] / m["gtt_total"])}</span>
<span>RAM</span><span>{m["ram_used"]:.1f} / {m["ram_total"]:.1f} GiB {bar(m["ram_used"] / m["ram_total"])}</span>
<span>CPU load</span><span>{" / ".join(f"{x:.1f}" for x in m["load"])}</span>
<span>Disk free</span><span>{m["disk_free"]:.0f} of {m["disk_total"]:.0f} GB</span>
<span>Temps</span><span>{e(t) or "—"}</span>
<span>Power</span><span>{"AC" if m["ac"] else "battery"} {e(m["battery"])}%</span></div>'''))
    # Teacher
    t = s["teacher"]
    if err(t):
        pass  # v0.1 panel: hidden while its service is not running
    else:
        tps = f'{t["gen_tps_per_slot"]:.1f}' if t["gen_tps_per_slot"] else "—"
        parts.append(card("Teacher (Inkling Q8)", f'''<div class="big">{t["busy"]}/{t["slots"]} slots busy</div>
<div class="kv"><span>context per slot</span><span>{e(t["ctx_per_slot"])}</span>
<span>generation speed</span><span>{tps} tok/s per slot (≈{(t["gen_tps_per_slot"] or 0) * max(1, t["busy"]):.0f} total)</span>
<span>active prompts</span><span>{e(", ".join(str(p) for p in t["prompts"]) or "—")} tokens</span></div>'''))
    # Generation runs: only jobs that are running now (finished runs keep their /job/<name> page)
    running_now = {r["job"] for r in s["jobs"] if isinstance(s["jobs"], list) and r["state"] == "active"
                   and not r["phase"].startswith("waiting")} if isinstance(s["jobs"], list) else set()
    for name, g in s["generation"].items():
        if name not in running_now:
            continue
        if err(g):
            parts.append(card(f"Data generation: {name}", err(g)))
            continue
        frac = g["accepted"] / g["target"] if g["target"] else 0
        q = "".join(f'<tr><td>{e(c)}</td><td>{d}/{qq}</td><td>{bar(d / qq if qq else 0)}</td></tr>'
                    for c, (d, qq) in sorted(g["quotas"].items()))
        tools = ", ".join(f"{e(n)} {c}" for n, c in g["tools"]) or "—"
        rej = ", ".join(f"{e(n)} {c}" for n, c in g["reject_reasons"]) or "—"
        rate = f'{g["rate_per_h"]:.1f}/h' if g["rate_per_h"] else "—"
        eta = fmt_eta(g["eta_h"])
        parts.append(card(f"Data generation: {name}", f'''
<div class="big">{g["accepted"]} / {e(g["target"])}</div>{bar(frac)}
<div class="kv" style="margin-top:8px"><span>rejected</span><span>{g["rejected"]} ({rej})</span>
<span>rate · ETA</span><span>{rate} · {eta} (last sample {e(g["updated"])})</span>
<span>tool calls</span><span>{tools}</span>
<span>lab samples · denied</span><span>{g["lab_share"]} · {g["denied"]}</span></div>
<table style="margin-top:8px"><tr><th>category</th><th>done/quota</th><th></th></tr>{q}</table>''', wide=False))
    # Quant
    qd = s["quant"]
    if err(qd):
        pass  # v0.1 panel: hidden while its service is not running
    else:
        rows = "".join(f'<tr><td>{e(k)}</td><td>{e(v.get("size_gb"))}</td><td>{"✅" if v.get("fits") else "❌"}</td>'
                       f'<td>{e(v.get("kld_mean"))}</td><td>{e(v.get("kld_p99"))}</td><td>{e(v.get("top1_same"))}</td></tr>'
                       for k, v in qd["results"].items())
        parts.append(card("Quantization search (Inkling)", f'''<div class="kv"><span>phase</span><span>{e(qd["phase"])}</span></div>
<table style="margin-top:8px"><tr><th>recipe</th><th>GB</th><th>fits</th><th>mean KLD</th><th>p99 KLD</th><th>same top-1 %</th></tr>
{rows or '<tr><td colspan=6 class="muted">no results yet</td></tr>'}</table>'''))
    # Training
    tr = s["training"]
    if tr and not err(tr):
        rows = "".join(f'<tr><td>{e(k)}</td><td>{e(v["phase"])}</td><td>{v["step"]}/{v["max_steps"]} {bar(v["progress"])}</td>'
                       f'<td>{e(v["loss"])}</td><td>{e(v["eval_loss"])}</td><td>{e(v["updated"])}</td></tr>' for k, v in tr.items())
        parts.append(card("Training", f'<table><tr><th>run</th><th>phase</th><th>progress</th><th>loss</th><th>eval</th>'
                                      f'<th>updated</th></tr>{rows}</table>'))
    # Lab
    lb = s["lab"]
    if not err(lb):
        up = sum("Up" in st for _, st in lb)
        parts.append(card("Lab (isolated network)", f'<div class="big">{up}/{len(lb)} containers up</div>'
                          + "".join(f'<div class="muted">{e(n)}: {e(st)}</div>' for n, st in lb)))
    # Logs
    logs = "".join(f'<h2 style="margin-top:10px">{e(k)}</h2><pre class="log">{e(chr(10).join(v))}</pre>' for k, v in s["logs"].items())
    parts.append(card("Recent log lines", logs, wide=True))
    return f'''<!doctype html><html><head><meta charset="utf-8">{ui_meta()}<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Flipper LLM jobs</title><style>{CSS}{CHART_CSS}</style></head>
<body><header><h1>Flipper One LLM jobs</h1><span class="muted"><a href="/models">model plan</a> · <a href="/evals">evaluations</a> · updated {e(s["time"])} · refreshes every 30 s</span></header>
<main>{"".join(parts + ([inc] if inc else []))}</main>{CHART_JS}{REFRESH_JS}</body></html>'''


# --- History sampler + charts ------------------------------------------------------------------
import threading  # noqa: E402

# Live refresh without reloading: every 30 s fetch the page and swap <main> + the header line in
# place. The element at the top of the view stays at the same spot on screen (not just the same scroll
# offset, which drifts when something above it grows or shrinks), and open <details> and any text
# selection stay put. A real reload (F5, the browser reopening the tab) restores the scroll position and
# the open <details> from sessionStorage once the charts have drawn.
REFRESH_JS = """<script>
(function(){
  var K='dash:'+location.pathname;
  try{ history.scrollRestoration='manual'; }catch(e){}
  function key(d,i){var s=d.querySelector('summary');return (s?s.textContent.trim():'')+'#'+i;}
  function marks(){return document.querySelectorAll('main h1, main h2, main h3, main summary, main tr, main canvas, main svg, main .card, main p');}
  function sig(el){return el.id?'#'+el.id:el.tagName+':'+el.textContent.trim().replace(/\\s+/g,' ').slice(0,80);}
  function anchor(){  // the first element in view, by identity (id, or tag + text) and occurrence
    var e=marks(),seen={};
    for(var i=0;i<e.length;i++){var g=sig(e[i]);seen[g]=(seen[g]||0)+1;var r=e[i].getBoundingClientRect();
      if(r.height&&r.bottom>0)return {sig:g,k:seen[g],i:i,n:e.length,top:r.top};}
    return null;}
  function find(a){var e=marks(),seen={};
    for(var i=0;i<e.length;i++){var g=sig(e[i]);seen[g]=(seen[g]||0)+1;if(g===a.sig&&seen[g]===a.k)return e[i];}
    return e.length===a.n?e[a.i]:null;}
  function openState(){var o={};document.querySelectorAll('main details').forEach(function(d,i){o[key(d,i)]=d.open;});return o;}
  function applyOpen(o){document.querySelectorAll('main details').forEach(function(d,i){var k=key(d,i);if(k in o)d.open=o[k];});}
  // boxes that scroll on their own (log <pre>s, wide tables): keyed by their order on the page, which
  // refreshes keep. One that was scrolled to its end stays at the end as lines arrive (follow the log);
  // a log box seen for the first time starts at its end.
  function boxes(){return document.querySelectorAll('main pre, main .tw');}
  function innerState(){var o=[];boxes().forEach(function(el){
    var can=el.scrollHeight>el.clientHeight+1;
    o.push({t:el.scrollTop,l:el.scrollLeft,end:(can||el.classList.contains('log'))&&el.scrollHeight-el.scrollTop-el.clientHeight<6});});return o;}
  function applyInner(o){boxes().forEach(function(el,i){var v=o&&o[i];
    if(v){el.scrollLeft=v.l;el.scrollTop=v.end?el.scrollHeight:v.t;}
    else if(el.classList.contains('log'))el.scrollTop=el.scrollHeight;});}
  function atEnd(){return document.documentElement.scrollHeight-scrollY-innerHeight<6 && scrollY>0;}
  function save(){try{sessionStorage.setItem(K,JSON.stringify({x:scrollX,y:scrollY,a:anchor(),open:openState(),inner:innerState(),end:atEnd()}));}catch(e){}}
  function back(st){
    if(st.inner) applyInner(st.inner);
    if(st.end){ window.scrollTo(st.x, document.documentElement.scrollHeight); return; }  // following the page's end
    var el=st.a&&find(st.a);
    if(el) window.scrollBy(0, el.getBoundingClientRect().top-st.a.top);
    else window.scrollTo(st.x, st.y);
  }
  async function tick(){
    if(document.hidden) return;
    var sel=window.getSelection(); if(sel && String(sel).length) return;  // don't clobber a selection
    try{
      var r=await fetch(location.href,{cache:'no-store'}); if(!r.ok) return;
      var doc=new DOMParser().parseFromString(await r.text(),'text/html');
      // the page script changed since this tab loaded: reload once to run the new one (position kept)
      var v=document.querySelector('meta[name=ui-version]'), nv=doc.querySelector('meta[name=ui-version]');
      if(nv && (!v || v.content!==nv.content)){ save(); location.reload(); return; }
      var st={x:scrollX,y:scrollY,a:anchor(),inner:innerState(),end:atEnd()}, open=openState();
      var m=document.querySelector('main'), nm=doc.querySelector('main');
      var h=document.querySelector('header .muted'), nh=doc.querySelector('header .muted');
      if(m && nm){ m.replaceWith(nm); }
      if(h && nh){ h.replaceWith(nh); }
      applyOpen(open);
      if(window.initCharts) window.initCharts(document.querySelector('main'));
      back(st);
      requestAnimationFrame(function(){ back(st); save(); });  // again after layout settles
    }catch(e){}
  }
  // reload: put the view back where it was, after the charts have drawn
  function restore(){
    if(location.hash){ applyInner(null); return; }
    var st; try{ st=JSON.parse(sessionStorage.getItem(K)||'null'); }catch(e){}
    if(!st){ applyInner(null); return; }
    if(st.open) applyOpen(st.open);
    back(st); requestAnimationFrame(function(){ back(st); });
    setTimeout(function(){ back(st); }, 400);
  }
  if(document.readyState==='complete') restore(); else window.addEventListener('load', restore);
  var t; document.addEventListener('scroll',function(){clearTimeout(t);t=setTimeout(save,200);},{passive:true,capture:true});  // page and boxes
  document.addEventListener('toggle',function(){save();},true);
  window.addEventListener('pagehide',save);
  setInterval(tick,30000);
  document.addEventListener('visibilitychange',function(){if(!document.hidden) tick();});
})();
</script>"""
from dash_charts import (CHART_CSS, CHART_JS, bar_compare, dot_chart, fmt_num, line_chart,  # noqa: E402
                         tiles)

HIST_FILE = ROOT / "logs/dashboard_metrics.jsonl"
HISTORY = []
_HLOCK = threading.Lock()


def sample_once():
    m = machine()
    rec = {"t": round(time.time(), 1)}
    if "error" not in m:
        rec.update(gpu=m["gpu_busy"], gtt=round(m["gtt_used"], 2), ram=round(m["ram_used"], 2),
                   edge=m["temps"].get("edge"), cpu=m["temps"].get("Tctl"))
    t = teacher()
    if "error" not in t:
        rec.update(slots_busy=t["busy"], tps=t["gen_tps_per_slot"])
    for p in glob.glob(str(ROOT / "data/gen/*.jsonl")):
        name = Path(p).stem
        if "rejects" in name or not (JOBLOGS / f"{name}.log").exists():
            continue
        with open(p) as f:
            rec[f"gen:{name}"] = sum(1 for _ in f)
        rj = Path(p).with_suffix(".rejects.jsonl")
        if rj.exists():
            with open(rj) as f:
                rec[f"rej:{name}"] = sum(1 for _ in f)
    with _HLOCK:
        HISTORY.append(rec)
        cutoff = time.time() - 24 * 3600
        while HISTORY and HISTORY[0]["t"] < cutoff:
            HISTORY.pop(0)
    with open(HIST_FILE, "a") as f:
        f.write(json.dumps(rec) + "\n")


def sampler():
    if HIST_FILE.exists():
        cutoff = time.time() - 24 * 3600
        for line in HIST_FILE.read_text().splitlines()[-3000:]:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("t", 0) >= cutoff:
                HISTORY.append(r)
    while True:
        try:
            sample_once()
        except Exception:  # noqa: BLE001 - never let the sampler die
            pass
        time.sleep(60)


def hist(*keys):
    with _HLOCK:
        h = list(HISTORY)
    return [r["t"] for r in h], {k: [r.get(k) for r in h] for k in keys}


def history_card():
    xs, d = hist("gpu", "edge", "cpu", "gtt", "ram")
    if len(xs) < 2:
        return card("Last 24 hours", '<p class="muted">collecting (one sample per minute)…</p>', wide=True)
    pct = lambda v: f"{v:.0f}%"
    gib = lambda v: f"{v:.1f} GiB"
    deg = lambda v: f"{v:.0f}°C"
    charts = [line_chart("GPU busy", xs, [("GPU busy", d["gpu"])], y_fmt=pct, y_min=0, y_max=100),
              line_chart("Temperatures", xs, [("GPU edge", d["edge"]), ("CPU (Tctl)", d["cpu"])], y_fmt=deg),
              line_chart("Memory", xs, [("GPU memory (GTT)", d["gtt"]), ("System RAM", d["ram"])], y_fmt=gib, y_min=0)]
    # only generation runs that are running now (finished runs stay on their own /job page)
    gens = sorted(k for k in {k for r in HISTORY for k in r if k.startswith("gen:")}
                  if sh("systemctl", "--user", "is-active", f"flipper-{k[4:]}").strip() == "active")[:3]
    if gens:
        xs2, g = hist(*gens)
        # start the axis at the first sample of these runs, not when the dashboard began recording
        first = next((i for i in range(len(xs2)) if any(g[k][i] is not None for k in gens)), 0)
        xs2, g = xs2[first:], {k: v[first:] for k, v in g.items()}
        charts.append(line_chart("Accepted samples (cumulative)", xs2, [(k[4:], g[k]) for k in gens], y_min=0))
    grid = "".join(f'<div style="min-width:0">{c}</div>' for c in charts)
    return card("Last 24 hours", f'<div style="display:grid;grid-template-columns:repeat(auto-fit,'
                                 f'minmax(min(100%,300px),1fr));gap:18px">{grid}</div>', wide=True)


def training_runs():
    runs = {}
    for f in glob.glob(str(ROOT / "runs/*/metrics.jsonl")) + glob.glob(str(ROOT / "runs/*/status.json")):
        runs.setdefault(Path(f).parent.name, Path(f).parent)
    return runs


def training_detail(run_dir):
    status = json.loads((run_dir / "status.json").read_text()) if (run_dir / "status.json").exists() else {}
    mets = []
    if (run_dir / "metrics.jsonl").exists():
        for line in (run_dir / "metrics.jsonl").read_text().splitlines():
            try:
                mets.append(json.loads(line))
            except ValueError:
                pass
    train = [m for m in mets if "loss" in m]
    evals = [m for m in mets if "eval_loss" in m]
    best = min((m["eval_loss"] for m in evals), default=None)
    tps = [m["tokens_per_s"] for m in train if m.get("tokens_per_s")]
    progress = status.get("progress") or 0
    el = status.get("elapsed_h")
    # Time left from the measured time per step over recent logs. (elapsed_h restarts at every resume while
    # progress counts the whole run, so elapsed/progress badly underestimates after a resume.)
    pts = [(m["t"], m["step"]) for m in train if m.get("t")][-8:]
    eta = None
    rates = sorted((t2 - t1) / (s2 - s1) for (t1, s1), (t2, s2) in zip(pts, pts[1:]) if s2 > s1)
    if rates and status.get("max_steps"):  # median per-log rate: ignores stop/resume pauses
        per_step = rates[len(rates) // 2]
        eta = max(0, status["max_steps"] - (status.get("step") or 0)) * per_step / 3600
    elif el and progress:
        eta = el / progress - el
    head = tiles([
        ("step", f'{status.get("step", "—")} / {status.get("max_steps", "—")}', f"{progress * 100:.1f}%" if progress else ""),
        ("epoch", status.get("epoch", "—"), None),
        ("train loss", fmt_num(train[-1]["loss"]) if train else "—", f"first {fmt_num(train[0]['loss'])}" if train else None),
        ("eval loss", fmt_num(evals[-1]["eval_loss"]) if evals else "—", f"best {fmt_num(best)}" if best else None),
        ("throughput", f"{sum(tps[-10:]) / len(tps[-10:]):,.0f} tok/s" if tps else "—", "avg of last 10 logs"),
        ("elapsed", fmt_dur(el or 0), None),
        ("time left", fmt_dur(eta) if eta is not None else "—", fmt_finish(eta) if eta is not None else None)])
    steps = sorted({m["step"] for m in mets if "loss" in m or "eval_loss" in m})
    by = {}
    for m in mets:
        by.setdefault(m["step"], {}).update(m)
    loss = [by[s].get("loss") for s in steps]
    ev = [by[s].get("eval_loss") for s in steps]
    charts = [line_chart("Loss (train vs eval)", steps, [("train loss", loss), ("eval loss", ev)], x_kind="step")]
    tsteps = [m["step"] for m in train]
    charts.append(line_chart("Learning rate", tsteps, [("learning rate", [m.get("learning_rate") for m in train])],
                             x_kind="step", y_fmt=lambda v: f"{v:.1e}", y_min=0))
    charts.append(line_chart("Gradient norm", tsteps, [("grad norm", [m.get("grad_norm") for m in train])], x_kind="step"))
    charts.append(line_chart("Throughput", tsteps, [("tokens/s", [m.get("tokens_per_s") for m in train])],
                             x_kind="step", y_min=0))
    grid = "".join(f'<div style="min-width:0">{c}</div>' for c in charts)
    return head + (f'<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,320px),1fr));'
                   f'gap:18px">{grid}</div>')


def generation_charts(name, g):
    out = ROOT / f"data/gen/{name}.jsonl"
    recs = [json.loads(l) for l in out.read_text().splitlines()] if out.exists() else []
    stamped = sorted(r["t"] for r in recs if r.get("t"))
    n_calls = [sum(len(m.get("tool_calls") or []) for m in r["messages"]) for r in recs]
    lens = sorted(sum(len(m.get("content") or "") for m in r["messages"]) for r in recs)
    total = g["accepted"] + g["rejected"]
    head = tiles([
        ("accepted", f'{g["accepted"]} / {g["target"]}', f'{g["accepted"] / g["target"] * 100:.0f}%' if g["target"] else None),
        ("acceptance rate", f'{g["accepted"] / total * 100:.0f}%' if total else "—", f'{g["rejected"]} rejected'),
        ("rate", f'{g["rate_per_h"]:.1f}/h' if g["rate_per_h"] else "—", "recent samples"),
        ("time left", fmt_dur(g["eta_h"]), fmt_finish(g["eta_h"]) if g["eta_h"] is not None else None),
        ("tool calls / sample", f"{sum(n_calls) / len(n_calls):.1f}" if n_calls else "—",
         f"max {max(n_calls)}" if n_calls else None),
        ("median length", f"{lens[len(lens) // 2] / 1000:.1f}K chars" if lens else "—", None)])
    charts = []
    xs, d = hist(f"gen:{name}", f"rej:{name}")
    if len(xs) >= 2:
        charts.append(line_chart("Accepted vs rejected (cumulative)", xs,
                                 [("accepted", d[f"gen:{name}"]), ("rejected", d[f"rej:{name}"])], y_min=0))
    elif len(stamped) >= 2:
        charts.append(line_chart("Accepted (cumulative)", stamped, [("accepted", list(range(1, len(stamped) + 1)))], y_min=0))
    if g["quotas"]:
        cats = sorted(g["quotas"])
        charts.append(bar_compare("Category progress", cats,
                                  [("done", [g["quotas"][c][0] for c in cats]), ("quota", [g["quotas"][c][1] for c in cats])]))
    if g["tools"]:
        charts.append(bar_compare("Tool calls in accepted samples", [n for n, _ in g["tools"]],
                                  [("calls", [c for _, c in g["tools"]])]))
    grid = "".join(f'<div style="min-width:0">{c}</div>' for c in charts)
    return card("Statistics", head + f'<div style="display:grid;grid-template-columns:repeat(auto-fit,'
                                      f'minmax(min(100%,320px),1fr));gap:18px">{grid}</div>', wide=True)


def teacher_charts():
    xs, d = hist("tps", "slots_busy")
    if len(xs) < 2:
        return ""
    return card("Teacher history", line_chart("Generation speed per slot", xs, [("tok/s per slot", d["tps"])], y_min=0)
                + line_chart("Busy slots", xs, [("busy slots", d["slots_busy"])], y_min=0, y_max=8), wide=True)


def quant_charts(results):
    pts = [(k, v.get("size_gb"), v.get("kld_mean")) for k, v in results.items()]
    pts = [p for p in pts if p[1] and p[2] is not None]
    body = dot_chart("Quality vs size (lower KLD is better)", pts, "GB", "mean KLD",
                     x_fmt=lambda v: f"{v:.1f}", y_fmt=lambda v: f"{v:.3f}", budget_x=12.3)
    top = [(k, v.get("top1_same")) for k, v in results.items() if v.get("top1_same") is not None]
    if top:
        body += bar_compare("Same top-1 token as the lossless model", [k for k, _ in top],
                            [("same top-1 %", [v for _, v in top])], fmt=lambda v: f"{v:.1f}%", x_max=100)
    return card("Quantization statistics", body, wide=True)


def eval_compare_chart(reports):
    """reports: {model: report.json dict}: rates on a 0-100% scale, one chart."""
    metrics = [("Command benchmark: shell call", "cmdbench", "shell_call"), ("Command benchmark: right executable", "cmdbench", "exe_match"),
               ("Command benchmark: flag F1", "cmdbench", "flag_f1"), ("Tools: right action", "tools", "action_ok"),
               ("Tools: right tool", "tools", "tool_match"), ("Tools: valid schema", "tools", "schema_ok")]

    def get(rep, suite, key):
        s = rep.get(suite, {})
        s = s.get("all", s.get("overall", {})) if isinstance(s, dict) else {}
        v = s.get(key)
        return v * 100 if isinstance(v, (int, float)) else None
    series = [(m, [get(rep, su, k) for _, su, k in metrics]) for m, rep in reports.items()]
    body = bar_compare("Accuracy (%)", [lab for lab, _, _ in metrics], series, fmt=lambda v: f"{v:.0f}%", x_max=100)
    lat = [(m, rep.get("cmdbench", {}).get("all", {}).get("latency_s")) for m, rep in reports.items()]
    if any(v for _, v in lat):
        body += bar_compare("Command benchmark latency per request (s, lower is better)", ["latency"],
                            [(m, [v]) for m, v in lat], fmt=lambda v: f"{v:.1f} s")
    return body


def server_timings(log_path):
    """Per-request prompt/generation speed from a llama-server log (time = server uptime, s)."""
    pp, tg = {}, {}
    for line in Path(log_path).read_text(errors="replace").splitlines():
        m = re.match(r"(\d+)\.(\d+)\.(\d+)\.\d+ .*task (\d+) \|\s+(prompt eval|eval) time =\s+([\d.]+) ms /\s+(\d+) tokens"
                     r".*?([\d.]+) tokens per second", line)
        if not m:
            continue
        t = int(m.group(1)) * 60 + int(m.group(2)) + int(m.group(3)) / 1000
        rec = (t, int(m.group(7)), float(m.group(8)))
        (pp if m.group(5) == "prompt eval" else tg)[m.group(4)] = rec
    tasks = sorted(set(pp) & set(tg), key=lambda k: tg[k][0])
    return [{"t": tg[k][0], "prompt_tokens": pp[k][1], "prompt_tps": pp[k][2],
             "gen_tokens": tg[k][1], "gen_tps": tg[k][2]} for k in tasks]


def bench_charts(d):
    out = ""
    res = d.get("results") or []
    if res:
        labels = [r["label"] for r in res]
        out += bar_compare("Total generated tokens/s (higher is better)", labels,
                           [("tok/s", [r["aggregate_tok_s"] for r in res])], fmt=lambda v: f"{v:.1f}")
        out += bar_compare("Per-request generation speed, tok/s (higher is better)", labels,
                           [("tok/s", [r["per_request_tok_s"] for r in res])], fmt=lambda v: f"{v:.1f}")
        out += bar_compare("Median request latency, s (lower is better)", labels,
                           [("seconds", [r["latency_median_s"] for r in res])], fmt=lambda v: f"{v:.0f} s")
    cur = d.get("current")
    srv = ROOT / f"logs/bench_srv_{cur}.log"
    if cur and srv.exists():
        ts = server_timings(srv)
        if ts:
            xs = [r["t"] for r in ts]
            live = (line_chart(f"{cur}: prompt processing per request (tok/s)", xs,
                               [("prompt tok/s", [r["prompt_tps"] for r in ts])], x_kind="seconds", y_min=0)
                    + line_chart(f"{cur}: generation per request (tok/s)", xs,
                                 [("generation tok/s", [r["gen_tps"] for r in ts])], x_kind="seconds", y_min=0)
                    + line_chart(f"{cur}: prompt size per request (tokens)", xs,
                                 [("prompt tokens", [r["prompt_tokens"] for r in ts])], x_kind="seconds", y_min=0))
            out += (f'<h2 style="margin-top:14px">live: {e(cur)} ({len(ts)} requests finished)</h2>'
                    f'<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,300px),1fr));'
                    f'gap:18px">{live}</div>')
    return out


def file_rows(paths):
    rows = []
    for rel in paths:
        base = ROOT / rel
        items = sorted(base.iterdir(), key=lambda x: x.stat().st_mtime) if base.is_dir() else [base]
        for f in items[-25:]:
            if f.exists() and f.is_file():
                st = f.stat()
                big = st.st_size > 1e8
                size = f"{st.st_size / 1e9:.2f} GB" if big else f"{st.st_size / 1e6:.2f} MB"
                when = time.strftime("%m-%d %H:%M", time.localtime(st.st_mtime))
                rows.append(f"<tr><td>{e(f.relative_to(ROOT))}</td><td>{size}</td><td>{when}</td></tr>")
    return "".join(rows) or '<tr><td colspan=3 class="muted">nothing yet</td></tr>'


def table(header, rows, empty="none yet"):
    head = "".join(f"<th>{e(h)}</th>" for h in header)
    body = "".join(rows) or f'<tr><td colspan={len(header)} class="muted">{e(empty)}</td></tr>'
    return f"<table><tr>{head}</tr>{body}</table>"


def gen_detail(name, g):
    out = ROOT / f"data/gen/{name}.jsonl"
    quotas = [f"<tr><td>{e(c)}</td><td>{d}/{q}</td><td>{bar(d / q if q else 0)}</td></tr>"
              for c, (d, q) in sorted(g["quotas"].items())]
    tools = [f"<tr><td>{e(n)}</td><td>{c}</td></tr>" for n, c in g["tools"]]
    rejs = [f"<tr><td>{e(n)}</td><td>{c}</td></tr>" for n, c in g["reject_reasons"]]
    recent = []
    if out.exists():
        for line in out.read_text().splitlines()[-8:][::-1]:
            r = json.loads(line)
            user = next((m["content"] for m in r["messages"] if m["role"] == "user"), "")
            calls = [c["function"]["name"] for m in r["messages"] if m.get("tool_calls") for c in m["tool_calls"]]
            recent.append(f"<tr><td>{e(r['category'])}</td><td>{e(user[:160])}</td>"
                          f"<td>{e(', '.join(calls) or '—')}</td></tr>")
    rejects = []
    rj = out.with_suffix(".rejects.jsonl")
    if rj.exists():
        for line in rj.read_text().splitlines()[-8:][::-1]:
            r = json.loads(line)
            rejects.append(f"<tr><td>{e(r['category'])}</td><td>{e(r['error'][:70])}</td>"
                           f"<td>{e(r['user'][:120])}</td></tr>")
    rate = f"{g['rate_per_h']:.1f}/h" if g["rate_per_h"] else "—"
    eta = fmt_eta(g["eta_h"])
    frac = g["accepted"] / g["target"] if g["target"] else 0
    progress = (f'<div class="big">{g["accepted"]} / {e(g["target"])}</div>{bar(frac)}'
                f'<div class="kv" style="margin-top:8px">'
                f'<span>rejected</span><span>{g["rejected"]}</span>'
                f'<span>rate, ETA</span><span>{rate}, {eta}</span>'
                f'<span>lab samples, denied</span><span>{g["lab_share"]}, {g["denied"]}</span>'
                f'<span>last sample</span><span>{e(g["updated"])}</span></div>')
    report = ROOT / f"data/gen/reports/{name}-rejects.md"
    report_card = (card(f"Rejection report (updated {time.strftime('%H:%M', time.localtime(report.stat().st_mtime))}, "
                        f"data/gen/reports/{name}-rejects.md)",
                        f"<pre>{e(report.read_text()[:20000])}</pre>", wide=True) if report.exists() else "")
    return (card("Progress", progress)
            + card("Category quotas", table(["category", "done/quota", ""], quotas))
            + card("Tool calls in accepted samples", table(["tool", "calls"], tools))
            + card("Reject reasons", table(["reason", "count"], rejs, "none"))
            + card("Latest accepted requests", table(["category", "request", "tools used"], recent), wide=True)
            + card("Latest rejects", table(["category", "reason", "request"], rejects, "none"), wide=True)
            + report_card)


def render_job(s, name, machine="local"):
    jobs_list = s["jobs"] if isinstance(s["jobs"], list) else []
    r = next((x for x in jobs_list if x["job"] == name and x.get("machine", "local") == machine), None)
    base = ROOT if machine == "local" else mirror_dir(machine)
    if not r and machine == "local" and (JOBLOGS / f"{name}.log").exists():
        r = finished_record(name)
    if not r and machine != "local" and (base / f"logs/jobs/{name}.log").exists():
        log = (base / f"logs/jobs/{name}.log").read_text(errors="replace")
        r = {"job": name, "state": "finished", "sub": "", "paused": False, "since": "", "runtime_h": None,
             "cpu_pct": None, "mem_gb": None, "procs": 0, "restarts": "—", "wake_lock": False, "phase": "finished",
             "progress": last_line(log), "detail": {}, "command": "", "description": "", "outputs": []}
    if not r:
        return render_page(f"Job {name}", card("Not found", f"<p>No job named {e(name)}.</p>"), back=True)
    d = r["detail"] if isinstance(r["detail"], dict) else {}

    def fmt(v, f, unit):
        return f"{format(v, f)} {unit}" if v is not None else "—"

    info = (f'<div class="kv">'
            + (f'<span>release</span><span>{e(release_of(name))}</span>' if release_of(name) else "") +
            f'<span>machine</span><span>{e(machines().get("local") if machine == "local" else machines().get("remote", {}).get(machine, {}).get("label", machine))}</span>'
            f'<span>state</span><span>{e(r["state"])}/{e(r["sub"])}{" (paused)" if r["paused"] else ""}</span>'
            f'<span>phase</span><span>{e(r["phase"])}</span>'
            f'<span>progress</span><span>{e(r["progress"]) or "—"}</span>'
            f'<span>started, runtime</span><span>{e(r["since"])}, {fmt(r["runtime_h"], ".1f", "h")}</span>'
            f'<span>CPU, RAM, processes</span><span>{fmt(r["cpu_pct"], ".0f", "%")}, '
            f'{fmt(r["mem_gb"], ".2f", "GiB")}, {r["procs"]}</span>'
            f'<span>restarts, wake lock</span><span>{e(r["restarts"])}, {"yes" if r["wake_lock"] else "no"}</span>'
            f'</div><p>{e(r["description"])}</p>'
            f'<h2>command</h2><pre>{e(r["command"])}</pre>'
            f'<h2 style="margin-top:10px">controls</h2>'
            f'<pre>scripts/jobctl.sh pause {e(name)}  |  resume {e(name)}  |  stop {e(name)}</pre>')
    body = card(name, info, wide=True)
    run_dir = base / "runs" / (name[6:] + "-sft" if name.startswith("train-") else
                               name[8:] + "-sft" if name.startswith("release-") else name)
    if (run_dir / "metrics.jsonl").exists() or (run_dir / "status.json").exists():
        body += card("Training statistics", training_detail(run_dir), wide=True)
    if (ROOT / f"data/gen/{name}.jsonl").exists() and "accepted" in d:
        body += generation_charts(name, d)
        body += gen_detail(name, d)
    elif name == "teacher" and "slots" in d:
        slots = json.load(urllib.request.urlopen("http://127.0.0.1:8090/slots", timeout=3))
        rows = [f"<tr><td>{x['id']}</td><td>{'busy' if x.get('is_processing') else 'idle'}</td>"
                f"<td>{e(x.get('n_prompt_tokens'))}</td><td>{e(x.get('n_prompt_tokens_cache'))}</td>"
                f"<td>{e(x.get('id_task'))}</td></tr>" for x in slots]
        body += card("Slots", table(["slot", "state", "prompt tokens", "cached", "task"], rows), wide=True)
        body += teacher_charts()
        ts = server_timings(JOBLOGS / "teacher.log")[-300:] if (JOBLOGS / "teacher.log").exists() else []
        if ts:
            xs = [r["t"] for r in ts]
            body += card("Per-request speed (last 300 requests)", '<div style="display:grid;grid-template-columns:'
                         'repeat(auto-fit,minmax(min(100%,300px),1fr));gap:18px">'
                         + line_chart("Prompt processing (tok/s)", xs, [("prompt tok/s", [r["prompt_tps"] for r in ts])],
                                      x_kind="seconds", y_min=0)
                         + line_chart("Generation (tok/s)", xs, [("generation tok/s", [r["gen_tps"] for r in ts])],
                                      x_kind="seconds", y_min=0)
                         + line_chart("Prompt size (tokens)", xs, [("prompt tokens", [r["prompt_tokens"] for r in ts])],
                                      x_kind="seconds", y_min=0) + "</div>", wide=True)
    elif name == "quantsearch" and "results" in d:
        cols = ("size_gb", "fits", "kld_mean", "kld_p99", "top1_same", "ppl")
        rows = ["<tr><td>" + e(k) + "</td>" + "".join(f"<td>{e(v.get(c))}</td>" for c in cols) + "</tr>"
                for k, v in d["results"].items()]
        if d["results"]:
            body += quant_charts(d["results"])
        body += card("Results", table(["recipe", "GB", "fits", "mean KLD", "p99 KLD", "same top-1 %", "PPL"], rows),
                     wide=True)
    elif name == "benchteacher" and "configs" in d:
        rows = []
        by = {r["label"]: r for r in d["results"]}
        for c in d["configs"]:
            b = by.get(c)
            state = "done" if b else ("running" if c == d.get("current") else "queued")
            rows.append(f"<tr><td>{e(c)}</td><td>{state}</td><td>{e(b['aggregate_tok_s']) if b else '—'}</td>"
                        f"<td>{e(b['per_request_tok_s']) if b else '—'}</td><td>{e(b['latency_median_s']) if b else '—'}</td>"
                        f"<td>{e(b['draft_acceptance']) if b and b['draft_acceptance'] is not None else '—'}</td></tr>")
        body += card("Configurations", table(["config", "state", "total tok/s", "per-request tok/s",
                                              "median latency s", "draft acceptance"], rows), wide=True)
        charts = bench_charts(d)
        if charts:
            body += card("Charts", charts, wide=True)
        srv = ROOT / f"logs/bench_srv_{d.get('current')}.log"
        if srv.exists():
            tail = [l for l in srv.read_text(errors="replace").splitlines()[-12:] if l.strip()]
            body += card(f"Server log: {d.get('current')}", f'<pre class="log">{e(chr(10).join(tail))}</pre>', wide=True)
    elif name == "compare8gb":
        reps = []
        for m in ("e2b-q8", "e4b-q4"):
            f = ROOT / f"runs/eval/8gb-{m}/report.json"
            if f.exists():
                rep = json.loads(f.read_text())
                summary = {"cmdbench": rep.get("cmdbench", {}).get("all"), "tools": rep.get("tools", {}).get("overall")}
                reps.append(f"<h2>{e(m)}</h2><pre>{e(json.dumps(summary, indent=1))}</pre>")
        loaded = {m: json.loads((ROOT / f"runs/eval/8gb-{m}/report.json").read_text())
                  for m in ("e2b-q8", "e4b-q4") if (ROOT / f"runs/eval/8gb-{m}/report.json").exists()}
        if loaded:
            body += card("Comparison", eval_compare_chart(loaded), wide=True)
        body += card("Reports", "".join(reps) or '<p class="muted">none yet</p>', wide=True)
    elif d:
        body += card("Status", f"<pre>{e(json.dumps(d, indent=1, default=str)[:4000])}</pre>", wide=True)
    if r["outputs"]:
        body += card("Output files", table(["file", "size", "modified"], [file_rows(r["outputs"])]), wide=True)
    logf = base / f"logs/jobs/{name}.log"
    lines = logf.read_text(errors="replace").splitlines()[-2000:] if logf.exists() else []
    noise = re.compile(r"slot (print_timing|update_slots|launch_slot|release)|srv\s+log_server|^\s*$")
    lines = [l for l in lines if not noise.search(l)]
    body += card(f"Log: last {min(300, len(lines))} lines of logs/jobs/{name}.log",
                 f'<pre class="log">{e(chr(10).join(lines[-300:]))}</pre>', wide=True)
    return render_page(f"{name}: Flipper LLM jobs", body, back=True)


EVAL_GROUPS = [("4 GB tier: base models", ["lfm3-nothink", "lfm3-think", "gemma3-1b"]),
               ("8 GB tier: base models", ["8gb-e2b-q8", "8gb-e4b-q4"])]


def render_evals():
    reports = {}
    for f in sorted(glob.glob(str(ROOT / "runs/eval/*/report.json"))):
        try:
            reports[Path(f).parent.name] = json.loads(Path(f).read_text())
        except ValueError:
            pass
    body = ""
    for title, names in EVAL_GROUPS:
        have = {n: reports[n] for n in names if n in reports}
        if have:
            body += card(title, eval_compare_chart(have), wide=True)
    rows = []
    for n, r in reports.items():
        kb = r.get("cmdbench", {}).get("all", {})
        tl = r.get("tools", {}).get("overall", {})
        pc = lambda v: f"{v * 100:.0f}%" if isinstance(v, (int, float)) else "—"
        rows.append(f"<tr><td>{e(n)}</td><td>{e(r.get('time', ''))}</td><td>{pc(kb.get('shell_call'))}</td>"
                    f"<td>{pc(kb.get('exe_match'))}</td><td>{pc(tl.get('action_ok'))}</td><td>{pc(tl.get('tool_match'))}</td>"
                    f"<td>{e(tl.get('judge_mean', '—'))}</td><td>{e(kb.get('latency_s', '—'))}</td></tr>")
    body += card("All eval runs", table(["run", "time", "shell call", "right exe", "right action", "right tool",
                                         "judge (1-5)", "latency s"], rows), wide=True)
    return render_page("Evaluations: Flipper LLM", body, back=True)


def render_models():
    plan = json.loads((ROOT / "docs/model_plan.json").read_text())
    tiers = [f"<tr><td><b>{e(t['flipper'])}</b></td><td>{e(t['default'])}</td><td>{e(t['bigger'])}</td>"
             f"<td>{e(t['ram'])}</td></tr>" for t in plan["tiers"]]
    body = card("Tiers", f'<p class="muted">{e(plan["release"])}</p>'
                + table(["Flipper One", "default model", "bigger model", "RAM"], tiers), wide=True)
    fields = [("role", "Role"), ("maker", "Maker"), ("released", "Released"), ("license", "License"),
              ("size", "Size"), ("runtime", "Runtime"), ("context", "Context"), ("finetune", "Fine-tune"),
              ("status", "Status"), ("open", "Open questions")]
    for m in plan["models"]:
        kv = "".join(f"<span>{e(label)}</span><span>{e(m.get(key, '—'))}</span>" for key, label in fields)
        body += card(m["name"], f'<div class="kv">{kv}</div>')
    rp = plan.get("release_plan")
    if rp:
        rows = "".join(f"<tr><td><b>{e(a)}</b></td><td>{e(b)}</td></tr>" for a, b in rp["v0.1"])
        week = "".join(f"<li>{e(x)}</li>" for x in rp["week"])
        repos = rp.get("repos", {})
        repo_html = "".join(f'<span>{e(k)}</span><span>' + (f'<a href="{e(v)}">{e(v)}</a>' if v.startswith("http") else e(v))
                            + "</span>" for k, v in repos.items())
        body += card("Release plan", f'<p>{e(rp["summary"])}</p>'
                     + (f'<h2>Hugging Face repos (public, draft cards)</h2><div class="kv">{repo_html}</div>' if repos else "")
                     + f'<h2 style="margin-top:12px">v0.1 (this week)</h2>'
                     + table(["part", "what ships"], [rows]) + f'<h2 style="margin-top:12px">This week</h2><ol>{week}</ol>',
                     wide=True)
    tp = plan.get("training_plan")
    if tp:
        steps = "".join(f"<li>{e(x)}</li>" for x in tp["round"])
        pre = "".join(f"<li>{e(x)}</li>" for x in tp["before_round_1"])
        body += card("Training plan", f'<p>{e(tp["approach"])}</p><h2>Each round</h2><ol>{steps}</ol>'
                     f'<div class="kv"><span>Rounds</span><span>{e(tp["rounds"])}</span>'
                     f'<span>GPU schedule</span><span>{e(tp["gpu_schedule"])}</span>'
                     f'<span>Order</span><span>{e(tp["order"])}</span>'
                     f'<span>Time per round</span><span>{e(tp["estimates"])}</span></div>'
                     f'<h2 style="margin-top:12px">Before round 1</h2><ul>{pre}</ul>', wide=True)
    body += card("Shared across all models", f'<div class="kv">' + "".join(
        f"<span>{e(k)}</span><span>{e(v)}</span>" for k, v in plan["shared"]) + "</div>", wide=True)
    body += card("Source", f'<p class="muted">docs/model_plan.json (updated {e(plan["updated"])}); '
                           f'edit that file to change this page.</p>', wide=True)
    return render_page("Model plan: Flipper One assistant", body, back=True)


def ui_meta():
    """Version of the page scripts: a tab whose refresh sees another version reloads once (REFRESH_JS)."""
    import hashlib
    v = hashlib.sha256((CSS + CHART_CSS + CHART_JS + REFRESH_JS).encode()).hexdigest()[:12]
    return f'<meta name="ui-version" content="{v}">'


def render_page(title, body, back=False):
    nav = '<a href="/">all jobs</a> | ' if back else ""
    return ('<!doctype html><html><head><meta charset="utf-8">' + ui_meta() +
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>{e(title)}</title>'
            f'<style>{CSS}{CHART_CSS}</style></head>'
            f'<body><header><h1>{e(title)}</h1><span class="muted">{nav}updated '
            f'{time.strftime("%H:%M:%S")}, refreshes every 30 s</span></header>'
            f'<main>{body}</main>{CHART_JS}{REFRESH_JS}</body></html>')


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        time.tzset()  # pick up system timezone changes without a restart
        if self.path.startswith("/heartbeat"):  # for the other cluster managers (scripts/mesh.py)
            try:
                body = (ROOT / "runs/cluster/heartbeat.json").read_bytes()
            except OSError:
                body = b"{}"
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        s = collect()
        if self.path.startswith("/models"):
            body, ctype = render_models().encode(), "text/html; charset=utf-8"
        elif self.path.startswith("/evals"):
            body, ctype = render_evals().encode(), "text/html; charset=utf-8"
        elif self.path.startswith("/job/"):
            parts = self.path.split("/job/", 1)[1].strip("/").split("/")
            body = (render_job(s, parts[1], machine=parts[0]) if len(parts) == 2 else render_job(s, parts[0])).encode()
            ctype = "text/html; charset=utf-8"
        elif self.path.startswith("/json"):
            body, ctype = json.dumps(s, default=str, indent=1).encode(), "application/json"
        else:
            body, ctype = render(s).encode(), "text/html; charset=utf-8"
        if ctype.startswith("text/html"):
            body = body.replace(b"<table>", b'<div class="tw"><table>').replace(b"<table ", b'<div class="tw"><table ')
            body = body.replace(b"</table>", b"</table></div>")
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8099)
    ap.add_argument("--bind", default="127.0.0.1",
                    help="comma-separated addresses to serve on; 'tailnet' = this machine's tailnet address")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--jobs-json", action="store_true", help="print this machine's job list (for another dashboard)")
    a = ap.parse_args()
    if a.jobs_json:
        print(json.dumps(jobs(), default=str))
        return
    if a.once:
        print(json.dumps(collect(), default=str, indent=1)[:6000])
        return
    threading.Thread(target=sampler, daemon=True).start()
    threading.Thread(target=mirror_loop, daemon=True).start()
    addrs = []
    for b in a.bind.replace("\\", "").split(","):  # a unit file once passed "127.0.0.1\\,tailnet"
        if b == "tailnet":
            ip = sh("tailscale", "ip", "-4").strip().splitlines()
            if ip:
                addrs.append(ip[0])
        elif b:
            addrs.append(b)
    servers = [ThreadingHTTPServer((h, a.port), Handler) for h in dict.fromkeys(addrs or ["127.0.0.1"])]
    for srv in servers[1:]:
        threading.Thread(target=srv.serve_forever, daemon=True).start()
    servers[0].serve_forever()


if __name__ == "__main__":
    main()
