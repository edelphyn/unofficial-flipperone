#!/usr/bin/env python3
"""A small cluster scheduler for the project's machines: one queue, jobs go where they finish first.

Nodes: this machine plus the workers in scripts/remote/machines.json (private), each with its
capabilities ("caps": accelerator, CPU architecture, memory, measured speed per slot).
Queue: release/queue.json, one entry per job, with only its real dependencies.

Every minute (scripts/jobctl.sh start scheduler -- envs/train/bin/python scripts/cluster.py):
  * finished / stopped jobs are noticed from their job state and log (a "done ..." last line = done);
  * pending jobs are planned in queue order with list scheduling: for each eligible node, the job's
    finish time = when that node's slot is free (running and already-planned jobs) + its work at that
    node's speed (+ a model download if the node lacks the model); the earliest finish wins. A job is
    eligible on a node if the node has the accelerator / architecture it needs, enough memory next to
    whatever else runs there, and enough GPU memory;
  * a planned job whose node is free right now is started there (files it needs are copied first);
  * models a planned job needs are downloaded ahead of time on its planned node, as download jobs;
  * planned (not started) jobs are re-planned every cycle, so they move freely; a running job stays
    where it is (moving one is a deliberate decision, made by hand).
Writes runs/cluster/state.json for the dashboard's cluster view.

  envs/train/bin/python scripts/cluster.py [--once] [--dry-run]
"""
import argparse
import json
import shlex
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
QUEUE = ROOT / "release/queue.json"
MACHINES = ROOT / "scripts/remote/machines.json"
SSH_CONFIG = ROOT / "scripts/remote/ssh_config"
STATE = ROOT / "runs/cluster/state.json"
DOWNLOAD_H = 0.5  # planning allowance for a model download


def log(msg):
    print(f"[cluster {time.strftime('%a %H:%M')}] {msg}", flush=True)


# --- nodes ------------------------------------------------------------------------------------
def nodes():
    m = json.loads(MACHINES.read_text())
    caps = m.get("caps", {})
    out = {"local": {"label": m.get("local", "this machine"), "ssh": None, "root": str(ROOT), **caps.get("local", {})}}
    for name, cfg in m.get("remote", {}).items():
        out[name] = {"label": cfg.get("label", name), "ssh": cfg["ssh_host"], "root": cfg["root"], **caps.get(name, {})}
    return out


def run_on(node, cmd, timeout=120):
    """Run a shell command in the project folder of a node; (exit code, output)."""
    try:
        if node["ssh"] is None:
            p = subprocess.run(["bash", "-c", cmd], cwd=ROOT, capture_output=True, text=True, timeout=timeout)
        else:
            p = subprocess.run(["ssh", "-F", str(SSH_CONFIG), "-o", "ConnectTimeout=15", node["ssh"],
                                f"cd {node['root']} && {cmd}"], capture_output=True, text=True, timeout=timeout)
        return p.returncode, p.stdout + p.stderr
    except subprocess.TimeoutExpired:
        return 124, "timeout"


def job_active(node, job):
    rc, out = run_on(node, f"scripts/jobctl.sh status {shlex.quote(job)} 2>/dev/null | head -1")
    if rc == 124:
        return None  # unreachable: unknown
    line = out.strip().splitlines()[0] if out.strip() else ""
    return any(w in line for w in (": active", ": activating", ": running", ": reloading"))


def log_after(node, job, offset):
    rc, out = run_on(node, f"tail -c +{int(offset) + 1} logs/jobs/{shlex.quote(job)}.log 2>/dev/null | tail -n 5")
    return out if rc == 0 else ""


def log_size(node, job):
    rc, out = run_on(node, f"wc -c < logs/jobs/{shlex.quote(job)}.log 2>/dev/null || echo 0")
    try:
        return int(out.strip().split()[-1])
    except (ValueError, IndexError):
        return 0


# A model folder counts only when complete: config present, every shard its index names on disk, and no
# download still in progress (partial files written in the last 15 min; older ones are leftovers) (a half-downloaded folder sent Granite to a machine without its weights, 2026-12-06).
COMPLETE = ("cd {p} 2>/dev/null && test -f config.json && test -z \"$(find .cache/huggingface/download -name '*.incomplete' -mmin -15 2>/dev/null | head -1)\" "
            "&& {{ test ! -f model.safetensors.index.json || python3 -c \"import json,os,sys; "
            "m=json.load(open('model.safetensors.index.json'))['weight_map']; "
            "sys.exit(0 if all(os.path.exists(f) for f in set(m.values())) else 1)\"; }}")


def has_paths(node, paths):
    if not paths:
        return True
    rc, _ = run_on(node, " && ".join("( " + COMPLETE.format(p=shlex.quote(p)) + " )" for p in paths))
    return rc == 0


def sync_to(node, files):
    if node["ssh"] is None or not files:
        return True
    p = subprocess.run(["rsync", "-az", "--relative", "-e", f"ssh -F {SSH_CONFIG}", *files,
                        f"{node['ssh']}:{node['root']}/"], cwd=ROOT, capture_output=True, text=True, timeout=3600)
    return p.returncode == 0


# --- planning ---------------------------------------------------------------------------------
def eligible(task, name, node):
    need = task.get("needs", {})
    if task.get("pin") and task["pin"] != name:
        return False
    if need.get("accel") and node.get("accel") not in need["accel"]:
        return False
    if need.get("arch") and node.get("arch") != need["arch"]:
        return False
    if need.get("gpu_mem_gb", 0) > node.get("gpu_mem_gb", 0):
        return False
    if task.get("mem_gb", 0) > node.get("mem_gb", 0):
        return False
    slot = task.get("slot", "gpu")
    return node.get("speed", {}).get(slot, 0) > 0


def remaining_h(task, node):
    """Hours left for a running job (scripts/eta.py on its node, the same estimate the dashboard shows):
    training = steps left x measured time per step + the steps after training; otherwise the planning
    estimate minus the time it has run (a progress bar's stage time is a floor)."""
    rc, out = run_on(node, f"python3 scripts/eta.py {shlex.quote(task.get('run_dir') or 'runs/-')} "
                           f"logs/jobs/{shlex.quote(task['id'])}.log 2>/dev/null")
    st = {}
    try:
        st = json.loads(out.strip().splitlines()[-1])
    except (ValueError, IndexError):
        pass
    if st.get("hours_left") is not None:
        dl = st.get("download")
        task["progress"] = (f"{dl['done_gb']:.0f}/{dl['total_gb']:.0f} GB" if dl else f"step {st['step']}/{st['max_steps']}")
        task["eta_kind"] = "measured"
        return st["hours_left"] + task.get("tail_h", 0)
    bar = st.get("bar") or {}
    if bar:
        task["progress"] = " ".join(x for x in (bar.get("tag"), bar.get("label")) if x) + f" {bar['n']}/{bar['total']}"
    task["eta_kind"] = "estimate"
    sp = node.get("speed", {}).get(task.get("slot", "gpu"), 1) or 1
    el = (time.time() - task.get("started_ts", time.time())) / 3600
    floor = bar.get("left_h") or 0.25 if not str(bar.get("label", "")).startswith("Fetching") else 0.1
    return max(floor, task.get("hours", 1) / sp - el)


def plan(q, ns, now):
    """List scheduling with reservations. Returns {job: (node, start, finish, note)}."""
    free = {n: {} for n in ns}           # node -> slot -> time free
    mem = {n: [] for n in ns}            # node -> [(mem_gb, end)]
    finish = {}
    for t in q["tasks"]:
        if t["state"] == "running":
            n = t["node"]
            end = now + 3600 * t.get("remaining_h", 1)
            slot = t.get("slot", "gpu")
            free[n][slot] = max(free[n].get(slot, now), end)
            mem[n].append((t.get("mem_gb", 0), end))
            finish[t["id"]] = end
        elif t["state"] == "done":
            finish[t["id"]] = now
    out = {}
    # queue order, but a job is planned only after the jobs it waits for (several passes)
    todo = [t for t in q["tasks"] if t["state"] == "pending"]
    order, progress = [], True
    while todo and progress:
        progress = False
        for t in list(todo):
            if all(d in finish or d in {o["id"] for o in order} for d in t.get("after", [])):
                order.append(t)
                todo.remove(t)
                progress = True
    for t in todo:  # waits for something that is neither running, done nor planned (e.g. a stopped job)
        deps = t.get("after", [])
        out[t["id"]] = (None, None, None, "waits for " + ", ".join(d for d in deps if d not in finish))
    for t in order:
        deps = t.get("after", [])
        if any(d not in finish for d in deps):
            out[t["id"]] = (None, None, None, "waits for " + ", ".join(d for d in deps if d not in finish))
            continue
        ready_at = max([finish[d] for d in deps] + [now])
        best = None
        for n, node in ns.items():
            if not eligible(t, n, node) or (node.get("_unreachable")):
                continue
            slot = t.get("slot", "gpu")
            start = max(ready_at, free[n].get(slot, now))
            if t.get("exclusive_with"):  # e.g. the Mac's macOS side needs its Linux VM idle
                for other in t["exclusive_with"]:
                    start = max([start] + list(free.get(other, {}).values()))
            budget = node.get("mem_gb", 0)
            used = sorted(mem[n], key=lambda x: x[1])
            while sum(g for g, e in used if e > start) + t.get("mem_gb", 0) > budget and used:
                start = max(start, min(e for g, e in used if e > start))
                if all(e <= start for g, e in used):
                    break
            dl = 0 if node.get("_has", {}).get(t["id"], True) else DOWNLOAD_H * 3600
            end = start + dl + 3600 * t.get("hours", 1) / node["speed"][slot]
            if best is None or end < best[2]:
                best = (n, start, end, "")
        if best is None:
            out[t["id"]] = (None, None, None, "no eligible node")
            continue
        n, start, end, _ = best
        slot = t.get("slot", "gpu")
        free[n][slot] = end
        mem[n].append((t.get("mem_gb", 0), end))
        finish[t["id"]] = end
        out[t["id"]] = best
    return out


# --- one cycle --------------------------------------------------------------------------------
def cycle(dry=False):
    q = json.loads(QUEUE.read_text())
    ns = nodes()
    now = time.time()
    by_id = {t["id"]: t for t in q["tasks"]}
    # 1. running and download jobs: still going?
    for t in q["tasks"] + q.setdefault("downloads", []):
        if t["state"] != "running":
            continue
        node = ns[t["node"]]
        act = job_active(node, t["id"])
        if act is None:
            node["_unreachable"] = True
            continue
        if act:
            if t in q["tasks"]:
                t["remaining_h"] = round(remaining_h(t, node), 2)
            continue
        rc_w, _ = run_on(node, f"test -f logs/jobs/{shlex.quote(t['id'])}.wanted")
        if rc_w == 0:  # still wanted: it is between a restart and its next start (or comes back at boot)
            continue
        tail = log_after(node, t["id"], t.get("log_offset", 0))
        done = any(l.startswith(t.get("done_marker", "done ")) for l in tail.splitlines()[-3:])
        t["state"] = "done" if done else "stopped"
        t["ended"] = time.strftime("%Y-%m-%d %H:%M")
        log(f"{t['id']} on {t['node']}: {t['state']}" + ("" if done else f" (last: {tail.strip().splitlines()[-1][:120] if tail.strip() else '-'})"))
    # 2. which planned nodes already have the models a job needs
    pl = plan(q, ns, now)
    for t in q["tasks"]:
        p = pl.get(t["id"])
        if t["state"] == "pending" and p and p[0]:
            paths = [m["path"] for m in t.get("models", [])]
            ns[p[0]].setdefault("_has", {})[t["id"]] = has_paths(ns[p[0]], paths)
    pl = plan(q, ns, now)
    # 3. start what can start now; download ahead for what is planned
    busy_dl = {d["node"] for d in q["downloads"] if d["state"] == "running"}
    for t in q["tasks"]:
        if t["state"] != "pending":
            continue
        n, start, end, note = pl.get(t["id"], (None, None, None, ""))
        t["plan"] = {"node": n, "start": start and time.strftime("%a %H:%M", time.localtime(start)),
                     "finish": end and time.strftime("%a %H:%M", time.localtime(end)), "note": note}
        if not n:
            continue
        node = ns[n]
        missing = [m for m in t.get("models", []) if not has_paths(node, [m["path"]])]
        if missing:
            m = missing[0]
            did = f"download-{Path(m['path']).name.lower()}"
            if n not in busy_dl and not any(d["id"] == did and d["node"] == n and d["state"] == "running"
                                            for d in q["downloads"]):
                cmd = (f"{node.get('python', 'envs/train/bin/python')} scripts/fetch_model.py {shlex.quote(m['repo'])} "
                       f"--rev {shlex.quote(m.get('rev') or '')} --dir {shlex.quote(m['path'])}")
                log(f"{did} on {n} (for {t['id']})")
                if not dry:
                    off = log_size(node, did)
                    rc, out = run_on(node, f"scripts/jobctl.sh start {did} -- bash -c {shlex.quote(cmd)}")
                    if rc == 0:
                        q["downloads"].append({"id": did, "node": n, "state": "running", "for": t["id"],
                                               "log_offset": off, "started": time.strftime("%Y-%m-%d %H:%M"),
                                               "done_marker": "done download"})
                        busy_dl.add(n)
            t["plan"]["note"] = "downloading its model" if n in busy_dl else "needs a model download"
            continue
        if start > now + 60 or any(by_id[d]["state"] != "done" for d in t.get("after", [])):
            continue
        log(f"start {t['id']} on {n} (planned finish {t['plan']['finish']})")
        if dry:
            continue
        if not sync_to(node, t.get("sync", [])):
            log(f"{t['id']}: copying its files to {n} failed; retrying next cycle")
            continue
        off = log_size(node, t["id"])
        rc, out = run_on(node, f"scripts/jobctl.sh start {t['id']} -- {t['cmd']}")
        if rc != 0:
            log(f"{t['id']}: start failed on {n}: {out.strip()[-200:]}")
            continue
        t.update(state="running", node=n, log_offset=off, started=time.strftime("%Y-%m-%d %H:%M"),
                 started_ts=time.time())
        t.pop("plan", None)
    q["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    if not dry:
        QUEUE.write_text(json.dumps(q, indent=1))
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps({
        "updated": q["updated"],
        "nodes": {n: {k: v for k, v in d.items() if k not in ("ssh", "root", "_has")} for n, d in ns.items()},
        "tasks": q["tasks"], "downloads": q["downloads"][-20:]}, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--every", type=int, default=60)
    a = ap.parse_args()
    while True:
        try:
            cycle(dry=a.dry_run)
        except Exception as e:  # noqa: BLE001 (keep scheduling; the next cycle retries)
            log(f"cycle failed: {type(e).__name__}: {e}")
        if a.once or a.dry_run:
            return
        time.sleep(a.every)


if __name__ == "__main__":
    main()
