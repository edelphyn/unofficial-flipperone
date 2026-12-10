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
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
QUEUE = ROOT / "release/queue.json"
STATE = ROOT / "runs/cluster/state.json"
DOWNLOAD_H = 0.5  # planning allowance for a model download
FAILOVER_S = 20 * 60  # a running job's machine unreachable this long: the job moves elsewhere
HOLD = ROOT / "runs/cluster/hold_failover_until"  # epoch seconds: machines are being moved, don't move jobs before


def failover_s():
    """FAILOVER_S, or effectively never while a hold is set (the user is moving the machines; they come back
    on their own and resume from their checkpoints)."""
    try:
        if time.time() < float(HOLD.read_text().strip()):
            return float("inf")
    except (OSError, ValueError):
        pass
    return FAILOVER_S


def log(msg):
    print(f"[cluster {time.strftime('%a %H:%M')}] {msg}", flush=True)


def alert(subject, body):
    """E-mail to the phone + desktop notification (scripts/notify.py); never fails the cycle."""
    try:
        import notify
        notify.send(subject, body)
    except Exception as e:  # noqa: BLE001
        log(f"alert not sent: {type(e).__name__}: {e}")


# --- nodes (scripts/mesh.py: one name per machine, the same everywhere) --------------------------------
import mesh  # noqa: E402
import public_status  # noqa: E402
from mesh import nodes, run_on  # noqa: E402,F401


def job_active(node, job):
    cmd = f"scripts/jobctl.sh status {shlex.quote(job)} 2>/dev/null | head -1; echo __answered__"
    rc, out = run_on(node, cmd)
    if rc in (124, 255) or "__answered__" not in out:
        # one dropped answer (a busy machine, a relay hiccup) is not an outage: ask once more first
        rc, out = run_on(node, cmd)
    if rc in (124, 255) or "__answered__" not in out:
        return None  # unreachable (timeout, or SSH refused / failed): unknown, NOT stopped
    out = out.replace("__answered__", "")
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
    return mesh.push(node, files)


# --- checkpoint copies: a long job's progress survives its machine -----------------------------------
CKPT = ROOT / "runs/cluster/checkpoints.json"  # job -> newest checkpoint copied off its machine
_ckpt_busy = threading.Lock()
NEWEST_DONE = ("python3 -c \"import glob,os,re,sys,time; d=sys.argv[1]; "
               "c=[x for x in glob.glob(d+'/checkpoint-*') if os.path.exists(x+'/trainer_state.json') "
               "and time.time()-max(os.path.getmtime(os.path.join(r,f)) for r,_,fs in os.walk(x) for f in fs)>60]; "
               "c.sort(key=lambda x:int(re.sub(r'\\D','',os.path.basename(x)) or 0)); print(os.path.basename(c[-1]) if c else '')\" ")
PRUNE = ("python3 -c \"import glob,os,re,shutil,sys; c=sorted([x for x in glob.glob(sys.argv[1]+'/checkpoint-*') if os.path.exists(x+'/trainer_state.json')], "
         "key=lambda x:int(re.sub(r'\\D','',x.rsplit('/',1)[-1]) or 0)); [shutil.rmtree(x) for x in c[:-2]]\" ")


def ckpt_files(t):
    """The files that carry a job's progress to a new machine (only a checkpoint copied for this job)."""
    try:
        name = json.loads(CKPT.read_text()).get(t["id"])
    except (OSError, ValueError):
        name = None
    rd = t.get("run_dir")
    if not (name and rd and (ROOT / rd / name).is_dir()):
        return []
    return [f"{rd}/{name}"] + [f"{rd}/{f}" for f in ("status.json", "metrics.jsonl") if (ROOT / rd / f).exists()]


def copy_checkpoints(tasks, ns):
    """Leader, in the background: the newest finished checkpoint of every running training job goes to
    this machine and to the first two other managers' machines (old copies there pruned to the last 2)."""
    if not _ckpt_busy.acquire(blocking=False):
        return
    try:
        try:
            done = json.loads(CKPT.read_text())
        except (OSError, ValueError):
            done = {}
        for t in tasks:
            rd, n = t.get("run_dir"), t.get("node")
            if t.get("state") != "running" or not rd or n not in ns:
                continue
            rc, out = run_on(ns[n], NEWEST_DONE + shlex.quote(rd), timeout=60)
            newest = out.strip().splitlines()[-1] if rc == 0 and out.strip() else ""
            if not newest.startswith("checkpoint-") or newest == done.get(t["id"]):
                continue
            files = [f"{rd}/{newest}", f"{rd}/status.json", f"{rd}/metrics.jsonl"]
            if not mesh.pull(ns[n], files, timeout=3600):
                log(f"checkpoint copy: {t['id']} {newest} from {n} failed; retrying next cycle")
                continue
            keepers = [m for m in mesh.managers() if m != n][:2]
            for k in keepers:
                if ns[k]["ssh"] is not None:
                    mesh.push(ns[k], files, timeout=3600)
                run_on(ns[k], PRUNE + shlex.quote(rd), timeout=120)
            if ns[n]["ssh"] is not None and mesh.me() not in keepers:
                run_on({"ssh": None}, PRUNE + shlex.quote(rd))
            done[t["id"]] = newest
            CKPT.write_text(json.dumps(done, indent=1))
            log(f"checkpoint copy: {t['id']} {newest} from {n} -> {', '.join(keepers)}")
    except Exception as e:  # noqa: BLE001
        log(f"checkpoint copy failed: {type(e).__name__}: {e}")
    finally:
        _ckpt_busy.release()


# --- planning ---------------------------------------------------------------------------------
def eligible(task, name, node):
    need = task.get("needs", {})
    if task.get("pin") and task["pin"] != name:
        return False
    if name in task.get("avoid", []):  # its machine died while running it (it resumes elsewhere)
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


def idle_blockers(task, tasks, ns):
    """Jobs that must finish before a task with "idle_nodes" may start (Delphyn Ultra, user 2026-12-07: only once
    the Mac Studio has nothing else it could possibly do for the 12 Flipper One models): every other running or
    pending job that runs on, is planned on, or could run on one of those machines, and every stopped job pinned to
    one of them (unfinished work for that machine: a VM crash leaves its job "stopped", and Delphyn Ultra once
    started at that moment, 2026-12-07). Held (v0.2) jobs don't count, nor other idle_nodes jobs (the Ultras order
    themselves with "after")."""
    idle = task.get("idle_nodes") or []
    return [o["id"] for o in tasks
            if o is not task and not o.get("idle_nodes")
            and ((o["state"] in ("running", "pending")
                  and (o.get("node") in idle or (o.get("plan") or {}).get("node") in idle
                       or any(n in ns and eligible(o, n, ns[n]) for n in idle)))
                 or (o["state"] == "stopped" and o.get("pin") in idle))]


def deps_of(task, tasks, ns):
    return list(task.get("after", [])) + idle_blockers(task, tasks, ns)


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
    busy = {n: {} for n in ns}           # node -> slot -> [(start, end)] reserved
    mem = {n: [] for n in ns}            # node -> [(mem_gb, start, end)]
    finish = {}
    for t in q["tasks"]:
        if t["state"] == "running":
            n = t["node"]
            end = now + 3600 * t.get("remaining_h", 1)
            slot = t.get("slot", "gpu")
            if t.get("trained"):  # training is over; its tail (merge, GGUF, upload) leaves the GPU free
                mem[n].append((t.get("tail_mem_gb", 30), now, end))
            else:
                busy[n].setdefault(slot, []).append((now, end))
                mem[n].append((t.get("mem_gb", 0), now, end))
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
            if all(d in finish or d in {o["id"] for o in order} for d in deps_of(t, q["tasks"], ns)):
                order.append(t)
                todo.remove(t)
                progress = True
    for t in todo:  # waits for something that is neither running, done nor planned (e.g. a stopped job)
        deps = deps_of(t, q["tasks"], ns)
        out[t["id"]] = (None, None, None, "waits for " + ", ".join(d for d in deps if d not in finish))
    for t in order:
        deps = deps_of(t, q["tasks"], ns)
        if any(d not in finish for d in deps):
            out[t["id"]] = (None, None, None, "waits for " + ", ".join(d for d in deps if d not in finish))
            continue
        ready_at = max([finish[d] for d in deps] + [now])
        best = None
        for n, node in ns.items():
            # paused_nodes (queue.json): the user took the machine out of service; nothing new starts there
            if not eligible(t, n, node) or node.get("_unreachable") or n in q.get("paused_nodes", []):
                continue
            slot = t.get("slot", "gpu")
            dl = 0 if node.get("_has", {}).get(t["id"], True) else DOWNLOAD_H * 3600
            dur = dl + 3600 * t.get("hours", 1) / node["speed"][slot]
            start = ready_at
            if t.get("exclusive_with"):  # e.g. the Mac's macOS side needs its Linux VM idle
                for other in t["exclusive_with"]:
                    start = max([start] + [e for iv in busy.get(other, {}).values() for _, e in iv])
            budget = node.get("mem_gb", 0)
            for _ in range(50):  # the earliest start with the slot free for the whole job and memory to spare
                s0 = start
                for b0, b1 in sorted(busy[n].get(slot, [])):  # fill a gap before a later reservation if it fits
                    if start < b1 and start + dur > b0:
                        start = b1
                # only reservations that overlap this job's run count (not ones that start after it ends)
                used = [(g, e) for g, b, e in mem[n] if e > start and b < start + dur]
                if used and sum(g for g, _ in used) + t.get("mem_gb", 0) > budget:
                    start = min(e for _, e in used)
                if start == s0:
                    break
            end = start + dur
            if best is None or end < best[2]:
                best = (n, start, end, "")
        if best is None:
            out[t["id"]] = (None, None, None, "no eligible node")
            continue
        n, start, end, _ = best
        slot = t.get("slot", "gpu")
        busy[n].setdefault(slot, []).append((start, end))
        mem[n].append((t.get("mem_gb", 0), start, end))
        finish[t["id"]] = end
        out[t["id"]] = best
    return out


# --- one cycle --------------------------------------------------------------------------------
def merge_write(q, start, mtime):
    """Write the queue without losing edits made to the file while this cycle ran (a cycle can spend an hour
    copying files): if the file changed, start from it and replay only what this cycle changed, field by field."""
    if QUEUE.stat().st_mtime != mtime:
        disk = json.loads(QUEUE.read_text())
        for kind in ("tasks", "downloads"):
            was = {t["id"]: t for t in start.get(kind, [])}
            mine = {t["id"]: t for t in q.get(kind, [])}
            for t in disk.get(kind, []):
                a, b = was.get(t["id"], {}), mine.get(t["id"])
                if b is None:
                    continue
                for k in set(a) | set(b):
                    if a.get(k) != b.get(k):
                        if k in b:
                            t[k] = b[k]
                        else:
                            t.pop(k, None)
        for k in ("updated", "epoch", "down"):
            if k in q:
                disk[k] = q[k]
        q = disk
        log("queue file was edited during this cycle: merged")
    QUEUE.write_text(json.dumps(q, indent=1))
    return q


def cycle(dry=False):
    mtime = QUEUE.stat().st_mtime
    q = json.loads(QUEUE.read_text())
    start = json.loads(json.dumps(q))
    ns = nodes()
    now = time.time()
    by_id = {t["id"]: t for t in q["tasks"]}
    # attached devices (machines.json caps "probe", e.g. the Tiiny on the Mac): what the device reports, for the dashboard
    for n, node in ns.items():
        if node.get("probe"):
            rc, out = run_on(node, node["probe"], timeout=20)
            try:
                ms = [d.get("id") for d in json.loads(out.strip().splitlines()[-1]).get("data", [])]
                node["_status"] = ("loaded: " + ", ".join(ms)) if ms else "no model loaded"
            except (ValueError, IndexError, AttributeError):
                node["_status"] = "device not answering"
    # 1. running and download jobs: still going?
    for t in q["tasks"] + q.setdefault("downloads", []):
        if t["state"] != "running":
            continue
        node = ns[t["node"]]
        act = job_active(node, t["id"])
        if act is None:
            node["_unreachable"] = True
            down = q.setdefault("down", {}).setdefault(t["node"], now)
            if t in q["tasks"] and now - down > failover_s() and not dry and mesh.confirm_down(t["node"], ns):
                # its machine is gone: run it elsewhere from the newest copied checkpoint
                log(f"{t['id']}: {t['node']} unreachable for {(now - down) / 60:.0f} min; moving it")
                alert(f"{t['id']} moved: {node['label'].split(' (')[0]} is not answering",
                      f"{t['node']} has not answered for {(now - down) / 60:.0f} min. {t['id']} goes back in the "
                      f"queue and resumes on another machine from its newest copied checkpoint "
                      f"({t.get('ckpt_copied') or 'none copied: it starts over'}).")
                t.setdefault("avoid", []).append(t["node"])
                t["orphan"] = t["node"]
                t["state"] = "pending"
                for k in ("node", "log_offset", "started", "started_ts", "progress", "remaining_h"):
                    t.pop(k, None)
            continue
        q.setdefault("down", {}).pop(t["node"], None)
        if act:
            if t in q["tasks"]:
                t["remaining_h"] = round(remaining_h(t, node), 2)
                # user 2026-12-06: the next GPU job starts when the GPU is free, not when the release is
                rd = t.get("run_dir")
                if rd and t.get("slot", "gpu") == "gpu" and not t.get("trained"):
                    rc_d, _ = run_on(node, f"test -f {shlex.quote(rd)}/DONE")
                    if rc_d == 0:
                        t["trained"] = True
                        log(f"{t['id']} on {t['node']}: training finished; the GPU is free for the next job")
            continue
        j = shlex.quote(t["id"])
        # still wanted: between a retry and its next start (jobwrap retries within 90 s) or coming back at
        # boot. A mark whose log hasn't moved for 20 min is a leftover (an older wrapper that didn't clear
        # it): Dory sat "running" 2 h after it ended that way (2026-12-06).
        rc_w, _ = run_on(node, f"test -f logs/jobs/{j}.wanted && test -n \"$(find logs/jobs/{j}.log -mmin -20 2>/dev/null)\"")
        if rc_w == 0:
            continue
        run_on(node, f"rm -f logs/jobs/{j}.wanted")
        tail = log_after(node, t["id"], t.get("log_offset", 0))
        last = tail.splitlines()[-3:]
        # the release scripts print "done <step>" even after a step failed (rkllm-gemma segfaulted in its
        # export and was taken as done, 2026-12-06): a FAILED or nonzero exit line next to it means stopped
        done = (any(l.startswith(t.get("done_marker", "done ")) for l in last)
                and not any(public_status.failed_line(l) for l in last))
        t["state"] = "done" if done else "stopped"
        t["ended"] = time.strftime("%Y-%m-%d %H:%M")
        log(f"{t['id']} on {t['node']}: {t['state']}" + ("" if done else f" (last: {tail.strip().splitlines()[-1][:120] if tail.strip() else '-'})"))
        if not dry and not (done and t["id"].startswith("download-")):  # phone alert (downloads: failures only)
            last = tail.strip().splitlines()[-1][:300] if tail.strip() else "-"
            alert(f"{t['id']} {'finished' if done else 'STOPPED'} on {node['label'].split(' (')[0]}",
                  f"{t['id']} on {node['label']}: {'done' if done else 'stopped without finishing'}.\nLast log line: {last}")
    # 1a. finished evaluations: keep their headline scores in the state (it reaches every manager, and the
    # public page shows them). Fine-tune and untouched base, from runs/eval/v0.1-<model>-<variant>/report.json.
    for t in q["tasks"]:
        is_eval = t["id"].startswith("eval-") or t.get("eval_models")  # release-ultra evaluates inside its release
        if is_eval and t["state"] == "done" and "scores" not in t and t.get("node") in ns:
            got = eval_scores(ns[t["node"]], t.get("eval_models") or [t["id"][5:]])
            if got:
                t["scores"] = got
                log(f"{t['id']}: scores recorded {got}")
    # 1b. a job moved away from a machine that died: stop the old copy when that machine is back
    for t in q["tasks"]:
        o = t.get("orphan")
        if not o or dry:
            continue
        rc, _ = run_on(ns[o], f"scripts/jobctl.sh stop {shlex.quote(t['id'])} >/dev/null 2>&1; true", timeout=60)
        if rc == 0:
            log(f"{t['id']}: {o} is back; its old copy there is stopped")
            alert(f"{ns[o]['label'].split(' (')[0]} is back",
                  f"The old copy of {t['id']} on {o} was stopped (the job continues where it was moved).")
            t.pop("orphan")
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
                     "finish": end and time.strftime("%a %H:%M", time.localtime(end)), "finish_ts": end, "note": note}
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
        if start > now + 60 or any(by_id[d]["state"] != "done" for d in deps_of(t, q["tasks"], ns)):
            continue
        # "after_started" (user, 2026-12-10: train v0.2 smallest tier first): may start only once each of these jobs
        # has started (running or done), so a larger tier never starts ahead of a smaller one, yet no machine idles
        waiting = [d for d in t.get("after_started", []) if by_id.get(d, {}).get("state") not in ("running", "done")]
        if waiting:
            t["plan"]["note"] = "waits until these have started: " + ", ".join(waiting[:4]) + (" ..." if len(waiting) > 4 else "")
            continue
        # hard rule (2026-12-09): never start on a slot a running job still holds, whatever the estimates say.
        # A progress bar's ETA can read "under a minute" while the last items still run: v02-bake-style-gptoss
        # started on the Spark's GPU beside Gemma's run and the memory guard had to kill it.
        holder = next((o["id"] for o in q["tasks"] if o["state"] == "running" and o.get("node") == n
                       and o.get("slot", "gpu") == t.get("slot", "gpu") and not o.get("trained")), None)
        if holder:
            t["plan"]["note"] = f"waits for {holder} to free the {t.get('slot', 'gpu')} slot"
            continue
        log(f"start {t['id']} on {n} (planned finish {t['plan']['finish']})")
        if dry:
            continue
        extra = ckpt_files(t) if node["ssh"] is not None else []
        if not sync_to(node, t.get("sync", []) + extra):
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
        q = merge_write(q, start, mtime)
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps({
        "updated": q["updated"], "leader": mesh.me(), "epoch": q.get("epoch", 0),
        "nodes": {n: {k: v for k, v in d.items() if k not in ("ssh", "root", "_has", "probe")} for n, d in ns.items()},
        "tasks": q["tasks"], "downloads": q["downloads"][-20:]}, indent=1))


PUBLIC = [None]  # the running public page update, if any



def eval_scores(node, models):
    """{model: {"finetune"|"base": {"tools": right-tool share, "commands": right-program share}}}, or {}."""
    code = ("import json,sys\nout={}\nfor m in sys.argv[1:]:\n for v in ('finetune','base'):\n  try:\n"
            "   r=json.load(open(f'runs/eval/v0.1-{m}-{v}/report.json'))\n"
            "   out.setdefault(m,{})[v]={'tools':r['tools']['overall']['tool_match'],'commands':r['cmdbench']['all']['exe_match']}\n"
            "  except (OSError,KeyError,ValueError): pass\nprint(json.dumps(out))")
    rc, out = run_on(node, f"python3 -c {shlex.quote(code)} {' '.join(shlex.quote(m) for m in models)}")
    try:
        got = json.loads(out.strip().splitlines()[-1]) if rc == 0 and out.strip() else {}
    except ValueError:
        return {}
    return {m: v for m, v in got.items() if "finetune" in v and "base" in v}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--every", type=int, default=60)
    a = ap.parse_args()
    if a.once or a.dry_run:
        cycle(dry=a.dry_run)
        return
    me, role, n = mesh.me(), None, 0
    code_mtime = Path(__file__).stat().st_mtime
    hb = {"role": "starting", "epoch": 0}

    def beat():  # every 30 s, so a long cycle never looks like a dead manager
        while True:
            try:
                mesh.write_heartbeat(hb["role"], hb["epoch"])
            except OSError:
                pass
            time.sleep(30)
    threading.Thread(target=beat, daemon=True).start()
    while True:
        try:
            new_role, other = mesh.decide(role)
            q = json.loads(QUEUE.read_text())
            if new_role == "leader" and role != "leader":
                ns = nodes()
                best = mesh.newest_queue(ns)
                if best and best[2] != me and best[:2] > (q.get("epoch", 0), q.get("updated", "")):
                    log(f"taking the newest queue from {best[2]} (epoch {best[0]})")
                    mesh.pull(ns[best[2]], [f for f in mesh.SHARED if f != "runs/cluster/state.json"] + ["runs/cluster/checkpoints.json"])
                    q = json.loads(QUEUE.read_text())
                q["epoch"] = max(q.get("epoch", 0), best[0] if best else 0) + 1
                QUEUE.write_text(json.dumps(q, indent=1))
                log(f"leading the cluster (epoch {q['epoch']})")
                if me != mesh.managers()[0]:
                    alert(f"{me} is now managing the cluster",
                          f"The managers above it ({', '.join(mesh.managers()[:mesh.managers().index(me)])}) are not "
                          "answering. Jobs continue; jobs on a machine that stays unreachable for 20 min move elsewhere.")
            elif new_role != role:
                log(f"{new_role}" + (f" ({other} {'leads' if new_role == 'follower' else 'leads below: waiting one cycle for it to step down'})" if other else ""))
            role = new_role
            hb.update(role=role, epoch=q.get("epoch", 0))
            mesh.write_heartbeat(role, q.get("epoch", 0))
            if role == "leader":
                cycle()
                ns = nodes()
                q = json.loads(QUEUE.read_text())
                threading.Thread(target=copy_checkpoints, args=(q["tasks"], ns), daemon=True).start()
                # the public status page, every cycle: it publishes itself at most every 6 min (GitHub Pages
                # allows ~10 builds an hour) and only where its publishing repo is set up
                if PUBLIC[0] is None or PUBLIC[0].poll() is not None:
                    PUBLIC[0] = subprocess.Popen([sys.executable, str(ROOT / "scripts/public_status.py"), "--push"],
                                                 cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                bad = mesh.replicate(ns, code=(n % 10 == 0))
                if bad and n % 10 == 0:
                    log(f"copy of the cluster files did not reach: {', '.join(bad)}")
                n += 1
        except Exception as e:  # noqa: BLE001 (keep scheduling; the next cycle retries)
            log(f"cycle failed: {type(e).__name__}: {e}")
        time.sleep(a.every)
        if Path(__file__).stat().st_mtime != code_mtime:  # new code arrived (the leader copies it): reload
            log("code changed; restarting")
            os.execv(sys.executable, [sys.executable, *sys.argv])


if __name__ == "__main__":
    main()
