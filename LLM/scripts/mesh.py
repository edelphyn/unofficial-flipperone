#!/usr/bin/env python3
"""The machines as one cluster that survives losing any one of them.

Every machine has one name everywhere (scripts/remote/machines.json, private: "nodes"), knows which one
it is (~/.config/flipper/node) and reaches the others by those names (its own SSH config in
scripts/remote). The cluster manager (scripts/cluster.py) runs on every machine listed in "managers";
exactly one leads:

  * the leader is the first manager in that list whose heartbeat (runs/cluster/heartbeat.json, written
    every cycle) is fresh; a manager counts as gone only if neither this machine nor any other manager
    it can reach still sees a fresh heartbeat from it (so a broken link between two machines doesn't
    make two leaders);
  * a manager that becomes leader first announces itself ("claiming") for one cycle, so a lower one
    that led meanwhile steps down, then takes the newest queue any manager holds and leads;
  * the leader copies the queue, cluster state and incident log to every manager each cycle, the code
    (scripts/) when it changed, and the newest checkpoint of every running training job to two
    other managers' machines, so a job can resume elsewhere if its machine dies.

  python3 scripts/mesh.py            # this machine's view: who it is, who leads, who answers
"""
import json
import os
import shlex
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MACHINES = ROOT / "scripts/remote/machines.json"
HEARTBEAT = ROOT / "runs/cluster/heartbeat.json"
FRESH_S = 240  # a heartbeat older than this is stale (the manager cycles every 60 s)
NODE_FILE = Path.home() / ".config/flipper/node"


def config():
    return json.loads(MACHINES.read_text())


def me():
    try:
        return NODE_FILE.read_text().strip()
    except OSError:
        return "z13"  # the original setup machine


def ssh_config():
    n = me()
    return ROOT / "scripts/remote" / ("ssh_config" if n == "z13" else f"ssh_config.{n}")


def nodes():
    """name -> {label, ssh (None for this machine), root, caps...} for every machine of the cluster."""
    m, self_name = config(), me()
    out = {}
    for name, cfg in m["nodes"].items():
        local = name == self_name
        out[name] = {"label": cfg.get("label", name), "ssh": None if local else cfg["ssh_host"],
                     "root": str(ROOT) if local else cfg["root"], "tailnet": cfg.get("tailnet"),
                     **m.get("caps", {}).get(name, {})}
    return out


def view():
    """The shape the dashboard uses: this machine as "local", the others under "remote"."""
    m, self_name = config(), me()
    return {"self": self_name, "local": m["nodes"][self_name].get("label", self_name),
            "remote": {n: {k: v for k, v in c.items() if k in ("label", "ssh_host", "root", "note")}
                       for n, c in m["nodes"].items() if n != self_name
                       and not m.get("caps", {}).get(n, {}).get("via")}}  # attached devices share their host's jobs


def managers():
    return config().get("managers", ["z13"])


def run_on(node, cmd, timeout=120):
    """Run a shell command in the project folder of a node; (exit code, output)."""
    try:
        if node["ssh"] is None:
            p = subprocess.run(["bash", "-c", cmd], cwd=ROOT, capture_output=True, text=True, timeout=timeout)
        else:
            p = subprocess.run(["ssh", "-F", str(ssh_config()), "-o", "ConnectTimeout=15", node["ssh"],
                                f"cd {node['root']} && {cmd}"], capture_output=True, text=True, timeout=timeout)
        return p.returncode, p.stdout + p.stderr
    except subprocess.TimeoutExpired:
        return 124, "timeout"


def rsync(args, timeout=3600):
    try:
        p = subprocess.run(["rsync", "-az", "-e", f"ssh -F {ssh_config()} -o ConnectTimeout=15", *args],
                           cwd=ROOT, capture_output=True, text=True, timeout=timeout)
        return p.returncode == 0, (p.stdout + p.stderr)[-300:]
    except subprocess.TimeoutExpired:
        return False, "timeout"


def push(node, files, timeout=3600):
    """Copy project-relative files / folders to the same place on a node."""
    if node["ssh"] is None or not files:
        return True
    ok, _ = rsync(["--relative", *files, f"{node['ssh']}:{node['root']}/"], timeout)
    return ok


def pull(node, files, timeout=3600):
    """Copy project-relative files / folders from a node to the same place here."""
    if node["ssh"] is None or not files:
        return True
    src = [f"{node['ssh']}:{node['root']}/./{f}" for f in files]
    ok, _ = rsync(["--relative", *src, "./"], timeout)
    return ok


# --- heartbeats and leadership ----------------------------------------------------------------
def write_heartbeat(role, epoch):
    HEARTBEAT.parent.mkdir(parents=True, exist_ok=True)
    tmp = HEARTBEAT.with_suffix(".tmp")
    tmp.write_text(json.dumps({"node": me(), "role": role, "epoch": epoch, "time": time.time()}))
    os.replace(tmp, HEARTBEAT)


def heartbeat_of(name, ns=None):
    """A manager's heartbeat as this machine sees it (SSH, else its dashboard's /heartbeat), or None."""
    ns = ns or nodes()
    node = ns[name]
    if node["ssh"] is None:
        try:
            return json.loads(HEARTBEAT.read_text())
        except (OSError, ValueError):
            return None
    rc, out = run_on(node, "cat runs/cluster/heartbeat.json 2>/dev/null", timeout=40)
    if rc == 0 and out.strip():
        try:
            return json.loads(out.strip().splitlines()[-1])
        except ValueError:
            pass
    if node.get("tailnet"):
        try:
            with urllib.request.urlopen(f"http://{node['tailnet']}:8099/heartbeat", timeout=10) as r:
                return json.loads(r.read())
        except (OSError, ValueError):
            pass
    return None


def fresh(hb):
    return bool(hb) and time.time() - hb.get("time", 0) < FRESH_S


def sees_fresh(name):
    """Does this machine see a fresh heartbeat from that manager? (asked by other managers)"""
    return fresh(heartbeat_of(name))


def alive(name, ns, skip=()):
    """A manager is alive if this machine, or any other reachable manager, sees its heartbeat fresh."""
    hb = heartbeat_of(name, ns)
    if fresh(hb):
        return hb
    for other in managers():
        if other in (name, me(), *skip):
            continue
        rc, out = run_on(ns[other], f"python3 scripts/mesh.py --sees {shlex.quote(name)}", timeout=90)
        if rc == 0 and out.strip().splitlines() and out.strip().splitlines()[-1] == "fresh":
            return {"node": name, "role": "?", "via": other}
    return None


def reachable(name, ns=None):
    """The machine answers: SSH works, or (for a machine whose SSH isn't reachable from here) its dashboard."""
    ns = ns or nodes()
    if run_on(ns[name], "true", timeout=60)[0] == 0:
        return True
    tn = ns[name].get("tailnet")
    if tn:
        try:
            with urllib.request.urlopen(f"http://{tn}:8099/heartbeat", timeout=10):
                return True
        except OSError:
            pass
    return False


def confirm_down(name, ns):
    """True only if this machine can't reach it, at least one other manager answers, and none of them can
    reach it either (so a leader that lost its own network doesn't declare everyone else dead)."""
    if reachable(name, ns):
        return False
    asked = 0
    for peer in managers():
        if peer in (me(), name):
            continue
        rc, out = run_on(ns[peer], f"python3 scripts/mesh.py --reach {shlex.quote(name)}", timeout=90)
        last = out.strip().splitlines()[-1] if rc == 0 and out.strip() else ""
        if last not in ("ok", "fail"):
            continue  # that peer didn't answer
        asked += 1
        if last == "ok":
            return False
    return asked > 0


def decide(prev_role):
    """'leader', 'claiming' or 'follower' for this machine, with the leader (or claimant) above it if any."""
    ns, self_name = nodes(), me()
    for name in managers():
        if name == self_name:
            break
        hb = alive(name, ns)
        if hb:
            return "follower", name
    if prev_role == "leader":
        return "leader", None
    # someone below may lead right now: announce first, take over once it stepped down
    for name in managers()[managers().index(self_name) + 1:]:
        hb = heartbeat_of(name, ns)
        if fresh(hb) and hb.get("role") == "leader":
            return "claiming", name
    return ("leader" if prev_role == "claiming" else "claiming"), None


def newest_queue(ns):
    """(epoch, updated, node) of the newest queue any reachable manager holds."""
    best = None
    for name in managers():
        rc, out = run_on(ns[name], "python3 -c \"import json;q=json.load(open('release/queue.json'));"
                                   "print(q.get('epoch',0), q.get('updated',''))\"", timeout=40)
        if rc != 0 or not out.strip():
            continue
        try:
            ep, upd = out.strip().splitlines()[-1].split(" ", 1)
            cand = (int(ep), upd, name)
        except ValueError:
            continue
        if best is None or cand[:2] > best[:2]:
            best = cand
    return best


SHARED = ["release/queue.json", "runs/cluster/state.json", "runs/cluster/incidents.jsonl",
          "runs/cluster/watch.json"]


def replicate(ns, code=False):
    """Leader: copy the shared cluster files (and the code) to every other reachable manager."""
    files = [f for f in SHARED if (ROOT / f).exists()]
    if code:
        files.append("scripts/")
    bad = []
    for name in managers():
        if ns[name]["ssh"] is None:
            continue
        if not push(ns[name], files, timeout=600):
            bad.append(name)
    return bad


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--reach":
        print("ok" if reachable(sys.argv[2]) else "fail")
        return
    if len(sys.argv) == 3 and sys.argv[1] == "--sees":
        print("fresh" if sees_fresh(sys.argv[2]) else "stale")
        return
    ns = nodes()
    print(f"this machine: {me()}  (SSH config {ssh_config().name})")
    for name in managers():
        hb = heartbeat_of(name, ns)
        age = f"{time.time() - hb['time']:.0f} s ago" if hb else "-"
        print(f"  manager {name:9} {('fresh' if fresh(hb) else 'stale/none'):11} role {hb.get('role') if hb else '-':9} "
              f"epoch {hb.get('epoch') if hb else '-'}  last heartbeat {age}")


if __name__ == "__main__":
    main()
