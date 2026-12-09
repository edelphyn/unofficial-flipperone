#!/usr/bin/env python3
"""The live feed behind the public status page: the same allowlisted status as public_status.py, fresh
every few seconds, for live.<site> through a Cloudflare Tunnel.

Every manager runs one (job `public-live`) next to a cloudflared connector of the same tunnel, so
Cloudflare sends visitors to whichever machine is up. Each one builds the status itself: the job list
from runs/cluster/state.json (the leader copies it to every manager), then every few seconds it asks the
machines with running jobs how far they are (one SSH call per machine, over the connection its SSH config keeps open).
A job that ended on its own shows as done right away, before the scheduler's next round.

Serves on 127.0.0.1 only, and only:
  /status.json   the public status (privacy scan passed), no caching, readable by the site's page
  /health        "ok"
Anything else is 404 ("/" goes to the site).

  envs/train/bin/python scripts/public_live.py [--port 8098] [--every 5]
"""
import argparse
import copy
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import mesh  # noqa: E402
import public_status  # noqa: E402

SITE = "https://m3t0s1m-hpc.com"
FEED = {"body": None, "ok_key": None}
LOCK = threading.Lock()


def probe(node, tasks):
    """{job: {"active": bool, "eta": {...}, "tail": str}} for the running jobs of one machine."""
    parts = []
    for t in tasks:
        j = shlex.quote(t["id"])
        parts.append(f"echo @@{t['id']}; scripts/jobctl.sh status {j} 2>/dev/null | head -1; "
                     f"python3 scripts/eta.py {shlex.quote(t.get('run_dir') or 'runs/-')} logs/jobs/{j}.log 2>/dev/null | tail -1; "
                     f"echo @@tail; tail -n 3 logs/jobs/{j}.log 2>/dev/null")
    cmd = "; ".join(parts)
    try:
        if node["ssh"] is None:
            p = subprocess.run(["bash", "-c", cmd], cwd=ROOT, capture_output=True, text=True, timeout=20)
        else:
            # the SSH configs keep one connection per machine open (ControlMaster), so this is quick
            p = subprocess.run(["ssh", "-F", str(mesh.ssh_config()), "-o", "ConnectTimeout=8",
                                node["ssh"], f"cd {node['root']} && {cmd}"],
                               capture_output=True, text=True, timeout=20)
        if p.returncode != 0 and "@@" not in p.stdout:
            return {}
    except subprocess.TimeoutExpired:
        return {}
    out = {}
    for block in p.stdout.split("@@")[1:]:
        if block.startswith("tail"):
            continue
        job, _, rest = block.partition("\n")
        lines = rest.splitlines()
        status = lines[0] if lines else ""
        eta = {}
        for l in lines[1:]:
            if l.startswith("{"):
                try:
                    eta = json.loads(l)
                except ValueError:
                    pass
        out[job.strip()] = {"active": any(w in status for w in (": active", ": activating", ": running", ": reloading")),
                            "answered": bool(status), "eta": eta}
    # the log tails follow each job's "@@tail" marker, in the same order as the jobs
    tails = [b.split("@@")[0] for b in p.stdout.split("@@tail\n")[1:]]
    for t, tail in zip(tasks, tails):
        if t["id"] in out:
            out[t["id"]]["tail"] = tail
    return out


def fresh_tasks():
    """The cluster's jobs with the running ones' progress measured just now."""
    tasks = copy.deepcopy(public_status.load_tasks())
    ns = mesh.nodes()
    by_node = {}
    for t in tasks.values():
        if t["state"] == "running" and t.get("node") in ns:
            by_node.setdefault(t["node"], []).append(t)
    results = {}
    threads = [threading.Thread(target=lambda n=n, ts=ts: results.update(probe(ns[n], ts))) for n, ts in by_node.items()]
    for th in threads:
        th.start()
    for th in threads:
        th.join(25)
    for t in tasks.values():
        r = results.get(t["id"])
        if not r or not r["answered"]:
            continue  # that machine didn't answer: keep what the scheduler last saw
        st = r["eta"]
        if st.get("hours_left") is not None:
            dl = st.get("download")
            t["progress"] = f"{dl['done_gb']:.0f}/{dl['total_gb']:.0f} GB" if dl else f"step {st['step']}/{st['max_steps']}"
            t["remaining_h"] = st["hours_left"] + t.get("tail_h", 0)
        elif st.get("bar"):
            b = st["bar"]
            t["progress"] = " ".join(x for x in (b.get("tag"), b.get("label")) if x) + f" {b['n']}/{b['total']}"
        if not r["active"]:
            marker = t.get("done_marker", "done ")
            last = r.get("tail", "").splitlines()[-3:]
            if any(l.startswith(marker) for l in last) and not any(public_status.failed_line(l) for l in last):
                t["state"] = "done"  # it finished on its own; the scheduler records it on its next round
    return tasks


def refresh():
    s = public_status.build(fresh_tasks())
    key = json.dumps({k: v for k, v in s.items() if k != "updated_utc"}, sort_keys=True)
    body = json.dumps(s, indent=1)
    if key != FEED["ok_key"]:  # new content: it must pass the privacy scan before it is served
        import publish_code
        tmp = Path(tempfile.mkdtemp(prefix="public-live-"))
        try:
            (tmp / "status.json").write_text(body)
            hits = publish_code.scan(tmp)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        if hits:
            print("privacy scan FAILED; feed not updated:", *hits, sep="\n  ", flush=True)
            return
        FEED["ok_key"] = key
    with LOCK:
        FEED["body"] = body.encode()


def loop(every):
    import importlib
    src = Path(public_status.__file__)
    seen = src.stat().st_mtime
    while True:
        t0 = time.time()
        try:
            if src.stat().st_mtime != seen:  # the page's model list or wording changed: use it without a restart
                seen = src.stat().st_mtime
                importlib.reload(public_status)
                print("[live] reloaded public_status.py", flush=True)
            refresh()
        except Exception as e:  # noqa: BLE001 (keep serving the last good status)
            print(f"[live] refresh failed: {type(e).__name__}: {e}", flush=True)
        time.sleep(max(1.0, every - (time.time() - t0)))


class Handler(BaseHTTPRequestHandler):
    server_version = "status"
    sys_version = ""

    def _send(self, code, body=b"", ctype="text/plain; charset=utf-8", extra=()):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", SITE)
        self.send_header("X-Content-Type-Options", "nosniff")
        for k, v in extra:
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path == "/status.json":
            with LOCK:
                body = FEED["body"]
            if body is None:
                return self._send(503, b"starting")
            return self._send(200, body, "application/json")
        if path == "/health":
            return self._send(200, b"ok")
        if path == "/":
            return self._send(302, b"", extra=[("Location", SITE + "/")])
        return self._send(404, b"not found")

    do_HEAD = do_GET

    def log_message(self, *a):
        pass  # no visitor logs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8098)
    ap.add_argument("--every", type=float, default=5)
    a = ap.parse_args()
    threading.Thread(target=loop, args=(a.every,), daemon=True).start()
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    print(f"[live] serving 127.0.0.1:{a.port}, refreshing every {a.every:g} s", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    os.chdir(ROOT)
    main()
