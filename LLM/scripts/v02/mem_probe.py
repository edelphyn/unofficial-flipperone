#!/usr/bin/env python3
"""Delphyn v0.2: peak memory of a model as the Flipper One would run it (CPU only, weights fully in RAM).

Starts the CPU-only llama-server (--load-mode none: no mmap, -ngl 0, one slot) at each context size, sends one long prompt
(a full reference block plus a log chunk, ~8K tokens) and records the server's peak resident memory (VmHWM)
and its generation speed on this CPU (not the RK3576's: only the memory is representative).
The 16 GB tier leaves ~13 GB for the model process (OS + services ~0.5-1 GB, RAG ~0.7 GB, headroom ~1 GB).
Output: data/v02/mem/<model>.json; prints a table and "done mem".

Usage: envs/train/bin/python scripts/v02/mem_probe.py --gguf PATH --name NAME [--ctx 16384,32768,65536] [--budget 13]
"""
import argparse
import json
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
SERVER = Path.home() / "flipper-one-llm/tools/llama.cpp/build-cpu/bin/llama-server"
OUT = ROOT / "data/v02/mem"
BUDGET_GB = 13.0


def prompt():
    """~8K tokens: 6 real pack passages as the reference block, then a log chunk and a question."""
    import sqlite3
    db = sqlite3.connect(ROOT / "data/v02/packs/core.db")
    rows = db.execute("SELECT title, text FROM passages WHERE length(text) > 1500 LIMIT 6").fetchall()
    ref = "<reference>\n" + "\n\n".join(f"[{i + 1}] {t}\n{x[:1800]}" for i, (t, x) in enumerate(rows)) + "\n</reference>"
    log = "\n".join(f"Dec 10 10:{i // 60:02d}:{i % 60:02d} flipper sshd[{4000 + i}]: Failed password for invalid user "
                    f"admin{i % 7} from 203.0.113.{i % 250} port {40000 + i} ssh2" for i in range(200))
    return f"{ref}\n\nHere is part of my auth log:\n{log}\n\nWhat is going on, and what should I do?"


def hwm_kb(pid):
    for l in open(f"/proc/{pid}/status"):
        if l.startswith("VmHWM:"):
            return int(l.split()[1])
    return 0


SERVER_ARG = [""]  # --server: another llama-server build (Dory needs NVIDIA's llama.cpp branch)


def rss(pid):
    out = {}
    for l in open(f"/proc/{pid}/status"):
        if l.startswith(("RssAnon:", "RssFile:")):
            out[l.split(":")[0]] = round(int(l.split()[1]) * 1024 / 1e9, 2)
    return out


def run(gguf, ctx, kv, port, mmap=False):
    """mmap: the file is mapped as on the device (llama.cpp's default): only the pages a request touches are resident,
    which matters for Gemma 4 E2B/E4B's large per-layer embedding tables. The peak then counts the touched pages."""
    cmd = [str(SERVER_ARG[0] or SERVER), "-m", gguf, "--host", "127.0.0.1", "--port", str(port), "-c", str(ctx), "-np", "1",
           "-ngl", "0", "--load-mode", "mmap" if mmap else "none", "-t", "8", "--jinja", "--no-webui", "-fa", "on", "-ctk", kv, "-ctv", kv]
    p = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    err = []
    threading.Thread(target=lambda: err.extend(p.stderr), daemon=True).start()
    t0 = time.time()
    try:
        while time.time() - t0 < 900:
            if p.poll() is not None:
                return {"ctx": ctx, "kv": kv, "error": "".join(err[-5:])[-400:]}
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
                    if json.load(r).get("status") == "ok":
                        break
            except Exception:  # noqa: BLE001 (loading)
                pass
            time.sleep(2)
        body = {"messages": [{"role": "user", "content": prompt()}], "max_tokens": 300, "temperature": 0}
        req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=3600) as r:
                j = json.load(r)
        except urllib.error.HTTPError as ex:
            return {"ctx": ctx, "kv": kv, "error": f"HTTP {ex.code}: {ex.read()[:300]!r}"}
        tm = j.get("timings", {})
        return {"ctx": ctx, "kv": kv, "mmap": mmap, "peak_gb": round(hwm_kb(p.pid) * 1024 / 1e9, 2), **rss(p.pid),
                "prompt_tokens": j.get("usage", {}).get("prompt_tokens"),
                "gen_tok_s_this_cpu": round(tm.get("predicted_per_second") or 0, 1),
                "fits_budget": hwm_kb(p.pid) * 1024 / 1e9 <= BUDGET_GB}
    finally:
        p.terminate()
        try:
            p.wait(60)
        except subprocess.TimeoutExpired:
            p.kill()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--ctx", default="16384,32768,65536")
    ap.add_argument("--server", default="")
    ap.add_argument("--mmap", action="store_true", help="map the model file as the device does (default: load it all)")
    ap.add_argument("--budget", type=float, default=13.0, help="GB for the model process: 13 (16 GB), 5.3 (8 GB), 2.1 (4 GB)")
    ap.add_argument("--kv", default="q8_0,f16")
    ap.add_argument("--port", type=int, default=8193)
    a = ap.parse_args()
    global BUDGET_GB
    BUDGET_GB = a.budget
    SERVER_ARG[0] = a.server
    OUT.mkdir(parents=True, exist_ok=True)
    res = []
    for kv in a.kv.split(","):
        for c in map(int, a.ctx.split(",")):
            r = run(a.gguf, c, kv, a.port, a.mmap)
            print(json.dumps(r), flush=True)
            res.append(r)
    (OUT / f"{a.name}.json").write_text(json.dumps({"model": a.name, "gguf": Path(a.gguf).name, "budget_gb": BUDGET_GB,
                                                     "runs": res}, indent=1))
    if not any("peak_gb" in r for r in res):  # nothing measured: fail, so the job is not marked done
        sys.exit("no run produced a measurement")
    print("done mem", flush=True)


if __name__ == "__main__":
    sys.exit(main())
