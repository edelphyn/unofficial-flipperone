#!/usr/bin/env python3
"""Flung 8B (test only): CPU speed next to a normal 8B model, on the same CPU and thread count.

Flung writes 128-token blocks and refines each one over many steps, so its CPU speed can't be read from llama-bench.
This runs both models' servers on the CPU (Flung: llama-flung-server; Delphyn Micro Pacific = Granite 4.2 8B:
llama-server) with 4 and 8 threads, sends the same two requests, and writes the ratio. The ratio times a board's
measured speed for the 8B model estimates Flung on that board until it can run there itself.
  short: a 40-token question, up to 256 reply tokens (mostly generation)
  long:  a ~1,500-token document plus a question, up to 128 reply tokens (mostly prompt reading)
Writes data/v02/flung/speed-<host>.json. Ends with "done flung-speed".
"""
import json
import sys
import random
import subprocess
import time
import urllib.request
from pathlib import Path

HOME = Path.home()
ROOT = Path(__file__).resolve().parents[3]
CT = ["distrobox", "enter", "llmcuda", "--"]
FLUNG_BIN = HOME / "flipper-one-llm/tools/llama.cpp-flung/build-cpu/bin/llama-flung-server"
LLAMA_BIN = HOME / "flipper-one-llm/tools/llama.cpp/build-cpu/bin/llama-server"
GG = HOME / "flipper-one-llm/models/flung-8b-gguf"
PACIFIC = HOME / "flipper-one-llm/models/delphyn-micro-pacific/Delphyn-Micro-Pacific-v0.1-Q4_K_M.gguf"
PORT = 8188

SHORT = "In two or three sentences: what is the difference between WPA2 and WPA3 for a home Wi-Fi network?"


def log_doc(lines=70):
    """A fixed synthetic system log (~1,500 tokens) with two failing services among routine lines."""
    rnd = random.Random(7)
    routine = ["systemd[1]: Started session-{n}.scope - Session {n} of User admin.",
               "kernel: wlan0: associated", "CRON[{p}]: (root) CMD (command -v debian-sa1 > /dev/null && debian-sa1 1 1)",
               "sshd[{p}]: Accepted publickey for admin from 192.168.1.{h} port {port} ssh2",
               "systemd[1]: Starting apt-daily.service - Daily apt download activities..."]
    fails = ["nginx[{p}]: nginx: [emerg] bind() to 0.0.0.0:80 failed (98: Address already in use)",
             "systemd[1]: nginx.service: Failed with result 'exit-code'.",
             "postgresql[{p}]: FATAL:  could not open file \"global/pg_filenode.map\": Permission denied",
             "systemd[1]: postgresql.service: Main process exited, code=exited, status=1/FAILURE"]
    out = []
    for i in range(lines):
        t = f"Dec 11 03:{i // 2:02d}:{(i * 29) % 60:02d} flipper "
        src = fails[(i // 25) % 4] if i % 25 == 12 else rnd.choice(routine)
        out.append(t + src.format(n=1000 + i, p=2000 + 7 * i, h=10 + i % 40, port=40000 + i))
    return "\n".join(out)


ESSAY = ("Explain in detail, in about 450 words, how to harden a small home Linux server that runs SSH and a web "
         "server: accounts and keys, the firewall, updates, logging, and backups. Use plain paragraphs.")
LONGOUT = "--longout" in sys.argv  # long answers only: Flung writes whole 128-token blocks, so short replies understate it


def requests():
    if LONGOUT:
        return {"essay": ([{"role": "user", "content": ESSAY}], 640)}
    doc = log_doc()
    return {"short": ([{"role": "user", "content": SHORT}], 256),
            "long": ([{"role": "user", "content": f"{doc}\n\nWhich services does this log show failing, and why?"}], 128)}


def wait_ready(proc, t0):
    while time.time() - t0 < 900:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited ({proc.returncode})")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5) as r:
                if json.load(r).get("status") == "ok":
                    return
        except Exception:  # noqa: BLE001 (loading)
            pass
        time.sleep(2)
    raise RuntimeError("server not ready")


def chat(messages, max_tokens):
    body = {"messages": messages, "max_tokens": max_tokens, "temperature": 0.3}
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=7200) as r:
        j = json.load(r)
    u = j.get("usage", {})
    return {"seconds": round(time.time() - t0, 1), "prompt_tokens": u.get("prompt_tokens"),
            "completion_tokens": u.get("completion_tokens"), "reply": j["choices"][0]["message"]["content"][:300]}


def run(name, cmd):
    print(f"[speed] {name}: {' '.join(map(str, cmd))}", flush=True)
    log = open(ROOT / f"data/v02/flung/{name}.server.log", "w")
    proc = subprocess.Popen(CT + [str(c) for c in cmd], stdout=log, stderr=subprocess.STDOUT)
    try:
        wait_ready(proc, time.time())
        res = {}
        for k, (msgs, n) in requests().items():
            res[k] = chat(msgs, n)
            r = res[k]
            tok_s = (r["completion_tokens"] or 0) / r["seconds"] if r["seconds"] else 0
            print(f"[speed] {name} {k}: {r['prompt_tokens']} prompt + {r['completion_tokens']} reply tokens in "
                  f"{r['seconds']} s ({tok_s:.2f} reply tokens/s overall)", flush=True)
        return res
    finally:
        proc.terminate()
        try:
            proc.wait(60)
        except subprocess.TimeoutExpired:
            proc.kill()
        subprocess.run(CT + ["pkill", "-f", f"[l]lama-(flung-)?server .*--port {PORT}"], capture_output=True)


def main():
    (ROOT / "data/v02/flung").mkdir(parents=True, exist_ok=True)
    if not PACIFIC.exists():
        from huggingface_hub import hf_hub_download
        hf_hub_download("espressocheese/delphyn-micro-pacific", PACIFIC.name, local_dir=PACIFIC.parent)
    out = ROOT / f"data/v02/flung/speed-framework{'-longout' if LONGOUT else ''}.json"
    results = json.loads(out.read_text()) if out.exists() else {}
    for t in (4, 8):
        for name, cmd in [
            (f"flung-Q4_K_M-t{t}", [FLUNG_BIN, "-m", GG / "flung-8b-Q4_K_M.gguf", "-ngl", "0", "-t", t, "-c", "4096",
                                    "--host", "127.0.0.1", "--port", PORT]),
            (f"flung-Q8_0-t{t}", [FLUNG_BIN, "-m", GG / "flung-8b-Q8_0.gguf", "-ngl", "0", "-t", t, "-c", "4096",
                                  "--host", "127.0.0.1", "--port", PORT]),
            (f"granite-8b-Q4_K_M-t{t}", [LLAMA_BIN, "-m", PACIFIC, "-t", t, "-c", "4096", "-np", "1", "--jinja",
                                         "--host", "127.0.0.1", "--port", PORT, "--no-webui"]),
        ]:
            if name in results or (LONGOUT and "Q8_0" in name):
                continue
            results[name] = run(name, cmd)
            out.write_text(json.dumps(results, indent=1))
    for t in (4, 8):
        if LONGOUT:
            g, f = results[f"granite-8b-Q4_K_M-t{t}"]["essay"], results[f"flung-Q4_K_M-t{t}"]["essay"]
            rate = lambda r: (r["completion_tokens"] or 0) / r["seconds"]  # noqa: E731
            print(f"[speed] {t} threads, long answer: Flung Q4_K_M {f['completion_tokens']} tokens at {rate(f):.2f} t/s, "
                  f"Granite 8B {g['completion_tokens']} tokens at {rate(g):.2f} t/s ({rate(g) / rate(f):.1f}x)", flush=True)
            continue
        g = results[f"granite-8b-Q4_K_M-t{t}"]
        for q in ("Q4_K_M", "Q8_0"):
            f = results[f"flung-{q}-t{t}"]
            print(f"[speed] {t} threads: Flung {q} takes {f['short']['seconds'] / g['short']['seconds']:.1f}x as long as "
                  f"Granite 8B Q4_K_M on the short request, {f['long']['seconds'] / g['long']['seconds']:.1f}x on the long one",
                  flush=True)
    print("done flung-speed", flush=True)


if __name__ == "__main__":
    main()
