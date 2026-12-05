#!/usr/bin/env python3
"""Measure speculative decoding (a draft model) for a Delphyn GGUF on this PC, one chat at a time
(how the Delphyn app runs). PC numbers only pick candidates: the final call for the Flipper One is
made on real Flipper One hardware (user 2026-12-05).

For each device (gpu, cpu) runs the same prompts with the draft off and on, with the app's sampling
settings, and records tokens/s and the draft acceptance rate. Writes runs/eval/draft-<name>.json.

  python3 scripts/bench_draft.py --name inkling \
      --model runs/inkling-sft/gguf/inkling-IQ3_XXS.gguf \
      --draft models/inkling-2-mini-gguf/dspark-Inkling-2-Mini-Q8_0.gguf --spec-type draft-dspark
"""
import argparse
import json
import random
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SERVER = ROOT / "tools/llama.cpp/build-vulkan/bin/llama-server"


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def post(port, body, timeout=900):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def prompts(n, seed=0):
    """Held-out-style requests: first user turn of random SFT records, with the app's system prompt and tools."""
    app = json.loads((ROOT / "app/manifest.json").read_text())
    recs = [json.loads(l) for l in (ROOT / "data/sft/inkling.jsonl").open()]
    random.Random(seed).shuffle(recs)
    out = []
    for r in recs:
        user = next((m for m in r["messages"] if m["role"] == "user"), None)
        if user and isinstance(user.get("content"), str) and 20 < len(user["content"]) < 1500:
            out.append([{"role": "system", "content": app["system_prompt"]}, {"role": "user", "content": user["content"]}])
        if len(out) == n:
            break
    return out, app["tools"]


def run(model, device, draft, spec_type, msgs, tools, sampling, max_tokens, log):
    port = free_port()
    cmd = [str(SERVER), "-m", str(model), "--jinja", "-c", "8192", "-np", "1", "--host", "127.0.0.1",
           "--port", str(port), "--no-webui", "-ngl", "99" if device == "gpu" else "0"]
    if draft:
        cmd += ["-md", str(draft), "--spec-type", spec_type, "-ngld", "99" if device == "gpu" else "0"]
    with open(log, "w") as lf:
        p = subprocess.Popen(cmd, stdout=lf, stderr=lf)
    try:
        for _ in range(900):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5)
                break
            except Exception:  # noqa: BLE001
                if p.poll() is not None:
                    raise RuntimeError(f"server exited; see {log}")
                time.sleep(1)
        post(port, {"messages": msgs[0], "max_tokens": 8})  # warm-up
        toks = secs = drafted = accepted = 0
        for m in msgs:
            r = post(port, {"messages": m, "tools": tools, "max_tokens": max_tokens, **sampling})
            t = r.get("timings", {})
            toks += t.get("predicted_n", 0)
            secs += t.get("predicted_ms", 0) / 1000
            drafted += t.get("draft_n", 0)
            accepted += t.get("draft_n_accepted", 0)
        return {"tokens": toks, "seconds": round(secs, 1), "tok_s": round(toks / secs, 2) if secs else None,
                "drafted": drafted, "accepted": accepted,
                "acceptance": round(accepted / drafted, 3) if drafted else None}
    finally:
        p.terminate()
        try:
            p.wait(30)
        except subprocess.TimeoutExpired:
            p.kill()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--draft", required=True)
    ap.add_argument("--spec-type", default="draft-dspark")
    ap.add_argument("--app-id", default="mini-antarctic", help="manifest model id for the sampling settings")
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--devices", default="gpu,cpu")
    a = ap.parse_args()
    msgs, tools = prompts(a.n)
    app = json.loads((ROOT / "app/manifest.json").read_text())
    sampling = next(e["sampling"] for e in app["models"] if e["id"] == a.app_id)
    out = ROOT / f"runs/eval/draft-{a.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    (ROOT / "logs/bench").mkdir(parents=True, exist_ok=True)
    report = {"model": a.model, "draft": a.draft, "spec_type": a.spec_type, "prompts": len(msgs),
              "max_tokens": a.max_tokens, "sampling": sampling, "results": {}}
    for dev in a.devices.split(","):
        for mode in ("off", "on"):
            key = f"{dev}-draft-{mode}"
            print(f"[draft] {key} ...", flush=True)
            report["results"][key] = run(a.model, dev, a.draft if mode == "on" else None, a.spec_type, msgs, tools,
                                         sampling, a.max_tokens, ROOT / f"logs/bench/draft-{a.name}-{key}.log")
            print(f"[draft] {key}: {report['results'][key]}", flush=True)
            out.write_text(json.dumps(report, indent=1))
        off, on = report["results"][f"{dev}-draft-off"]["tok_s"], report["results"][f"{dev}-draft-on"]["tok_s"]
        report["results"][f"{dev}-speedup"] = round(on / off, 2) if off and on else None
        print(f"[draft] {dev} speedup: {report['results'][f'{dev}-speedup']}", flush=True)
    out.write_text(json.dumps(report, indent=1))
    print("done draftbench", flush=True)


if __name__ == "__main__":
    sys.exit(main())
