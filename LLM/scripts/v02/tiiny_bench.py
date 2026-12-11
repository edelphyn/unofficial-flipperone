#!/usr/bin/env python3
"""Delphyn v0.2: speed of a model served by the Tiiny box (on the Mac's USB) on real generation requests.

Sends grounded-answer requests built exactly as gen_rag_answers.py builds them (reference block + question,
teacher rules) at 1, 2, 4 and 8 requests at a time, and reports seconds per answer overall (the number that
matters for a generation job) and generated tokens per second per request. Run it on the Mac.
Token: ~/.tiiny_token (private). Prints "done tiiny-bench".

Usage: envs/mac/bin/python scripts/v02/tiiny_bench.py [--model openai/gpt-oss-120b] [--n 16] [--par 1,2,4,8]
"""
import argparse
import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts/v02"))
import gen_rag_answers as G  # noqa: E402

URL = "http://172.26.67.233/v1/chat/completions"


def call(model, messages, token, extra):
    body = {"model": model, "messages": messages, "max_tokens": 4000, "temperature": 0.4, **extra}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {token}"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=900) as r:
        j = json.load(r)
    dt = time.time() - t0
    u = j.get("usage", {})
    text = (j["choices"][0]["message"].get("content") or "").strip()
    return dt, u.get("completion_tokens") or 0, text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="openai/gpt-oss-120b")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--par", default="1,2,4,8")
    ap.add_argument("--effort", default="medium")
    a = ap.parse_args()
    token = (Path.home() / ".tiiny_token").read_text().strip()
    qs = G.questions()
    exs = []
    for q in qs[: a.n * 3]:
        ex = G.build(q, False)
        if ex:
            rules = G.TEACHER_RULES + (G.TEACH_WRITING if ex["task"] == "rag_teach" else "")
            exs.append([{"role": "system", "content": ex["system"] + "\n" + rules}, {"role": "user", "content": ex["user"]}])
    extra = {"reasoning_effort": a.effort, "chat_template_kwargs": {"reasoning_effort": a.effort}}
    dt, toks, text = call(a.model, exs[0], token, extra)  # warm-up; also shows a sample
    print(f"warm-up: {dt:.1f} s, {toks} tokens\n--- sample answer ---\n{text[:600]}\n---", flush=True)
    for p in map(int, a.par.split(",")):
        batch = exs[: max(p * 2, 4)]
        t0 = time.time()
        with ThreadPoolExecutor(p) as ex:
            res = list(ex.map(lambda m: call(a.model, m, token, extra), batch))
        wall = time.time() - t0
        tok = sum(r[1] for r in res)
        print(f"{p} at a time: {len(batch)} answers in {wall:.0f} s = {wall / len(batch):.1f} s per answer; "
              f"{tok / wall:.1f} tokens/s total, {sum(r[1] / r[0] for r in res) / len(res):.1f} tokens/s per request",
              flush=True)
    print("done tiiny-bench", flush=True)


if __name__ == "__main__":
    main()
