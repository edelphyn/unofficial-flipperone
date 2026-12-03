#!/usr/bin/env python3
"""Throughput benchmark for the teacher server on the real data-generation workload.

Replays real requests (first user turn of validation samples, the full 22-tool schema, the
same system prompt and settings as gen_tool_data.py) at a fixed concurrency and reports
aggregate generated tokens/s and per-request latency.

  envs/train/bin/python scripts/bench_teacher.py --url http://127.0.0.1:8090 --concurrency 8 --requests 16
"""
import argparse
import concurrent.futures as cf
import json
import statistics
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.argv, _argv = sys.argv[:1], sys.argv
import gen_tool_data as G  # noqa: E402
sys.argv = _argv


def one(url, user, max_tokens):
    body = {"messages": [{"role": "system", "content": G.SYSTEM + "\n\n" + G.TEACHER_NOTES},
                         {"role": "user", "content": user}],
            "tools": G.TOOLS, "max_tokens": max_tokens, "temperature": 0.6, "top_p": 0.95,
            "chat_template_kwargs": {"reasoning_effort": "medium"}}
    t = time.time()
    r = json.load(urllib.request.urlopen(urllib.request.Request(
        url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}),
        timeout=1800))
    return r["usage"]["completion_tokens"], time.time() - t, r.get("timings", {})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8090")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--requests", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--label", default="")
    a = ap.parse_args()
    users = [next(m["content"] for m in json.loads(l)["messages"] if m["role"] == "user")
             for l in open(ROOT / "data/gen/val150.jsonl")][:a.requests]
    one(a.url, "warm up: say ok", 8)  # warm the prompt cache for the system + tool prefix
    t0 = time.time()
    with cf.ThreadPoolExecutor(a.concurrency) as ex:
        res = list(ex.map(lambda u: one(a.url, u, a.max_tokens), users))
    wall = time.time() - t0
    toks = sum(r[0] for r in res)
    lat = [r[1] for r in res]
    per = [r[2].get("predicted_per_second") for r in res if r[2].get("predicted_per_second")]
    acc = [r[2].get("draft_n_accepted", 0) / r[2]["draft_n"] for r in res if r[2].get("draft_n")]
    out = {"label": a.label, "concurrency": a.concurrency, "requests": len(res), "tokens": toks,
           "wall_s": round(wall, 1), "aggregate_tok_s": round(toks / wall, 1),
           "per_request_tok_s": round(statistics.mean(per), 1) if per else None,
           "latency_median_s": round(statistics.median(lat), 1),
           "draft_acceptance": round(statistics.mean(acc), 3) if acc else None}
    print(json.dumps(out))
    with open(ROOT / "logs/bench_teacher.jsonl", "a") as f:
        f.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
