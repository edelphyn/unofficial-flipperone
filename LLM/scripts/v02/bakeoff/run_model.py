#!/usr/bin/env python3
"""Delphyn v0.2 teacher comparison: one model answers the whole suite (data/v02/bakeoff/suite.jsonl).

Starts the model's llama-server (scripts/v02/llm_server.py), sends every item (in parallel, the model's slot
count), and writes data/v02/bakeoff/out/<model>.jsonl: {id, task, reply, usage (tokens, seconds)}. Resumable.
logs_chunked items are run the way the Flipper runtime will run them (docs/v0.2/LOG_ANALYSIS.md): the log goes in
chunk by chunk with the running summary of the chunks so far, then the question is answered from the summary.

Usage: envs/mac/bin/python scripts/v02/bakeoff/run_model.py --model mistral-large-3 [--only task,task]
"""
import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/v02"))
import llm_server  # noqa: E402

SUITE = ROOT / "data/v02/bakeoff/suite.jsonl"
OUT = ROOT / "data/v02/bakeoff/out"
CHUNK_CHARS = 14000  # ~3.5K tokens of log per chunk, well inside every model's context

SUMMARY_PROMPT = """You are reading a long log in parts. Here is your summary of the parts so far:
<summary>
{summary}
</summary>

Here is part {n} of the log:
```
{chunk}
```

Update the summary so it keeps everything that could matter for security or failures: exact IP addresses, user \
names, process names and PIDs, unit names, exit statuses, counts, first and last times, and whether anything \
succeeded. Drop routine noise. Reply with the updated summary only (at most 300 words)."""


def item_hash(it):
    """Fingerprint of a suite item (prompt + check): results are only reused for the exact same item."""
    import hashlib
    return hashlib.sha1(json.dumps([it["messages"], it["check"]], sort_keys=True).encode()).hexdigest()[:12]


def run_chunked(srv, it):
    lines, q = it["check"]["lines"], it["check"]["question"]
    chunks, cur = [], ""
    for line in lines:
        if len(cur) + len(line) > CHUNK_CHARS and cur:
            chunks.append(cur)
            cur = ""
        cur += line + "\n"
    chunks.append(cur)
    summary, usage = "(nothing yet)", {"prompt_tokens": 0, "completion_tokens": 0, "seconds": 0.0}
    for n, ch in enumerate(chunks, 1):
        summary, u = srv.chat([*it["messages"], {"role": "user", "content": SUMMARY_PROMPT.format(summary=summary, n=n, chunk=ch)}],
                              max_tokens=1200)
        for k in usage:
            usage[k] += u.get(k) or 0
    reply, u = srv.chat([*it["messages"], {"role": "user", "content": f"Summary of the whole log (read in {len(chunks)} parts):\n"
                                                                     f"<summary>\n{summary}\n</summary>\n\n{q}"}], max_tokens=it["max_tokens"])
    for k in usage:
        usage[k] += u.get(k) or 0
    usage["chunks"], usage["summary"] = len(chunks), summary
    return reply, usage


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(llm_server.MODELS))
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    suite = [json.loads(l) for l in open(SUITE)]
    if a.only:
        suite = [i for i in suite if i["task"] in a.only.split(",")]
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"{a.model}.jsonl"
    # a failed request (recorded with "error") is not done: it runs again, and its old line is dropped
    recs = list(map(json.loads, open(out))) if out.exists() else []
    done = {(r["id"], r.get("h")) for r in recs if "error" not in r}
    if len(done) < len(recs):
        keep = [r for r in recs if "error" not in r]
        out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in keep))
        print(f"{len(recs) - len(keep)} failed requests from an earlier run will run again", flush=True)
    todo = [i for i in suite if (i["id"], item_hash(i)) not in done]  # a rebuilt suite's changed items run again
    print(f"{a.model}: {len(suite)} items, {len(done)} done, {len(todo)} to go", flush=True)
    if todo:
        lock = threading.Lock()
        t0 = time.time()
        with llm_server.Server(a.model, log=OUT / f"{a.model}.server.log") as srv, open(out, "a") as f, \
                ThreadPoolExecutor(srv.cfg["slots"]) as ex:
            def one(it):
                if it["task"] == "logs_chunked":
                    return run_chunked(srv, it)
                return srv.chat(it["messages"], max_tokens=it["max_tokens"])
            futs = {ex.submit(one, it): it for it in todo}
            for fu in tqdm(as_completed(futs), total=len(futs), desc=f"{a.model}", unit="item", dynamic_ncols=True):
                it = futs[fu]
                try:
                    reply, usage = fu.result()
                    rec = {"id": it["id"], "h": item_hash(it), "task": it["task"], "reply": reply, "usage": usage}
                except Exception as e:  # noqa: BLE001 (recorded; the scorer counts it as a failure)
                    rec = {"id": it["id"], "h": item_hash(it), "task": it["task"], "reply": "", "error": str(e)[:300],
                           "usage": {}}
                with lock:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    f.flush()
        print(f"{a.model}: {len(todo)} items in {(time.time() - t0) / 60:.0f} min", flush=True)
    print("done run", flush=True)


if __name__ == "__main__":
    main()
