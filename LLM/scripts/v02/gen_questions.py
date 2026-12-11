#!/usr/bin/env python3
"""Delphyn v0.2: the teacher (gpt-oss-120b) writes one realistic user question per sampled pack passage.

These questions are (1) the held-out retrieval test that picks the embedding model and measures the RAG, and
(2) the seeds of the RAG training examples (docs/v0.2/RAG.md §7). Each record keeps the passage it came from,
so every question has a known answer source.

For each passage the teacher returns JSON: usable, mode (do / teach), question, answer, quote. The quote must
appear in the passage word for word (whitespace aside), or the record is marked ungrounded; the checker model
(check_questions.py) then reviews the rest.

Sampling is fixed (seeded), so several machines can split it: --shard i --shards n takes every passage whose
hash falls in share i. 20% of the passages (by hash) are held out for evaluation, never used for training.

The script starts its own llama-server for the teacher and stops it at the end.

Round 2 (--round 2, 2026-12-10): the next slice of every source (twice the quota, minus every passage any earlier
questions-*.jsonl already used); output questions-r2-<i>of<n>.jsonl, read by the same downstream steps. --teacher NAME
starts the teacher through llm_server.py instead (its per-machine paths and the laptop's GPU/RAM split).

Usage (on the machine with the teacher):
  envs/train/bin/python scripts/v02/gen_questions.py --model PATH.gguf --server PATH/llama-server --shard 0 --shards 2
"""
import argparse
import difflib
import hashlib
import json
import math
import random
import re
import sqlite3
import subprocess
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent.parent
PACKS = ROOT / "data/v02/packs"
OUT = ROOT / "data/v02/gen"
QUOTA = {"core": 1500, "code": 1800, "net": 900, "radio": 900, "security": 900}  # passages per pack (all shards)
SKIP_TITLE = re.compile(r"changelog|release notes|news|license|copying|contributors|authors|acknowledg|"
                        r"table of contents|index of|see also$|history$", re.I)

SYSTEM = """You help build a test set for an assistant that runs on the Flipper One, a handheld Linux computer \
(Debian 13) for hardware hackers, programmers, network and radio enthusiasts. The assistant searches public \
documentation before answering.

You get one passage from that documentation. Write ONE question a real Flipper One user might type, whose answer \
is in this passage. Rules:
- Write it the way a person types it: specific, natural, no "according to the passage/documentation", no quoting \
the passage's title or wording more than a real user would. Vary the style: some short, some with a little context.
- Mention the Flipper One only when it matters to the question (rarely): users just ask about Linux, code, \
networks or radio.
- mode "do" = the user wants something done (a command, code, a config, a value); mode "teach" = the user wants \
to understand something.
- answer: 1-3 sentences that answer the question correctly using only the passage.
- quote: the shortest exact span copied from the passage (up to 200 characters) that supports the answer.
- If no realistic user would ask about this passage (boilerplate, a fragment, a list of names, only a \
license or changelog), return usable false.
Reply with JSON only: {"usable": true, "mode": "do", "question": "...", "answer": "...", "quote": "..."}"""


def h(s):
    return int(hashlib.sha1(s.encode()).hexdigest()[:12], 16)


def sample(rnd=1):
    """[(pack, passage id, source, title, text, url)], the same on every machine (round r: the first r slices)."""
    out = []
    for pack, quota in QUOTA.items():
        db = sqlite3.connect(PACKS / f"{pack}.db")
        by_src = {}
        for pid, src, title, text, url in db.execute("SELECT id, source, title, text, url FROM passages"):
            if 300 <= len(text) <= 3000 and not SKIP_TITLE.search(title):
                by_src.setdefault(src, []).append((pack, pid, src, title, text, url))
        w = {s: math.sqrt(len(v)) for s, v in by_src.items()}  # diversity: sources weighted by sqrt(size)
        tot = sum(w.values())
        for src, rows in sorted(by_src.items()):
            n = min(len(rows), rnd * max(20, round(quota * w[src] / tot)))
            rows.sort(key=lambda r: h(f"{pack}:{r[1]}"))
            out += rows[:n]
    return out


def norm(s):
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()  # punctuation, quotes, markup and spacing aside


def quote_match(quote, text):
    """1.0 if the quote is in the text (punctuation aside); else the share of it found as one run."""
    q, t = norm(quote), norm(text)
    if not q:
        return 0.0
    if q in t:
        return 1.0
    m = difflib.SequenceMatcher(None, t, q, autojunk=False).find_longest_match(0, len(t), 0, len(q))
    return m.size / len(q)


def ask(url, passage, title, temp):
    body = {"messages": [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": f"Passage title: {title}\n\nPassage:\n{passage}"}],
            "temperature": temp, "max_tokens": 1500, "chat_template_kwargs": {"reasoning_effort": "low"}}
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        msg = json.load(r)["choices"][0]["message"]["content"] or ""
    m = re.search(r"\{.*\}", msg, re.S)
    return json.loads(m.group(0)) if m else None


def start_server(a):
    cmd = [a.server, "-m", a.model, "--host", "127.0.0.1", "--port", str(a.port), "-np", str(a.parallel),
           "-c", str(8192 * a.parallel), "-ngl", "999", "--jinja", "-fa", "on", "--no-webui"]
    print("teacher:", " ".join(cmd), flush=True)
    log = open(OUT / f"teacher-{a.shard}.log", "w")
    p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    url = f"http://127.0.0.1:{a.port}"
    for _ in range(1800):
        if p.poll() is not None:
            sys.exit(f"teacher server exited ({p.returncode}); see {log.name}")
        try:
            with urllib.request.urlopen(url + "/health", timeout=5) as r:
                if json.load(r).get("status") == "ok":
                    return p, url
        except Exception:  # noqa: BLE001 (still loading)
            pass
        time.sleep(2)
    p.kill()
    sys.exit("teacher server did not come up in 1 h")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="")
    ap.add_argument("--server", default="")
    ap.add_argument("--teacher", default="", help="llm_server.py model name (instead of --model/--server)")
    ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--port", type=int, default=8190)
    ap.add_argument("--parallel", type=int, default=8)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="test: only this many passages")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [r for r in sample(a.round) if h(f"shard:{r[0]}:{r[1]}") % a.shards == a.shard]
    out = OUT / ((f"questions-r{a.round}-" if a.round > 1 else "questions-") + f"{a.shard}of{a.shards}.jsonl")
    done = set()
    for g in [out] + (sorted(OUT.glob("questions-*.jsonl")) if a.round > 1 else []):  # round 2+: skip any used passage
        if g.exists():
            for line in g.read_text().splitlines():
                r = json.loads(line)
                done.add((r["pack"], r["passage_id"]))
    todo = [r for r in rows if (r[0], r[1]) not in done][: a.limit or None]
    print(f"shard {a.shard}/{a.shards}: {len(rows)} passages, {len(done)} already done, {len(todo)} to go", flush=True)
    if not todo:
        print("done qgen", flush=True)
        return
    if a.teacher:
        sys.path.insert(0, str(ROOT / "scripts/v02"))
        import llm_server  # noqa: PLC0415
        tsrv = llm_server.Server(a.teacher, port=a.port, log=OUT / f"teacher-r{a.round}-{a.shard}.log")
        tsrv.__enter__()
        a.parallel = tsrv.cfg["slots"]
        srv, url = tsrv.proc, tsrv.url
    else:
        srv, url = start_server(a)
    lock, stats = threading.Lock(), {"usable": 0, "unusable": 0, "ungrounded": 0, "error": 0}
    try:
        with open(out, "a") as f, ThreadPoolExecutor(a.parallel) as ex:
            futs = {ex.submit(ask, url, r[4], r[3], 0.7 + 0.3 * random.random()): r for r in todo}
            for fu in tqdm(as_completed(futs), total=len(futs), desc="questions", unit="q", dynamic_ncols=True):
                pack, pid, src, title, text, purl = futs[fu]
                rec = {"pack": pack, "passage_id": pid, "source": src, "title": title, "url": purl,
                       "split": "heldout" if h(f"split:{pack}:{pid}") % 100 < 20 else "train"}
                try:
                    j = fu.result()
                    if not isinstance(j, dict):
                        raise ValueError("no JSON in the reply")
                    rec.update({k: j.get(k) for k in ("usable", "mode", "question", "answer", "quote")})
                    if not j.get("usable"):
                        kind = "unusable"
                    else:
                        rec["quote_match"] = round(quote_match(j.get("quote") or "", text), 3)
                        rec["grounded"] = rec["quote_match"] >= 0.9
                        kind = "usable" if rec["grounded"] else "ungrounded"
                except Exception as e:  # noqa: BLE001 (record it; a rerun retries nothing, the record stays)
                    rec.update(error=str(e)[:200])
                    kind = "error"
                with lock:
                    stats[kind] += 1
                    if kind != "error":  # errors are retried on the next run
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        f.flush()
                    if sum(stats.values()) % 100 == 0:
                        tqdm.write(f"[qgen {time.strftime('%H:%M:%S')}] {stats}")
                    if kind == "usable" and stats["usable"] % 250 == 1:
                        tqdm.write(f"  e.g. [{pack}/{src}, {rec['mode']}] {rec['question']}")
    finally:
        srv.terminate()
        srv.wait(60)
    print(f"stats: {stats}", flush=True)
    print("done qgen" if stats["error"] < 0.02 * len(todo) else f"qgen FAILED: {stats['error']} errors", flush=True)


if __name__ == "__main__":
    main()
