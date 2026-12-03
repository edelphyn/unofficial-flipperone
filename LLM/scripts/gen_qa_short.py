#!/usr/bin/env python3
"""Result-mode answers for the Q&A sources (user decision 2026-12-02).

Q&A questions (Stack Exchange, Trendyol, OffsecCyber, oi-uae) appear in two modes in the mix:
  learn  : question + a learning cue  -> the original full, explanatory answer
  result : the plain question         -> a short, direct answer (this script)
The teacher (Inkling on --url) condenses each original answer into the direct answer: the result
first, 1-5 sentences (a command or code line is fine), ONLY facts from the original answer.

Checks (rejected, never patched): length 40-700 chars and shorter than half the original; every
number, IP, CVE id, port and backticked command in the short answer appears in the original
answer or question; Granite Embedding similarity to the original answer >= SIM_MIN.

The question set is taken from build_sft_mix's own loaders with the same seed, so both scripts
agree on which questions are in the mix. Output: data/teach/qa_short.jsonl
  {"uid": "<qa record uid>", "short": "<answer>"}   (resumable; rejects in qa_short.rejects.jsonl)

  envs/train/bin/python scripts/gen_qa_short.py --url http://127.0.0.1:8090 --n 800
"""
import argparse
import concurrent.futures as cf
import json
import random
import re
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.argv, _argv = sys.argv[:1], sys.argv
import build_sft_mix as M  # noqa: E402
import gen_tool_data as G  # noqa: E402
sys.argv = _argv

OUT = ROOT / "data/teach/qa_short.jsonl"
SIM_MIN = 0.86  # Granite Embedding: 91% of condensed answers pass, 0% of mismatched (bge-small used 0.75)
FACT = re.compile(r"CVE-\d{4}-\d+|\b(?:\d{1,3}\.){3}\d{1,3}\b|\b\d+(?:\.\d+)*\b|`[^`]+`", re.I)
lock = threading.Lock()
_EMB = {}

PROMPT = """Here is a question and a long expert answer. Write the SHORT version for a user who just \
wants the answer, not an explanation.

Rules: give the result first, in 1-5 sentences (a command or code line in backticks is fine). Use ONLY \
facts that are in the long answer; don't add anything. No preamble, no "In short", no headings.

QUESTION:
{q}

LONG ANSWER:
{a}

Return only the short answer text."""


def qa_pairs():
    """(uid, question, answer) for the single-turn Q&A records the mix builder selects."""
    M.SEED = 0
    stats, toklen = {}, M.TokLen()
    recs = M.load_se(stats, toklen) + M.load_trendyol(stats, toklen) + M.load_offsec(stats, toklen) + \
        M.load_oiuae(stats, toklen)
    out = []
    for r in recs:
        turns = [m for m in r["messages"] if m["role"] != "system"]
        if len(turns) == 2 and turns[0]["role"] == "user" and turns[1]["role"] == "assistant":
            out.append((r["uid"], turns[0]["content"], turns[1]["content"]))
    return out


def similar(a, b):
    with lock:
        if "e" not in _EMB:
            import prompt_index
            _EMB["e"] = prompt_index.Embedder(threads=2)
        v = _EMB["e"]([a, b])
    return float(v[0] @ v[1])


def check(q, a, short):
    if not (40 <= len(short) <= 700) or len(short) > len(a) / 2:
        return f"length {len(short)} (original {len(a)})"
    src = (q + "\n" + a).lower()
    for f in FACT.findall(short):
        f2 = f.strip("`").lower()
        if len(f2) > 1 and f2 not in src:
            return f"new fact {f!r}"
    if (s := similar(a, short)) < SIM_MIN:
        return f"similarity {s:.2f}"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8090")
    ap.add_argument("--n", type=int, default=800)
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    rej = OUT.with_suffix(".rejects.jsonl")
    done = {json.loads(l)["uid"] for l in OUT.open()} if OUT.exists() else set()
    pairs = qa_pairs()
    random.Random("qa-short").shuffle(pairs)
    todo = [p for p in pairs[:a.n] if p[0] not in done]
    print(f"qa short answers: {len(done)} done, {len(todo)} to do (of {len(pairs)} Q&A records)", flush=True)
    stats = {"ok": len(done), "rej": 0}

    def work(p):
        uid, q, ans = p
        prompt, err, short = PROMPT.format(q=q, a=ans), None, None
        for _ in range(2):
            try:
                msg = G.chat(a.url, [{"role": "user", "content": prompt}], max_tokens=600,
                             temperature=0.3, effort="low")
            except Exception as e:  # noqa: BLE001
                err = f"exception {type(e).__name__}"
                break
            short = (msg.get("content") or "").strip()
            err = check(q, ans, short)
            if err is None:
                break
            prompt += f"\n\nYour previous answer was rejected ({err}). Try again."
        with lock:
            if err is None:
                stats["ok"] += 1
                with OUT.open("a") as f:
                    f.write(json.dumps({"uid": uid, "short": short}, ensure_ascii=False) + "\n")
            else:
                stats["rej"] += 1
                with rej.open("a") as f:
                    f.write(json.dumps({"uid": uid, "error": err, "short": short}, ensure_ascii=False) + "\n")
            print(f"[{stats['ok']}/{a.n} ok, {stats['rej']} rejected] {'OK' if err is None else err}", flush=True)

    with cf.ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(work, todo))
    print("done", stats, flush=True)


if __name__ == "__main__":
    main()
