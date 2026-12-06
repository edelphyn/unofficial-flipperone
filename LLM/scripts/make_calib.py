#!/usr/bin/env python3
"""Build in-domain calibration text for quantization: one file for the importance matrix and a
disjoint file for KL-divergence measurement.

Text is rendered with the model's own chat template (tool schemas included where the source
is a tool conversation), so activation statistics match what the device actually processes.

Mix (by characters): generated tool conversations, cmdbench command requests, Stack Exchange
Q&A, security Q&A (Trendyol), tldr + man/Flipper passages from the knowledge base, and some
general chat (SmolTalk) so the matrix doesn't over-specialize.

Usage: envs/train/bin/python scripts/make_calib.py --model models/inkling-2-mini \
           --calib-chars 1600000 --kld-chars 320000 --out data/calib/inkling
"""
import argparse
import glob
import json
import random
import sqlite3
from pathlib import Path

import pandas as pd
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
TOOLS = json.loads((ROOT / "data/tools/tools.json").read_text())
SYSTEM = ("You are the assistant on a Flipper One, a pocket ARM Linux computer for networking, "
          "hardware hacking and security work. Use the tools to act on the device; answer "
          "directly when no tool is needed. Be concise. Only scan, capture, transmit or emulate "
          "against networks and devices the user is authorized to test.")
SHARE = {"gen": 0.30, "cmdbench": 0.12, "se": 0.18, "security": 0.12, "reference": 0.18,
         "general": 0.10}


def jl(p):
    """Records of a JSONL file. Raw control characters are accepted; unreadable lines are skipped and counted
    (a few data/se lines were cut by the 2026-12-05 term scrub)."""
    out, bad = [], 0
    with open(p) as f:
        for l in f:
            if l.strip():
                try:
                    out.append(json.loads(l, strict=False))
                except ValueError:
                    bad += 1
    if bad:
        print(f"skipped {bad} unreadable lines in {p}", flush=True)
    return out


def items(rng):
    """Yield (bucket, kind, payload) for every candidate document, shuffled per bucket."""
    out = {k: [] for k in SHARE}
    for f in glob.glob(str(ROOT / "data/gen/*.jsonl")):
        if "rejects" not in f:
            out["gen"] += [("chat", r["messages"], TOOLS) for r in jl(f)]
    kb = ROOT / "data/hf/cmdbench/data/train.jsonl"
    for r in jl(kb):
        cmd = r["ground_truth_command"]
        tool, _, args = cmd.partition(" ")
        out["cmdbench"].append(("chat", [
            {"role": "system", "content": SYSTEM}, {"role": "user", "content": r["query"]},
            {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {
                "name": "security_tool", "arguments": {"tool": tool, "args": args}}}]}], TOOLS))
    for r in jl(ROOT / "data/se/quick.jsonl")[:20000] + jl(ROOT / "data/se/big.jsonl")[:20000]:
        if r.get("answer"):
            out["se"].append(("chat", [{"role": "user", "content": r["question"]},
                                       {"role": "assistant", "content": r["answer"]}], None))
    tr = ROOT / "data/hf/Trendyol-Cybersecurity-Instruction-Tuning-Dataset/CyberSec-Dataset_escaped.jsonl"
    for r in jl(tr)[:20000]:
        if r.get("user") and r.get("assistant"):
            out["security"].append(("chat", [{"role": "user", "content": r["user"]},
                                             {"role": "assistant", "content": r["assistant"]}], None))
    db = sqlite3.connect(f"file:{ROOT / 'data/knowledge/knowledge.db'}?mode=ro", uri=True)
    for src in ("man", "tldr", "flipper-one", "flipper-zero", "flipper-code", "cve"):
        rows = db.execute("SELECT title, text FROM docs WHERE source=? ORDER BY random() LIMIT 4000",
                          (src,)).fetchall()
        out["reference"] += [("text", f"{t}\n\n{x}", None) for t, x in rows]
    for f in sorted(glob.glob(str(ROOT / "data/hf/smol-smoltalk/data/train-*.parquet")))[:1]:
        for msgs in pd.read_parquet(f)["messages"].head(20000):
            out["general"].append(("chat", [dict(m) for m in msgs], None))
    for k in out:
        rng.shuffle(out[k])
    return out


SCHEMA_RATE = 0.2  # the tool schema is ~12K chars; include it in some conversations, not all


def render(tok, kind, payload, tools, rng=random.Random(1)):
    if kind == "text":
        return payload
    if tools and rng.random() > SCHEMA_RATE:
        tools = None
    try:
        return tok.apply_chat_template(payload, tools=tools, tokenize=False, reasoning_effort="none")
    except Exception:  # noqa: BLE001 - odd source rows (roles, formats) are just skipped
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "models/inkling-2-mini"))
    ap.add_argument("--calib-chars", type=int, default=1_600_000)   # ~400K tokens
    ap.add_argument("--kld-chars", type=int, default=320_000)       # ~80K tokens
    ap.add_argument("--out", default=str(ROOT / "data/calib/inkling"))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    tok = AutoTokenizer.from_pretrained(a.model)
    pools = items(rng)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    stats = {}
    # KLD text first (taken from the front of each pool), calibration from the rest: disjoint.
    for name, budget in (("kld", a.kld_chars), ("calib", a.calib_chars)):
        docs = []
        for bucket, share in SHARE.items():
            want, got = budget * share, 0
            while pools[bucket] and got < want:
                text = render(tok, *pools[bucket].pop())
                if text:
                    docs.append(text)
                    got += len(text)
            stats.setdefault(name, {})[bucket] = got
        rng.shuffle(docs)
        (out / f"{name}.txt").write_text("\n\n".join(docs))
    print(json.dumps(stats, indent=1))
    for name in ("calib", "kld"):
        n = len(tok((out / f"{name}.txt").read_text())["input_ids"])
        print(f"{name}.txt: {n / 1e3:.0f}K tokens")


if __name__ == "__main__":
    main()
