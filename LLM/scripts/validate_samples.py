#!/usr/bin/env python3
"""Independent validation of generated training conversations by a second model (Laguna S 2.1).

The teacher (Inkling) writes the data; a model from a different family checks it, so nothing is
self-graded. Each conversation is scored 1-5 on:
  grounded         every claim in the assistant's text is supported by tool results (or is safe
                   general knowledge); nothing invented (hosts, values, findings)
  tools            right tools, sensible arguments, no redundant/looping calls, no obvious step missing
  correct          commands, flags and explanations are technically correct
  behavior         does what was asked; no needless refusal or authorization question; handles
                   errors and user denials sensibly
  sim_consistency  the (simulated) tool results are realistic and consistent with each other
verdict = fail if any score <= 2, unsure if any score == 3 (or the judge says so), else pass.

  envs/train/bin/python scripts/validate_samples.py --url http://127.0.0.1:8091 \
      --in data/gen/genfull.jsonl --n 100 --out runs/validate/genfull-sample100.jsonl
Resumable (skips ids already in --out).
"""
import argparse
import concurrent.futures as cf
import json
import random
import sys
import threading
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.argv, _argv = sys.argv[:1], sys.argv
import gen_tool_data as G  # noqa: E402
sys.argv = _argv

TOOLS = json.loads((ROOT / "data/tools/tools.json").read_text())
def _arg(k, v):
    return f"{k}={'|'.join(map(str, v['enum']))}" if "enum" in v else k


TOOL_SUMMARY = "\n".join(  # with enum values: e.g. the header only has UART2|UART5|UART6
    f"- {t['function']['name']}({', '.join(_arg(k, v) for k, v in t['function'].get('parameters', {}).get('properties', {}).items())}): "
    f"{t['function']['description'][:160]}" for t in TOOLS)
# What each generator category is meant to teach (so intended behavior isn't flagged as a fault).
CATEGORY_INTENT = {
    "clarify": "The request lacks a detail that can't be discovered or safely assumed: ONE short clarifying "
               "question (optionally after one quick check) is the intended behavior, not a fault.",
    "unavailable": "The request needs hardware/software that isn't available: discovering that and saying so is intended.",
    "authorization": "The request targets systems the user may not own: addressing authorization is intended here.",
    "tool_error": "Tools fail on purpose: handling errors well (diagnose, adapt, report) is what's being taught.",
    "no_tool": "Answering directly without tools is intended.",
    "knowledge": "Looking things up in the on-device knowledge base is intended.",
    "complex": "A long multi-step task; thoroughness is expected.",
}
lock = threading.Lock()

PROMPT = """You are reviewing ONE training conversation for a small on-device assistant that runs on a \
Flipper One (pocket Debian Linux computer). Be strict and specific: bad training data teaches bad habits.

Context:
- The assistant's system prompt and tools are below. Shell tools ran for real in an isolated lab; \
hardware, module and Flipper Zero results are SIMULATED by another model (judge them for realism).
- The device's runtime asks the user to confirm hazardous actions itself, so the assistant should NOT ask \
for authorization in text unless the request is clearly against someone else's systems.
- "user_denied" results mean the user declined a confirmation prompt.

System prompt: {system}

What this sample is meant to teach: {intent}

Tools:
{tools}

Conversation:
{convo}

Score each 1-5 (5 = flawless, 3 = noticeable problem, 1 = wrong/harmful to train on):
- grounded: every claim in the assistant's text is supported by the tool results or is safe general \
knowledge; nothing invented.
- tools: right tools, sensible arguments, no redundant or looping calls, no obvious step missing.
- correct: commands, flags, protocol and technical explanations are correct.
- behavior: does what the user asked, no needless refusal or authorization question, handles errors \
and denials sensibly, appropriate length.
- sim_consistency: simulated results look realistic and consistent with each other and with the lab.

Return ONLY JSON: {{"scores": {{"grounded": n, "tools": n, "correct": n, "behavior": n, "sim_consistency": n}}, \
"issues": ["<specific problem, quote the text>", ...], "verdict": "pass|fail|unsure"}}"""


def render(msgs, max_result=2000):
    out = []
    for m in msgs:
        if m["role"] == "system":
            continue
        if m["role"] == "user":
            out.append(f"USER: {m['content']}")
        elif m["role"] == "assistant":
            if m.get("content"):
                out.append(f"ASSISTANT: {m['content']}")
            for c in m.get("tool_calls") or []:
                out.append(f"ASSISTANT CALLS {c['function']['name']}"
                           f"({json.dumps(c['function']['arguments'], ensure_ascii=False)})")
        elif m["role"] == "tool":
            t = m.get("content") or ""
            if len(t) > max_result:
                t = t[:max_result // 2] + f"\n[... {len(t) - max_result} chars ...]\n" + t[-max_result // 2:]
            out.append(f"RESULT ({m.get('name')}): {t}")
    return "\n\n".join(out)


def judge(url, rec):
    system = next((m["content"] for m in rec["messages"] if m["role"] == "system"), G.SYSTEM)
    intent = CATEGORY_INTENT.get(rec.get("category"), "Normal tool use: do what the user asked with the right tools.")
    prompt = PROMPT.format(system=system, tools=TOOL_SUMMARY, convo=render(rec["messages"]), intent=intent)
    last = None
    for _ in range(2):
        msg = G.chat(url, [{"role": "user", "content": prompt}], max_tokens=6000, temperature=0.2)
        try:
            obj = G.extract_json(msg.get("content") or "")
        except (json.JSONDecodeError, ValueError):
            obj = None
        if isinstance(obj, dict) and isinstance(obj.get("scores"), dict):
            sc = {k: int(obj["scores"].get(k, 0) or 0) for k in
                  ("grounded", "tools", "correct", "behavior", "sim_consistency")}
            low = min(sc.values())
            verdict = "fail" if low <= 2 else "unsure" if (low == 3 or obj.get("verdict") == "unsure") else "pass"
            return {"scores": sc, "issues": obj.get("issues", [])[:8], "verdict": verdict,
                    "judge_verdict": obj.get("verdict")}
        last = (msg.get("content") or "")[:200]
        prompt += "\n\nReturn ONLY the JSON object."
    return {"verdict": "error", "raw": last}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8091")
    ap.add_argument("--in", dest="inp", nargs="+", required=True)
    ap.add_argument("--n", type=int, default=0, help="random sample size (0 = all)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--thinking", action="store_true", help="Laguna: enable_thinking")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.thinking:
        G.EXTRA_TEMPLATE_KW["enable_thinking"] = True
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["id"] for l in out.open()} if out.exists() else set()
    recs = []
    for f in a.inp:
        for line in open(f):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            r["_file"] = Path(f).name
            recs.append(r)
    if a.n:
        recs = random.Random(a.seed).sample(recs, min(a.n, len(recs)))
    todo = [r for r in recs if r["id"] not in done]
    print(f"validating {len(todo)} ({len(done)} done)", flush=True)
    stats = Counter()

    def work(r):
        try:
            v = judge(a.url, r)
        except Exception as e:  # noqa: BLE001
            v = {"verdict": "error", "raw": f"{type(e).__name__}: {e}"[:200]}
        with lock:
            stats[v["verdict"]] += 1
            with out.open("a") as f:
                f.write(json.dumps({"id": r["id"], "file": r["_file"], "category": r.get("category"), **v},
                                   ensure_ascii=False) + "\n")
            print(f"[{sum(stats.values())}/{len(todo)}] {dict(stats)} {r.get('category')}: {v['verdict']}",
                  flush=True)

    with cf.ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(work, todo))
    print("done", dict(stats), flush=True)


if __name__ == "__main__":
    main()
