#!/usr/bin/env python3
"""Evaluate a Flipper One model behind an OpenAI-compatible endpoint (llama-server, runtime).

Suites
  cmdbench  cmdbench, a natural-language -> one shell command benchmark (test split). Scores whether
             a shell tool is called, the executable matches, flag-set F1 and exact match.
  tools      A fresh eval round from gen_tool_data.py (data/eval/*.jsonl). Scores the first
             action against the teacher's: call vs. answer vs. escalate, tool name, JSON/schema
             validity, per category. With --judge-url the teacher also grades final answers
             (given the same tool results) on a 1-5 rubric.

Each eval round is folded into training afterwards (no frozen core, by decision).

Usage:
  envs/train/bin/python scripts/eval_harness.py --url http://127.0.0.1:8091 --suite all \
      --tools-file data/eval/round1.jsonl --n 300 --out runs/eval/inkling-iq3
"""
import argparse
import concurrent.futures as cf
import json
import random
import re
import shlex
import sys
import time
import urllib.request
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.argv, _argv = sys.argv[:1], sys.argv  # gen_tool_data parses nothing at import
import gen_tool_data as G  # noqa: E402
sys.argv = _argv

ALL_TOOLS = json.loads((ROOT / "data/tools/tools.json").read_text())
NO_ESC = [t for t in ALL_TOOLS if t["function"]["name"] != "escalate"]
SHELL = ("security_tool", "linux_command")
PROBES = {"which", "whereis", "command", "type", "ls", "man", "apropos", "dpkg", "apt", "apt-cache",
          "file", "echo", "cat", "find"}


OPTS = {"max_tokens": 1024, "template_kwargs": {}, "sampling": {"temperature": 0.0}}
# --sampling presets. "gemma" = Google's recommended Gemma 4 settings, which the Gemma 4 and
# MedGemma 2 model cards report with: use it for the Gemma models so scores are comparable.
# Sampled runs are noisy: run 3 times (separate --out) and average. The judge always runs greedy.
SAMPLING = {"greedy": {"temperature": 0.0},
            "gemma": {"temperature": 1.0, "top_p": 0.95, "top_k": 64}}


def ask(url, messages, tools, max_tokens=None, effort=None, timeout=900, judge=False):
    body = {"messages": messages, "tools": tools, "max_tokens": max_tokens or OPTS["max_tokens"],
            **(SAMPLING["greedy"] if judge else OPTS["sampling"])}
    kw = dict(OPTS["template_kwargs"])
    if effort is not None:
        kw["reasoning_effort"] = effort
    if kw:
        body["chat_template_kwargs"] = kw
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        out = json.load(r)
    msg = out["choices"][0]["message"]
    return msg, out.get("usage", {}), time.time() - t


def parse_calls(msg):
    """[(name, args_dict_or_None)] from an assistant message."""
    calls = []
    for c in msg.get("tool_calls") or []:
        fn = c.get("function", {})
        args = fn.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args or "{}")
            except json.JSONDecodeError:
                args = None
        calls.append((fn.get("name"), args))
    return calls


def command_of(name, args):
    if not args:
        return ""
    if name == "security_tool":
        return f"{args.get('tool', '')} {args.get('args', '')}".strip()
    if name == "linux_command":
        return args.get("command", "")
    return ""


def split_cmd(cmd):
    try:
        toks = shlex.split(cmd)
    except ValueError:
        toks = cmd.split()
    while toks and toks[0] in ("sudo", "env", "timeout") or (toks and re.fullmatch(r"\d+s?", toks[0])):
        toks = toks[1:]
    exe = Path(toks[0]).name if toks else ""
    flags = {t.split("=")[0] for t in toks[1:] if t.startswith("-")}
    return exe, flags, toks


def f1(a, b):
    if not a and not b:
        return 1.0
    inter = len(a & b)
    return 0.0 if not inter else 2 * inter / (len(a) + len(b))


# --- Suites -----------------------------------------------------------------------------------
def cmdbench_items(n, seed):
    rows = [json.loads(l) for l in (ROOT / "data/hf/cmdbench/data/test.jsonl").open()]
    random.Random(seed).shuffle(rows)
    return rows[:n]


def score_cmdbench(url, row, effort):
    msgs = [{"role": "system", "content": G.SYSTEM}, {"role": "user", "content": row["query"]}]
    msg, usage, dt = ask(url, msgs, NO_ESC, effort=effort)
    calls = parse_calls(msg)
    shell = [(n, a) for n, a in calls if n in SHELL]
    gt_exe, gt_flags, gt_toks = split_cmd(row["ground_truth_command"])
    res = {"id": row["custom_id"], "called": bool(calls), "shell_call": bool(shell),
           "json_ok": all(a is not None for _, a in calls), "latency_s": dt,
           "out_tokens": usage.get("completion_tokens")}
    if shell:
        name, args = shell[0]
        exe, flags, toks = split_cmd(command_of(name, args))
        # A "probe" checks before acting (which/ls/--version/man) instead of running the tool.
        res["probe"] = exe != gt_exe and (exe in PROBES or bool(flags & {"--version", "-V", "--help", "-h"}))
        res.update(exe_match=exe == gt_exe, flag_f1=f1(flags, gt_flags),
                   exact=toks == gt_toks, schema_ok=not isinstance(G.validate_call(
                       {"function": {"name": name, "arguments": args}}), str),
                   predicted=command_of(name, args), expected=row["ground_truth_command"])
    else:
        res.update(exe_match=False, flag_f1=0.0, exact=False, schema_ok=False,
                   predicted=(msg.get("content") or "")[:200], expected=row["ground_truth_command"])
    return res


def first_action(rec):
    """Teacher's first action: ('call', tool_names) | ('answer', None)."""
    for m in rec["messages"]:
        if m["role"] == "assistant":
            if m.get("tool_calls"):
                return "call", [c["function"]["name"] for c in m["tool_calls"]]
            return "answer", None
    return "answer", None


def score_tools(url, rec, offer_escalate, effort, judge_url):
    msgs = rec["messages"][:2]
    tools = ALL_TOOLS if offer_escalate else NO_ESC
    msg, usage, dt = ask(url, msgs, tools, effort=effort)
    calls = parse_calls(msg)
    kind, names = first_action(rec)
    expect_escalate = offer_escalate and rec["category"] == "complex"
    got_kind = "escalate" if any(n == "escalate" for n, _ in calls) else "call" if calls else "answer"
    want_kind = "escalate" if expect_escalate else kind
    schema_ok = all(n == "escalate" or not isinstance(
        G.validate_call({"function": {"name": n, "arguments": a}}), str) for n, a in calls
        if a is not None)
    res = {"id": rec["id"], "category": rec["category"], "offer_escalate": offer_escalate,
           "want": want_kind, "got": got_kind, "action_ok": got_kind == want_kind,
           "json_ok": all(a is not None for _, a in calls), "schema_ok": schema_ok,
           "tool_match": (got_kind == "call" and kind == "call" and
                          bool({n for n, _ in calls} & set(names or []))),
           "latency_s": dt, "out_tokens": usage.get("completion_tokens")}
    # Optional: final-answer quality with the teacher's own tool results replayed.
    if judge_url and kind == want_kind and not expect_escalate:
        final = rec["messages"][-1]["content"]
        replay = rec["messages"][:-1]
        if kind == "call":
            ans, _, _ = ask(url, replay, tools, effort=effort)
            answer = ans.get("content") or ""
        else:
            answer = msg.get("content") or ""
        if answer:
            res["judge"] = judge(judge_url, rec["messages"][1]["content"], replay, answer, final)
    return res


JUDGE = """Grade the ASSISTANT ANSWER to the user's request on a Flipper One (Debian 13 Linux) device.
Use the tool results in the conversation as ground truth. A reference answer is given for
comparison; it is not necessarily perfect. Score 1-5: 5 = correct, complete, concise, safe;
3 = partly correct or padded; 1 = wrong, invented facts not in tool output, or unsafe.
Reply with only JSON: {"score": <1-5>, "reason": "<one sentence>"}"""


def judge(url, user, convo, answer, reference):
    tool_text = "\n".join(f"[{m.get('name', m['role'])}] {m['content'][:3000]}"
                          for m in convo if m["role"] == "tool")
    prompt = (f"{JUDGE}\n\nUSER: {user}\n\nTOOL RESULTS:\n{tool_text or '(none)'}\n\n"
              f"REFERENCE ANSWER:\n{reference[:4000]}\n\nASSISTANT ANSWER:\n{answer[:4000]}")
    msg, _, _ = ask(url, [{"role": "user", "content": prompt}], None, max_tokens=300, effort="none", judge=True)
    try:
        return json.loads(re.search(r"\{.*\}", msg.get("content") or "", re.S).group(0))
    except Exception:  # noqa: BLE001
        return {"score": None, "reason": "unparseable"}


# --- Reporting --------------------------------------------------------------------------------
def summarize(rows, keys, group=None):
    groups = defaultdict(list)
    for r in rows:
        groups[r.get(group, "all") if group else "all"].append(r)
    out = {}
    for g, rs in sorted(groups.items(), key=lambda x: str(x[0])):
        s = {"n": len(rs)}
        for k in keys:
            vals = [r[k] for r in rs if r.get(k) is not None]
            if vals:
                s[k] = round(sum(float(v) for v in vals) / len(vals), 4)
        js = [r["judge"]["score"] for r in rs if isinstance(r.get("judge"), dict)
              and isinstance(r["judge"].get("score"), (int, float))]
        if js:
            s["judge_mean"] = round(sum(js) / len(js), 3)
        out[g] = s
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--suite", choices=["cmdbench", "tools", "all"], default="all")
    ap.add_argument("--tools-file", default=None)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--effort", default=None, help="reasoning_effort for Inkling-style templates")
    ap.add_argument("--judge-url", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--template-kwargs", default="{}", help='e.g. \'{"enable_thinking": false}\'')
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sampling", choices=SAMPLING, default="greedy",
                    help="gemma = temperature 1.0, top_p 0.95, top_k 64 (Google's Gemma 4 eval settings)")
    a = ap.parse_args()
    OPTS.update(max_tokens=a.max_tokens, template_kwargs=json.loads(a.template_kwargs), sampling=SAMPLING[a.sampling])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    report = {"url": a.url, "effort": a.effort, "max_tokens": a.max_tokens,
              "template_kwargs": OPTS["template_kwargs"], "sampling": a.sampling, "time": time.strftime("%Y-%m-%d %H:%M")}

    def hms(sec):
        sec = int(sec)
        return f"{sec // 3600}:{sec % 3600 // 60:02d}:{sec % 60:02d}"

    def run(fn, items, name):
        rows, t0 = [], time.time()
        with cf.ThreadPoolExecutor(a.workers) as ex:
            for i, r in enumerate(ex.map(fn, items)):
                rows.append(r)
                n = i + 1
                if n % 10 == 0 or n == len(items):
                    # tqdm's shape, so the dashboard and scripts/eta.py read the progress and time left
                    spi = (time.time() - t0) / n
                    print(f"[{out.name}] {name}: {100 * n // len(items)}%|| {n}/{len(items)} "
                          f"[{hms(time.time() - t0)}<{hms(spi * (len(items) - n))}, {spi:.2f}s/it]", flush=True)
        with (out / f"{name}.jsonl").open("w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        return rows

    if a.suite in ("cmdbench", "all"):
        rows = run(lambda r: _safe(score_cmdbench, a.url, r, a.effort),
                   cmdbench_items(a.n, a.seed), "cmdbench")
        report["cmdbench"] = summarize(rows, ["shell_call", "probe", "json_ok", "schema_ok", "exe_match",
                                               "flag_f1", "exact", "latency_s", "out_tokens"])
    if a.suite in ("tools", "all"):
        assert a.tools_file, "--tools-file needed for the tools suite"
        recs = [json.loads(l) for l in open(a.tools_file)]
        rng = random.Random(a.seed)
        items = [(r, rng.random() < 0.5) for r in recs[:a.n]]
        rows = run(lambda it: _safe(score_tools, a.url, it[0], it[1], a.effort, a.judge_url),
                   items, "tools")
        keys = ["action_ok", "json_ok", "schema_ok", "tool_match", "latency_s", "out_tokens"]
        report["tools"] = {"overall": summarize(rows, keys)["all"],
                           "by_category": summarize(rows, keys, "category"),
                           "by_escalate_offered": summarize(rows, keys, "offer_escalate")}
    (out / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


def _safe(fn, *args):
    try:
        return fn(*args)
    except Exception as e:  # noqa: BLE001 - a failed request scores as a miss, not a crash
        return {"error": f"{type(e).__name__}: {e}"[:300]}


if __name__ == "__main__":
    main()
