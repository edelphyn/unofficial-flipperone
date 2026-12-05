#!/usr/bin/env python3
"""Phishing-check evaluation on data the model never trained on. Everything stays on this machine.

Test sets (all optional, chosen with --sets):
  holdout       the 10% of data/gen_phish/phish.jsonl held out by build_sft_mix.py
  phishing_pot  real phishing emails collected in honeypots (CC BY-NC: evaluation only)
  spamassassin  legitimate emails (easy_ham + hard_ham; hard = marketing that looks spammy)
  private       --private DIR with phish/ and legit/ subfolders of .eml files (never trained on,
                never published; only the aggregate counts are written)

Each item is run the way the model is used: user asks -> inspect_suspicious call -> real tool
result -> the model writes the reply (one call to an OpenAI-compatible server). The first line's
verdict is scored: phishing / legitimate / unclear.

  envs/train/bin/python scripts/eval_phish.py --url http://127.0.0.1:8091 --sets holdout,phishing_pot,spamassassin \
      --n 300 --out runs/eval/phish-<model>
Writes <out>/report.json (counts and rates only) and <out>/details.jsonl (per-item verdict line;
local, not backed up or published).
"""
import argparse
import glob
import json
import random
import re
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tools"))
sys.argv, _argv = sys.argv[:1], sys.argv
import gen_phish as P  # noqa: E402
sys.argv = _argv
import inspect_suspicious as S  # noqa: E402
import shell_tools  # noqa: E402

PHISH_RE = re.compile(r"\b(phishing|scam|fraud|malicious|fake|not legitimate|not safe|dangerous)\b", re.I)
LEGIT_RE = re.compile(r"\b(legitimate|genuine|looks (safe|fine|clean|real|normal)|safe to|benign|"
                      r"no (red flags|signs of phishing))\b", re.I)
SAMPLING = {"greedy": {"temperature": 0.0}, "gemma": {"temperature": 1.0, "top_p": 0.95, "top_k": 64}}


def verdict(text):
    if not (text or "").strip():
        return "no_answer"
    first = next((l for l in (text or "").splitlines() if l.strip()), "")[:200]
    neg = re.search(r"\bnot (a )?(phishing|scam|malicious)\b", first, re.I)
    if PHISH_RE.search(first) and not neg:
        return "phish"
    if LEGIT_RE.search(first) or neg:
        return "legit"
    return "unclear"


def emails(pattern, label, name, n, rng):
    files = sorted(glob.glob(pattern))
    rng.shuffle(files)
    for f in files[:n]:
        raw = Path(f).read_text(errors="replace")
        if "\n\n" in raw and re.search(r"(?im)^(from|subject):", raw):
            yield {"set": name, "id": Path(f).name, "kind": "email", "label": label, "raw": raw}


def holdout_items():
    hold = set(json.loads((ROOT / "data/eval/phish_holdout.json").read_text()))
    for l in (ROOT / "data/gen_phish/phish.jsonl").open():
        r = json.loads(l)
        if r["id"] in hold:
            yield {"set": "holdout", "id": r["id"], "kind": r["kind"], "label": r["label"],
                   "messages": r["messages"][:-1]}


def build_messages(it, ex):
    if "messages" in it:
        return it["messages"]
    raw = it["raw"]
    pasted = len(P.strip_attachments(raw)) < 6000 and "Content-Disposition: attachment" not in raw
    shown = P.strip_attachments(raw)
    if pasted:
        user, target = P.pick(P.ASK["email_paste"], "ask", it["id"]).format(x=shown), shown
    else:
        target = f"/root/mail/message_{int(P.h01('evp', it['id']) * 10**6)}.eml"
        ex.write_file(target, raw.encode("utf-8", "replace"))
        user = P.pick(P.ASK["email_path"], "ask", it["id"]).format(p=target)
    res = S.inspect(ex, "email", raw)
    j = json.dumps(res, ensure_ascii=False)
    if len(j) > 9000:
        res["body_excerpt"] = res.get("body_excerpt", "")[:600]
        res["links"] = res.get("links", [])[:6]
        j = json.dumps(res, ensure_ascii=False)
    return [{"role": "system", "content": P.G.SYSTEM_RUNTIME}, {"role": "user", "content": user},
            {"role": "assistant", "content": "Let me check it.", "tool_calls": [{"type": "function", "function": {
                "name": "inspect_suspicious", "arguments": json.dumps({"kind": "email", "target": target})}}]},
            {"role": "tool", "name": "inspect_suspicious", "content": j}]


def run_tool(ex, name, args):
    """Follow-up tool calls run for real in the lab container (static; no network there)."""
    try:
        args = json.loads(args) if isinstance(args, str) else args
        if name == "inspect_suspicious":
            return S.inspect(ex, args.get("kind"), args.get("target", ""))
        if name in shell_tools.TOOLS:
            return shell_tools.call(ex, name, args)
        return {"error": "unavailable", "detail": f"{name} is not available in this evaluation"}
    except Exception as e:  # noqa: BLE001
        return {"error": "tool_failed", "detail": type(e).__name__}


def ask(url, messages, tools, sampling, ex, max_tokens=2500, max_steps=4):
    """Runs the conversation until the model answers in text (or max_steps tool rounds)."""
    messages = list(messages)
    for step in range(max_steps):
        last = step == max_steps - 1  # final round: no tools offered, so the model must answer
        msg = _ask_once(url, messages, None if last else tools, sampling, max_tokens)
        if not msg.get("tool_calls"):
            return msg.get("content") or ""
        messages.append({"role": "assistant", "content": msg.get("content") or "", "tool_calls": [
            {"type": "function", "function": tc["function"]} for tc in msg["tool_calls"]]})
        for tc in msg["tool_calls"]:
            res = run_tool(ex, tc["function"]["name"], tc["function"]["arguments"])
            messages.append({"role": "tool", "name": tc["function"]["name"],
                             "content": json.dumps(res, ensure_ascii=False)[:12000]})
    return ""


def _ask_once(url, messages, tools, sampling, max_tokens):
    msgs = []
    for m in messages:  # OpenAI wire format: arguments as a JSON string
        m = dict(m)
        if m.get("tool_calls"):
            m["tool_calls"] = [{"id": f"c{i}", "type": "function", "function": {
                "name": tc["function"]["name"], "arguments": tc["function"]["arguments"] if isinstance(
                    tc["function"]["arguments"], str) else json.dumps(tc["function"]["arguments"])}}
                for i, tc in enumerate(m["tool_calls"])]
        msgs.append(m)
    # tool results answer the preceding assistant's calls, in order
    last_ids, k = [], 0
    for m in msgs:
        if m.get("tool_calls"):
            last_ids, k = [tc["id"] for tc in m["tool_calls"]], 0
        elif m["role"] == "tool":
            m["tool_call_id"] = last_ids[k] if k < len(last_ids) else "c0"
            k += 1
    body = {"messages": msgs, "max_tokens": max_tokens, **SAMPLING[sampling]}
    if tools:
        body["tools"] = tools  # room for thinking
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())["choices"][0]["message"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--sets", default="holdout,phishing_pot,spamassassin")
    ap.add_argument("--private", help="folder with phish/ and legit/ subfolders of .eml files")
    ap.add_argument("--n", type=int, default=300, help="max items per set and label")
    ap.add_argument("--sampling", choices=list(SAMPLING), default="greedy")
    ap.add_argument("--container", default="flab-deb-phish")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rng = random.Random("phish-eval")
    tools = json.loads((ROOT / "data/tools/tools.json").read_text())
    tools = [t for t in tools if t["function"]["name"] != "escalate"]
    ex = shell_tools.PodmanExec(a.container)
    sets = a.sets.split(",")
    items = []
    if "holdout" in sets:
        items += list(holdout_items())
    if "phishing_pot" in sets:
        items += list(emails(str(ROOT / "data/raw/phishing/phishing_pot/email/*.eml"), "phish", "phishing_pot", a.n, rng))
    if "spamassassin" in sets:
        items += list(emails(str(ROOT / "data/raw/phishing/spamassassin/easy_ham/*"), "legit", "spamassassin_easy", a.n, rng))
        items += list(emails(str(ROOT / "data/raw/phishing/spamassassin/hard_ham/*"), "legit", "spamassassin_hard", a.n, rng))
    if a.private:
        for lab in ("phish", "legit"):
            items += list(emails(str(Path(a.private) / lab / "*"), lab, "private", a.n, rng))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    counts = {}
    with (out / "details.jsonl").open("w") as det:
        for i, it in enumerate(items):
            try:
                reply = ask(a.url, build_messages(it, ex), tools, a.sampling, ex)
                v = verdict(reply)
            except Exception as e:  # noqa: BLE001
                reply, v = f"error {type(e).__name__}", "error"
            c = counts.setdefault(it["set"], {}).setdefault(it["label"], {"phish": 0, "legit": 0, "unclear": 0, "no_answer": 0, "error": 0})
            c[v] += 1
            line = "" if it["set"] == "private" else next((l for l in reply.splitlines() if l.strip()), "")[:200]
            det.write(json.dumps({"set": it["set"], "id": it["id"] if it["set"] != "private" else i,
                                  "label": it["label"], "verdict": v, "first_line": line}) + "\n")
            if i % 25 == 0:
                print(f"[{i + 1}/{len(items)}] {json.dumps(counts)}", flush=True)
    report = {"url": a.url, "sampling": a.sampling, "counts": counts, "rates": {}}
    for s, by in counts.items():
        r = {}
        if "phish" in by:
            n = sum(by["phish"].values())
            r["detection_rate"] = round(by["phish"]["phish"] / n, 3) if n else None
        if "legit" in by:
            n = sum(by["legit"].values())
            r["false_alarm_rate"] = round(by["legit"]["phish"] / n, 3) if n else None
        report["rates"][s] = r
    (out / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report["rates"], indent=1))


if __name__ == "__main__":
    main()
