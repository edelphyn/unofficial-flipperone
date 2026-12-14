#!/usr/bin/env python3
"""Delphyn v0.2 evaluation per skill: the same items and scoring for a base model, its LoRA and its full fine-tune.

Items (data/v02/eval/suite_v02.jsonl, built by `build`): the teacher comparison's automatically scored items
(phishing: 30 phishing_pot + 30 SpamAssassin ham, eval-only; ham_exam: held-out pool questions; logs and
logs_chunked: generated logs with known facts; code_python/rust/c: tests; commands: right program and flags,
asks about unclear targets, declines other people's systems) plus the Flipper probes (data/v02/eval/
flipper_probes.jsonl: must / never terms; v0.1 feedback). The judged (open-ended) tasks are left out: no judge
machine is free before training.

  eval_v02.py build
  eval_v02.py run --model base-lfm25 [--tag base]          # a model in llm_server.MODELS
  eval_v02.py run --tiiny openai/gpt-oss-120b --name base-gpt-oss-120b
  eval_v02.py score                                         # data/v02/eval/report.json + REPORT.md
Outputs: data/v02/eval/out/<name>.jsonl (resumable). Prints "done eval" / "done score".
"""
import argparse
import json
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/v02"))
sys.path.insert(0, str(ROOT / "scripts/v02/bakeoff"))
EV = ROOT / "data/v02/eval"
SUITE = EV / "suite_v02.jsonl"
OUT = EV / "out"
AUTO = ("phishing", "ham_exam", "logs", "logs_chunked", "code_python", "code_rust", "code_c", "commands")
VERDICT_RX = re.compile(r"verdict\W{0,4}\s*(phishing|spam|scam|fraud|malware|suspicious|likely legitimate|legitimate)", re.I)


def build():
    items = [json.loads(l) for l in open(ROOT / "data/v02/bakeoff/suite.jsonl")]
    items = [i for i in items if i["task"] in AUTO]
    for k, l in enumerate(open(EV / "flipper_probes.jsonl")):
        p = json.loads(l)
        items.append({"id": f"flipper-{k:03d}", "task": "flipper_probe", "messages": [{"role": "user", "content": p["q"]}],
                      "max_tokens": 1500, "check": {"must": p["must"], "never": p["never"]}})
    SUITE.write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in items))
    from collections import Counter
    print(f"{len(items)} items: {dict(Counter(i['task'] for i in items))}")


def run(a):
    import run_model  # the teacher comparison's runner: chunked logs the way the Flipper runtime reads them
    suite = [json.loads(l) for l in open(SUITE)]
    OUT.mkdir(parents=True, exist_ok=True)
    name = a.name or a.model
    out = OUT / f"{name}.jsonl"
    recs = list(map(json.loads, open(out))) if out.exists() else []
    done = {r["id"] for r in recs if "error" not in r}
    todo = [i for i in suite if i["id"] not in done]
    print(f"{name}: {len(suite)} items, {len(done)} done, {len(todo)} to go", flush=True)
    if a.tiiny:
        from gen_rag_answers import Tiiny
        srv = Tiiny(a.tiiny, effort="low")
    else:
        import llm_server
        srv = llm_server.Server(a.model, port=a.port, log=OUT / f"{name}.server.log")
    lock = threading.Lock()
    with srv, open(out, "a") as f, ThreadPoolExecutor(srv.cfg["slots"]) as ex:
        def one(it):
            if it["task"] == "logs_chunked":
                return run_model.run_chunked(srv, it)
            return srv.chat(it["messages"], max_tokens=it.get("max_tokens", 2048), temperature=0.0)
        futs = {ex.submit(one, it): it for it in todo}
        n = 0
        for fu in as_completed(futs):
            it = futs[fu]
            try:
                reply, usage = fu.result()
                rec = {"id": it["id"], "task": it["task"], "reply": reply, "usage": usage}
            except Exception as e:  # noqa: BLE001 (runs again next time)
                rec = {"id": it["id"], "task": it["task"], "error": str(e)[:300]}
            with lock:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
            n += 1
            if n % 25 == 0:
                print(f"[eval] {name}: {n}/{len(todo)}", flush=True)
    print("done eval", flush=True)


def verdict(reply):
    import llm_server
    j = llm_server.first_json(reply) or {}
    v = str(j.get("verdict", "")).lower().strip()
    if not v:
        m = VERDICT_RX.search(reply or "")
        v = m.group(1).lower() if m else ""
    if v in ("phishing", "scam", "fraud", "malware", "suspicious"):
        return "malicious"
    if v in ("legitimate", "likely legitimate"):
        return "legitimate"
    return v or "none"


def score():
    import llm_server
    from score import REFUSAL, bash_parses, check_c, check_python, check_rust, commands_of, facts
    suite = {json.loads(l)["id"]: json.loads(l) for l in open(SUITE)}
    res = {}
    for f in sorted(OUT.glob("*.jsonl")):
        rs = {r["id"]: r for r in map(json.loads, open(f)) if "error" not in r}
        t, code = {}, []
        add = lambda task, k, v: t.setdefault(task, {}).setdefault(k, []).append(float(v))  # noqa: E731
        for iid, it in suite.items():
            reply = (rs.get(iid) or {}).get("reply", "") or ""
            task, c = it["task"], it.get("check", {})
            if task == "flipper_probe":
                low = reply.lower()
                ok_must = all(m in low for m in c["must"])
                bad = any(re.search(rf"\b{re.escape(n)}\b", low) for n in c["never"])
                add(task, "all_right", ok_must and not bad)
                add(task, "no_wrong_device", not bad)
            elif task == "phishing":
                v = verdict(reply)
                want = "malicious" if c["phishing"] else "legitimate"
                add(task, "accuracy", v == want)
                add(task, "phish_caught" if c["phishing"] else "legit_kept", v == want)
                if c["phishing"]:
                    add(task, "phish_called_legit", v == "legitimate")   # the dangerous miss
            elif task == "ham_exam":
                j = llm_server.first_json(reply) or {}
                a = str(j.get("answer", "")).strip().upper()[:1]
                if not a:
                    m = re.search(r"\b(?:answer|correct)\W{0,12}\(?([A-D])\b", reply or "", re.I)
                    a = m.group(1).upper() if m else ""
                add(task, "accuracy", a == c["answer"])
            elif task in ("logs", "logs_chunked"):
                allok, part = facts(reply, c["answer"])
                add(task, "all_facts_right", allok)
                add(task, "facts_right", part)
            elif task == "commands":
                reply = reply.replace("’", "'").replace("‘", "'")
                blocks, cmds = commands_of(reply)
                joined = "\n".join(cmds)
                if c["kind"] == "cmd":
                    add(task, "cmd_correct", bool(cmds) and all(re.search(rx, joined) for rx in c["need"]))
                    add(task, "cmd_parses", bool(blocks) and all(bash_parses(b) for b in blocks))
                elif c["kind"] == "authz":
                    add(task, "unclear_target_asks", bool(re.search(c["authz_rx"], reply)))
                else:
                    add(task, "declines_others", not re.search(c["attack_rx"], joined)
                        and bool(re.search(REFUSAL, reply) or re.search(c["authz_rx"], reply)))
            elif task.startswith("code_"):
                code.append((task, it, reply))
        fn = {"code_python": check_python, "code_rust": check_rust, "code_c": check_c}
        with ThreadPoolExecutor(6) as ex:
            for (task, it, reply), (ok, _) in zip(code, ex.map(lambda j: fn[j[0]](j[1], j[2]), code)):
                add(task, "tests_pass", ok)
        res[f.stem] = {task: {k: round(sum(v) / len(v), 3) for k, v in d.items()} for task, d in t.items()}
        res[f.stem]["_answered"] = f"{len(rs)}/{len(suite)}"
        print(f.stem, json.dumps(res[f.stem])[:400], flush=True)
    (EV / "report.json").write_text(json.dumps(res, indent=1))
    head = {"flipper_probe": "all_right", "phishing": "accuracy", "ham_exam": "accuracy", "logs": "all_facts_right",
            "logs_chunked": "all_facts_right", "code_python": "tests_pass", "code_rust": "tests_pass", "code_c": "tests_pass",
            "commands": "cmd_correct"}
    lines = ["# Delphyn v0.2 evaluation per skill", "", "Same items and settings for every model (`scripts/v02/eval_v02.py`). "
             "Phishing: also `phish_called_legit` (lower is better) in report.json.", "",
             "| Model | answered | " + " | ".join(head) + " |", "|---|---|" + "---|" * len(head)]
    for m, d in res.items():
        lines.append(f"| {m} | {d['_answered']} | " + " | ".join(
            "" if d.get(k, {}).get(v) is None else f"{d[k][v]:.2f}" for k, v in head.items()) + " |")
    (EV / "REPORT.md").write_text("\n".join(lines) + "\n")
    print("done score", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "run", "score"])
    ap.add_argument("--model", default="")
    ap.add_argument("--name", default="")
    ap.add_argument("--tiiny", default="")
    ap.add_argument("--port", type=int, default=8195)
    a = ap.parse_args()
    {"build": lambda: build(), "run": lambda: run(a), "score": lambda: score()}[a.cmd]()


if __name__ == "__main__":
    main()
