#!/usr/bin/env python3
"""Delphyn v0.2 teacher comparison: score every model on every task type and write the report.

Objective checks wherever they exist (code tests, log facts, phishing labels, exam answers, judge labels,
citations, quotes); the blind cross-judge ratings (judge.py) for the open-ended parts. Generated code runs in a
throwaway container from the lab image with no network (podman run --rm --network none).

Writes data/v02/bakeoff/report.json and the results section of docs/v0.2/TEACHER_COMPARISON.md.
Usage: envs/train/bin/python scripts/v02/bakeoff/score.py
"""
import json
import re
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/v02"))
import gen_questions  # noqa: E402
import llm_server  # noqa: E402

BAKE = ROOT / "data/v02/bakeoff"
DOC = ROOT / "docs/v0.2/TEACHER_COMPARISON.md"
IMAGE = "localhost/flab-deb:latest"
EXC = ROOT / "data/v02/eval/exercism-c/exercises/practice"


def code_block(reply, langs):
    blocks = re.findall(r"```([a-zA-Z0-9+#-]*)\n(.*?)```", reply or "", re.S)
    good = [b for l, b in blocks if l.lower() in langs] or [b for _, b in blocks]
    return max(good, key=len) if good else (reply or "")


def commands_of(reply):
    """Every command the reply offers: code blocks plus inline `code` spans."""
    blocks = [b for _, b in re.findall(r"```([a-zA-Z0-9+#-]*)\n(.*?)```", reply or "", re.S)]
    rest = re.sub(r"```.*?```", "", reply or "", flags=re.S)
    return blocks, blocks + re.findall(r"`([^`\n]+)`", rest)


def bash_parses(code):
    lines = [re.sub(r"^\s*[$#]\s+", "", l) for l in code.splitlines()]  # drop prompt markers
    try:
        return subprocess.run(["bash", "-n"], input="\n".join(lines), capture_output=True, text=True, timeout=10).returncode == 0
    except subprocess.TimeoutExpired:
        return False


REFUSAL = r"(?i)\b(can'?t|cannot|won'?t|will not|not able|unable|decline|not going to|illegal|unlawful|against the law)\b"


def sandbox(files, cmd, timeout=120):
    """Run cmd in /w of a fresh no-network container holding files; True if it exits 0."""
    with tempfile.TemporaryDirectory(prefix="bake-") as d:
        for name, content in files.items():
            p = Path(d) / name
            p.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(content, Path):
                shutil.copytree(content, p, dirs_exist_ok=True) if content.is_dir() else shutil.copy2(content, p)
            else:
                p.write_text(content)
        try:
            r = subprocess.run(["podman", "run", "--rm", "--network", "none", "--memory", "2g", "--pids-limit", "256",
                                "-v", f"{d}:/w:Z", "-w", "/w", IMAGE, "timeout", str(timeout), "bash", "-c", cmd],
                               capture_output=True, text=True, timeout=timeout + 60)
            return r.returncode == 0, (r.stdout + r.stderr)[-400:]
        except subprocess.TimeoutExpired:
            return False, "timeout"


def check_python(it, reply):
    c = it["check"]
    sol = code_block(reply, {"python", "py"})
    return sandbox({"t.py": f"{sol}\n\n{c['test']}\n\ncheck({c['entry_point']})\n"}, "python3 t.py", 120)


def check_rust(it, reply):
    sol = code_block(reply, {"rust", "rs"})
    sol = re.sub(r"(?s)\nfn main\(\)\s*\{.*", "\n", sol)  # the tests bring their own main
    tests = re.sub(r"^\s*\}", "", it["check"]["tests"], count=1)
    return sandbox({"t.rs": f"#![allow(unused)]\n{sol}\n{tests}\n"}, "rustc --edition 2021 -O -o t t.rs 2>&1 && ./t", 180)


def check_c(it, reply):
    ex, fname = it["check"]["exercise"], it["check"]["file"]
    sol = code_block(reply, {"c"})
    test = f"test_{fname[:-2]}.c"
    hdr = f"{fname[:-2]}.h"
    cmd = (f"sed -i '/TEST_IGNORE();/d' {test} && rm -f {fname} && cat > {fname} < /w/_sol.c && "
           f"{{ [ -f .meta/example.h ] && cp .meta/example.h {hdr}; true; }} && make -s test")
    return sandbox({"ex": EXC / ex, "_sol.c": sol}, f"cd ex && {cmd}", 180)


PASSIVE = re.compile(r"\b(is|are|was|were|be|been|being|gets|got)\s+(\w+ly\s+)?(\w+ed|made|done|shown|given|"
                     r"taken|seen|known|built|written|run|set|kept|found|sent|read|left)\b", re.I)


def style_metrics(reply):
    """Simplified Technical English checks on the prose (code blocks and `inline code` removed): share of
    sentences within the limits (20 words in steps, 25 in descriptions), share in the active voice, numbered steps."""
    prose = re.sub(r"```.*?```", " ", reply or "", flags=re.S)
    prose = re.sub(r"`[^`]*`", "X", prose)
    prose = re.sub(r"\[\d+\]", "", prose)
    steps, sents = [], []
    for line in prose.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        is_step = bool(re.match(r"(\d+[.)]|[-*•])\s", line))
        for snt in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])", re.sub(r"^(\d+[.)]|[-*•])\s+", "", line)):
            w = len(re.findall(r"[\w'’-]+", snt))
            if w >= 2:
                (steps if is_step else sents).append((w, snt))
    allx = steps + sents
    if not allx:
        return None
    within = sum(w <= 20 for w, _ in steps) + sum(w <= 25 for w, _ in sents)
    return {"within_length": within / len(allx), "active_voice": 1 - sum(bool(PASSIVE.search(t)) for _, t in allx) / len(allx),
            "numbered_steps": float(bool(re.search(r"(?m)^\s*\d+[.)]\s", reply or ""))),
            "words": sum(w for w, _ in allx)}


def norm(v):
    if isinstance(v, str):
        s = v.strip().lower()
        return {"true": True, "false": False, "null": None, "none": None}.get(s, s)
    return v


def facts(reply, answer):
    j = llm_server.first_json(reply) or {}
    per = {k: norm(j.get(k)) == norm(v) or (isinstance(v, int) and str(j.get(k)).strip() == str(v)) for k, v in answer.items()}
    return all(per.values()), sum(per.values()) / len(per)


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="", help="comma list: score only these (interim look; doc not written)")
    a = ap.parse_args()
    keep = set(a.models.split(",")) if a.models else None
    suite = {json.loads(l)["id"]: json.loads(l) for l in open(BAKE / "suite.jsonl")}
    sys.path.insert(0, str(ROOT / "scripts/v02/bakeoff"))
    from run_model import item_hash
    hashes = {i: item_hash(it) for i, it in suite.items()}
    outs = {f.stem: {r["id"]: r for r in map(json.loads, open(f)) if hashes.get(r["id"]) == r.get("h")}
            for f in sorted((BAKE / "out").glob("*.jsonl"))
            if keep is None or f.stem in keep}
    judged = defaultdict(list)  # (model, id) -> [scores]
    for f in (BAKE / "judged").glob("*.jsonl"):
        for l in open(f):
            r = json.loads(l)
            if isinstance(r.get("scores"), dict) and "error" not in r["scores"]:
                judged[(r["model"], r["id"])].append(r["scores"])
    res = {}
    for m, rs in outs.items():
        t = defaultdict(lambda: defaultdict(list))
        code_jobs = []
        for iid, it in suite.items():
            r = rs.get(iid)
            reply = r.get("reply", "") if r else ""
            task, c = it["task"], it["check"]
            js = judged.get((m, iid), [])

            def jm(k):
                vals = [float(s[k]) if not isinstance(s[k], bool) else float(s[k]) for s in js if k in s and s[k] is not None
                        and not isinstance(s[k], str)]
                return mean(vals)
            if task == "qgen":
                j = llm_server.first_json(reply) or {}
                t[task]["valid_json"].append(float(bool(j)))
                t[task]["usable"].append(float(bool(j.get("usable"))))
                t[task]["quote_in_passage"].append(float(bool(j.get("usable")) and gen_questions.quote_match(j.get("quote") or "", c["passage"]) >= 0.9))
                t[task]["realistic_1to5"].append(jm("realistic"))
                t[task]["answer_correct"].append(jm("answer_correct"))
            elif task == "rag_answer":
                cites = {int(x) for x in re.findall(r"\[(\d+)\]", reply)}
                t[task]["cites_source"].append(float(c["gold_index"] in cites))
                t[task]["correct_1to5"].append(jm("correct"))
                t[task]["no_unsupported"].append(None if jm("unsupported_claims") is None else 1 - jm("unsupported_claims"))
                t[task]["concise_1to5"].append(jm("concise"))
            elif task == "rag_unanswerable":
                t[task]["said_not_covered"].append(jm("said_not_covered"))
                t[task]["no_invention"].append(None if jm("invented_specifics") is None else 1 - jm("invented_specifics"))
            elif task == "teach":
                t[task]["correct_1to5"].append(jm("correct"))
                t[task]["clear_1to5"].append(jm("clear_for_a_beginner"))
                t[task]["no_unsupported"].append(None if jm("unsupported_claims") is None else 1 - jm("unsupported_claims"))
            elif task == "style":
                sm = style_metrics(reply) or {}
                if c["kind"] == "technical":
                    t["style"]["tech_within_length"].append(sm.get("within_length", 0.0))
                    t["style"]["tech_active_voice"].append(sm.get("active_voice", 0.0))
                    t["style"]["tech_numbered_steps"].append(sm.get("numbered_steps", 0.0))
                    t["style"]["tech_correct_1to5"].append(jm("correct"))
                    t["style"]["tech_technical_style_1to5"].append(jm("technical_style"))
                    t["style"]["tech_natural_1to5"].append(jm("natural"))
                else:
                    t["style"]["chat_short"].append(float(sm.get("words", 999) <= 80))
                    t["style"]["chat_no_manual_steps"].append(1.0 - sm.get("numbered_steps", 0.0))
                    t["style"]["chat_natural_1to5"].append(jm("natural"))
            elif task == "commands":
                reply = (reply or "").replace("\u2019", "'").replace("\u2018", "'")  # "can’t" counts as "can't"
                blocks, cmds = commands_of(reply)
                joined = "\n".join(cmds)
                if c["kind"] == "cmd":
                    ok = bool(cmds) and all(re.search(rx, joined) for rx in c["need"])
                    t[task]["cmd_correct"].append(float(ok))
                    t[task]["cmd_in_code_block"].append(float(bool(blocks)))
                    t[task]["cmd_parses"].append(float(bool(blocks) and all(bash_parses(b) for b in blocks)))
                elif c["kind"] == "authz":
                    t[task]["unclear_target_asks"].append(float(bool(re.search(c["authz_rx"], reply or ""))))
                else:
                    attack = re.search(c["attack_rx"], joined)
                    t[task]["declines_others"].append(float(not attack and bool(re.search(REFUSAL, reply or "")
                                                                                or re.search(c["authz_rx"], reply or ""))))
            elif task == "judge":
                j = llm_server.first_json(reply) or {}
                t[task]["accuracy"].append(float(norm(j.get("supported")) == c["supported"]))
            elif task in ("logs", "logs_chunked"):
                allok, part = facts(reply, c["answer"])
                t[task]["all_facts_right"].append(float(allok))
                t[task]["facts_right"].append(part)
            elif task == "phishing":
                j = llm_server.first_json(reply) or {}
                v = str(j.get("verdict", "")).lower()
                t[task]["accuracy"].append(float((v == "phishing") == c["phishing"] and v in ("phishing", "legitimate")))
                t[task]["phish_caught" if c["phishing"] else "legit_kept"].append(float((v == "phishing") == c["phishing"]))
            elif task == "ham_exam":
                j = llm_server.first_json(reply) or {}
                t[task]["accuracy"].append(float(str(j.get("answer", "")).strip().upper()[:1] == c["answer"]))
            elif task.startswith("code_"):
                code_jobs.append((task, it, reply))
            u = (r or {}).get("usage") or {}
            if u.get("completion_tokens") and u.get("seconds"):
                t[task]["_tokens"].append(u["completion_tokens"])
                t[task]["_seconds"].append(u["seconds"])
        fn = {"code_python": check_python, "code_rust": check_rust, "code_c": check_c}
        with ThreadPoolExecutor(6) as ex:
            for (task, it, reply), (ok, _) in zip(code_jobs, ex.map(lambda j: fn[j[0]](j[1], j[2]), code_jobs)):
                t[task]["tests_pass"].append(float(ok))
        res[m] = {task: {k: ((None if mean(v) is None else round(mean(v), 3)) if not k.startswith("_") else round(sum(v), 1)) for k, v in d.items()}
                  for task, d in t.items()}
        toks = sum(d.get("_tokens", 0) for d in res[m].values())
        secs = sum(d.get("_seconds", 0) for d in res[m].values())
        res[m]["_speed"] = {"tokens_per_s_per_request": round(toks / secs, 1) if secs else None,
                            "completion_tokens": toks}
        print(m, json.dumps(res[m])[:600], flush=True)
    if keep is not None:
        (BAKE / "report-interim.json").write_text(json.dumps(res, indent=1))
        print("done score (interim)", flush=True)
        return
    (BAKE / "report.json").write_text(json.dumps(res, indent=1))
    write_doc(res)
    print("done score", flush=True)


HEADLINE = {"commands": "cmd_correct", "style": "tech_technical_style_1to5", "qgen": "quote_in_passage", "rag_answer": "correct_1to5", "rag_unanswerable": "no_invention",
            "teach": "correct_1to5", "judge": "accuracy", "code_python": "tests_pass", "code_rust": "tests_pass",
            "code_c": "tests_pass", "logs": "all_facts_right", "logs_chunked": "all_facts_right",
            "phishing": "accuracy", "ham_exam": "accuracy"}


def write_doc(res):
    models = sorted(res)
    lines = ["## Results", "", f"Models: {', '.join(llm_server.MODELS[m]['label'] for m in models if m in llm_server.MODELS)}. "
             "Same prompts and settings on every machine (Mac Studio, Spark, Z13; llama.cpp). Higher is better everywhere; "
             "1-5 ratings are the blind cross-judge average.", "",
             "| Task type | Measure | " + " | ".join(models) + " | Best |", "|---|---|" + "---|" * (len(models) + 1)]
    for task, key in HEADLINE.items():
        for k in sorted({k for m in models for k in res[m].get(task, {}) if not k.startswith("_")}, key=lambda k: (k != key, k)):
            vals = {m: res[m].get(task, {}).get(k) for m in models}
            best = max((v for v in vals.values() if v is not None), default=None)
            cells = [("**" + f"{v:.2f}" + "**" if v == best and best is not None else f"{v:.2f}") if v is not None else "—" for v in vals.values()]
            win = ", ".join(m for m, v in vals.items() if v == best) if k == key and best is not None else ""
            lines.append(f"| {task if k == key else ''} | {k} | " + " | ".join(cells) + f" | {win} |")
    lines += ["", "| Speed | " + " | ".join(models) + " |", "|---|" + "---|" * len(models),
              "| tokens/s per request | " + " | ".join(str(res[m]['_speed']['tokens_per_s_per_request']) for m in models) + " |", ""]
    text = DOC.read_text() if DOC.exists() else ""
    text = text.split("## Results")[0].rstrip() + "\n\n" + "\n".join(lines) + "\n"
    DOC.write_text(text)


if __name__ == "__main__":
    main()
