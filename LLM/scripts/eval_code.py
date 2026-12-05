#!/usr/bin/env python3
"""Execution-checked coding eval (pass@1) on public benchmarks, per language.

Public sets are EVAL ONLY (never trained on; they are the fixed yardstick next to our fresh,
folded-in eval rounds):
  python  HumanEval+ (164) and MBPP+ (378), EvalPlus (Apache-2.0)
  cpp     MultiPL-E HumanEval + MBPP translations (MIT)
  rust    MultiPL-E HumanEval + MBPP translations (MIT)
  c       no public set: covered by the fresh generated eval rounds (gen_code_data.py --eval)
Adding a language = one LANGS entry (MultiPL-E has ~20 more: go, js, ts, java, sh, ...).

The model is asked through an OpenAI-compatible server for the complete function, then the
program (its code + the benchmark's tests) is compiled and run in a sandbox container with no
network, memory and process limits (flab-code-eval, from the flab-code image).

  envs/train/bin/python scripts/eval_code.py --url http://127.0.0.1:8091 --langs python,cpp,rust --out runs/eval/code-<model>
"""
import argparse
import glob
import json
import re
import shlex
import subprocess
import sys
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "data/eval/code"
SANDBOX = "flab-code-eval"

LANGS = {
    "python": {"fence": "python", "name": "Python", "ext": "py", "run": "python3 {src}",
               "sets": ["humanevalplus", "mbppplus"]},
    "cpp": {"fence": "cpp", "name": "C++", "ext": "cpp", "build": "g++ -std=c++17 -O1 -o {exe} {src}", "run": "{exe}",
            "sets": ["multipl-e/humaneval-cpp", "multipl-e/mbpp-cpp"]},
    "rust": {"fence": "rust", "name": "Rust", "ext": "rs", "build": "rustc -O --edition 2021 -A warnings -o {exe} {src}",
             "run": "{exe}", "sets": ["multipl-e/humaneval-rs", "multipl-e/mbpp-rs"]},
    "c": {"fence": "c", "name": "C", "ext": "c", "build": "gcc -std=c17 -O1 -o {exe} {src} -lm", "run": "{exe}",
          "sets": []},
}
SAMPLING = {"greedy": {"temperature": 0.0}, "gemma": {"temperature": 1.0, "top_p": 0.95, "top_k": 64}}


def items(lang):
    for s in LANGS[lang]["sets"]:
        f = sorted(glob.glob(str(D / s / "**/*.parquet"), recursive=True))[0]
        for _, r in pd.read_parquet(f).iterrows():
            if s == "humanevalplus":
                yield {"set": s, "id": r.task_id, "ask": r.prompt, "test": r.test + f"\ncheck({r.entry_point})\n",
                       "header": "\n".join(l for l in r.prompt.splitlines() if l.startswith(("import ", "from ")))}
            elif s == "mbppplus":
                yield {"set": s, "id": str(r.task_id), "ask": f"{r.prompt}\nYour code should pass this test:\n{r.test_list[0]}",
                       "test": r.test, "header": "\n".join(list(r.test_imports))}
            else:  # MultiPL-E: tests start by closing the prompt's function ("}")
                t = r.tests[r.tests.index("}") + 1:] if r.tests.lstrip().startswith("}") else r.tests
                hdr = "\n".join(l for l in r.prompt.splitlines() if l.startswith(("#include", "use ", "using ")))
                yield {"set": s.split("/")[1], "id": r["name"], "ask": r.prompt, "test": t, "header": hdr}


def ask_model(url, lang, it, sampling, max_tokens):
    L = LANGS[lang]
    msg = (f"Complete this {L['name']} code. Reply with the complete function(s), signature included, in one "
           f"```{L['fence']} code block. Do not write a main function or tests.\n\n{it['ask']}")
    body = {"messages": [{"role": "user", "content": msg}], "max_tokens": max_tokens, **SAMPLING[sampling]}
    import urllib.request
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.loads(r.read())["choices"][0]["message"].get("content") or ""


FENCE = re.compile(r"```[\w+#-]*\n(.*?)```", re.S)


def strip_main(code, lang):
    """Removes a main function the model wrote anyway (the benchmark supplies its own)."""
    if lang == "python":
        return re.split(r"\nif __name__ == ['\"]__main__['\"]:", code)[0]
    m = re.search(r"(^|\n)\s*(int\s+main\s*\(|fn\s+main\s*\()", code)
    if not m:
        return code
    i = code.index("{", m.end())
    depth = 0
    for j in range(i, len(code)):
        depth += {"{": 1, "}": -1}.get(code[j], 0)
        if depth == 0:
            return code[:m.start()] + code[j + 1:]
    return code[:m.start()]


def program(lang, it, reply):
    blocks = FENCE.findall(reply)
    code = max(blocks, key=len) if blocks else reply
    code = strip_main(code, lang)
    return f"{it['header']}\n{code}\n{it['test']}\n"


def run(lang, src_text, timeout=60):
    L = LANGS[lang]
    k = uuid.uuid4().hex[:10]
    src, exe = f"/tmp/ev/{k}.{L['ext']}", f"/tmp/ev/{k}.bin"
    subprocess.run(["podman", "exec", "-i", SANDBOX, "sh", "-c", f"mkdir -p /tmp/ev && cat > {src}"],
                   input=src_text.encode(), check=True)
    steps = ([L["build"].format(src=src, exe=exe)] if "build" in L else []) + [L["run"].format(src=src, exe=exe)]
    for i, cmd in enumerate(steps):
        p = subprocess.run(["podman", "exec", SANDBOX, "timeout", "--kill-after=5", str(timeout), "sh", "-c",
                            f"cd /tmp/ev && {cmd}"], capture_output=True)
        if p.returncode != 0:
            subprocess.run(["podman", "exec", SANDBOX, "rm", "-f", src, exe])
            stage = "build" if (i == 0 and "build" in L) else ("timeout" if p.returncode == 124 else "test")
            return False, stage, p.stderr.decode(errors="replace")[-600:]
    subprocess.run(["podman", "exec", SANDBOX, "rm", "-f", src, exe])
    return True, "pass", ""


def ensure_sandbox():
    if subprocess.run(["podman", "container", "exists", SANDBOX]).returncode != 0:
        subprocess.run(["podman", "run", "-d", "--name", SANDBOX, "--network", "none", "--memory", "4g",
                        "--pids-limit", "512", "localhost/flab-code:latest", "sleep", "infinity"], check=True)
    else:
        subprocess.run(["podman", "start", SANDBOX], capture_output=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--langs", default="python,cpp,rust")
    ap.add_argument("--limit", type=int, default=0, help="items per set (0 = all)")
    ap.add_argument("--sampling", choices=list(SAMPLING), default="greedy")
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ensure_sandbox()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    report = {"url": a.url, "sampling": a.sampling, "sets": {}}
    with (out / "details.jsonl").open("w") as det:
        for lang in a.langs.split(","):
            its = list(items(lang))
            if a.limit:
                by = {}
                for it in its:
                    by.setdefault(it["set"], []).append(it)
                its = [x for v in by.values() for x in v[: a.limit]]

            def one(it):
                try:
                    reply = ask_model(a.url, lang, it, a.sampling, a.max_tokens)
                    ok, stage, err = run(lang, program(lang, it, reply))
                except Exception as e:  # noqa: BLE001
                    reply, ok, stage, err = "", False, "error", f"{type(e).__name__}: {e}"[:300]
                return it, reply, ok, stage, err

            with ThreadPoolExecutor(a.workers) as ex:
                for it, reply, ok, stage, err in ex.map(one, its):
                    key = f"{lang}/{it['set']}"
                    s = report["sets"].setdefault(key, {"n": 0, "pass": 0, "build": 0, "test": 0, "timeout": 0, "error": 0})
                    s["n"] += 1
                    s[stage if stage != "pass" else "pass"] += 1
                    det.write(json.dumps({"lang": lang, "set": it["set"], "id": it["id"], "stage": stage,
                                          "err": err, "reply": reply}) + "\n")
            for key, s in report["sets"].items():
                if key.startswith(lang + "/"):
                    s["pass@1"] = round(s["pass"] / s["n"], 3)
                    print(key, s, flush=True)
    (out / "report.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
