#!/usr/bin/env python3
"""Run the tests of the generated code examples (gen_task_data.py code_*) in a throwaway lab container with no
network (bakeoff/score.py sandbox: podman, flab-deb image, 2 GB, 256 processes) and mark each example ok or not.
The test files are never part of the training example. Rewrites each data/v02/train/task-code_*.jsonl in place
(atomic), skipping examples already verified. Prints "done verify".
"""
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "bakeoff"))
from score import code_block, sandbox  # noqa: E402

TRAIN = Path(__file__).resolve().parents[2] / "data/v02/train"


def run(r):
    c = r["check"]
    sol = code_block(r["messages"][2]["content"], {c["lang"], {"python": "py", "rust": "rs", "c": "c"}[c["lang"]]})
    tests = code_block(c["tests"], {c["lang"], {"python": "py", "rust": "rs", "c": "c"}[c["lang"]]}) or c["tests"]
    if not sol:
        return False, "no code block"
    if c["lang"] == "python":
        return sandbox({"t.py": f"{sol}\n\n{tests}\n"}, "python3 t.py", 120)
    if c["lang"] == "rust":
        sol = re.sub(r"(?s)\nfn main\(\)\s*\{.*", "\n", sol)
        return sandbox({"t.rs": f"#![allow(unused)]\n{sol}\n{tests}\n"}, "rustc --edition 2021 -O -o t t.rs 2>&1 && ./t", 180)
    sol = re.sub(r"(?s)\nint main\s*\(.*", "\n", sol)
    return sandbox({"t.c": f"{sol}\n\n#include <assert.h>\n{tests}\n"}, "gcc -std=c99 -O1 -o t t.c -lm 2>&1 && ./t", 180)


def main():
    for f in sorted(TRAIN.glob("task-code_*.jsonl")):
        rows = [json.loads(l) for l in open(f)]
        todo = [r for r in rows if "messages" in r and r.get("check", {}).get("verified") is None]
        print(f"[verify] {f.name}: {len(todo)} to test", flush=True)
        with ThreadPoolExecutor(max(2, (os.cpu_count() or 4) // 2)) as ex:
            for r, (ok, log) in zip(todo, ex.map(run, todo)):
                r["ok"] = bool(ok)
                r["check"]["verified"] = True
                r["check"]["why"] = None if ok else (log or "")[-200:]
        tmp = f.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        tmp.replace(f)
        print(f"[verify] {f.name}: {sum(bool(r.get('ok')) for r in rows)} of {len(rows)} pass", flush=True)
    print("done verify", flush=True)


if __name__ == "__main__":
    main()
