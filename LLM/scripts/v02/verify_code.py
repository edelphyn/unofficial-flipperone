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
    """The tests often load the solution by name (#include "x.c" / "x.h", from x import ..., mod x): the solution is
    written under every such name, and the test file alone is then built; otherwise both go in one file."""
    c = r["check"]
    ext = {"python": "py", "rust": "rs", "c": "c"}[c["lang"]]
    sol = code_block(r["messages"][2]["content"], {c["lang"], ext})
    tests = code_block(c["tests"], {c["lang"], ext}) or c["tests"]
    if c["lang"] == "python":
        names = set(re.findall(r"^\s*from\s+([A-Za-z_]\w*)\s+import", tests, re.M)) | \
            set(re.findall(r"^\s*import\s+([A-Za-z_]\w*)", tests, re.M))
        mods = {f"{n}.py": sol for n in names if n not in sys.stdlib_module_names and n not in ("pytest",)}
        if mods:
            return sandbox({**mods, "t.py": tests}, "python3 t.py", 120)
        return sandbox({"t.py": f"{sol}\n\n{tests}\n"}, "python3 t.py", 120)
    if c["lang"] == "rust":
        sol = re.sub(r"(?s)\nfn main\(\)\s*\{.*", "\n", sol)
        mods = set(re.findall(r"^\s*mod\s+(\w+)\s*;", tests, re.M))
        if mods:
            return sandbox({**{f"{m}.rs": sol for m in mods}, "t.rs": f"#![allow(unused)]\n{tests}\n"},
                           "rustc --edition 2021 -O -o t t.rs 2>&1 && ./t", 180)
        tests = re.sub(r"^\s*use\s+(crate|super|self)::[^;]*;", "", tests, flags=re.M)
        return sandbox({"t.rs": f"#![allow(unused)]\n{sol}\n{tests}\n"}, "rustc --edition 2021 -O -o t t.rs 2>&1 && ./t", 180)
    sol = re.sub(r"(?s)\nint main\s*\(.*", "\n", sol)
    incs = set(re.findall(r'#include\s+"([^"]+)"', tests))
    cc = "gcc -std=gnu99 -O1 -o t t.c -lm 2>&1 && ./t"
    if incs:
        return sandbox({**{i: sol for i in incs}, "t.c": tests}, cc, 180)
    return sandbox({"t.c": f"{sol}\n\n#include <assert.h>\n{tests}\n"}, cc, 180)


def main():
    for f in sorted(TRAIN.glob("task-code_*.jsonl")):
        rows = [json.loads(l) for l in open(f)]
        retest = "--retest-failed" in sys.argv  # after a harness fix: test the failures again
        todo = [r for r in rows if "messages" in r and (r.get("check", {}).get("verified") is None
                                                        or (retest and not r.get("ok")))]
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
