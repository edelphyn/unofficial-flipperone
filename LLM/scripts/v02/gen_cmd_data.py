#!/usr/bin/env python3
"""Delphyn v0.2 training data: Linux and security commands, built on REAL output from the lab
(data/v02/lab/commands.jsonl, lab_commands.py: Debian 13 containers on an isolated network with no internet).

Two examples per lab command:
  cmd_do       a user asks for something the command does (on their own machine or network); the answer gives the
               exact command and explains how to read its output, using the real output as the example
  cmd_explain  the user pastes the real output and asks what it means (1 in 3 in teach mode)
The teacher writes the user request too, so requests vary in wording. Targets stay the lab's private addresses, framed
as the user's own network. Cheap checks: the command's program appears in a code block in the answer, and every
fenced bash block parses (bash -n). The other-family check comes later.
Output: data/v02/train/cmd-<teacher>.jsonl {id, task, lab_id, cmd, messages, teacher, checks, ok}. Resumable.
Prints "done cmd".

Usage: envs/train/bin/python scripts/v02/gen_cmd_data.py [--model laguna-s-2.1] [--limit N]
"""
import argparse
import hashlib
import json
import re
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts/v02"))
import gen_rag_answers as G  # noqa: E402  (SYSTEM, TEACH_RULE, clean, Tiiny)
import llm_server  # noqa: E402

LAB = ROOT / "data/v02/lab/commands.jsonl"
OUT_DIR = ROOT / "data/v02/train"

STYLE = """Write the answer in Simplified Technical English for the technical parts: one instruction per sentence,
imperative first, active voice, at most 20 words per step sentence, numbered steps when order matters, no idioms.
Put commands in a ```bash block, exactly as given (plain ASCII). Put a warning before a step that can change or
delete something. Say "your" network or machine; never suggest scanning or attacking systems the user does not own.
Do not mention a lab, containers or these instructions. No greeting, no closing offer."""

DO_PROMPT = """A user of the Flipper One (a handheld Debian 13 Linux computer) needs the command below. Here is the
command and its REAL output. It ran on a Debian 13 machine the user owns: a server, a virtual machine or the Flipper
One itself. Do not assume which, and do not call it the Flipper One. Addresses in 10.89.77.0/24 are the user's own
private network.

Command: {cmd}
Exit code: {exit}
Output:
```
{output}
```

Write two parts, exactly in this format:
REQUEST:
<the user's message: one or two natural sentences asking for what this command does, in their own words, without
naming the command or its options, and never "this command": ask for the task, e.g. "How do I see which ports are
open on my server?"; say "my server", "my machine" or "my network" where it matters>
ANSWER:
<the assistant's reply: first the exact command in a ```bash block, then how to read its output, pointing at the
important lines of the real output above (quote a few short lines if useful). Keep it short and direct.>

{style}"""

EXPLAIN_PROMPT = """A user of the Flipper One (a handheld Debian 13 Linux computer) ran a command on a Debian machine
they own (a server, a virtual machine or the Flipper One itself: do not assume which, and do not call it the Flipper
One) or on their own network, and pasted its output. Explain what the output means: what the important lines say, what is normal, what
needs attention, and what to do next if anything. Only state what the output shows; do not invent lines.{teach}

{style}"""
TEACH_EXTRA = """
Teach mode is on: also explain what the command and its options do, step by step, for someone new to it, and say
where to read more (the man page or tldr page)."""
USER_ASKS = ["What does this mean?", "Can you explain this output?", "Is this OK?", "What am I looking at here?",
             "Anything I should worry about?"]


# the lab's own names would leak into the answers ("lab-scanner", "passwd.lab"): renamed the same way in the
# command and its output, longest first
RENAME = [("lab-web.example", "web.example"), ("lab-web", "webserver"), ("lab-ssh", "sshbox"), ("lab-quiet", "nas"),
          ("lab-scanner", "workstation"), ("lab-api", "api"), ("lab.hashes", "old.hashes"), ("passwd.lab", "passwd.bak"),
          ("shadow.lab", "shadow.bak"), ("Lab web server", "Home web server"), ("inet lab", "inet filter")]


def unlab(text):
    for a, b in RENAME:
        text = re.sub(rf"(?<![\w.-]){re.escape(a)}(?![\w-])", b, text)
    return text


def h(s):
    return int(hashlib.sha1(s.encode()).hexdigest()[:12], 16)


def program(cmd):
    for part in re.split(r"[;&|]+", cmd):
        w = [x for x in part.strip().split() if not re.match(r"^(sudo|timeout|\d+|-[a-z]+|cd|echo|\(|env)$", x)]
        if w and not w[0].startswith(("/", "$", "'", '"')):
            return w[0].lstrip("(")
    return cmd.split()[0]


def bash_blocks(text):
    return re.findall(r"```(?:bash|sh|shell)\n(.*?)```", text, re.S)  # plain ``` blocks hold output, not code


def checks(task, cmd, answer):
    blocks = bash_blocks(answer)
    parses = all(subprocess.run(["bash", "-n"], input=b, text=True, capture_output=True).returncode == 0 for b in blocks)
    c = {"words": len(answer.split()), "bash_parses": parses,
         "mentions_lab": bool(re.search(r"(?i)\b(lab|container|podman)\b", answer))}
    if task == "cmd_do":
        c["program_in_block"] = any(program(cmd) in b for b in blocks)
        ok = c["program_in_block"]
    else:
        ok = True
    ok = ok and parses and not c["mentions_lab"] and 15 <= c["words"] <= 900
    return c, ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="laguna-s-2.1")
    ap.add_argument("--tiiny", default="")
    ap.add_argument("--port", type=int, default=8198)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"cmd-{a.model}.jsonl"
    lab = [r for r in map(json.loads, open(LAB)) if r.get("output", "").strip()]
    for r in lab:
        r["cmd"], r["output"] = unlab(r["cmd"]), unlab(r["output"])
    jobs = [(r, t) for r in lab for t in ("cmd_do", "cmd_explain")]
    done = {r["id"] for r in map(json.loads, open(out)) if "error" not in r} if out.exists() else set()
    todo = [(f"{t}-{h(r['cmd']):012x}", r, t) for r, t in jobs]
    todo = [x for x in todo if x[0] not in done]
    if a.limit:
        todo = todo[: a.limit]
    print(f"{len(lab)} lab outputs -> {len(jobs)} examples; {len(done)} done; {len(todo)} to write with {a.model}", flush=True)
    lock = threading.Lock()

    def one(i, r, task):
        output = r["output"][:3500]
        if task == "cmd_do":
            reply, _ = srv.chat([{"role": "user", "content": DO_PROMPT.format(cmd=r["cmd"], exit=r["exit"], output=output,
                                                                              style=STYLE)}], max_tokens=6000, temperature=0.5)
            m = re.search(r"REQUEST:\s*(.+?)\s*ANSWER:\s*(.+)", reply or "", re.S)
            if not m:
                return {"id": i, "error": "no REQUEST/ANSWER in reply"}
            request, answer = m.group(1).strip(), G.clean(m.group(2))
            system = G.SYSTEM
        else:
            teach = h("teach" + r["cmd"]) % 3 == 0
            request = f"I ran `{r['cmd']}` and got this:\n```\n{output}\n```\n{USER_ASKS[h(r['cmd']) % len(USER_ASKS)]}"
            if teach:
                request = G.TEACH_CUES[h("cue" + r["cmd"]) % len(G.TEACH_CUES)] + request
            reply, _ = srv.chat([{"role": "system", "content": EXPLAIN_PROMPT.format(teach=TEACH_EXTRA if teach else "",
                                                                                      style=STYLE)},
                                 {"role": "user", "content": request}], max_tokens=6000, temperature=0.4)
            answer = G.clean(reply or "")
            system = G.SYSTEM + (G.TEACH_RULE if teach else "")
        if not answer:
            return {"id": i, "error": "empty answer"}
        c, ok = checks(task, r["cmd"], answer)
        return {"id": i, "task": task, "lab_id": r.get("id"), "group": r.get("group"), "cmd": r["cmd"], "teacher": a.model,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": request},
                             {"role": "assistant", "content": answer}], "checks": c, "ok": ok}

    good = n = 0
    backend = G.Tiiny(a.tiiny) if a.tiiny else llm_server.Server(a.model, port=a.port, log=OUT_DIR / f"cmd-{a.model}.server.log")
    with backend as srv, open(out, "a") as f, ThreadPoolExecutor(srv.cfg["slots"]) as ex:
        futs = [ex.submit(one, *t) for t in todo]
        for fu in tqdm(as_completed(futs), total=len(futs), desc="cmd", unit="ex", dynamic_ncols=True):
            try:
                rec = fu.result()
            except Exception as e:  # noqa: BLE001 (not recorded; a rerun writes it)
                print(f"[cmd] error: {e}", flush=True)
                continue
            if "error" not in rec:
                n += 1
                good += rec["ok"]
            with lock:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
    print(f"{good} of {n} passed the cheap checks this run", flush=True)
    print("done cmd", flush=True)


if __name__ == "__main__":
    main()
