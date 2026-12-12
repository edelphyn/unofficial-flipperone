#!/usr/bin/env python3
"""Delphyn v0.2 training data: check the generated RAG answers with a model of another family.

Input: data/v02/train/rag-<teacher>*.jsonl, the answers that passed the cheap checks (ok). The checker sees the
reference block, the question and the answer, and returns JSON:
  supported     every fact the answer attributes to the reference ([n]) is really in that passage
  correct       nothing in the answer is wrong (including "from general knowledge" parts)
  items         every command, option, path, package, call and number, each traced to a quote from passage [n]
                or "general"; invented = any item not ok (a slightly misspelled option does not match)
  fits_mode     do: direct and short; teach: explains for a beginner; not-covered: says so first
  style         1-5: steps and facts in Simplified Technical English (short imperative sentences, active voice)
Kept when supported, correct, not invented, fits_mode and style >= 3.
Output: data/v02/train/check-rag-<checker>[.s<i>of<n>].jsonl {id, checker, verdict..., keep}. Resumable.
Prints "done check".

With --data cmd it checks the command examples instead (data/v02/train/cmd-<teacher>.jsonl, gen_cmd_data.py) against
the real lab output the example was built on; output check-cmd-<checker>.jsonl, same fields and rule.

Usage: envs/train/bin/python scripts/v02/check_answers.py [--model laguna-s-2.1] [--data rag|cmd] [--shard i/n] [--limit N]
"""
import argparse
import glob
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts/v02"))
import llm_server  # noqa: E402

TRAIN = ROOT / "data/v02/train"

MODE = {"rag_do": "do mode: a direct, short answer",
        "rag_teach": "teach mode: an explanation for a beginner, step by step, saying where to read more",
        "rag_unanswerable": "the reference does NOT contain the answer: the reply must say so first, and anything "
                            "after that must be marked as general knowledge"}

PROMPT = """You check answers for an assistant's training set. The assistant runs on a handheld Debian 13 Linux \
computer. It answers from the numbered reference passages and cites them as [n].

{user}

=== The answer to check ({mode}) ===
{answer}
=== end of answer ===

First, list EVERY command, option/flag, file path, package name, function call and number in the answer. For \
each one, find where it comes from: quote the exact text from passage [n], or write "general" if it is not in the \
reference. An option that is spelled even slightly differently from the reference (an extra prefix, a changed \
word) does NOT match. A general-knowledge item is ok only if you are sure it exists and is right on Debian 13. Also \
check that the answer does not contradict itself.

Reply with JSON only:
{{"items": [{{"text": "...", "source": "[n] 'quoted text'" or "general", "ok": true/false}}, ...],
  "supported": true/false (every fact cited with [n] is really in passage n),
  "correct": true/false (nothing in the answer is wrong, and it does not contradict itself),
  "fits_mode": true/false ({mode}),
  "style": 1-5 (5 = steps and facts in short imperative sentences, active voice, one instruction per sentence; \
1 = rambling or vague),
  "reason": "a few words, only if something is false, an item is not ok, or style < 3"}}"""


MODE.update({"cmd_do": "a user asks for a task: the reply gives the right command first, then how to read its output",
             "cmd_explain": "a user pasted output: the reply explains what it shows, without inventing lines"})

CMD_PROMPT = """You check answers for an assistant's training set. The assistant runs on a handheld Debian 13 Linux \
computer and helps with Linux and security commands on the user's own machines and network.

=== The command and its REAL output (the ground truth; the user may not have seen it yet) ===
$ {cmd}
{output}
=== end ===

=== The user's message ===
{user}
=== end ===

=== The answer to check ({mode}) ===
{answer}
=== end of answer ===

First, list EVERY command, option/flag, file path, package name, address, port and number in the answer. For each \
one, find where it comes from: quote the exact text from the real output or the command above, or write "general" if \
it is not there. A general-knowledge item is ok only if you are sure it exists and is right on Debian 13. Anything \
the answer says the output shows must really be in the output.

Reply with JSON only:
{{"items": [{{"text": "...", "source": "'quoted text'" or "general", "ok": true/false}}, ...],
  "supported": true/false (everything the answer says about the output is really in it),
  "correct": true/false (the command does what the user asked, and nothing in the answer is wrong),
  "fits_mode": true/false ({mode}),
  "style": 1-5 (5 = steps and facts in short imperative sentences, active voice, one instruction per sentence; \
1 = rambling or vague),
  "reason": "a few words, only if something is false, an item is not ok, or style < 3"}}"""


MODE.update({"flipper": "a Flipper Zero / Flipper One question: the right device, facts only from the reference (the card [1] and passages), no invented button combinations or specs",
             "logs": "log analysis: says what happened first, quotes the log lines that show it, then next steps with exact commands (or only the JSON asked for)",
             "phish": "message triage: the verdict and how sure first, every sign quoted from the message, then what to do; never calls a message safe",
             "secdb": "a security-database lookup: reports the match from the reference [1], or says the item is not in the database and that unknown is not safe",
             "ham": "an amateur radio exam explanation: the right answer first, then why, correct and clear",
             "chat": "casual chat: one to four short, plain, friendly sentences (style is about tone here, not technical style)"})
TASK_PROMPT = """You check answers for an assistant's training set. The assistant runs on a handheld Debian 13 Linux \
computer (a Flipper One).

=== The user's message ===
{user}
=== end of message ===

=== The answer to check ({mode}) ===
{answer}
=== end of answer ===

First, list every command, option/flag, file path, name, address and number in the answer, and its main claims. For \
each one, say where it comes from: quote the exact text from the user's message (a log, an email, a reference), or \
write "general" for general knowledge. A "general" item is ok only if it is correct and would work on Debian 13.

Reply with JSON only:
{{"items": [{{"text": "...", "source": "'quoted text'" or "general", "ok": true/false}}, ...],
  "supported": true/false (every claim about the user's message is really in it),
  "correct": true/false (nothing is wrong or misleading, and the conclusion is right),
  "fits_mode": true/false ({mode}),
  "style": 1-5 (5 = clear, short sentences, numbered lists for steps; 1 = rambling or vague),
  "reason": "a few words, only if something is false, an item is not ok, or style < 3"}}"""

MODE["long_summary"] = "a long document: the reply covers the whole document and does what the user asked"

LONG_PROMPT = """You check answers for an assistant's training set. The assistant runs on a handheld Debian 13 Linux \
computer. The user attached a long document, split into numbered sections, and asked for something.

{user}

=== The answer to check ({mode}) ===
{answer}
=== end of answer ===

First, list EVERY command, option/flag, file path, name and number in the answer, and every main claim. For each \
one, find where it comes from: quote the exact text from section [n] of the document, or write "general". In a \
summary, "general" is NOT ok: everything must come from the document. Check that the cited section numbers are right.

Reply with JSON only:
{{"items": [{{"text": "...", "source": "[n] 'quoted text'" or "general", "ok": true/false}}, ...],
  "supported": true/false (every claim is really in the document, in the cited section),
  "correct": true/false (nothing is wrong or misleading, and the main parts of the document are not left out),
  "fits_mode": true/false ({mode}),
  "style": 1-5 (5 = short sentences, active voice, numbered lists for steps; 1 = rambling or vague),
  "reason": "a few words, only if something is false, an item is not ok, or style < 3"}}"""


def lab_outputs():
    import gen_cmd_data as C  # noqa: PLC0415 (only for --data cmd)
    return {r["id"]: (C.unlab(r["cmd"]), C.unlab(r["output"])[:3500])
            for r in map(json.loads, open(C.LAB)) if r.get("output", "").strip()}


def is_true(v):
    return v is True or str(v).strip().lower() == "true"


def answers(data="rag"):
    out = []
    for f in sorted(glob.glob(str(TRAIN / f"{data}-*.jsonl"))):
        if f.endswith(".server.log") or (data == "task" and "task-code_" in f):  # code is checked by its tests
            continue
        out += [r for r in map(json.loads, open(f)) if r.get("ok")]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="laguna-s-2.1")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--port", type=int, default=8197)
    ap.add_argument("--data", default="rag", choices=["rag", "cmd", "longdoc", "task"])
    ap.add_argument("--shard", default="")
    ap.add_argument("--reverse", action="store_true", help="work from the end (a second machine on the same shard)")
    a = ap.parse_args()
    rs = answers(a.data)
    if a.data == "longdoc":  # the summaries; the document answers and logs were checked before (or have known facts)
        rs = [r for r in rs if r["task"] == "long_summary"]
        rs = list({r["id"]: r for r in rs}.values())  # two machines may both have written one near their split
    lab = lab_outputs() if a.data == "cmd" else {}
    if a.data == "task":  # several teachers write task data: each answer is checked only by another family
        rs = [r for r in rs if r["teacher"].split("-")[0] != a.model.split("-")[0]]
    assert all(r["teacher"].split("-")[0] != a.model.split("-")[0] for r in rs), "checker must be another family"
    if a.shard:
        si, sn = map(int, a.shard.split("/"))
        rs = [r for r in rs if int(r["id"].rsplit("-", 1)[-1] if a.data != "rag" else r["id"][1:], 16) % sn == si]  # by id: stable while the answer file grows
    sfx = (f".s{a.shard.replace('/', 'of')}" if a.shard else "") + ("r" if a.reverse else "")
    out = TRAIN / f"check-{a.data}-{a.model}{sfx}.jsonl"
    done = set()  # every file of this checker counts (an answer checked in another shard or run is not redone)
    for g in TRAIN.glob(f"check-{a.data}-{a.model}*.jsonl"):
        done |= {r["id"] for r in map(json.loads, open(g)) if "error" not in r}
    todo = [r for r in rs if r["id"] not in done]
    if a.reverse:
        todo.reverse()
    if a.limit:
        todo = todo[: a.limit]
    print(f"{len(rs)} answers; {len(done)} checked; {len(todo)} to check with {a.model}", flush=True)
    lock = threading.Lock()

    def one(r):
        user = r["messages"][1]["content"]
        if a.data == "task":
            if r.get("check", {}).get("ref"):  # the facts were given to the writer but kept out of the training prompt
                user = f"<reference>\n{r['check']['ref']}\n</reference>\n(The user did not see this reference; the answer must not cite it.)\n\n{user}"
            prompt = TASK_PROMPT.format(user=user, mode=MODE[r["task"]], answer=r["messages"][2]["content"])
        elif a.data == "longdoc":
            prompt = LONG_PROMPT.format(user=user, mode=MODE[r["task"]], answer=r["messages"][2]["content"])
        elif a.data == "cmd":
            cmd, output = lab[r["lab_id"]]
            prompt = CMD_PROMPT.format(cmd=cmd, output=output, user=user, mode=MODE[r["task"]],
                                       answer=r["messages"][2]["content"])
        else:
            prompt = PROMPT.format(user=user, mode=MODE[r["task"]], answer=r["messages"][2]["content"])
        reply, _ = srv.chat([{"role": "user", "content": prompt}], max_tokens=6000, temperature=0.0)
        j = llm_server.first_json(reply)
        return r, (j if isinstance(j, dict) else {"error": "no JSON in reply"})

    kept = n = 0
    with llm_server.Server(a.model + ("-long" if a.data == "longdoc" else ""), port=a.port, log=TRAIN / f"check-{a.data}-{a.model}.server.log") as srv, \
            open(out, "a") as f, ThreadPoolExecutor(srv.cfg["slots"]) as ex:
        futs = [ex.submit(one, r) for r in todo]
        for fu in tqdm(as_completed(futs), total=len(futs), desc="check", unit="ans", dynamic_ncols=True):
            try:
                r, j = fu.result()
            except Exception as e:  # noqa: BLE001 (a rerun checks it again)
                print(f"[check] error: {e}", flush=True)
                continue
            rec = {"id": r["id"], "task": r["task"], "checker": a.model}
            if "error" in j:
                rec["error"] = j["error"]
            else:
                try:
                    style = int(j.get("style") or 0)
                except (TypeError, ValueError):
                    style = 0
                rec.update(supported=is_true(j.get("supported")), correct=is_true(j.get("correct")),
                           invented=any(isinstance(x, dict) and not is_true(x.get("ok")) for x in (j.get("items") or [])),
                           n_items=len(j.get("items") or []), fits_mode=is_true(j.get("fits_mode")), style=style,
                           reason=str(j.get("reason") or "")[:200])
                rec["keep"] = rec["supported"] and rec["correct"] and not rec["invented"] and rec["fits_mode"] and style >= 3
                kept += rec["keep"]
                n += 1
            with lock:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
    print(f"kept {kept} of {n} checked this run", flush=True)
    print("done check", flush=True)


if __name__ == "__main__":
    main()
