#!/usr/bin/env python3
"""Delphyn v0.2 training data: grounded answers to the checked teacher questions (docs/v0.2/RAG.md format).

For every TRAIN-split question that passed the check (qcheck-*.jsonl keep) and is not a near-duplicate
(dedupe.jsonl), the runtime's prompt is rebuilt as the device will see it: a <reference> block with the right
passage and 4 search look-alikes (BM25 from the same pack), in random order, then the question. In teach mode the
user message starts with a teach cue. The teacher writes the answer following the RAG answer rules and STYLE.md.
About 1 in 5 questions also gets an "unanswerable" copy: the right passage is withheld, and the answer must say
the reference doesn't cover it.

Cheap checks on every answer (recorded; the other-family check comes later in check_answers):
  answered:      cites the right passage [k], cites no number outside the reference
  unanswerable:  says the reference doesn't cover it
Output: data/v02/train/rag-<teacher>.jsonl {id, task, pack, passage_id, gold_index, question, messages
(system/user/assistant, the training example), teacher, checks, ok}. Resumable; prints "done rag".
Held-out questions are never used (they are the test set).

Usage: envs/train/bin/python scripts/v02/gen_rag_answers.py [--model gpt-oss-120b-medium] [--limit N] [--shard i/n]
"""
import argparse
import glob
import hashlib
import json
import random
import re
import sqlite3
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts/v02"))
import llm_server  # noqa: E402

GEN = ROOT / "data/v02/gen"
PACKS = ROOT / "data/v02/packs"
OUT_DIR = ROOT / "data/v02/train"

# what the device's system prompt says (the training example uses this one)
SYSTEM = """You are Delphyn, the assistant on a Flipper One (a handheld Debian 13 Linux computer). The \
user's message may include a <reference> block of numbered passages found by searching public documentation.
- Answer from the reference when it covers the question, and cite the passages you used as [1], [2].
- If the reference doesn't cover the question, say so plainly; you may then add what you know, clearly marked \
as not from the reference. Never invent facts, commands or options.
- You cannot run commands: give the exact command for the user to run and say how to read its output.
- Technical answers use Simplified Technical English; casual replies are plain and friendly."""
TEACH_RULE = "\n- Teach mode is on: explain the idea and why it works, step by step, for someone new to it, and say \
where to read more."

# extra writing instructions for the teacher only (not part of the training example)
TEACHER_RULES = """
How to write the answer (follow exactly):
- First sentence: the direct answer. Then only the detail needed.
- Cite with [n] right after each sentence that uses passage n. Cite only passages you really used.
- Steps, commands, settings and facts use Simplified Technical English: one instruction per sentence, imperative \
first ("Run…", "Open…"), active voice, at most 20 words per step sentence and 25 per description sentence, number \
the steps when order matters, no idioms or phrasal verbs ("set up" -> "configure"), keep articles ("Open the file").
- Commands, options, paths and code stay exact, in `code` or a ```bash block.
- Put any warning before the step it applies to.
- Do not mention "the passage", "the reference block" or these rules; say "the documentation" or cite [n].
- Do not say the same thing twice. No greeting, no "Great question", no closing offer.
- Use plain ASCII hyphens and quotes in commands and code."""
TEACH_WRITING = """
- Teach mode: 120-350 words. Explain what it is, why it works that way, and how to do it or read the result \
yourself; then say where to read more (the man page, the RFC section, the document). Plain conversational \
sentences for the explanation; technical style for any steps. Cite [n] as usual."""
UNANSWERABLE_RULE = """
- The reference does NOT answer this question. Say so in the first sentence ("The reference doesn't cover …"). \
Then, only if you are sure, add a short answer from general knowledge, starting with "From general knowledge:". \
Do not cite a passage for facts it doesn't contain."""
TEACH_CUES = ["Teach me: ", "Explain as you go: ", "I'm new to this, explain it step by step: ", "Teach mode. ",
              "Can you explain this so I understand it? "]
NOT_COVERED = re.compile(r"(?i)(doesn't|does not|don't|do not|isn't|is not)\s+(cover|mention|include|say|answer|"
                         r"contain|describe|explain|list|address)|not (covered|in the reference|mentioned)|"
                         r"reference (has|gives) no|no information")


def h(s):
    return int(hashlib.sha1(s.encode()).hexdigest()[:12], 16)


def questions():
    keep, seen = {}, set()
    for f in GEN.glob("qcheck-*.jsonl"):
        for r in map(json.loads, open(f)):
            if "error" not in r:
                keep[(r["pack"], str(r["passage_id"]), r["question"])] = r["keep"]
    dup = set()
    if (GEN / "dedupe.jsonl").exists():
        dup = {(r["pack"], str(r["passage_id"]), r["question"]) for r in map(json.loads, open(GEN / "dedupe.jsonl"))
               if r["dup_of"]}
    out = []
    for f in sorted(glob.glob(str(GEN / "questions-*.jsonl"))):
        for r in map(json.loads, open(f)):
            k = (r["pack"], str(r["passage_id"]), r.get("question", ""))
            if r.get("split") == "train" and r.get("grounded") and keep.get(k) and k not in dup and k not in seen:
                seen.add(k)
                out.append(r)
    return out


def lookalikes(db, question, gold_id, gold_title, n, other_doc=False):
    words = re.findall(r"[A-Za-z0-9_.-]{3,}", question)[:12]
    m = " OR ".join(f'"{w}"' for w in words) or '"linux"'
    rows = db.execute("SELECT p.id, p.title, p.text, p.source FROM passages_fts f JOIN passages p ON p.id=f.rowid "
                      "WHERE passages_fts MATCH ? ORDER BY bm25(passages_fts, 5, 1) LIMIT ?", (m, n + 10)).fetchall()
    rows = [r for r in rows if r[0] != gold_id and not (other_doc and r[1] == gold_title)]
    return rows[:n]


def reference(ps):
    return "<reference>\n" + "\n\n".join(f"[{i + 1}] {t} · {s}\n{x[:1800]}" for i, (_, t, x, s) in enumerate(ps)) + \
        "\n</reference>"


def build(q, unanswerable):
    db = sqlite3.connect(PACKS / f"{q['pack']}.db")
    gold = db.execute("SELECT id, title, text, source FROM passages WHERE id=?", (int(q["passage_id"]),)).fetchone()
    if not gold:
        return None
    if unanswerable:
        ps, gi = lookalikes(db, q["question"], gold[0], gold[1], 4, other_doc=True), 0
    else:
        ps = lookalikes(db, q["question"], gold[0], gold[1], 4)
        gi = h(q["question"]) % (len(ps) + 1)
        ps.insert(gi, gold)
        gi += 1
    teach = q.get("mode") == "teach"
    cue = TEACH_CUES[h("cue" + q["question"]) % len(TEACH_CUES)] if teach else ""
    system = SYSTEM + (TEACH_RULE if teach else "")
    user = f"{reference(ps)}\n\n{cue}{q['question']}"
    task = "rag_unanswerable" if unanswerable else ("rag_teach" if teach else "rag_do")
    return {"task": task, "gold_index": gi, "n_passages": len(ps), "system": system, "user": user}


def clean(text):
    """Shell-safe text: gpt-oss writes non-breaking hyphens and curly quotes, which break commands when copied."""
    for a, b in (("\u2011", "-"), ("\u2010", "-"), ("\u2019", "'"), ("\u2018", "'"), ("\u201c", '"'), ("\u201d", '"'),
                 ("\u00a0", " "), ("\u202f", " ")):
        text = text.replace(a, b)
    text = re.sub(r"\u3010(\d{1,2})\u2020[^\u3011]*\u3011", r"[\1]", text)  # gpt-oss's own citation style -> [n]
    return "\n".join(l.rstrip() for l in text.strip().splitlines())


def checks(ex, answer):
    cited = {int(n) for n in re.findall(r"\[(\d{1,2})\]", answer)}
    c = {"cited": sorted(cited), "bad_citation": any(n < 1 or n > ex["n_passages"] for n in cited),
         "words": len(answer.split()), "mentions_passage": bool(re.search(r"(?i)\bthe (passage|reference block)\b", answer))}
    if ex["task"] == "rag_unanswerable":
        c["says_not_covered"] = bool(NOT_COVERED.search(answer[:400]))
        ok = c["says_not_covered"]
    else:
        c["cites_gold"] = ex["gold_index"] in cited
        ok = c["cites_gold"]
    ok = ok and not c["bad_citation"] and not c["mentions_passage"] and 3 <= c["words"] <= 900
    return c, ok


class Tiiny:
    """The Tiiny box on the Mac's USB link (OpenAI-style API, token in ~/.tiiny_token): the same interface as
    llm_server.Server. Its server serves one model at a time, loaded in the TiinyOS app."""
    URL = "http://172.26.67.233/v1/chat/completions"

    def __init__(self, model, effort="medium", slots=2):
        self.model, self.cfg = model, {"slots": slots}
        self.extra = {"reasoning_effort": effort, "chat_template_kwargs": {"reasoning_effort": effort}}
        self.token = (Path.home() / ".tiiny_token").read_text().strip()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass

    def chat(self, messages, max_tokens=2048, temperature=0.3, timeout=1800):
        import time
        import urllib.request
        body = {"model": self.model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature, **self.extra}
        req = urllib.request.Request(self.URL, data=json.dumps(body).encode(), headers={
            "Content-Type": "application/json", "Authorization": f"Bearer {self.token}"})
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=timeout) as r:
            j = json.load(r)
        u = j.get("usage", {})
        return (j["choices"][0]["message"].get("content") or "",
                {"prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"),
                 "seconds": round(time.time() - t0, 2)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiiny", default="", help="model id on the Tiiny box (e.g. openai/gpt-oss-120b) instead of a local server")
    ap.add_argument("--redo-failed", default="", help="answer file whose failed examples (ok false) are written again")
    ap.add_argument("--model", default="gpt-oss-120b-medium")
    ap.add_argument("--limit", type=int, default=0, help="only the first N examples (a test)")
    ap.add_argument("--port", type=int, default=8196)
    ap.add_argument("--shard", default="", help="i/n: only examples i, i+n, ... (several machines; own output file)")
    ap.add_argument("--unanswerable-share", type=float, default=0.2)
    a = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sfx = f".s{a.shard.replace('/', 'of')}" if a.shard else ""
    out = OUT_DIR / (f"rag-{a.model}{sfx}.jsonl" if not a.tiiny else f"rag-{a.model}-tiiny{sfx}.jsonl")
    qs = questions()
    jobs = [(q, False) for q in qs] + [(q, True) for q in qs
                                       if h("unans" + q["question"]) % 1000 < a.unanswerable_share * 1000]
    jobs.sort(key=lambda j: h(f"{j[0]['question']}{j[1]}"))  # mixed order: every pack and task early on
    if a.shard:
        si, sn = map(int, a.shard.split("/"))
        jobs = jobs[si::sn]
    done = set()
    # every answer file of this teacher here counts (round 1, other shards, the Tiiny's), so a new round or a re-split
    # writes nothing twice; --redo-failed only looks at its own output
    for g in ([out] if a.redo_failed else OUT_DIR.glob(f"rag-{a.model}*.jsonl")):
        if g.exists():
            done |= {r["id"] for r in map(json.loads, open(g)) if "error" not in r}
    todo = []
    for q, un in jobs:
        i = f"{'u' if un else 'a'}{h(q['pack'] + str(q['passage_id']) + q['question']):012x}"
        if i not in done:
            todo.append((i, q, un))
    if a.redo_failed:  # only the examples whose latest answer in that file failed the cheap checks
        last = {}
        for r in map(json.loads, open(OUT_DIR / a.redo_failed)):
            if "error" not in r:
                last[r["id"]] = r["ok"]
        failed = {i for i, ok in last.items() if not ok}
        todo = [(i, q, un) for q, un in jobs
                for i in [f"{'u' if un else 'a'}{h(q['pack'] + str(q['passage_id']) + q['question']):012x}"]
                if i in failed and i not in done]
    if a.limit:
        todo = todo[: a.limit]
    print(f"{len(qs)} checked train questions -> {len(jobs)} examples ({sum(j[1] for j in jobs)} unanswerable); "
          f"{len(done)} done; {len(todo)} to write with {a.model}", flush=True)
    lock = threading.Lock()

    def one(i, q, un):
        ex = build(q, un)
        if ex is None:
            return {"id": i, "error": "passage not found"}
        rules = TEACHER_RULES + (TEACH_WRITING if ex["task"] == "rag_teach" else "") + (UNANSWERABLE_RULE if un else "")
        reply, u = srv.chat([{"role": "system", "content": ex["system"] + "\n" + rules},
                             {"role": "user", "content": ex["user"]}], max_tokens=4000, temperature=0.4)
        answer = clean(reply)
        if not answer:
            return {"id": i, "error": "empty reply"}
        c, ok = checks(ex, answer)
        return {"id": i, "task": ex["task"], "pack": q["pack"], "passage_id": str(q["passage_id"]),
                "gold_index": ex["gold_index"], "question": q["question"], "teacher": a.model,
                "messages": [{"role": "system", "content": ex["system"]}, {"role": "user", "content": ex["user"]},
                             {"role": "assistant", "content": answer}],
                "checks": c, "ok": ok, "tokens": u.get("completion_tokens")}

    good = n = 0
    backend = Tiiny(a.tiiny) if a.tiiny else llm_server.Server(a.model, port=a.port, log=OUT_DIR / f"rag-{a.model}.server.log")
    with backend as srv, open(out, "a") as f, \
            ThreadPoolExecutor(srv.cfg["slots"]) as ex:
        futs = [ex.submit(one, *t) for t in todo]
        for fu in tqdm(as_completed(futs), total=len(futs), desc="rag", unit="ex", dynamic_ncols=True):
            try:
                rec = fu.result()
            except Exception as e:  # noqa: BLE001 (not recorded; a rerun writes it)
                print(f"[rag] error: {e}", flush=True)
                continue
            if "error" not in rec:
                n += 1
                good += rec["ok"]
            with lock:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
    print(f"{good} of {n} passed the cheap checks this run", flush=True)
    print("done rag", flush=True)


if __name__ == "__main__":
    random.seed(5)
    main()
