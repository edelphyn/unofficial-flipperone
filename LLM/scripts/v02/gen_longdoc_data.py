#!/usr/bin/env python3
"""Delphyn v0.2 long-document training data, for the Indian model of each tier (the long-context option; user,
2026-12-10: "add the long-document training").

On the device, a long file or log the user attaches is split into numbered sections, the same [n] convention as the
RAG reference block, so citations work the same way. Three tasks:

  long_docqa   a checked RAG answer (check-rag-*.jsonl keep, do/teach, cites only its gold passage) rebuilt with the
               gold passage inside as much of its real source as possible (user, 2026-12-10: "use as much of the
               document as possible"): the whole source when it fits 256K tokens, else whole pages around the gold
               page up to 256K. Pages are never cut. The record stores passage ids; render(rec, max_tokens) gives
               each tier's run the largest window of whole sections its context holds, and renumbers the citation.
               No model call: the answer was already written and checked.
  long_logs    a long synthetic log (the test suite's scenarios, another seed: SSH brute force, OOM kill, failing
               unit, web scan) with known facts; 8K-100K tokens of realistic noise around the events. Half ask for
               JSON (the answer is the exact facts; sizes up to 256K tokens), half ask in plain words (the teacher writes the explanation from
               the event lines and the facts; kept only if every fact appears in it).
  long_summary the teacher reads a WHOLE document (one page or file, 6K-120K tokens, never cut; the 11 bigger
               ones are skipped) and writes a summary, an outline or a list of the commands in it, citing sections; another family checks it later (check_answers --data longdoc).

Lengths are tokens estimated as characters / 3.5. Every record has "tokens" so each tier's training run can take
the examples that fit its context (long_docqa: cropped to fit with render). 15% of the logs and documents (by hash) are held out for the long-context
evaluation (split "heldout").
Output: data/v02/train/longdoc-<task>[-<teacher>].jsonl {id, task, split, tokens, messages, checks, ok}. Resumable.
Prints "done longdoc".

Usage: envs/train/bin/python scripts/v02/gen_longdoc_data.py --task docqa|logs|summary [--model gpt-oss-120b-medium]
       [--n N] [--limit N] [--part LO:HI] [--reverse] [--tiiny openai/gpt-oss-120b]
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

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "scripts/v02"))
sys.path.insert(0, str(ROOT / "scripts/v02/bakeoff"))
import gen_rag_answers as G  # noqa: E402  (SYSTEM, TEACH_RULE, TEACH_CUES, clean)

TRAIN = ROOT / "data/v02/train"
PACKS = ROOT / "data/v02/packs"
CHARS_PER_TOKEN = 3.5
LENGTHS = [8000, 16000, 32000, 64000, 128000, 256000]  # long-log sizes (tokens): every tier's context, up to the largest
WEIGHTS = [3, 3, 3, 3, 2, 1]

LONG_RULE = """
- A long document or log may be attached, split into numbered sections [1], [2]... Read all of it. Answer from it \
and cite the sections you used. Copy names, numbers and addresses exactly."""


def h(s):
    return int(hashlib.sha1(s.encode()).hexdigest()[:12], 16)


def pick_len(key, lo=0, hi=10**9):
    r = random.Random(h("len" + key))
    opts = [(n, w) for n, w in zip(LENGTHS, WEIGHTS) if lo <= n <= hi]
    return r.choices([n for n, _ in opts], [w for _, w in opts])[0]


def split_of(key):
    return "heldout" if h("split" + key) % 100 < 15 else "train"


def sections_block(secs):
    return "<document>\n" + "\n\n".join(f"[{i + 1}] {t}\n{x}" for i, (t, x) in enumerate(secs)) + "\n</document>"


# --- long_docqa ------------------------------------------------------------------------------------------------
def source_pages(db, source):
    """[(url, [(id, title, text)...])] in pack order: the pages of one source as the documentation orders them."""
    pages, order = {}, []
    for pid, title, text, url in db.execute("SELECT id, title, text, url FROM passages WHERE source=? ORDER BY id",
                                            (source,)):
        if url not in pages:
            pages[url] = []
            order.append(url)
        pages[url].append((pid, title, text))
    return [(u, pages[u]) for u in order]


MAX_TOKENS = 256000  # the largest document example stored; each tier's run crops it to its own context (render)


def ptok(title, text):
    return (len(title) + len(text)) / CHARS_PER_TOKEN


def build_doc(db, gold_id, max_tokens=MAX_TOKENS):
    """The most of the gold passage's source that fits max_tokens, in whole pages: the whole source when it fits,
    else whole pages added around the gold page (random lean, so the gold lands anywhere). Pages are never cut.
    Returns (passage ids in order, index of the gold in it, source)."""
    src, = db.execute("SELECT source FROM passages WHERE id=?", (gold_id,)).fetchone()
    pages = source_pages(db, src)
    ptoks = [sum(ptok(t, x) for _, t, x in ps) for _, ps in pages]
    gi = next(i for i, (_, ps) in enumerate(pages) if any(p[0] == gold_id for p in ps))
    if sum(ptoks) <= max_tokens:
        take = range(len(pages))
    else:
        r = random.Random(gold_id)
        fwd, lo, hi, size = r.random(), gi, gi, ptoks[gi]
        while True:
            can_hi = hi < len(pages) - 1 and size + ptoks[hi + 1] <= max_tokens
            can_lo = lo > 0 and size + ptoks[lo - 1] <= max_tokens
            if not (can_hi or can_lo):
                break
            if can_hi and (not can_lo or r.random() < fwd):
                hi += 1
                size += ptoks[hi]
            else:
                lo -= 1
                size += ptoks[lo]
        take = range(lo, hi + 1)
    ids = [pid for i in take for pid, _, _ in pages[i][1]]
    return ids, ids.index(gold_id), src


def render(rec, max_tokens, dbs=None):
    """A long_docqa record as chat messages, cropped to max_tokens by dropping WHOLE sections from the ends (the
    gold's relative position kept). A tier whose context holds the whole stored document gets all of it."""
    dbs = dbs or {}
    db = dbs.setdefault(rec["pack"], sqlite3.connect(PACKS / f"{rec['pack']}.db"))
    rows = {pid: (t, x) for pid, t, x in db.execute(
        f"SELECT id, title, text FROM passages WHERE id IN ({','.join('?' * len(rec['ids']))})", rec["ids"])}
    secs = [rows[i] for i in rec["ids"]]
    g = rec["gold"]
    rel = g / max(1, len(secs) - 1)
    budget = max_tokens - rec["qa_tokens"]
    size = sum(ptok(t, x) for t, x in secs)
    lo, hi = 0, len(secs)  # keep secs[lo:hi]
    while size > budget and hi - lo > 1:
        if (g - lo) / max(1, hi - 1 - lo) > rel and lo < g:  # gold sits later than it should: drop from the front
            size -= ptok(*secs[lo])
            lo += 1
        elif hi - 1 > g:
            hi -= 1
            size -= ptok(*secs[hi])
        else:
            size -= ptok(*secs[lo])
            lo += 1
    secs, gno = secs[lo:hi], g - lo + 1
    user = f"{rec['intro']}\n{sections_block(secs)}\n\n{rec['question']}".strip()
    return [{"role": "system", "content": rec["system"]}, {"role": "user", "content": user},
            {"role": "assistant", "content": rec["answer"].replace("[GOLD]", f"[{gno}]")}], round(size + rec["qa_tokens"])


def docqa(a):
    keep = {}
    for f in glob.glob(str(TRAIN / "check-rag-*.jsonl")):
        for r in map(json.loads, open(f)):
            if r.get("keep"):
                keep[r["id"]] = r
    out = []
    for f in sorted(glob.glob(str(TRAIN / "rag-*.jsonl"))):
        for r in map(json.loads, open(f)):
            if r["id"] not in keep or r["task"] not in ("rag_do", "rag_teach"):
                continue
            ans = r["messages"][2]["content"]
            cited = {int(n) for n in re.findall(r"\[(\d{1,2})\]", ans)}
            if cited != {r["gold_index"]}:  # cites a look-alike that won't be in the document
                continue
            out.append(r)
    out = out[: a.limit or None]
    dbs = {p: sqlite3.connect(PACKS / f"{p}.db") for p in {r["pack"] for r in out}}
    recs = []
    for r in out:
        db = dbs[r["pack"]]
        ids, g, src = build_doc(db, int(r["passage_id"]))
        tokens = round(sum(ptok(t, x) for t, x in db.execute(
            f"SELECT title, text FROM passages WHERE id IN ({','.join('?' * len(ids))})", ids)))
        question = r["messages"][1]["content"].split("</reference>", 1)[1].strip()
        intro = random.Random(h("intro" + r["id"])).choice(
            ["Here is the documentation:", "I attached the docs.", "This is the manual I have:", "From these docs:", ""])
        answer = re.sub(rf"\[{r['gold_index']}\]", "[GOLD]", r["messages"][2]["content"])
        answer = re.sub(r"(?i)\bthe reference\b", "the document", answer)
        recs.append({"id": f"ld-{r['id']}", "task": "long_docqa", "split": "train", "tokens": tokens, "source": src,
                     "rag_id": r["id"], "pack": r["pack"], "ids": ids, "gold": g, "n_sections": len(ids),
                     "system": r["messages"][0]["content"] + LONG_RULE, "intro": intro, "question": question,
                     "answer": answer, "qa_tokens": round((len(question) + len(answer) + 600) / CHARS_PER_TOKEN),
                     "ok": True})
    with open(TRAIN / "longdoc-docqa.jsonl", "w") as f:
        for x in recs:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    lens = sorted(x["tokens"] for x in recs)
    whole = sum(1 for x in recs if x["tokens"] < MAX_TOKENS * 0.9)
    print(f"{len(recs)} long_docqa examples; {whole} hold their whole source; stored tokens median "
          f"{lens[len(lens) // 2] if lens else 0}, max {lens[-1] if lens else 0}", flush=True)


# --- long_logs -------------------------------------------------------------------------------------------------
LOG_ASK = {"ssh": ["Someone may have broken in over SSH. Check this auth log and tell me what happened.",
                   "Lots of failed logins in here. Did anyone get in?"],
           "oom": ["Something got killed on my Flipper. What happened in this log?",
                   "An app crashed. Can you find out why from this log?"],
           "unit": ["A service keeps failing. Which one, and why?", "Check this journal: what is broken?"],
           "scan": ["Is someone probing my web server? Look at this log.", "Anything suspicious in this access log?"]}
LOG_PROMPT = """A user attached a long log ({tokens} tokens) and asked: "{ask}"

The facts, verified from the log (exact): {facts}
The event lines (the rest of the log is ordinary noise):
{events}

Write the assistant's answer: first the direct answer, then the key evidence (quote one or two event lines exactly,
in a code block), then what to do next, as short numbered steps (exact commands in a ```bash block). Every fact above
must appear exactly. Simplified Technical English: short imperative sentences, active voice. No greeting."""


def log_facts(kind, ans):
    if kind == "oom":
        ans = {**ans, "cause": "the kernel ran out of memory (OOM killer)"}
    return ans


def logs(a, srv):
    import build_suite as S
    out_f = TRAIN / f"longdoc-logs-{a.model}.jsonl"
    done = {r["id"] for r in map(json.loads, open(out_f))} if out_f.exists() else set()
    kinds = ["ssh", "oom", "unit", "scan"]
    todo = []
    for i in range(a.n):
        key = f"log{i}"
        if key in done:
            continue
        S.R = random.Random(h("longlog" + key))  # another seed than the test suite's
        kind = kinds[i % 4]
        target = pick_len(key)
        lines, q, ans = S.scenario(kind, max(40, int(target / 33)))
        todo.append((key, kind, target, lines, q, log_facts(kind, ans)))
    todo = todo[: a.limit or None]
    print(f"{a.n} long logs; {len(done)} done; {len(todo)} to write", flush=True)
    lock = threading.Lock()

    def one(key, kind, target, lines, q, facts):
        r = random.Random(h("mode" + key))
        chunk = 40  # lines per section
        secs = [(f"lines {i + 1}-{min(i + chunk, len(lines))}", "\n".join(lines[i:i + chunk]))
                for i in range(0, len(lines), chunk)]
        tokens = round(sum(len(x) for _, x in secs) / CHARS_PER_TOKEN)
        vals = [str(v) for v in facts.values() if v not in (None, True, False) and not str(v).startswith("the kernel")]
        if r.random() < 0.5:
            user = f"{sections_block(secs)}\n\n{q}"
            body = {k: v for k, v in facts.items() if k != "cause"} if kind != "oom" else facts
            answer = json.dumps(body)
            c = {"json": True}
            ok = True
        else:
            ask = r.choice(LOG_ASK[kind])
            events = [l for l in lines if any(v in l for v in vals)][:12]
            reply, _ = srv.chat([{"role": "user", "content": LOG_PROMPT.format(
                tokens=tokens, ask=ask, facts=json.dumps(facts), events="\n".join(events))}], max_tokens=4000,
                temperature=0.5)
            answer = G.clean(reply or "")
            user = f"{sections_block(secs)}\n\n{ask}"
            missing = [v for v in vals if v not in answer]
            c = {"json": False, "missing_facts": missing, "words": len(answer.split())}
            ok = bool(answer) and not missing and 30 <= c["words"] <= 600
        return {"id": key, "task": "long_logs", "kind": kind, "split": split_of(key), "tokens": tokens,
                "facts": facts, "messages": [{"role": "system", "content": G.SYSTEM + LONG_RULE},
                                             {"role": "user", "content": user},
                                             {"role": "assistant", "content": answer}], "checks": c, "ok": ok}

    good = n = 0
    with open(out_f, "a") as f, ThreadPoolExecutor(srv.cfg["slots"] if srv else 1) as ex:
        for fu in as_completed([ex.submit(one, *t) for t in todo]):
            try:
                rec = fu.result()
            except Exception as e:  # noqa: BLE001 (a rerun writes it)
                print(f"[logs] error: {e}", flush=True)
                continue
            n += 1
            good += rec["ok"]
            with lock:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
            if n % 100 == 0:
                print(f"[logs] {n}/{len(todo)}, {good} ok", flush=True)
    print(f"{good} of {n} long logs passed", flush=True)


# --- long_summary ----------------------------------------------------------------------------------------------
SUM_ASKS = [("summary", "Summarize this document for me. What is it about, and what are the main points?"),
            ("outline", "Give me an outline of this document: its main parts and what each one covers."),
            ("commands", "List every command in this document and what each one does."),
            ("howto", "What are the steps this document describes? Give them in order.")]
SUM_RULES = """
How to write the answer (follow exactly):
- Read the whole document. Cover all of it, not only the start.
- Cite the sections you used as [n] (the section numbers of the document).
- Simplified Technical English: short sentences, active voice, numbered lists for steps or parts.
- Copy commands, options and names exactly, in code formatting. Never add anything that is not in the document.
- 150-500 words. No greeting, no closing offer."""


def summary(a, srv):
    """Whole documents only (one page or file of a source, 6K-120K tokens: what the teacher reads in one go); the 11
    bigger ones are skipped rather than cut."""
    out_f = TRAIN / f"longdoc-summary-{a.model}{'-tiiny' if a.tiiny else ''}.jsonl"
    done = set()  # every machine's summary file here counts (pulled before a re-split), so nothing is written twice
    for g in TRAIN.glob("longdoc-summary-*.jsonl"):
        done |= {r["id"] for r in map(json.loads, open(g))}
    todo = []
    for pack in ("core", "code", "net", "radio", "security"):
        db = sqlite3.connect(PACKS / f"{pack}.db")
        for src, in db.execute("SELECT DISTINCT source FROM passages"):
            for url, ps in source_pages(db, src):
                secs = [(t, x) for _, t, x in ps]
                tokens = round(sum(ptok(t, x) for t, x in secs))
                key = f"sum-{pack}-{h(url):012x}"
                if not 6000 <= tokens <= 120000:
                    continue
                kind, ask = SUM_ASKS[h("ask" + key) % len(SUM_ASKS)]
                todo.append((key, pack, src, kind, ask, secs, tokens))
    todo = todo[: (a.n if a.n else None)]
    lo, hi = map(float, a.part.split(":"))  # a share of the whole list, by position: two machines split it
    todo = [t for t in todo[round(lo * len(todo)): round(hi * len(todo))] if t[0] not in done]
    if a.reverse:  # from the end of the share: what is left stays one block next to the other machine's
        todo.reverse()
    todo = todo[: a.limit or None]
    print(f"{len(todo)} whole documents to summarize with {a.model} ({len(done)} done)", flush=True)
    lock = threading.Lock()

    def one(key, pack, src, kind, ask, secs, tokens):
        user = f"{sections_block(secs)}\n\n{ask}"
        reply, _ = srv.chat([{"role": "system", "content": G.SYSTEM + LONG_RULE + SUM_RULES},
                             {"role": "user", "content": user}], max_tokens=6000, temperature=0.4)
        answer = G.clean(reply or "")
        cited = {int(n) for n in re.findall(r"\[(\d{1,3})\]", answer)}
        c = {"words": len(answer.split()), "cited": len(cited), "bad_citation": any(n < 1 or n > len(secs) for n in cited),
             "covers_end": any(n > len(secs) * 0.6 for n in cited)}
        ok = bool(answer) and 100 <= c["words"] <= 700 and not c["bad_citation"] and c["cited"] >= 2 and c["covers_end"]
        return {"id": key, "task": "long_summary", "kind": kind, "split": split_of(key), "tokens": tokens,
                "source": src, "teacher": a.model,
                "messages": [{"role": "system", "content": G.SYSTEM + LONG_RULE}, {"role": "user", "content": user},
                             {"role": "assistant", "content": answer}], "checks": c, "ok": ok}

    good = n = 0
    with open(out_f, "a") as f, ThreadPoolExecutor(srv.cfg["slots"]) as ex:
        for fu in as_completed([ex.submit(one, *t) for t in todo]):
            try:
                rec = fu.result()
            except Exception as e:  # noqa: BLE001
                print(f"[summary] error: {e}", flush=True)
                continue
            n += 1
            good += rec["ok"]
            with lock:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
            if n % 25 == 0:
                print(f"[summary] {n}/{len(todo)}, {good} ok", flush=True)
    print(f"{good} of {n} long summaries passed the cheap checks", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["docqa", "logs", "summary"])
    ap.add_argument("--model", default="gpt-oss-120b-medium")
    ap.add_argument("--port", type=int, default=8196)
    ap.add_argument("--n", type=int, default=0, help="logs: how many (default 1200); summary: at most this many (default: every whole document)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--part", default="0:1", help="summary: the share of the document list to write, as fractions LO:HI")
    ap.add_argument("--reverse", action="store_true", help="summary: work from the end of the share")
    ap.add_argument("--tiiny", default="", help="summary: model id on the Tiiny box (e.g. openai/gpt-oss-120b) instead of a local server")
    a = ap.parse_args()
    TRAIN.mkdir(parents=True, exist_ok=True)
    if a.task == "docqa":
        docqa(a)
    else:
        import llm_server  # noqa: PLC0415
        a.n = a.n or (1200 if a.task == "logs" else 0)  # summary: every whole document that fits
        key = a.model + ("-long" if a.task == "summary" else "")
        with (G.Tiiny(a.tiiny) if a.tiiny else llm_server.Server(key, port=a.port, log=TRAIN / f"longdoc-{a.task}.server.log")) as srv:
            (logs if a.task == "logs" else summary)(a, srv)
    print("done longdoc", flush=True)


if __name__ == "__main__":
    main()
