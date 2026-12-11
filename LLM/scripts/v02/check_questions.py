#!/usr/bin/env python3
"""Delphyn v0.2: check the teacher questions with a model from another family (no model checks its own output).

The ~6,000 questions in data/v02/gen/questions-*.jsonl were written by gpt-oss-120b, each from one knowledge-pack
passage. A checker reads the passage, the question and the short answer and returns JSON:
  answerable      the passage really answers the question
  answer_correct  the short answer matches the passage
  standalone      the question makes sense without seeing the passage (no "this section", "the passage", "above")
  realistic       1-5: how likely a real Flipper One user would ask it this way
A question is kept when the first three are true and realistic >= 3.
Output: data/v02/gen/qcheck-<checker>[.s<i>of<n>].jsonl {pack, passage_id, question, checker, verdict..., keep}. Resumable.
Prints "done qcheck".

Usage: envs/train/bin/python scripts/v02/check_questions.py [--model laguna-s-2.1] [--limit N]
"""
import argparse
import json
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
WRITER_FAMILY = "gpt-oss"

PROMPT = """You check questions for a training set. A question was written from the documentation passage below, \
for the assistant of a handheld Linux computer (the Flipper One).

<passage title="{title}">
{text}
</passage>

Question: {question}
Short answer given: {answer}

Reply with JSON only:
{{"answerable": true/false (the passage really answers this question),
  "answer_correct": true/false (the short answer agrees with the passage),
  "standalone": true/false (the question makes sense to someone who has NOT seen the passage: no "this section", \
"the passage", "the text above", no unexplained references),
  "realistic": 1-5 (5 = a real user of such a device could ask exactly this; 1 = nobody would ask this),
  "reason": "a few words, only if something is false or realistic < 3"}}"""


def is_true(v):
    return v is True or str(v).strip().lower() == "true"


def questions():
    seen, out = set(), []
    for f in sorted(GEN.glob("questions-*.jsonl")):
        for l in open(f):
            r = json.loads(l)
            k = (r["pack"], str(r["passage_id"]), r.get("question", ""))
            if is_true(r.get("usable")) and r.get("question") and k not in seen:
                seen.add(k)
                out.append(r)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="laguna-s-2.1")
    ap.add_argument("--limit", type=int, default=0, help="check only the first N (a test)")
    ap.add_argument("--port", type=int, default=8195)
    ap.add_argument("--shard", default="", help="i/n: check only questions i, i+n, ... (several machines; own output file)")
    a = ap.parse_args()
    fam = a.model.split("-")[0]
    assert not a.model.startswith(WRITER_FAMILY), "the checker must not be from the question writer's family"
    sfx = f".s{a.shard.replace('/', 'of')}" if a.shard else ""
    out = GEN / f"qcheck-{a.model}{sfx}.jsonl"
    qs = questions()
    if a.shard:
        si, sn = map(int, a.shard.split("/"))
        qs = qs[si::sn]
    done = set()  # every file of this checker counts (round 2 reruns skip what any shard or round checked)
    for g in GEN.glob(f"qcheck-{a.model}*.jsonl"):
        done |= {(r["pack"], str(r["passage_id"]), r["question"]) for r in map(json.loads, open(g)) if "error" not in r}
    todo = [q for q in qs if (q["pack"], str(q["passage_id"]), q["question"]) not in done]
    if a.limit:
        todo = todo[: a.limit]
    print(f"{len(qs)} questions; {len(done)} checked; {len(todo)} to check with {a.model} ({fam})", flush=True)
    lock = threading.Lock()

    def one(q):
        db = sqlite3.connect(PACKS / f"{q['pack']}.db")
        row = db.execute("SELECT title, text FROM passages WHERE id=?", (int(q["passage_id"]),)).fetchone()
        if not row:
            return q, {"error": "passage not found"}
        title, text = row
        reply, _ = srv.chat([{"role": "user", "content": PROMPT.format(title=title, text=text[:4000], question=q["question"],
                                                                       answer=q.get("answer", ""))}],
                            max_tokens=2000, temperature=0.0)
        j = llm_server.first_json(reply)
        if not isinstance(j, dict):
            return q, {"error": "no JSON in reply"}
        return q, j

    kept = n = 0
    with llm_server.Server(a.model, port=a.port, log=GEN / f"qcheck-{a.model}.server.log") as srv, open(out, "a") as f, \
            ThreadPoolExecutor(srv.cfg["slots"]) as ex:
        futs = [ex.submit(one, q) for q in todo]
        for fu in tqdm(as_completed(futs), total=len(futs), desc="qcheck", unit="q", dynamic_ncols=True):
            try:
                q, j = fu.result()
            except Exception as e:  # noqa: BLE001 (recorded; a rerun checks it again)
                print(f"[qcheck] error: {e}", flush=True)
                continue
            rec = {"pack": q["pack"], "passage_id": str(q["passage_id"]), "question": q["question"], "checker": a.model}
            if "error" in j:
                rec["error"] = j["error"]
            else:
                try:
                    real = int(j.get("realistic") or 0)
                except (TypeError, ValueError):
                    real = 0
                rec.update(answerable=is_true(j.get("answerable")), answer_correct=is_true(j.get("answer_correct")),
                           standalone=is_true(j.get("standalone")), realistic=real, reason=str(j.get("reason") or "")[:200])
                rec["keep"] = rec["answerable"] and rec["answer_correct"] and rec["standalone"] and real >= 3
                kept += rec["keep"]
                n += 1
            with lock:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
    print(f"kept {kept} of {n} checked this run", flush=True)
    print("done qcheck", flush=True)


if __name__ == "__main__":
    main()
