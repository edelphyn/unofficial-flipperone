#!/usr/bin/env python3
"""Learn-mode explanations for the US amateur radio exam questions (NCVEC pools, public domain).

For every pool question without a diagram (1,389 of 1,431; the 42 that need an exam figure are left
out), the teacher (Inkling on --url) explains the correct answer like a tutor: why it's right, why
the other choices are wrong, the calculation step by step when there is one, and a memory hook when
one is natural. Questions that cite an FCC rule get that 47 CFR Part 97 section's text in the prompt,
so the explanation is grounded in the actual rule.

The official answer key decides; the teacher never does. An explanation is rejected (never patched)
if:
  - its final "Answer: X" line isn't the key's letter, or it calls another choice correct;
  - a number in the correct answer (frequency, power, distance...) doesn't appear in it;
  - it cites a Part 97 section that doesn't exist;
  - it's too short or too long.
A rejected question is retried once with the reason. The mix builder turns the results into
learn-mode records (question + learning cue -> explanation); result-mode records (plain question ->
the answer) need no teacher and are built from the pool directly.

  envs/train/bin/python scripts/gen_ham_explain.py --url http://127.0.0.1:8090 [--n 0 (all)]
Output: data/teach/ham_explain.jsonl (+ .rejects.jsonl). Resumable.
"""
import argparse
import concurrent.futures as cf
import json
import random
import re
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.argv, _argv = sys.argv[:1], sys.argv
import gen_tool_data as G  # noqa: E402
sys.argv = _argv

HAM = ROOT / "data/ref/ham"
OUT = ROOT / "data/teach/ham_explain.jsonl"
lock = threading.Lock()

PROMPT = """You are tutoring someone for the US amateur radio {pool} exam ({element}). Explain this \
official exam question so they understand it, not just memorize it.

{qid} ({subelement}: {subelement_title})
{question}
{options}

The official answer key says the correct answer is {answer}. Your explanation must agree with the key.
{rule}
Write 80-250 words of plain text (no headings, no tables):
- why {answer} is correct, in plain language;
- briefly why the other choices are wrong;
- if a calculation is involved, show it step by step with units (if none is, don't mention calculations);
- a short memory hook only if a natural one exists.
Keep to what the question asks: don't summarize unrelated parts of the rule.
Don't invent rule numbers, frequencies or limits that aren't in the question, the choices or the rule text.
End with exactly one final line: Answer: {answer}"""

RULE = """
The question cites FCC rule 47 CFR {ref}. Its text:
---
{text}
---
"""

LETTER_CLAIM = re.compile(r"(?:correct answer is|answer is|choice|option)\s*\(?([A-D])\)?\b|\(?\b([A-D])\)?\s+is (?:the )?correct",
                          re.I)
SECTION = re.compile(r"\b97\.(\d+)")
NUMBER = re.compile(r"\d+(?:[.,]\d+)?")


def load():
    qs = [q for q in json.loads((HAM / "pools.json").read_text()) if not q["figure"]]
    sections = {s["section"]: s for s in json.loads((HAM / "part97.json").read_text())}
    return qs, sections


def rule_text(q, sections):
    if not q["ref"]:
        return ""
    base = re.match(r"97\.\d+", q["ref"])
    s = sections.get(base.group(0)) if base else None
    return RULE.format(ref=q["ref"], text=s["text"][:3500]) if s else ""


def norm_num(x):
    """'1,500' -> '1500', '28.300' -> '28.3', '5.0' -> '5' (same value, same string)."""
    x = x.replace(",", "")
    return x.rstrip("0").rstrip(".") if "." in x else x


def check(q, text, sections):
    lines = [l for l in text.strip().splitlines() if l.strip()]
    if not lines:
        return "empty"
    m = re.fullmatch(r"\**\s*Answer:\s*\(?([A-D])\)?.*", lines[-1].strip(), re.I)
    if not m:
        return "no final 'Answer: X' line"
    if m.group(1).upper() != q["answer"]:
        return f"final answer {m.group(1).upper()} but the key says {q['answer']}"
    body = "\n".join(lines[:-1])
    words = len(body.split())
    if not 50 <= words <= 400:
        return f"length {words} words"
    for a, b in LETTER_CLAIM.findall(body):
        letter = (a or b).upper()
        if letter != q["answer"] and re.search(rf"(?:correct answer is|answer is)\s*\(?{letter}\)?\b|\(?\b{letter}\)?\s+is (?:the )?correct", body, re.I):
            return f"calls {letter} correct"
    body_nums = {norm_num(n) for n in NUMBER.findall(body)}
    for n in NUMBER.findall(q["answer_text"]):
        if norm_num(n) not in body_nums:
            return f"answer's number {n} missing"
    for sec in SECTION.findall(body):
        if f"97.{sec}" not in sections:
            return f"cites non-existent section 97.{sec}"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8090")
    ap.add_argument("--n", type=int, default=0, help="number of questions (0 = all without a figure)")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    out = Path(a.out)
    qs, sections = load()
    out.parent.mkdir(parents=True, exist_ok=True)
    rej = out.with_suffix(".rejects.jsonl")
    done = {json.loads(l)["id"] for l in out.open()} if out.exists() else set()
    random.Random("ham").shuffle(qs)  # pools interleaved, so a partial run covers all three
    if a.n:
        qs = qs[:a.n]
    todo = [q for q in qs if q["id"] not in done]
    print(f"ham explanations: {len(done)} done, {len(todo)} to do (of {len(qs)} questions without a figure)",
          flush=True)
    stats = {"ok": len(done), "rej": 0}
    total = len(qs)

    def work(q):
        opts = "\n".join(f"{k}. {v}" for k, v in q["options"].items())
        prompt = PROMPT.format(pool=q["pool"].rsplit(" ", 1)[0], element=q["element"], qid=q["id"],
                               subelement=q["subelement"], subelement_title=q["subelement_title"].title(),
                               question=q["question"], options=opts, answer=q["answer"],
                               rule=rule_text(q, sections))
        err, text = None, None
        for _ in range(2):
            try:
                msg = G.chat(a.url, [{"role": "user", "content": prompt}], max_tokens=3000,
                             temperature=0.4, effort="medium")
            except Exception as e:  # noqa: BLE001
                err = f"exception {type(e).__name__}"
                break
            text = (msg.get("content") or "").strip()
            err = check(q, text, sections)
            if err is None:
                break
            prompt += f"\n\nYour previous explanation was rejected ({err}). Write it again."
        with lock:
            if err is None:
                stats["ok"] += 1
                body = "\n".join(l for l in text.strip().splitlines()[:-1]).strip()
                with out.open("a") as f:
                    f.write(json.dumps({"id": q["id"], "pool": q["pool"], "answer": q["answer"],
                                        "explanation": body}, ensure_ascii=False) + "\n")
            else:
                stats["rej"] += 1
                with rej.open("a") as f:
                    f.write(json.dumps({"id": q["id"], "error": err, "text": text}, ensure_ascii=False) + "\n")
            print(f"[{stats['ok']}/{total} ok, {stats['rej']} rejected] {q['id']}: {'OK' if err is None else err}",
                  flush=True)

    with cf.ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(work, todo))
    print("done", stats, flush=True)


if __name__ == "__main__":
    main()
