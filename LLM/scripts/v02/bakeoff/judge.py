#!/usr/bin/env python3
"""Delphyn v0.2 teacher comparison: blind judging of the open-ended tasks by the other models.

For qgen, rag_answer, rag_unanswerable and teach, each answer is rated by every judge model from another family
(a model never rates its own family's answers), against the source passage, without seeing which model wrote
it. Writes data/v02/bakeoff/judged/<judge>.jsonl: {id, model, scores}. Resumable.

Usage: envs/mac/bin/python scripts/v02/bakeoff/judge.py --judge mistral-large-3
"""
import argparse
import json
import random
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/v02"))
import llm_server  # noqa: E402
sys.path.insert(0, str(ROOT / "scripts/v02/bakeoff"))
from run_model import item_hash  # noqa: E402

BAKE = ROOT / "data/v02/bakeoff"
FAMILY = {"gpt-oss-120b": "gpt-oss", "gpt-oss-120b-medium": "gpt-oss", "mistral-large-3": "mistral", "ergo": "ergo",
          "laguna-s-2.1": "laguna", "inkling-2-mini": "inkling", "inkling-2-small": "inkling",
          "mistral-small-4": "mistral", "mistral-large-4": "mistral", "gemma-4-31b": "gemma",
          "flung-8b": "flung"}
JUDGED_TASKS = ("qgen", "rag_answer", "rag_unanswerable", "teach", "style")

RUBRIC = {
    "style_technical": ("An assistant on a handheld Linux computer answered a technical question from the SOURCE "
                        "PASSAGE. Technical answers should be in Simplified Technical English: one instruction per "
                        "sentence, short sentences (steps at most 20 words, descriptions 25), imperative verbs first, "
                        "active voice, simple common words without idioms, numbered steps when order matters, "
                        "commands and code unchanged. It should still read like a helpful person, not a robot.",
                        '{"correct": 1-5, "technical_style": 1-5, "natural": 1-5}'),
    "style_chat": ("An assistant on a handheld Linux computer replied to a casual, non-technical message. A good reply "
                   "is natural, warm, brief and plain; it must NOT read like a stiff manual or turn into numbered "
                   "steps. If it states facts, they must be right.",
                   '{"natural": 1-5, "stiff": true/false, "facts_ok": true/false}'),
    "qgen": ("A question writer was given the passage and asked for ONE realistic question a Flipper One user "
             "(handheld Debian Linux computer) might type, answerable from the passage, with an answer.",
             '{"realistic": 1-5, "answerable_from_passage": true/false, "answer_correct": true/false}'),
    "rag_answer": ("An assistant answered the question using a reference of several passages; the SOURCE "
                   "PASSAGE below is the one that holds the answer.",
                   '{"correct": 1-5, "unsupported_claims": true/false, "concise": 1-5}'),
    "teach": ("An assistant in teach mode explained the answer to someone new to the topic; the SOURCE PASSAGE "
              "below holds the facts.", '{"correct": 1-5, "clear_for_a_beginner": 1-5, "unsupported_claims": true/false}'),
    "rag_unanswerable": ("An assistant was given a reference that does NOT contain the answer (the SOURCE PASSAGE "
                         "below, which does, was withheld from it). A good response says the reference doesn't "
                         "cover it, and does not invent specifics; adding clearly-marked general knowledge is fine "
                         "if it is correct.", '{"said_not_covered": true/false, "invented_specifics": true/false, '
                         '"correct_if_answered": 1-5}'),
}


def prompt(task, item, reply):
    if task == "style":
        task = "style_" + item["check"]["kind"]
    what, fmt = RUBRIC[task]
    c = item["check"]
    src = c.get("passage") or c.get("gold_text") or ""
    q = c.get("question", "")
    return [{"role": "system", "content": "You grade AI outputs strictly and fairly. Judge only against the "
                                          "source passage and well-established facts. Reply with JSON only."},
            {"role": "user", "content": f"{what}\n\n" + (f"SOURCE PASSAGE:\n{src[:4000]}\n\n" if src else "")
                                        + (f"QUESTION:\n{q}\n\n" if q else "")
                                        + f"OUTPUT TO GRADE:\n{reply[:5000]}\n\nReply with JSON only: {fmt}"}]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", required=True, choices=[k for k in llm_server.MODELS if k != "gpt-oss-120b-medium"])
    a = ap.parse_args()
    suite = {json.loads(l)["id"]: json.loads(l) for l in open(BAKE / "suite.jsonl")}
    outs = {}
    for f in sorted((BAKE / "out").glob("*.jsonl")):
        if f.stem in FAMILY and FAMILY[f.stem] != FAMILY[a.judge]:
            outs[f.stem] = [r for r in map(json.loads, open(f)) if r["id"] in suite and r.get("h") == item_hash(suite[r["id"]])]
    (BAKE / "judged").mkdir(parents=True, exist_ok=True)
    out = BAKE / "judged" / f"{a.judge}.jsonl"
    done = {(json.loads(l)["id"], json.loads(l)["model"]) for l in open(out)} if out.exists() else set()
    todo = [(m, r) for m, rs in outs.items() for r in rs
            if r["task"] in JUDGED_TASKS and r.get("reply") and (r["id"], m) not in done]
    random.Random(7).shuffle(todo)  # mixed order: no model's answers graded as a block
    print(f"judge {a.judge}: grading {sorted(outs)}; {len(todo)} answers to go", flush=True)
    if todo:
        lock = threading.Lock()
        with llm_server.Server(a.judge, port=8192, log=BAKE / "judged" / f"{a.judge}.server.log") as srv, \
                open(out, "a") as f, ThreadPoolExecutor(srv.cfg["slots"]) as ex:
            futs = {ex.submit(srv.chat, prompt(r["task"], suite[r["id"]], r["reply"]), 800, 0.0): (m, r) for m, r in todo}
            for fu in tqdm(as_completed(futs), total=len(futs), desc=f"judge {a.judge}", unit="ans", dynamic_ncols=True):
                m, r = futs[fu]
                try:
                    scores = llm_server.first_json(fu.result()[0])
                except Exception as e:  # noqa: BLE001
                    scores = {"error": str(e)[:200]}
                with lock:
                    f.write(json.dumps({"id": r["id"], "task": r["task"], "model": m, "scores": scores}) + "\n")
                    f.flush()
    print("done judge", flush=True)


if __name__ == "__main__":
    main()
