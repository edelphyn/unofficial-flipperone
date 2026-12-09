#!/usr/bin/env python3
"""Delphyn v0.2 teacher comparison: add the writing-style task (user, 2026-12-09) to the existing suite.

Technical answers must follow Simplified Technical English (docs/v0.2/STYLE.md §2); everything else must stay
natural and not stiff (§3). Two kinds of items, appended to data/v02/bakeoff/suite.jsonl (existing items are
untouched, so every answer already given stays valid and only these run):
  style-tech-NN  a held-out "how do I" teacher question + its source passage; the answer should be in technical style
  style-chat-NN  a non-technical message; the answer should be natural and short
Scored by score.py (sentence length, active voice, numbered steps) and by the blind judges (judge.py).
Usage: envs/train/bin/python scripts/v02/bakeoff/add_style.py
"""
import json
import random
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/v02/bakeoff"))
import build_suite as B  # noqa: E402

SUITE = ROOT / "data/v02/bakeoff/suite.jsonl"
STYLE_RULES = """
- Choose the register by the content. For steps, fixes, configuration, commands, warnings and facts, write in \
Simplified Technical English: one instruction per sentence; steps at most 20 words, descriptions at most 25; \
imperative verbs first ("Restart the service."); active voice; simple common words, no idioms or phrasal verbs; \
the same word for the same thing; numbered steps when the order matters; a warning goes before its step; \
commands, options, paths and code stay exactly as they are.
- For chat, thanks, opinions and simple yes/no questions, answer in plain friendly English, briefly. Do not turn \
a casual reply into a manual."""

CHAT = [
    "thanks, that fixed it!",
    "is it ok to leave the flipper charging overnight?",
    "you're pretty helpful for a tiny computer lol",
    "what's your favourite thing you can do?",
    "I'm new to Linux and kind of nervous about breaking something",
    "do you think I should learn Python or Rust first?",
    "ugh, my wifi scan found nothing again",
    "can you remind me what we were doing before?",
    "good morning! anything I should know today?",
    "is it legal to listen to radio frequencies where I live?",
]


def item(i, messages, max_tokens, check):
    return {"id": f"style-{i}", "task": "style", "messages": messages, "max_tokens": max_tokens, "check": check}


def main():
    items = [json.loads(l) for l in open(SUITE)]
    if any(i["task"] == "style" for i in items):
        sys.exit("style items already in the suite")
    used = {i["check"].get("question") for i in items}
    qs = [q for q in B.questions() if q["mode"] == "do" and q["question"] not in used]
    random.Random(23).shuffle(qs)
    system = B.RAG_SYSTEM + STYLE_RULES
    out = []
    for n, q in enumerate(B.balanced(qs, 25)):
        pid, title, text, src = B.passage(q["pack"], q["passage_id"])
        out.append(item(f"tech-{n:02d}", [{"role": "system", "content": system},
                                          {"role": "user", "content": B.reference([(pid, title, text, src)]) + "\n\n"
                                           + q["question"]}],
                        1500, {"kind": "technical", "question": q["question"], "gold_text": text}))
    for n, m in enumerate(CHAT):
        out.append(item(f"chat-{n:02d}", [{"role": "system", "content": system}, {"role": "user", "content": m}],
                        1000, {"kind": "chat", "question": m}))
    with open(SUITE, "a") as f:
        for it in out:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(f"added {len(out)} style items ({sum(i['check']['kind'] == 'technical' for i in out)} technical, "
          f"{len(CHAT)} chat)")
    print("done style")


if __name__ == "__main__":
    main()
