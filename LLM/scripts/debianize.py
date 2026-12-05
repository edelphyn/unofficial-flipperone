#!/usr/bin/env python3
"""Make generated conversations match the real device before training (used by build_sft_mix.py).

The Flipper One runs Debian 13 (arm64). Older generated data came from a different lab container
(amd64) on the training machine, so it is converted or dropped. The specific names (the old tool
name, the old lab's container alias, terms that must never reach training) are in
data/policy/blocked_terms.json, which stays out of the published code.

  rename   the old shell-security tool name -> security_tool (calls and tool messages)
  rewrite  host artifacts in tool output: the old lab's /etc/hosts alias, the training machine's
           kernel string -> a Flipper OS kernel, amd64 / x86_64 / x86-64 -> arm64 / aarch64
  drop     anything mentioning the old lab distribution, tools Debian does not package (and so the
           device does not have), and anything describing the training machine itself
  guard    blocked(text): used by build_sft_mix.py as a last check on every record of every source

  python3 scripts/debianize.py data/gen/genfull.jsonl   # report what would happen
"""
import json
import re
import sys

import pathlib

POLICY = json.loads((pathlib.Path(__file__).resolve().parent.parent / "data/policy/blocked_terms.json").read_text())
KERNEL = "7.1.0-g5f8b21274ff4"  # a Flipper OS kernel build (flipperone-docs dev log 6)
REWRITES = [(re.compile(p), r) for p, r in POLICY["rewrites"]] + [
    (re.compile(r"\bflab-deb(-fresh-\d+)?\b"), "flipperone-3c71f2"),
    (re.compile(r"\b\d+\.\d+\.\d+-valve[\w.+-]*"), KERNEL),
    (re.compile(r"x86_64-pc-linux-gnu"), "aarch64-unknown-linux-gnu"),
    (re.compile(r"\bx86_64\b"), "aarch64"),
    (re.compile(r"\bx86-64\b"), "ARM aarch64"),
    (re.compile(r"\bamd64\b"), "arm64"),
]
BLOCKED = re.compile(POLICY["drop"])
OLD_LAB_ONLY = re.compile(POLICY["drop_tools_only_on_old_lab"], re.I)
RENAME = POLICY["rename_tools"]
HOST_LEAK = re.compile(r"AuthenticAMD|GenuineIntel|RYZEN|Radeon|gfx11\d\d|steamos|PARTUUID=|"
                       r"neptune|valve\d|ROG Flow|Strix Halo|k10temp|amdgpu|acpitz|mt79\d\d|nct6\d\d\d|"
                       r"Valve Software|Steam Deck", re.I)


def blocked(text):
    """The blocked term found in text (str), or None."""
    m = BLOCKED.search(text if isinstance(text, str) else json.dumps(text, ensure_ascii=False))
    return m.group(0) if m else None


def _rewrite(text):
    for pat, rep in REWRITES:
        text = pat.sub(rep, text)
    return text


def _args_text(args):
    return args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)


def clean(messages):
    """-> (messages, None) or (None, reason). Never edits the input list."""
    out = []
    for m in messages:
        m = dict(m)
        if m.get("role") == "tool":
            m["name"] = RENAME.get(m.get("name"), m.get("name"))
            m["content"] = _rewrite(m.get("content") or "")
        elif m.get("content"):
            m["content"] = _rewrite(m["content"])
        if m.get("tool_calls"):
            calls = []
            for tc in m["tool_calls"]:
                fn = dict(tc.get("function", {}))
                fn["name"] = RENAME.get(fn.get("name"), fn.get("name"))
                a = fn.get("arguments")
                if isinstance(a, str):
                    fn["arguments"] = _rewrite(a)
                elif isinstance(a, dict):
                    fn["arguments"] = json.loads(_rewrite(json.dumps(a, ensure_ascii=False)))
                calls.append(dict(tc, function=fn))
            m["tool_calls"] = calls
        out.append(m)
    text = "\n".join((m.get("content") or "") + " ".join(
        _args_text(tc["function"].get("arguments")) for tc in m.get("tool_calls") or []) for m in out)
    if blocked(text):
        return None, "old-lab: " + blocked(text)
    if OLD_LAB_ONLY.search(text):
        return None, "not packaged in Debian: " + OLD_LAB_ONLY.search(text).group(0).lower()
    if HOST_LEAK.search(text):
        return None, "training-machine detail: " + HOST_LEAK.search(text).group(0)
    return out, None


if __name__ == "__main__":
    import collections
    for path in sys.argv[1:]:
        c = collections.Counter()
        for line in open(path):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            msgs, why = clean(r.get("messages") or [])
            c["kept" if msgs else "dropped"] += 1
            if why:
                c[why.split(":")[0] + ": " + why.split(": ", 1)[1].lower()] += 1
        print(path, dict(c.most_common()))
