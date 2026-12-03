#!/usr/bin/env python3
"""Explain why generated samples were rejected: report by reason and category, with what the
teacher actually did (from the full rejected conversations stored by gen_tool_data.py).

  envs/train/bin/python scripts/analyze_rejects.py data/gen/genfull     # -> data/gen/reports/genfull-rejects.md
Writes Markdown (readable as-is, and shown on the dashboard).
"""
import collections
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def reason(err):
    err = re.sub(r"\{.*|\[.*|'.*", "", err)
    return re.sub(r"\d+", "N", err.split(":")[0]).strip()[:60]


def summarize_convo(msgs, limit=6):
    """Compact view of what happened: calls made and the final text."""
    if not msgs:
        return ["(conversation not stored: rejected before storage existed)"]
    out = []
    for m in msgs[1:]:
        if m["role"] == "user":
            continue
        if m.get("tool_calls"):
            for c in m["tool_calls"]:
                args = json.dumps(c["function"]["arguments"], ensure_ascii=False)
                out.append(f"call `{c['function']['name']}` {args[:140]}")
        elif m["role"] == "tool":
            out.append(f"result: {m['content'][:110].replace(chr(10), ' ')}")
        elif m.get("content"):
            out.append(f"said: {m['content'][:220].replace(chr(10), ' ')}")
    return out[-limit:] or ["(no output)"]


def main():
    base = Path(sys.argv[1]).with_suffix("")
    acc = [json.loads(l) for l in open(f"{base}.jsonl")] if Path(f"{base}.jsonl").exists() else []
    rej = [json.loads(l) for l in open(f"{base}.rejects.jsonl")] if Path(f"{base}.rejects.jsonl").exists() else []
    total = len(acc) + len(rej)
    lines = [f"# Rejection report: {base.name}", "",
             f"Generated {time.strftime('%Y-%m-%d %H:%M')}. Accepted {len(acc)}, rejected {len(rej)} "
             f"({len(rej) / max(1, total) * 100:.0f}% of rollouts).", ""]
    relabeled = collections.Counter((r.get("relabeled_from"), r["category"]) for r in acc if r.get("relabeled_from"))
    if relabeled:
        lines += ["## Kept by relabeling", ""] + [f"- {n} x {a} -> {b}" for (a, b), n in relabeled.most_common()] + [""]
    by_reason = collections.defaultdict(list)
    for r in rej:
        by_reason[reason(r["error"])].append(r)
    lines += ["## By reason", "", "| reason | count | categories |", "|---|---|---|"]
    for rs, items in sorted(by_reason.items(), key=lambda x: -len(x[1])):
        cats = collections.Counter(r["category"] for r in items).most_common(4)
        lines.append(f"| {rs} | {len(items)} | {', '.join(f'{c} {n}' for c, n in cats)} |")
    lines += ["", "## By category", "", "| category | accepted | rejected | rate | top reasons |", "|---|---|---|---|---|"]
    cats = sorted({r["category"] for r in acc} | {r["category"] for r in rej})
    for c in cats:
        a = sum(r["category"] == c for r in acc)
        rr = [r for r in rej if r["category"] == c]
        top = collections.Counter(reason(r["error"]) for r in rr).most_common(2)
        lines.append(f"| {c} | {a} | {len(rr)} | {len(rr) / max(1, a + len(rr)) * 100:.0f}% | "
                     f"{'; '.join(f'{k} ({n})' for k, n in top)} |")
    lines += ["", "## Examples (most recent first)", ""]
    for rs, items in sorted(by_reason.items(), key=lambda x: -len(x[1])):
        lines += [f"### {rs} ({len(items)})", ""]
        for r in list(reversed(items))[:4]:
            lines.append(f"- **{r['category']}**: {r['user'][:200]}")
            lines += [f"    - {s}" for s in summarize_convo(r.get("messages"))]
        lines.append("")
    out = ROOT / "data/gen/reports" / f"{base.name}-rejects.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines))
    print(f"wrote {out} ({len(rej)} rejects)")


if __name__ == "__main__":
    main()
