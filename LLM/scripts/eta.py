#!/usr/bin/env python3
"""Time-left estimates shared by the dashboard and the cluster scheduler, so both show the same times.

Training jobs: steps left x seconds per step, measured from the metrics log (total time over total steps,
stop / resume pauses left out); the trainer's progress bar only before the metrics have timings. Other jobs: the last progress bar in their log (conversion stages,
downloads), with its own remaining time where that is meaningful.

  python3 scripts/eta.py RUN_DIR LOG     # prints JSON {step, max_steps, s_per_step, hours_left, ...}
"""
import json
import re
import statistics
import sys
from pathlib import Path

# tqdm: "label:  50%|█████     | 8/16 [1:13:33<1:02:35, 469.43s/it]"  (or "2.1it/s")
BAR = re.compile(r"(?:\[(?P<tag>[\w.-]+)\]\s*)?(?P<label>[A-Za-z][\w .-]*?)?:?\s*(?P<pct>\d+)%\|[^|]*\|\s*"
                 r"(?P<n>\d+)/(?P<total>\d+)\s*\[(?P<elapsed>[\d:]+)<(?P<left>[\d:?]+),\s*"
                 r"(?P<rate>[\d.]+)(?P<unit>s/it|it/s)")


# scripts/fetch_model.py: "[download] NAME: 120.3/235.0 GB (51%) · 45 MB/s · ~1 h 3 min left"
DL = re.compile(r"\[download\] (?P<name>[^:]+): (?P<done>[\d.]+)/(?P<total>[\d.]+) GB \((?P<pct>\d+)%\) · "
                r"(?P<rate>[\d.]+) MB/s · ~(?:(?P<h>\d+) h )?(?:(?P<m>\d+) min|\?) left")


def last_download(log_text):
    """The last progress line of a fetch_model.py download: dict(done_gb, total_gb, pct, mb_s, left_h)."""
    m = None
    for m in DL.finditer(log_text[-20000:]):
        pass
    if not m:
        return None
    left = None if m["m"] is None else (int(m["h"] or 0) * 60 + int(m["m"])) / 60
    return {"name": m["name"], "done_gb": float(m["done"]), "total_gb": float(m["total"]), "pct": int(m["pct"]),
            "mb_s": float(m["rate"]), "left_h": left}


def _hms(t):
    if not t or "?" in t:
        return None
    s = 0
    for p in t.split(":"):
        s = s * 60 + int(p)
    return s


def last_bar(log_text):
    """The last progress bar in a log: dict(tag, label, n, total, left_h, s_per_it), or None."""
    tail = log_text[-60000:].replace("\r", "\n")
    m = None
    for m in BAR.finditer(tail):
        pass
    if not m:
        return None
    rate = float(m["rate"])
    s_per_it = rate if m["unit"] == "s/it" else (1 / rate if rate else None)
    left = _hms(m["left"])
    return {"tag": m["tag"], "label": (m["label"] or "").strip(), "n": int(m["n"]), "total": int(m["total"]),
            "left_h": left / 3600 if left is not None else None, "s_per_it": s_per_it}


def metrics_rate(run_dir):
    """Seconds per step from metrics.jsonl: total time / total steps over recent logged spans, leaving
    out spans that contain a stop / resume pause (> 3x the typical span). Total over total, not a median,
    because step times vary (Dory runs 1-4 loops per step)."""
    try:
        mets = [json.loads(l) for l in (Path(run_dir) / "metrics.jsonl").read_text().splitlines()[-80:]]
    except (OSError, ValueError):
        return None
    pts = [(m["t"], m["step"]) for m in mets if m.get("t") and m.get("step")]
    spans = [(t2 - t1, s2 - s1) for (t1, s1), (t2, s2) in zip(pts, pts[1:]) if s2 > s1 and t2 > t1]
    if not spans:
        return None
    typical = statistics.median(dt / ds for dt, ds in spans)
    # after a move to another machine (Inkling: Z13 -> Spark, 2026-12-07) or any change of pace, only the
    # current run counts: the newest spans back to a pause or to a rate more than 2x off the newest one
    seg, ref = [], None
    for dt, ds in reversed(spans):
        r = dt / ds
        if r > 3 * typical and not seg:
            continue  # the newest span holds a pause: look past it
        if r > 3 * typical or (ref is not None and not ref / 2 <= r <= ref * 2):
            break
        ref = ref or r
        seg.append((dt, ds))
    if len(seg) >= 2 and len(seg) < len(spans):
        return sum(dt for dt, _ in seg) / sum(ds for _, ds in seg)
    keep = [(dt, ds) for dt, ds in spans if dt / ds <= 3 * typical]
    return sum(dt for dt, _ in keep) / sum(ds for _, ds in keep)


def training(run_dir, log_text=""):
    """Time left for a training run: dict(step, max_steps, s_per_step, hours_left, source) or {}."""
    try:
        st = json.loads((Path(run_dir) / "status.json").read_text())
    except (OSError, ValueError):
        return {}
    step, total = st.get("step") or 0, st.get("max_steps")
    out = {"step": step, "max_steps": total, "phase": st.get("phase")}
    sps = metrics_rate(run_dir)
    if sps:
        out.update(s_per_step=sps, source="metrics")
    else:  # no timing in the metrics yet: the trainer's own bar, if it matches the status file
        bar = last_bar(log_text) if log_text else None
        if bar and bar["s_per_it"] and total and bar["total"] == total and abs(bar["n"] - step) <= 2:
            out.update(s_per_step=bar["s_per_it"], source="trainer")
    if out.get("s_per_step") and total:
        out["hours_left"] = max(0, total - step) * out["s_per_step"] / 3600
    return out


def main():
    run_dir, log = sys.argv[1], Path(sys.argv[2])
    text = log.read_text(errors="replace")[-200000:] if log.exists() else ""
    r = training(run_dir, text) if (Path(run_dir) / "status.json").exists() else {}
    dl = None if r.get("hours_left") else last_download(text)
    if dl:
        r = {"download": dl, "hours_left": dl["left_h"]}
    if not r.get("hours_left"):
        b = last_bar(text)
        if b:
            r["bar"] = b
    print(json.dumps(r))


if __name__ == "__main__":
    main()
