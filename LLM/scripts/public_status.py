#!/usr/bin/env python3
"""The public status page: how far each Delphyn v0.1 model is, nothing else.

Built from an ALLOWLIST: every value on the page is chosen here (model names, stages, progress, a rough
time left, public Hugging Face links, how many machines are busy). Nothing from the private dashboard,
the logs or the machine list is copied over. Times are relative ("about 6 h"), and the update time is
UTC, shown in the reader's own time zone. The privacy scan (publish_code.scan) must pass on the output
or nothing is published.

  envs/train/bin/python scripts/public_status.py            # build runs/public/site/
  envs/train/bin/python scripts/public_status.py --push     # build, then publish (the cluster leader, ~10 min)

Published to its own repo (theonlyanonymous4/m3t0s1m-hpc, GitHub Pages, m3t0s1m-hpc.com) as ONE commit that
each push replaces, when something on the page changed or at least hourly (so "updated" stays honest).
"""
import html
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "runs/public/site"
HF = "https://huggingface.co/espressocheese/"

# repo, tier, variant, base model (public on the model cards), queue jobs that finish it (in order)
MODELS = [
    ("delphyn-nano-pacific", "Nano", "Pacific", "LFM2.5 1.2B", []),
    ("delphyn-nano-atlantic", "Nano", "Atlantic", "LFM3 1.7B", []),
    ("delphyn-nano-arctic", "Nano", "Arctic", "Gemma 4 E2B", []),
    ("delphyn-nano-antarctic", "Nano", "Antarctic", "Dory 1.0 4B", ["release-dory"]),
    ("delphyn-micro-pacific", "Micro", "Pacific", "Granite 4.2 8B", ["release-granite", "rkllm-granite"]),
    ("delphyn-micro-atlantic", "Micro", "Atlantic", "Gemma 4 E2B", []),
    ("delphyn-micro-arctic", "Micro", "Arctic", "Gemma 4 E4B", ["release-e4b"]),
    ("delphyn-micro-antarctic", "Micro", "Antarctic", "Dory 1.0 4B", ["release-dory"]),
    ("delphyn-mini-pacific", "Mini", "Pacific", "Gemma 4 E2B", ["rkllm-gemma", "npu-upload-gemma"]),
    ("delphyn-mini-atlantic", "Mini", "Atlantic", "Gemma 4 E4B", ["release-e4b", "rkllm-e4b"]),
    ("delphyn-mini-arctic", "Mini", "Arctic", "Gemma 4 26B A4B", ["release-gemma26"]),
    ("delphyn-mini-antarctic", "Mini", "Antarctic", "Inkling 2 Mini", ["release-inkling"]),
    ("delphyn-ultra", "Ultra", "", "Laguna S 2.1", ["release-ultra"]),
]
MEMORY = {"Nano": "4 GB", "Micro": "8 GB", "Mini": "16 GB", "Ultra": "80 GB"}
PHYSICAL = 4  # machines in the cluster (the Mac's VM and macOS count once)


def about(hours):
    if hours is None:
        return None
    if hours < 1:
        return "under an hour"
    if hours < 36:
        return f"about {round(hours)} h"
    return f"about {round(hours / 24)} days"


def stage_of(job, t, now):
    """(stage text, progress 0..1 or None, hours left or None) for one queue job."""
    if t is None or t["state"] == "done":
        return None
    kind = ("NPU conversion" if job.startswith("rkllm") else "NPU file upload" if job.startswith("npu-upload")
            else "Fine-tuning")
    prog = None
    p = t.get("progress") or ""
    if p.startswith("step ") and "/" in p:
        a, b = p[5:].split("/", 1)
        prog = int(a) / max(1, int(b))
    elif p.split() and "/" in p.split()[-1]:
        try:
            a, b = p.split()[-1].split("/")
            prog = int(a) / max(1, int(b))
        except ValueError:
            pass
    if t["state"] == "running":
        return kind, prog, t.get("remaining_h")
    if t["state"] == "stopped":
        return f"{kind} (paused)", None, None
    fin = (t.get("plan") or {}).get("finish_ts")
    return f"{kind} queued", None, (fin - now) / 3600 if fin else None


def build():
    now = time.time()
    try:
        tasks = {t["id"]: t for t in json.loads((ROOT / "runs/cluster/state.json").read_text())["tasks"]}
        nodes = json.loads((ROOT / "runs/cluster/state.json").read_text())["nodes"]
    except (OSError, ValueError, KeyError):
        tasks, nodes = {}, {}
    busy = {("mac" if n in ("mac", "mac-host") else n) for n in nodes
            if any(t["state"] == "running" and t.get("node") == n for t in tasks.values())}
    rows = []
    for repo, tier, variant, base, jobs in MODELS:
        st, ends = None, []
        for j in jobs:
            cur = stage_of(j, tasks.get(j), now)
            if cur:
                st = st or cur      # the stage shown: the first job not done yet
                if cur[2] is not None:
                    ends.append(cur[2])
        stage, prog, _ = st if st else ("Released", 1.0, None)
        left = max(ends) if ends else None  # the whole model: until its last job is done
        rows.append({"model": f"Delphyn {tier}" + (f" {variant}" if variant else ""), "memory": MEMORY[tier],
                     "base": base, "stage": stage,
                     "progress": None if prog is None else round(prog, 3), "time_left": about(left),
                     "link": HF + repo})
    done = sum(r["stage"] == "Released" for r in rows)
    status = {"release": "v0.1", "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now)),
              "released": done, "total": len(rows), "machines": PHYSICAL, "machines_busy": len(busy),
              "models": rows}
    return status


PAGE = """<!doctype html><html lang=en><head><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1"><meta http-equiv=refresh content=300>
<title>Delphyn v0.1 · training status</title>
<style>
:root{{--bg:#fff;--fg:#1d1d1f;--mut:#6e6e73;--line:#e5e5ea;--bar:#2f6fde;--ok:#1f8a4c}}
@media(prefers-color-scheme:dark){{:root{{--bg:#111214;--fg:#f2f2f4;--mut:#9a9aa2;--line:#2a2b30;--bar:#6aa0ff;--ok:#4cc27e}}}}
body{{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,-apple-system,Segoe UI,sans-serif}}
main{{max-width:860px;margin:0 auto;padding:28px 18px 40px}}
h1{{font-size:24px;margin:0 0 4px}} .mut{{color:var(--mut)}}
.sum{{display:flex;gap:28px;flex-wrap:wrap;margin:18px 0 22px}} .sum b{{display:block;font-size:26px}}
table{{width:100%;border-collapse:collapse}} th,td{{text-align:left;padding:10px 6px;border-bottom:1px solid var(--line);vertical-align:middle}}
th{{font-size:12px;text-transform:uppercase;letter-spacing:.04em;color:var(--mut);font-weight:600}}
.track{{height:6px;background:var(--line);border-radius:3px;min-width:90px}} .fill{{height:6px;background:var(--bar);border-radius:3px}}
.done .fill{{background:var(--ok)}} a{{color:inherit}} .rel{{color:var(--ok);font-weight:600}}
@media(max-width:600px){{.hide{{display:none}}}}
</style></head><body><main>
<h1>Delphyn v0.1 · training status</h1>
<div class=mut>Assistant models for the Flipper One, fine-tuned on a small home cluster. Updated <span id=upd>{updated}</span>.</div>
<div class=sum><div><b>{released} / {total}</b><span class=mut>models released</span></div>
<div><b>{busy} / {machines}</b><span class=mut>machines working</span></div></div>
<table><tr><th>Model</th><th class=hide>Memory</th><th class=hide>Based on</th><th>Stage</th><th>Progress</th><th>Time left</th></tr>
{rows}</table>
<p class=mut style="margin-top:18px">Times left are estimates from the progress so far and move as the work goes on. Each model links to its Hugging Face page.</p>
</main><script>
(function(){{var t=new Date("{updated}");if(isNaN(t))return;var m=Math.round((Date.now()-t)/60000);
document.getElementById("upd").textContent=(m<1?"just now":m<120?m+" min ago":Math.round(m/60)+" h ago")+" ("+t.toLocaleString()+")";}})();
</script></body></html>
"""


def render(s):
    e = html.escape
    rows = ""
    for r in s["models"]:
        rel = r["stage"] == "Released"
        bar = "" if r["progress"] is None else (
            f'<div class="track{" done" if rel else ""}"><div class=fill style="width:{100 * r["progress"]:.0f}%"></div></div>')
        rows += (f'<tr><td><a href="{e(r["link"])}">{e(r["model"])}</a></td><td class=hide>{e(r["memory"])}</td>'
                 f'<td class=hide>{e(r["base"])}</td><td{" class=rel" if rel else ""}>{e(r["stage"])}</td>'
                 f'<td>{bar}</td><td class=mut>{e(r["time_left"] or ("—" if not rel else ""))}</td></tr>\n')
    return PAGE.format(updated=e(s["updated_utc"]), released=s["released"], total=s["total"],
                       busy=s["machines_busy"], machines=s["machines"], rows=rows)


REPO = ROOT / "runs/public/repo"
GIT_ENV = {"GIT_AUTHOR_NAME": "theonlyanonymous4", "GIT_COMMITTER_NAME": "theonlyanonymous4"}


def push(s):
    import os
    import subprocess
    if not (REPO / ".git").exists():
        print("no publishing repo here (runs/public/repo); skipped")
        return
    old = {}
    try:
        old = json.loads((REPO / "status.json").read_text())
    except (OSError, ValueError):
        pass
    age = time.time() - (REPO / "status.json").stat().st_mtime if (REPO / "status.json").exists() else 1e9
    if old.get("models") == s["models"] and old.get("machines_busy") == s["machines_busy"] and age < 3600:
        print("nothing changed; not pushed")
        return
    for f in ("index.html", "status.json"):
        shutil.copy(OUT / f, REPO / f)
    env = {**os.environ, **GIT_ENV}
    git = lambda *a: subprocess.run(["git", *a], cwd=REPO, env=env, capture_output=True, text=True, timeout=300)  # noqa: E731
    git("checkout", "-q", "--orphan", "snapshot")
    git("add", "-A")
    c = git("commit", "-q", "-m", "Status snapshot\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>")
    git("branch", "-D", "main")
    git("branch", "-m", "main")
    p = git("push", "-q", "--force", "origin", "main")
    print("pushed" if p.returncode == 0 else f"push FAILED: {(p.stderr or c.stderr)[-300:]}")


def main():
    import publish_code
    s = build()
    tmp = OUT.with_name("site.new")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    (tmp / "index.html").write_text(render(s))
    (tmp / "status.json").write_text(json.dumps(s, indent=1))
    hits = publish_code.scan(tmp)
    if hits:
        print("privacy scan FAILED; not built:", *hits, sep="\n  ")
        sys.exit(1)
    shutil.rmtree(OUT, ignore_errors=True)
    tmp.rename(OUT)
    print(f"built {OUT} ({s['released']}/{s['total']} released, {s['machines_busy']}/{s['machines']} machines busy)")
    if "--push" in sys.argv:
        push(s)


if __name__ == "__main__":
    main()
