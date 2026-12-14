#!/usr/bin/env python3
"""The public status page: how far each Delphyn v0.1 model is, nothing else.

Built from an ALLOWLIST: every value on the page is chosen here (model names, stages, progress, a rough
time left, public Hugging Face links, how many machines are busy). Nothing from the private dashboard,
the logs or the machine list is copied over. Times are relative ("about 6 h"), and the update time is
UTC, shown in the reader's own time zone. The privacy scan (publish_code.scan) must pass on the output
or nothing is published.

  envs/train/bin/python scripts/public_status.py            # build runs/public/site/
  envs/train/bin/python scripts/public_status.py --push     # build, then publish (the cluster leader, every cycle)

Published to its own repo (theonlyanonymous4/m3t0s1m-hpc, GitHub Pages, m3t0s1m-hpc.com) as ONE commit that
each push replaces: when something on the page changed (at most every 6 min, the GitHub Pages build limit)
or at least hourly (so "updated" stays honest). An open page reads the live feed (scripts/public_live.py,
live.m3t0s1m-hpc.com through a Cloudflare Tunnel on every manager) every 5 s, and falls back to this
published status.json when no machine answers.
"""
import html
import hashlib
import json
import re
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
    ("delphyn-mini-pacific", "Mini", "Pacific", "Gemma 4 E2B", ["rkllm", "npu-upload-gemma"]),
    ("delphyn-mini-atlantic", "Mini", "Atlantic", "Gemma 4 E4B", ["release-e4b", "rkllm-e4b"]),
    ("delphyn-mini-arctic", "Mini", "Arctic", "Gemma 4 26B A4B", ["release-gemma26"]),
    ("delphyn-mini-antarctic", "Mini", "Antarctic", "Inkling 2 Mini", ["train-inkling", "release-inkling"]),
    # Delphyn Ultra (80 GB machines): STRICT 2-hour training cap each; start once the Mac has no other v0.1 work
    ("delphyn-ultra-atlantic", "Ultra", "Atlantic", "Laguna S 2.1", ["release-ultra"]),
    ("delphyn-ultra-pacific", "Ultra", "Pacific", "gpt-oss-120b", ["release-ultra-pacific"]),
    ("delphyn-ultra-indian", "Ultra", "Indian", "Mistral Small 4", ["release-ultra-indian"]),
]
# Delphyn v0.2 (user, 2026-12-10): 16 models, at most 5 per tier, trained smallest tier first (4 GB, 8 GB, 16 GB,
# then Ultra). Every tier has one long-context option named Indian (extra long-document training, the longest
# context that fits the device, measured in data/v02/mem). Names that moved from v0.1 left their v0.1 repo renamed
# "-deprecated" (V01_REPO). The jobs that train and release each model are added here when they are queued.
V02_MODELS = [
    ("delphyn-nano-pacific", "Nano", "Pacific", "LFM2.5 1.2B", []),
    ("delphyn-nano-arctic", "Nano", "Arctic", "Gemma 4 E2B", []),
    ("delphyn-nano-indian", "Nano", "Indian", "LFM3 1.7B", []),
    ("delphyn-micro-pacific", "Micro", "Pacific", "Granite 4.2 8B", []),
    ("delphyn-micro-arctic", "Micro", "Arctic", "Gemma 4 E4B", []),
    ("delphyn-micro-antarctic", "Micro", "Antarctic", "Dory 1.0 4B", []),
    ("delphyn-micro-indian", "Micro", "Indian", "Gemma 4 E2B", []),
    ("delphyn-mini-pacific", "Mini", "Pacific", "Gemma 4 E2B", []),
    ("delphyn-mini-atlantic", "Mini", "Atlantic", "Gemma 4 E4B", []),
    ("delphyn-mini-arctic", "Mini", "Arctic", "gpt-oss-20b", []),
    ("delphyn-mini-antarctic", "Mini", "Antarctic", "Inkling 2 Mini", []),
    ("delphyn-mini-indian", "Mini", "Indian", "Gemma 4 26B A4B", []),
    ("delphyn-ultra-atlantic", "Ultra", "Atlantic", "Laguna S 2.1", []),
    ("delphyn-ultra-pacific", "Ultra", "Pacific", "gpt-oss-120b", []),
    ("delphyn-ultra-indian", "Ultra", "Indian", "Mistral Small 4", []),
]
# long-context option per tier: the context it ships with (measured; None = being measured)
V02_CONTEXT = {"delphyn-nano-indian": "128K", "delphyn-micro-indian": "128K", "delphyn-mini-indian": "128K",
               "delphyn-ultra-indian": "up to 1M (trained); set by its memory test"}
# v0.1 repos renamed when v0.2 moved their name (the v0.1 rows link here)
V01_REPO = {"delphyn-nano-atlantic": "delphyn-nano-atlantic-deprecated",
            "delphyn-micro-atlantic": "delphyn-micro-atlantic-deprecated",
            "delphyn-mini-arctic": "delphyn-mini-arctic-deprecated"}
V02_ORDER = {"Nano": 0, "Micro": 1, "Mini": 2, "Ultra": 3}
V02_MODELS.sort(key=lambda m: V02_ORDER[m[1]])  # stable: keeps the variant order inside a tier


def v02_models(tasks, now):
    rows = []
    for repo, tier, variant, base, jobs in V02_MODELS:
        st = next((c for c in (stage_of(j, tasks.get(j), now) for j in jobs) if c), None)
        stage = st[0] if st else ("Released" if jobs else "Planned")
        rows.append({"model": f"Delphyn {tier} {variant}", "memory": MEMORY[tier], "base": base, "stage": stage,
                     "params": params_of(base), "long_context": variant == "Indian",
                     "link": HF + repo})
    return rows


# base model -> (eval model key, queue job that evaluates it)
EVALS = {"LFM2.5 1.2B": ("lfm25", "eval-lfm"), "LFM3 1.7B": ("lfm3", "eval-lfm"), "Gemma 4 E2B": ("gemma", "eval-gemma"),
         "Dory 1.0 4B": ("dory", "eval-dory"), "Gemma 4 E4B": ("e4b", "eval-e4b"), "Granite 4.2 8B": ("granite", "eval-granite"),
         "Inkling 2 Mini": ("inkling-IQ3_XXS", "eval-inkling"), "Gemma 4 26B A4B": ("gemma26-IQ3_XXS", "eval-gemma26"),
         # the Ultras are scored inside their release jobs, after training
         "Laguna S 2.1": ("ultra", "release-ultra"), "gpt-oss-120b": ("ultra_pacific", "release-ultra-pacific"),
         "Mistral Small 4": ("ultra_indian", "release-ultra-indian")}
# active / total parameters per token, from the official model cards (MoE: experts used per token; Inkling 2 Mini is
# a looped model, 3 passes; Gemma 4 E2B/E4B: "effective" parameters, the rest are per-layer embedding lookups)
PARAMS = {"LFM2.5 1.2B": ("1.2B", "1.2B", "dense"), "LFM3 1.7B": ("1.7B", "1.7B", "dense"),
          "Gemma 4 E2B": ("2.3B", "5.1B", "effective"),
          "Gemma 4 E4B": ("4.5B", "8B", "effective"),
          "Dory 1.0 4B": ("4B", "4B", "looped: 40 of its layers run twice per token"), "Granite 4.2 8B": ("8B", "8B", "dense"),
          "Gemma 4 26B A4B": ("3.8B", "25.2B", "MoE"), "Inkling 2 Mini": ("5.4B", "26.4B", "looped, 3 passes"),
          "gpt-oss-20b": ("3.6B", "21B", "MoE"), "gpt-oss-120b": ("5.1B", "117B", "MoE"),
          "Laguna S 2.1": ("8B", "118B", "MoE"), "Mistral Small 4": ("6.5B", "119B", "MoE")}


def params_of(base):
    a, t, kind = PARAMS.get(base, ("", "", ""))
    return "" if not a else (f"{a} ({kind})" if a == t else f"{a} of {t} ({kind})")


MEMORY = {"Nano": "4 GB", "Micro": "8 GB", "Mini": "16 GB", "Ultra": "80 GB"}
# machines and accelerators that can work at once: Z13, Spark, Framework, Mac Studio (its VM and macOS count once),
# Tiiny, MNT Pocket Reform, and one Raspberry Pi (the Pi 4 and the two Pi 5s share one SD card: one runs at a time)
PHYSICAL = 7


def about(hours):
    if hours is None:
        return None
    if hours < 1:
        return "under an hour"
    if hours < 36:
        return f"about {round(hours)} h"
    return f"about {round(hours / 24)} days"


# Delphyn v0.2 (user, 2026-12-09): data preparation first; each step lists the queue jobs that do it
V02_STEPS = [("Download and license-check the sources", ["v02-fetch"]),
             ("Build the knowledge packs (search index)", ["v02-packs"]),
             ("Teacher writes test and training questions (2 machines)", ["v02-qgen-spark", "v02-qgen-mac"]),
             ("Compare teachers per task: 9 open models from 6 labs",
              ["v02-llama-mac", "v02-dl-gptoss", "v02-dl-laguna", "v02-dl-inkling-mini-laptop", "v02-dl-inkling-mini", "v02-dl-laguna-spark", "v02-laguna-copy", "v02-teacher-copy", "v02-dl-gemma31",
               "v02-dl-mistral-small4", "v02-dl-mistral-large3", "v02-dl-inkling-small", "v02-dl-mistral-large4",
               "v02-dl-ergo", "v02-bake-suite", "v02-bake-gptoss", "v02-bake-laguna", "v02-bake-inkling-mini",
               "v02-bake-gemma31", "v02-bake-mistral-small4", "v02-bake-mistral", "v02-bake-inkling-small",
               "v02-bake-mistral-large4", "v02-bake-ergo", "v02-bake-style-gptoss", "v02-bake-style-laguna", "v02-bake-cmd-spark", "v02-bake-cmd-z13", "v02-bake-cmd-mac", "v02-judge-early-spark", "v02-judge-early-laguna-spark", "v02-judge-stage-early", "v02-judge-early2-spark", "v02-judge-stage3", "v02-judge-early3-spark", "v02-bake-retry-gptoss", "v02-bake-gather", "v02-bake-judge", "v02-bake-judge-spark",
               "v02-bake-score"]),
             ("Embed the knowledge packs (4 candidate models)", ["v02-embed"]),
             ("Second model checks the questions (Laguna S 2.1, another family than the writer)", ["v02-qcheck-spark", "v02-qcheck-z13", "v02-qcheck-pull", "v02-dedupe", "v02-dedupe-pull"]),
             ("Pick the embedding model (retrieval test, then fine-tune on realistic queries)",
              ["v02-embed-bench", "v02-real-queries", "v02-emb-stage", "v02-embed-ft", "v02-emb-pull", "v02-real-heldout-spark", "v02-real-train-spark", "v02-embed-bench2", "v02-embed-final", "v02-pack-vectors", "v02-embed-ft-real", "v02-emb-pull3", "v02-emb-pull2", "v02-embfinal-push", "v02-real-pull", "v02-real-stage", "v02-real-train-z13", "v02-real-train-move", "v02-real-train-pull"]),
             ("Security database (malware hashes, IOCs)", ["v02-secdb-mb", "v02-secdb-mb2", "v02-secdb-mb3"]),
             ("Real command output from an isolated lab network (Linux and security tools)", ["v02-lab-commands"]),
             ("Generate and check the training data (teacher writes, another family checks)",
              ["v02-gen", "v02-gen-rag-spark", "v02-check-rag-z13", "v02-check-rag-spark", "v02-check-rag-spark2", "v02-check-rag2-z13", "v02-redo-rag-tiiny", "v02-check-rag3-z13", "v02-dedupe2-laptop", "v02-gen-rag2-spark", "v02-gen-rag2-tiiny", "v02-gen-cmd-z13", "v02-cmd-push", "v02-check-cmd-spark", "v02-dl-gptoss120b-laptop", "v02-qgen2-laptop", "v02-qgen2-spark0", "v02-qgen2-spark1", "v02-qgen2-spark2", "v02-qcheck2-z13a", "v02-qcheck2-z13b",
               # every later round (task data, its checks and code tests): a trailing * matches by prefix
               "v02-tasks-*", "v02-check-tasks-*", "v02-check-flipper-*", "v02-check-final-*", "v02-verify-code-*"]),
             ("16 GB tier: memory test of gpt-oss-20b and Inkling 2 Mini with the RAG",
              ["v02-dl-gptoss20b", "v02-mem-16gb"]),
             ("Long-context memory test of the Indian picks (4 GB, 8 GB, 16 GB)", ["v02-mem-indian", "v02-mem-indian2", "v02-mem-indian3"]),
             ("Long-document data for the Indian models (whole documents and long logs, up to 256K tokens)",
              ["v02-longdoc-logs-spark", "v02-longdoc-summary-spark", "v02-longdoc-summary-tiiny", "v02-longdoc-summary-spark2", "v02-check-longdoc-z13a", "v02-check-longdoc-z13"])]


def prog_of(p):
    """0..1 from a queue job's progress text ("step 3/10", "sources 4/36"), or None."""
    p = p or ""
    try:
        if p.startswith("step ") and "/" in p:
            a, b = p[5:].split("/", 1)
            return int(a) / max(1, int(b))
        if p.split() and "/" in p.split()[-1]:
            a, b = p.split()[-1].split("/")
            return int(a) / max(1, int(b))
    except ValueError:
        pass
    return None


def v02_rows(tasks, now):
    rows = []
    for step, jobs in V02_STEPS:
        ids = [k for j in jobs for k in ([i for i in tasks if i.startswith(j[:-1])] if j.endswith("*") else [j])]
        ts = [tasks.get(j) for j in dict.fromkeys(ids)]
        if any(t and t["state"] != "cancelled" for t in ts):  # a job cancelled because another took over its work
            ts = [t for t in ts if not (t and t["state"] == "cancelled")]  # does not cancel the step
        cur = next((t for t in ts if t and t["state"] != "done"), None)
        if all(t is None for t in ts):
            stage, prog, left = "Not started", None, None
        elif cur is None:
            stage, prog, left = "Done", 1.0, None
        else:
            stage = {"running": "In progress", "pending": "Queued", "stopped": "Paused",
                     "cancelled": "Cancelled"}.get(cur["state"], cur["state"])
            run = [t for t in ts if t and t["state"] == "running"]
            if run:  # one step on several machines: running counts as in progress, progress averaged over its jobs
                stage = "In progress"
                ps = [1.0 if t["state"] == "done" else (prog_of(t.get("progress")) or 0.0) for t in ts if t]
                prog = sum(ps) / len(ps)
                left = max((t.get("remaining_h") or 0) for t in run) or None
            else:
                prog = None
                fin = max(((t.get("plan") or {}).get("finish_ts") or 0) for t in ts if t) or None
                left = (fin - now) / 3600 if fin else None
        rows.append({"step": step, "stage": stage, "progress": None if prog is None else round(prog, 3),
                     "time_left": about(left)})
    return rows


def stage_of(job, t, now):
    """(stage text, progress 0..1 or None, hours left or None) for one queue job."""
    if t is None or t["state"] == "done":
        return None
    kind = ("NPU conversion" if job.startswith("rkllm") else "NPU file upload" if job.startswith("npu-upload")
            else "Fine-tuning")
    prog = prog_of(t.get("progress"))
    if t["state"] == "running":
        return kind, prog, t.get("remaining_h")
    if t["state"] == "stopped":
        return f"{kind} (paused)", None, None
    if t["state"] == "cancelled":  # e.g. the Rockchip (NPU) builds, postponed by the user on 2026-12-09
        return "Postponed to a later release", None, None
    fin = (t.get("plan") or {}).get("finish_ts")
    return f"{kind} queued", None, (fin - now) / 3600 if fin else None


# models whose shipped file is another size than the one scored for their base model: that size's own eval
SHIPPED_EVALS = {"delphyn-nano-antarctic": ("dory-Q3_K_M", "eval-shipped"),
                 "delphyn-micro-atlantic": ("gemma-Q8_0", "eval-shipped")}


# repos that ship only an NPU (RKLLM) file: its quality can only be measured on the board itself, so the page
# shows the scores of the same fine-tune's GGUF and says so
NPU_ONLY = {"delphyn-mini-pacific", "delphyn-mini-atlantic"}


def eval_of(base, tasks, repo=None):
    text = _eval_of(base, tasks, repo)
    if repo in NPU_ONLY and text.startswith("Right tool"):
        return "Same fine-tune as a GGUF (the NPU file needs the board): " + text
    return text


def _eval_of(base, tasks, repo=None):
    """The evaluation column: the fine-tune's scores next to its untouched base model's, or where it stands."""
    key, job = SHIPPED_EVALS.get(repo) or EVALS.get(base, (None, None))
    t = tasks.get(job) if job else None
    if t is None:
        return "Not planned for v0.1"
    sc = (t.get("scores") or {}).get(key)
    if t["state"] == "done" and sc:
        f, b = sc["finetune"], sc["base"]
        pc = lambda x: f"{100 * x:.0f}%"  # noqa: E731
        return (f"Right tool {pc(f['tools'])} (base {pc(b['tools'])}) · "
                f"right command {pc(f['commands'])} (base {pc(b['commands'])})")
    if t["state"] == "running" and not job.startswith("eval-"):
        return "Evaluated after training"
    return {"running": "Evaluating now", "stopped": "Evaluation paused", "done": "Evaluated (scores coming)"}.get(
        t["state"], "Evaluation queued")


def load_tasks():
    try:
        return {t["id"]: t for t in json.loads((ROOT / "runs/cluster/state.json").read_text())["tasks"]}
    except (OSError, ValueError, KeyError):
        return {}


def build(tasks=None):
    """The public status from the cluster's jobs (default: runs/cluster/state.json)."""
    now = time.time()
    tasks = load_tasks() if tasks is None else tasks
    busy = {("mac" if t.get("node") in ("mac", "mac-host") else t.get("node")) for t in tasks.values()
            if t["state"] == "running" and t.get("node")}
    rows = []
    for repo, tier, variant, base, jobs, *more in MODELS:
        release = more[0] if more else "v0.1"  # a 6th entry names the release (v0.2 models)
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
                     "base": base, "params": params_of(base), "stage": stage, "eval": eval_of(base, tasks, repo),
                     "progress": None if prog is None else round(prog, 3), "time_left": about(left),
                     "link": HF + V01_REPO.get(repo, repo), "release": release,
                     "deprecated": repo in V01_REPO})
    done = sum(r["stage"] == "Released" for r in rows)
    status = {"release": "v0.1", "releases": sorted({r["release"] for r in rows}), "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now)),
              "released": done, "total": len(rows), "machines": PHYSICAL, "machines_busy": len(busy),
              "models": rows, "v02": v02_rows(tasks, now)}
    status["v02_models"] = v02_models(tasks, now)
    status["v02_total"] = len(status["v02_models"])
    status["v02_released"] = sum(r["stage"] == "Released" for r in status["v02_models"])
    status["bench"] = bench_summary()
    return status


def bench_summary():
    """The Raspberry Pi 4 benchmark with its RK3576 estimate (scripts/pibench/report.py), or None."""
    try:
        sys.path.insert(0, str(ROOT / "scripts/pibench"))
        import report
        b = report.summary()
        others = [x for x in report.boards() if x["board"] != "pi4"]
        if b is None and not others:
            return None
        return {**(b or {}), "boards": others, "estimates": report.estimates()}
    except Exception:  # noqa: BLE001  (the page must render without it)
        return None


BENCH_NOTE = ("Measured with the released v0.1 model files under each tier's Flipper One load: live packet capture (tshark) "
              "of the Wi-Fi traffic, and the memory held to the tier's model budget; llama.cpp on 4 threads, 8K context, as "
              "the Delphyn app runs it. Prompt t/s: reading speed (llama-bench pp512); tokens/s: writing speed (tg128); first "
              "answer: time until the first word of a real app request (system prompt and all 25 tool definitions, about "
              "3,000 tokens; follow-up questions reuse the cached prompt and start much sooner). Re-run as v0.2 models are released.")


def _fit(r, budget):
    e = html.escape
    if r.get("oom"):
        return "did not fit (out of memory)"
    if r.get("peak_gb") is None:
        err = str(r.get("error") or "").lower()
        return ("did not finish (timed out)" if "timed out" in err else
                "did not fit" if any(w in err for w in ("memory", "oom", "alloc")) else "did not finish" if err else "—")
    return (f'{r["peak_gb"]:g} GB' + ("" if r.get("fits") or not budget else " (over)")
            + (" (swapped)" if r.get("swapped") else ""))


def _norm(x):
    return re.sub(r"[^a-z0-9]", "", x.lower())


def v02_name(model, detail, tier):
    """The benchmarks ran the v0.1 files: show each under its v0.2 name, "A (formerly B)" when the name moved.
    Matched on the base model, in the same tier first."""
    base = _norm(detail.split(",")[0])
    hits = [m for m in V02_MODELS if _norm(m[3]) == base]
    hit = next((m for m in hits if m[1] == tier), hits[0] if hits else None)
    if not hit:
        return model
    new = f"Delphyn {hit[1]} {hit[2]}"
    note = "" if hit[1] == tier else f"; moved to the {MEMORY[hit[1]]} tier in v0.2"
    return new if new == model and not note else f"{new} (formerly {model.removeprefix('Delphyn ')}{note})"


def v02_names(b, tier):
    """A copy of the benchmark summary with every model row under its v0.2 name."""
    def rows(rs, t):
        return [dict(r, model=v02_name(r["model"], r.get("detail", ""), t)) for r in rs]
    out = dict(b, rows=rows(b.get("rows", []), "Nano"), micro_rows=rows(b.get("micro_rows", []), "Micro"))
    out["boards"] = [dict(bd, tiers=[dict(t, rows=rows(t["rows"], t["tier"].capitalize())) for t in bd["tiers"]])
                     for bd in b.get("boards") or []]
    est = dict(b.get("estimates") or {})
    est["tiers"] = {t: rows(rs, t.capitalize()) for t, rs in (est.get("tiers") or {}).items()}
    out["estimates"] = est
    return out


def render_tier_bench(b, tier):
    """One tier's device benchmarks: the Pi 4 (with its Flipper One estimate) and every other board with results."""
    if not b:
        return ""
    b = v02_names(b, tier)
    e = html.escape
    n = lambda x: "—" if x is None else f"{x:g}"  # noqa: E731

    def tr(r, budget, traffic):
        return (f'<tr><td>{e(r["model"])}<div class=mut>{e(r["detail"])}</div></td><td>{e(_fit(r, budget))}</td>'
                f'<td>{n(r["pi_pp"])}</td><td>{n(r["pi_tg"])}</td><td class=hide>{n(r["pi_ttft"])}{" s" if r.get("pi_ttft") is not None else ""}</td>'
                + (f'<td class="hide mut">{n(r.get("pi_pp_traffic"))} / {n(r.get("pi_tg_traffic"))}</td>' if traffic else "")
                + '</tr>\n')
    head = ('<tr><th>Model</th><th>{ram}</th><th>Prompt t/s</th><th>Tokens/s</th><th class=hide>First answer</th>{extra}</tr>')
    out = ""
    if tier == "Nano" and b.get("rows"):
        out += (f'<h4>Raspberry Pi 4 (4 GB, {b["arm_mhz"]} MHz Cortex-A72): the Flipper One\'s CPU cores, slower clock and memory</h4>'
                '<div class=mut style="margin-bottom:6px">Measured under the 4 GB tier\'s Flipper One load. The last column is '
                'a separate test with heavy Wi-Fi traffic, which costs the Pi 4 CPU time.</div>'
                f'<table>{head.format(ram="Peak RAM (budget 2.1 GB)", extra="<th class=hide>With 16 Mbit/s Wi-Fi traffic (prompt / tokens per s)</th>")}'
                + "".join(tr(r, True, True) for r in b["rows"]) + '</table>')
    if tier == "Micro" and b.get("micro_rows"):
        out += ('<h4>Raspberry Pi 4 (4 GB) · speed only</h4><div class=mut style="margin-bottom:6px">8 GB models that also run '
                'on the idle 4 GB Pi with all its memory (no Flipper load): only the speeds carry over. Micro Pacific (Granite 4.2 '
                '8B, 5.35 GB) does not fit in the Pi\'s 3.8 GB.</div>'
                f'<table>{head.format(ram="Peak RAM", extra="")}' + "".join(tr(r, False, False) for r in b["micro_rows"]) + '</table>')
    out += render_boards(b.get("boards") or [], tier)
    if not out:
        return ""
    out = render_estimate(b.get("estimates") or {}, tier) + out
    return (f'<h3>Device benchmarks</h3><div class=mut style="margin-bottom:8px">{e(BENCH_NOTE)} '
            f'Measured {e(b.get("updated") or "")}.</div>' + out)


def render_estimate(est, tier):
    """The Flipper One (RK3576) estimate for one tier, combining every board tested (scripts/pibench/report.py)."""
    rows = (est.get("tiers") or {}).get(tier.lower())
    if not rows:
        return ""
    e = html.escape
    rng = lambda v: "—" if not v else (f"{v[0]:g}" if v[0] == v[1] else f"{v[0]:g}–{v[1]:g}")  # noqa: E731

    def mem(r):
        if r["peak_gb"] is not None:
            return f'{r["peak_gb"]:g} GB' + ("" if r["fits"] else " (over)")
        if r.get("peak_upper_gb") is not None:
            return f'under {r["peak_upper_gb"]:g} GB'
        return "—"

    def secs(v):
        if not v:
            return "—"
        f = lambda x: f"{x / 60:.0f} min" if x >= 120 else f"{x:.0f} s"  # noqa: E731
        a, b = f(v[0]), f(v[1])
        if a == b:
            return a
        return f"{a.split()[0]}–{b}" if a.split()[1] == b.split()[1] else f"{a}–{b}"
    trs = "".join(f'<tr><td>{e(r["model"])}<div class=mut>{e(r["detail"])}</div></td><td>{e(mem(r))}</td>'
                  f'<td><b>{e(rng(r["pp"]))}</b></td><td><b>{e(rng(r["tg"]))}</b></td><td class=hide><b>{e(secs(r["ttft"]))}</b></td>'
                  f'<td class="hide mut">{e(", ".join(r["sources"]) or "—")}</td></tr>' for r in rows)
    m = est.get("model") or {}
    return ('<h4>Flipper One (RK3576) estimate from every board tested</h4><div class=mut style="margin-bottom:6px">'
            'Estimates, not measurements, interpolated from every board that ran the model ('
            + e(", ".join(m.get("boards", []))) + '). Each board is described by its CPU (cores, clock, and the core\'s '
            'speed per clock) and its memory bandwidth. Prompt reading is limited by the CPU, so it scales with the CPU; '
            'the Cortex-A76 (Pi 5, RK3588) does ' + f'{m.get("a76_per_clock", 0):g}' + '× the work per clock of the '
            'Flipper One\'s Cortex-A72, measured from the prompt speeds of the models both ran. Writing each word costs '
            'CPU time plus memory time; both parts are fitted per model across the boards and evaluated for the Flipper '
            'One: 4 Cortex-A72 cores at 2.2 GHz, and 32-bit LPDDR5 at ' + "–".join(f"{x:g}" for x in m.get("rk_bw", []))
            + ' GB/s (its speed grade is unpublished, hence a range). Memory comes from boards with 4 KB memory pages, '
            'like the Flipper One\'s Debian (the Pi 5\'s kernel uses 16 KB pages, which overstates it: shown as "under" '
            'when it is the only measurement). First answer: the app\'s ~3,000-token first request.</div>'
            f'<table><tr><th>Model</th><th>Peak RAM (budget {rows[0]["budget"]:g} GB)</th><th>Prompt t/s</th><th>Tokens/s</th>'
            f'<th class=hide>First answer</th><th class=hide>From</th></tr>{trs}</table>')


def render_boards(boards, tier):
    """Measured numbers from the other boards (Raspberry Pi 5s, the RK3588 Pocket Reform) for one tier. Their
    Cortex-A76 cores are faster than the Flipper One's A72s; they feed the combined estimate."""
    e = html.escape
    n = lambda x: "—" if x is None else f"{x:g}"  # noqa: E731
    out = ""
    for bd in boards:
        for t in bd["tiers"]:
            if t["tier"] != tier.lower():
                continue
            sys.path.insert(0, str(ROOT / "scripts/pibench"))
            import report
            arch, ghz, bw = report.HW.get(bd["board"], ("Cortex-A76", None, None))
            p16 = bd["board"].startswith(report.PAGE16)
            fit = lambda r: (f'{r["peak_gb"]:g} GB*' if p16 and r.get("peak_gb") is not None  # noqa: E731
                             else _fit(r, t["load"]))
            trs = "".join(
                f'<tr><td>{e(r["model"])}<div class=mut>{e(r["detail"])}</div></td><td>{e(fit(r))}</td>'
                f'<td>{n(r["pp"])}</td><td>{n(r["tg"])}</td><td class=hide>{n(r["ttft"])}{" s" if r.get("ttft") is not None else ""}</td>'
                f'<td class=mut>{"under load" if r["condition"] == "flipper" else "idle"}{" · hot" if r.get("hot") else ""}</td></tr>'
                for r in t["rows"])
            out += (f'<h4>{e(bd["name"])}: measured</h4><div class=mut style="margin-bottom:6px">'
                    f'4 {arch} cores at {n(ghz)} GHz' + (f', {bw:g} GB/s memory (nominal)' if bw else "")
                    + ('. *Memory reads high on this board: its kernel uses 16 KB memory pages (4 KB on the Flipper One)'
                       if p16 else "")
                    + '. Faster cores than the Flipper One\'s Cortex-A72; these measurements feed the estimate above. '
                    '"hot": the run reached the board\'s thermal limit, where the clock is lowered.'
                    f' Measured {e(bd.get("updated") or "")}.</div>'
                    f'<table><tr><th>Model</th><th>Peak RAM (budget {t["budget"]:g} GB)</th><th>Prompt t/s</th><th>Tokens/s</th>'
                    f'<th class=hide>First answer</th><th></th></tr>{trs}</table>')
    return out


TIERS = [("Nano", "4 GB", "4 GB Flipper One"), ("Micro", "8 GB", "8 GB Flipper One"),
         ("Mini", "16 GB", "16 GB Flipper One"), ("Ultra", "80 GB", "80 GB machines (Tiiny)")]

PAGE = """<!doctype html><html lang=en><head><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1">
<title>Delphyn · training status</title>
<style>
:root{{--bg:#fff;--fg:#1d1d1f;--mut:#6e6e73;--line:#e5e5ea;--bar:#2f6fde;--ok:#1f8a4c;--tab:#f2f2f5}}
@media(prefers-color-scheme:dark){{:root{{--bg:#111214;--fg:#f2f2f4;--mut:#9a9aa2;--line:#2a2b30;--bar:#6aa0ff;--ok:#4cc27e;--tab:#1c1d21}}}}
body{{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,-apple-system,Segoe UI,sans-serif}}
main{{max-width:900px;margin:0 auto;padding:28px 18px 40px}}
h1{{font-size:24px;margin:0 0 4px}} .mut{{color:var(--mut)}}
h2{{font-size:19px;margin:22px 0 4px}} h3{{font-size:16px;margin:26px 0 4px}} h4{{font-size:15px;margin:16px 0 2px}}
.sum{{display:flex;gap:28px;flex-wrap:wrap;margin:18px 0 18px}} .sum b{{display:block;font-size:26px}}
table{{width:100%;border-collapse:collapse;margin-bottom:8px}} th,td{{text-align:left;padding:10px 6px;border-bottom:1px solid var(--line);vertical-align:middle}}
th{{font-size:12px;text-transform:uppercase;letter-spacing:.04em;color:var(--mut);font-weight:600}}
.track{{height:6px;background:var(--line);border-radius:3px;min-width:90px}} .fill{{height:6px;background:var(--bar);border-radius:3px}}
.done .fill{{background:var(--ok)}} #live.on{{color:#e5243b;font-weight:600}} #live.on .dot{{display:inline-block;width:8px;height:8px;margin:0 2px 1px 0;border-radius:50%;background:#e5243b;vertical-align:middle;animation:pulse 2s ease-in-out infinite}} @keyframes pulse{{0%{{opacity:1;box-shadow:0 0 0 0 rgba(229,36,59,.6)}} 50%{{opacity:.35}} 70%{{box-shadow:0 0 0 7px rgba(229,36,59,0)}} 100%{{opacity:1;box-shadow:0 0 0 0 rgba(229,36,59,0)}}}} a{{color:inherit}} .rel{{color:var(--ok);font-weight:600}}
.ev{{font-size:13px}} @media(max-width:600px){{.hide{{display:none}}}}
.tabs{{display:flex;flex-wrap:wrap;gap:6px;margin:6px 0 4px;padding:4px;background:var(--tab);border-radius:10px;position:sticky;top:0;z-index:2}}
.tabs button{{flex:1 1 auto;border:0;background:transparent;color:var(--fg);font:inherit;padding:8px 12px;border-radius:7px;cursor:pointer;white-space:nowrap}}
.tabs button[aria-selected=true]{{background:var(--bg);font-weight:600;box-shadow:0 1px 3px rgba(0,0,0,.15)}}
.tabs button .mut{{font-size:13px}} section[hidden]{{display:none}}
select{{font:inherit;color:var(--fg);background:var(--bg);border:1px solid var(--line);border-radius:6px;padding:3px 6px}}
</style></head><body><main>
<h1>Delphyn · training status</h1>
<div class=mut>Computers on flying dolphins. Updated <span id=upd>{updated}</span>. <span id=live class=mut></span></div>
<div class=sum><div><b id=busy>{busy} / {machines}</b><span class=mut>of up to {machines} machines / accelerators working</span></div>
<div><b id=rel>{released} / {total}</b><span class=mut>v0.1 models released</span></div>
<div><b>{v02released} / {v02total}</b><span class=mut>v0.2 models released</span></div></div>
<nav class=tabs role=tablist aria-label="Sections">{tabs}</nav>
{panels}
<p class=mut style="margin-top:18px">Times left are estimates from the progress so far and move as the work goes on. This page updates itself every few seconds while the cluster's live feed is up. Each model links to its Hugging Face page. v0.2 models are trained smallest first (4 GB, then 8 GB, then 16 GB, then Ultra) once the data is ready; each tier has one long-context option, named Indian, trained on whole documents and long logs and shipped with the longest context that fits the device's memory. Active parameters: the parameters used for each token (mixture-of-experts models use a few experts per token; Inkling 2 Mini loops its layers three times; Dory loops 40 of its layers twice; Gemma 4 E2B and E4B count their per-layer embedding tables apart). Evaluation (v0.1): on held-out test requests, how often the fine-tune picks the right tool and the right shell command, next to the same base model before fine-tuning (both at the same 4-bit size).</p>
</main><script>
(function(){{
var LIVE="https://live.m3t0s1m-hpc.com/status.json";
var upd="{updated}",PREP_DONE={prep_done},TIERS={tiers_js};
function tick(){{var t=new Date(upd);if(isNaN(t))return;var s=Math.max(0,Math.round((Date.now()-t)/1000)),m=Math.round(s/60);
document.getElementById("upd").textContent=(s<60?s+" s ago":m<120?m+" min ago":Math.round(m/60)+" h ago")+" ("+t.toLocaleString()+")";}}
function td(text,cls){{var c=document.createElement("td");if(cls)c.className=cls;if(text!=null)c.textContent=text;return c;}}
// tabs: the choice is kept in the address (#nano) and across reloads
var tabs=document.querySelectorAll(".tabs button"),TK="pubtab:"+location.pathname;
function show(id,keep){{var ok=false;tabs.forEach(function(b){{if(b.dataset.tab===id)ok=true;}});if(!ok)id=tabs[0].dataset.tab;
 tabs.forEach(function(b){{var on=b.dataset.tab===id;b.setAttribute("aria-selected",on?"true":"false");b.tabIndex=on?0:-1;}});
 document.querySelectorAll("section[data-tab]").forEach(function(s){{s.hidden=s.dataset.tab!==id;}});
 try{{sessionStorage.setItem(TK,id);}}catch(e){{}}
 if(!keep&&history.replaceState)history.replaceState(null,"","#"+id);}}
tabs.forEach(function(b,i){{b.addEventListener("click",function(){{show(b.dataset.tab);}});
 b.addEventListener("keydown",function(ev){{var k=ev.key==="ArrowRight"?1:ev.key==="ArrowLeft"?-1:0;if(!k)return;var nb=tabs[(i+k+tabs.length)%tabs.length];show(nb.dataset.tab);nb.focus();}});}});
var start=location.hash.slice(1);if(!start){{try{{start=sessionStorage.getItem(TK)||"";}}catch(e){{}}}}
show(start,true);
var vsel=document.getElementById("ver");
function showVer(){{if(!vsel)return;document.querySelectorAll("[data-ver]").forEach(function(x){{x.hidden=x.dataset.ver!==vsel.value;}});}}
if(vsel){{vsel.addEventListener("change",showVer);showVer();}}
// keep the view still: the row at the top of the screen stays at the same spot through updates and reloads
var K="pub:"+location.pathname,t0=Date.now();
try{{history.scrollRestoration="manual";}}catch(e){{}}
function marks(){{return document.querySelectorAll("main h1, main h2, main h3, main .sum, main table tr, main p");}}
function sig(el){{return el.tagName+":"+((el.cells&&el.cells[0]?el.cells[0]:el).textContent.trim().slice(0,80));}}
function anchor(){{var e=marks(),seen={{}};for(var i=0;i<e.length;i++){{var g=sig(e[i]);seen[g]=(seen[g]||0)+1;var r=e[i].getBoundingClientRect();if(r.height&&r.bottom>0)return {{sig:g,k:seen[g],top:r.top}};}}return null;}}
function find(a){{var e=marks(),seen={{}};for(var i=0;i<e.length;i++){{var g=sig(e[i]);seen[g]=(seen[g]||0)+1;if(g===a.sig&&seen[g]===a.k)return e[i];}}return null;}}
function back(st){{var el=st.a&&find(st.a);if(el)window.scrollBy(0,el.getBoundingClientRect().top-st.a.top);else window.scrollTo(st.x,st.y);}}
function save(){{try{{sessionStorage.setItem(K,JSON.stringify({{x:scrollX,y:scrollY,a:anchor()}}));}}catch(e){{}}}}
var stT;addEventListener("scroll",function(){{clearTimeout(stT);stT=setTimeout(save,200);}},{{passive:true}});
addEventListener("pagehide",save);
var restoreSt=null;try{{if(!location.hash)restoreSt=JSON.parse(sessionStorage.getItem(K)||"null");}}catch(e){{}}
if(restoreSt){{back(restoreSt);addEventListener("load",function(){{back(restoreSt);}});}}
function bar(p,done){{var c=td();if(p!=null){{var b=document.createElement("div"),f=document.createElement("div");b.className="track"+(done?" done":"");
 f.className="fill";f.style.width=Math.round(100*Math.min(1,Math.max(0,+p)))+"%";b.appendChild(f);c.appendChild(b);}}return c;}}
function draw(d){{
 var st=(restoreSt&&Date.now()-t0<3000)?restoreSt:{{x:scrollX,y:scrollY,a:anchor()}};restoreSt=null;
 upd=d.updated_utc;
 var pd=!!(d.v02&&d.v02.length&&d.v02.every(function(r){{return r.stage==="Done";}}));
 // data prep finished (or restarted): reload once so the page moves it; never again for the same state, even if
 // the reloaded copy is still the old one (a stale copy used to reload on every update)
 if(pd!==PREP_DONE){{var rk="pd-reload-"+pd;if(!sessionStorage.getItem(rk)){{sessionStorage.setItem(rk,"1");location.reload();return;}}}}
 document.getElementById("rel").textContent=d.released+" / "+d.total;
 document.getElementById("busy").textContent=d.machines_busy+" / "+d.machines;
 TIERS.forEach(function(t){{var tb=document.getElementById("tbl1-"+t[0]);if(!tb)return;var head=tb.rows[0];
  while(tb.rows.length>1)tb.deleteRow(1);
  d.models.filter(function(r){{return r.memory===t[1];}}).forEach(function(r){{
   var rel=r.stage==="Released",tr=document.createElement("tr"),a=document.createElement("a"),c0=td();
   a.textContent=r.model;if(String(r.link).indexOf("https://")===0)a.href=r.link;c0.appendChild(a);if(r.deprecated){{var sp=document.createElement("span");sp.className="mut";sp.textContent=" (deprecated)";c0.appendChild(sp);}}tr.appendChild(c0);
   tr.appendChild(td(r.base,"hide"));tr.appendChild(td(r.params||"","hide mut"));tr.appendChild(td(r.stage,rel?"rel":""));
   tr.appendChild(bar(r.progress,rel));tr.appendChild(td(r.time_left||(rel?"":"—"),"mut"));tr.appendChild(td(r.eval||"","mut ev"));
   head.parentNode.appendChild(tr);}});}});
 var t2=document.getElementById("tbl2");
 if(t2&&d.v02){{var h2=t2.rows[0];while(t2.rows.length>1)t2.deleteRow(1);
  d.v02.forEach(function(r){{var tr=document.createElement("tr"),dn=r.stage==="Done";tr.appendChild(td(r.step));tr.appendChild(td(r.stage,dn?"rel":""));
   tr.appendChild(bar(r.progress,dn));tr.appendChild(td(r.time_left||(dn?"":"—"),"mut"));h2.parentNode.appendChild(tr);}});}}
 tick();
 back(st);save();
}}
var live=false,lastLive=0,n=0;
var shown=null;
function mark(){{if(shown===live)return;shown=live;var e=document.getElementById("live");if(live){{var dot=document.createElement("span");dot.className="dot";dot.setAttribute("aria-hidden","true");e.replaceChildren(dot," Live");}}else e.textContent="Not live: showing the last published numbers";e.className=live?"on":"mut";}}
function get(u){{return fetch(u,{{cache:"no-store"}}).then(function(r){{return r.ok?r.json():null;}});}}
function load(){{
 n++;
 get(LIVE+"?t="+Date.now()).then(function(d){{if(!d||!d.updated_utc)throw 0;lastLive=Date.now();live=true;mark();if(d.updated_utc!==upd)draw(d);}})
 .catch(function(){{
  if(live&&Date.now()-lastLive<20000)return;  // one missed answer is not an outage
  live=false;mark();
  if(n%12===1)get("status.json?t="+Date.now()).then(function(d){{if(d&&d.updated_utc&&d.updated_utc>upd)draw(d);}}).catch(function(){{}});
 }});
}}
tick();setInterval(tick,1000);load();setInterval(load,5000);
}})();
</script></body></html>
"""


def render(s):
    e = html.escape
    v02 = s.get("v02", [])
    prep_done = bool(v02) and all(r["stage"] == "Done" for r in v02)

    def bar(p, done):
        return "" if p is None else (f'<div class="track{" done" if done else ""}"><div class=fill style="width:{100 * p:.0f}%"></div></div>')

    steps = "".join(f'<tr><td>{e(r["step"])}</td><td{" class=rel" if r["stage"] == "Done" else ""}>{e(r["stage"])}</td>'
                    f'<td>{bar(r["progress"], r["stage"] == "Done")}</td>'
                    f'<td class=mut>{e(r["time_left"] or ("" if r["stage"] == "Done" else "—"))}</td></tr>\n' for r in v02)
    # other tasks by version: only v0.2 has tracked tasks so far (v0.1's data work predates this page)
    tasks_by_ver = {"v0.2": ('<div class=mut style="margin-bottom:8px">Public knowledge packs the models search, phishing and '
                             'malware checks, coding, and log and radio-data analysis: the training data and checks for the v0.2 '
                             'models. Device benchmarks are under each tier.</div>'
                             f'<table id=tbl2><tr><th>Step</th><th>Stage</th><th>Progress</th><th>Time left</th></tr>{steps}</table>')}
    if prep_done:
        prep_title = "Other tasks"
        opts = "".join(f'<option value="{e(v)}"{" selected" if i == 0 else ""}>{e(v)}</option>'
                       for i, v in enumerate(sorted(tasks_by_ver, reverse=True)))
        prep_body = (f'<h2>Other tasks <label class=mut style="font-size:14px;font-weight:400;margin-left:8px">version '
                     f'<select id=ver>{opts}</select></label></h2>'
                     + "".join(f'<div data-ver="{e(v)}">{b}</div>' for v, b in tasks_by_ver.items()))
    else:
        prep_title = "Data preparation"
        prep_body = '<h2>Delphyn v0.2 · data preparation</h2>' + tasks_by_ver["v0.2"]
    prep = (f'<section data-tab=tasks role=tabpanel aria-label="{prep_title}">{prep_body}</section>')

    panels, tabs = [], []
    for tier, mem, who in TIERS:
        v2 = [r for r in s.get("v02_models", []) if r["memory"] == mem]
        v1 = [r for r in s["models"] if r["memory"] == mem]
        v2rows = "".join(
            f'<tr><td><a href="{e(r["link"])}">{e(r["model"])}</a>{" <span class=mut>(long context)</span>" if r.get("long_context") else ""}</td>'
            f'<td class=hide>{e(r["base"])}</td><td class="hide mut">{e(r.get("params", ""))}</td>'
            f'<td{" class=rel" if r["stage"] == "Released" else ""}>{e(r["stage"])}</td></tr>\n' for r in v2)
        v1rows = "".join(
            f'<tr><td><a href="{e(r["link"])}">{e(r["model"])}</a>{" <span class=mut>(deprecated)</span>" if r.get("deprecated") else ""}</td>'
            f'<td class=hide>{e(r["base"])}</td><td class="hide mut">{e(r.get("params", ""))}</td>'
            f'<td{" class=rel" if r["stage"] == "Released" else ""}>{e(r["stage"])}</td><td>{bar(r["progress"], r["stage"] == "Released")}</td>'
            f'<td class=mut>{e(r["time_left"] or ("—" if r["stage"] != "Released" else ""))}</td><td class="mut ev">{e(r["eval"])}</td></tr>\n'
            for r in v1)
        rel2 = sum(r["stage"] == "Released" for r in v2)
        body = (f'<h2>Delphyn {tier} · {e(who)}</h2>'
                f'<h3 style="margin-top:10px">v0.2 models <span class=mut style="font-weight:400">({rel2} / {len(v2)} released)</span></h3>'
                + (f'<table><tr><th>Model</th><th class=hide>Based on</th><th class=hide>Active parameters</th><th>Stage</th></tr>{v2rows}</table>'
                   if v2 else '<p class=mut>None planned.</p>')
                + render_tier_bench(s.get("bench"), tier)
                + '<h3>v0.1 models</h3>'
                + (f'<table id="tbl1-{tier}"><tr><th>Model</th><th class=hide>Based on</th><th class=hide>Active parameters</th><th>Stage</th>'
                   f'<th>Progress</th><th>Time left</th><th>Evaluation</th></tr>{v1rows}</table>' if v1 else '<p class=mut>None in v0.1.</p>'))
        panels.append(f'<section data-tab="{tier.lower()}" role=tabpanel aria-label="{tier}">{body}</section>')
        tabs.append(f'<button role=tab data-tab="{tier.lower()}">{tier} <span class=mut>{mem}</span></button>')
    ttab = f'<button role=tab data-tab=tasks>{prep_title}</button>'
    if prep_done:  # data prep done: it moves to the end as "Other tasks"
        tabs, panels = tabs + [ttab], panels + [prep]
    else:
        tabs, panels = [ttab] + tabs, [prep] + panels
    return PAGE.format(updated=e(s["updated_utc"]), released=s["released"], total=s["total"],
                       busy=s["machines_busy"], machines=s["machines"], v02total=s.get("v02_total", 0),
                       v02released=s.get("v02_released", 0), tabs="".join(tabs), panels="\n".join(panels),
                       prep_done="true" if prep_done else "false",
                       tiers_js=json.dumps([[t, m] for t, m, _ in TIERS]))


REPO = ROOT / "runs/public/repo"
MIN_GAP_S = 360  # GitHub Pages builds a branch ~10 times an hour at most: one push per 6 min stays under it
GIT_ENV = {"GIT_AUTHOR_NAME": "theonlyanonymous4", "GIT_COMMITTER_NAME": "theonlyanonymous4"}


def failed_line(line):
    """A log line saying a step failed: "... FAILED ..." or "exit code N" with N not 0."""
    m = re.search(r"exit code (-?\d+)", line)
    return " FAILED" in line or bool(m and m[1] != "0")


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
    same = (old.get("models") == s["models"] and old.get("machines_busy") == s["machines_busy"]
            and old.get("v02_models") == s.get("v02_models") and old.get("bench") == s.get("bench"))  # the v0.2 line-up and its links count too
    page_mark = REPO.parent / "page.sha"  # a new page design goes out right away
    page_sha = hashlib.sha256(PAGE.encode()).hexdigest()
    new_page = not page_mark.exists() or page_mark.read_text().strip() != page_sha
    if not new_page and same and age < 3600:
        print("nothing changed; not pushed")
        return
    if age < MIN_GAP_S and not new_page:
        print(f"changed, but the last push was {age:.0f} s ago; it goes out with a later one")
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
    if p.returncode == 0:
        page_mark.write_text(page_sha)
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
