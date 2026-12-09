#!/usr/bin/env python3
"""v0.1 release pipeline (job "release"): every Delphyn fine-tune, one model at a time.

Order: one default per tier first (Gemma 4 E2B -> Mini Pacific / Micro Atlantic / Nano Arctic,
LFM2.5 -> Nano Pacific, Granite 4.2 8B -> Micro Pacific), then LFM3, E4B, Dory, Gemma 4 26B A4B,
Inkling 2 Mini. Per model:

  train   scripts/train_sft.py --model M                      runs/M-sft/adapter
  merge   LoRA -> full bf16 checkpoint                        runs/M-sft/merged
  gguf    llama.cpp convert + quantize (+ importance matrix where marked)
  rkllm   RKLLM w4a16 for the RK3576 (Flipper One)              (NPU models only)
  upload  release repos (Delphyn ...) + raw full-weight repo flipper-one-assistant-<base>
          README from build_cards.py with a measured "Files" section; licenses shipped

Uploads happen automatically (user decision 2026-12-05: very early release, no eval gate). Text
files are scanned for private strings first (publish_code.scan); a hit stops that upload.
Each step leaves runs/release/<model>/<step>.ok, so restarting the job resumes. A failing model
is logged and skipped; the pipeline moves on to the next one. The Inkling teacher server is
stopped at the start (one heavy GPU job at a time) and restarted at the end.

  envs/train/bin/python scripts/release_v01.py [--models gemma,lfm25] [--no-upload]
"""
import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
PY = str(ROOT / "envs/train/bin/python")
RKPY = str(ROOT / "envs/rkllm/bin/python")
LC = ROOT / "tools/llama.cpp"
STATE = ROOT / "runs/release"
FILES = ROOT / "release/files"
LIC = ROOT / "release/licenses"
OWNER = "espressocheese"
VERSION = "v0.2"

APACHE, LFM, LFM3L, MDW = "Apache-2.0.txt", "LFM-Open-License-v1.0.txt", "LFM3-LICENSE.txt", "OpenMDW-1.1.txt"
# gguf: quant type -> card keys (build_cards.REPOS) that ship it. rkllm: card keys for the NPU files.
SPEC = {
    "gemma":   dict(name="Gemma 4 E2B", raw="gemma-4-e2b", lic=APACHE, rkllm=["gemma"],
                    gguf={"Q8_0": ["micro_atlantic"], "Q4_K_M": ["arctic"]}),
    "lfm25":   dict(name="LFM2.5-1.2B", raw="lfm2.5-1.2b", lic=LFM, rkllm=["lfm25"], gguf={"Q4_K_M": ["lfm25"]}),
    "granite": dict(name="Granite 4.2 8B", raw="granite-4.2-8b", lic=APACHE, rkllm=["granite"],
                    fold_llama=True, gguf={"Q4_K_M": ["granite"]}),
    "lfm3":    dict(name="LFM3-1.7B", raw="lfm3-1.7b", lic=LFM3L, gguf={"Q4_K_M": ["lfm3"]}),
    "e4b":     dict(name="Gemma 4 E4B", raw="gemma-4-e4b", lic=APACHE, rkllm=["e4b"], gguf={"Q4_0": ["micro_arctic"]}),
    "dory":    dict(name="Dory 1.0 4B", raw="dory-1.0-4b", lic=MDW, imatrix=True, llama="tools/llama.cpp-dory",
                    gguf={"Q4_K_M": ["dory"], "Q3_K_M": ["antarctic"]}),
    "gemma26": dict(name="Gemma 4 26B A4B", raw="gemma-4-26b-a4b", lic=APACHE, imatrix=True, gguf={"IQ3_XXS": ["gemma26"]}),
    "inkling": dict(name="Inkling 2 Mini", raw="inkling-2-mini", lic=APACHE, inkling=True, gguf={"IQ3_XXS": ["inkling"]}),
}
# v0.1 (user 2026-12-05): every Nano model plus a short Inkling run. Each fine-tune ships every Delphyn
# model it serves (gemma: Nano Arctic, Micro Atlantic, Mini Pacific; dory: Nano and Micro Antarctic).
# granite, e4b and gemma26 come back in a later release.
# Dory is back (user 2026-12-05): loop-aware training (train_sft LoopSampler); runs on the Dory llama.cpp build.
ORDER = ["gemma", "lfm25", "lfm3", "dory", "inkling"]
LATER = ["granite", "e4b", "gemma26"]
# Per-model training budget: (sample fraction, extra train_sft args). Inkling (50 GB MoE): a short run.
# No model is time-boxed (v0.2, user 2026-12-09: every model trains its full schedule; never pass --max-hours).
# Inkling: full v0.1 training like the others (user 2026-12-05, all 12 models: the 5%/8 h short run is dropped).
BUDGET = {
          # Dory: same data and settings as the others; chunked loss/feed-forward + RAM offload for >8K-token
          # examples (exact math, verified) because looped 16K-token steps otherwise held ~100 GB (Spark, 2026-12-05)
          "dory": (0.25, ["--chunked-loss", "--offload-after", "8192"]),
          # Gemma 4 E4B / 26B: 262K vocabulary (16K-token logits alone ~17 GB in fp32); same exact chunked mode
          "e4b": (0.25, ["--chunked-loss", "--offload-after", "8192"]),
          "gemma26": (0.25, ["--chunked-loss", "--offload-after", "8192"]),
          "granite": (0.25, ["--chunked-loss", "--offload-after", "8192"]),
          # Inkling: 201K vocabulary; its full logits swung GPU memory 55 -> 105 GB per step and filled the Z13's
          # GTT twice (machine froze, 2026-12-06). Chunked mode verified against its own loss (bf16, grads 2.6e-3)
          # Its examples stop at 8192 tokens, so offload from 2048 and 1024-position feed-forward chunks: at the 16 GiB-
          # reserve cap (89 of 105 GiB) a backward still asked for 5.6 GiB more at 4096 / 8192 (2026-12-06 07:41)
          # 15-minute checkpoints so an out-of-memory restart (train_sft's automatic step-down) loses little
          "inkling": (0.25, ["--chunked-loss", "--attn-chunk", "1024", "--ff-chunk", "1024", "--ckpt-minutes", "15"])}
# Inkling's built-in DSpark draft head (Unsloth's unmodified Q8_0 export, same repo revision and Apache-2.0
# terms as the stock Inkling file): shipped next to the fine-tune for speculative decoding (2026-12-05).
INKLING_DRAFT = ROOT / "models/inkling-2-mini-gguf/dspark-Inkling-2-Mini-Q8_0.gguf"
TEACHER = ["tools/llama.cpp/build-vulkan/bin/llama-server", "-m", "models/inkling-2-mini-gguf/Inkling-2-Mini-UD-Q8_K_XL.gguf",
           "--jinja", "-ngl", "99", "-c", "147456", "--parallel", "3", "--host", "127.0.0.1", "--port", "8090", "-fa", "on"]


def log(msg):
    print(f"[release {time.strftime('%a %H:%M:%S')}] {msg}", flush=True)


STOPPING = {"sig": None}


def _on_stop(signum, _frame):
    # A job stop (SIGTERM) reaches every process in the unit. This job must outlive its child: it relays
    # the child's output, and if it exited first the trainer would die on a broken pipe before saving
    # its stop checkpoint. So note the stop, keep relaying, and exit once the current step's child is done.
    STOPPING["sig"] = signal.Signals(signum).name
    print(f"[release] {STOPPING['sig']}: waiting for the current step to stop cleanly", flush=True)


SCHEDULE = ROOT / "release/schedule.json"


def schedule():
    """Models of this release, in order: release/schedule.json {"order": [...]}, else ORDER."""
    try:
        order = json.loads(SCHEDULE.read_text())["order"]
        bad = [m for m in order if m not in SPEC and not m.startswith("ultra")]  # Ultras: release_ultra.py (Mac, MLX)
        if bad:
            log(f"schedule.json: unknown models {bad} ignored")
        return [m for m in order if m in SPEC]
    except (OSError, ValueError, KeyError) as e:
        log(f"schedule.json unreadable ({e}); using the built-in order")
        return ORDER


def sh(cmd, logname=None, env=None, cwd=ROOT):
    """Run a command. Its full output goes to logs/release/<logname>.log AND is echoed into this job's
    log (verbose job output, user 2026-12-05), prefixed with the step name. Progress-bar redraws
    (tqdm, carriage returns) are echoed at most once a minute. Returns the exit code."""
    if logname:
        (ROOT / "logs/release").mkdir(parents=True, exist_ok=True)
    out = open(ROOT / f"logs/release/{logname}.log", "a") if logname else None
    tag = f"[{logname}] " if logname else ""
    log("$ " + " ".join(map(str, cmd))[:300])
    p = subprocess.Popen([str(c) for c in cmd], cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         env={**os.environ, "PYTHONUNBUFFERED": "1", **(env or {})})
    buf, last_bar = b"", 0.0
    for chunk in iter(lambda: p.stdout.read1(65536), b""):
        if out:
            out.write(chunk.decode(errors="replace"))
            out.flush()
        buf += chunk
        *parts, buf = re.split(rb"[\r\n]", buf)
        for raw in parts:
            line = raw.decode(errors="replace").rstrip()
            if not line:
                continue
            bar = "it/s]" in line or "s/it]" in line or re.search(r"\d+%\|", line)
            if bar:
                if time.time() - last_bar < 60:
                    continue
                last_bar = time.time()
            print(tag + line[:400], flush=True)
    rc = p.wait()
    if out:
        out.close()
    log(f"{tag}exit code {rc}")
    if STOPPING["sig"]:
        log(f"stopped ({STOPPING['sig']}); start the job again to resume")
        sys.exit(0)
    return rc


def step(model, name, fn):
    mark = STATE / model / f"{name}.ok"
    if mark.exists():
        return True
    t = time.time()
    ok = fn()
    if ok:
        mark.parent.mkdir(parents=True, exist_ok=True)
        mark.write_text(time.strftime("%Y-%m-%d %H:%M:%S") + f" ({(time.time() - t) / 60:.0f} min)\n")
        log(f"{model}: {name} done in {(time.time() - t) / 60:.0f} min")
    else:
        log(f"{model}: {name} FAILED (see logs/release/)")
    return ok


def run_dir(m):
    return ROOT / f"runs/{m}-sft"


def merged_dir(m):
    return ROOT / "models/inkling-2-mini-sft" if m == "inkling" else run_dir(m) / "merged"


def build_bin(name, llama=None):
    """llama.cpp tool from whichever build this machine has (Vulkan here, CPU on the CUDA laptop)."""
    root = ROOT / (llama or "tools/llama.cpp")
    for b in ("build-vulkan", "build-cuda", "build-metal", "build-cpu"):
        if (root / b / "bin" / name).exists():
            return str(root / b / "bin" / name)
    return str(root / "build-vulkan/bin" / name)


def in_box(cmd):
    """llama.cpp binaries are built (and run) inside the llmbuild distrobox on the immutable systems
    (SteamOS, Fedora Atomic); machines with a normal toolchain (Ubuntu on the Spark) run them directly."""
    if shutil.which("distrobox") and subprocess.run(["distrobox", "list"], capture_output=True,
                                                     text=True).stdout.count(" llmbuild "):
        return ["distrobox", "enter", "llmbuild", "--"] + [str(c) for c in cmd]
    return [str(c) for c in cmd]


# --- steps ---------------------------------------------------------------------------------------
def do_train(m):
    # v0.1 budget (user 2026-12-05): 1 epoch on a seeded 25% sample (~10M tokens per model); training
    # runs at ~200-350 tokens/s here, so the full 2-epoch mix would take ~4 days per small model.
    frac, extra = BUDGET.get(m, (0.25, []))
    rc = sh([PY, "scripts/train_sft.py", "--model", m, "--sample-frac", str(frac), "--epochs", "1"] + extra, f"{m}-train")
    if (run_dir(m) / "STOPPED").exists():
        log(f"{m}: training was stopped (job stop); restart the job to resume")
        sys.exit(0)
    return rc == 0 and (run_dir(m) / "DONE").exists()


def do_merge(m):
    if m == "inkling":
        return sh([PY, "scripts/merge_inkling.py", run_dir(m) / "adapter", merged_dir(m)], f"{m}-merge") == 0
    return sh([PY, "scripts/merge_lora.py", "--model", m, run_dir(m) / "adapter", merged_dir(m)], f"{m}-merge") == 0


def release_name(key):
    import build_cards
    return build_cards.REPOS[key]


def file_stem(key):
    return "-".join(p.capitalize() for p in release_name(key).split("-")) + f"-{VERSION}"


def gguf_path(m, q):
    return run_dir(m) / "gguf" / f"{m}-{q}.gguf"


def gguf_ok(path, min_gb=0.0):
    """A finished GGUF: the magic bytes and a plausible size (a failed llama-quantize leaves a stub)."""
    try:
        with open(path, "rb") as f:
            magic = f.read(4)
    except OSError:
        return False
    ok = magic == b"GGUF" and path.stat().st_size >= min_gb * 1e9
    if not ok:
        log(f"{path.name}: not a finished GGUF ({magic!r}, {path.stat().st_size / 1e9:.2f} GB)")
    return ok


def do_gguf(m):
    s = SPEC[m]
    gdir = run_dir(m) / "gguf"
    gdir.mkdir(parents=True, exist_ok=True)
    llama = ROOT / s.get("llama", "tools/llama.cpp")
    if s.get("inkling"):
        calib = ROOT / "data/calib/inkling/calib.txt"
        rc = sh(["bash", "scripts/export_inkling_gguf.sh", merged_dir(m), calib, gdir / "inkling"], f"{m}-gguf")
        if rc != 0:
            return False
        if (gdir / "inkling-IQ3_XXS.gguf") != gguf_path(m, "IQ3_XXS"):
            os.replace(gdir / "inkling-IQ3_XXS.gguf", gguf_path(m, "IQ3_XXS"))
        return gguf_ok(gguf_path(m, "IQ3_XXS"), min_gb=5)
    base = gdir / f"{m}-BF16.gguf"
    if not base.exists():
        if sh([PY, llama / "convert_hf_to_gguf.py", merged_dir(m), "--outtype", "bf16", "--outfile", base],
              f"{m}-gguf", env={"PYTHONPATH": str(llama / "gguf-py")}) != 0:
            return False
    imat = None
    if s.get("imatrix"):
        cdir = ROOT / f"data/calib/{m}"
        if not (cdir / "calib.txt").exists():
            sh([PY, "scripts/make_calib.py", "--model", merged_dir(m), "--calib-chars", "800000",
                "--kld-chars", "80000", "--out", cdir], f"{m}-gguf")
        imat = gdir / f"{m}-imatrix.gguf"
        if not imat.exists() and sh(in_box([build_bin("llama-imatrix", s.get("llama")), "-m", base, "-f", cdir / "calib.txt",
                                            "-o", imat, "-ngl", "99", "-c", "4096", "--chunks", "200"]), f"{m}-gguf") != 0:
            return False
    for q in s["gguf"]:
        out = gguf_path(m, q)
        if out.exists():
            continue
        cmd = [build_bin("llama-quantize", s.get("llama"))] + (["--imatrix", imat] if imat else []) + [base, out, q]
        if sh(in_box(cmd), f"{m}-gguf") != 0:
            return False
    return True


def do_rkllm(m):
    s = SPEC[m]
    src = merged_dir(m)
    if s.get("fold_llama"):
        llama_dir = run_dir(m) / "merged-llama"
        if not (llama_dir / "config.json").exists() and \
                sh([PY, "scripts/granite_to_llama.py", src, llama_dir], f"{m}-rkllm") != 0:
            return False
        src = llama_dir
    out = run_dir(m) / "rkllm"
    for plat in NPU_PLATFORMS:
        if list(out.glob(f"*_{plat}.rkllm")):
            continue
        env = {"RK_PLATFORM": plat, "RK_DEVICE": "cpu", "RK_DTYPE": "float32",
               "RK_CALIB": str(ROOT / f"data/sft/{m}.jsonl"), "RK_CALIB_N": "48"}
        if sh(["nice", "-n", "10", RKPY, "scripts/convert_e2b.py", src, out], f"{m}-rkllm", env=env) != 0:
            return False
    return all(list(out.glob(f"*_{p}.rkllm")) for p in NPU_PLATFORMS)


# --- memory estimates (written on the cards) ----------------------------------------------------
def kv_gb(cfg, ctx):
    """fp16 KV cache for ctx tokens, from the model config (attention layers only; sliding-window
    layers capped at the window; Gemma's KV-sharing layers add nothing)."""
    c = cfg.get("text_config", cfg)
    n = c["num_hidden_layers"]
    types = c.get("layer_types") or ["full_attention"] * n
    heads = c["num_attention_heads"]
    kvh = c.get("num_key_value_heads", heads)
    hd = c.get("head_dim") or c["hidden_size"] // heads
    ghd = c.get("global_head_dim") or hd
    gkv = c.get("num_global_key_value_heads") or kvh
    shared = c.get("num_kv_shared_layers") or 0
    win = c.get("sliding_window") or ctx
    tot = 0
    for i, t in enumerate(types[: n - shared]):
        if "conv" in t or "mamba" in t or "linear" in t:
            continue
        if "sliding" in t:
            tot += 2 * kvh * hd * min(ctx, win) * 2
        else:
            tot += 2 * gkv * ghd * ctx * 2
    return tot / 1e9


def size_gb(p):
    return p.stat().st_size / 1e9


# NPU builds target the Flipper One's RK3576 only (user 2026-12-06: RK3588 only if the user asks for it). Note for
# then: the RK3588 has no 4-bit weights (rkllm-toolkit 1.3.1 refuses w4a16 for it; w8a8 works).
NPU_PLATFORMS = ("RK3576",)


def files_section(key, m):
    s = SPEC[m]
    cfg = json.loads((merged_dir(m) / "config.json").read_text()) if (merged_dir(m) / "config.json").exists() else None
    rows, notes = [], []
    if key in s.get("rkllm", []):
        for f in sorted((run_dir(m) / "rkllm").glob("*.rkllm")):
            plat = "RK3576 (Flipper One)" if "RK3576" in f.name else "RK3588 (other boards)"
            sz = size_gb(f)
            est = (f"~{sz + kv_gb(cfg, 4096) + 0.3:.1f} GB at 4K context, ~{sz + kv_gb(cfg, 16384) + 0.3:.1f} GB at 16K"
                   if cfg else "")
            rows.append(f"| `rkllm/{file_stem(key)}_w4a16_{f.name.rsplit('_', 1)[1].split('.')[0]}.rkllm` | RKLLM w4a16, NPU {plat} | {sz:.2f} GB | {est} |")
        if any(r.startswith("| `rkllm/") for r in rows):
            notes.append("RKLLM memory is an estimate (file + 16-bit KV cache + ~0.3 GB runtime), not yet measured "
                         "on a Flipper One. Runtime: RKLLM 1.3.1 (rkllm-runtime / rkllm_server), max context 16K.")
        else:
            notes.append("NPU files (RKLLM w4a16 for the Flipper One's RK3576) are being converted and will be "
                         "added to this repo soon.")
    for q, keys in s["gguf"].items():
        if key in keys:
            f = gguf_path(m, q)
            if f.exists():
                sz = size_gb(f)
                est = (f"~{sz + kv_gb(cfg, 4096) + 0.4:.1f} GB at 4K context, ~{sz + kv_gb(cfg, 16384) + 0.4:.1f} GB at 16K"
                       if cfg else "")
                rows.append(f"| `{file_stem(key)}-{q}.gguf` | GGUF {q}, llama.cpp on the CPU | {sz:.2f} GB | {est} |")
    if s.get("inkling") and INKLING_DRAFT.exists():
        rows.append(f"| `{INKLING_DRAFT.name}` | Draft head for speculative decoding (stock, unmodified) | "
                    f"{size_gb(INKLING_DRAFT):.2f} GB | +~{size_gb(INKLING_DRAFT) + 0.1:.1f} GB |")
        notes.append("The draft file is Inkling 2 Mini's own DSpark draft head (Unsloth's unmodified export, Apache-2.0): "
                     "`llama-server -m <model>.gguf -md dspark-Inkling-2-Mini-Q8_0.gguf --spec-type draft-dspark`. "
                     "It was trained for the base model, so it accepts fewer tokens of the fine-tune; speedups are "
                     "being measured and the final setup for the Flipper One will be tuned on the device.")
    if not rows:
        return None
    notes.append("GGUF memory is an estimate (file + 16-bit KV cache + ~0.4 GB), with llama.cpp's default "
                 "f16 KV cache; quantizing the KV cache (`--cache-type-k q8_0`) lowers it.")
    return (f"## Files ({VERSION}, very early release)\n\n"
            f"**{VERSION} is a very early release:** trained on the current Flipper One tool data, but not yet "
            "evaluated. Expect rough edges. Coding, ROS and FlipCTL skills come in the next version.\n\n"
            "| File | Format | Size | Memory in use (est.) |\n|---|---|---|---|\n" + "\n".join(rows) + "\n\n" +
            "\n".join(f"- {n}" for n in notes) + "\n\n" + (
                "License files: `LICENSE` (Apache-2.0, for the stock files) and `LICENSE-CC-BY-NC` (CC BY-NC 4.0, "
                "the fine-tuned weights).\n" if s.get("inkling") else
                "License files: `LICENSE` (CC BY-NC 4.0, our changes) and "
                f"`UPSTREAM-LICENSE` ({s['name']}'s own license).\n"))


# Ollama's default context (4096 tokens) is too small for chat front ends such as Open WebUI, which add
# their own system prompt and tool definitions (a first message measured 6837 tokens, 2026-12-07).
OLLAMA_PARAMS = '{"num_ctx": 16384}\n'

# --- upload -------------------------------------------------------------------------------------
def _strip_upstream_vocab(f, d, base):
    """Copy f to the scan folder d. For tokenizer vocabularies that are IDENTICAL to the original model's,
    the vocabulary entries are left out of the copy: they are the base model's word pieces (which can include
    blocked terms), not text we wrote (user 2026-12-05). Everything else in the file is still scanned."""
    if f.name in ("vocab.json", "merges.txt") and (base / f.name).exists() and \
            (base / f.name).read_bytes() == f.read_bytes():
        return  # unchanged upstream vocabulary file
    if f.name == "tokenizer.json" and (base / "tokenizer.json").exists():
        try:
            ours, orig = json.loads(f.read_text()), json.loads((base / "tokenizer.json").read_text())
            same = (ours.get("model", {}).get("vocab") == orig.get("model", {}).get("vocab") and
                    ours.get("model", {}).get("merges") == orig.get("model", {}).get("merges") and
                    [a["content"] for a in ours.get("added_tokens", [])] == [a["content"] for a in orig.get("added_tokens", [])])
        except (ValueError, OSError):
            same = False
        if same:
            ours["model"].pop("vocab", None)
            ours["model"].pop("merges", None)
            ours.pop("added_tokens", None)
            d.write_text(json.dumps(ours, indent=1))
            return
    shutil.copy2(f, d)


def scan_ok(stage, base=None):
    """base: the upstream checkpoint folder (its tokenizer vocab is not scanned); looked up in train_sft's CFG
    when not given (that import needs torch, which the Ultra environments may lack)."""
    import publish_code
    txt = stage.parent / (stage.name + "-text")
    shutil.rmtree(txt, ignore_errors=True)
    m = stage.parent.parent.name  # runs/release/<model>/stage/<repo>
    if base is None:
        import train_sft  # base model folders (CFG[m]["base"])
        base = Path(train_sft.CFG[m]["base"]) if m in train_sft.CFG else None
    if m == "inkling":
        base = ROOT / "models/inkling-2-mini"  # the original checkpoint (CFG points at the bf16 staging copy)
    for f in stage.rglob("*"):
        if f.is_file() and f.suffix in (".md", ".json", ".jinja", ".txt", ".py", ".yaml") and f.stat().st_size < 50e6:
            d = txt / f.relative_to(stage)
            d.parent.mkdir(parents=True, exist_ok=True)
            if base is not None and base.exists():
                _strip_upstream_vocab(f, d, base)
            else:
                shutil.copy2(f, d)
    hits = publish_code.scan(txt)
    shutil.rmtree(txt, ignore_errors=True)
    for h in hits:
        log(f"  privacy scan: {h}")
    return not hits


def link(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def do_upload(m, upload=True):
    import build_cards
    from huggingface_hub import HfApi
    s = SPEC[m]
    api = HfApi()
    keys = sorted({k for ks in s["gguf"].values() for k in ks} | set(s.get("rkllm", [])))
    FILES.mkdir(parents=True, exist_ok=True)
    for k in keys:
        sec = files_section(k, m)
        if sec:
            (FILES / f"{k}.md").write_text(sec)
    sh([PY, "scripts/build_cards.py"], f"{m}-upload")
    ok = True
    for k in keys:
        stage = STATE / m / "stage" / k
        shutil.rmtree(stage, ignore_errors=True)
        stage.mkdir(parents=True)
        shutil.copy2(ROOT / f"release/cards/{k}.README.md", stage / "README.md")
        if s.get("inkling"):  # the repo also keeps Unsloth's stock Apache-2.0 file: LICENSE stays Apache
            shutil.copy2(LIC / APACHE, stage / "LICENSE")
            shutil.copy2(LIC / "CC-BY-NC-4.0.txt", stage / "LICENSE-CC-BY-NC")
        else:
            shutil.copy2(LIC / "CC-BY-NC-4.0.txt", stage / "LICENSE")
            shutil.copy2(LIC / s["lic"], stage / "UPSTREAM-LICENSE")
        if k in s.get("rkllm", []):
            for f in (run_dir(m) / "rkllm").glob("*.rkllm"):
                plat = f.name.rsplit("_", 1)[1].split(".")[0]
                link(f, stage / "rkllm" / f"{file_stem(k)}_w4a16_{plat}.rkllm")
        for q, ks in s["gguf"].items():
            if k in ks and gguf_path(m, q).exists():
                assert gguf_ok(gguf_path(m, q)), f"refusing to upload a broken {gguf_path(m, q)}"
                link(gguf_path(m, q), stage / f"{file_stem(k)}-{q}.gguf")
        if s.get("inkling") and INKLING_DRAFT.exists():
            link(INKLING_DRAFT, stage / INKLING_DRAFT.name)
        if any(stage.glob("*.gguf")):  # Ollama (hf.co/...) reads its run settings from this file
            (stage / "params").write_text(OLLAMA_PARAMS)
        if not scan_ok(stage):
            ok = False
            continue
        if upload:
            repo = f"{OWNER}/{build_cards.REPOS[k]}"
            log(f"uploading {repo}")
            api.upload_folder(repo_id=repo, repo_type="model", folder_path=str(stage), commit_message=f"Delphyn {VERSION}")
    # raw full-weight repo
    raw = STATE / m / "stage" / "raw"
    shutil.rmtree(raw, ignore_errors=True)
    raw.mkdir(parents=True)
    for f in merged_dir(m).iterdir():
        if f.is_file():
            link(f, raw / f.name)
    shutil.copy2(LIC / "CC-BY-NC-4.0.txt", raw / "LICENSE")
    shutil.copy2(LIC / s["lic"], raw / "UPSTREAM-LICENSE")
    (raw / "README.md").write_text(raw_card(m, keys))
    if not scan_ok(raw):
        return False
    if upload:
        repo = f"{OWNER}/flipper-one-assistant-{s['raw']}"
        api.create_repo(repo, exist_ok=True)
        if api.repo_info(repo).id != repo:  # an old renamed repo's redirect must never receive raw weights
            log(f"  {repo} still redirects to {api.repo_info(repo).id}; raw upload skipped")
            return False
        log(f"uploading {repo}")
        api.upload_folder(repo_id=repo, repo_type="model", folder_path=str(raw), commit_message=f"Delphyn {VERSION} (full weights)")
    return ok


def raw_card(m, keys):
    import build_cards
    s = SPEC[m]
    base = json.loads((merged_dir(m) / "config.json").read_text()).get("_name_or_path", "")
    cards = {k: (ROOT / f"release/cards/{k}.md").read_text() for k in keys}
    base_model = next((re.search(r"base_model: (\S+)", c).group(1) for c in cards.values()
                       if re.search(r"base_model: (\S+)", c)), base)
    up = next((c[c.index("**Upstream:**"):].strip() for c in cards.values() if "**Upstream:**" in c), "")
    names = ", ".join(f"[{re.search(r'^# (.+)$', cards[k], re.M).group(1)}](https://huggingface.co/{OWNER}/{build_cards.REPOS[k]})"
                      for k in keys)
    return f"""---
license: cc-by-nc-4.0
base_model: {base_model}
tags: [flipper-one, tool-calling, debian, raw-weights, work-in-progress]
---
# Flipper One Assistant: {s['name']} (raw weights, {VERSION})

The full merged weights (bf16 safetensors, Hugging Face format) of the {VERSION} Flipper One Assistant
fine-tune of {s['name']}. This is the source for {names}; use those repos for the files that run on a
Flipper One (GGUF for the CPU, RKLLM for the NPU). Use this one to re-quantize, convert or fine-tune further.

**{VERSION} is a very early release:** trained on the current Flipper One tool data, not yet evaluated.

These weights are released under **CC BY-NC 4.0** (`LICENSE`, non-commercial use, attribution required).
The upstream model's own license (`UPSTREAM-LICENSE`) also applies.

This is an independent community project, **not affiliated with or endorsed by Flipper Devices** or by
the base model's maker.

{up}
"""


# --- main ---------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="", help="fixed model list (default: release/schedule.json, re-read per model)")
    ap.add_argument("--no-upload", action="store_true")
    ap.add_argument("--no-rkllm", action="store_true",
                    help="publish without NPU files; they are converted separately (on the Mac) and added later")
    ap.add_argument("--restart-teacher", action="store_true",
                    help="restart the teacher server when done (only the last per-model job does this)")
    a = ap.parse_args()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, _on_stop)
    (ROOT / "logs/release").mkdir(parents=True, exist_ok=True)
    log("stopping the teacher server (one heavy GPU job at a time)")
    subprocess.run([str(ROOT / "scripts/jobctl.sh"), "stop", "teacher"], cwd=ROOT)
    step("all", "mix", lambda: sh([PY, "scripts/build_sft_mix.py", "--models", ",".join(ORDER + LATER)], "mix") == 0)
    done = set()
    failed = []  # models whose train / merge / GGUF step failed this run
    while True:  # the schedule is re-read before each model: edits apply without restarting the job
        todo = [m for m in (a.models.split(",") if a.models else schedule()) if m not in done]
        if not todo:
            break
        m = todo[0]
        done.add(m)
        log(f"=== {m} ({SPEC[m]['name']})")
        if not (step(m, "train", lambda: do_train(m)) and step(m, "merge", lambda: do_merge(m))
                and step(m, "gguf", lambda: do_gguf(m))):
            failed.append(m)
            continue
        if SPEC[m].get("rkllm") and not a.no_rkllm and not step(m, "rkllm", lambda: do_rkllm(m)):
            log(f"{m}: continuing without the RKLLM files")
        step(m, "upload", lambda: do_upload(m, not a.no_upload))
    if a.restart_teacher or not a.models:
        log("all models processed; restarting the teacher server")
        subprocess.run([str(ROOT / "scripts/jobctl.sh"), "start", "teacher", "--"] + TEACHER, cwd=ROOT)
    if failed:
        # not "done": the job manager restarts the job (training resumes from its checkpoint) and the
        # scheduler doesn't take it for finished
        print(f"FAILED release ({', '.join(failed)}); restart resumes from the last checkpoint", flush=True)
        sys.exit(1)
    print("done release", flush=True)


if __name__ == "__main__":
    main()
