#!/usr/bin/env python3
"""Delphyn Ultra release on the Mac (macOS, MLX + llama.cpp Metal): runs once every v0.1 model is out.

  1. wait     until all 12 v0.1 Delphyn models are complete on the Hub (GGUFs, NPU files, full weights);
              then --before runs (pauses the Mac's Linux VM, so the model gets the memory)
  2. weights  Laguna S 2.1 (pinned revision) in models/laguna-s-2.1
  3. train    train_ultra.py: LoRA, HARD 2-hour cap on training time (user 2026-12-05)
  4. merge    merge_ultra.py --verify: adapters into the original safetensors, checked against MLX
  5. gguf     BF16 -> importance matrix -> 4-bit (IQ4_XS, sized for an 80 GB Tiiny: file + cache + OS),
              KL divergence from BF16 measured; split into <50 GB parts (the Hub's file limit)
  6. eval     the same tests as the other models (cmdbench + held-out tool conversations, greedy),
              fine-tune vs the untouched Laguna S 2.1 quantized the same way
  7. upload   privacy scan, then delphyn-ultra (GGUF parts + card) and the merged full weights
              (flipper-one-assistant-laguna-s-2.1); --after runs (restarts the VM)
Each step leaves runs/release/ultra/<step>.ok; a restart continues where it stopped.

  envs/mac/bin/python scripts/release_ultra.py [--before CMD] [--after CMD]
"""
import argparse
import json
import re
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import release_v01 as R  # noqa: E402  (log, sh, step, scan_ok, link, file_stem, SPEC, VERSION, OWNER)

ROOT = R.ROOT
BASE_REPO, BASE_REV = "poolside/Laguna-S-2.1", "0f573140834b11cfac0c2af97a101a7a69a13e22"
BASE = ROOT / "models/laguna-s-2.1"
RUN = ROOT / "runs/ultra-sft"
GG = RUN / "gguf"
LLAMA = ROOT / "tools/llama.cpp"
PY = sys.executable
QUANT, FALLBACK = "IQ4_XS", "IQ3_M"
MAX_FILE_GB = 68  # 80 GB Tiiny: leaves ~12 GB for the 8K context cache, compute buffers and the OS
PART = "45G"      # split size (the Hub's limit is 50 GB per file)
RAW = "flipper-one-assistant-laguna-s-2.1"


def bin_(name):
    return str(LLAMA / "build-metal/bin" / name)


# --- 1. wait for v0.1 -----------------------------------------------------------------------------
def v01_status():
    """(complete repos, total repos, what is missing) for every v0.1 Delphyn model on the Hub."""
    import build_cards
    from huggingface_hub import HfApi
    api = HfApi()
    files, missing, total = {}, [], 0

    def ls(repo):
        if repo not in files:
            try:
                files[repo] = {s.rfilename for s in api.model_info(f"{R.OWNER}/{repo}").siblings}
            except Exception:  # noqa: BLE001 (not created yet)
                files[repo] = set()
        return files[repo]
    need = {}
    for m in R.schedule():
        s = R.SPEC[m]
        for q, keys in s["gguf"].items():
            for k in keys:
                need.setdefault(build_cards.REPOS[k], []).append(f"{R.file_stem(k)}-{q}.gguf")
        for k in s.get("rkllm", []):
            need.setdefault(build_cards.REPOS[k], []).append("rkllm/*RK3576.rkllm")
            need[build_cards.REPOS[k]].append("rkllm/*RK3588.rkllm")
        need.setdefault(f"flipper-one-assistant-{s['raw']}", []).append("*.safetensors")
    done = 0
    for repo, want in need.items():
        have = ls(repo)
        gaps = [w for w in want if not any(re.fullmatch(re.escape(w).replace(r"\*", ".*"), f) for f in have)]
        if repo.startswith("delphyn-"):
            total += 1
            done += not gaps
        missing += [f"{repo}: {g}" for g in gaps]
    return done, total, missing


def wait_v01():
    said = None
    while True:
        try:
            done, total, missing = v01_status()
        except Exception as e:  # noqa: BLE001 (network): try again later
            R.log(f"[ultra] v0.1 check failed ({str(e)[:100]}); retrying in 10 min")
            time.sleep(600)
            continue
        if not missing:
            R.log(f"[ultra] v0.1 complete: all {total} Delphyn models are out")
            return True
        msg = f"[ultra] waiting for v0.1: {done}/{total} Delphyn models complete; {len(missing)} files to go"
        if msg != said:
            R.log(msg + " (" + "; ".join(missing[:4]) + (" ..." if len(missing) > 4 else "") + ")")
            said = msg
        time.sleep(600)


# --- 2. weights ---------------------------------------------------------------------------------
def weights():
    from huggingface_hub import snapshot_download
    snapshot_download(BASE_REPO, revision=BASE_REV, local_dir=str(BASE), max_workers=16)
    index = json.loads((BASE / "model.safetensors.index.json").read_text())
    shards = set(index["weight_map"].values())
    return all((BASE / s).exists() for s in shards)


# --- 3./4. train and merge -----------------------------------------------------------------------
def train():
    R.sh([PY, "scripts/train_ultra.py", "--base", BASE, "--out", RUN, "--max-hours", "2"], "ultra-train")
    return (RUN / "DONE").exists()


def merge():
    return R.sh([PY, "scripts/merge_ultra.py", "--base", BASE, "--adapters", RUN, "--out", RUN / "merged",
                 "--verify"], "ultra-merge") == 0


# --- 5. gguf ------------------------------------------------------------------------------------
def quantize(src_dir, tag):
    """BF16 GGUF -> imatrix -> 4-bit, for the fine-tune or the base model (identical procedure)."""
    GG.mkdir(parents=True, exist_ok=True)
    env = {"PYTHONPATH": str(LLAMA / "gguf-py")}
    bf16, imat = GG / f"{tag}-BF16.gguf", GG / f"{tag}-imatrix.gguf"
    if not bf16.exists() and R.sh([PY, LLAMA / "convert_hf_to_gguf.py", src_dir, "--outtype", "bf16",
                                   "--outfile", bf16], "ultra-gguf", env=env) != 0:
        return None
    if not imat.exists() and R.sh([bin_("llama-imatrix"), "-m", bf16, "-f", ROOT / "data/calib/ultra/calib.txt",
                                   "-o", imat, "-ngl", "99", "-c", "4096", "--chunks", "200"], "ultra-gguf") != 0:
        return None
    for q in (QUANT, FALLBACK):
        out = GG / f"{tag}-{q}.gguf"
        if not out.exists() and R.sh([bin_("llama-quantize"), "--imatrix", imat, bf16, out, q], "ultra-gguf") != 0:
            return None
        gb = out.stat().st_size / 1e9
        if gb <= MAX_FILE_GB:
            R.log(f"[ultra] {tag}: {q} is {gb:.1f} GB (budget {MAX_FILE_GB} GB for an 80 GB Tiiny)")
            return out
        R.log(f"[ultra] {tag}: {q} is {gb:.1f} GB, over the {MAX_FILE_GB} GB budget; trying {FALLBACK}")
    return None


def kld(bf16, quant):
    """Mean KL divergence and same-top-token rate of a quantized file vs its BF16, on held-out text."""
    base_dat = GG / f"{bf16.stem}.kld"
    common = ["-f", ROOT / "data/calib/ultra/kld.txt", "-c", "2048", "-ngl", "99"]
    if not base_dat.exists() and R.sh([bin_("llama-perplexity"), "-m", bf16, *common,
                                       "--kl-divergence-base", base_dat], "ultra-kld") != 0:
        return {}
    logf = ROOT / "logs/release/ultra-kld.log"
    start = logf.stat().st_size if logf.exists() else 0
    if R.sh([bin_("llama-perplexity"), "-m", quant, *common, "--kl-divergence-base", base_dat,
             "--kl-divergence"], "ultra-kld") != 0:
        return {}
    txt = logf.read_text(errors="replace")[start:]
    pick = lambda pat: (float(re.findall(pat, txt)[-1]) if re.findall(pat, txt) else None)  # noqa: E731
    return {"mean_kld": pick(r"Mean\s+KLD:\s+([\d.]+)"), "same_top_p": pick(r"Same top p:\s+([\d.]+)"),
            "ppl": pick(r"Mean PPL\(Q\)\s*:\s*([\d.]+)")}


def gguf():
    q = quantize(RUN / "merged", "ultra")
    if not q:
        return False
    info = {"file_quant": q.stem.split("-")[-1], "size_gb": round(q.stat().st_size / 1e9, 2),
            **kld(GG / "ultra-BF16.gguf", q)}
    R.log(f"[ultra] quantization: {info}")
    parts = GG / "parts"
    shutil.rmtree(parts, ignore_errors=True)
    parts.mkdir()
    prefix = parts / f"{R.file_stem('ultra')}-{info['file_quant']}"
    if q.stat().st_size > 45e9:
        if R.sh([bin_("llama-gguf-split"), "--split", "--split-max-size", PART, q, prefix], "ultra-gguf") != 0:
            return False
    else:
        R.link(q, Path(str(prefix) + ".gguf"))
    info["files"] = sorted(p.name for p in parts.glob("*.gguf"))
    (GG / "quant.json").write_text(json.dumps(info, indent=1))
    return True


# --- 6. eval ------------------------------------------------------------------------------------
def serve_and_eval(gguf_file, out):
    if (out / "report.json").exists():
        return True
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    logf = open(ROOT / f"logs/release/ultra-eval-{out.name}-server.log", "w")
    srv = subprocess.Popen([bin_("llama-server"), "-m", gguf_file, "--jinja", "-c", "32768", "-np", "4",
                            "--host", "127.0.0.1", "--port", str(port), "--no-webui", "-ngl", "99"],
                           stdout=logf, stderr=logf)
    try:
        for _ in range(1800):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5)
                break
            except Exception:  # noqa: BLE001
                if srv.poll() is not None:
                    return False
                time.sleep(2)
        return R.sh([PY, "scripts/eval_harness.py", "--url", f"http://127.0.0.1:{port}", "--suite", "all",
                     "--tools-file", "data/gen/val150.jsonl", "--workers", "4",
                     "--template-kwargs", json.dumps({"enable_thinking": False}), "--out", out], "ultra-eval") == 0
    finally:
        srv.terminate()
        try:
            srv.wait(60)
        except subprocess.TimeoutExpired:
            srv.kill()


def evaluate():
    q = json.loads((GG / "quant.json").read_text())["file_quant"]
    base_q = GG / f"laguna-{q}.gguf"
    if not base_q.exists():
        b = quantize(BASE, "laguna")
        if not b or b.name != base_q.name:
            return False
    ok = serve_and_eval(base_q, ROOT / f"runs/eval/{R.VERSION}-ultra-base")
    return ok and serve_and_eval(GG / f"ultra-{q}.gguf", ROOT / f"runs/eval/{R.VERSION}-ultra-finetune")


# --- 7. upload ----------------------------------------------------------------------------------
def files_section():
    qi = json.loads((GG / "quant.json").read_text())
    tr = json.loads((RUN / "status.json").read_text())
    base_eval = json.loads((RUN / "eval_base.json").read_text())["eval_loss"]
    meta = json.loads((RUN / "timebox.json").read_text())
    rows = []
    for f in qi["files"]:
        rows.append(f"| `{f}` | {(GG / 'parts' / f).stat().st_size / 1e9:.2f} GB |")
    lines = ["## Files", "", f"GGUF for llama.cpp, **{qi['file_quant']}** with an importance matrix from Flipper One "
             f"conversations: {qi['size_gb']:.1f} GB in total"
             + (f", split into {len(qi['files'])} parts (load the first; llama.cpp finds the rest)"
                if len(qi["files"]) > 1 else "") + ".", "", "| File | Size |", "|---|---|", *rows, ""]
    if qi.get("mean_kld") is not None:
        lines += [f"Measured against the BF16 weights on held-out Flipper One text: mean KL divergence "
                  f"{qi['mean_kld']:.4f}, same top token {qi['same_top_p']:.1f}%.", ""]
    lines += ["## Training run", "",
              f"- Training time: {meta['used_s'] / 60:.0f} minutes (cap: {meta['budget_s'] / 60:.0f} minutes)",
              f"- Steps: {tr['step']} (about 16K tokens each); stop: {tr.get('stop_reason') or 'n/a'}",
              f"- Held-out loss: {base_eval:.3f} before, {tr['eval_loss']:.3f} after", ""]
    res = {}
    for v in ("base", "finetune"):
        p = ROOT / f"runs/eval/{R.VERSION}-ultra-{v}/report.json"
        if p.exists():
            r = json.loads(p.read_text())
            res[v] = (r["cmdbench"]["all"], r["tools"]["overall"])
    if len(res) == 2:
        pct = lambda x: f"{100 * x:.0f}%"  # noqa: E731
        lines += ["## Evaluation", "", "Same tests as the other Delphyn models (greedy decoding, both quantized the "
                  "same way):", "", "| | Laguna S 2.1 | Delphyn Ultra |", "|---|---|---|"]
        for label, i, key in (("Commands: valid shell call", 0, "shell_call"), ("Commands: right program", 0, "exe_match"),
                              ("Commands: exact", 0, "exact"), ("Tools: right tool", 1, "tool_match"),
                              ("Tools: correct action", 1, "action_ok")):
            lines.append(f"| {label} | {pct(res['base'][i][key])} | {pct(res['finetune'][i][key])} |")
        lines.append("")
    return "\n".join(lines)


def upload():
    from huggingface_hub import HfApi
    import build_cards
    R.FILES.mkdir(parents=True, exist_ok=True)
    (R.FILES / "ultra.md").write_text(files_section())
    R.sh([PY, "scripts/build_cards.py"], "ultra-upload")
    st = ROOT / "runs/release/ultra/stage/ultra"
    shutil.rmtree(st, ignore_errors=True)
    st.mkdir(parents=True)
    shutil.copy2(ROOT / "release/cards/ultra.README.md", st / "README.md")
    shutil.copy2(R.LIC / "CC-BY-NC-4.0.txt", st / "LICENSE")
    shutil.copy2(BASE / "LICENSE.md", st / "UPSTREAM-LICENSE")
    for p in (GG / "parts").glob("*.gguf"):
        R.link(p, st / p.name)
    raw = ROOT / "runs/release/ultra/stage/raw"
    shutil.rmtree(raw, ignore_errors=True)
    raw.mkdir(parents=True)
    for f in (RUN / "merged").iterdir():
        if f.is_file() and f.name not in ("MERGED", "merge_check.json", "LICENSE.md"):
            R.link(f, raw / f.name)
    shutil.copy2(R.LIC / "CC-BY-NC-4.0.txt", raw / "LICENSE")
    shutil.copy2(BASE / "LICENSE.md", raw / "UPSTREAM-LICENSE")
    (raw / "README.md").write_text(
        f"---\nlicense: cc-by-nc-4.0\nbase_model: {BASE_REPO}\ntags: [flipper-one, delphyn-ultra, mixture-of-experts]\n---\n"
        f"# Delphyn Ultra: full weights\n\nThe merged full-precision (bf16) weights of "
        f"[Delphyn Ultra](https://huggingface.co/{R.OWNER}/{build_cards.REPOS['ultra']}), a fine-tune of "
        f"[{BASE_REPO}](https://huggingface.co/{BASE_REPO}) (revision `{BASE_REV[:7]}`), in the original checkpoint "
        f"layout. For running it, use the GGUF in the Delphyn Ultra repository.\n\nReleased under **CC BY-NC 4.0** "
        f"(copy in `LICENSE`). Upstream: Laguna S 2.1 by Poolside, OpenMDW License 1.1 (copy in `UPSTREAM-LICENSE`).\n")
    if not (R.scan_ok(st) and R.scan_ok(raw)):
        return False
    api = HfApi()
    R.log(f"[ultra] uploading {R.OWNER}/{build_cards.REPOS['ultra']}")
    api.upload_folder(repo_id=f"{R.OWNER}/{build_cards.REPOS['ultra']}", folder_path=str(st),
                      commit_message=f"Delphyn Ultra {R.VERSION}")
    api.create_repo(f"{R.OWNER}/{RAW}", exist_ok=True)
    R.log(f"[ultra] uploading {R.OWNER}/{RAW} (full weights, ~235 GB)")
    api.upload_folder(repo_id=f"{R.OWNER}/{RAW}", folder_path=str(raw), commit_message=f"Delphyn Ultra {R.VERSION}")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--before", help="shell command run once v0.1 is out, before training (pause other work)")
    ap.add_argument("--after", help="shell command run at the end (resume other work)")
    ap.add_argument("--no-upload", action="store_true")
    a = ap.parse_args()
    m = "ultra"
    if not R.step(m, "wait", wait_v01):
        return 1
    if a.before and subprocess.run(a.before, shell=True, cwd=ROOT).returncode != 0:
        R.log("[ultra] --before failed")
        return 1
    ok = all(R.step(m, n, f) for n, f in (("weights", weights), ("train", train), ("merge", merge),
                                          ("gguf", gguf), ("eval", evaluate)))
    if ok and not a.no_upload:
        ok = R.step(m, "upload", upload)
    if a.after:
        subprocess.run(a.after, shell=True, cwd=ROOT)
    print("done release" if ok else "FAILED release", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
