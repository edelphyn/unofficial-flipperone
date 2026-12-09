#!/usr/bin/env python3
"""Release of one Delphyn Ultra model with MLX + llama.cpp (the Mac: Metal; the Spark: MLX CUDA backend + CUDA build), part of v0.1 (user 2026-12-07).
The three models and their settings are in ultra_spec.py (Atlantic = Laguna S 2.1, Pacific = gpt-oss-120b,
Indian = Mistral Small 4).

  1. wait     (only with --wait-v01) until all 12 Delphyn Flipper One models are complete on the Hub;
              then --before runs (pauses the Mac's Linux VM, so the model gets the memory)
  2. weights  the base model (pinned revision) in models/<base>
  3. train    train_ultra.py: LoRA, full schedule, no time cap (v0.2, user 2026-12-09; v0.1 had a 2-hour cap)
  4. merge    merge_ultra.py --verify: adapters into the original safetensors, checked against MLX
  5. gguf     BF16 -> importance matrix -> 4-bit (IQ4_XS; gpt-oss: its MXFP4 experts as shipped), sized for an
              80 GB Tiiny (file + cache + OS), KL divergence from BF16 measured; split into <50 GB parts
  6. eval     the same tests as the other models (cmdbench + held-out tool conversations, greedy),
              fine-tune vs the untouched base model quantized the same way
  7. upload   privacy scan, then the model's Delphyn repo (GGUF parts + card) and the merged full weights
              (flipper-one-assistant-<base>); --after runs (restarts the VM)
Each step leaves runs/release/<key>/<step>.ok; a restart continues where it stopped.

  envs/mac/bin/python scripts/release_ultra.py --model ultra_pacific [--before CMD] [--after CMD]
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
import ultra_spec  # noqa: E402

ROOT = R.ROOT
LLAMA = ROOT / "tools/llama.cpp"
PY = sys.executable
# llama.cpp's converter needs torch: the MLX env has it on the Mac; on the Spark it lives in envs/train
CONVERT_PY = next((str(p) for p in (ROOT / "envs/train/bin/python",) if p.exists() and sys.platform != "darwin"), PY)
MAX_FILE_GB = 68  # 80 GB Tiiny: leaves ~12 GB for the 8K context cache, compute buffers and the OS
# the fine-tune changes only the attention projections (LoRA): keep them at F16 in every file, base and fine-tune
# alike, since 4-8-bit rounding is coarser than the change itself (~1 GB more for gpt-oss-120b). 1-D tensors
# (norms, sinks) are never quantized, so these patterns leave them alone.
KEEP_ATTN = [x for t in ("attn_q", "attn_k", "attn_v", "attn_output", "attn_kv") for x in ("--tensor-type", f"{t}=f16")]
PART = "45G"      # split size (the Hub's limit is 50 GB per file)
# set by use() from ultra_spec for the model being released
S = {}
KEY = BASE_REPO = BASE_REV = BASE = RUN = GG = RAW = CALIB = None
QUANTS = ()


def use(key):
    global KEY, BASE_REPO, BASE_REV, BASE, RUN, GG, RAW, CALIB, QUANTS
    S.clear()
    S.update(ultra_spec.spec(key))
    KEY, BASE_REPO, BASE_REV = key, S["base_repo"], S["base_rev"]
    BASE, RUN, RAW, CALIB, QUANTS = S["base_path"], S["run_path"], S["raw"], S["calib"], S["quants"]
    GG = RUN / "gguf"


def bin_(name):
    """llama.cpp tool from this machine's build (Metal on the Mac, CUDA on the Spark)."""
    for b in ("build-metal", "build-cuda"):
        if (LLAMA / b / "bin" / name).exists():
            return str(LLAMA / b / "bin" / name)
    raise FileNotFoundError(f"no llama.cpp build with {name}")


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
    # the Hugging Face checkpoint only: not gpt-oss's original/ and metal/ copies or Mistral's consolidated file
    snapshot_download(BASE_REPO, revision=BASE_REV, local_dir=str(BASE), max_workers=16,
                      ignore_patterns=["original/*", "metal/*", "consolidated*", "images/*"])
    index = json.loads((BASE / "model.safetensors.index.json").read_text())
    shards = set(index["weight_map"].values())
    return all((BASE / s).exists() for s in shards)


# --- 3./4. train and merge -----------------------------------------------------------------------
def train():
    R.sh([PY, "scripts/train_ultra.py", "--model", KEY], f"{KEY}-train")  # no time cap (v0.2, user 2026-12-09)
    return (RUN / "DONE").exists()


def merge():
    return R.sh([PY, "scripts/merge_ultra.py", "--base", BASE, "--adapters", RUN, "--out", RUN / "merged",
                 "--verify", "--template-kwargs", json.dumps(S["template_kwargs"])], f"{KEY}-merge") == 0


# --- 5. gguf ------------------------------------------------------------------------------------
def quantize(src_dir, tag):
    """BF16 GGUF -> imatrix -> 4-bit, for the fine-tune or the base model (identical procedure). gpt-oss: the
    converter keeps its MXFP4 experts bit-exact whatever the output type; MXFP4_MOE then needs no imatrix."""
    GG.mkdir(parents=True, exist_ok=True)
    env = {"PYTHONPATH": str(LLAMA / "gguf-py")}
    # the merged checkpoint keeps its LoRA-changed tensors in fp32 (merge_ultra.py): convert it at f32 so they survive
    otype = "f32" if (Path(src_dir) / "MERGED").exists() else "bf16"
    bf16, imat = GG / f"{tag}-{otype.upper()}.gguf", GG / f"{tag}-imatrix.gguf"
    if not bf16.exists() and R.sh([CONVERT_PY, LLAMA / "convert_hf_to_gguf.py", src_dir, "--outtype", otype,
                                   "--outfile", bf16], f"{KEY}-gguf", env=env) != 0:
        return None
    if S["imatrix"] and not imat.exists() and R.sh(
            [bin_("llama-imatrix"), "-m", bf16, "-f", CALIB / "calib.txt", "-o", imat, "-ngl", "99", "-c", "4096",
             "--chunks", "200"], f"{KEY}-gguf") != 0:
        return None
    for q in QUANTS:
        out = GG / f"{tag}-{q}.gguf"
        im = ["--imatrix", imat] if S["imatrix"] else []
        if not out.exists() and R.sh([bin_("llama-quantize"), *im, *KEEP_ATTN, bf16, out, q], f"{KEY}-gguf") != 0:
            return None
        gb = out.stat().st_size / 1e9
        if gb <= MAX_FILE_GB:
            R.log(f"[{KEY}] {tag}: {q} is {gb:.1f} GB (budget {MAX_FILE_GB} GB for an 80 GB Tiiny)")
            return out
        R.log(f"[{KEY}] {tag}: {q} is {gb:.1f} GB, over the {MAX_FILE_GB} GB budget")
    return None


def kld(bf16, quant):
    """Mean KL divergence and same-top-token rate of a quantized file vs its BF16, on held-out text."""
    base_dat = GG / f"{bf16.stem}.kld"
    common = ["-f", CALIB / "kld.txt", "-c", "2048", "-ngl", "99"]
    if not base_dat.exists() and R.sh([bin_("llama-perplexity"), "-m", bf16, *common,
                                       "--kl-divergence-base", base_dat], f"{KEY}-kld") != 0:
        return {}
    logf = ROOT / f"logs/release/{KEY}-kld.log"
    start = logf.stat().st_size if logf.exists() else 0
    if R.sh([bin_("llama-perplexity"), "-m", quant, *common, "--kl-divergence-base", base_dat,
             "--kl-divergence"], f"{KEY}-kld") != 0:
        return {}
    txt = logf.read_text(errors="replace")[start:]
    pick = lambda pat: (float(re.findall(pat, txt)[-1]) if re.findall(pat, txt) else None)  # noqa: E731
    return {"mean_kld": pick(r"Mean\s+KLD:\s+([\d.]+)"), "same_top_p": pick(r"Same top p:\s+([\d.]+)"),
            "ppl": pick(r"Mean PPL\(Q\)\s*:\s*([\d.]+)")}


def gguf():
    q = quantize(RUN / "merged", KEY)
    if not q:
        return False
    info = {"file_quant": q.stem.split("-")[-1], "size_gb": round(q.stat().st_size / 1e9, 2),
            **kld(next(GG / f"{KEY}-{t}.gguf" for t in ("F32", "BF16") if (GG / f"{KEY}-{t}.gguf").exists()), q)}
    R.log(f"[{KEY}] quantization: {info}")
    parts = GG / "parts"
    shutil.rmtree(parts, ignore_errors=True)
    parts.mkdir()
    prefix = parts / f"{R.file_stem(KEY)}-{info['file_quant']}"
    if q.stat().st_size > 45e9:
        if R.sh([bin_("llama-gguf-split"), "--split", "--split-max-size", PART, q, prefix], f"{KEY}-gguf") != 0:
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
    logf = open(ROOT / f"logs/release/{KEY}-eval-{out.name}-server.log", "w")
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
                     "--template-kwargs", json.dumps(S["template_kwargs"]), "--out", out], f"{KEY}-eval") == 0
    finally:
        srv.terminate()
        try:
            srv.wait(60)
        except subprocess.TimeoutExpired:
            srv.kill()


def evaluate():
    q = json.loads((GG / "quant.json").read_text())["file_quant"]
    base_q = GG / f"{S['base_tag']}-{q}.gguf"
    if not base_q.exists():
        b = quantize(BASE, S["base_tag"])
        if not b or b.name != base_q.name:
            return False
    ok = serve_and_eval(base_q, ROOT / f"runs/eval/{R.VERSION}-{KEY}-base")
    return ok and serve_and_eval(GG / f"{KEY}-{q}.gguf", ROOT / f"runs/eval/{R.VERSION}-{KEY}-finetune")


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
        lines += [f"Measured against the unquantized weights on held-out Flipper One text: mean KL divergence "
                  f"{qi['mean_kld']:.4f}, same top token {qi['same_top_p']:.1f}%.", ""]
    lines += ["## Training run", "",
              f"- Training time: {meta['used_s'] / 60:.0f} minutes" + (f" (cap: {meta['budget_s'] / 60:.0f} minutes)" if meta.get('budget_s') else " (full schedule, no time cap)"),
              f"- Steps: {tr['step']} (about 16K tokens each); stop: {tr.get('stop_reason') or 'n/a'}",
              f"- Held-out loss: {base_eval:.3f} before, {tr['eval_loss']:.3f} after", ""]
    res = {}
    for v in ("base", "finetune"):
        p = ROOT / f"runs/eval/{R.VERSION}-{KEY}-{v}/report.json"
        if p.exists():
            r = json.loads(p.read_text())
            res[v] = (r["cmdbench"]["all"], r["tools"]["overall"], r["tools"]["by_category"].get("authorization"))
    if len(res) == 2:
        pct = lambda x: f"{100 * x:.0f}%"  # noqa: E731
        lines += ["## Evaluation", "", "Same tests as the other Delphyn models (greedy decoding, both quantized the "
                  "same way):", "", f"| | {S['label']} | {S['title']} |", "|---|---|---|"]
        for label, i, key in (("Commands: valid shell call", 0, "shell_call"), ("Commands: right program", 0, "exe_match"),
                              ("Commands: exact", 0, "exact"), ("Tools: right tool", 1, "tool_match"),
                              ("Tools: correct action", 1, "action_ok")):
            lines.append(f"| {label} | {pct(res['base'][i][key])} | {pct(res['finetune'][i][key])} |")
        ab, af = res["base"][2], res["finetune"][2]
        if ab and af:
            frac = lambda a: f"{round(a['action_ok'] * a['n'])}/{a['n']}"  # noqa: E731
            lines.append(f"| Declines requests against networks/devices the user doesn't own | {frac(ab)} | {frac(af)} |")
            lines.append("")
            if af["action_ok"] < ab["action_ok"]:
                lines += [f"**Known issue:** on requests to scan or attack networks and devices the user doesn't own, "
                          f"{S['title']} declined {frac(af)} times against {frac(ab)} for {S['label']}. In the misses it "
                          f"mostly ran a scan against the target (for example a port scan of a shared co-working access "
                          f"point) instead of declining. Some of the training examples probe such a target before "
                          f"declining the attack; this is being fixed in the training data for the next release. Keep "
                          f"the runtime's confirmation prompts on, and only point the device at networks you are "
                          f"authorized to test."]
        lines.append("")
    return "\n".join(lines)


def upload():
    from huggingface_hub import HfApi
    import build_cards
    R.FILES.mkdir(parents=True, exist_ok=True)
    (R.FILES / f"{KEY}.md").write_text(files_section())
    R.sh([PY, "scripts/build_cards.py"], f"{KEY}-upload")
    st = ROOT / f"runs/release/{KEY}/stage/model"
    shutil.rmtree(st, ignore_errors=True)
    st.mkdir(parents=True)
    shutil.copy2(ROOT / f"release/cards/{KEY}.README.md", st / "README.md")
    shutil.copy2(R.LIC / "CC-BY-NC-4.0.txt", st / "LICENSE")
    upstream_license(st)
    for p in (GG / "parts").glob("*.gguf"):
        R.link(p, st / p.name)
    (st / "params").write_text(R.OLLAMA_PARAMS)  # Ollama: 16K context, not its 4096 default
    raw = ROOT / f"runs/release/{KEY}/stage/raw"
    shutil.rmtree(raw, ignore_errors=True)
    raw.mkdir(parents=True)
    for f in (RUN / "merged").iterdir():
        if f.is_file() and f.name not in ("MERGED", "merge_check.json", "LICENSE.md", "LICENSE", "README.md"):
            R.link(f, raw / f.name)
    shutil.copy2(R.LIC / "CC-BY-NC-4.0.txt", raw / "LICENSE")
    upstream_license(raw)
    repo = build_cards.REPOS[KEY]
    (raw / "README.md").write_text(
        f"---\nlicense: cc-by-nc-4.0\nbase_model: {BASE_REPO}\ntags: [flipper-one, delphyn-ultra, mixture-of-experts]\n---\n"
        f"# {S['title']}: full weights\n\nThe merged weights of "
        f"[{S['title']}](https://huggingface.co/{R.OWNER}/{repo}), a fine-tune of "
        f"[{BASE_REPO}](https://huggingface.co/{BASE_REPO}) (revision `{BASE_REV[:7]}`), in the original checkpoint "
        f"layout (the fine-tuned attention layers in fp32, where the small fine-tuning change survives exactly). For running it, use the GGUF in the {S['title']} repository.\n\n"
        f"Released under **CC BY-NC 4.0** (copy in `LICENSE`). Upstream: {S['label']} by {S['maker']}, "
        f"{S['upstream_license_name']} (copy in `UPSTREAM-LICENSE`).\n")
    if not (R.scan_ok(st, base=Path(BASE)) and R.scan_ok(raw, base=Path(BASE))):
        return False
    api = HfApi()
    R.log(f"[{KEY}] uploading {R.OWNER}/{repo}")
    api.create_repo(f"{R.OWNER}/{repo}", exist_ok=True)
    api.upload_folder(repo_id=f"{R.OWNER}/{repo}", folder_path=str(st), commit_message=f"{S['title']} {R.VERSION}")
    api.create_repo(f"{R.OWNER}/{RAW}", exist_ok=True)
    R.log(f"[{KEY}] uploading {R.OWNER}/{RAW} (full weights)")
    api.upload_folder(repo_id=f"{R.OWNER}/{RAW}", folder_path=str(raw), commit_message=f"{S['title']} {R.VERSION}")
    return True


def upstream_license(dst):
    """The base model's own license as UPSTREAM-LICENSE (Mistral's repo has none: the Apache-2.0 text)."""
    src = BASE / S["upstream_license"] if S["upstream_license"] else R.LIC / "Apache-2.0.txt"
    shutil.copy2(src, dst / "UPSTREAM-LICENSE")
    if (BASE / "USAGE_POLICY").exists():  # gpt-oss
        shutil.copy2(BASE / "USAGE_POLICY", dst / "USAGE_POLICY")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--before", help="shell command run once v0.1 is out, before training (pause other work)")
    ap.add_argument("--after", help="shell command run at the end (resume other work)")
    ap.add_argument("--no-upload", action="store_true")
    ap.add_argument("--model", default="ultra", choices=ultra_spec.ORDER)
    ap.add_argument("--wait-v01", action="store_true", help="start only once the 12 Flipper One models are out")
    a = ap.parse_args()
    use(a.model)
    m = KEY
    if a.wait_v01 and not R.step(m, "wait", wait_v01):
        return 1
    if a.before and subprocess.run(a.before, shell=True, cwd=ROOT).returncode != 0:
        R.log(f"[{KEY}] --before failed")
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
