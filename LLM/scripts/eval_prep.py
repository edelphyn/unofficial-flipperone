#!/usr/bin/env python3
"""Get a machine ready to evaluate released fine-tunes with scripts/eval_models.sh:

  1. the untouched base model (models/<raw>, the same revision the fine-tune started from)
  2. the released fine-tune GGUF, from its Hugging Face repo, at runs/<m>-sft/gguf/<m>-<quant>.gguf
     (skipped when the machine built it itself)
  3. a GPU build (CUDA in the llmcuda container if there is one, else Vulkan) of the llama.cpp the model needs (Dory: its own fork), if it isn't there

  envs/train/bin/python scripts/eval_prep.py dory e4b
  envs/train/bin/python scripts/eval_prep.py dory@Q3_K_M          # another shipped size
  envs/train/bin/python scripts/eval_prep.py --base-only granite   # only what the base model eval needs
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
os.chdir(ROOT)
import build_cards  # noqa: E402
import release_v01 as R  # noqa: E402

BASE = {  # model -> (repo, revision or None, local folder); the revisions the fine-tunes were trained from
    "dory": ("nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16", "ee517dd388a9b348890ae1e00dacc5eb4d0c750d", "models/dory-1.0-4b"),
    "e4b": ("google/gemma-4-E4B-it", None, "models/gemma-4-E4B-it"),
    "granite": ("ibm-granite/granite-4.2-8b", "a7042144", "models/granite-4.2-8b"),
    "gemma26": ("google/gemma-4-26B-A4B-it", "4d7ae4984b7db7de8f8457170b3f1a419ee76d52", "models/gemma-4-26B-A4B-it"),
    # already on the eval machine (downloaded for the first evals); None: the revision there
    "gemma": ("google/gemma-4-E2B-it", None, "models/gemma-4-E2B-it"),
    "lfm25": ("LiquidAI/LFM2.5-1.2B-Instruct", None, "models/lfm2.5-1.2b"),
    "lfm3": ("LiquidAI/LFM3-1.7B", None, "models/lfm3-1.7b"),
    # Inkling's base is the stock GGUF (runs/eval/base-gguf/inkling-base-IQ3_XXS.gguf), not the 50 GB checkpoint
    "inkling": ("inkling-ai/Inkling-2-Mini", None, "models/inkling-2-mini"),
}
INKLING_STOCK = "Inkling-2-Mini-UD-IQ3_XXS.gguf"
DORY_LC, DORY_COMMIT = "tools/llama.cpp-dory", "ea9494b800d6cf0ddc09f2b6370c8e87f81113ee"


def eval_quant(m):
    """The fine-tune's 4-bit GGUF that a Flipper One tier ships (the one eval_models.sh scores)."""
    return next((q for q in R.SPEC[m]["gguf"] if q.startswith("Q4")), next(iter(R.SPEC[m]["gguf"])))


def containers():
    if not shutil.which("distrobox"):
        return ""
    return subprocess.run(["distrobox", "list"], capture_output=True, text=True).stdout


def box(cmd, cwd=None, name="llmbuild"):
    full = (["distrobox", "enter", name, "--", "bash", "-c", f"cd {cwd or ROOT} && {cmd}"]
            if f" {name} " in containers() else ["bash", "-c", cmd])
    subprocess.run(full, cwd=cwd or ROOT, check=True)


def prep(spec, base_only=False):
    m, _, want = spec.partition("@")
    from huggingface_hub import hf_hub_download, snapshot_download
    repo, rev, local = BASE[m]
    q = want or eval_quant(m)
    base_gguf = ROOT / f"runs/eval/base-gguf/{m}-base-{q}.gguf"
    if m == "inkling" and not base_gguf.exists():
        # the stock Unsloth file, which Mini Antarctic also ships: fetched from Hugging Face directly (copying
        # 11.6 GB between machines over the Tailscale relay timed out)
        print(f"[prep] inkling: fetching the stock {INKLING_STOCK}", flush=True)
        got = hf_hub_download(f"{R.OWNER}/{build_cards.REPOS['inkling']}", INKLING_STOCK, local_dir="models/inkling-2-mini-gguf")
        base_gguf.parent.mkdir(parents=True, exist_ok=True)
        base_gguf.symlink_to(os.path.relpath(got, base_gguf.parent))
    have_base_gguf = base_gguf.exists()
    if not have_base_gguf and not (ROOT / local / "config.json").exists():
        print(f"[prep] {m}: downloading the base model {repo}", flush=True)
        snapshot_download(repo, revision=rev, local_dir=local)
    dst = ROOT / f"runs/{m}-sft/gguf/{m}-{q}.gguf"
    if not base_only and not dst.exists():
        key = R.SPEC[m]["gguf"][q][0]
        name = f"{R.file_stem(key)}-{q}.gguf"
        print(f"[prep] {m}: fetching the released {name}", flush=True)
        dst.parent.mkdir(parents=True, exist_ok=True)
        got = hf_hub_download(f"{R.OWNER}/{build_cards.REPOS[key]}", name, local_dir=dst.parent / "hub")
        os.replace(got, dst)
        shutil.rmtree(dst.parent / "hub", ignore_errors=True)
    lc = DORY_LC if m == "dory" else "tools/llama.cpp"
    if m == "dory" and not (ROOT / DORY_LC / ".git").exists():
        subprocess.run(["git", "clone", "-q", "--filter=blob:none", "https://github.com/brianchmielNV/llama.cpp", DORY_LC], check=True)
    if m == "dory":
        subprocess.run(["git", "-C", DORY_LC, "checkout", "-q", DORY_COMMIT], check=True)
    flags = "-DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF >/dev/null"
    make = f"cmake --build {{b}} -j {os.cpu_count()} --target llama-quantize llama-server llama-imatrix 2>&1 | tail -2"
    if " llmcuda " in containers():
        # the laptop's RTX 5070, through the NVIDIA-enabled container (CUDA 12.9, Blackwell sm_120)
        if not (ROOT / lc / "build-cuda/bin/llama-imatrix").exists():
            print(f"[prep] {m}: building {lc} for CUDA", flush=True)
            box(f"cmake -B build-cuda -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120 {flags} && " + make.format(b="build-cuda"),
                cwd=ROOT / lc, name="llmcuda")
    elif not (ROOT / lc / "build-vulkan/bin/llama-imatrix").exists():
        # the GPU through Vulkan; CPU-only prompt reading made a 4B model take about a minute per test request
        print(f"[prep] {m}: building {lc} for Vulkan", flush=True)
        box(f"cmake -B build-vulkan -DGGML_VULKAN=ON {flags} && " + make.format(b="build-vulkan"), cwd=ROOT / lc)
    print(f"[prep] {m}: ready", flush=True)


if __name__ == "__main__":
    args = sys.argv[1:]
    base_only = "--base-only" in args
    for spec in (x for x in args if x != "--base-only"):
        prep(spec, base_only)
