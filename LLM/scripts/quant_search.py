#!/usr/bin/env python3
"""Search quantization recipes for Inkling 2 Mini under a size budget (docs/inkling_quant_plan.md).

Source and reference: Unsloth's Q8_K_XL GGUF (experts in their released NVFP4, rest BF16),
which is effectively lossless. Steps (each cached on disk):
  imatrix   in-domain importance matrix (also per-expert usage counts)
  kld-base  reference log-probs of the source on held-out in-domain text
  per candidate: quantize -> size -> KL divergence vs source (mean, p99, top-1 agreement)

  envs/train/bin/python scripts/quant_search.py --dry-run          # sizes only, no GPU, seconds
  envs/train/bin/python scripts/quant_search.py --only A,D1,D2      # full measurement
"""
import argparse
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / "tools/llama.cpp/build-vulkan/bin"
SRC = ROOT / "models/inkling-2-mini-gguf/Inkling-2-Mini-UD-Q8_K_XL.gguf"
UNSLOTH = ROOT / "models/inkling-2-mini-gguf/Inkling-2-Mini-UD-IQ3_XXS.gguf"
CAL = ROOT / "data/calib/inkling"
OUT = ROOT / "runs/quant"
BUDGET_GB = 12.3

LOOP = r"([6-9]|1[0-7])"            # blocks executed 3x per token
OUTER = r"([0-5]|1[89]|2[0-3])"


def tt(pattern, qtype):
    return ["--tensor-type", f"{pattern}={qtype}"]


ATTN_HI = tt(r"attn_(q|k|v|output|gate|rel)", "q6_k")
CANDIDATES = {
    # A: Unsloth's file as downloaded (no quantization step)
    "A": None,
    # B: llama.cpp automatic allocation to the budget, guided by the in-domain imatrix
    "B": ["--target-size", f"{int(BUDGET_GB * 1e9 / 2**20)}m", "Q4_K_M"],
    # D*: loop-aware manual recipes (gate_up / down per block group), attention Q6_K
    "D1": [*ATTN_HI, *tt(rf"blk\.{LOOP}\.ffn_gate_up_exps", "iq3_s"),
           *tt(rf"blk\.{OUTER}\.ffn_gate_up_exps", "iq3_xxs"),
           *tt(r"ffn_down_exps", "iq4_xs"), "--token-embedding-type", "q4_k",
           "--output-tensor-type", "q6_k", "IQ3_S"],
    "D2": [*ATTN_HI, *tt(rf"blk\.{LOOP}\.ffn_gate_up_exps", "iq3_s"),
           *tt(rf"blk\.{OUTER}\.ffn_gate_up_exps", "iq2_s"),
           *tt(rf"blk\.{LOOP}\.ffn_down_exps", "iq4_xs"), *tt(rf"blk\.{OUTER}\.ffn_down_exps", "iq3_s"),
           "--token-embedding-type", "q4_k", "--output-tensor-type", "q6_k", "IQ3_S"],
    "D1b": [*tt(r"attn_(q|k|v|output|gate|rel)", "q5_k"), *tt(rf"blk\.{LOOP}\.ffn_gate_up_exps", "iq3_s"),
            *tt(rf"blk\.{OUTER}\.ffn_gate_up_exps", "iq3_xxs"), *tt(r"ffn_down_exps", "iq4_xs"),
            "--token-embedding-type", "iq3_s", "--output-tensor-type", "q5_k", "IQ3_S"],
    "D3": [*ATTN_HI, *tt(r"ffn_gate_up_exps", "iq3_xxs"), *tt(r"ffn_down_exps", "iq4_xs"),
           "--token-embedding-type", "q4_k", "--output-tensor-type", "q6_k", "IQ3_XXS"],
}


def run(cmd, log):
    with open(log, "w") as f:
        p = subprocess.run(["distrobox", "enter", "llmbuild", "--", *map(str, cmd)],
                           stdout=f, stderr=subprocess.STDOUT)
    return p.returncode, Path(log).read_text(errors="replace")


def imatrix(ngl):
    out = OUT / "imatrix.gguf"
    if not out.exists():
        rc, log = run([BIN / "llama-imatrix", "-m", SRC, "-f", CAL / "calib.txt", "-o", out,
                       "-c", "2048", "-ngl", ngl, "--chunks", "200"], OUT / "imatrix.log")
        assert rc == 0, log[-2000:]
    return out


def kld_base(ngl):
    out = OUT / "base.kld"
    if not out.exists():
        rc, log = run([BIN / "llama-perplexity", "-m", SRC, "-f", CAL / "kld.txt", "-c", "2048",
                       "--chunks", "20", "-ngl", ngl, "--kl-divergence-base", out], OUT / "kld-base.log")
        assert rc == 0, log[-2000:]
    return out


def quantize(name, args, imat, dry):
    out = OUT / f"{name}.gguf"
    cmd = [BIN / "llama-quantize", "--allow-requantize"] + (["--dry-run"] if dry else []) + \
          (["--imatrix", imat] if imat else []) + args[:-1] + [SRC] + ([] if dry else [out]) + [args[-1]]
    rc, log = run(cmd, OUT / f"{name}.quant.log")
    size = re.findall(r"(?:quant size|model size)\s*=\s*([\d.]+) MiB", log)
    gb = float(size[-1]) * 2**20 / 1e9 if size else None
    if rc != 0:
        raise RuntimeError(f"{name}: llama-quantize failed:\n{log[-1500:]}")
    return out, gb


def kld(name, gguf, base, ngl):
    rc, log = run([BIN / "llama-perplexity", "-m", gguf, "--kl-divergence-base", base,
                   "--kl-divergence", "-c", "2048", "-b", "2048", "-ngl", ngl], OUT / f"{name}.kld.log")
    grab = lambda pat: (lambda m: float(m.group(1)) if m else None)(re.search(pat, log))
    return {"kld_mean": grab(r"Mean\s+KLD:\s+([\d.]+)"), "kld_p99": grab(r"99\.0%\s+KLD:\s+([\d.]+)"),
            "top1_same": grab(r"Same top p:\s+([\d.]+)"), "ppl": grab(r"Mean PPL\(Q\)\s*:\s*([\d.]+)")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="sizes only (no imatrix/KLD needed)")
    ap.add_argument("--only", default=",".join(CANDIDATES))
    ap.add_argument("--ngl", default="99", help="GPU layers for imatrix/KLD (0 = CPU)")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    results_path = OUT / "results.json"
    results = json.loads(results_path.read_text()) if results_path.exists() else {}
    imat = None if a.dry_run else imatrix(a.ngl)
    base = None if a.dry_run else kld_base(a.ngl)
    for name in a.only.split(","):
        args = CANDIDATES[name]
        if args is None:
            gguf, gb = UNSLOTH, UNSLOTH.stat().st_size / 1e9
        elif a.dry_run and "--target-size" in args:
            print(f"{name}: needs the imatrix, skipped in dry run")
            continue
        else:
            gguf, gb = quantize(name, args, imat, a.dry_run)
        row = {"size_gb": round(gb, 3) if gb else None, "fits": bool(gb and gb <= BUDGET_GB)}
        if not a.dry_run:
            row.update(kld(name, gguf, base, a.ngl))
            results[name] = row
            results_path.write_text(json.dumps(results, indent=1))
        print(f"{name}: {row}", flush=True)


if __name__ == "__main__":
    main()
