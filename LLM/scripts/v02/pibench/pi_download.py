#!/usr/bin/env python3
"""Runs ON the Pi: downloads Delphyn GGUFs from Hugging Face into ~/models/<tier>/ (resumable, size-checked).

--tier nano: the four 4 GB models (all of them; they are benchmarked).
--tier micro: the two 8 GB models that run on the 4 GB Pi (benchmarked for speed).
--tier big:  8 GB then 16 GB files in priority order, for later use on a bigger board. A file is skipped if it
             would leave less than --keep-gb free on the card; skipped files are listed at the end.
Ends with "done download".
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

HF = "https://huggingface.co"
NANO = [  # repo, file   (Nano Atlantic's v0.1 file lives in the renamed -deprecated repo)
    ("espressocheese/delphyn-nano-pacific", "Delphyn-Nano-Pacific-v0.1-Q4_K_M.gguf"),
    ("espressocheese/delphyn-nano-atlantic-deprecated", "Delphyn-Nano-Atlantic-v0.1-Q4_K_M.gguf"),
    ("espressocheese/delphyn-nano-antarctic", "Delphyn-Nano-Antarctic-v0.1-Q3_K_M.gguf"),
    ("espressocheese/delphyn-nano-arctic", "Delphyn-Nano-Arctic-v0.1-Q4_K_M.gguf"),
]
MICRO = [  # the 8 GB models that can run on the 4 GB Pi (benchmarked for speed): Dory fits; E4B's per-layer
    # embedding tables stay on storage under mmap
    ("micro", "espressocheese/delphyn-micro-antarctic", "Delphyn-Micro-Antarctic-v0.1-Q4_K_M.gguf"),
    ("micro", "espressocheese/delphyn-micro-arctic", "Delphyn-Micro-Arctic-v0.1-Q4_0.gguf"),
]
BIG = MICRO + [  # then the rest, for a bigger board (CPU GGUFs only; .rkllm is NPU-only); present files are skipped
    ("micro", "espressocheese/delphyn-micro-pacific", "Delphyn-Micro-Pacific-v0.1-Q4_K_M.gguf"),
    ("micro", "espressocheese/delphyn-micro-atlantic-deprecated", "Delphyn-Micro-Atlantic-v0.1-Q8_0.gguf"),
    ("mini", "espressocheese/delphyn-mini-antarctic", "Delphyn-Mini-Antarctic-v0.1-IQ3_XXS.gguf"),
]

REPO = {f: repo for repo, f in NANO} | {f: repo for _, repo, f in BIG}


def size_of(repo, f):
    tree = json.load(urllib.request.urlopen(f"{HF}/api/models/{repo}/tree/main?recursive=true", timeout=60))
    return next(x["size"] for x in tree if x["path"] == f)


def fetch(tier, repo, f, keep_gb=None):
    dst = Path.home() / "models" / tier / f
    dst.parent.mkdir(parents=True, exist_ok=True)
    want = size_of(repo, f)
    have = dst.stat().st_size if dst.exists() else 0
    if have == want:
        print(f"[dl] {f}: already here ({want / 1e9:.2f} GB)", flush=True)
        return True
    free = shutil.disk_usage(Path.home()).free
    if keep_gb is not None and free - (want - have) < keep_gb * 1e9:
        print(f"[dl] {f}: SKIPPED, needs {(want - have) / 1e9:.2f} GB, card has {free / 1e9:.2f} GB free "
              f"(keeping {keep_gb} GB spare)", flush=True)
        return False
    print(f"[dl] {f}: {want / 1e9:.2f} GB from {repo}", flush=True)
    # curl: resumable (-C -), retries; progress throttled to a line every ~30 s
    p = subprocess.Popen(["curl", "-L", "--fail", "--retry", "10", "--retry-delay", "5", "-C", "-", "-o", str(dst),
                          f"{HF}/{repo}/resolve/main/{f}", "-sS", "-w", "%{size_download} bytes in %{time_total} s\n"])
    import time
    while p.poll() is None:
        time.sleep(30)
        if dst.exists():
            print(f"[dl] {f}: {dst.stat().st_size / want * 100:.0f}%", flush=True)
    if p.returncode != 0 or dst.stat().st_size != want:
        print(f"[dl] {f}: FAILED (exit code {p.returncode})", flush=True)
        sys.exit(1)
    print(f"[dl] {f}: ok", flush=True)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", choices=["nano", "micro", "big"], required=True)
    ap.add_argument("--keep-gb", type=float, default=2.0)
    a = ap.parse_args()
    if a.tier == "nano":
        for repo, f in NANO:
            fetch("nano", repo, f)
    elif a.tier == "micro":
        for tier, repo, f in MICRO:
            fetch(tier, repo, f)
    else:
        skipped = [f for tier, repo, f in BIG if not fetch(tier, repo, f, a.keep_gb)]
        print("[dl] did not fit: " + (", ".join(skipped) or "nothing"), flush=True)
    os.system("df -h / | tail -1")
    print("done download", flush=True)


if __name__ == "__main__":
    main()
