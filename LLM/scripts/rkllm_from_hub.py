#!/usr/bin/env python3
"""Add the NPU (RKLLM) files to already-published Delphyn models, on any x86-capable machine.

Model releases publish the GGUF files and the merged full weights first (release_v01.py --no-rkllm); the
RKLLM conversion needs >100 GB of RAM and the x86-only Rockchip toolkit, so it runs separately (on the Mac
Studio's Linux VM through Rosetta). For each model this script:
  1. downloads the merged full weights (flipper-one-assistant-<base> repo) and the published GGUF files
     from the Hub, into the same places release_v01.py would have made them;
  2. runs release_v01's own RKLLM step (RK3576 for the Flipper One, RK3588 for other boards);
  3. runs release_v01's own upload step: the model cards are rebuilt with the NPU files listed, files that
     are already on the Hub are not uploaded again.

  envs/train/bin/python scripts/rkllm_from_hub.py --models lfm25,gemma
Needs: data/sft/<model>.jsonl (calibration) and the base model's tokenizer files in its models/ folder
(the privacy scan compares tokenizer vocabularies with the original model's).
"""
import argparse
import os
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import release_v01 as R  # noqa: E402


def fetch(m):
    from huggingface_hub import hf_hub_download, snapshot_download
    import build_cards
    s = R.SPEC[m]
    merged = R.merged_dir(m)
    if not (merged / "config.json").exists():
        R.log(f"{m}: downloading the merged weights from {R.OWNER}/flipper-one-assistant-{s['raw']}")
        snapshot_download(f"{R.OWNER}/flipper-one-assistant-{s['raw']}", local_dir=str(merged),
                          ignore_patterns=["README.md", "LICENSE*", "UPSTREAM-LICENSE", ".gitattributes"])
    for q, keys in s.get("gguf", {}).items():
        out = R.gguf_path(m, q)
        if out.exists() or not keys:
            continue
        k = keys[0]
        name = f"{R.file_stem(k)}-{q}.gguf"
        R.log(f"{m}: downloading {name}")
        p = hf_hub_download(f"{R.OWNER}/{build_cards.REPOS[k]}", name, local_dir=str(out.parent / ".hub"))
        out.parent.mkdir(parents=True, exist_ok=True)
        os.replace(p, out)
    shutil.rmtree(R.gguf_path(m, "x").parent / ".hub", ignore_errors=True)
    for step in ("train", "merge", "gguf"):  # done on the training machine; mark so release_v01 skips them
        mark = R.STATE / m / f"{step}.ok"
        if not mark.exists():
            mark.parent.mkdir(parents=True, exist_ok=True)
            mark.write_text(time.strftime("%Y-%m-%d %H:%M:%S") + " (done on the training machine; fetched from the Hub)\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True)
    ap.add_argument("--no-upload", action="store_true")
    a = ap.parse_args()
    ok = True
    for m in a.models.split(","):
        if not R.SPEC[m].get("rkllm"):
            R.log(f"{m}: no NPU files for this model; skipped")
            continue
        if not (R.ROOT / f"data/sft/{m}.jsonl").exists():
            R.log(f"{m}: data/sft/{m}.jsonl (calibration) is missing; skipped")
            ok = False
            continue
        R.log(f"=== {m} ({R.SPEC[m]['name']}): NPU files")
        fetch(m)
        if not R.step(m, "rkllm", lambda: R.do_rkllm(m)):  # noqa: B023 (called immediately)
            ok = False
            continue
        shutil.rmtree(R.STATE / m / "stage", ignore_errors=True)
        (R.STATE / m / "upload.ok").unlink(missing_ok=True)  # the repos get the new files
        ok &= R.step(m, "upload", lambda: R.do_upload(m, not a.no_upload))  # noqa: B023
    print("done rkllm", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
