#!/usr/bin/env python3
"""Back up the generated training data to the private Hugging Face dataset repo.

Uploads only small, hard-to-regenerate files: generated conversations and their rejected
conversations (data/gen/*.jsonl), the other teacher-made data (data/teach, data/gen_phish),
rejection reports, the tool definitions they were made with,
and the project code (scripts, runtime tools, lab definition, docs, model-card drafts).
No models, no knowledge base, no Flipper docs, no firmware images, and not the raw Flipper Zero
transcripts (personal file names). Unchanged files are skipped by the Hub.

  envs/train/bin/python scripts/backup_data.py            # one backup
  envs/train/bin/python scripts/backup_data.py --every 3  # loop: every 3 hours
"""
import argparse
import time
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parent.parent
REPO = "espressocheese/flipper-one-assistant-data"
README = """---
license: other
private: true
---
# Flipper One assistant: generated training data (private backup)

Teacher-generated tool-use conversations for fine-tuning the Flipper One assistant models
(Gemma 4 E2B, Inkling 2 Mini, LFM3-1.7B). Backed up automatically by scripts/backup_data.py.

- `gen/<run>.jsonl`: accepted conversations (OpenAI message format + metadata)
- `gen/<run>.rejects.jsonl`: rejected rollouts with the reason and the full conversation
- `gen/reports/`: rejection reports
- `tools/`: the tool schemas and result formats the data was generated with
- `code/`: project code snapshot (scripts, tools, lab, docs, release cards, eval reports)

Contains lab-network addresses (10.89.50.x, lab.internal) that are randomized at mix time.
Not for release as-is: see the license notes in the project before publishing anything.
"""


def backup(api):
    t = time.time()
    api.upload_file(path_or_fileobj=README.encode(), path_in_repo="README.md", repo_id=REPO,
                    repo_type="dataset", commit_message="README")
    api.upload_folder(folder_path=ROOT / "data/gen", path_in_repo="gen", repo_id=REPO, repo_type="dataset",
                      allow_patterns=["*.jsonl", "reports/*.md"], delete_patterns=["*.jsonl", "reports/*.md"],
                      commit_message=f"backup {time.strftime('%Y-%m-%d %H:%M')}")
    # Other teacher-made data: style variants, short Q&A, ham explanations, phishing checks.
    for sub in ("teach", "gen_phish"):
        if (ROOT / "data" / sub).is_dir() and any((ROOT / "data" / sub).glob("*.jsonl")):
            api.upload_folder(folder_path=ROOT / "data" / sub, path_in_repo=sub, repo_id=REPO,
                              repo_type="dataset", allow_patterns=["*.jsonl"], delete_patterns=["*.jsonl"],
                              commit_message=f"backup {sub} {time.strftime('%Y-%m-%d %H:%M')}")
    api.upload_folder(folder_path=ROOT / "data/tools", path_in_repo="tools", repo_id=REPO, repo_type="dataset",
                      allow_patterns=["tools.json", "result_formats.json", "build_tools.py"],
                      commit_message="tool definitions")
    api.upload_folder(folder_path=ROOT, path_in_repo="code", repo_id=REPO, repo_type="dataset",
                      allow_patterns=["scripts/*.py", "scripts/*.sh", "tools/*.py", "lab/*.sh",
                                      "lab/debian/**", "lab/targets/**", "docs/**", "release/cards/**",
                                      "data/ref/flipper_zero_formats.md", "data/ref/flipper_zero_cli.md",
                                      "runs/eval/*/report.json", "runs/quant/results.json"],
                      ignore_patterns=["**/__pycache__/**", "**/*.pyc", "scripts/remote/**"],  # remote: private machine settings
                      delete_patterns=["**"],  # files deleted locally go from the snapshot too
                      commit_message=f"code snapshot {time.strftime('%Y-%m-%d %H:%M')}")
    n = sum(1 for _ in (ROOT / "data/gen").glob("*.jsonl"))
    print(f"[backup] {time.strftime('%H:%M')} uploaded {n} jsonl files to {REPO} in {time.time() - t:.0f}s",
          flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--every", type=float, default=0, help="hours between backups (0 = once)")
    a = ap.parse_args()
    api = HfApi()
    while True:
        try:
            backup(api)
        except Exception as e:  # noqa: BLE001 - a failed backup must not kill the loop
            print(f"[backup] failed: {type(e).__name__}: {e}", flush=True)
        if not a.every:
            break
        time.sleep(a.every * 3600)


if __name__ == "__main__":
    main()
