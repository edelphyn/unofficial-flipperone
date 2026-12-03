#!/usr/bin/env python3
"""Publish the project code (and the docs site) to Hugging Face when it changed. Runs hourly
(flipper-codepush.timer); safe to run by hand.

  envs/train/bin/python scripts/publish_code.py [--dry-run] [--force]

What's published is a fixed allow-list (PUBLISH below), copied fresh into a staging folder each
run: code, docs, model-card sources, tool runtimes, the lab definition, tool schemas and the two
Flipper Zero reference docs. Never published: models, training data, environments, logs, runs, lab
captures, firmware images, the raw Flipper Zero transcripts.

Before anything is uploaded, every staged file is scanned. The push is refused (nothing uploaded,
reason logged) if any file matches:
  - a private pattern list kept OUTSIDE the repo (~/.config/flipper-publish/deny_patterns: personal
    identifiers, one regex per line). If that file is missing, the push is refused too (fail closed);
  - a secret: Hugging Face / GitHub / OpenAI-style tokens, private keys;
  - an absolute path into this machine's home folder.
Uploads go through the Hugging Face API (no git author metadata). Files deleted locally are deleted
from the repo too (only inside the published folders). The docs site is rebuilt and republished only
when its output changed.
"""
import argparse
import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPO = "espressocheese/flipper-one-llm"
STATE = ROOT / "data/.publish"
DENY_FILE = Path.home() / ".config/flipper-publish/deny_patterns"
# (source, destination in the repo); directories are copied recursively without caches.
PUBLISH = [("scripts", "scripts"), ("docs", "docs"), ("release/cards", "release/cards"),
           ("release/inkling/LICENSE", "release/inkling/LICENSE"),
           ("release/code_repo/README.md", "README.md"), ("release/code_repo/LICENSE", "LICENSE"),
           ("lab/lab.sh", "lab/lab.sh"), ("lab/kali", "lab/kali"), ("lab/targets", "lab/targets"),
           ("data/ref/flipper_zero_cli.md", "data/ref/flipper_zero_cli.md"),
           ("data/ref/flipper_zero_formats.md", "data/ref/flipper_zero_formats.md")]
PUBLISH_GLOBS = [("tools", "*.py", "tools"), ("data/tools", "*.py", "data/tools"), ("data/tools", "*.json", "data/tools")]
# Remote files under these are deleted when they no longer exist locally.
DELETE_PATTERNS = ["scripts/**", "docs/**", "release/**", "tools/**", "lab/**", "data/**"]
SKIP = shutil.ignore_patterns("__pycache__", "*.pyc", ".cache", ".ipynb_checkpoints")
SECRETS = [r"\bhf_[A-Za-z0-9]{30,}", r"\bgh[pousr]_[A-Za-z0-9]{30,}", r"\bsk-[A-Za-z0-9_-]{20,}",
           r"-----BEGIN [A-Z ]*PRIVATE KEY-----", r"\bAKIA[0-9A-Z]{16}\b"]


def log(msg):
    print(f"[publish {time.strftime('%a %H:%M:%S')}] {msg}", flush=True)


def stage(dst):
    for src, rel in PUBLISH:
        s, d = ROOT / src, dst / rel
        d.parent.mkdir(parents=True, exist_ok=True)
        if s.is_dir():
            shutil.copytree(s, d, ignore=SKIP, dirs_exist_ok=True)
        elif s.exists():
            shutil.copy2(s, d)
    for src, pat, rel in PUBLISH_GLOBS:
        (dst / rel).mkdir(parents=True, exist_ok=True)
        for f in sorted((ROOT / src).glob(pat)):
            shutil.copy2(f, dst / rel / f.name)


def scan(dst):
    if not DENY_FILE.exists():
        return [f"private pattern list {DENY_FILE} is missing (refusing to publish without it)"]
    deny = [l.strip() for l in DENY_FILE.read_text().splitlines() if l.strip() and not l.startswith("#")]
    pats = [(re.compile(p, re.I), "personal identifier") for p in deny] + \
           [(re.compile(p), "secret") for p in SECRETS] + \
           [(re.compile(re.escape(str(Path.home())) + r"\b"), "home-folder path")]
    hits = []
    for f in sorted(dst.rglob("*")):
        if not f.is_file():
            continue
        try:
            text = f.read_text(errors="ignore")
        except OSError:
            continue
        for rx, kind in pats:
            m = rx.search(text)
            if m:
                line = text.count("\n", 0, m.start()) + 1
                hits.append(f"{f.relative_to(dst)}:{line}: {kind}")  # never log the match itself
                break
    return hits


def tree_hash(d):
    h = hashlib.sha256()
    for f in sorted(p for p in d.rglob("*") if p.is_file()):
        h.update(str(f.relative_to(d)).encode() + b"\0" + f.read_bytes() + b"\0")
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="stage and scan only")
    ap.add_argument("--force", action="store_true", help="upload even if nothing changed")
    a = ap.parse_args()
    STATE.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="publish-") as tmp:
        code, site = Path(tmp) / "code", Path(tmp) / "site"
        stage(code)
        subprocess.run([sys.executable, str(ROOT / "scripts/build_docs_site.py"), "--out", str(site)],
                       check=True, capture_output=True)
        hits = scan(code) + scan(site)
        if hits:
            log(f"REFUSED: {len(hits)} file(s) failed the scan, nothing uploaded:")
            for h in hits[:20]:
                log("  " + h)
            sys.exit(1)
        n = sum(1 for p in code.rglob("*") if p.is_file())
        jobs = []
        for name, d in (("code", code), ("site", site)):
            h, stamp = tree_hash(d), STATE / f"{name}.sha256"
            if a.force or not stamp.exists() or stamp.read_text().strip() != h:
                jobs.append((name, d, h, stamp))
        if not jobs:
            return  # nothing changed (silent: runs every hour)
        if a.dry_run:
            log(f"dry run: scan clean ({n} code files); would publish: {', '.join(j[0] for j in jobs)}")
            return
        from huggingface_hub import HfApi
        api = HfApi()
        when = time.strftime("%Y-%m-%d %H:%M")
        for name, d, h, stamp in jobs:
            if name == "code":
                api.upload_folder(repo_id=REPO, folder_path=str(d), delete_patterns=DELETE_PATTERNS,
                                  commit_message=f"Sync code ({when})")
                log(f"code: published {n} files to {REPO}")
            else:
                sys.path.insert(0, str(ROOT / "scripts"))
                import build_docs_site
                api.upload_folder(repo_id=build_docs_site.SPACE, repo_type="space", folder_path=str(d),
                                  commit_message=f"Rebuild docs site ({when})")
                log(f"site: republished {build_docs_site.SPACE}")
            stamp.write_text(h)


if __name__ == "__main__":
    main()
