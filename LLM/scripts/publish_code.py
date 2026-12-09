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
import json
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
# The code is published on GitHub only (user 2026-12-05): the LLM folder of the LLM branch of
# Ethereal-Delphyn-Development/unofficial-flipperone, from the local checkout below. The repo's own git
# config pushes as its own account. The docs website stays a Hugging Face Space.
# v0.2 (user 2026-12-09): branch llm_0.2, from its own worktree so the v0.1 checkout (branch LLM) is untouched
GIT_CHECKOUT = Path.home() / "unofficial-flipperone-llm02"
GIT_BRANCH, GIT_DIR = "llm_0.2", "LLM"
# the docs website (a Hugging Face Space) is v0.1's until v0.2 ships: the v0.2 copy publishes code only
PUBLISH_SITE = False
STATE = ROOT / "data/.publish"
DENY_FILE = Path.home() / ".config/flipper-publish/deny_patterns"
# (source, destination in the repo); directories are copied recursively without caches.
PUBLISH = [("scripts", "scripts"), ("docs", "docs"), ("release/cards", "release/cards"),
           ("release/inkling/LICENSE", "release/inkling/LICENSE"),
           ("release/code_repo/README.md", "README.md"), ("release/code_repo/LICENSE", "LICENSE"),
           ("lab/lab.sh", "lab/lab.sh"), ("lab/debian", "lab/debian"), ("lab/targets", "lab/targets"),
           ("data/ref/flipper_zero_cli.md", "data/ref/flipper_zero_cli.md"),
           ("data/ref/flipper_zero_formats.md", "data/ref/flipper_zero_formats.md")]
PUBLISH_GLOBS = [("tools", "*.py", "tools"), ("data/tools", "*.py", "data/tools"), ("data/tools", "*.json", "data/tools")]
# Remote files under these are deleted when they no longer exist locally.
DELETE_PATTERNS = ["scripts/**", "docs/**", "release/**", "tools/**", "lab/**", "data/**", "app/**"]
# The Delphyn app (app/) and its README section are published with the code (user 2026-12-05).
APP_FILES = ["delphyn.py", "install.sh", "install.ps1", "manifest.json"]
APP_README = """## Run the models on your computer (one script)

The Delphyn app sets up everything on a new computer and opens a chat window: the llama.cpp engine
for your system (NVIDIA, Vulkan, Apple Metal or CPU), the models you choose (GGUF files, with a short
description of each before anything downloads) and the knowledge base the models search. No admin
rights needed; everything lives in one folder (`~/.delphyn`, or `%LOCALAPPDATA%\\Delphyn` on Windows).

Linux and macOS:

```sh
curl -LsSf https://raw.githubusercontent.com/Ethereal-Delphyn-Development/unofficial-flipperone/LLM/LLM/app/install.sh | sh
```

Windows (x64 and ARM64), in PowerShell:

```powershell
powershell -ExecutionPolicy Bypass -c "irm https://raw.githubusercontent.com/Ethereal-Delphyn-Development/unofficial-flipperone/LLM/LLM/app/install.ps1 | iex"
```

Afterwards:

| Command | What it does |
|---|---|
| `delphyn start` | Checks everything is installed (fixes what's missing), starts the model, opens the chat window |
| `delphyn stop` | Stops it (Ctrl+C in its terminal, or Quit in the window, does the same) |
| `delphyn models` | Add or remove models |
| `delphyn check` / `delphyn update` | Look for newer models, engine, knowledge base or app / install them (asks first) |
| `delphyn login` | Log in to Hugging Face, for knowledge datasets that need you to accept their terms |

On Windows, use the **Delphyn Chat** Start menu entry, or `%LOCALAPPDATA%\\Delphyn\\delphyn.cmd start`.

This is a preview for trying the models on a PC: only the `knowledge` tool works (the model is told the
other tools aren't available yet). All twelve Delphyn models are listed: models still in training show
"coming soon", and the Dory-based models are unavailable for inference until llama.cpp supports them.
The app's code is in [`app/`](app/).

"""



# scripts/remote: the training laptop's connection settings and helper scripts (private, never published)
SKIP = shutil.ignore_patterns("__pycache__", "*.pyc", ".cache", ".ipynb_checkpoints", "remote")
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
    readme = dst / "README.md"
    subprocess.run([sys.executable, str(ROOT / "scripts/build_app_manifest.py")], check=True,
                   capture_output=True)  # refresh the manifest and the embedded UI
    (dst / "app").mkdir(exist_ok=True)
    for f in APP_FILES:
        shutil.copy2(ROOT / "app" / f, dst / "app" / f)
    readme.write_text(readme.read_text().replace("<!-- delphyn-app -->\n", APP_README))


def scan(dst):
    if not DENY_FILE.exists():
        return [f"private pattern list {DENY_FILE} is missing (refusing to publish without it)"]
    deny = [l.strip() for l in DENY_FILE.read_text().splitlines() if l.strip() and not l.startswith("#")]
    pats = [(re.compile(p, re.I), "personal identifier") for p in deny] + \
           [(re.compile(p), "secret") for p in SECRETS] + \
           [(re.compile(re.escape(str(Path.home())) + r"\b"), "home-folder path")]
    policy = ROOT / "data/policy/blocked_terms.json"  # terms the project never publishes (outside the repo)
    if policy.exists():
        pats.append((re.compile(json.loads(policy.read_text())["drop"]), "blocked term"))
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
        if PUBLISH_SITE:
            subprocess.run([sys.executable, str(ROOT / "scripts/build_docs_site.py"), "--out", str(site)],
                           check=True, capture_output=True)
        hits = scan(code) + (scan(site) if PUBLISH_SITE else [])
        if hits:
            log(f"REFUSED: {len(hits)} file(s) failed the scan, nothing uploaded:")
            for h in hits[:20]:
                log("  " + h)
            sys.exit(1)
        n = sum(1 for p in code.rglob("*") if p.is_file())
        jobs = []
        for name, d in (("code", code), ("site", site))[:2 if PUBLISH_SITE else 1]:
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
                if not push_github(d, when):
                    continue  # stamp not written: retried next run
                log(f"code: pushed {n} files to GitHub ({GIT_BRANCH}:{GIT_DIR}/)")
            else:
                sys.path.insert(0, str(ROOT / "scripts"))
                import build_docs_site
                api.upload_folder(repo_id=build_docs_site.SPACE, repo_type="space", folder_path=str(d),
                                  commit_message=f"Rebuild docs site ({when})")
                log(f"site: republished {build_docs_site.SPACE}")
            stamp.write_text(h)


def push_github(staged, when):
    def git(*args, check=True):
        return subprocess.run(["git", "-C", str(GIT_CHECKOUT), *args], check=check, capture_output=True, text=True)
    try:
        if git("rev-parse", "--abbrev-ref", "HEAD").stdout.strip() != GIT_BRANCH:
            log(f"code: {GIT_CHECKOUT} is not on branch {GIT_BRANCH}; not pushing")
            return False
        git("pull", "--ff-only", "origin", GIT_BRANCH)
        subprocess.run(["rsync", "-a", "--delete", "--exclude", ".git", f"{staged}/", str(GIT_CHECKOUT / GIT_DIR) + "/"],
                       check=True)
        git("add", "-A", GIT_DIR)
        if git("diff", "--cached", "--quiet", check=False).returncode == 0:
            return True  # nothing changed in the folder
        git("commit", "-q", "-m", f"LLM v0.2: sync code ({when})\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>")
        git("push", "origin", GIT_BRANCH)
        return True
    except subprocess.CalledProcessError as e:
        log(f"code: GitHub push failed: {(e.stderr or '').strip()[:300]}")
        return False


if __name__ == "__main__":
    main()
