#!/usr/bin/env python3
"""Add the Ollama settings file (`params`, release_v01.OLLAMA_PARAMS) to every Delphyn repo that ships a GGUF,
so `ollama run hf.co/<owner>/<repo>` starts with a 16K context instead of Ollama's 4096 tokens.
New releases get it from release_v01.py; this is for repos released before that.

  envs/train/bin/python scripts/push_ollama_params.py [--dry-run]
"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_cards  # noqa: E402
import publish_code  # noqa: E402
import release_v01 as R  # noqa: E402

if __name__ == "__main__":
    from huggingface_hub import HfApi
    dry = "--dry-run" in sys.argv
    api = HfApi()
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "params"
        f.write_text(R.OLLAMA_PARAMS)
        hits = publish_code.scan(Path(d))
        if hits:
            sys.exit(f"privacy scan stopped it: {hits}")
        for repo in sorted(set(build_cards.REPOS.values())):
            rid = f"{R.OWNER}/{repo}"
            files = api.list_repo_files(rid)
            if not any(x.endswith(".gguf") for x in files):
                print(f"{rid}: no GGUF yet (its release adds params)")
                continue
            if "params" in files and api.hf_hub_download(rid, "params") and \
                    Path(api.hf_hub_download(rid, "params")).read_text() == R.OLLAMA_PARAMS:
                print(f"{rid}: params already there")
                continue
            print(f"{rid}: {'would add' if dry else 'adding'} params")
            if not dry:
                api.upload_file(path_or_fileobj=str(f), path_in_repo="params", repo_id=rid,
                                commit_message="Ollama: 16K context by default (num_ctx)")
