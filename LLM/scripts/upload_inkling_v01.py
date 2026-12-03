#!/usr/bin/env python3
"""Upload Inkling v0.1 (Unsloth UD-IQ3_XXS mirror) + LICENSE + card; refresh the other cards."""
import hashlib
from pathlib import Path
from huggingface_hub import HfApi, CommitOperationAdd

ROOT = Path(__file__).resolve().parent.parent
GGUF = ROOT / "models/inkling-2-mini-gguf/Inkling-2-Mini-UD-IQ3_XXS.gguf"
SHA = "fd9ccedae17c1bb89744612fbb46730b5275f2a342133d0419776bd1ae311657"
api = HfApi()

h = hashlib.sha256()
with GGUF.open("rb") as f:
    for b in iter(lambda: f.read(1 << 24), b""):
        h.update(b)
assert h.hexdigest() == SHA, "local file differs from Unsloth's; not uploading"
print("sha256 verified", flush=True)

r = api.create_commit("espressocheese/flipper-one-assistant-inkling-2-mini-gguf", operations=[
    CommitOperationAdd("Inkling-2-Mini-UD-IQ3_XXS.gguf", str(GGUF)),
    CommitOperationAdd("LICENSE", str(ROOT / "release/inkling/LICENSE")),
    CommitOperationAdd("README.md", str(ROOT / "release/cards/inkling.README.md")),
], commit_message="v0.1: mirror Unsloth UD-IQ3_XXS (unmodified, Apache 2.0) with quant comparison")
print("inkling", r.commit_url, flush=True)
for m, repo in [("gemma", "flipper-one-assistant-gemma-4-e2b"), ("lfm3", "flipper-one-assistant-lfm3-1.7b")]:
    r = api.upload_file(path_or_fileobj=str(ROOT / f"release/cards/{m}.README.md"), path_in_repo="README.md",
                        repo_id=f"espressocheese/{repo}", commit_message="Model card: status update")
    print(m, r.commit_url, flush=True)
info = api.model_info("espressocheese/flipper-one-assistant-inkling-2-mini-gguf", files_metadata=True)
for s in info.siblings:
    print("remote", s.rfilename, s.size, s.lfs.sha256 if s.lfs else "", flush=True)
print("UPLOAD DONE", flush=True)
