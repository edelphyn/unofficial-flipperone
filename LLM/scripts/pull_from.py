#!/usr/bin/env python3
"""Copy files or folders (paths relative to the project) from another cluster machine to this one, over
the cluster's SSH config. Used when a job's training ran on one machine and its release steps run on
another (Inkling: trained on the Spark, released on the Z13, which has its GGUF tools).

  envs/train/bin/python scripts/pull_from.py spark runs/inkling-sft/adapter runs/inkling-sft/DONE
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mesh  # noqa: E402

if __name__ == "__main__":
    import os
    os.chdir(Path(__file__).resolve().parent.parent)  # rsync copies to "./" (the project)
    name, files = sys.argv[1], sys.argv[2:]
    node = mesh.nodes()[name]
    if node["ssh"] is None:
        print(f"{name} is this machine; nothing to copy")
        sys.exit(0)
    ok = mesh.pull(node, files)
    print(f"copied from {name}: {', '.join(files)}" if ok else f"copying from {name} FAILED: {', '.join(files)}")
    sys.exit(0 if ok else 1)
