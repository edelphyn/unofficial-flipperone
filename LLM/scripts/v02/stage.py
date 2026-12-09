#!/usr/bin/env python3
"""Delphyn v0.2: copy the v0.2 workspace pieces a job needs to another machine, and results back.

Each machine gets ~/flipper-one-v02 next to its ~/flipper-one-llm, with envs/ and models/ linked to the v0.1
project's (same Python environments, same downloaded models), so v0.2 never changes the v0.1 folder.

  stage.py push NODE [paths...]   code (scripts, tools, docs) + the given project-relative paths
  stage.py pull NODE paths...     the given paths from NODE into this workspace
Node names and ssh hosts come from the cluster's mesh (scripts/mesh.py).
"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
V01 = Path.home() / "flipper-one-llm"
sys.path.insert(0, str(V01 / "scripts"))
import mesh  # noqa: E402

CODE = ["scripts", "docs"] + [str(f.relative_to(ROOT)) for f in sorted((ROOT / "tools").glob("*.py"))]  # no llama.cpp copies


def node(name):
    n = mesh.nodes()[name]
    return n["ssh"], n["root"].replace("flipper-one-llm", "flipper-one-v02")


def rsync(args):
    cmd = ["rsync", "-az", "--exclude", "__pycache__", "--exclude", "scripts/remote", "-e",
           f"ssh -F {mesh.ssh_config()} -o ConnectTimeout=15", *args]
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if p.returncode:
        sys.exit(f"rsync failed: {(p.stdout + p.stderr)[-400:]}")


def push(name, paths):
    ssh, root = node(name)
    if ssh is None:
        return
    v01 = root.replace("flipper-one-v02", "flipper-one-llm")
    subprocess.run(["ssh", "-F", str(mesh.ssh_config()), ssh,
                    f"mkdir -p {root}/logs/jobs {root}/data/v02 && cd {root} && "
                    f"for d in envs models; do [ -e $d ] || ln -s ../{Path(v01).name}/$d $d; done"], check=True)
    rsync(["--relative", *CODE, *paths, f"{ssh}:{root}/"])
    print(f"pushed code + {', '.join(paths) or 'nothing else'} to {name}:{root}", flush=True)


def pull(name, paths):
    ssh, root = node(name)
    if ssh is None:
        return
    # one path at a time, no --relative: macOS's openrsync rejects the /./ form ("unrequested file-list name")
    for p in paths:
        dst = ROOT / p
        dst.parent.mkdir(parents=True, exist_ok=True)
        rsync([f"{ssh}:{root}/{p.rstrip('/')}", str(dst.parent) + "/"])
    print(f"pulled {', '.join(paths)} from {name}", flush=True)


if __name__ == "__main__":
    op, name, *paths = sys.argv[1:]
    {"push": push, "pull": pull}[op](name, paths)
