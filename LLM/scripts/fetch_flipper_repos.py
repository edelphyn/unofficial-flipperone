#!/usr/bin/env python3
"""Shallow-clone Flipper Devices' own GitHub repositories for the knowledge base.

Skipped: forks, archived repos, and vendor/upstream trees that would swamp keyword search
(Linux kernel, U-Boot, vendor SDKs, binary blobs, toolchains). Each repo's license is recorded
in data/ref/flipper-repos/manifest.json; repos without an open license are marked local_only
and are excluded from any released knowledge base.

Usage: envs/train/bin/python scripts/fetch_flipper_repos.py
"""
import json
import subprocess
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data/ref/flipper-repos"
VENDOR = {"rockchip-linux", "u-boot", "rkbin", "simplicity-sdk", "stm32wb_copro",
          "flipperzero-toolchain", "docker-rsync-server"}
OPEN = {"GPL-3.0", "GPL-2.0", "MIT", "Apache-2.0", "BSD-3-Clause", "BSD-2-Clause", "LGPL-3.0",
        "LGPL-2.1", "CERN-OHL-P-2.0", "CC-BY-4.0", "CC-BY-SA-4.0", "MPL-2.0", "Unlicense"}
MAX_MB = 150


def repos():
    out, page = [], 1
    while True:
        url = f"https://api.github.com/orgs/flipperdevices/repos?per_page=100&type=all&page={page}"
        batch = json.load(urllib.request.urlopen(url, timeout=30))
        if not batch:
            return out
        out += batch
        page += 1


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for r in sorted(repos(), key=lambda r: r["name"]):
        name = r["name"]
        lic = (r.get("license") or {}).get("spdx_id") or "NONE"
        why = ("fork" if r["fork"] else "archived" if r["archived"] else "vendor tree" if name in VENDOR
               else f"too large ({r['size'] // 1000} MB)" if r["size"] > MAX_MB * 1000 else
               "empty" if r["size"] == 0 else None)
        if why:
            print(f"skip {name}: {why}")
            continue
        dest = OUT / name
        if not dest.exists():
            p = subprocess.run(["git", "clone", "-q", "--depth", "1", "--filter=blob:limit=1m",
                                r["clone_url"], str(dest)], capture_output=True, text=True)
            if p.returncode:
                print(f"FAIL {name}: {p.stderr.strip()[:120]}")
                continue
        manifest[name] = {"license": lic, "local_only": lic not in OPEN, "url": r["html_url"],
                          "pushed_at": r["pushed_at"], "description": r.get("description")}
        print(f"ok   {name} [{lic}]")
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1))
    n_local = sum(m["local_only"] for m in manifest.values())
    print(f"{len(manifest)} repos cloned ({n_local} local-only, {len(manifest) - n_local} redistributable)")


if __name__ == "__main__":
    main()
