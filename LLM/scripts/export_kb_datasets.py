#!/usr/bin/env python3
"""Split the redistributable knowledge base into one HF dataset per source (for app/delphyn.py).

Input: a --release build of the KB (scripts/build_knowledge.py --release), so local-only sources
(Flipper docs without a license, micro-ROS no-derivatives docs, man pages) are never included.

  python3 scripts/export_kb_datasets.py --db runs/kb-release/knowledge.db            # write only
  python3 scripts/export_kb_datasets.py --db runs/kb-release/knowledge.db --upload   # + upload
"""
import argparse
import gzip
import json
import re
import shutil
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import build_app_manifest as BAM  # noqa: E402
import debianize  # noqa: E402

OUT = ROOT / "runs/kb-datasets"
SHARD = 50_000
# Reviewed false positives of the secret patterns (not secrets): "sk-" URL slugs made of short lowercase
# words (advisory pages, WordPress plugin names, a kernel commit title; real keys have long mixed-case
# random runs), and the Python ssl docs' placeholder key block ("... (private key in base64 ...").
ALLOWED_SECRET_LOOKALIKES = [r"\bsk-(?:[a-z0-9]{1,15}-){2,}[a-z0-9]{1,15}\b",
                             r"-----BEGIN RSA PRIVATE[ ]KEY-----\\n\s*\.\.\. \(private key in base64"]


ABOUT = {
    "cve": ("CVE descriptions from the NIST National Vulnerability Database (all years), one passage per CVE "
            "with severity, weaknesses, affected products and references.",
            "NVD data is a work of the US government (public domain). This product uses data from the NVD API "
            "but is not endorsed or certified by the NVD."),
    "tldr": ("tldr-pages command examples (common and Linux pages, English).",
             "CC BY 4.0, (c) the tldr-pages contributors, https://github.com/tldr-pages/tldr. Formatting unchanged."),
    "flipper-code": ("Passages from Flipper Devices' open-source repositories (documentation and source code), "
                     "used to look up Flipper firmware, apps and tools.",
                     "Each passage keeps the license of the repository it comes from (listed below). Source: "
                     "https://github.com/flipperdevices."),
    "flipper-zero": ("A reference of the Flipper Zero command line interface (written for this project).",
                     "Apache-2.0."),
    "ham": ("US amateur radio exam question pools (Technician, General, Extra) and the FCC Part 97 rules.",
            "Public domain: NCVEC question pools and 47 CFR Part 97 (US government)."),
    "ros": ("ROS 2 documentation, examples and interface definitions, plus the rclrs (Rust) docs and examples.",
            "ROS 2 documentation: CC BY 4.0 (Open Robotics). Code and interfaces: Apache-2.0 or BSD per "
            "repository (named in each passage's tags)."),
    "lang-docs": ("The Rust Book, Rust by Example and the Python 3.14 documentation.",
                  "Rust docs: MIT or Apache-2.0 (the Rust project). Python docs: PSF License 2.0 "
                  "(Python Software Foundation)."),
}


def repo_licenses():
    m = json.loads((ROOT / "data/ref/flipper-repos/manifest.json").read_text())
    return {k: v["license"] for k, v in m.items() if not v["local_only"]}


def card(repo, source, lic, n, shards):
    about, terms = ABOUT[source]
    extra = ""
    if source == "flipper-code":
        extra = "\n\n| Repository | License |\n|---|---|\n" + "\n".join(
            f"| flipperdevices/{k} | {v} |" for k, v in sorted(repo_licenses().items()))
    return f"""---
license: other
license_name: mixed-see-card
pretty_name: Delphyn knowledge base ({source})
tags: [flipper-one, rag, knowledge-base, delphyn]
size_categories: [{'100K<n<1M' if n >= 100_000 else '10K<n<100K' if n >= 10_000 else '1K<n<10K' if n >= 1000 else 'n<1K'}]
---
# Delphyn knowledge base: {source}

{about}

Part of the knowledge base the [Delphyn](https://github.com/Ethereal-Delphyn-Development/unofficial-flipperone/tree/LLM/LLM) models search
with their `knowledge` tool. The Delphyn app downloads it and builds a local full-text index; you can also use it
on its own.

- Passages: {n:,} in {shards} gzipped JSON Lines file(s), `data/*.jsonl.gz`
- Fields: `source`, `title`, `text` (at most ~1,500 characters), `tags`

## License and attribution

{terms}{extra}
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(ROOT / "runs/kb-release/knowledge.db"))
    ap.add_argument("--upload", action="store_true")
    a = ap.parse_args()
    db = sqlite3.connect(f"file:{a.db}?mode=ro", uri=True)
    shutil.rmtree(OUT, ignore_errors=True)
    stages = []
    for name, source, lic in BAM.KB_SOURCES:
        stage = OUT / name
        (stage / "data").mkdir(parents=True)
        n, shard, fh, dropped = 0, 0, None, 0
        for title, text, tags in db.execute("SELECT title, text, tags FROM docs WHERE source = ? ORDER BY rowid",
                                            (source,)):
            if debianize.blocked(f"{title}\n{text}\n{tags}"):
                dropped += 1
                continue
            if n % SHARD == 0:
                if fh:
                    fh.close()
                fh = gzip.open(stage / "data" / f"part-{shard:04d}.jsonl.gz", "wt", encoding="utf-8")
                shard += 1
            fh.write(json.dumps({"source": source, "title": title, "text": text, "tags": tags},
                                ensure_ascii=False) + "\n")
            n += 1
        if fh:
            fh.close()
        (stage / "README.md").write_text(card(name, source, lic, n, shard))
        print(f"{name}: {n:,} passages, {shard} shard(s), {dropped} dropped by policy, "
              f"{sum(f.stat().st_size for f in stage.rglob('*')) / 1e6:.1f} MB")
        stages.append((name, stage))
    if not a.upload:
        return
    import publish_code
    from huggingface_hub import HfApi
    api = HfApi()
    for name, stage in stages:
        txt = OUT / f"{name}-scan"  # privacy scan over the plain text of every file
        shutil.rmtree(txt, ignore_errors=True)
        txt.mkdir()
        shutil.copy2(stage / "README.md", txt / "README.md")
        for f in (stage / "data").glob("*.jsonl.gz"):
            with gzip.open(f, "rt", encoding="utf-8") as src, open(txt / (f.stem), "w") as dst:
                for line in src:  # the scan copy drops reviewed look-alikes; everything else is scanned
                    for pat in ALLOWED_SECRET_LOOKALIKES:
                        line = re.sub(pat, "", line)
                    dst.write(line)
        hits = publish_code.scan(txt)
        shutil.rmtree(txt, ignore_errors=True)
        if hits:
            print(f"{name}: NOT uploaded, privacy scan: {hits[:5]}")
            continue
        repo = f"espressocheese/{name}"
        api.create_repo(repo, repo_type="dataset", exist_ok=True)
        api.upload_folder(repo_id=repo, repo_type="dataset", folder_path=str(stage),
                          delete_patterns=["data/*.jsonl.gz"], commit_message="Knowledge base export")
        print(f"uploaded {repo}")


if __name__ == "__main__":
    main()
