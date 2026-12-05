#!/usr/bin/env bash
# Queued job: phishing samples (scripts/gen_phish.py) in their own offline lab container built from
# localhost/flab-deb-phish (the Debian 13 lab image plus exiftool, lnkinfo, oletools, pdfid,
# pdf-parser: lab/debian/Containerfile, target phish), so the main flab-deb container used by the
# tool-data generator is left alone.
set -euo pipefail
cd "$(dirname "$0")/.."
if ! podman container exists flab-deb-phish; then
  podman run -d --name flab-deb-phish --hostname flipperone-3c71f2 --network none \
    localhost/flab-deb-phish sleep infinity >/dev/null
fi
podman start flab-deb-phish >/dev/null
[ -s data/lab_samples/manifest.jsonl ] || envs/train/bin/python scripts/build_lab_samples.py --out data/lab_samples --n 320
exec envs/train/bin/python scripts/gen_phish.py --container flab-deb-phish --workers 3 "$@"
