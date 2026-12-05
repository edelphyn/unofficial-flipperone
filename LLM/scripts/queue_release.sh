#!/usr/bin/env bash
# Queue the release as one job per model (user 2026-12-05), in release/schedule.json order:
#   flipper-release-<model>  runs  release_v01.py --models <model>
# Each job waits (scripts/after.sh) for the previous model's job to finish ("done" as its last log line,
# also when that model failed), so only one heavy GPU job runs at a time. The last job restarts the
# teacher server. Models already released (runs/release/<m>/upload.ok) or already queued are skipped.
#   scripts/queue_release.sh            queue every scheduled model not yet released or queued
# Add a model: put it in schedule.json and run this again (it queues after the last job).
# Remove one: scripts/jobctl.sh stop release-<model> (a queued job just stops waiting; the next model's
# job then waits forever: stop it and run this script again to re-chain).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=envs/train/bin/python
mapfile -t order < <($PY -c 'import json;print("\n".join(json.load(open("release/schedule.json"))["order"]))')
prev=""
for m in "${order[@]}"; do
  if systemctl --user is-active --quiet "flipper-release-$m"; then prev="release-$m"; continue; fi
  [ -f "runs/release/$m/upload.ok" ] && continue
  last=$([ "$m" = "${order[-1]}" ] && echo "--restart-teacher" || true)
  if [ -z "$prev" ]; then
    scripts/jobctl.sh start "release-$m" -- $PY scripts/release_v01.py --models "$m" $last >/dev/null
  else
    scripts/jobctl.sh start "release-$m" -- scripts/after.sh "$prev" \
      --done "tail -n 1 logs/jobs/$prev.log | grep -q '^done '" -- $PY scripts/release_v01.py --models "$m" $last >/dev/null
  fi
  echo "queued release-$m${prev:+ (after $prev)}"
  prev="release-$m"
done
echo "last release job: ${prev:-none}"
