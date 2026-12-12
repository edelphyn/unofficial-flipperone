#!/bin/bash
# Gather the gen_task_data.py outputs (task-*.jsonl only, nothing else) from the machines that wrote them, then test
# the code examples in the lab sandbox. Ends with "done verify".
set -euo pipefail
cd ~/flipper-one-v02
CFG=~/flipper-one-llm/scripts/remote/ssh_config
for h in mac laptop spark; do
  rsync -a -e "ssh -F $CFG" "$h:flipper-one-v02/data/v02/train/task-*.jsonl" data/v02/train/ || echo "[collect] $h: nothing to fetch"
done
ls -la data/v02/train/task-*.jsonl
envs/train/bin/python scripts/v02/verify_code.py
