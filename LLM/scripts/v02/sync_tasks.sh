#!/bin/bash
# Gather every machine's gen_task_data.py outputs (task-*.jsonl only) on the Z13, then send the non-code ones to the
# Spark for the Laguna check (check_answers.py --data task, resumable: later waves only check what is new).
set -uo pipefail
cd ~/flipper-one-v02
CFG=~/flipper-one-llm/scripts/remote/ssh_config
for h in mac laptop spark; do
  rsync -a --update -e "ssh -F $CFG" "$h:flipper-one-v02/data/v02/train/task-*.jsonl" data/v02/train/ || echo "[sync] $h: nothing yet"
done
rsync -a -e "ssh -F $CFG" "spark:flipper-one-v02/data/v02/train/check-task-*.jsonl" data/v02/train/ || echo "[sync] spark: no checks yet"
rsync -a --update -e "ssh -F $CFG" --exclude 'task-code_*' data/v02/train/task-*.jsonl spark:flipper-one-v02/data/v02/train/
# the Z13's own check results (the reverse files), so the Spark skips what is already checked
rsync -a --update -e "ssh -F $CFG" data/v02/train/check-task-*r.jsonl spark:flipper-one-v02/data/v02/train/ 2>/dev/null || true
ls data/v02/train/task-*.jsonl | wc -l
echo "done sync"
