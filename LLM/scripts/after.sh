#!/usr/bin/env bash
# Queue a job behind another jobctl job:
#   scripts/jobctl.sh start teachvar -- scripts/after.sh genfull \
#       --done '[ $(wc -l < data/gen/genfull.jsonl) -ge 3000 ]' -- envs/train/bin/python scripts/gen_teach_variants.py
# Starts the command once flipper-JOB has really ended AND the --done test passes (the previous
# step's output is complete). "Really ended": inactive for two checks a minute apart, so a crash
# restart (jobctl restarts units after 90 s) isn't mistaken for the end. If JOB ends without its
# output being complete (stopped by hand, or gave up), this keeps waiting instead of building on a
# partial result; restart JOB, or stop this job. The dashboard lists jobs started this way under
# "Queued".
set -uo pipefail
dep=${1:?job to wait for}; shift
donetest=""
if [ "${1:-}" = "--done" ]; then donetest=$2; shift 2; fi
[ "${1:-}" = "--" ] && shift
unit="flipper-$dep"
echo "[after] waiting for $dep ($(date '+%a %H:%M'))${donetest:+; then requires: $donetest}"
ended=0; said=0
while :; do
  if systemctl --user is-active --quiet "$unit" || \
     [ "$(systemctl --user show "$unit" -p ActiveState --value)" = activating ]; then
    ended=0; said=0
  else
    ended=$((ended + 1))
    if [ $ended -ge 2 ]; then
      if [ -z "$donetest" ] || bash -c "$donetest"; then break; fi
      [ $said = 0 ] && echo "[after] $dep has stopped but its output isn't complete ($donetest); still waiting ($(date '+%a %H:%M'))" && said=1
    fi
  fi
  sleep 60
done
echo "[after] $dep finished ($(date '+%a %H:%M')); starting: $*"
exec "$@"
