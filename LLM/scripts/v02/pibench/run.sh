#!/bin/bash
# Delphyn v0.2 device benchmarks. Runs on the machine that drives the test board (cluster node "pi4", driven from
# the Z13 like the Tiiny from the Mac): copies this folder's scripts and the released app's manifest to the board,
# runs one step there with its output streamed into this job's log, and pulls results back for the public page.
#   scripts/v02/pibench/run.sh setup | download nano|micro|big [--keep-gb N] | bench [--tier micro] [args]
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
CLUSTER="$HOME/flipper-one-llm"                      # the cluster's SSH config, app manifest and page data live here
DEV=${BENCH_DEVICE:-pi4}                             # ssh_config host: pi4 (the SD card's Pi) or reform (Pocket Reform)
SSH="ssh -F $CLUSTER/scripts/remote/ssh_config -o ConnectTimeout=20 $DEV"
tar -cf - -C "$HERE" pi_setup.sh pi_download.py pi_bench.py pi_slot.py -C "$CLUSTER/app" manifest.json \
    | $SSH 'mkdir -p ~/pibench && tar -C ~/pibench -xf -' || { echo "[$DEV] FAILED: cannot reach the board"; exit 1; }
step=$1; shift
case $step in
    setup)    $SSH "bash ~/pibench/pi_setup.sh" ;;
    download) $SSH "python3 -u ~/pibench/pi_download.py --tier $*" ;;
    bench)    $SSH "python3 -u ~/pibench/pi_bench.py $*" ;;
    slot)     $SSH "cd ~/pibench && python3 -u pi_slot.py $*" ;;
    *) echo "unknown step $step"; exit 2 ;;
esac
rc=$?
if [ "$step" = bench ] || [ "$step" = slot ]; then
    mkdir -p "$CLUSTER/data/bench/$DEV"
    $SSH 'tar -C ~/pibench/results -cf - .' | tar -C "$CLUSTER/data/bench/$DEV" -xf - && echo "[$DEV] results copied to the cluster's data/bench/$DEV"
fi
echo "[$DEV] $step exit code $rc"
exit $rc
