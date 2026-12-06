#!/usr/bin/env bash
# Runs one job command for jobctl and keeps its "wanted" mark (logs/jobs/NAME.wanted) right, so that
# `jobctl.sh boot` restarts exactly the jobs that were cut off by a crash or reboot:
#  * the command finishes on its own with exit 0 -> done: the mark is removed;
#  * it fails -> the mark stays (the service manager also restarts it);
#  * it is told to stop (SIGTERM: a shutdown / reboot, or jobctl stop) -> the mark stays here;
#    `jobctl.sh stop` removes it itself, so only a deliberate stop keeps a job down after a reboot.
#   scripts/jobwrap.sh NAME -- COMMAND [ARGS...]
name=${1:?name}; shift
[ "${1:-}" = "--" ] && shift
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
mark="$ROOT/logs/jobs/$name.wanted"
term=0
trap 'term=1; [ -n "${child:-}" ] && kill -TERM "$child" 2>/dev/null' TERM INT HUP
"$@" &
child=$!
while :; do
  wait "$child"; rc=$?
  kill -0 "$child" 2>/dev/null || break   # wait returned early because of a signal: keep waiting
done
if [ "$term" = 0 ] && [ "$rc" = 0 ]; then rm -f "$mark"; fi
exit "$rc"
