#!/usr/bin/env bash
# Runs one job command for jobctl and keeps its "wanted" mark (logs/jobs/NAME.wanted) right, so that
# `jobctl.sh boot` restarts exactly the jobs that were cut off by a crash or reboot:
#  * the command finishes on its own with exit 0 -> done: the mark is removed;
#  * it fails -> the mark stays and it is run again after 90 s, up to 10 times in a row (the service
#    manager's own restart can't see the failure where a sleep-inhibit wrapper hides the exit code);
#  * it is told to stop (SIGTERM: a shutdown / reboot, or jobctl stop) -> the mark stays here;
#    `jobctl.sh stop` removes it itself, so only a deliberate stop keeps a job down after a reboot.
#   scripts/jobwrap.sh NAME -- COMMAND [ARGS...]
name=${1:?name}; shift
[ "${1:-}" = "--" ] && shift
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
mark="$ROOT/logs/jobs/$name.wanted"
term=0
trap 'term=1; [ -n "${child:-}" ] && kill -TERM "$child" 2>/dev/null' TERM INT HUP
tries=0
while :; do
  "$@" &
  child=$!
  while :; do
    wait "$child"; rc=$?
    kill -0 "$child" 2>/dev/null || break   # wait returned early because of a signal: keep waiting
  done
  child=
  if [ "$term" = 1 ] || [ "$rc" = 0 ] || [ "$tries" -ge 10 ]; then break; fi
  tries=$((tries + 1))
  echo "[jobwrap $(date '+%a %H:%M')] $name exited with code $rc; running it again in 90 s (retry $tries of 10)"
  sleep 90 & child=$!; wait "$child"; child=
  [ "$term" = 1 ] && break
done
if [ "$term" = 0 ] && [ "$rc" = 0 ]; then rm -f "$mark"; fi
exit "$rc"
