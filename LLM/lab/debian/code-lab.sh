#!/bin/bash
# The coding labs (flab-code, flab-ros) as a Flipper One: no network, 8 GB, 2048 pids, the
# device's hostname, and the fake RK3576 /proc + /sys from fakehw.py (8 cores, Flipper thermal
# zones, battery gauge, charger, LEDs). Commands run pinned to 8 CPUs (shell_tools cpus="0-7").
#
#   lab/debian/code-lab.sh up        start the fakehw feeder, create any missing container
#   lab/debian/code-lab.sh recreate  same, replacing the containers (after an image rebuild)
#   lab/debian/code-lab.sh fakehw    only make sure the feeder runs
set -euo pipefail
cd "$(dirname "$0")/../.."
RUN=lab/run; mkdir -p "$RUN"

fakehw() {
  if [ -f "$RUN/fakehw.pid" ] && kill -0 "$(cat "$RUN/fakehw.pid")" 2>/dev/null; then return; fi
  python3 lab/debian/fakehw.py --once
  nohup nice -n 19 python3 lab/debian/fakehw.py > "$RUN/fakehw.log" 2>&1 &
  echo $! > "$RUN/fakehw.pid"
  echo "fakehw feeder started (pid $!)"
}

create() {  # name image
  if podman container exists "$1"; then
    [ "${RECREATE:-0}" = 1 ] || { echo "$1 exists"; return; }
    podman rm -f "$1" >/dev/null
  fi
  # shellcheck disable=SC2046
  podman run -d --name "$1" --hostname flipperone-3c71f2 --network none --memory 8g --pids-limit 2048 \
    $(python3 lab/debian/fakehw.py --args) "$2" sleep infinity >/dev/null
  echo "$1 created from $2"
}

case "${1:-up}" in
  fakehw) fakehw ;;
  up) fakehw; create flab-code localhost/flab-code:latest; create flab-ros localhost/flab-ros:latest ;;
  recreate) fakehw; RECREATE=1 create flab-code localhost/flab-code:latest
            RECREATE=1 create flab-ros localhost/flab-ros:latest ;;
  *) echo "usage: $0 up|recreate|fakehw" >&2; exit 2 ;;
esac
