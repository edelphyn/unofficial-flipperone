#!/usr/bin/env bash
# Run long jobs (training, data generation, teacher server) as resilient systemd user services.
#
#   scripts/jobctl.sh start  NAME -- COMMAND [ARGS...]   run detached, keep the machine awake
#   scripts/jobctl.sh pause  NAME     freeze in place (instant; keeps GPU memory + wake lock)
#   scripts/jobctl.sh resume NAME     continue a paused job
#   scripts/jobctl.sh stop   NAME     graceful: training checkpoints and exits (resume = start again)
#   scripts/jobctl.sh status [NAME]   state, wake locks, training progress
#   scripts/jobctl.sh logs   NAME [-f]
#   scripts/jobctl.sh boot            restart the jobs a crash / reboot cut off (run at boot by flipper-boot)
#
# Each job:
#  * runs as systemd user unit flipper-NAME, independent of terminals and Claude sessions
#    (linger is enabled, so it also survives logging out / switching to Game mode);
#  * holds sleep + idle + lid-switch inhibitors via systemd-inhibit AND kde-inhibit (in Desktop
#    mode KDE PowerDevil owns the lid switch, so the systemd lock alone isn't enough);
#  * restarts after a crash (e.g. if the machine suspended anyway and the GPU context was lost);
#    train_sft.py and gen_tool_data.py resume from where they were on every start;
#  * gets up to 30 min to stop, so a checkpoint save is never cut off;
#  * comes back after a reboot or crash: its command is kept in logs/jobs/NAME.cmd and it stays "wanted"
#    (logs/jobs/NAME.wanted) until it finishes on its own or is stopped with jobctl stop (scripts/jobwrap.sh);
#    the persistent unit flipper-boot (scripts/install_boot.sh) runs `jobctl.sh boot` at every boot.
set -euo pipefail
[ "$(uname -s)" = Darwin ] && exec "$(dirname "$0")/jobctl_mac.sh" "$@"  # macOS: launchd version
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LOGS="$ROOT/logs/jobs"
mkdir -p "$LOGS"
cmd=${1:-status}; shift || true
unit() { echo "flipper-$1"; }

case "$cmd" in
start)
  name=${1:?name}; shift
  [ "${1:-}" = "--" ] && shift
  [ $# -gt 0 ] || { echo "usage: jobctl.sh start NAME -- COMMAND..."; exit 1; }
  if systemctl --user is-active --quiet "$(unit "$name")"; then
    echo "$(unit "$name") is already running"; exit 1
  fi
  systemctl --user reset-failed "$(unit "$name")" 2>/dev/null || true
  printf '%q ' "$@" > "$LOGS/$name.cmd"
  date '+%a %Y-%m-%d %H:%M:%S %Z' > "$LOGS/$name.started"
  touch "$LOGS/$name.wanted"
  # KDE PowerDevil also needs its own inhibitor; machines without KDE (headless servers) skip it
  KDE_INHIBIT=""; command -v kde-inhibit >/dev/null 2>&1 && KDE_INHIBIT="kde-inhibit --power --screenSaver"
  # sleep lock: only where this user may take one (a VM without a login seat refuses it; its host
  # keeps itself awake instead)
  INHIBIT=(systemd-inhibit --what=sleep:idle:handle-lid-switch --mode=block --who="flipper-$name" --why="Flipper One LLM job: $name")
  "${INHIBIT[@]}" true 2>/dev/null || INHIBIT=()
  systemd-run --user --unit="$(unit "$name")" --collect \
    --working-directory="$ROOT" \
    -p Restart=on-failure -p RestartSec=90 -p StartLimitIntervalSec=0 \
    -p TimeoutStopSec=1800 -p KillSignal=SIGTERM -p SendSIGKILL=yes \
    -p StandardOutput="append:$LOGS/$name.log" -p StandardError="append:$LOGS/$name.log" \
    -E PYTHONUNBUFFERED=1 \
    "${INHIBIT[@]}" $KDE_INHIBIT \
    "$ROOT/scripts/jobwrap.sh" "$name" -- "$@"
  sleep 2
  echo "started $(unit "$name"); log: $LOGS/$name.log"
  "$0" status "$name"
  ;;
pause)
  systemctl --user kill --signal=SIGSTOP "$(unit "${1:?name}")"
  echo "paused $(unit "$1") (frozen; GPU memory and wake lock still held). resume: jobctl.sh resume $1"
  ;;
resume)
  systemctl --user kill --signal=SIGCONT "$(unit "${1:?name}")"
  echo "resumed $(unit "$1")"
  ;;
stop)
  u=$(unit "${1:?name}")
  rm -f "$LOGS/$1.wanted"   # stopped on purpose: stays down after a reboot
  systemctl --user kill --signal=SIGCONT "$u" 2>/dev/null || true   # a frozen job can't see SIGTERM
  echo "stopping $u gracefully (training saves a checkpoint first; can take a few minutes)..."
  systemctl --user stop "$u"
  echo "stopped. start it again with the same command to resume."
  ;;
status)
  if [ -n "${1:-}" ]; then units=("$(unit "$1")"); else
    mapfile -t units < <(systemctl --user list-units --all --plain --no-legend 'flipper-*' | awk '{print $1}' | sed 's/\.service$//')
  fi
  [ ${#units[@]} -gt 0 ] && [ -n "${units[0]}" ] || { echo "no flipper jobs"; exit 0; }
  for u in "${units[@]}"; do
    state=$(systemctl --user show "$u" -p ActiveState --value 2>/dev/null)
    sub=$(systemctl --user show "$u" -p SubState --value 2>/dev/null)
    pid=$(systemctl --user show "$u" -p MainPID --value 2>/dev/null)
    frozen=""
    if [ -n "$pid" ] && [ "$pid" != 0 ] && grep -q "T (stopped)" /proc/"$(pgrep -P "$pid" -n 2>/dev/null || echo "$pid")"/status 2>/dev/null; then frozen=" (PAUSED)"; fi
    echo "$u: $state/$sub$frozen"
  done
  echo "wake locks held by jobs:"; systemd-inhibit --list --no-legend 2>/dev/null | grep flipper- | awk '{print "  "$1": "$5}' || echo "  none"
  for s in "$ROOT"/runs/*/status.json; do
    [ -f "$s" ] || continue; python3 -c "import json,sys;d=json.load(open(sys.argv[1]));print(f\"  {sys.argv[1].split('/')[-2]}: {d['phase']} step {d['step']}/{d['max_steps']} ({d['progress']*100:.1f}%) loss={d['loss']} eval={d['eval_loss']} updated {d['updated']}\")" "$s"
  done
  ;;
boot)
  # after a reboot / crash: start every job that is still wanted and not running. A job whose log already
  # ends with its "done ..." line finished (started before jobwrap existed): forget it instead.
  [ -x "$ROOT/scripts/remote/boot_hook.sh" ] && "$ROOT/scripts/remote/boot_hook.sh" || true
  for w in "$LOGS"/*.wanted; do
    [ -f "$w" ] || continue
    name=$(basename "$w" .wanted)
    if systemctl --user is-active --quiet "$(unit "$name")"; then continue; fi
    if tail -n 3 "$LOGS/$name.log" 2>/dev/null | grep -q '^done '; then rm -f "$w"; echo "[boot] $name: finished before; not restarted"; continue; fi
    [ -s "$LOGS/$name.cmd" ] || { echo "[boot] $name: no saved command; skipped"; continue; }
    eval "set -- $(cat "$LOGS/$name.cmd")"
    echo "[boot] $(date '+%a %H:%M') restarting $name: $*"
    echo "[boot $(date '+%a %H:%M:%S')] restarted after a reboot / crash" >> "$LOGS/$name.log"
    "$0" start "$name" -- "$@" >/dev/null || echo "[boot] $name: start failed"
  done
  ;;
logs)
  name=${1:?name}
  if [ "${2:-}" = "-f" ]; then tail -f "$LOGS/$name.log"; else tail -n 40 "$LOGS/$name.log"; fi
  ;;
*) sed -n 2,20p "$0"; exit 1 ;;
esac
