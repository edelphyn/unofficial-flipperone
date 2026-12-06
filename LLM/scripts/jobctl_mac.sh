#!/usr/bin/env bash
# jobctl.sh for macOS (jobctl.sh hands over to this on a Mac): the same commands, with launchd user
# agents instead of systemd user units.
#
#   scripts/jobctl.sh start  NAME -- COMMAND [ARGS...]   run detached, keep the Mac awake
#   scripts/jobctl.sh stop   NAME     graceful (SIGTERM, up to 30 min to save), then unloaded
#   scripts/jobctl.sh pause  NAME / resume NAME
#   scripts/jobctl.sh status [NAME]
#   scripts/jobctl.sh logs   NAME [-f]
#
# Each job is the launchd agent flipper-NAME (~/Library/LaunchAgents/flipper-NAME.plist): it runs
# under caffeinate (no idle or system sleep while it runs), is restarted 90 s after a crash (not
# after a clean exit), and its output goes to logs/jobs/NAME.log like on the Linux machines.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LOGS="$ROOT/logs/jobs"
AGENTS="$HOME/Library/LaunchAgents"
mkdir -p "$LOGS" "$AGENTS"
cmd=${1:-status}; shift || true
label() { echo "flipper-$1"; }
plist() { echo "$AGENTS/flipper-$1.plist"; }
dom="gui/$(id -u)"
xml() { sed -e 's/&/\&amp;/g' -e 's/</\&lt;/g' -e 's/>/\&gt;/g' <<<"$1"; }
state() { launchctl print "$dom/$(label "$1")" 2>/dev/null | awk -F' = ' '/^\tstate = /{print $2; exit}'; }
pid_of() { launchctl print "$dom/$(label "$1")" 2>/dev/null | awk -F' = ' '/^\tpid = /{print $2; exit}'; }

case "$cmd" in
start)
  name=${1:?name}; shift
  [ "${1:-}" = "--" ] && shift
  [ $# -gt 0 ] || { echo "usage: jobctl.sh start NAME -- COMMAND..."; exit 1; }
  if [ "$(state "$name")" = running ]; then echo "$(label "$name") is already running"; exit 1; fi
  launchctl bootout "$dom/$(label "$name")" 2>/dev/null || true
  printf '%q ' "$@" > "$LOGS/$name.cmd"
  touch "$LOGS/$name.wanted"
  date '+%a %Y-%m-%d %H:%M:%S %Z' > "$LOGS/$name.started"
  cat > "$(plist "$name")" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
 <key>Label</key><string>$(label "$name")</string>
 <key>ProgramArguments</key><array>
  <string>/usr/bin/caffeinate</string><string>-ims</string>
  <string>/bin/bash</string><string>-c</string><string>$(xml "cd $(printf '%q' "$ROOT") && { [ -f logs/jobs/$name.wanted ] || exit 0; } && exec scripts/jobwrap.sh $name -- $(cat "$LOGS/$name.cmd")")</string>
 </array>
 <key>WorkingDirectory</key><string>$(xml "$ROOT")</string>
 <key>EnvironmentVariables</key><dict>
  <key>PYTHONUNBUFFERED</key><string>1</string>
  <key>PATH</key><string>$(xml "$ROOT/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin")</string>
 </dict>
 <key>StandardOutPath</key><string>$(xml "$LOGS/$name.log")</string>
 <key>StandardErrorPath</key><string>$(xml "$LOGS/$name.log")</string>
 <key>RunAtLoad</key><true/>
 <key>KeepAlive</key><dict><key>SuccessfulExit</key><false/></dict>
 <key>ThrottleInterval</key><integer>90</integer>
 <key>ExitTimeOut</key><integer>1800</integer>
 <key>ProcessType</key><string>Standard</string>
</dict></plist>
EOF
  launchctl bootstrap "$dom" "$(plist "$name")"
  sleep 2
  echo "started $(label "$name"); log: $LOGS/$name.log"
  "$0" status "$name"
  ;;
pause)  kill -STOP "$(pid_of "${1:?name}")"; echo "paused $(label "$1")" ;;
resume) kill -CONT "$(pid_of "${1:?name}")"; echo "resumed $(label "$1")" ;;
stop)
  name=${1:?name}
  rm -f "$LOGS/$name.wanted"   # stopped on purpose: stays down after a reboot / login
  p=$(pid_of "$name"); [ -n "$p" ] && kill -CONT "$p" 2>/dev/null || true
  echo "stopping $(label "$name") gracefully (training saves first; can take a few minutes)..."
  launchctl bootout "$dom/$(label "$name")" 2>/dev/null || true
  echo "stopped. start it again with the same command to resume."
  ;;
status)
  if [ -n "${1:-}" ]; then names=("$1"); else
    names=(); for f in "$AGENTS"/flipper-*.plist; do [ -f "$f" ] && names+=("$(basename "$f" .plist | sed 's/^flipper-//')"); done
  fi
  [ ${#names[@]} -gt 0 ] || { echo "no flipper jobs"; exit 0; }
  for n in "${names[@]}"; do
    s=$(state "$n"); echo "$(label "$n"): ${s:-not loaded}$( [ -n "$(pid_of "$n")" ] && echo " (pid $(pid_of "$n"))")"
  done
  ;;
boot)
  # at login after a reboot: the job agents load by themselves (RunAtLoad) and run only if still wanted;
  # this only runs the machine's private boot hook (e.g. starting its Linux VM)
  [ -x "$ROOT/scripts/remote/boot_hook.sh" ] && "$ROOT/scripts/remote/boot_hook.sh" || true
  ;;
logs)
  name=${1:?name}
  if [ "${2:-}" = "-f" ]; then tail -f "$LOGS/$name.log"; else tail -n 40 "$LOGS/$name.log"; fi
  ;;
*) sed -n 2,13p "$0"; exit 1 ;;
esac
