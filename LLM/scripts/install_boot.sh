#!/usr/bin/env bash
# Install the boot-time restart of jobs on this machine (idempotent):
#  * Linux: persistent systemd user unit flipper-boot (linger is on, so it runs at boot without a login);
#    it waits 60 s (network, GPU driver), then runs `scripts/jobctl.sh boot`.
#  * macOS: launchd agent flipper-boot, run at login; the job agents load by themselves and run only while
#    still wanted, so it only runs the private boot hook (starting the Linux VM).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
if [ "$(uname -s)" = Darwin ]; then
  P="$HOME/Library/LaunchAgents/flipper-boot.plist"
  cat > "$P" <<PL
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
 <key>Label</key><string>flipper-boot</string>
 <key>ProgramArguments</key><array><string>/bin/bash</string><string>-c</string>
  <string>sleep 60; cd "$ROOT" &amp;&amp; scripts/jobctl.sh boot</string></array>
 <key>StandardOutPath</key><string>$ROOT/logs/jobs/boot.log</string>
 <key>StandardErrorPath</key><string>$ROOT/logs/jobs/boot.log</string>
 <key>RunAtLoad</key><true/>
</dict></plist>
PL
  launchctl bootout "gui/$(id -u)/flipper-boot" 2>/dev/null || true
  # loading it runs the hook once now; NO_LOAD=1 only installs it (it then runs at the next login)
  [ "${NO_LOAD:-}" = 1 ] || launchctl bootstrap "gui/$(id -u)" "$P" 2>/dev/null || true
  echo "installed $P"
else
  D="$HOME/.config/systemd/user"; mkdir -p "$D"
  cat > "$D/flipper-boot.service" <<UN
[Unit]
Description=Flipper One LLM: restart the jobs a reboot or crash cut off
[Service]
Type=oneshot
WorkingDirectory=$ROOT
ExecStartPre=/bin/sleep 60
ExecStart=$ROOT/scripts/jobctl.sh boot
StandardOutput=append:$ROOT/logs/jobs/boot.log
StandardError=append:$ROOT/logs/jobs/boot.log
[Install]
WantedBy=default.target
UN
  systemctl --user daemon-reload
  systemctl --user enable flipper-boot.service
  echo "installed $D/flipper-boot.service (enabled)"
fi
