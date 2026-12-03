#!/usr/bin/env bash
# Raise the GPU-addressable system memory (GTT) limit on the Z13 for bf16 fine-tuning of
# Inkling 2 Mini (~53 GB weights). Default limit is half of RAM (~62.5 GB).
#
#   sudo bash scripts/set_gtt_limit.sh          # set ~105 GB, then reboot
#   sudo bash scripts/set_gtt_limit.sh --undo   # restore the backup, then reboot
#
# Uses kernel parameters via /etc/default/grub (amdgpu/ttm load from the initramfs, so a
# modprobe.d file alone would not apply). /etc persists across SteamOS updates.
set -euo pipefail
PAGES=27648000            # 4 KiB pages -> 105.5 GiB; leaves ~18 GiB for the OS
GRUB=/etc/default/grub
BACKUP=/etc/default/grub.before-gtt

[ "$(id -u)" = 0 ] || { echo "run with sudo"; exit 1; }

was_ro=0
if steamos-readonly status 2>/dev/null | grep -q enabled; then was_ro=1; steamos-readonly disable; fi
trap '[ $was_ro = 1 ] && steamos-readonly enable' EXIT

if [ "${1:-}" = "--undo" ]; then
  [ -f "$BACKUP" ] || { echo "no backup at $BACKUP"; exit 1; }
  cp -a "$BACKUP" "$GRUB"
  echo "restored $GRUB from backup"
else
  [ -f "$BACKUP" ] || cp -a "$GRUB" "$BACKUP"
  # Drop any earlier values, then append ours to GRUB_CMDLINE_LINUX_DEFAULT.
  sed -i -E '/^GRUB_CMDLINE_LINUX_DEFAULT=/ { s/ ?ttm\.pages_limit=[0-9]+//g; s/ ?ttm\.page_pool_size=[0-9]+//g;
             s/"$/ ttm.pages_limit='"$PAGES"' ttm.page_pool_size='"$PAGES"'"/ }' "$GRUB"
  echo "updated $GRUB (backup: $BACKUP)"
fi
grep '^GRUB_CMDLINE_LINUX_DEFAULT=' "$GRUB"
update-grub
echo
echo "Done. Reboot, then check:  cat /proc/cmdline | tr ' ' '\\n' | grep ttm"
echo "and:  cat /sys/class/drm/card0/device/mem_info_gtt_total   (expect ~113000000000)"
