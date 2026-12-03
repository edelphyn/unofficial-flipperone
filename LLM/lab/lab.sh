#!/usr/bin/env bash
# Isolated lab for real tool outputs: a Kali "Flipper One" plus target hosts on an
# internal-only podman network (no internet, no published ports).
#   lab/lab.sh up | down | status
set -euo pipefail
NET=flab
SUBNET=10.89.50.0/24
HERE="$(cd "$(dirname "$0")" && pwd)"

# name image ip [extra podman args...]
TARGETS=(
  "flab-web       localhost/flab-web:latest                      10.89.50.10"
  "flab-ssh       localhost/flab-ssh:latest                      10.89.50.11"
  "flab-mqtt      docker.io/library/eclipse-mosquitto:2          10.89.50.18"
  "flab-ftp       localhost/flab-ftp:latest                      10.89.50.21"
  "flab-shop      docker.io/bkimminich/juice-shop:latest         10.89.50.30"
  "flab-smb       localhost/flab-smb:latest                      10.89.50.45"
  "flab-dns       localhost/flab-dns:latest                      10.89.50.53"
  "flab-cache     docker.io/library/redis:7-alpine               10.89.50.63"
)

up() {
  podman network exists $NET || podman network create --internal --subnet $SUBNET \
    --disable-dns $NET >/dev/null
  for row in "${TARGETS[@]}"; do
    read -r name image ip <<<"$row"
    podman container exists "$name" && continue
    extra=()
    case $name in
      flab-mqtt) extra=(-v "$HERE/targets/mosquitto.conf:/mosquitto/config/mosquitto.conf:ro,Z") ;;
      flab-cache) extra=(--entrypoint redis-server) ;;
    esac
    podman run -d --name "$name" --hostname "${name#flab-}" --network $NET --ip "$ip" \
      "${extra[@]}" "$image" $([ "$name" = flab-cache ] && echo "--protected-mode no") >/dev/null
  done
  # The "Flipper One": Kali with raw-socket caps for nmap/tcpdump, lab DNS as resolver.
  if ! podman container exists flab-kali; then
    mkdir -p "$HERE/captures"
    podman run -d --name flab-kali --hostname flipper-one --network $NET --ip 10.89.50.5 \
      --dns 10.89.50.53 --cap-add NET_RAW --cap-add NET_ADMIN \
      -v "$HERE/captures:/root/captures:Z" -v "$HERE/firmware:/root/firmware:ro,Z" \
      localhost/flab-kali:latest sleep infinity >/dev/null
  fi
  status
}

down() {
  for row in "${TARGETS[@]}" "flab-kali"; do
    read -r name _ <<<"$row"
    podman rm -f "$name" >/dev/null 2>&1 || true
  done
  podman network rm $NET >/dev/null 2>&1 || true
  echo "lab down"
}

status() {
  podman ps --filter name=flab- --format '{{.Names}}\t{{.Status}}'
  echo "internet blocked: $(podman exec flab-kali sh -c 'curl -s -m 3 https://example.com >/dev/null && echo NO || echo yes' 2>/dev/null)"
}

"${1:-status}"
