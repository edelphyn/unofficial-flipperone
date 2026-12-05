#!/usr/bin/env bash
# Queued job (v0.2 data): coding conversations executed for real (scripts/gen_code_data.py):
# C/C++, Python, Rust, JavaScript/Node.js, Go, Bash, web (HTML/CSS/JS/TS), ROS 2 and every FlipCTL
# component (script and Rust apps, D-Bus, sysfs, GPIO, MCU protobuf, Debian packaging).
# Teacher: Laguna S 2.1 on :8092. One heavy job at a time, so the Inkling teacher is stopped while
# Laguna runs and restarted afterwards (also on failure). Labs: flab-code / flab-ros, created by
# lab/debian/code-lab.sh with the fake RK3576 hardware.
set -euo pipefail
cd "$(dirname "$0")/.."
J=scripts/jobctl.sh
MODEL=models/laguna-s-2.1-gguf/UD-IQ4_XS/Laguna-S-2.1-UD-IQ4_XS-00001-of-00003.gguf
log() { echo "[codegen $(date +%H:%M:%S)] $*"; }
LAGUNA=
cleanup() {
  [ -n "$LAGUNA" ] && kill "$LAGUNA" 2>/dev/null && log "Laguna stopped"
  sleep 5
  log "restarting the Inkling teacher"
  $J start teacher -- tools/llama.cpp/build-vulkan/bin/llama-server \
    -m models/inkling-2-mini-gguf/Inkling-2-Mini-UD-Q8_K_XL.gguf --jinja -ngl 99 -c 147456 \
    --parallel 3 --host 127.0.0.1 --port 8090 -fa on || true
}
trap cleanup EXIT
log "stopping the Inkling teacher (one model on the GPU at a time)"
$J stop teacher || true
sleep 10
lab/debian/code-lab.sh up
log "starting Laguna S 2.1 on :8092"
tools/llama.cpp/build-vulkan/bin/llama-server -m "$MODEL" --jinja -ngl 99 -c 98304 --parallel 3 \
  --host 127.0.0.1 --port 8092 -fa on > logs/srv_laguna_code.log 2>&1 &
LAGUNA=$!
for _ in $(seq 1 180); do curl -sf http://127.0.0.1:8092/health >/dev/null && break; sleep 5; done
curl -sf http://127.0.0.1:8092/health >/dev/null || { log "Laguna did not come up"; tail -20 logs/srv_laguna_code.log; exit 1; }
log "Laguna ready; generating"
envs/train/bin/python scripts/gen_code_data.py --url http://127.0.0.1:8092 --n "${CODEGEN_N:-2000}" \
  --workers 3 --seed 400 --out data/gen/code-r1.jsonl "$@"
echo "done codegen"
