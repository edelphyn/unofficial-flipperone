#!/usr/bin/env bash
# Head-to-head teacher configurations on the real workload (see bench_teacher.py).
# Round 2 (short teacher prompt, host Mesa 26): slot count 4 vs 3 vs 2.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
BIN=tools/llama.cpp/build-vulkan/bin/llama-server
M=$ROOT/models/inkling-2-mini-gguf/Inkling-2-Mini-UD-Q8_K_XL.gguf
run() { # label where parallel extra-args...
  local label=$1 where=$2 par=$3; shift 3
  local cmd=("$ROOT/$BIN" -m "$M" --jinja -ngl 99 -c $((32768 * par)) --parallel "$par" --host 127.0.0.1 --port 8090 -fa on "$@")
  if [ "$where" = container ]; then distrobox enter llmbuild -- "${cmd[@]}" > "logs/bench_srv_$label.log" 2>&1 &
  else "${cmd[@]}" > "logs/bench_srv_$label.log" 2>&1 & fi
  for _ in $(seq 1 120); do curl -sf http://127.0.0.1:8090/health >/dev/null && break; sleep 2; done
  envs/train/bin/python scripts/bench_teacher.py --concurrency "$par" --requests 16 --label "$label"
  pkill -x llama-server; sleep 5
}
run short-p4 host 4
run short-p3 host 3
run short-p2 host 2
