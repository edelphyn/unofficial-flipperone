#!/usr/bin/env bash
# 8 GB tier: base Gemma 4 E2B (Q8_0) vs E4B (Q4_K_M), both ~4.97 GB, CPU only like the device.
# Same harness as the other evals: KaliBench (200) + the balanced validation tool set, with the
# teacher judging final answers. Peak RAM at 32K context is measured for each too.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
BIN=tools/llama.cpp/build-vulkan/bin/llama-server
TOOLS=data/gen/val150.jsonl
declare -A MODELS=([e2b-q8]=models/gemma-gguf/gemma-4-E2B-it-Q8_0.gguf
                   [e4b-q4]=models/gemma-gguf/gemma-4-E4B-it-Q4_K_M.gguf)
port=8103
for name in e2b-q8 e4b-q4; do
  m=${MODELS[$name]}
  echo "== $name: memory at 32K (K q8_0 / V q4_0)"
  bash scripts/measure_mem.sh "$m" data/calib/mem_prompt.txt 32768 q8_0/q4_0 8096 || true
  echo "== $name: eval"
  distrobox enter llmbuild -- "$ROOT/$BIN" -m "$ROOT/$m" --jinja -dev none -t 8 -c 65536 --parallel 4 \
    --host 127.0.0.1 --port $port > "logs/srv_$name.log" 2>&1 &
  for _ in $(seq 1 120); do curl -sf "http://127.0.0.1:$port/health" >/dev/null && break; sleep 2; done
  envs/train/bin/python scripts/eval_harness.py --url "http://127.0.0.1:$port" --suite all \
    --tools-file "$TOOLS" --n 200 --workers 4 --max-tokens 1024 \
    --judge-url http://127.0.0.1:8090 --out "runs/eval/8gb-$name" || echo "eval failed for $name"
  pkill -f -- "--port $port" || true
  sleep 3
  port=$((port + 1))
done
for name in e2b-q8 e4b-q4; do
  echo "== $name"; python3 -c "import json;r=json.load(open('runs/eval/8gb-$name/report.json'));print(' kalibench',r['kalibench']['all']);print(' tools',r['tools']['overall'])"
done
