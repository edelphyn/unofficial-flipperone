#!/bin/bash
# Evaluate fine-tunes next to their untouched base models with identical settings (eval plan principle):
# each base model is quantized exactly like its fine-tune, then every model is served by llama-server
# in turn and scored by eval_harness.py (cmdbench test split + held-out tool conversations, greedy).
#   scripts/eval_models.sh lfm25 lfm3
set -uo pipefail
cd "$(dirname "$0")/.."
LC=tools/llama.cpp
BIN=$(ls -d $LC/build-vulkan/bin $LC/build-cuda/bin $LC/build-metal/bin $LC/build-cpu/bin 2>/dev/null | head -1)
box() { if command -v distrobox >/dev/null && distrobox list 2>/dev/null | grep -q " llmbuild "; then distrobox enter llmbuild -- "$@"; else "$@"; fi; }
declare -A BASE=([lfm25]=models/lfm2.5-1.2b [lfm3]=models/lfm3-1.7b [gemma]=models/gemma-4-E2B-it [dory]=models/dory-1.0-4b [granite]=models/granite-4.2-8b [e4b]=models/gemma-4-E4B-it [gemma26]=models/gemma-4-26B-A4B-it [inkling]=models/inkling-2-mini)
declare -A KW=([lfm3]='{"enable_thinking": false}' [dory]='{"enable_thinking": false}' [granite]='{"enable_thinking": false}' [ultra]='{"enable_thinking": false}')
mkdir -p runs/eval/base-gguf logs/eval
for m in "$@"; do
  base_gguf=runs/eval/base-gguf/$m-base-Q4_K_M.gguf
  if [ ! -f "$base_gguf" ]; then
    PYTHONPATH=$LC/gguf-py envs/train/bin/python $LC/convert_hf_to_gguf.py "${BASE[$m]}" --outtype bf16 \
        --outfile runs/eval/base-gguf/$m-base-BF16.gguf > logs/eval/$m-convert.log 2>&1 || { echo "[eval] $m: convert failed"; continue; }
    box "$PWD/$BIN/llama-quantize" "$PWD/runs/eval/base-gguf/$m-base-BF16.gguf" "$PWD/$base_gguf" Q4_K_M > logs/eval/$m-quant.log 2>&1
    rm -f runs/eval/base-gguf/$m-base-BF16.gguf
  fi
  for variant in base finetune; do
    gguf=$([ $variant = base ] && echo "$base_gguf" || echo "runs/$m-sft/gguf/$m-Q4_K_M.gguf")
    out=runs/eval/v0.1-$m-$variant
    [ -f "$out/report.json" ] && { echo "[eval] $m $variant: done already"; continue; }
    port=$((8300 + RANDOM % 500))
    echo "[eval] $m $variant: serving $gguf on port $port ($(date '+%H:%M'))"
    box "$PWD/$BIN/llama-server" -m "$PWD/$gguf" --jinja -c 32768 -np 4 --host 127.0.0.1 --port $port --no-webui \
        > logs/eval/$m-$variant-server.log 2>&1 &
    srv=$!
    for _ in $(seq 300); do curl -sf http://127.0.0.1:$port/health >/dev/null && break; sleep 2; done
    envs/train/bin/python scripts/eval_harness.py --url http://127.0.0.1:$port --suite all \
        --tools-file data/gen/val150.jsonl --workers 4 --template-kwargs "${KW[$m]:-{\}}" --out "$out"
    kill $srv 2>/dev/null; wait $srv 2>/dev/null; pkill -f "llama-server.*--port $port" 2>/dev/null
    echo "[eval] $m $variant: finished ($(date '+%H:%M'))"
  done
done
echo "done eval"
