#!/bin/bash
# Evaluate fine-tunes next to their untouched base models with identical settings (eval plan principle):
# each base model is quantized exactly like its fine-tune, then every model is served by llama-server
# in turn and scored by eval_harness.py (cmdbench test split + held-out tool conversations, greedy).
#   scripts/eval_models.sh lfm25 lfm3
#   scripts/eval_models.sh dory@Q3_K_M          # another shipped size (results in runs/eval/v0.1-dory-Q3_K_M-*)
#   BASE_ONLY=1 scripts/eval_models.sh granite  # only the untouched base (before the fine-tune exists)
set -uo pipefail
cd "$(dirname "$0")/.."
declare -A LCOF=([dory]=tools/llama.cpp-dory)   # models whose architecture needs their own llama.cpp
declare -A QUANT=([e4b]=Q4_0)                    # the 4-bit GGUF each fine-tune ships (default Q4_K_M)
# CUDA builds run in the NVIDIA-enabled container (llmcuda, the laptop's RTX 5070), the others in llmbuild
box() { local c=llmbuild; case "$*" in *build-cuda*) c=llmcuda;; esac
  if command -v distrobox >/dev/null && distrobox list 2>/dev/null | grep -q " $c "; then distrobox enter $c -- "$@"; else "$@"; fi; }
declare -A BASE=([lfm25]=models/lfm2.5-1.2b [lfm3]=models/lfm3-1.7b [gemma]=models/gemma-4-E2B-it [dory]=models/dory-1.0-4b [granite]=models/granite-4.2-8b [e4b]=models/gemma-4-E4B-it [gemma26]=models/gemma-4-26B-A4B-it [inkling]=models/inkling-2-mini)
declare -A KW=([lfm3]='{"enable_thinking": false}' [dory]='{"enable_thinking": false}' [granite]='{"enable_thinking": false}' [ultra]='{"enable_thinking": false}')
declare -A SRVX=([gemma26]="--cpu-moe")         # extra server flags: MoE experts in system RAM when the GPU is small
mkdir -p runs/eval/base-gguf logs/eval
fail=0
for spec in "$@"; do
  m=${spec%@*}; LC=${LCOF[$m]:-tools/llama.cpp}; Q=${QUANT[$m]:-Q4_K_M}
  tag=$m; [ "$spec" != "$m" ] && { Q=${spec#*@}; tag=$m-$Q; }
  BIN=; for b in build-cuda build-vulkan build-metal build-cpu; do [ -x $LC/$b/bin/llama-server ] && { BIN=$LC/$b/bin; break; }; done  # first one there (ls would sort them)
  base_gguf=runs/eval/base-gguf/$m-base-$Q.gguf
  if [ ! -f "$base_gguf" ]; then
    PYTHONPATH=$LC/gguf-py envs/train/bin/python $LC/convert_hf_to_gguf.py "${BASE[$m]}" --outtype bf16 \
        --outfile runs/eval/base-gguf/$m-base-BF16.gguf > logs/eval/$m-convert.log 2>&1 || { echo "[eval] $m: base convert FAILED (logs/eval/$m-convert.log)"; fail=1; continue; }
    box "$PWD/$BIN/llama-quantize" "$PWD/runs/eval/base-gguf/$m-base-BF16.gguf" "$PWD/$base_gguf" $Q > logs/eval/$m-quant.log 2>&1
    rm -f runs/eval/base-gguf/$m-base-BF16.gguf
  fi
  for variant in base $([ "${BASE_ONLY:-}" = 1 ] || echo finetune); do
    gguf=$([ $variant = base ] && echo "$base_gguf" || echo "runs/$m-sft/gguf/$m-$Q.gguf")
    out=runs/eval/v0.1-$tag-$variant
    [ -f "$out/report.json" ] && { echo "[eval] $tag $variant: done already"; continue; }
    port=$((8300 + RANDOM % 500))
    echo "[eval] $tag $variant: serving $gguf on port $port ($(date '+%H:%M'))"
    box "$PWD/$BIN/llama-server" -m "$PWD/$gguf" --jinja -ngl 99 ${SRVX[$m]:-} -c 32768 -np 4 --host 127.0.0.1 --port $port --no-webui \
        > logs/eval/$tag-$variant-server.log 2>&1 &
    srv=$!
    for _ in $(seq 300); do curl -sf http://127.0.0.1:$port/health >/dev/null && break; sleep 2; done
    envs/train/bin/python scripts/eval_harness.py --url http://127.0.0.1:$port --suite all \
        --tools-file data/gen/val150.jsonl --workers 4 --template-kwargs "${KW[$m]:-{\}}" --out "$out"
    kill $srv 2>/dev/null; wait $srv 2>/dev/null
    # the server inside the container outlives its distrobox wrapper: stop it by its port, by force if needed
    pkill -f -- "llama-server.*--port $port" 2>/dev/null
    for _ in $(seq 20); do pgrep -f -- "llama-server.*--port $port" >/dev/null || break; sleep 1; done
    pkill -9 -f -- "llama-server.*--port $port" 2>/dev/null
    if [ -f "$out/report.json" ]; then echo "[eval] $tag $variant: finished ($(date '+%H:%M'))"
    else echo "[eval] $tag $variant: FAILED, no report (logs/eval/$tag-$variant-server.log)"; fail=1; fi
  done
done
[ $fail = 0 ] || echo "[eval] some evaluations FAILED (see above)"
echo "done eval"
