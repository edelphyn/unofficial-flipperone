#!/usr/bin/env bash
# 8 GB tier redesign: a bigger NPU default + a bigger CPU model swapped in on `escalate`, both
# 2026 releases from non-Chinese labs (user requirement). Base models, CPU only (the generator
# owns the GPU), no judge (the teacher is busy generating). Same KaliBench (200) + val150 tool set
# as compare_8gb.sh, so numbers line up with runs/eval/8gb-e2b-q8 and 8gb-e4b-q4.
#
# NPU default candidates (Q4 GGUF stands in for RKLLM w4a16):
#   granite41-3b   IBM Granite 4.1 3B (2026-04, Apache-2.0). Llama + 4 scalar multipliers, which
#                  can be folded into the weights to convert as Llama for RKLLM.
#   lfm25-1b       Liquid LFM2.5-1.2B-Instruct (2026-01). Natively supported by RKLLM (Lfm2); small
#                  reference point.
# CPU escalate candidates (~6 GB budget, swapped in like Inkling on the 16 GB):
#   gemma4-e4b-qat Google Gemma 4 E4B QAT q4_0 (2026-06); our non-QAT E4B Q4_K_M is already measured
#   lfm25-8b-a1b   Liquid LFM2.5-8B-A1B (2026-05, MoE, ~1.5B active: fast on the Flipper's CPU)
#   granite41-8b   IBM Granite 4.1 8B Q4_0 (2026-04, dense: slower on device)
# 16 GB escalate candidate (added 2026-12-03, next to Inkling 2 Mini):
#   gemma4-26b-a4b Google Gemma 4 26B A4B MoE (Apache-2.0), Unsloth UD-IQ3_XXS 11.42 GB (Inkling: 11.66 GB)
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
BIN=tools/llama.cpp/build-vulkan/bin/llama-server
DIR=models/npu8-candidates
mkdir -p "$DIR"
declare -A REPO=([granite41-3b]=unsloth/granite-4.1-3b-GGUF:granite-4.1-3b-Q4_K_M.gguf
                 [lfm25-1b]=unsloth/LFM2.5-1.2B-Instruct-GGUF:LFM2.5-1.2B-Instruct-Q4_K_M.gguf
                 [gemma4-e4b-qat]=google/gemma-4-E4B-it-qat-q4_0-gguf:gemma-4-E4B_q4_0-it.gguf
                 [lfm25-8b-a1b]=unsloth/LFM2.5-8B-A1B-GGUF:LFM2.5-8B-A1B-UD-Q4_K_M.gguf
                 [granite41-8b]=unsloth/granite-4.1-8b-GGUF:granite-4.1-8b-Q4_0.gguf
                 [gemma4-26b-a4b]=unsloth/gemma-4-26B-A4B-it-GGUF:gemma-4-26B-A4B-it-UD-IQ3_XXS.gguf)
declare -A LOCAL=([gemma4-26b-a4b]=models/gemma-4-26B-A4B-it-gguf)  # already downloaded elsewhere
ORDER="granite41-3b lfm25-1b gemma4-e4b-qat gemma4-26b-a4b"  # user picked: both NPU models + Gemma E4B escalate; + 26B (16 GB)
port=8110
for name in $ORDER; do
  repo=${REPO[$name]%%:*}; file=${REPO[$name]#*:}
  [ -n "${LOCAL[$name]:-}" ] && [ -f "${LOCAL[$name]}/$file" ] && [ ! -e "$DIR/$file" ] && ln -s "$ROOT/${LOCAL[$name]}/$file" "$DIR/$file"
  [ -f "$DIR/$file" ] || envs/train/bin/hf download "$repo" "$file" --local-dir "$DIR" >/dev/null
  [ -f "$DIR/$file" ] || { echo "== $name: download failed"; continue; }
  [ -f "runs/eval/npu8-$name/report.json" ] && { echo "== $name: done already"; continue; }
  echo "== $name: memory at 32K (K q8_0 / V q4_0) ($(date +%H:%M))"
  bash scripts/measure_mem.sh "$DIR/$file" data/calib/mem_prompt.txt 32768 q8_0/q4_0 8096 || true
  echo "== $name: eval ($(date +%H:%M))"
  distrobox enter llmbuild -- "$ROOT/$BIN" -m "$ROOT/$DIR/$file" --jinja -dev none -t 8 -c 32768 \
    --parallel 4 --host 127.0.0.1 --port $port > "logs/srv_npu8_$name.log" 2>&1 &
  for _ in $(seq 1 120); do curl -sf "http://127.0.0.1:$port/health" >/dev/null && break; sleep 2; done
  envs/train/bin/python scripts/eval_harness.py --url "http://127.0.0.1:$port" --suite all \
    --tools-file data/gen/val150.jsonl --n 200 --workers 4 --max-tokens 1024 \
    --out "runs/eval/npu8-$name" || echo "eval failed for $name"
  pkill -f -- "--port $port" || true
  sleep 3
  port=$((port + 1))
done
for name in $ORDER; do
  echo "== $name"; python3 -c "import json;r=json.load(open('runs/eval/npu8-$name/report.json'));print(' kalibench',r['kalibench']['all']);print(' tools',r['tools']['overall'])" 2>/dev/null || echo " (no report)"
done
echo "ALL DONE"
exit 0
