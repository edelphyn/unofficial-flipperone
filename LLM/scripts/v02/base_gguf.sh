#!/bin/bash
# Untouched base models as 4-bit GGUFs for eval_v02.py (data/v02/base-gguf/; names match llm_server's base-* entries).
# Converted from the original weights with the same llama.cpp as the fine-tunes (Dory with its own build).
#   scripts/v02/base_gguf.sh lfm25 lfm3 gemma-e2b gemma-e4b granite dory
set -uo pipefail
cd ~/flipper-one-v02
L=~/flipper-one-llm
OUT=data/v02/base-gguf; mkdir -p $OUT logs
declare -A SRC=([lfm25]=lfm2.5-1.2b [lfm3]=lfm3-1.7b [gemma-e2b]=gemma-4-E2B-it [gemma-e4b]=gemma-4-E4B-it [granite]=granite-4.2-8b [dory]=dory-1.0-4b)
box() { if command -v distrobox >/dev/null && distrobox list 2>/dev/null | grep -q " llmcuda "; then distrobox enter llmcuda -- "$@"; else "$@"; fi; }
for m in "$@"; do
  q=$OUT/$m-Q4_K_M.gguf
  [ -s "$q" ] && { echo "[base] $m: already there"; continue; }
  LC=$L/tools/llama.cpp; [ $m = dory ] && LC=$L/tools/llama.cpp-dory
  QB=; for b in build-cuda build-vulkan build-cpu; do [ -x $LC/$b/bin/llama-quantize ] && { QB=$LC/$b/bin/llama-quantize; break; }; done
  echo "[base] $m: converting ${SRC[$m]}"
  PYTHONPATH=$LC/gguf-py $L/envs/train/bin/python $LC/convert_hf_to_gguf.py $L/models/${SRC[$m]} --outtype bf16 \
      --outfile $OUT/$m-BF16.gguf > logs/base-$m-convert.log 2>&1 || { echo "[base] $m: convert FAILED (logs/base-$m-convert.log)"; continue; }
  box $QB $OUT/$m-BF16.gguf $q Q4_K_M > logs/base-$m-quant.log 2>&1 || { echo "[base] $m: quantize FAILED"; continue; }
  rm -f $OUT/$m-BF16.gguf
  echo "[base] $m: $(du -h $q | cut -f1)"
done
# the larger bases already exist as GGUF (the sizes the 16 GB tier ships)
for f in $L/models/gpt-oss-20b-gguf/gpt-oss-20b-MXFP4.gguf $L/models/inkling-2-mini-gguf/Inkling-2-Mini-UD-IQ3_XXS.gguf \
         $L/models/gemma-4-26B-A4B-it-gguf/gemma-4-26B-A4B-it-UD-IQ3_XXS.gguf; do
  [ -f "$f" ] && ln -sf "$f" $OUT/ 2>/dev/null
done
ls -la $OUT
echo "done base"
