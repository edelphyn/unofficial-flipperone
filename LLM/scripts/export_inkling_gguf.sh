#!/usr/bin/env bash
# Export a merged Inkling 2 Mini checkpoint (original format, from merge_inkling.py) to GGUF
# for the Flipper One CPU: BF16/NVFP4 GGUF -> importance matrix -> IQ3_XXS (+ IQ2_XXS fallback).
#
#   bash scripts/export_inkling_gguf.sh models/inkling-2-mini-sft data/sft/calib_inkling.txt out/inkling
#
# --outtype auto keeps the NVFP4 experts as NVFP4 (conversion/inkling2.py, GUESSED ftype),
# so the expert weights are never round-tripped through bf16 before quantization.
# llama.cpp tools: whichever build the machine has (Vulkan on the Z13, CUDA on the Spark).
set -euo pipefail
SRC=${1:?merged checkpoint dir}
CALIB=${2:?calibration text file (in-domain conversations, rendered)}
OUT=${3:?output prefix, e.g. out/inkling}
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LC="$ROOT/tools/llama.cpp"
BIN=; for b in build-vulkan build-cuda build-metal build-cpu; do [ -x "$LC/$b/bin/llama-quantize" ] && { BIN="$LC/$b/bin"; break; }; done
# the tools run inside the llmbuild distrobox where there is one (no compiler on the SteamOS host); elsewhere (the
# Spark: CUDA build) directly
BOX=(); if command -v distrobox >/dev/null && distrobox list 2>/dev/null | grep -q " llmbuild "; then BOX=(distrobox enter llmbuild --); fi
PY="$ROOT/envs/train/bin/python"
mkdir -p "$(dirname "$OUT")"
BASE_GGUF="$OUT-base.gguf"

echo "== 1/4 convert (experts stay NVFP4)"
PYTHONPATH="$LC/gguf-py" "$PY" "$LC/convert_hf_to_gguf.py" "$SRC" --outtype auto --outfile "$BASE_GGUF"

echo "== 2/4 importance matrix from in-domain text"
"${BOX[@]}" "$BIN/llama-imatrix" -m "$BASE_GGUF" -f "$CALIB" -o "$OUT-imatrix.gguf" \
  -ngl 99 -c 4096 --chunks 400

for Q in IQ3_XXS IQ2_XXS; do
  echo "== 3/4 quantize $Q"
  # --allow-requantize: the NVFP4 experts dequantize exactly, so this equals quantizing from bf16 (the
  # original checkpoint is NVFP4 too); without it llama-quantize stops at the first expert tensor.
  # Written under .part and renamed only on success, so a failed run never leaves a usable-looking file.
  rm -f "$OUT-$Q.gguf.part"
  "${BOX[@]}" "$BIN/llama-quantize" --allow-requantize --imatrix "$OUT-imatrix.gguf" \
    "$BASE_GGUF" "$OUT-$Q.gguf.part" "$Q"
  mv "$OUT-$Q.gguf.part" "$OUT-$Q.gguf"
done

echo "== 4/4 sanity: perplexity on the calibration text (lower is better; compare to stock)"
for Q in IQ3_XXS IQ2_XXS; do
  "${BOX[@]}" "$BIN/llama-perplexity" -m "$OUT-$Q.gguf" -f "$CALIB" -ngl 99 \
    -c 4096 --chunks 50 2>&1 | grep -E "Final estimate|PPL" | tail -1 | sed "s/^/$Q: /"
done
ls -la "$OUT"-*.gguf
