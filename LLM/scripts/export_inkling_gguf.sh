#!/usr/bin/env bash
# Export a merged Inkling 2 Mini checkpoint (original format, from merge_inkling.py) to GGUF
# for the Flipper One CPU: BF16/NVFP4 GGUF -> importance matrix -> IQ3_XXS (+ IQ2_XXS fallback).
#
#   bash scripts/export_inkling_gguf.sh models/inkling-2-mini-sft data/sft/calib_inkling.txt out/inkling
#
# --outtype auto keeps the NVFP4 experts as NVFP4 (conversion/inkling2.py, GUESSED ftype),
# so the expert weights are never round-tripped through bf16 before quantization.
# Builds run inside the llmbuild distrobox (no compiler on the SteamOS host).
set -euo pipefail
SRC=${1:?merged checkpoint dir}
CALIB=${2:?calibration text file (in-domain conversations, rendered)}
OUT=${3:?output prefix, e.g. out/inkling}
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LC="$ROOT/tools/llama.cpp"
BIN="$LC/build-vulkan/bin"
PY="$ROOT/envs/train/bin/python"
mkdir -p "$(dirname "$OUT")"
BASE_GGUF="$OUT-base.gguf"

echo "== 1/4 convert (experts stay NVFP4)"
PYTHONPATH="$LC/gguf-py" "$PY" "$LC/convert_hf_to_gguf.py" "$SRC" --outtype auto --outfile "$BASE_GGUF"

echo "== 2/4 importance matrix from in-domain text"
distrobox enter llmbuild -- "$BIN/llama-imatrix" -m "$BASE_GGUF" -f "$CALIB" -o "$OUT-imatrix.gguf" \
  -ngl 99 -c 4096 --chunks 400

for Q in IQ3_XXS IQ2_XXS; do
  echo "== 3/4 quantize $Q"
  distrobox enter llmbuild -- "$BIN/llama-quantize" --imatrix "$OUT-imatrix.gguf" \
    "$BASE_GGUF" "$OUT-$Q.gguf" "$Q"
done

echo "== 4/4 sanity: perplexity on the calibration text (lower is better; compare to stock)"
for Q in IQ3_XXS IQ2_XXS; do
  distrobox enter llmbuild -- "$BIN/llama-perplexity" -m "$OUT-$Q.gguf" -f "$CALIB" -ngl 99 \
    -c 4096 --chunks 50 2>&1 | grep -E "Final estimate|PPL" | tail -1 | sed "s/^/$Q: /"
done
ls -la "$OUT"-*.gguf
