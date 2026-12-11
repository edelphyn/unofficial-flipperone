#!/usr/bin/env bash
# Flung 8B test-only comparison (v0.2, user 2026-12-11): builds llama.cpp with the community Flung patch,
# downloads Black Forest Labs' original weights (not the abliterated community GGUFs) and makes the GGUFs.
# Runs on the Framework: CUDA build inside the llmcuda container (8 GB card), CPU build for speed tests.
#   llama.cpp 0a06981 + llama.cpp-flung.patch (pinned revision, checked by SHA-256)
#   models/flung-8b (HF original) -> models/flung-8b-gguf/flung-8b-{BF16,Q8_0,Q4_K_M,Q3_K_M}.gguf
# Ends with "done flung-setup".
set -euo pipefail
LLM=$HOME/flipper-one-llm
V02=$HOME/flipper-one-v02
SRC=$LLM/tools/llama.cpp-flung
LLAMA_SHA=0a06981
PATCH_REPO=therealluro/Luro-FLUNG-8B-Heretic-GGUF
PATCH_REV=f2ea354102aa4dd6c5897705cc58870ecbf0503d
PATCH_SHA256=97f46fe9f619d2db5138570dcfe50aa20ec94889258ac2eeb651c79b0d02ade5
MODEL_REPO=black-forest-labs/flung-8b
MODEL_REV=38e2406e4850e04e78f2032a7ad4c07e57ce81fe
HF_DIR=$LLM/models/flung-8b
OUT=$LLM/models/flung-8b-gguf
CT="distrobox enter llmcuda --"

if [ ! -f "$SRC/.flung-patched" ]; then
    echo "[flung] llama.cpp $LLAMA_SHA + Flung patch"
    rm -rf "$SRC"
    git clone -q https://github.com/ggml-org/llama.cpp "$SRC"
    git -C "$SRC" checkout -q "$LLAMA_SHA"
    curl -sfL "https://huggingface.co/$PATCH_REPO/resolve/$PATCH_REV/llama.cpp-flung.patch" -o "$SRC/flung.patch"
    echo "$PATCH_SHA256  $SRC/flung.patch" | sha256sum -c -
    git -C "$SRC" apply flung.patch
    touch "$SRC/.flung-patched"
fi
T="llama-flung-cli llama-flung-server llama-quantize"
if [ ! -x "$SRC/build-cuda/bin/llama-flung-server" ]; then
    echo "[flung] CUDA build (llmcuda container)"
    $CT cmake -S "$SRC" -B "$SRC/build-cuda" -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DLLAMA_CURL=OFF > /dev/null
    $CT cmake --build "$SRC/build-cuda" -j 16 --target $T 2>&1 | grep -v -E '^\[ *[0-9]+%\]' || true
fi
if [ ! -x "$SRC/build-cpu/bin/llama-flung-cli" ]; then
    echo "[flung] CPU build (native)"
    $CT cmake -S "$SRC" -B "$SRC/build-cpu" -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DLLAMA_CURL=OFF > /dev/null
    $CT cmake --build "$SRC/build-cpu" -j 16 --target $T 2>&1 | grep -v -E '^\[ *[0-9]+%\]' || true
fi
test -x "$SRC/build-cuda/bin/llama-flung-server" && test -x "$SRC/build-cpu/bin/llama-flung-cli"

echo "[flung] download $MODEL_REPO @ ${MODEL_REV:0:8} (about 18 GB)"
$V02/envs/train/bin/python -c "
from huggingface_hub import snapshot_download
snapshot_download('$MODEL_REPO', revision='$MODEL_REV', local_dir='$HF_DIR',
                  allow_patterns=['*.json', '*.safetensors', '*.txt', 'LICENSE', 'NOTICE_TOKENIZER', 'README.md'])"
mkdir -p "$OUT"
if [ ! -s "$OUT/flung-8b-BF16.gguf" ]; then
    echo "[flung] convert to GGUF (BF16)"
    (cd "$SRC" && PYTHONPATH="$SRC/gguf-py" $V02/envs/train/bin/python convert_hf_to_gguf.py "$HF_DIR" \
        --outtype bf16 --outfile "$OUT/flung-8b-BF16.gguf.part") && mv "$OUT/flung-8b-BF16.gguf.part" "$OUT/flung-8b-BF16.gguf"
fi
for q in Q8_0 Q4_K_M Q3_K_M; do
    if [ ! -s "$OUT/flung-8b-$q.gguf" ]; then
        echo "[flung] quantize $q"
        "$SRC/build-cpu/bin/llama-quantize" "$OUT/flung-8b-BF16.gguf" "$OUT/flung-8b-$q.gguf.part" $q | tail -2
        mv "$OUT/flung-8b-$q.gguf.part" "$OUT/flung-8b-$q.gguf"
    fi
done
ls -la "$OUT"
echo "[flung] smoke test (CUDA, Q8_0)"
$CT "$SRC/build-cuda/bin/llama-flung-cli" -m "$OUT/flung-8b-Q8_0.gguf" -n 128 -v \
    -p "In one sentence: what does the Linux command 'ss -tlnp' show?" 2>&1 | tail -15
echo "done flung-setup"
