#!/bin/bash
# Runs ON the Spark: Dory base model (same revision as the main machine) and Dory's llama.cpp (NVIDIA's PR
# branch at the pinned commit) built with CUDA for the GB10.
set -euo pipefail
cd ~/flipper-one-llm
HF_HUB_ENABLE_HF_TRANSFER=1 envs/train/bin/python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download("nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16", revision="ee517dd388a9b348890ae1e00dacc5eb4d0c750d",
                  local_dir="models/dory-1.0-4b")
print("downloaded Dory base")
PY
if [ ! -d tools/llama.cpp-dory/.git ]; then
  git clone --filter=blob:none https://github.com/brianchmielNV/llama.cpp tools/llama.cpp-dory
fi
git -C tools/llama.cpp-dory checkout -q ea9494b800d6cf0ddc09f2b6370c8e87f81113ee
git -C tools/llama.cpp-dory log -1 --format='llama.cpp-dory at %h %s'
cd tools/llama.cpp-dory
export PATH=/usr/local/cuda/bin:$PATH
cmake -B build-cuda -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=121 -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF \
      -DLLAMA_BUILD_EXAMPLES=OFF > /dev/null
cmake --build build-cuda -j 20 --target llama-quantize llama-imatrix llama-server llama-cli 2>&1 | tail -2
ls build-cuda/bin/
echo "done dory setup"
