#!/bin/bash
# Runs ON a worker machine: uv + a CUDA training env matching this project's package versions. Everything stays in ~/flipper-one-llm.
set -euo pipefail
cd ~/flipper-one-llm
export UV_CACHE_DIR=$PWD/.cache/uv UV_PYTHON_INSTALL_DIR=$PWD/.python HF_HUB_DISABLE_TELEMETRY=1
if [ ! -x bin/uv ]; then
  curl -LsSf https://astral.sh/uv/install.sh -o bin/uv-install.sh
  UV_INSTALL_DIR=$PWD/bin UV_NO_MODIFY_PATH=1 sh bin/uv-install.sh; rm bin/uv-install.sh
fi
[ -d envs/train ] || bin/uv venv --python 3.12 envs/train
# TORCH_INDEX: cu128 (RTX 50-series laptop) or cu130 (GB10 Spark, ARM)
bin/uv pip install --python envs/train/bin/python --index-url https://download.pytorch.org/whl/${TORCH_INDEX:-cu128} torch
bin/uv pip install --python envs/train/bin/python transformers==5.24.1 peft==0.22.0 accelerate==1.16.0 \
    datasets==5.2.0 huggingface_hub==2.5.0 hf_transfer sentencepiece protobuf pyyaml
envs/train/bin/python - <<'PY'
import torch
print("torch", torch.__version__, "cuda", torch.version.cuda, "gpu", torch.cuda.get_device_name(0),
      "capability", torch.cuda.get_device_capability(0))
x = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16); print("matmul ok", float((x @ x).float().mean()) == float((x @ x).float().mean()))
PY
# base models are downloaded per machine when models are assigned to it (scripts/remote/get_models.sh)
echo "done setup"
