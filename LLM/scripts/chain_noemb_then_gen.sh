#!/usr/bin/env bash
# One heavy job at a time: wait for quantsearch -> RKLLM export of Gemma 4 E2B without the
# embedding tables (8 GB NPU test) -> restart the teacher and resume genfull.
# The generator restarts whether or not the export succeeds; this script always exits 0 so
# jobctl's restart-on-failure never reruns it.
cd "$(dirname "$0")/.."
J=scripts/jobctl.sh
log() { echo "[chain $(date +%H:%M:%S)] $*"; }

while systemctl --user is-active --quiet flipper-quantsearch; do sleep 60; done
log "quantsearch finished"

if [ ! -f runs/rkllm-noemb/gemma-4-E2B-it_w4a16_RK3576_noemb.rkllm ]; then
  log "RKLLM export without embeddings: start"
  mkdir -p runs/rkllm-noemb
  RK_EXPORT_EMBEDDING=0 timeout 3h envs/rkllm/bin/python scripts/convert_e2b.py \
      models/gemma-4-E2B-it runs/rkllm-noemb >> logs/jobs/rkllm-noemb.log 2>&1
  log "RKLLM export exit code $? (see logs/jobs/rkllm-noemb.log)"
fi
ls -la runs/rkllm-noemb/ 2>/dev/null

log "restarting teacher"
$J start teacher -- tools/llama.cpp/build-vulkan/bin/llama-server \
  -m models/inkling-2-mini-gguf/Inkling-2-Mini-UD-Q8_K_XL.gguf --jinja -ngl 99 -c 147456 \
  --parallel 3 --host 127.0.0.1 --port 8090 -fa on || true
for _ in $(seq 1 60); do
  curl -sf http://127.0.0.1:8090/health >/dev/null && break
  sleep 10
done
log "teacher health: $(curl -s http://127.0.0.1:8090/health)"
$J start genfull -- envs/train/bin/python scripts/gen_tool_data.py --url http://127.0.0.1:8090 \
  --n 3000 --workers 3 --seed 100 --lab --effort medium --out data/gen/genfull.jsonl || true
log "genfull resumed"
exit 0
