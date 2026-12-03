#!/usr/bin/env bash
# Laguna S 2.1 trial (one heavy job at a time: Inkling teacher + generator are paused meanwhile).
#   1. wait for the download (job dllaguna)
#   2. stop genfull + Inkling teacher
#   3. serve Laguna on :8091 (3 slots), measure speed and memory
#   4. validate 100 random Inkling samples (scripts/validate_samples.py, thinking on)
#   5. A/B: 30 of the same prompts with Laguna as teacher (scripts/laguna_ab.py), then validate those too
#   6. stop Laguna, restart Inkling teacher + genfull (always, even if a step fails)
cd "$(dirname "$0")/.."
J=scripts/jobctl.sh
log() { echo "[trial $(date +%H:%M:%S)] $*"; }
MODEL=models/laguna-s-2.1-gguf/UD-IQ4_XS/Laguna-S-2.1-UD-IQ4_XS-00001-of-00003.gguf
OUT=runs/validate
mkdir -p "$OUT"

restart_inkling() {
  log "stopping Laguna, restarting Inkling teacher + genfull"
  for p in $(pgrep -x llama-server); do tr '\0' ' ' < /proc/$p/cmdline | grep -q -- "--port 8091" && kill "$p"; done
  sleep 10
  $J start teacher -- tools/llama.cpp/build-vulkan/bin/llama-server \
    -m models/inkling-2-mini-gguf/Inkling-2-Mini-UD-Q8_K_XL.gguf --jinja -ngl 99 -c 147456 \
    --parallel 3 --host 127.0.0.1 --port 8090 -fa on || true
  for _ in $(seq 1 90); do curl -sf http://127.0.0.1:8090/health >/dev/null && break; sleep 10; done
  $J start genfull -- envs/train/bin/python scripts/gen_tool_data.py --url http://127.0.0.1:8090 \
    --n 3000 --workers 3 --seed 100 --lab --effort medium --out data/gen/genfull.jsonl || true
  log "Inkling + genfull back"
}
trap restart_inkling EXIT

while systemctl --user is-active --quiet flipper-dllaguna; do sleep 60; done
[ -f "$MODEL" ] && [ -f "${MODEL/00001/00003}" ] || { log "Laguna files missing, abort"; exit 0; }
log "download done; pausing Inkling"
$J stop genfull || true
$J stop teacher || true
sleep 10

log "starting Laguna"
tools/llama.cpp/build-vulkan/bin/llama-server -m "$MODEL" --jinja -ngl 99 -c 98304 --parallel 3 \
  --host 127.0.0.1 --port 8091 -fa on > logs/srv_laguna.log 2>&1 &
for _ in $(seq 1 180); do curl -sf http://127.0.0.1:8091/health >/dev/null && break; sleep 5; done
curl -sf http://127.0.0.1:8091/health >/dev/null || { log "Laguna failed to start (see logs/srv_laguna.log)"; tail -20 logs/srv_laguna.log; exit 0; }
log "Laguna up; GTT used $(( $(cat /sys/class/drm/card0/device/mem_info_gtt_used)/1024/1024/1024 )) GiB; $(free -g | awk '/Mem:/{print "RAM available " $7 " GiB"}')"
envs/train/bin/python - <<'EOF'
import json, time, urllib.request
body = {"messages": [{"role": "user", "content": "Explain in about 200 words how WPA2 4-way handshake capture works and what a PMKID is."}],
        "max_tokens": 400, "temperature": 0.3, "chat_template_kwargs": {"enable_thinking": False}}
t = time.time()
r = json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8091/v1/chat/completions",
    json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=600))
tm = r.get("timings", {})
print(f"[trial] speed: prompt {tm.get('prompt_per_second', 0):.0f} tok/s, generation {tm.get('predicted_per_second', 0):.1f} tok/s (single stream), {time.time()-t:.0f} s total", flush=True)
EOF

log "validating 100 Inkling samples"
envs/train/bin/python scripts/validate_samples.py --url http://127.0.0.1:8091 --in data/gen/genfull.jsonl \
  --n 100 --thinking --out "$OUT/genfull-sample100.jsonl" || log "validation step failed"
log "A/B: 30 prompts with Laguna as teacher"
envs/train/bin/python scripts/laguna_ab.py --url http://127.0.0.1:8091 --n 30 --out "$OUT/ab_laguna.jsonl" || log "A/B step failed"
envs/train/bin/python - <<'EOF'
import json
rows = [json.loads(l) for l in open("runs/validate/ab_laguna.jsonl")]
ok = [r for r in rows if "messages" in r]
with open("runs/validate/ab_laguna_ok.jsonl", "w") as f:
    for r in ok:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
src = {r["source_id"] for r in rows}
with open("runs/validate/ab_inkling.jsonl", "w") as f:
    for l in open("data/gen/genfull.jsonl"):
        r = json.loads(l)
        if r["id"] in src:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"[trial] A/B accepted {len(ok)}/{len(rows)}", flush=True)
EOF
log "validating both sides of the A/B"
envs/train/bin/python scripts/validate_samples.py --url http://127.0.0.1:8091 --in "$OUT/ab_inkling.jsonl" \
  --thinking --out "$OUT/ab_inkling.verdicts.jsonl" || true
envs/train/bin/python scripts/validate_samples.py --url http://127.0.0.1:8091 --in "$OUT/ab_laguna_ok.jsonl" \
  --thinking --out "$OUT/ab_laguna.verdicts.jsonl" || true
log "TRIAL DONE"
exit 0
