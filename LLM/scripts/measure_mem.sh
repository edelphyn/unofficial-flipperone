#!/usr/bin/env bash
# KVTYPE is one type for K and V (q8_0) or K/V separately (q8_0/q4_0).
# Peak RAM of a GGUF the way the Flipper One runs it: CPU only, whole model read into RAM
# (no mmap), a real tool-heavy prompt, then generation. Reports the process peak RSS (VmHWM).
#
#   bash scripts/measure_mem.sh MODEL.gguf PROMPT.txt CTX KVTYPE [PORT]
#   e.g. bash scripts/measure_mem.sh models/inkling-2-mini-gguf/Inkling-2-Mini-UD-IQ3_XXS.gguf p.txt 16384 f16
set -euo pipefail
MODEL=$1; PROMPT=$2; CTX=$3; KV=$4; PORT=${5:-8095}
KT=${KV%%/*}; VT=${KV##*/}
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="$ROOT/tools/llama.cpp/build-vulkan/bin/llama-server"
LOG=$(mktemp)
distrobox enter llmbuild -- "$BIN" -m "$(realpath "$MODEL")" -lm none -dev none -t 8 -c "$CTX" \
  -ctk "$KT" -ctv "$VT" -fa on --parallel 1 --host 127.0.0.1 --port "$PORT" >"$LOG" 2>&1 &
for _ in $(seq 1 600); do curl -sf "http://127.0.0.1:$PORT/health" >/dev/null && break; sleep 1; done
PID=$(pgrep -n -x llama-server)
idle=$(awk '/VmRSS/{print $2}' /proc/$PID/status)
python3 - "$PROMPT" "$PORT" <<'EOF'
import json, sys, urllib.request
p = open(sys.argv[1]).read()
body = {"prompt": p, "n_predict": 128, "temperature": 0, "cache_prompt": False}
r = json.load(urllib.request.urlopen(urllib.request.Request(
    f"http://127.0.0.1:{sys.argv[2]}/completion", json.dumps(body).encode(),
    {"Content-Type": "application/json"}), timeout=3600))
t = r.get("timings", {})
print(f"prompt {t.get('prompt_n')} tok @ {t.get('prompt_per_second', 0):.1f} tok/s, "
      f"gen {t.get('predicted_n')} tok @ {t.get('predicted_per_second', 0):.1f} tok/s (Z13 CPU, not Flipper)")
EOF
peak=$(awk '/VmHWM/{print $2}' /proc/$PID/status)
kill "$PID"; wait 2>/dev/null || true
python3 -c "import sys,os; m,c,k,i,p=sys.argv[1:]; print(f'{os.path.basename(m)} ctx={c} kv={k} | file {os.path.getsize(m)/1e9:.2f} GB | RSS after load {int(i)*1024/1e9:.2f} GB | PEAK {int(p)*1024/1e9:.2f} GB')" \
  "$MODEL" "$CTX" "$KV" "$idle" "$peak"
grep -E "KV self size|CPU compute buffer|KV buffer size|SWA" "$LOG" | sed 's/^/   /' | head -6
rm -f "$LOG"
