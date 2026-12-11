#!/bin/bash
# Flung 8B (test only): grade its comparison answers with gpt-oss-120b, a judge that graded every other model, so the
# scores compare like for like. Runs on the Framework, whose bakeoff/out holds only flung-8b.jsonl. The Flung rows
# go to the Mac as judged/flung-by-gpt-oss-120b.jsonl (score.py reads every judged/*.jsonl); the answers also go to
# the Spark for its Laguna judge. Ends with "done flung-judge".
set -euo pipefail
cd ~/flipper-one-v02
PY=envs/train/bin/python
$PY scripts/v02/bakeoff/judge.py --judge gpt-oss-120b
$PY - <<'PYEOF'
import json
src = "data/v02/bakeoff/judged/gpt-oss-120b.jsonl"
rows = [l for l in open(src) if json.loads(l)["model"] == "flung-8b"]
open("data/v02/bakeoff/judged/flung-by-gpt-oss-120b.jsonl", "w").writelines(rows)
print(f"{len(rows)} Flung answers graded by gpt-oss-120b", flush=True)
PYEOF
$PY scripts/v02/stage.py push mac-host data/v02/bakeoff/judged/flung-by-gpt-oss-120b.jsonl
$PY scripts/v02/stage.py push spark data/v02/bakeoff/out/flung-8b.jsonl
echo "done flung-judge"
