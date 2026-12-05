#!/usr/bin/env bash
# Keep the on-device knowledge base (RAG) current.
#
#   scripts/update_knowledge.sh --pull   daily (flipper-kbdaily.timer): pull every source from upstream
#                                        (tldr-pages, Flipper One docs, Flipper Zero firmware -> CLI
#                                        reference, Flipper Devices' repos incl. new ones, the current
#                                        and previous year's NVD CVE feeds), then rebuild
#   scripts/update_knowledge.sh          hourly (flipper-kbwatch.timer): no network; rebuild only if a
#                                        source on disk changed since the last build (a new or edited
#                                        file under data/ref, a new NVD feed, a rebuilt Debian lab image)
#   scripts/update_knowledge.sh --force  rebuild regardless
#
# What counts as a source is the fingerprint below: when adding a new kind of source to
# scripts/build_knowledge.py, add its files to fingerprint() too, so edits to it trigger a rebuild.
# The database is rebuilt on a COPY and swapped in atomically, so a running generator never reads a
# half-built database (it keeps the old file open until its next restart). The previous build is
# kept as knowledge.prev.db. A lock keeps the daily and hourly runs from overlapping.
set -uo pipefail
cd "$(dirname "$0")/.."
mode=${1:-check}
log() { echo "[kb $(date '+%a %H:%M:%S')] $*"; }
PY="nice -n 19 envs/train/bin/python"
DB=data/knowledge/knowledge.db
NEW=data/knowledge/knowledge.new.db
STAMP=data/knowledge/.sources.sha1

exec 9>data/knowledge/.lock
flock -n 9 || { log "another update is running; skipping"; exit 0; }

fingerprint() {  # every input of build_knowledge.py (not the raw Flipper Zero transcripts)
  {
    find data/ref/tldr/pages data/ref/flipperone-docs data/ref/flipper-repos data/ref/flipperzero-site \
         data/ref/ham data/ref/code-docs data/raw/nvd -path '*/.git' -prune -o -type f -printf '%p %s %T@\n' 2>/dev/null
    stat -c '%n %s %Y' data/ref/flipper_zero_cli.md scripts/build_knowledge.py 2>/dev/null
    podman image inspect --format '{{.Id}}' localhost/flab-deb:latest 2>/dev/null   # man pages
  } | sort | sha1sum | cut -c1-40
}

pull() {  # shallow clones: fetch the newest commit and move to it
  local d=$1 before after
  before=$(git -C "$d" rev-parse --short HEAD 2>/dev/null) || return 0
  git -C "$d" fetch -q --depth 1 origin HEAD 2>/dev/null && git -C "$d" reset -q --hard FETCH_HEAD \
    || { log "fetch failed for $d (kept $before)"; return 0; }
  after=$(git -C "$d" rev-parse --short HEAD)
  [ "$before" != "$after" ] && log "updated $d: $before -> $after"
}

if [ "$mode" = --pull ]; then
  log "pulling sources"
  pull data/ref/tldr
  pull data/ref/flipperone-docs
  pull data/ref/flipperzero-firmware
  for d in data/ref/flipper-repos/*/ data/ref/code-docs/*/; do pull "${d%/}"; done
  $PY scripts/fetch_flipper_repos.py | tail -1        # clones repos that are new since last time
  year=$(date +%Y)
  for y in $((year - 1)) $year; do rm -f "data/raw/nvd/nvdcve-2.0-$y.json.gz"; done  # re-downloaded by the build
fi

# The CLI reference is derived from the firmware checkout: regenerate it, but only replace the file
# when its content changed (so an unchanged firmware doesn't look like a new source).
tmp=$(mktemp --suffix=.md)
if $PY scripts/extract_fz_cli.py data/ref/flipperzero-firmware "$tmp" >/dev/null 2>&1 && [ -s "$tmp" ] \
   && ! cmp -s "$tmp" data/ref/flipper_zero_cli.md; then
  mv "$tmp" data/ref/flipper_zero_cli.md && log "Flipper Zero CLI reference changed"
else
  rm -f "$tmp"
fi

if [ "$mode" = --status ]; then  # report only
  if [ -f "$STAMP" ] && [ "$(fingerprint)" = "$(cat "$STAMP")" ]; then echo "up to date"; else echo "sources changed: would rebuild"; fi
  exit 0
fi
if [ "$mode" = check ] && [ -f "$STAMP" ] && [ "$(fingerprint)" = "$(cat "$STAMP")" ] && [ -f "$DB" ]; then
  exit 0   # nothing changed since the last build (silent: runs every hour)
fi
[ "$mode" = check ] && log "sources changed since the last build"

log "rebuilding on a copy"
if [ -f "$DB" ]; then cp "$DB" "$NEW"; fi
$PY scripts/build_knowledge.py --out "$NEW" --sources tldr,man,fz,nvd,f1docs,f0site,repos,ham,ros,microros,langdocs | grep -vE '^\s*NVD [0-9]{4}' || true
# Sanity check before swapping: every source the current database has must still be there with at
# least 90% of its passages (a source that failed halfway would otherwise vanish silently).
if ! envs/train/bin/python - "$DB" "$NEW" <<'PYEOF'
import sqlite3, sys
def counts(p):
    try:
        return dict(sqlite3.connect(f"file:{p}?mode=ro", uri=True).execute(
            "SELECT source, count(*) FROM docs GROUP BY source").fetchall())
    except sqlite3.Error:
        return {}
old, new = counts(sys.argv[1]), counts(sys.argv[2])
bad = {s: (n, new.get(s, 0)) for s, n in old.items() if new.get(s, 0) < 0.9 * n}
if bad or not new:
    print("[kb] check failed (source: before -> after):", bad or "empty build", flush=True)
    sys.exit(1)
PYEOF
then
  log "build failed or lost passages; the current database is untouched"; rm -f "$NEW"; exit 1
fi
[ -f "$DB" ] && cp "$DB" data/knowledge/knowledge.prev.db
mv "$NEW" "$DB"
fingerprint > "$STAMP"
envs/train/bin/python - <<'EOF'
import sqlite3
db = sqlite3.connect("file:data/knowledge/knowledge.db?mode=ro", uri=True)
print("[kb] swapped in; passages per source:", dict(db.execute("SELECT source, count(*) FROM docs GROUP BY source").fetchall()), flush=True)
EOF
