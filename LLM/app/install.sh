#!/bin/sh
# Delphyn installer for Linux and macOS: sets up everything, then lets you pick models.
#   curl -LsSf https://raw.githubusercontent.com/Ethereal-Delphyn-Development/unofficial-flipperone/LLM/LLM/app/install.sh | sh
# Everything goes in ~/.delphyn (or $DELPHYN_HOME); nothing needs admin rights.
# Afterwards:  delphyn start   (chat)   delphyn stop   delphyn check   delphyn --help
set -eu

BASE="https://raw.githubusercontent.com/Ethereal-Delphyn-Development/unofficial-flipperone/LLM/LLM/app"
D="${DELPHYN_HOME:-$HOME/.delphyn}"
mkdir -p "$D/bin"

fetch() {  # url dest
    if command -v curl >/dev/null 2>&1; then curl -fLsS "$1" -o "$2"
    elif command -v wget >/dev/null 2>&1; then wget -q "$1" -O "$2"
    else echo "Please install curl or wget first." >&2; exit 1; fi
}

if [ ! -x "$D/bin/uv" ]; then
    echo "Installing uv (runs Python for Delphyn, kept inside $D)..."
    fetch https://astral.sh/uv/install.sh "$D/bin/uv-install.sh"
    UV_INSTALL_DIR="$D/bin" UV_NO_MODIFY_PATH=1 INSTALLER_NO_MODIFY_PATH=1 sh "$D/bin/uv-install.sh" >/dev/null
    rm -f "$D/bin/uv-install.sh"
fi

if [ -n "${DELPHYN_SRC:-}" ]; then cp "$DELPHYN_SRC" "$D/delphyn.py"   # local copy (testing)
else fetch "$BASE/delphyn.py" "$D/delphyn.py"; fi

export UV_PYTHON_INSTALL_DIR="$D/python" UV_CACHE_DIR="$D/cache/uv"
# Re-attach the keyboard when piped from curl, so the model picker can ask questions.
if [ ! -t 0 ] && (exec </dev/tty) 2>/dev/null; then exec "$D/bin/uv" run --quiet --python 3.13 --script "$D/delphyn.py" setup "$@" </dev/tty; fi
exec "$D/bin/uv" run --quiet --python 3.13 --script "$D/delphyn.py" setup "$@"
