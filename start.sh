#!/bin/bash
# Deprecated: use `fuk dev` (contributors) or `fuk run` (everyone else).
# Kept for one release so existing habits and docs keep working. Same flags:
#   ./start.sh [--lan] [--no-sage] [--attention IMPL]
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
VENV_DIR="${FUK_VENV:-venv}"
[ -x "$VENV_DIR/bin/python" ] || VENV_DIR=".venv"
[ -x "$VENV_DIR/bin/python" ] || { echo "No environment found. Run ./setup.sh first." >&2; exit 1; }

args=()
while [ $# -gt 0 ]; do
    case "$1" in
        --attention=*) args+=(--attention "${1#*=}") ;;
        -h|--help) exec "$VENV_DIR/bin/python" -m fuk.cli dev --help ;;
        *) args+=("$1") ;;
    esac
    shift
done
echo "→ start.sh now runs \`fuk dev\` (backend + Vite). For the built UI on one port: \`fuk run\`."
exec "$VENV_DIR/bin/python" -m fuk.cli dev "${args[@]}"
