#!/bin/bash
# Deprecated: use `fuk models list` / `fuk models get <key>` (or Utilities → Models).
# Kept for one release; downloads every enabled model, as before.
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$SCRIPT_DIR"
VENV_DIR="${FUK_VENV:-venv}"
[ -x "$VENV_DIR/bin/python" ] || VENV_DIR=".venv"
[ -x "$VENV_DIR/bin/python" ] || { echo "No environment found. Run ./setup.sh first." >&2; exit 1; }
echo "→ download_models.sh now runs \`fuk models get --all-enabled\`."
exec "$VENV_DIR/bin/python" -m fuk.cli models get --all-enabled "$@"
