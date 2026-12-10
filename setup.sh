#!/bin/bash
# FUK setup for a git checkout — contributors and the RunPod image.
# Everyone else: the one-line installer (install/install.sh, install/install.ps1).
#
# What this does (the 1700-line version it replaces did the same by hand):
#   1. uv (installed to ~/.local/bin if missing)
#   2. `fuk vendor sync`   pinned upstream trees + patches (fuk/vendor_manifest.toml)
#   3. `uv sync --frozen`  the exact locked environment (uv.lock), CUDA torch
#   4. `fuk setup`         configs from fuk/config_templates/, models folder, tools
#   5. frontend packages for `fuk dev`
#
# Environment:
#   FUK_VENV=venv            environment folder (default: venv, as before)
#   FUK_CUDA=cu126           torch build for drivers < 580 (FUK_TORCH_INDEX also accepted)
#   FUK_INSTALL_TRELLIS_ENV=1  also build the ~18 GB TRELLIS env (Linux, optional)
#   FUK_INSTALL_TRELLIS2_ENV=1 also build the ~20 GB TRELLIS.2 env (Linux, optional)
# Extra arguments go to `fuk setup` (e.g. --models-dir /data/models --no-tools).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
REPO="$PWD"

VENV="${FUK_VENV:-venv}"
case "$VENV" in /*) ;; *) VENV="$REPO/$VENV" ;; esac
CUDA="${FUK_CUDA:-${FUK_TORCH_INDEX:-cu132}}"
case "$CUDA" in cu132|cu126) ;; *) echo "FUK_CUDA must be cu132 or cu126 (got $CUDA)" >&2; exit 1 ;; esac
command -v nvidia-smi >/dev/null 2>&1 || echo "⚠  nvidia-smi not found — FUK needs an NVIDIA GPU to render."

# 1. uv
if command -v uv >/dev/null 2>&1; then UV="$(command -v uv)"
elif [ -x "$HOME/.local/bin/uv" ]; then UV="$HOME/.local/bin/uv"
else
    echo "→ Installing uv (astral.sh)"
    curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$HOME/.local/bin" sh >/dev/null
    UV="$HOME/.local/bin/uv"
fi

# 2. Vendor trees, cuss among them. The vendor command is stdlib-only, so it
# runs before cuss exists.
"$UV" run --no-project --python 3.12 python -m fuk.cli vendor sync

# 3. Environment. uv makes the venv match uv.lock exactly — packages installed
# into it by hand are removed. A venv built by the old pip-based setup.sh is
# converted in place.
if [ -f "$VENV/pyvenv.cfg" ] && ! grep -q '^uv = ' "$VENV/pyvenv.cfg"; then
    echo "→ ${VENV#$REPO/} was built by pip; uv will now make it match uv.lock exactly"
    echo "  (hand-installed extras such as tensorboard are removed)."
fi
UV_PROJECT_ENVIRONMENT="$VENV" "$UV" sync --frozen --extra "$CUDA" --extra dev

# 4. Configs. A checkout keeps them in-repo (fuk/config, fuk/ui/data) — the
# layout the RunPod image seeds its volume from. A symlinked fuk/config (a
# private data repo) is used as-is.
[ -e fuk/config ] || mkdir -p fuk/config
[ -e fuk/ui/data ] || mkdir -p fuk/ui/data
FUK_CONFIG_DIR="${FUK_CONFIG_DIR:-$REPO/fuk/config}" \
FUK_DATA_DIR="${FUK_DATA_DIR:-$REPO/fuk/ui/data}" \
FUK_SAM2_DIR="${FUK_SAM2_DIR:-$REPO/fuk/vendor/segment-anything-2/checkpoints}" \
    "$VENV/bin/fuk" setup "$@"

# 5. Frontend packages (for `fuk dev`; `fuk run` uses the built UI).
if command -v bun >/dev/null 2>&1; then (cd fuk/ui && bun install)
elif command -v npm >/dev/null 2>&1; then (cd fuk/ui && npm install)
else echo "⚠  bun/npm not found — needed only for \`fuk dev\` and building the UI."
fi

if [ "${FUK_INSTALL_TRELLIS_ENV:-0}" = "1" ] && [ ! -f fuk/vendor/TRELLIS_ENV/READY ]; then
    echo "→ Building the TRELLIS environment (~18 GB)"
    bash fuk/core/threed/install_trellis_env.sh || echo "⚠  TRELLIS env incomplete — single-image 3D stays unavailable."
fi
if [ "${FUK_INSTALL_TRELLIS2_ENV:-0}" = "1" ] && [ ! -f fuk/vendor/TRELLIS2_ENV/READY ]; then
    echo "→ Building the TRELLIS.2 environment (~20 GB)"
    bash fuk/core/threed/install_trellis2_env.sh || echo "⚠  TRELLIS.2 env incomplete — it stays unavailable (exit 2 means only the weights are missing)."
fi

echo ""
echo "Done. Start FUK with:  ${VENV#$REPO/}/bin/fuk dev   (or ./start.sh)"
