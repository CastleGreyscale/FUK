#!/bin/sh
# FUK installer for Linux.
#
#   curl -LsSf https://github.com/CastleGreyscale/fuk/releases/latest/download/install.sh | sh
#
# Deliberately thin: it gets uv, the release and the Python environment in
# place, adds a `fuk` command and a menu entry, then hands over to
# `fuk setup`, where all the real install logic lives (in Python, shared with
# Windows and the future desktop app). Re-running it updates FUK.
#
# No root needed. Everything goes under your home folder:
#   ~/.local/share/cuss/apps/fuk/versions/<version>/   the app + its .venv
#   ~/.local/bin/fuk                                   launcher
#   ~/.config/cuss/, ~/.local/share/cuss/fuk/          settings, outputs (kept on update)
#
# Environment overrides:
#   FUK_VERSION=0.1.0     install this release instead of the latest
#   FUK_CUDA=cu126        torch build for NVIDIA drivers older than 580 (default: auto)
#   CUSS_INSTALL_ROOT=... where versions live
#   FUK_NO_SETUP=1        skip `fuk setup` at the end (CI, scripted installs)
#   FUK_ARCHIVE_URL=...   install from this archive instead of a GitHub release (testing)
#   FUK_NO_MODIFY_PATH=1  leave shell rc files alone (no PATH line for ~/.local/bin)

set -eu

REPO="CastleGreyscale/fuk"
INSTALLER_URL="https://github.com/$REPO/releases/latest/download/install.sh"
DATA_HOME="${XDG_DATA_HOME:-$HOME/.local/share}"
ROOT="${CUSS_INSTALL_ROOT:-$DATA_HOME/cuss/apps/fuk}"
BIN_DIR="$HOME/.local/bin"

say()  { printf '%s\n' "$*"; }
step() { printf '\033[36m→\033[0m %s\n' "$*"; }
ok()   { printf '\033[32m✓\033[0m %s\n' "$*"; }
die()  { printf '\033[31m✗\033[0m %s\n' "$*" >&2; exit 1; }

# ── Platform ─────────────────────────────────────────────────────────────────
[ "$(uname -s)" = "Linux" ] || die "This installer is for Linux. On Windows use install.ps1."
[ "$(uname -m)" = "x86_64" ] || die "FUK needs an x86_64 machine with an NVIDIA GPU."
command -v curl >/dev/null 2>&1 || die "curl is required."
command -v tar >/dev/null 2>&1 || die "tar is required."

# ── torch build ──────────────────────────────────────────────────────────────
# CUDA 13 wheels need driver 580+. Older drivers get the cu126 build; no GPU at
# all still installs (doctor will say why it can't render).
if [ -z "${FUK_CUDA:-}" ]; then
    FUK_CUDA="cu132"
    if command -v nvidia-smi >/dev/null 2>&1; then
        driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -n1 | cut -d. -f1)
        if [ -n "$driver" ] && [ "$driver" -lt 580 ] 2>/dev/null; then
            FUK_CUDA="cu126"
            say "NVIDIA driver $driver is older than 580: using the CUDA 12.6 build."
        fi
    else
        say "nvidia-smi not found. Installing anyway; install the NVIDIA driver before rendering."
    fi
fi
case "$FUK_CUDA" in cu132|cu126) ;; *) die "FUK_CUDA must be cu132 or cu126" ;; esac

# ── uv ───────────────────────────────────────────────────────────────────────
if command -v uv >/dev/null 2>&1; then
    UV="$(command -v uv)"
elif [ -x "$BIN_DIR/uv" ]; then
    UV="$BIN_DIR/uv"
else
    step "Installing uv (Python and package manager, astral.sh)"
    curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$BIN_DIR" sh >/dev/null
    UV="$BIN_DIR/uv"
fi
ok "uv: $("$UV" --version)"

# ── Release ──────────────────────────────────────────────────────────────────
if [ -n "${FUK_ARCHIVE_URL:-}" ]; then
    URL="$FUK_ARCHIVE_URL"   # testing: a local build (file:///.../fuk.tar.gz)
elif [ -n "${FUK_VERSION:-}" ]; then
    URL="https://github.com/$REPO/releases/download/v${FUK_VERSION#v}/fuk.tar.gz"
else
    URL="https://github.com/$REPO/releases/latest/download/fuk.tar.gz"
fi
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
step "Downloading FUK"
curl -fL --progress-bar "$URL" -o "$TMP/fuk.tar.gz" || die "Download failed: $URL"
mkdir -p "$TMP/x"
tar -xzf "$TMP/fuk.tar.gz" -C "$TMP/x"
SRC="$TMP/x/fuk"
[ -f "$SRC/pyproject.toml" ] || die "Unexpected archive layout."
VERSION=$(sed -n 's/^__version__ = "\(.*\)"/\1/p' "$SRC/fuk/__init__.py")
[ -n "$VERSION" ] || die "Couldn't read the version from the archive."

DEST="$ROOT/versions/$VERSION"
mkdir -p "$ROOT/versions"
if [ -d "$DEST" ]; then
    # Same version again (a repair, or a re-test of a local build): take the
    # new files, but keep the built environment and any downloaded tools.
    ok "FUK $VERSION is already installed; replacing its files, keeping its environment"
    [ -d "$DEST/.venv" ] && mv "$DEST/.venv" "$SRC/.venv"
    for keep in fuk/vendor/realesrgan-ncnn fuk/vendor/rife-ncnn fuk/vendor/TRELLIS_ENV fuk/vendor/TRELLIS2_ENV; do
        [ -d "$DEST/$keep" ] && [ ! -e "$SRC/$keep" ] && mv "$DEST/$keep" "$SRC/$keep"
    done
    rm -rf "$DEST"
fi
mv "$SRC" "$DEST"

# ── Environment ──────────────────────────────────────────────────────────────
# uv fetches Python 3.12 itself if needed and hardlinks wheels from its cache,
# so a second version (or DAMMIT) doesn't download torch again.
step "Building the Python environment (first install downloads ~6 GB of PyTorch/CUDA)"
(cd "$DEST" && "$UV" sync --frozen --extra "$FUK_CUDA" --no-progress) \
    || die "Environment build failed. Re-run the installer; completed downloads are cached."
ok "Environment ready"

cat > "$DEST/.cuss-install.json" <<EOF
{"app": "fuk", "version": "$VERSION", "install_root": "$ROOT", "cuda_extra": "$FUK_CUDA", "installer_url": "$INSTALLER_URL"}
EOF

# ── Launcher + menu entry ────────────────────────────────────────────────────
mkdir -p "$BIN_DIR"
cat > "$BIN_DIR/fuk" <<EOF
#!/bin/sh
# Written by the FUK installer. Points at the current version; updates rewrite it.
exec "$DEST/.venv/bin/fuk" "\$@"
EOF
chmod +x "$BIN_DIR/fuk"
printf '%s\n' "$VERSION" > "$ROOT/current"

APPS="$DATA_HOME/applications"
mkdir -p "$APPS"
# Icon copied out of the version folder so the menu entry survives updates.
cp "$DEST/fuk/assets/icon.png" "$ROOT/icon.png" 2>/dev/null || true
cat > "$APPS/fuk.desktop" <<EOF
[Desktop Entry]
Type=Application
Name=FUK
Comment=Local AI image and video generation (CUSS)
Exec=$BIN_DIR/fuk run
Terminal=true
Icon=$ROOT/icon.png
Categories=Graphics;AudioVideo;
EOF
ok "Installed FUK $VERSION — command: $BIN_DIR/fuk"

# Keep the previous version as a fallback; remove anything older.
ls -1t "$ROOT/versions" 2>/dev/null | tail -n +3 | while read -r old; do
    [ "$old" = "$VERSION" ] || rm -rf "$ROOT/versions/$old"
done

# Put ~/.local/bin on PATH for future shells. Many distros (Arch, Fedora's
# zsh, minimal installs) don't, and "command not found" right after an
# install is the worst first impression. Same approach as uv's installer:
# one guarded line per shell rc that exists. FUK_NO_MODIFY_PATH=1 opts out.
ON_PATH=0
case ":$PATH:" in *":$BIN_DIR:"*) ON_PATH=1 ;; esac
if [ "$ON_PATH" = 0 ] && [ "${FUK_NO_MODIFY_PATH:-0}" != "1" ]; then
    LINE="export PATH=\"$BIN_DIR:\$PATH\"  # added by the FUK installer"
    for rc in "$HOME/.bashrc" "$HOME/.zshrc" "$HOME/.profile"; do
        [ -f "$rc" ] || continue
        grep -qF "$BIN_DIR" "$rc" 2>/dev/null || printf '\n%s\n' "$LINE" >> "$rc"
    done
    # bash reads ~/.bashrc only for interactive non-login shells; make sure
    # there's at least one file when the user has none of them yet.
    [ -f "$HOME/.bashrc" ] || [ -f "$HOME/.zshrc" ] || [ -f "$HOME/.profile" ] \
        || printf '%s\n' "$LINE" > "$HOME/.profile"
    FISH_CONF="${XDG_CONFIG_HOME:-$HOME/.config}/fish/conf.d"
    if command -v fish >/dev/null 2>&1; then
        mkdir -p "$FISH_CONF"
        printf 'fish_add_path -g %s  # added by the FUK installer\n' "$BIN_DIR" > "$FISH_CONF/fuk.fish"
    fi
    say "Added $BIN_DIR to your PATH for new terminals. In this one, run:"
    say "  export PATH=\"$BIN_DIR:\$PATH\""
fi

# ── Setup ────────────────────────────────────────────────────────────────────
if [ "${FUK_NO_SETUP:-0}" != "1" ]; then
    # Under `curl | sh` stdin is this script, so prompts read from the terminal.
    if [ -t 1 ] && [ -r /dev/tty ]; then
        "$BIN_DIR/fuk" setup </dev/tty
    else
        "$BIN_DIR/fuk" setup --yes
    fi
fi
