"""FUK's folders, resolved through cuss.paths.

Import the constants from here instead of building `Path(__file__).parent...`
chains. Resolution order (env → cuss.toml → legacy in-repo → platform default)
is documented in cuss/paths.py; the legacy entries below are where a git
checkout kept things before, so existing installs carry on unchanged.

Env overrides: FUK_CONFIG_DIR, FUK_DATA_DIR, FUK_OUTPUTS_DIR, FUK_CACHE_DIR.
The values are resolved once at import, so set them before starting FUK.
"""

from __future__ import annotations

import sys
from pathlib import Path

PKG_DIR = Path(__file__).resolve().parent  # fuk/
REPO_DIR = PKG_DIR.parent

try:
    # Probe a real module, not just the name: after pulling the switch to the
    # cuss repo, git leaves the old in-repo cuss/ folder behind with its
    # (ignored) __pycache__, and Python imports that as an empty namespace
    # package called cuss, so `import cuss` alone succeeds and then
    # `cuss.paths` fails.
    import cuss.paths  # noqa: F401 — availability probe
except ImportError:
    # cuss is its own repo, vendored at fuk/vendor/cuss (`fuk vendor sync`)
    # and installed by `uv sync`. An environment built before that (a pip
    # venv) doesn't have it installed, but the vendored tree is right there.
    # First on the path, and any half-imported namespace `cuss` dropped, so
    # the vendored package wins over a stale folder.
    sys.path.insert(0, str(PKG_DIR / "vendor" / "cuss"))
    for _name in [m for m in sys.modules if m == "cuss" or m.startswith("cuss.")]:
        del sys.modules[_name]

# Re-exports: app code imports tools through fuk.paths (which carries the
# fallback above) rather than importing cuss directly.
from cuss.paths import AppPaths, ffmpeg, ffprobe, find_tool  # noqa: F401

UI_DIR = PKG_DIR / "ui"
VENDOR_DIR = PKG_DIR / "vendor"
TEMPLATES_DIR = PKG_DIR / "config_templates"
DIST_DIR = UI_DIR / "dist"

APP = AppPaths(
    "fuk",
    legacy={
        "config": PKG_DIR / "config",
        "data": UI_DIR / "data",
        "outputs": PKG_DIR / "outputs",
        "cache": PKG_DIR / "cache",
    },
)

CONFIG_DIR = APP.config_dir    # models.json, defaults*.json, tools/*.json
DATA_DIR = APP.data_dir        # UI state: tags, seeds, votes, perf history
OUTPUTS_DIR = APP.outputs_dir  # non-project generations, preprocess/postprocess
CACHE_DIR = APP.cache_dir      # project-less shot cache (DAMMIT reads this)


PLACEHOLDER_PREFIX = "/path/to/"  # what the shipped templates contain


def models_root() -> Path:
    """Where model weights live.

    defaults.json `models_root` (FUK's own setting, what every pipeline reads)
    → cuss.toml `models_dir` (shared with DAMMIT) → <cuss data>/models.
    `fuk setup` writes the same folder to both, and `fuk doctor` warns if they
    drift; once FUK's dozen defaults loaders are consolidated, cuss.toml
    becomes the only source.
    """
    import json

    from cuss import config
    from cuss.paths import shared_data_dir

    try:
        with open(CONFIG_DIR / "defaults.json", encoding="utf-8") as f:
            cfg = json.load(f)
        root = cfg.get("models_root") or cfg.get("paths", {}).get("models_root")
    except (OSError, ValueError):
        root = None
    if root and not str(root).startswith(PLACEHOLDER_PREFIX):
        return Path(root).expanduser()
    shared = config.get("models_dir")
    if shared:
        return Path(shared).expanduser()
    return shared_data_dir() / "models"


def ensure_dirs() -> None:
    """Create the writable folders. Config is created by `fuk setup`, not here:
    a missing config dir should fail loudly with a pointer to setup."""
    for d in (DATA_DIR, OUTPUTS_DIR, CACHE_DIR):
        d.mkdir(parents=True, exist_ok=True)
