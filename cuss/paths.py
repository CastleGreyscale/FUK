"""Where CUSS apps keep things on disk.

Every folder an app uses resolves through here, in this order:

1. An environment variable (`FUK_CONFIG_DIR`, `DAMMIT_DATA_DIR`, ...). Tests,
   pods and throwaway servers use this — same convention DAMMIT already had.
2. `cuss.toml` → `[apps.<app>] <kind>_dir`. What `<app> setup` writes, and
   what sibling apps read to find each other's folders.
3. A *legacy* in-repo folder, if it already holds data. Existing git-checkout
   installs (fuk/config, fuk/ui/data, fuk/outputs, fuk/cache) keep working
   with zero migration; fresh installs never have these, so they skip it.
4. The platform default:

   =========  ===============================  ===================================
   kind       Linux                            Windows
   =========  ===============================  ===================================
   config     ~/.config/cuss/<app>             %APPDATA%\\cuss\\<app>
   data       ~/.local/share/cuss/<app>/data   %LOCALAPPDATA%\\cuss\\<app>\\data
   outputs    ~/.local/share/cuss/<app>/outputs
   cache      ~/.local/share/cuss/<app>/cache
   =========  ===============================  ===================================

Shared (not per-app) roots: `shared_config_dir()` holds cuss.toml,
`bin_dir()` holds downloaded tools (ffmpeg, ncnn), `apps_dir()` holds
installed app trees made by the bootstrap installer.
"""

from __future__ import annotations

import os
import shutil
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import platformdirs

KINDS = ("config", "data", "outputs", "cache")


def _env_path(name: str) -> Path | None:
    value = os.environ.get(name, "").strip()
    return Path(value).expanduser() if value else None


def shared_config_dir() -> Path:
    """~/.config/cuss · %APPDATA%\\cuss (roaming: settings follow the user)."""
    return _env_path("CUSS_CONFIG_DIR") or Path(
        platformdirs.user_config_dir("cuss", appauthor=False, roaming=True)
    )


def shared_data_dir() -> Path:
    """~/.local/share/cuss · %LOCALAPPDATA%\\cuss (local: outputs are big)."""
    return _env_path("CUSS_DATA_DIR") or Path(
        platformdirs.user_data_dir("cuss", appauthor=False, roaming=False)
    )


def bin_dir() -> Path:
    return shared_data_dir() / "bin"


def apps_dir() -> Path:
    return shared_data_dir() / "apps"


@dataclass
class AppPaths:
    """Folder resolution for one app.

    `legacy` maps a kind to the in-repo folder an older install used. A legacy
    folder only wins when it already has content (for config: a models.json or
    defaults.json), so an empty leftover directory doesn't pin a fresh install
    to the source tree.
    """

    app: str
    legacy: Mapping[str, Path] = field(default_factory=dict)

    def resolve(self, kind: str) -> Path:
        path, _source = self.resolve_with_source(kind)
        return path

    def resolve_with_source(self, kind: str) -> tuple[Path, str]:
        """(path, where it came from) — `doctor` reports the source."""
        if kind not in KINDS:
            raise ValueError(f"unknown folder kind {kind!r}; expected one of {KINDS}")

        env = _env_path(f"{self.app.upper()}_{kind.upper()}_DIR")
        if env:
            return env, "env"

        from cuss import config  # local: config imports this module

        configured = config.get(f"apps.{self.app}.{kind}_dir")
        if configured:
            return Path(configured).expanduser(), "cuss.toml"

        legacy = self.legacy.get(kind)
        if legacy is not None and _has_content(legacy, kind):
            return legacy, "legacy"

        return self.default(kind), "default"

    def default(self, kind: str) -> Path:
        if kind == "config":
            return shared_config_dir() / self.app
        return shared_data_dir() / self.app / kind

    @property
    def config_dir(self) -> Path:
        return self.resolve("config")

    @property
    def data_dir(self) -> Path:
        return self.resolve("data")

    @property
    def outputs_dir(self) -> Path:
        return self.resolve("outputs")

    @property
    def cache_dir(self) -> Path:
        return self.resolve("cache")


def _has_content(path: Path, kind: str) -> bool:
    try:
        if not path.is_dir():
            return False
        if kind == "config":
            return (path / "models.json").is_file() or (path / "defaults.json").is_file()
        return any(path.iterdir())
    except OSError:
        return False


# ── External tools ───────────────────────────────────────────────────────────

_EXE = ".exe" if sys.platform == "win32" else ""


def find_tool(name: str) -> str | None:
    """Locate an external binary (ffmpeg, ffprobe, ...).

    Order: `CUSS_<NAME>` env → cuss.toml `[tools] <name>` → CUSS bin dir
    (where `setup` downloads it) → PATH → for ffmpeg only, the binary bundled
    with the imageio-ffmpeg wheel (no ffprobe there, hence ffmpeg only).
    Returns None when nothing is found; callers decide whether that's fatal.
    """
    env = os.environ.get(f"CUSS_{name.upper()}", "").strip()
    if env:
        return env

    from cuss import config

    configured = config.get(f"tools.{name}")
    if configured and Path(configured).expanduser().is_file():
        return str(Path(configured).expanduser())

    local = bin_dir() / f"{name}{_EXE}"
    if local.is_file():
        return str(local)

    on_path = shutil.which(name)
    if on_path:
        return on_path

    if name == "ffmpeg":
        try:
            import imageio_ffmpeg

            return imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            return None
    return None


def ffmpeg() -> str:
    """Path to ffmpeg, or the bare name so the subprocess error stays legible."""
    return find_tool("ffmpeg") or "ffmpeg"


def ffprobe() -> str:
    return find_tool("ffprobe") or "ffprobe"
