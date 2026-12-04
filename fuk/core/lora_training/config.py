"""
project.toml for a LoRA training project.

Same schema the ~/ai/training CLI (lora_config_loader) reads, so a project made
in FUK still trains from the terminal and an older lora_projects/ folder opens
here. Two deliberate differences from that loader:

  * Nothing calls sys.exit. Problems raise ConfigError, which the web layer
    turns into an HTTP error instead of taking the server down.
  * models_root and the LoRA output root come from FUK, not from [paths]. FUK
    already knows where its weights are, and a project written by the curator
    carries ${COMFYUI_MODELS_ROOT} placeholders that mean nothing here.

Updates are written in place over the parsed file rather than regenerated from
a template, so keys the UI does not manage (save_steps, fp8_models, a custom
optimizer...) survive a save from the settings panel. Comments do not — TOML
round-tripping without a comment-preserving library loses them.
"""

import json
import os
import re
import tomllib
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional


class ConfigError(Exception):
    pass


_VAR_RE = re.compile(r"\$\{(\w+)\}")


def _expand(value):
    """Expand ${VAR} against the environment, leaving unset names literal.

    Literal rather than empty: an empty expansion turns "${ROOT}/x" into "/x",
    a path that exists-checks as something else entirely.
    """
    if isinstance(value, str):
        return _VAR_RE.sub(lambda m: os.environ.get(m.group(1), m.group(0)), value)
    if isinstance(value, dict):
        return {k: _expand(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand(v) for v in value]
    return value


class LoRAConfig:
    """A parsed project.toml plus the FUK-side roots it trains against."""

    def __init__(self, config_path, models_root=None, loras_root=None):
        self.config_path = Path(config_path).resolve()
        if not self.config_path.exists():
            raise ConfigError(f"project.toml not found: {self.config_path}")
        try:
            with open(self.config_path, "rb") as f:
                raw = tomllib.load(f)
        except Exception as exc:
            raise ConfigError(f"Could not parse {self.config_path}: {exc}") from exc

        self.raw = raw                      # as written, for in-place updates
        self.config = _expand(raw)          # expanded, for reading
        self.project_dir = self.config_path.parent
        self._models_root = Path(models_root) if models_root else None
        self._loras_root = Path(loras_root) if loras_root else None

    # -- generic access ------------------------------------------------------

    def get(self, *keys, default=None):
        value = self.config
        for key in keys:
            if isinstance(value, dict) and key in value:
                value = value[key]
            else:
                return default
        return value

    def get_training_param(self, key, default=None):
        return self.config.get("training", {}).get(key, default)

    def get_advanced_param(self, key, default=None):
        return self.config.get("training", {}).get("advanced", {}).get(key, default)

    # -- paths -----------------------------------------------------------------

    @property
    def project_name(self) -> str:
        return self.get("project", "name", default=None) or self.project_dir.name

    def _project_path(self, key, fallback) -> Path:
        value = self.get("paths", key, default=fallback) or fallback
        path = Path(value)
        return path if path.is_absolute() else (self.project_dir / path).resolve()

    @property
    def dataset_dir(self) -> Path:
        return self._project_path("dataset_dir", "./dataset")

    @property
    def cache_dir(self) -> Path:
        return self._project_path("cache_dir", "./cache_directory")

    @property
    def models_root(self) -> Path:
        if self._models_root:
            return self._models_root
        root = self.get("paths", "models_root")
        if not root or "${" in str(root):
            raise ConfigError("models_root is not set (FUK's defaults.json models_root)")
        return Path(root)

    def get_output_dir(self) -> Path:
        """Where LoRA folders land: FUK's scanned LoRA directory."""
        if self._loras_root:
            return self._loras_root
        return self.models_root / "loras"


def load_config(config_path, models_root=None, loras_root=None) -> LoRAConfig:
    return LoRAConfig(config_path, models_root=models_root, loras_root=loras_root)


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------

_BARE_KEY = re.compile(r"^[A-Za-z0-9_-]+$")


def _key(k: str) -> str:
    return k if _BARE_KEY.match(k) else json.dumps(k)


def _scalar(value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, str):
        # Multi-line prose (caption prompts) as a literal block, which needs no
        # escaping and stays readable when edited by hand.
        if "\n" in value and "'''" not in value:
            body = value if value.endswith("\n") else value + "\n"
            return "'''\n" + body + "'''"
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, list):
        return "[" + ", ".join(_scalar(v) for v in value) + "]"
    raise ConfigError(f"Cannot write {type(value).__name__} to TOML")


def dumps(data: Dict[str, Any], header: str = "") -> str:
    """Serialize nested dicts of scalars/lists into TOML tables."""
    lines = [header.rstrip()] if header else []

    def _table(prefix, table):
        scalars = [(k, v) for k, v in table.items() if not isinstance(v, dict)]
        tables = [(k, v) for k, v in table.items() if isinstance(v, dict)]
        if prefix and (scalars or not tables):
            lines.append("")
            lines.append(f"[{prefix}]")
        for k, v in scalars:
            lines.append(f"{_key(k)} = {_scalar(v)}")
        for k, v in tables:
            _table(f"{prefix}.{_key(k)}" if prefix else _key(k), v)

    _table("", data)
    return "\n".join(lines).lstrip("\n") + "\n"


def write_toml(path, data: Dict[str, Any]):
    header = f"# LoRA training project — written by FUK\n# {datetime.now().isoformat(timespec='seconds')}"
    text = dumps(data, header=header)
    tomllib.loads(text)  # refuse to write anything we cannot read back
    Path(path).write_text(text, encoding="utf-8")


def deep_update(base: Dict[str, Any], updates: Dict[str, Any]) -> Dict[str, Any]:
    """Merge `updates` into `base` in place. A None value deletes the key."""
    for k, v in updates.items():
        if v is None:
            base.pop(k, None)
        elif isinstance(v, dict) and isinstance(base.get(k), dict):
            deep_update(base[k], v)
        elif isinstance(v, dict):
            base[k] = deep_update({}, v)
        else:
            base[k] = v
    return base
