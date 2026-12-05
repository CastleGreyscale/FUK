"""Shared CUSS settings file (`cuss.toml`).

One file per user, read by every CUSS app. It holds what the apps must agree on
— where model weights live, which ffmpeg to use, where the Ollama server is —
plus a per-app table (`[apps.<name>]`) where an app publishes its own folders
so siblings can find them (DAMMIT reads FUK's outputs from here instead of a
hard-coded path).

Example::

    models_dir = "/data/models"

    [tools]
    ffmpeg = "/usr/bin/ffmpeg"

    [services]
    ollama_host = "http://localhost:11434"

    [apps.fuk]
    port = 8000
    outputs_dir = "/home/me/.local/share/cuss/fuk/outputs"

App-specific *tuning* (models.json, defaults.json) stays in each app's own
config dir; only cross-app facts belong here.
"""

from __future__ import annotations

import os
import tempfile
import tomllib
from pathlib import Path
from typing import Any

from cuss import paths


def config_file() -> Path:
    return paths.shared_config_dir() / "cuss.toml"


def load() -> dict[str, Any]:
    """The whole file as a dict; {} when it doesn't exist yet.

    A malformed file raises: silently ignoring it would make every app fall
    back to defaults and write outputs somewhere the user isn't looking.
    """
    path = config_file()
    if not path.is_file():
        return {}
    with open(path, "rb") as f:
        return tomllib.load(f)


def get(key: str, default: Any = None) -> Any:
    """Dotted lookup: get("apps.fuk.port", 8000)."""
    node: Any = load()
    for part in key.split("."):
        if not isinstance(node, dict) or part not in node:
            return default
        node = node[part]
    return node


def set(key: str, value: Any) -> None:
    """Dotted write, creating tables as needed. `None` removes the key."""
    data = load()
    parts = key.split(".")
    node = data
    for part in parts[:-1]:
        node = node.setdefault(part, {})
        if not isinstance(node, dict):
            raise TypeError(f"{key}: {part} is a value, not a table")
    if value is None:
        node.pop(parts[-1], None)
    else:
        node[parts[-1]] = value
    save(data)


def save(data: dict[str, Any]) -> None:
    """Atomic write (temp file + replace) so a crash never leaves half a file."""
    path = config_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    text = dumps(data)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".cuss.toml.")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


# ── Minimal TOML writer ──────────────────────────────────────────────────────
# tomllib only reads. The schema here is small (strings, numbers, bools, lists
# of scalars, nested tables), so a 40-line writer beats adding tomli-w to every
# app's dependency set.

def dumps(data: dict[str, Any]) -> str:
    lines: list[str] = []
    _emit_table(data, [], lines)
    return "\n".join(lines).lstrip("\n") + "\n"


def _emit_table(table: dict[str, Any], prefix: list[str], lines: list[str]) -> None:
    scalars = {k: v for k, v in table.items() if not isinstance(v, dict)}
    tables = {k: v for k, v in table.items() if isinstance(v, dict)}
    if prefix and (scalars or not tables):
        lines.append("")
        lines.append(f"[{'.'.join(_key(p) for p in prefix)}]")
    for k, v in scalars.items():
        lines.append(f"{_key(k)} = {_value(v)}")
    for k, v in tables.items():
        _emit_table(v, [*prefix, k], lines)


def _key(k: str) -> str:
    if k and all(c.isalnum() or c in "-_" for c in k):
        return k
    return _string(k)


def _value(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, str):
        return _string(v)
    if isinstance(v, Path):
        return _string(str(v))
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_value(x) for x in v) + "]"
    raise TypeError(f"cuss.toml cannot store {type(v).__name__}: {v!r}")


def _string(s: str) -> str:
    # Basic string with escapes; Windows paths need the backslash escape.
    out = s.replace("\\", "\\\\").replace('"', '\\"')
    out = out.replace("\n", "\\n").replace("\t", "\\t").replace("\r", "\\r")
    return f'"{out}"'
