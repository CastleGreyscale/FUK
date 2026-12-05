"""Terminal output shared by CUSS command-line tools.

Two audiences: a person in a terminal (short coloured lines) and a program
(the future Tauri shell, CI) reading `--json`. Every command that reports
status builds plain dicts first and only then picks a renderer, so the JSON
form is never an afterthought.
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any


def _colour_enabled(stream) -> bool:
    if os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("FORCE_COLOR"):
        return True
    if not hasattr(stream, "isatty") or not stream.isatty():
        return False
    if sys.platform == "win32":
        # Windows 10+ consoles understand ANSI once VT processing is on;
        # os.system("") is the documented no-dependency way to switch it on.
        os.system("")
    return True


_COLOUR = _colour_enabled(sys.stdout)
_CODES = {"green": "32", "yellow": "33", "red": "31", "dim": "2", "bold": "1", "cyan": "36"}


def style(text: str, *names: str) -> str:
    if not _COLOUR or not names:
        return text
    codes = ";".join(_CODES[n] for n in names)
    return f"\033[{codes}m{text}\033[0m"


def say(msg: str = "") -> None:
    print(msg, flush=True)


def step(msg: str) -> None:
    say(style("→ ", "cyan") + msg)


def ok(msg: str) -> None:
    say(style("✓ ", "green") + msg)


def warn(msg: str) -> None:
    say(style("! ", "yellow") + msg)


def fail(msg: str) -> None:
    say(style("✗ ", "red") + msg)


def emit_json(data: Any) -> None:
    json.dump(data, sys.stdout, indent=2, default=str)
    sys.stdout.write("\n")
    sys.stdout.flush()


def ask(prompt: str, default: str | None = None, *, assume_yes: bool = False) -> str:
    """Read a line, or return the default when non-interactive / --yes."""
    if assume_yes or not sys.stdin.isatty():
        return default or ""
    suffix = f" [{default}]" if default else ""
    try:
        answer = input(f"{prompt}{suffix}: ").strip()
    except EOFError:
        return default or ""
    return answer or (default or "")


def confirm(prompt: str, default: bool = True, *, assume_yes: bool = False) -> bool:
    if assume_yes or not sys.stdin.isatty():
        return default
    hint = "Y/n" if default else "y/N"
    try:
        answer = input(f"{prompt} [{hint}]: ").strip().lower()
    except EOFError:
        return default
    if not answer:
        return default
    return answer in ("y", "yes")


def human_bytes(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024 or unit == "TB":
            return f"{n:.0f} {unit}" if unit in ("B", "KB") else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"
