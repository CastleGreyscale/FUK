"""Shot file names: `{project}_{shot}_{version}.json`.

Older FUK wrote `{project}_shot{shot}_{version}.json`. Those still load, with
the `shot` marker stripped from the id, so `proj_shot01_251229.json` is shot
`01`. To keep that unambiguous, a new shot id may not start with "shot".

`{project}_storyboard_{YYMMDD}.json` (storyboard snapshots) has the same shape
as a shot file, so "storyboard" is not a shot id either.

src/utils/projectManager.js mirrors these rules; change both together.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import NamedTuple

# Alphanumeric, hyphens allowed mid-string. No underscores: `_` separates the
# filename's fields. 1-32 chars to keep paths sane.
SHOT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9-]{0,31}$")

_ID = r"[A-Za-z0-9][A-Za-z0-9-]*"
# Version: dated `YYMMDD` plus an optional same-day letter, or sequential `vNN`.
_FILENAME_RE = re.compile(rf"^(?P<project>.+)_(?P<seg>{_ID})_(?P<version>\d{{6}}[a-z]*|v\d+)\.json$")
_LEGACY_SEG_RE = re.compile(rf"^shot(?P<id>{_ID})$", re.IGNORECASE)
# Old files with a version outside the shapes above.
_LEGACY_LOOSE_RE = re.compile(rf"^(?P<project>.+)_shot(?P<id>{_ID})_(?P<version>.+)\.json$", re.IGNORECASE)

_RESERVED_IDS = {"storyboard"}


class ShotFile(NamedTuple):
    project: str
    shot: str
    version: str
    legacy: bool  # named `{project}_shot{shot}_{version}.json`


def parse_shot_filename(name: str) -> ShotFile | None:
    """The parts of a shot file's name, or None when it isn't a shot file."""
    m = _FILENAME_RE.match(name)
    if m:
        seg = m["seg"]
        legacy = _LEGACY_SEG_RE.match(seg)
        if legacy:
            return ShotFile(m["project"], legacy["id"], m["version"], True)
        if seg.lower() in _RESERVED_IDS:
            return None
        return ShotFile(m["project"], seg, m["version"], False)
    m = _LEGACY_LOOSE_RE.match(name)
    if m:
        return ShotFile(m["project"], m["id"], m["version"], True)
    return None


def is_shot_file(path: Path) -> bool:
    return parse_shot_filename(path.name) is not None


def shot_stem(project: str, shot: str, version: str, legacy: bool = False) -> str:
    return f"{project}_{'shot' if legacy else ''}{shot}_{version}"


def shot_filename(project: str, shot: str, version: str) -> str:
    return f"{shot_stem(project, shot, version)}.json"


def new_shot_id_problem(shot_id: str) -> str | None:
    """Why `shot_id` can't name a new shot, or None if it can."""
    if not SHOT_ID_RE.match(shot_id or ""):
        return (
            "Shot id: 1-32 chars, alphanumeric or hyphen, must start alphanumeric. "
            "No underscores (it's the filename separator)."
        )
    if shot_id.lower().startswith("shot"):
        return 'Shot id can\'t start with "shot": old shot files use that prefix.'
    if shot_id.lower() in _RESERVED_IDS:
        return f'"{shot_id}" is reserved; pick another shot id.'
    return None
