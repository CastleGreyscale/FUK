"""Bring a user's JSON config up to date with a newer shipped template.

Live configs are never overwritten wholesale: they hold the user's tuning.
But a config written by an older version also lacks everything added since
(new models, new per-family settings) and keeps defaults that were later
fixed. This is a three-way merge per key, with the template the user last
received as the base:

    new key in the template                   → added
    default changed, user never touched it    → updated  (live == base)
    user changed it                           → kept
    removed upstream, user never touched it   → removed  (live == base)
    the user's own additions                  → kept
    removed by the user                       → stays removed (in base, not live)

With no base (no copy of the old template), only additions happen: without
knowing the old default there's no telling an edit from a stale value.

Objects merge key by key; anything else (strings, numbers, lists) is one
value. Apps pass `user_owned(path)` for keys that are never touched in an
existing config (model enable flags, folder paths), and `fill(value)` to
substitute placeholders in values being added.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

Path_ = tuple[str, ...]
_MISSING = object()


@dataclass
class Change:
    kind: str          # added | updated | removed
    path: Path_
    old: Any = None
    new: Any = None

    def describe(self) -> str:
        key = ".".join(self.path)
        if self.kind == "added":
            return f"+ {key}"
        if self.kind == "removed":
            return f"- {key}"
        return f"~ {key}: {_short(self.old)} → {_short(self.new)}"


def _short(v: Any, width: int = 40) -> str:
    s = json.dumps(v, ensure_ascii=False)
    return s if len(s) <= width else s[: width - 1] + "…"


def three_way(live: dict, new: dict, base: dict | None, *,
              user_owned: Callable[[Path_], bool] = lambda p: False,
              fill: Callable[[Any], Any] = lambda v: v) -> tuple[dict, list[Change]]:
    """Return (merged copy of live, changes). Inputs are not modified."""
    changes: list[Change] = []
    merged = _merge(live, new, base, (), user_owned, fill, changes)
    return merged, changes


def _merge(live: dict, new: dict, base: dict | None, prefix: Path_,
           user_owned, fill, changes: list[Change]) -> dict:
    out = dict(live)
    has_base = base is not None
    base = base or {}
    for key in list(dict.fromkeys([*live, *new])):
        path = (*prefix, key)
        l, n, b = live.get(key, _MISSING), new.get(key, _MISSING), base.get(key, _MISSING)
        if user_owned(path):
            continue
        if l is _MISSING:
            if b is not _MISSING:
                continue  # the user deleted it; respect that
            out[key] = fill(n)
            changes.append(Change("added", path, None, out[key]))
            continue
        if n is _MISSING:
            if has_base and b is not _MISSING and l == b:
                del out[key]
                changes.append(Change("removed", path, l, None))
            continue
        if isinstance(l, dict) and isinstance(n, dict):
            sub_base = b if isinstance(b, dict) else (None if not has_base or b is _MISSING else {})
            out[key] = _merge(l, n, sub_base, path, user_owned, fill, changes)
            continue
        if l == n:
            continue
        if has_base and b is not _MISSING and l == b:
            value = fill(n)
            if value != l:
                out[key] = value
                changes.append(Change("updated", path, l, value))
    return out


def update_file(live_path: Path, template_path: Path, base_path: Path, *,
                user_owned: Callable[[Path_], bool] = lambda p: False,
                fill: Callable[[Any], Any] = lambda v: v,
                dry_run: bool = False) -> list[Change]:
    """Merge one config file in place (with a timestamped backup) and refresh
    its base copy. Returns the changes; with dry_run nothing is written."""
    live = json.loads(live_path.read_text(encoding="utf-8"))
    new = json.loads(template_path.read_text(encoding="utf-8"))
    base = (json.loads(base_path.read_text(encoding="utf-8"))
            if base_path.is_file() else None)
    merged, changes = three_way(live, new, base, user_owned=user_owned, fill=fill)
    if dry_run:
        return changes
    if changes:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        shutil.copyfile(live_path, live_path.with_name(f"{live_path.name}.bak-{stamp}"))
        tmp = live_path.with_name(live_path.name + ".tmp")
        tmp.write_text(json.dumps(merged, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, live_path)
    # The template just merged becomes the base for the next update.
    shutil.copyfile(template_path, base_path)
    return changes
