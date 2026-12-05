"""Cheap completeness checks for downloaded model weights.

A model counted as "downloaded" when any file matched its pattern, so a
download cut short (disk full, network drop) looked complete until load time,
where DiffSynth failed with "Cannot detect the model type … Model hash": it
fingerprints a model by hashing the tensor names across all its files, and a
missing or truncated shard changes the fingerprint.

Both failure modes are detectable without reading tensor data:
  * missing shards — sharded files are named `…-00003-of-00009.safetensors`
  * truncated files — a safetensors header records every tensor's byte
    range, so the file's full size is known from its first few KB
"""

from __future__ import annotations

import json
import re
import struct
from collections.abc import Iterable
from pathlib import Path

_SHARD = re.compile(r"^(?P<stem>.+)-(?P<idx>\d{5})-of-(?P<total>\d{5})\.safetensors$")
_MAX_HEADER = 100 * 1024 * 1024  # safetensors caps headers at 100 MB


def safetensors_problem(path: Path) -> str | None:
    """None if the file is complete, else a short reason."""
    try:
        size = path.stat().st_size
        with open(path, "rb") as f:
            raw = f.read(8)
            if len(raw) < 8:
                return "empty or truncated header"
            (header_len,) = struct.unpack("<Q", raw)
            if header_len > _MAX_HEADER or 8 + header_len > size:
                return "truncated header"
            header = json.loads(f.read(header_len))
    except (OSError, ValueError) as e:
        return f"unreadable ({type(e).__name__})"
    ends = [v["data_offsets"][1] for k, v in header.items()
            if k != "__metadata__" and isinstance(v, dict) and "data_offsets" in v]
    expected = 8 + header_len + (max(ends) if ends else 0)
    if size < expected:
        return f"truncated ({size / 1e9:.2f} of {expected / 1e9:.2f} GB)"
    return None


def missing_shards(files: Iterable[Path]) -> list[str]:
    """Names of shards absent from each `-NNNNN-of-MMMMM` set present."""
    sets: dict[tuple[Path, str, int], set[int]] = {}
    for p in files:
        m = _SHARD.match(p.name)
        if m:
            key = (p.parent, m["stem"], int(m["total"]))
            sets.setdefault(key, set()).add(int(m["idx"]))
    missing = []
    for (parent, stem, total), have in sets.items():
        for i in range(1, total + 1):
            if i not in have:
                missing.append(f"{stem}-{i:05d}-of-{total:05d}.safetensors")
    return sorted(missing)


def weight_problems(files: Iterable[Path]) -> list[str]:
    """Human-readable problems for a set of files; [] when complete."""
    files = [p for p in files if p.is_file()]
    problems = [f"missing {name}" for name in missing_shards(files)]
    for p in files:
        if p.suffix == ".safetensors":
            reason = safetensors_problem(p)
            if reason:
                problems.append(f"{p.name}: {reason}")
    return problems
