"""Shared test setup.

Timings recorded during tests go to a temp file, not the user's real
perf_history.json. The video-inpaint tests run the real window loop with a
stubbed model, which calls record_timing: each run used to add a ~1 s sample
under a real metric name (inpaint_window:ltx2:2176x832x41), and a real 400 s
window at that size would then be flagged as 300x slower than typical.

The pipelines import it as the top-level `perf_monitor` (fuk/core is on their
sys.path), so that module is loaded here under that name for them to find.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

_PERF = Path(__file__).resolve().parent.parent / "fuk" / "core" / "perf_monitor.py"


def _perf_monitor():
    mod = sys.modules.get("perf_monitor")
    if mod is None:
        spec = importlib.util.spec_from_file_location("perf_monitor", _PERF)
        mod = importlib.util.module_from_spec(spec)
        sys.modules["perf_monitor"] = mod
        spec.loader.exec_module(mod)
    return mod


@pytest.fixture(autouse=True)
def _perf_history_in_tmp(tmp_path, monkeypatch):
    monkeypatch.setattr(_perf_monitor(), "_HISTORY_PATH", tmp_path / "perf_history.json")
