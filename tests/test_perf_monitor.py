"""perf_monitor: stand-in timings are dropped, and old ones don't break the check.

conftest.py points the history at a temp file for every test.
"""

from __future__ import annotations

import json

from conftest import _perf_monitor

pm = _perf_monitor()


def history():
    return json.loads(pm._HISTORY_PATH.read_text()) if pm._HISTORY_PATH.exists() else {}


def test_real_timings_are_recorded():
    pm.record_timing("denoise_per_step:x:512x512", 4.2)
    assert [s["v"] for s in history()["denoise_per_step:x:512x512"]] == [4.2]


def test_stand_in_timings_are_dropped():
    for v in (0.0, 0.0004, float("nan"), "junk"):
        pm.record_timing("denoise_per_step:x:2048x2048", v)
    assert history() == {}


def test_old_zero_samples_are_left_out_of_the_baseline(capsys):
    pm._save({"m": [{"t": "2026-09-26T15:40:00", "v": 0.0}] * 8})
    pm.record_timing("m", 5.0)  # zero baseline: no crash, no warning
    assert "[PERF]" not in capsys.readouterr().out
    for _ in range(3):
        pm.record_timing("m", 5.0)
    pm.record_timing("m", 20.0)
    out = capsys.readouterr().out
    assert "[PERF] m: 20.0s" in out and "median of last 4" in out
