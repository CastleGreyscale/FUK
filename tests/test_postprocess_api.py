"""What another CUSS app (WTF) relies on to drive FUK's post-processing:
a cancel reaches the subprocess, and a task's record ends cancelled, failed or
complete with its result. No GPU, no weights."""

from __future__ import annotations

import ast
import asyncio
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "fuk"))
sys.path.insert(0, str(REPO / "fuk" / "ui"))

from core import ltx_hdr_backend as hdr
from core import seedvr2_backend as seedvr2
from task_runner import run_tracked

SLEEPER = [sys.executable, "-u", "-c", "import time\nprint('working', flush=True)\ntime.sleep(60)"]


class Flag:
    def __init__(self):
        self.on = False

    def __call__(self):
        return self.on


def _later(flag, seconds=0.3):
    threading.Timer(seconds, lambda: setattr(flag, "on", True)).start()


def test_watch_cancel_kills_the_process():
    p = subprocess.Popen(SLEEPER, stdout=subprocess.DEVNULL)
    flag, stop = Flag(), threading.Event()
    hit = seedvr2.watch_cancel(p, flag, stop, "test")
    _later(flag)
    assert p.wait(timeout=10) != 0
    assert hit["hit"]
    stop.set()


def test_watch_cancel_without_a_check_does_nothing():
    p = subprocess.Popen(SLEEPER, stdout=subprocess.DEVNULL)
    try:
        assert seedvr2.watch_cancel(p, None, threading.Event(), "test") == {"hit": False}
        time.sleep(0.6)
        assert p.poll() is None
    finally:
        p.kill()
        p.wait()


@pytest.mark.parametrize("backend", [seedvr2, hdr], ids=["seedvr2", "ltx_hdr"])
def test_run_once_stops_when_cancelled(backend, monkeypatch, tmp_path):
    monkeypatch.setattr(backend, "_ENGINE_DIR", tmp_path)
    flag = Flag()
    _later(flag)
    began = time.monotonic()
    out = backend._run_once(SLEEPER, "test", None, 0.0, 1.0, timeout=60, cancelled=flag)
    assert out["cancelled"] and not out["timed_out"]
    assert time.monotonic() - began < 10


@pytest.mark.parametrize("backend", [seedvr2, hdr], ids=["seedvr2", "ltx_hdr"])
def test_cached_models_are_unloaded_before_the_engine_starts(backend, monkeypatch):
    monkeypatch.setattr(seedvr2.accel, "is_accelerated", lambda: False)
    unloaded = []
    monkeypatch.setattr(seedvr2, "_evict_models", None)      # put back afterwards
    seedvr2.set_evictor(lambda: unloaded.append(True))
    backend._free_vram_for_seedvr2(lambda _msg: None)
    assert unloaded == [True]


def test_freeing_vram_works_without_a_server(monkeypatch):
    monkeypatch.setattr(seedvr2.accel, "is_accelerated", lambda: False)
    monkeypatch.setattr(seedvr2, "_evict_models", None)
    seedvr2._free_vram_for_seedvr2(lambda _msg: None)


def test_the_server_hands_over_its_unload():
    """It used to be looked up from the backend, which never found it. Read from
    the source: importing the server starts the generation backend."""
    source = (REPO / "fuk" / "ui" / "fuk_web_server.py").read_text(encoding="utf-8")
    calls = [ast.unparse(n.value) for n in ast.parse(source).body if isinstance(n, ast.Expr)]
    assert "seedvr2_backend.set_evictor(_evict_all_models)" in calls


def run(gen, work):
    asyncio.run(run_tracked(gen, work))


def test_a_task_completes_with_its_result():
    gen = {"status": "queued"}

    async def work():
        assert gen["status"] == "running"
        return {"exr_dir": "/out/clip_acescg_exr"}

    run(gen, work)
    assert gen["status"] == "complete"
    assert gen["result"] == {"exr_dir": "/out/clip_acescg_exr"}


def test_a_failed_task_says_why():
    gen = {"status": "queued"}

    class HTTPError(Exception):
        detail = "Source not found: /x.mov"

    async def work():
        raise HTTPError()

    run(gen, work)
    assert (gen["status"], gen["error"]) == ("failed", "Source not found: /x.mov")


@pytest.mark.parametrize("ends", ["returns", "raises"])
def test_a_cancelled_task_stays_cancelled(ends):
    gen = {"status": "queued"}

    async def work():
        gen["status"] = "cancelled"  # POST /api/cancel, mid-run
        if ends == "raises":
            raise seedvr2.Cancelled("Cancelled")
        return {"output_path": "/half/done.mp4"}

    run(gen, work)
    assert (gen["status"], gen["phase"]) == ("cancelled", "cancelled")
    assert "result" not in gen and "error" not in gen


def test_cancelled_while_queued_never_runs():
    gen = {"status": "cancelled"}
    ran = []

    async def work():
        ran.append(1)
        return {}

    run(gen, work)
    assert not ran and gen["status"] == "cancelled"
