"""After a failed job, its tensors are gone before the VRAM is handed back.

No GPU: a small object stands in for the failed step's tensors, and a fake
allocator records whether it was still alive when empty_cache() ran.
"""

from __future__ import annotations

import ast
import asyncio
import sys
import time
import traceback
import weakref
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "fuk"))
sys.path.insert(0, str(ROOT / "fuk" / "core"))

from core import device
from core.pipeline_base import PipelineRunner


class Tensors:
    """What a failed step leaves in its locals."""


held: list = []         # weakrefs to every Tensors made by a failing step


@pytest.fixture(autouse=True)
def _fresh():
    held.clear()


def _step():
    activations = Tensors()
    held.append(weakref.ref(activations))
    raise torch.cuda.OutOfMemoryError("CUDA out of memory")


def _wrapped_step():
    batch = Tensors()
    held.append(weakref.ref(batch))
    try:
        _step()
    except RuntimeError as e:
        raise ValueError("generation failed") from e


def _alive():
    return sum(ref() is not None for ref in held)


# ── release_failed_frames ─────────────────────────────────────────────────────

def test_frames_are_dropped_while_the_error_is_handled():
    try:
        _step()
    except RuntimeError:
        assert _alive() == 1        # the reason for all this
        device.release_failed_frames()
        assert _alive() == 0


def test_errors_behind_the_error_are_dropped_too():
    try:
        _wrapped_step()
    except ValueError:
        assert _alive() == 2
        device.release_failed_frames()
        assert _alive() == 0


def test_works_from_finally_and_the_error_carries_on():
    with pytest.raises(torch.cuda.OutOfMemoryError):
        try:
            _step()
        finally:
            device.release_failed_frames()
            assert _alive() == 0


def test_the_traceback_still_prints():
    try:
        _wrapped_step()
    except ValueError as e:
        before = traceback.format_exc()
        device.release_failed_frames(e)
        assert traceback.format_exc() == before
        assert "_step" in before


def test_running_frames_keep_their_variables():
    mine = Tensors()
    try:
        _step()
    except RuntimeError:
        device.release_failed_frames()
    assert isinstance(mine, Tensors)


def test_nothing_to_do_without_an_error():
    device.release_failed_frames()


def test_errors_that_point_at_each_other_end():
    a, b = ValueError("a"), ValueError("b")
    a.__context__, b.__cause__ = b, a
    device.release_failed_frames(a)


# ── the server's clear_vram ───────────────────────────────────────────────────

def _clear_vram(monkeypatch):
    """clear_vram on its own: importing fuk_web_server starts the backend."""
    source = (ROOT / "fuk" / "ui" / "fuk_web_server.py").read_text(encoding="utf-8")
    fn = next(n for n in ast.parse(source).body
              if isinstance(n, ast.FunctionDef) and n.name == "clear_vram")
    alive_at_free = []
    monkeypatch.setattr(device, "is_accelerated", lambda: True)
    monkeypatch.setattr(device, "empty_cache", lambda: alive_at_free.append(_alive()))
    monkeypatch.setattr(device, "synchronize", lambda: None)
    monkeypatch.setattr(device, "memory_allocated", lambda: 0)
    monkeypatch.setattr(device, "memory_reserved", lambda: 0)
    env = {"accel": device, "time": time, "_offload_cached_pipelines": lambda: None,
           "_prune_stale_generations": lambda: None}
    exec(compile(ast.Module([fn], []), "fuk_web_server.py", "exec"), env)  # noqa: S102 - our own source
    return env["clear_vram"], alive_at_free


def test_a_failed_job_is_gone_before_the_memory_is_freed(monkeypatch):
    clear_vram, alive_at_free = _clear_vram(monkeypatch)

    async def job():                 # as run_video_generation does it
        try:
            await asyncio.to_thread(_wrapped_step)
        except Exception:
            clear_vram(full=True)

    asyncio.run(job())
    assert held and alive_at_free == [0]


def test_a_finished_job_keeps_the_allocator_cache(monkeypatch):
    clear_vram, alive_at_free = _clear_vram(monkeypatch)
    clear_vram()
    assert alive_at_free == []


def test_every_failure_path_asks_for_a_full_clear():
    """A light clear in an `except` block returns nothing to the driver."""
    for name in ("fuk_web_server.py", "video_endpoints.py", "threed_endpoints.py",
                 "photocraft_endpoints.py"):
        tree = ast.parse((ROOT / "fuk" / "ui" / name).read_text(encoding="utf-8"))
        for handler in (n for n in ast.walk(tree) if isinstance(n, ast.ExceptHandler)):
            for call in (n for n in ast.walk(handler) if isinstance(n, ast.Call)):
                if getattr(call.func, "id", None) == "clear_vram":
                    assert any(k.arg == "full" for k in call.keywords), f"{name}:{call.lineno}"


# ── the VAE decode's own retry ────────────────────────────────────────────────

def test_the_tiled_retry_starts_with_the_failed_decode_gone(monkeypatch):
    import qwen_vae_patch

    class QwenImageVAE:
        def decode(self, latent):
            return _step()

    alive = {}
    monkeypatch.setattr(device, "is_accelerated", lambda: True)
    monkeypatch.setattr(device, "mem_get_info", lambda: (24 * 2**30, 24 * 2**30))
    monkeypatch.setattr(device, "empty_cache", lambda: alive.update(freeing=_alive()))
    monkeypatch.setattr(qwen_vae_patch, "tiled_vae_decode",
                        lambda *a: alive.update(retry=_alive()) or "tiled")

    pipe = SimpleNamespace(vae=QwenImageVAE())
    undo = PipelineRunner(SimpleNamespace()).install_vae_decode_guard(pipe)
    assert pipe.vae.decode(torch.zeros(1, 16, 8, 8)) == "tiled"
    assert alive == {"freeing": 0, "retry": 0}
    undo()
    assert "decode" not in vars(pipe.vae)
