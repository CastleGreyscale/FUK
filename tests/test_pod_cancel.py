"""Cancelling a pod job, and one pod job at a time, without a pod.

A cancel flips the pod's status to "cancelled" at once, but the worker keeps
the GPU (and writes into its output folder) until it reaches its next check.
The bridge must not delete that folder, or start another job, before then.
"""

import asyncio
import json
import sys
import threading
from pathlib import Path

import httpx
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "fuk" / "ui"))
sys.path.insert(0, str(ROOT / "fuk" / "core"))
sys.path.insert(0, str(ROOT / "fuk"))

import pod_bridge


@pytest.fixture
def no_wait(monkeypatch):
    real_sleep = asyncio.sleep
    monkeypatch.setattr(pod_bridge.asyncio, "sleep", lambda s: real_sleep(0))


class _FakeJob:
    def __init__(self):
        self.lines, self.phases, self.cancel = [], [], False

    def say(self, line, level="info", phase=None):
        self.lines.append(line)
        self.phases.append(phase)

    def cancelled(self):
        return self.cancel


def _client(handler):
    return httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://pod")


def test_still_running_counts_a_cancel_that_has_not_landed():
    assert pod_bridge._still_running({"status": "running"})
    assert pod_bridge._still_running({"status": "queued"})
    assert pod_bridge._still_running({"status": "cancelled", "phase": "cancelling"})
    assert not pod_bridge._still_running({"status": "cancelled", "phase": "cancelled"})
    assert not pod_bridge._still_running({"status": "complete", "phase": "complete"})
    assert not pod_bridge._still_running({"status": "failed"})


def test_waits_while_the_pod_runs_another_job(no_wait):
    # A cancelled-but-still-rendering job counts as busy: that was the crash.
    states = [
        [{"status": "cancelled", "phase": "cancelling"}],
        [{"status": "cancelled", "phase": "cancelling"}],
        [{"status": "cancelled", "phase": "cancelled"}, {"status": "complete"}],
    ]
    polls = []

    def handler(req):
        polls.append(req.url.path)
        return httpx.Response(200, json={"active": states[min(len(polls), len(states)) - 1]})

    job = _FakeJob()

    async def go():
        async with _client(handler) as c:
            await pod_bridge._wait_for_free_pod(c, job)

    asyncio.run(go())
    assert len(polls) == 3
    assert len(job.lines) == 1 and job.phases == ["pod: waiting for the pod"]


def test_free_pod_starts_at_once(no_wait):
    job = _FakeJob()

    async def go():
        async with _client(lambda r: httpx.Response(200, json={"active": []})) as c:
            await pod_bridge._wait_for_free_pod(c, job)

    asyncio.run(go())
    assert job.lines == []


def test_cancel_while_waiting(no_wait):
    job = _FakeJob()

    def handler(req):
        job.cancel = True
        return httpx.Response(200, json={"active": [{"status": "running"}]})

    async def go():
        async with _client(handler) as c:
            await pod_bridge._wait_for_free_pod(c, job)

    with pytest.raises(pod_bridge.PodError, match="cancelled"):
        asyncio.run(go())


def _patch_clients(monkeypatch, handler):
    real = httpx.AsyncClient
    monkeypatch.setattr(pod_bridge.httpx, "AsyncClient",
                        lambda **kw: real(transport=httpx.MockTransport(handler),
                                          base_url="http://pod"))


def test_discard_waits_for_the_worker_to_stop(no_wait, monkeypatch, tmp_path):
    gen_dir = Path.home() / "proj" / "cache" / "shot" / "video_010"
    statuses = iter([("cancelled", "cancelling")] * 3 + [("cancelled", "cancelled")])
    seen = []

    def handler(req):
        if req.url.path.startswith("/api/status/"):
            status, phase = next(statuses)
            seen.append(phase)
            return httpx.Response(200, json={"status": status, "phase": phase})
        assert req.url.path.startswith("/api/progress/")
        # json.dumps: a Windows path's backslashes must be escaped in the SSE line.
        return httpx.Response(200, text="data: " + json.dumps({"gen_dir": str(gen_dir)}) + "\n\n")

    _patch_clients(monkeypatch, handler)
    collected = []

    def fake_collected(remote_dir):
        # Deleting must come after the worker has stopped, never before.
        assert seen[-1] == "cancelled"
        collected.append(remote_dir)

    monkeypatch.setattr(pod_bridge, "_collected", fake_collected)
    monkeypatch.setattr(pod_bridge, "to_pod_path", lambda p: str(p))
    asyncio.run(pod_bridge._discard_when_done("pod-job"))
    assert seen == ["cancelling"] * 3 + ["cancelled"]
    assert collected == [str(gen_dir)]


def test_discard_after_pod_restart_uses_the_known_folder(no_wait, monkeypatch):
    known = Path.home() / "proj" / "cache" / "shot" / "video_011"
    _patch_clients(monkeypatch, lambda req: httpx.Response(404, json={"detail": "Generation not found"}))
    collected = []
    monkeypatch.setattr(pod_bridge, "_collected", collected.append)
    monkeypatch.setattr(pod_bridge, "to_pod_path", lambda p: str(p))
    asyncio.run(pod_bridge._discard_when_done("gone", known))
    assert collected == [str(known)]


# ---------------------------------------------------------------------------
# Server side: video pipelines abort at the next step
# ---------------------------------------------------------------------------

def test_cancel_between_steps_aborts_a_diffsynth_step():
    pytest.importorskip("torch")
    pytest.importorskip("diffsynth")
    import pipeline_base
    from diffsynth.diffusion.base_pipeline import BasePipeline

    flag = {"cancel": False}
    with pipeline_base.cancel_between_steps(lambda: flag["cancel"]):
        flag["cancel"] = True
        with pytest.raises(pipeline_base.GenerationCancelled):
            BasePipeline.step(object(), None, None, 0, None)

    # Outside the block, and on other threads, the check is gone.
    assert getattr(pipeline_base._step_cancel, "check", None) is None
    seen = []

    def other_thread():
        seen.append(getattr(pipeline_base._step_cancel, "check", None))

    with pipeline_base.cancel_between_steps(lambda: True):
        t = threading.Thread(target=other_thread)
        t.start()
        t.join()
    assert seen == [None]


def test_no_check_leaves_step_alone():
    pytest.importorskip("torch")
    import pipeline_base
    with pipeline_base.cancel_between_steps(None):
        assert getattr(pipeline_base._step_cancel, "check", None) is None
