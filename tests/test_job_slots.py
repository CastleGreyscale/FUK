"""One local job and one pod job at a time (job_slots), without the server,
a GPU or a pod."""

from __future__ import annotations

import asyncio
import json
import sys
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "fuk"))
sys.path.insert(0, str(ROOT / "fuk" / "ui"))

import gpu_lease
import job_slots
import project_endpoints as projects
from task_runner import run_tracked


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    monkeypatch.setattr(job_slots, "_held", {})
    job_slots._recent.clear()
    yield
    gpu_lease.release("test")


def test_one_job_per_slot():
    job_slots.try_claim("local", "a", "image")
    job_slots.try_claim("pod", "b", "video")
    with pytest.raises(job_slots.SlotBusy, match="This machine is busy: Image generation"):
        job_slots.try_claim("local", "c", "video")
    with pytest.raises(job_slots.SlotBusy, match="The pod is busy: Video generation"):
        job_slots.try_claim("pod", "d", "hdr_video")
    job_slots.release("a")
    job_slots.try_claim("local", "c", "video")
    assert (job_slots.holder("local"), job_slots.holder("pod")) == ("c", "b")


def test_training_blocks_local_jobs_but_not_the_pod():
    assert gpu_lease.acquire("test")
    # The middleware can't see where these run, so it must let them through ...
    for path in ("/api/generate/video", "/api/task/start", "/api/dataset/create"):
        assert not gpu_lease.blocks("POST", path)
    # ... and the claim tells them apart.
    job_slots.try_claim("pod", "a", "video")
    with pytest.raises(job_slots.SlotBusy, match="LoRA training"):
        job_slots.try_claim("local", "b", "video")
    with pytest.raises(job_slots.SlotBusy, match="LoRA training"):
        asyncio.run(asyncio.wait_for(job_slots.claim("local", "b", "video"), 5))


@pytest.mark.parametrize("status", ["cancelled", "complete"])
def test_a_new_job_waits_for_one_that_is_ending(status):
    old = {"status": status}

    async def go():
        job_slots.try_claim("local", "old", "image", view=lambda: old)
        asyncio.get_running_loop().call_later(0.3, job_slots.release, "old")
        await job_slots.claim("local", "new", "image")

    asyncio.run(go())
    assert job_slots.holder("local") == "new"


def test_a_running_job_is_not_waited_for():
    async def go():
        job_slots.try_claim("local", "old", "image", view=lambda: {"status": "running"})
        await asyncio.wait_for(job_slots.claim("local", "new", "image"), 1)

    with pytest.raises(job_slots.SlotBusy):
        asyncio.run(go())


def test_gives_up_on_a_cancelled_job_that_never_stops(monkeypatch):
    monkeypatch.setattr(job_slots, "STOP_WAIT", 0.3)

    async def go():
        job_slots.try_claim("local", "old", "image", view=lambda: {"status": "cancelled"})
        await job_slots.claim("local", "new", "image")

    with pytest.raises(job_slots.SlotBusy):
        asyncio.run(go())


@pytest.mark.parametrize("how", ["complete", "failed", "cancelled while queued"])
def test_the_slot_is_freed_however_the_job_ends(how):
    gen = {"status": "cancelled" if "queued" in how else "queued", "phase": "cancelling"}

    async def work():
        if how == "failed":
            raise RuntimeError("out of memory")
        return {}

    async def go():
        job_slots.try_claim("local", "a", "upscale", view=lambda: gen)
        await job_slots.launch("a", run_tracked(gen, work))

    asyncio.run(go())
    assert job_slots.holder("local") is None
    ended = job_slots.snapshot()["recent"][-1]
    assert (ended["id"], ended["status"]) == ("a", how.split()[0])
    assert ended["error"] == ("out of memory" if how == "failed" else None)
    if "queued" in how:
        assert gen["phase"] == "cancelled"      # clients wait for this


def test_the_slot_is_freed_when_the_worker_crashes():
    async def crash():
        raise ValueError("boom")

    async def go():
        job_slots.try_claim("pod", "a", "video")
        with pytest.raises(ValueError):
            await job_slots.launch("a", crash())

    asyncio.run(go())
    assert job_slots.holder("pod") is None


def test_a_refused_start_is_not_reported_as_ended():
    job_slots.try_claim("local", "a", "dataset")
    job_slots.release("a", forget=True)
    job_slots.release("a")
    assert job_slots.snapshot()["recent"] == []


def test_snapshot_shows_progress_and_survives_a_broken_view():
    job_slots.try_claim("local", "a", "image", view=lambda: {
        "status": "running", "phase": "sampling", "progress": 0.45, "current_step": 9,
        "total_steps": 20, "console_log": ["not for here"]})
    job_slots.try_claim("pod", "b", "video", view=lambda: 1 / 0)
    slots = job_slots.snapshot()["slots"]
    assert (slots["local"]["current_step"], slots["local"]["label"]) == (9, "Image generation")
    assert "console_log" not in slots["local"]
    assert slots["pod"]["id"] == "b"
    json.dumps(job_slots.snapshot())


def test_uncaptured_covers_only_the_code_inside():
    seen = {}
    inside, done = threading.Event(), threading.Event()

    def local_job():
        inside.wait(5)
        seen["local"] = job_slots.is_uncaptured()
        done.set()

    t = threading.Thread(target=local_job)
    t.start()
    with job_slots.uncaptured():
        inside.set()
        done.wait(5)
        seen["pod"] = job_slots.is_uncaptured()
    t.join()
    assert seen == {"local": False, "pod": True}
    assert not job_slots.is_uncaptured()


# -- a job keeps its shot ---------------------------------------------------

def _shot(name, shot):
    return {"project": {"name": name, "shot": shot, "version": "260101"}}


@pytest.fixture
def project(tmp_path, monkeypatch):
    files = {s: f"demo_{s}_260101.json" for s in ("01", "02")}
    for s, f in files.items():
        (tmp_path / f).write_text(json.dumps(_shot("demo", s)))
    (tmp_path / "cache").mkdir()
    monkeypatch.setattr(projects, "_project_folder", tmp_path)
    monkeypatch.setattr(projects, "_cache_root", tmp_path / "cache")
    monkeypatch.setattr(projects, "_project_state", _shot("demo", "01"))
    monkeypatch.setattr(projects, "_current_filename", files["01"])
    return files


def _open(monkeypatch, project, shot):
    monkeypatch.setattr(projects, "_project_state", _shot("demo", shot))
    monkeypatch.setattr(projects, "_current_filename", project[shot])


def test_a_job_keeps_its_shot_when_another_is_opened(project, monkeypatch):
    async def go():
        async def start():
            assert projects.pin_shot()
            return asyncio.create_task(work())

        async def work():
            await asyncio.sleep(0.05)
            return projects.get_project_cache_dir().name, await asyncio.to_thread(
                lambda: projects.get_generation_output_dir("video").parent.name)

        task = await asyncio.create_task(start())       # as a request handler runs
        _open(monkeypatch, project, "02")
        assert projects.get_project_cache_dir().name == "demo_02_260101"
        return await task

    assert asyncio.run(go()) == ("demo_01_260101", "demo_01_260101")


def test_a_later_batch_item_goes_to_the_batchs_shot(project, monkeypatch):
    _open(monkeypatch, project, "02")

    async def item(shot_file):
        assert projects.pin_shot(shot_file)
        return projects.get_project_cache_dir().name

    assert asyncio.run(item(project["01"])) == "demo_01_260101"
    assert asyncio.run(item(None)) == "demo_02_260101"
    assert projects.get_project_cache_dir().name == "demo_02_260101"


def test_a_shot_of_another_project_is_refused(project):
    async def item():
        return projects.pin_shot("other_01_260101.json"), projects.pin_shot("../../etc/passwd")

    assert asyncio.run(item()) == (False, False)


# -- the link to a finished job's result -------------------------------------

def test_an_ended_job_keeps_its_result_but_the_list_stays_small():
    record = {"status": "complete", "outputs": {"mp4": "a.mp4"}, "payload": {"source_path": "b.mp4"}}
    job_slots.try_claim("pod", "a", "video", view=lambda: record,
                        where={"shot": "demo_01_260101.json", "folder": "/p"})
    assert job_slots.snapshot()["slots"]["pod"]["shot"] == "demo_01_260101.json"
    job_slots.release("a")
    record.clear()                  # the server prunes its record after half an hour

    listed = job_slots.snapshot()["recent"][0]
    assert (listed["shot"], listed["folder"], listed["status"]) == ("demo_01_260101.json", "/p", "complete")
    assert not {"outputs", "result", "payload", "_result"} & set(listed)
    ended = job_slots.ended("a")
    assert ended["outputs"] == {"mp4": "a.mp4"} and ended["payload"] == {"source_path": "b.mp4"}
    assert "_result" not in ended and job_slots.ended("nope") is None


def test_a_job_says_which_shot_it_belongs_to(project, tmp_path):
    async def where(filename=None):
        assert projects.pin_shot(filename)
        return projects.pinned_to()

    assert asyncio.run(where()) == {"shot": project["01"], "folder": str(tmp_path)}
    assert asyncio.run(where(project["02"]))["shot"] == project["02"]
