"""One job at a time on this machine, and one on the pod.

Two local jobs would share one GPU and the same cached pipelines, and the pod
runs one job at a time as well. So whatever starts a job claims its slot
("local" or "pod") first and releases it when its worker has really ended. A
claim on a busy slot is refused, naming what is running; nothing is queued.

Its own small module, imported by bare name like gpu_lease, so there is one
copy of the state (importing it from fuk_web_server would re-execute the
server). GET /api/jobs shows snapshot() to the UI.
"""

from __future__ import annotations

import asyncio
import contextlib
import threading
import time
from collections import deque
from collections.abc import Callable, Coroutine, Iterator
from contextvars import ContextVar
from typing import Any

import gpu_lease

SLOTS = ("local", "pod")
STOP_WAIT = 30.0        # seconds a new job waits for one that is ending
_POLL = 0.1

TYPE_LABELS = {
    "image": "Image generation",
    "video": "Video generation",
    "preprocess": "Preprocess",
    "preprocess_video": "Video preprocess",
    "upscale": "Upscale",
    "upscale_video": "Video upscale",
    "hdr_video": "SDR to HDR",
    "interpolate": "Frame interpolation",
    "layers": "Layers",
    "layers_video": "Video layers",
    "export_exr": "EXR export",
    "export_exr_sequence": "EXR sequence export",
    "threed_reconstruct": "3D reconstruction",
    "photocraft_depth": "PhotoCraft depth",
    "dataset": "LoRA dataset",
    "training": "LoRA training",
}

_lock = threading.Lock()
_held: dict[str, dict] = {}
_recent: deque = deque(maxlen=30)
_tasks: set = set()

_VIEW_KEYS = ("status", "phase", "progress", "current_step", "total_steps", "error")
# Kept with a job that ended, for the strip's link to its result. The server
# forgets its own record after half an hour, and the link can wait overnight.
_RESULT_KEYS = ("outputs", "result", "payload")


class SlotBusy(RuntimeError):
    """The slot is taken. The message is for the user; the server sends it as a 409."""


def try_claim(slot: str, job_id: str, kind: str, view: Callable[[], dict] | None = None,
              where: dict | None = None) -> None:
    """Take the slot, or raise SlotBusy.

    view() returns the job's current record (status, phase, progress, ...).
    where: the job's {"shot", "folder"}, which is where its result belongs.
    """
    if slot not in SLOTS:
        raise ValueError(f"unknown slot {slot!r}")
    with _lock:
        held = _held.get(slot)
        if held:
            where = "This machine" if slot == "local" else "The pod"
            raise SlotBusy(f"{where} is busy: {held['label']} is running. "
                           f"Wait for it to finish, or cancel it.")
        if slot == "local" and gpu_lease.holder() is not None:
            raise SlotBusy("LoRA training is using the GPU. Stop it in Utilities → LoRA Training, "
                           "or wait for it to finish.")
        _held[slot] = {"id": job_id, "slot": slot, "type": kind,
                       "label": TYPE_LABELS.get(kind, kind),
                       "started_at": time.time(), "view": view or dict,
                       "shot": (where or {}).get("shot"), "folder": (where or {}).get("folder")}


async def claim(slot: str, job_id: str, kind: str, view: Callable[[], dict] | None = None,
                where: dict | None = None) -> None:
    """try_claim, but first give a job that is ending time to leave.

    A cancel only lands at the job's next step, and a finished job still clears
    its memory. "Cancel, then generate again" (Blender's quick preview does it)
    and the next item of a batch would otherwise be refused.
    """
    deadline = time.monotonic() + STOP_WAIT
    while True:
        try:
            try_claim(slot, job_id, kind, view, where)
            return
        except SlotBusy:
            if not ending(slot) or time.monotonic() >= deadline:
                raise
        await asyncio.sleep(_POLL)


def _record(held: dict) -> dict:
    try:
        return held["view"]() or {}
    except Exception:       # noqa: BLE001 — a display helper must not break a job
        return {}


def _view(held: dict) -> dict:
    record = _record(held)
    return {k: record.get(k) for k in _VIEW_KEYS}


def ending(slot: str) -> bool:
    """Whether the slot's job is over, or cancelled, and on its way out (or just left)."""
    with _lock:
        held = _held.get(slot)
    if held is None:
        # Freed between the refusal and this check: worth another try, unless
        # it is the training lease that refuses.
        return slot != "local" or gpu_lease.holder() is None
    return _view(held)["status"] in ("cancelled", "complete", "failed")


def release(job_id: str, forget: bool = False) -> None:
    """Free the job's slot. Safe to call twice. forget: it never really started."""
    with _lock:
        slot = next((s for s, h in _held.items() if h["id"] == job_id), None)
        if slot is None:
            return
        held = _held.pop(slot)
        if not forget:
            record = _record(held)
            _recent.append({**_public(held), "ended_at": time.time(),
                            "_result": {k: record.get(k) for k in _RESULT_KEYS}})


def ended(job_id: str) -> dict | None:
    """A job that recently ended, with its outputs, result and payload."""
    with _lock:
        job = next((j for j in _recent if j["id"] == job_id), None)
    return {**_listed(job), **job["_result"]} if job else None


def holder(slot: str) -> str | None:
    """The id of the job in the slot."""
    held = _held.get(slot)
    return held["id"] if held else None


def _public(held: dict) -> dict:
    return {**{k: held[k] for k in ("id", "slot", "type", "label", "started_at", "shot", "folder")},
            **_view(held)}


def _listed(job: dict) -> dict:
    """An ended job without its result: the list is polled every second."""
    return {k: v for k, v in job.items() if k != "_result"}


def snapshot() -> dict:
    with _lock:
        held = dict(_held)
        recent = list(_recent)
    return {"now": time.time(),
            "slots": {s: (_public(held[s]) if s in held else None) for s in SLOTS},
            "recent": [_listed(j) for j in recent]}


def launch(job_id: str, work: Coroutine[Any, Any, Any]) -> asyncio.Task:
    """Run a claimed job's worker, and release its slot however it ends.

    A task of its own rather than a BackgroundTask: those are skipped when the
    client goes away before the reply is sent, which would leave the slot taken.
    """
    async def run():
        try:
            await work
        finally:
            release(job_id)

    task = asyncio.create_task(run())
    _tasks.add(task)
    task.add_done_callback(_tasks.discard)
    return task


# The server captures stdout into the running local job's console. The pod
# bridge logs from its own tasks and threads at the same time, and its lines
# already go into the pod job's record.
_uncaptured: ContextVar[bool] = ContextVar("fuk_uncaptured_output", default=False)


@contextlib.contextmanager
def uncaptured() -> Iterator[None]:
    """Keep what is printed inside out of the local job's console."""
    token = _uncaptured.set(True)
    try:
        yield
    finally:
        _uncaptured.reset(token)


def is_uncaptured() -> bool:
    return _uncaptured.get()
