"""
Utilities → Models, for the pod: what is on its volume, downloads and deletes.

The pod runs the same Models API as this machine, so most calls pass straight
through the SSH forward and answer in the same shape. What differs:

  - Downloads go through the bridge's _fetch_model, which uploads the parts only
    ModelScope has from here (the pod would crawl them down at ~1 MB/s).
  - Deletes are refused while a pod job could be using the files.
  - The listing adds the room left on the volume and the prefetch list, because
    a deleted model on that list comes back at the next connect.

Works with any pod image that has the Models panel; nothing here runs on the pod.
"""

from __future__ import annotations

import asyncio
import threading
import time
import uuid
from typing import Any
from urllib.parse import quote

import httpx

import job_slots
import pod_bridge
from pod_bridge import PodError

MANAGE = "/api/models/manage"
# Above this, df is describing the storage cluster behind a network volume
# rather than the volume itself, and "free" would mean nothing.
MAX_VOLUME = 10 * 10**12


def _client(timeout: float = 60) -> httpx.AsyncClient:
    return httpx.AsyncClient(base_url=pod_bridge._api_url(""), timeout=timeout)


async def call(method: str, path: str, timeout: float = 60, **kw) -> Any:
    """One request to the pod's Models API."""
    pod_bridge._pod()                         # "No pod connected", if that's the case
    try:
        async with _client(timeout) as client:
            r = await client.request(method, MANAGE + path, **kw)
    except httpx.HTTPError as exc:
        raise PodError("The pod isn't answering. Check it in Utilities → Pod.") from exc
    if r.status_code != 200:
        raise PodError(pod_bridge._detail(r))
    return r.json()


def _key(key: str) -> str:
    return quote(key, safe="")


# ---------------------------------------------------------------------------
# Listing
# ---------------------------------------------------------------------------

def _volume() -> dict[str, Any]:
    """Room on the pod's models volume, and its FUK_PREFETCH. Empty when unknown."""
    w = pod_bridge.W
    res = pod_bridge.ssh(f'echo "space $(df -B1 --output=size,avail {w}/models 2>/dev/null | tail -1)"; '
                         f'. {w}/.pod_env 2>/dev/null; echo "prefetch ${{FUK_PREFETCH:-}}"',
                         timeout=30, check=False)
    out: dict[str, Any] = {"prefetch": []}
    for line in res.stdout.splitlines():
        name, *values = line.split() or [""]
        if name == "prefetch":
            out["prefetch"] = values
        elif (name == "space" and len(values) == 2 and all(v.isdigit() for v in values)
                and int(values[0]) <= MAX_VOLUME):
            out["total_bytes"], out["free_bytes"] = int(values[0]), int(values[1])
    return out


async def listing() -> dict[str, Any]:
    data = await call("GET", "")
    try:
        volume = await asyncio.to_thread(_volume)
    except PodError:
        volume = {"prefetch": []}             # the list is still worth showing
    return {**data, **volume}


# ---------------------------------------------------------------------------
# Downloads
#
# A download started here has its own record until the uploads are done, and
# then follows the pod's job. Same shape as the pod's records, so the panel
# polls either.
# ---------------------------------------------------------------------------

_records: dict[str, dict] = {}
_lock = threading.Lock()


class _Report:
    """What _fetch_model reports to, in place of a generation's job record."""

    def __init__(self, record: dict):
        self.record = record

    def say(self, line: str, level: str = "info", phase: str | None = None) -> None:
        pod_bridge._log(f"models: {line}", level)
        self.record["current"] = line

    def _publish(self, **fields) -> None:
        if fields.get("phase"):
            self.record["current"] = fields["phase"].replace("pod: ", "")

    def cancelled(self) -> bool:
        return False


def _public(record: dict) -> dict:
    return {k: v for k, v in record.items() if k != "pod_job"}


def _uploading() -> list[dict]:
    """Downloads that haven't been handed to the pod yet (it doesn't list them)."""
    return [r for r in list(_records.values()) if r["status"] == "running" and not r["pod_job"]]


async def _fetch(record: dict, row: dict) -> None:
    try:
        async with _client() as client:
            pod_job = await pod_bridge._fetch_model(client, _Report(record), row, wait=False)
    except Exception as exc:                  # noqa: BLE001 — shown on the model's row
        record.update(status="failed", current=None, error=str(exc) or type(exc).__name__)
        pod_bridge._log(f"models: {row['key']}: {record['error']}", "warning")
        return
    if pod_job:
        record["pod_job"] = pod_job
    else:                                     # everything missing was uploaded
        record.update(status="completed", current=None, completed=record["total"])


async def download(key: str) -> dict[str, Any]:
    manage = await call("GET", "")
    row = next((m for m in manage.get("models", []) if m["key"] == key), None)
    if row is None:
        raise PodError(f"The pod doesn't know a model called '{key}'. "
                       f"Sync your configs in Utilities → Pod.")
    missing = [c for c in row.get("components", []) if not c.get("present")]
    if not missing:                           # Verify, or a model with its own installer
        return await call("POST", f"/{_key(key)}/download", json={})

    with _lock:
        record = next((r for r in _uploading() if r["model"] == key), None)
        if record:
            return {"success": True, "job_id": record["id"], "total": record["total"], "joined": True}
        record = {"id": f"pod-{uuid.uuid4().hex[:12]}", "model": key, "status": "running",
                  "started_at": time.time(), "total": len(missing), "completed": 0,
                  "current": None, "failed": [], "error": None, "pod_job": None}
        _records[record["id"]] = record
    # Its own thread: the bridge's Hugging Face check blocks.
    threading.Thread(target=lambda: asyncio.run(_fetch(record, row)),
                     name=f"pod-dl-{key}", daemon=True).start()
    return {"success": True, "job_id": record["id"], "total": record["total"]}


async def job(job_id: str) -> dict[str, Any]:
    record = _records.get(job_id)
    if record and not record["pod_job"]:
        return _public(record)
    pod_job = record["pod_job"] if record else job_id
    pod_bridge._pod()
    try:
        async with _client(15) as client:
            r = await client.get(f"{MANAGE}/jobs/{_key(pod_job)}")
    except httpx.HTTPError as exc:            # a blip: the panel asks again
        raise PodError("The pod isn't answering.") from exc
    if r.status_code == 404:
        # Its FUK restarted (a config sync does that) and took the download along.
        return {"id": job_id, "status": "failed", "total": 0, "completed": 0, "current": None,
                "failed": [], "error": "the pod's FUK restarted. Start the download again."}
    if r.status_code != 200:
        raise PodError(pod_bridge._detail(r))
    return {**r.json(), "id": job_id}


async def jobs() -> dict[str, Any]:
    pod_jobs = (await call("GET", "/jobs", timeout=15)).get("jobs", [])
    return {"jobs": [_public(r) for r in _uploading()] + pod_jobs}


# ---------------------------------------------------------------------------
# Delete
# ---------------------------------------------------------------------------

async def _refuse_if_in_use(key: str) -> None:
    """Deleting under a pod job could fail it halfway through, hours in."""
    # The slot is held from before the pod itself is busy: a job first sends its
    # inputs and fetches the weights it lacks.
    busy = [b for b in await asyncio.to_thread(pod_bridge.pod_busy) if b != "downloads"]
    if job_slots.holder("pod") or busy:
        raise PodError(f"The pod is busy with {' and '.join(busy) or 'a job'}, which may be using "
                       f"this model. Delete it when that's done.")
    if pod_bridge.prefetch_state["running"]:
        raise PodError("FUK is still sending the pod the models on its prefetch list. "
                       "Try again in a moment.")
    if any(j["model"] == key and j["status"] == "running" for j in (await jobs())["jobs"]):
        raise PodError(f"{key} is still downloading on the pod.")


async def delete(key: str, confirm: bool) -> dict[str, Any]:
    """The pod's own two-step delete: a plan first, files shared with other models kept."""
    if confirm:
        await _refuse_if_in_use(key)
    result = await call("POST", f"/{_key(key)}/delete", timeout=300, json={"confirm": confirm})
    if confirm:
        pod_bridge._log(f"models: deleted {key}, {result.get('freed_bytes', 0) / 1e9:.1f} GB freed")
    return result
