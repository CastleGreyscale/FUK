"""
Pod endpoints — /api/pod/*

Backs the Pod panel, the "Run on pod" checkboxes and the Models tab's Pod view.
The work is in pod_bridge.py and pod_models.py; these routes only expose it. The same code runs on the pod
itself, where only /api/pod/rescan-loras matters (the workstation calls it after
adding a LoRA there).
"""

from __future__ import annotations

import asyncio
from typing import Optional

from fastapi import HTTPException
from pydantic import BaseModel

import pod_bridge
import pod_models
import runpod_api


class ConnectRequest(BaseModel):
    ip: str
    port: int
    pod_id: Optional[str] = None


class SyncRequest(BaseModel):
    force: bool = False


class StopRequest(BaseModel):
    force: bool = False


class RunPodSettings(BaseModel):
    """Any subset of runpod_api.DEFAULTS. api_key is write-only."""
    api_key: Optional[str] = None
    image: Optional[str] = None
    registry_name: Optional[str] = None
    template_id: Optional[str] = None
    gpu_types: Optional[list] = None
    data_center_ids: Optional[list] = None
    network_volume_id: Optional[str] = None
    disk_gb: Optional[int] = None
    prefetch: Optional[str] = None
    personal_public_key: Optional[str] = None
    idle_minutes: Optional[int] = None
    pod_idle_minutes: Optional[int] = None


class PodLoraDownload(BaseModel):
    paths: Optional[list] = None


class PodModelDelete(BaseModel):
    confirm: bool = False


async def _models(coro, activity: bool = False):
    """Await a pod_models call; a failure comes back as readable text."""
    if activity:
        runpod_api._touch_activity()         # someone is using the pod: restart the auto-stop clock
    try:
        return await coro
    except pod_bridge.PodError as exc:
        raise HTTPException(status_code=409, detail=str(exc))


async def _call(fn, *args):
    """Run a blocking pod/RunPod call; every failure comes back as readable text."""
    try:
        return await asyncio.to_thread(fn, *args)
    except (pod_bridge.PodError, runpod_api.RunPodError) as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    except Exception as exc:             # noqa: BLE001 — e.g. an API reply in a shape we didn't expect
        raise HTTPException(status_code=502,
                            detail=f"Unexpected error ({type(exc).__name__}): {exc}")


def setup_pod_routes(app, *, generation_backend, log) -> None:

    runpod_api.start_idle_watch()

    @app.get("/api/pod/status")
    async def pod_status():
        """Connection, pod health, GPU, busy state, Start progress and billing. Polled."""
        try:
            out = await asyncio.to_thread(pod_bridge.status)
        except pod_bridge.PodError as exc:
            out = {"configured": True, "connected": False, "error": str(exc)}
        out["start"] = runpod_api.progress()
        out["billing"] = await asyncio.to_thread(runpod_api.billing)
        out["api_key_set"] = bool(runpod_api.load_settings().get("api_key"))
        return out

    @app.get("/api/pod/runpod/settings")
    async def get_runpod_settings():
        return runpod_api.public_settings()

    @app.post("/api/pod/runpod/settings")
    async def set_runpod_settings(request: RunPodSettings):
        changes = request.model_dump(exclude_none=True)
        if changes.get("api_key") == "":
            changes.pop("api_key")          # a blank field means "keep the current key"
        runpod_api.save_settings(changes)
        return runpod_api.public_settings()

    @app.post("/api/pod/runpod/template")
    async def create_template():
        """Create the FUK pod template on RunPod (ports, keys, env, CUDA floor)."""
        return await _call(runpod_api.create_template)

    @app.post("/api/pod/start")
    async def start_pod():
        """Start a pod from the template; progress arrives via /api/pod/status."""
        try:
            runpod_api.start_async()
        except runpod_api.RunPodError as exc:
            raise HTTPException(status_code=409, detail=str(exc))
        return {"started": True}

    @app.post("/api/pod/stop")
    async def stop_pod(request: StopRequest):
        """Terminate the pod started from here, once nothing is left to bring back."""
        return await _call(runpod_api.stop, request.force)

    @app.post("/api/pod/connect")
    async def pod_connect(request: ConnectRequest):
        """Point at a pod (IP + port from RunPod's 'SSH over exposed TCP'), connect, sync configs."""
        return await _call(pod_bridge.connect, request.ip, str(request.port), request.pod_id)

    @app.post("/api/pod/sync")
    async def pod_sync(request: SyncRequest):
        """Push configs + tags/seeds if they changed (or always, with force)."""
        return {"result": await _call(pod_bridge.sync_config, request.force)}

    @app.get("/api/pod/key")
    async def pod_key():
        """The pod-only public key, created on first call. Goes in the pod template."""
        return {"public_key": await asyncio.to_thread(pod_bridge.ensure_key)}

    # The Models tab's Pod view. Same paths and answers as /api/models/manage,
    # minus what makes no sense for a pod (HF token, storage check) and the
    # enabled switch, which the next config sync would overwrite.

    @app.get("/api/pod/models")
    async def pod_model_list():
        return await _models(pod_models.listing())

    @app.get("/api/pod/models/sizes")
    async def pod_model_sizes(keys: str = ""):
        return await _models(pod_models.call("GET", "/sizes", params={"keys": keys}))

    @app.get("/api/pod/models/jobs")
    async def pod_model_jobs():
        return await _models(pod_models.jobs())

    @app.get("/api/pod/models/jobs/{job_id}")
    async def pod_model_job(job_id: str):
        return await _models(pod_models.job(job_id))

    @app.post("/api/pod/models/tools/{key}/download")
    async def pod_tool_download(key: str):
        return await _models(pod_models.call(
            "POST", f"/tools/{pod_models._key(key)}/download"), activity=True)

    @app.get("/api/pod/models/{key}/loras/sizes")
    async def pod_lora_sizes(key: str):
        return await _models(pod_models.call("GET", f"/{pod_models._key(key)}/loras/sizes"))

    @app.post("/api/pod/models/{key}/loras/download")
    async def pod_lora_download(key: str, request: PodLoraDownload):
        return await _models(pod_models.call(
            "POST", f"/{pod_models._key(key)}/loras/download",
            json=request.model_dump(exclude_none=True)), activity=True)

    @app.post("/api/pod/models/{key}/download")
    async def pod_model_download(key: str):
        return await _models(pod_models.download(key), activity=True)

    @app.post("/api/pod/models/{key}/delete")
    async def pod_model_delete(key: str, request: PodModelDelete):
        return await _models(pod_models.delete(key, request.confirm), activity=True)

    @app.post("/api/pod/rescan-loras")
    async def rescan_loras():
        """Pod side: pick up LoRA files added since the server started."""
        await asyncio.to_thread(generation_backend._scan_lora_dirs)
        return {"loras": len(generation_backend.get_available_loras())}
