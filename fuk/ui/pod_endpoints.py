"""
Pod endpoints — /api/pod/*

Backs the Pod panel and the "Run on pod" checkboxes. The work is in
pod_bridge.py; these routes only expose it. The same code runs on the pod
itself, where only /api/pod/rescan-loras matters (the workstation calls it after
adding a LoRA there).
"""

from __future__ import annotations

import asyncio
from typing import Optional

from fastapi import HTTPException
from pydantic import BaseModel

import pod_bridge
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


def _http(exc: pod_bridge.PodError) -> HTTPException:
    return HTTPException(status_code=409, detail=str(exc))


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
        try:
            return await asyncio.to_thread(runpod_api.create_template)
        except (runpod_api.RunPodError, pod_bridge.PodError) as exc:
            raise HTTPException(status_code=409, detail=str(exc))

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
        try:
            return await asyncio.to_thread(runpod_api.stop, request.force)
        except runpod_api.RunPodError as exc:
            raise HTTPException(status_code=409, detail=str(exc))

    @app.post("/api/pod/connect")
    async def pod_connect(request: ConnectRequest):
        """Point at a pod (IP + port from RunPod's 'SSH over exposed TCP'), connect, sync configs."""
        try:
            return await asyncio.to_thread(pod_bridge.connect, request.ip, str(request.port),
                                           request.pod_id)
        except pod_bridge.PodError as exc:
            raise _http(exc)

    @app.post("/api/pod/sync")
    async def pod_sync(request: SyncRequest):
        """Push configs + tags/seeds if they changed (or always, with force)."""
        try:
            return {"result": await asyncio.to_thread(pod_bridge.sync_config, request.force)}
        except pod_bridge.PodError as exc:
            raise _http(exc)

    @app.get("/api/pod/key")
    async def pod_key():
        """The pod-only public key, created on first call. Goes in the pod template."""
        return {"public_key": await asyncio.to_thread(pod_bridge.ensure_key)}

    @app.post("/api/pod/rescan-loras")
    async def rescan_loras():
        """Pod side: pick up LoRA files added since the server started."""
        await asyncio.to_thread(generation_backend._scan_lora_dirs)
        return {"loras": len(generation_backend.get_available_loras())}
