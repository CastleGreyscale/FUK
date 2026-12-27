"""
LoRA Dataset Endpoints
FastAPI router for dataset creation, streaming, curation, and export.

Register with: setup_dataset_routes(app, generation_backend, datasets_root)
"""

import asyncio
import json
import uuid
from pathlib import Path
from typing import Optional, List

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

import job_slots
from lora_dataset_manager import (
    get_variation_presets,
    set_prompt_config,
    set_dataset_model,
    set_dataset_negative_prompt,
    get_dataset_models,
    dataset_jobs,
    create_dataset_job,
    adopt_dataset_job,
    run_dataset_job,
    rerun_single_variation,
    export_approved,
)

router = APIRouter(prefix="/api/dataset", tags=["dataset"])

# Injected by setup_dataset_routes
_generation_backend = None
_datasets_root: Optional[Path] = None
_prompt_config: Optional[dict] = None  # defaults["lora_dataset"]["variation_prompts"]
_resolve_path = None                   # resolve_input_path fn from the main server


# ============================================================================
# Request / Response models
# ============================================================================

class CreateDatasetRequest(BaseModel):
    subject_name: str
    subject_type: str                    # character | object | environment
    source_paths: List[str]
    selected_packs: List[str]
    excluded_variation_ids: List[str] = []
    params: dict = {}
    # Generate on the connected RunPod pod (pod_bridge.run_dataset_remote).
    # The job is still created here; images come back as they finish.
    remote: bool = False


class AdoptRequest(BaseModel):
    job_id: str
    job_dir: str                         # on this machine, with dataset_manifest.json + sources/
    variation_id: Optional[str] = None   # rerun just this one


class ApproveRequest(BaseModel):
    variation_id: str
    approved: bool


# ============================================================================
# Job slot
# ============================================================================

async def _claim_slot(slot: str) -> tuple:
    """Claim the slot for a dataset job. Returns (slot id, state): the caller
    puts the job (and for a rerun its variation) in state, which is what the
    job strip shows. Raises SlotBusy (409)."""
    state = {"job": None, "variation": None}
    slot_id = f"dataset:{uuid.uuid4()}"

    def view() -> dict:
        job, variation = state["job"] or {}, state["variation"]
        if variation:
            return {"status": {"completed": "complete"}.get(variation["status"], variation["status"]),
                    "phase": f"rerunning {variation.get('label', '')}", "error": variation.get("error")}
        total = len(job.get("variations") or [])
        done = sum(v["status"] in ("completed", "failed") for v in job.get("variations") or [])
        # A cancel lets the current image finish; until then it's on its way out.
        return {"status": "cancelled" if job.get("cancelled") else job.get("status", "queued"),
                "phase": job.get("pod_phase") or job.get("subject_name"), "error": job.get("error"),
                "progress": job.get("progress"), "current_step": done, "total_steps": total}

    await job_slots.claim(slot, slot_id, "dataset", view=view)
    return slot_id, state


# ============================================================================
# Endpoints
# ============================================================================

@router.get("/presets")
async def get_presets():
    """Return the full variation preset library (derived from defaults.json)."""
    return get_variation_presets()


@router.get("/list")
async def list_jobs():
    """Return all jobs with summary status."""
    summaries = []
    for job in dataset_jobs.values():
        total = len(job["variations"])
        done = sum(1 for v in job["variations"] if v["status"] in ("completed", "failed"))
        summaries.append({
            "job_id":       job["job_id"],
            "subject_name": job["subject_name"],
            "subject_type": job["subject_type"],
            "created":      job["created"],
            "status":       job["status"],
            "progress":     job["progress"],
            "total":        total,
            "completed":    done,
        })
    summaries.sort(key=lambda j: j["created"], reverse=True)
    return summaries


@router.post("/create")
async def create_job(request: CreateDatasetRequest):
    """Create and start a new dataset generation job."""
    if not request.source_paths:
        raise HTTPException(status_code=400, detail="At least one source image is required")
    if not request.selected_packs:
        raise HTTPException(status_code=400, detail="At least one variation pack must be selected")
    if request.subject_type not in get_variation_presets():
        raise HTTPException(status_code=400, detail=f"Unknown subject_type: {request.subject_type!r}")

    model = request.params.get("model")
    if model and model not in get_dataset_models():
        raise HTTPException(
            status_code=400,
            detail=f"Model {model!r} is not a dataset builder option — "
                   f"configured: {', '.join(get_dataset_models())}",
        )

    # Resolve API-relative paths (e.g. api/project/cache/...) to absolute filesystem paths
    resolved_sources = []
    for p in request.source_paths:
        resolved = _resolve_path(p) if _resolve_path else None
        if resolved and resolved.exists():
            resolved_sources.append(str(resolved))
        else:
            resolved_sources.append(p)  # pass through; manager will skip if not found

    # Claimed before the job exists, so a refused one leaves no folder behind.
    slot_id, state = await _claim_slot("pod" if request.remote else "local")
    try:
        job_id = create_dataset_job(
            datasets_root=_datasets_root,
            subject_name=request.subject_name,
            subject_type=request.subject_type,
            source_paths=resolved_sources,
            selected_packs=request.selected_packs,
            params=request.params,
            prompt_config=_prompt_config,
            excluded_variation_ids=request.excluded_variation_ids or [],
        )
    except BaseException:
        job_slots.release(slot_id, forget=True)
        raise
    state["job"] = dataset_jobs[job_id]

    if request.remote:
        import pod_bridge
        dataset_jobs[job_id]["remote"] = True
        work = pod_bridge.run_dataset_remote(job_id)
    else:
        work = run_dataset_job(job_id, _generation_backend)
    job_slots.launch(slot_id, work)
    return {"job_id": job_id, "status": "queued"}


@router.post("/adopt")
async def adopt_job(request: AdoptRequest):
    """Pod side: run a job another FUK created, from the folder it pushed here.

    Variations and seeds come from its manifest, so the set is the one the
    workstation planned. With variation_id, rerun only that image.
    """
    existing = dataset_jobs.get(request.job_id)
    if request.variation_id:
        job = existing or adopt_dataset_job(request.job_id, Path(request.job_dir), status="complete")
        variation = next((v for v in job["variations"] if v["id"] == request.variation_id), None)
        if not variation:
            raise HTTPException(status_code=404, detail=f"Variation {request.variation_id!r} not found")
        if variation["status"] == "running":
            raise HTTPException(status_code=409, detail="Variation is already running")
        slot_id, state = await _claim_slot("local")
        state.update(job=job, variation=variation)
        # Before replying, so the workstation's first poll can't read the old result.
        variation["status"] = "running"
        job_slots.launch(slot_id, rerun_single_variation(request.job_id, request.variation_id,
                                                         _generation_backend))
        return {"job_id": request.job_id, "status": "rerunning"}

    if existing and existing["status"] in ("queued", "running"):
        raise HTTPException(status_code=409, detail="That dataset job is already running here")
    slot_id, state = await _claim_slot("local")
    try:
        state["job"] = adopt_dataset_job(request.job_id, Path(request.job_dir))
    except BaseException as e:
        job_slots.release(slot_id, forget=True)
        if isinstance(e, FileNotFoundError):
            raise HTTPException(status_code=404, detail=str(e))
        raise
    job_slots.launch(slot_id, run_dataset_job(request.job_id, _generation_backend))
    return {"job_id": request.job_id, "status": "queued"}


@router.get("/{job_id}/stream")
async def stream_job(job_id: str):
    """SSE stream — sends job state updates until the job finishes."""
    if job_id not in dataset_jobs:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")

    async def event_generator():
        last_snapshot = None
        idle_ticks = 0
        job_dir = Path(dataset_jobs[job_id]["job_dir"])

        while True:
            job = dataset_jobs.get(job_id)
            if not job:
                yield _sse({"status": "not_found"})
                break

            # Build a compact snapshot for diffing. image_url is included so the
            # client renders thumbnails straight from the stream — no per-thumbnail
            # full-job fetch — and a newly-written image flips the snapshot, which
            # pushes it out automatically.
            snapshot = {
                "status":      job["status"],
                "progress":    round(job["progress"], 4),
                "current_idx": job["current_idx"],
                "total":       len(job["variations"]),
                "variations":  [
                    {
                        "id":        v["id"],
                        "label":     v["label"],
                        "status":    v["status"],
                        "approved":  v.get("approved"),
                        "error":     v.get("error"),
                        # Only expose the image once the variation is finished. The
                        # file exists() the moment generation starts writing it, so
                        # gating on exists() alone serves a half-written PNG (renders
                        # as a partial image, cut off vertically). status flips to
                        # "completed" only after the backend has closed the file.
                        "image_url": (str(p) if v["status"] == "completed" and (p := job_dir / "generated" / v["id"] / "generated.png").exists() else None),
                    }
                    for v in job["variations"]
                ],
            }
            if job["status"] in ("running", "queued"):
                cur = job["variations"][job["current_idx"]] if job["current_idx"] < len(job["variations"]) else None
                snapshot["current_label"] = cur["label"] if cur else ""
            if job.get("remote"):
                snapshot["remote"] = True
                snapshot["pod_phase"] = job.get("pod_phase")
            if job.get("error"):
                snapshot["error"] = job["error"]

            if snapshot != last_snapshot:
                yield _sse(snapshot)
                last_snapshot = snapshot
                idle_ticks = 0
            else:
                idle_ticks += 1
                # Heartbeat (~every 10s) so the connection never goes idle while a
                # single large variation is generating. Without this, proxies/browsers
                # and the give-up timer below can drop a stream that is still working.
                if idle_ticks % 20 == 0:
                    yield ": ping\n\n"

            # Terminal states — send final event then stop
            if job["status"] in ("complete", "failed", "cancelled"):
                break

            # Give up only if the job is genuinely stuck — no change at all for
            # ~30 min. A single 1328px Qwen-Edit generation can legitimately run
            # for several minutes, so this must be well above any one variation.
            if idle_ticks > 3600:
                break

            await asyncio.sleep(0.5)

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@router.get("/{job_id}")
async def get_job(job_id: str):
    """Return full job detail including manifest."""
    job = dataset_jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")

    job_dir = Path(job["job_dir"])

    # Enrich variations with image URL if generated
    enriched_variations = []
    for v in job["variations"]:
        img_path = job_dir / "generated" / v["id"] / "generated.png"
        # Gate on completed status, not just existence — a mid-generation file is
        # only partially written and would render as a vertically-cut image.
        ready = v.get("status") == "completed" and img_path.exists()
        enriched_variations.append({
            **v,
            "image_url": str(img_path) if ready else None,
            # A rerun overwrites generated.png in place, so the path never changes
            # and the browser keeps showing its cached copy. The mtime goes on the
            # URL as a version so a rewritten file gets a fresh request.
            "image_version": img_path.stat().st_mtime_ns if ready else None,
        })

    cur_idx = job.get("current_idx", 0)
    cur = job["variations"][cur_idx] if cur_idx < len(job["variations"]) else None

    return {
        **{k: job[k] for k in ("job_id", "subject_name", "subject_type", "created", "status", "progress", "params")},
        "source_paths": job["source_paths"],
        "variations":   enriched_variations,
        "total":        len(job["variations"]),
        "current_idx":  cur_idx,
        "current_label": cur["label"] if cur else "",
        "approved_count": sum(1 for v in job["variations"] if v.get("approved") is True),
        "remote":       bool(job.get("remote")),
        "pod_phase":    job.get("pod_phase"),
        "error":        job.get("error"),
    }


@router.post("/{job_id}/approve")
async def approve_variation(job_id: str, request: ApproveRequest):
    """Set approved state for a single variation."""
    job = dataset_jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")

    for v in job["variations"]:
        if v["id"] == request.variation_id:
            v["approved"] = request.approved
            from lora_dataset_manager import _save_manifest
            _save_manifest(job)
            return {"ok": True, "variation_id": request.variation_id, "approved": request.approved}

    raise HTTPException(status_code=404, detail=f"Variation {request.variation_id!r} not found")


@router.post("/{job_id}/rerun/{variation_id}")
async def rerun_variation(job_id: str, variation_id: str,
                          remote: bool = False):
    """Re-generate a single variation, replacing its previous output (on the pod with remote)."""
    job = dataset_jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
    variation = next((v for v in job["variations"] if v["id"] == variation_id), None)
    if not variation:
        raise HTTPException(status_code=404, detail=f"Variation {variation_id!r} not found")
    if variation["status"] == "running":
        raise HTTPException(status_code=409, detail="Variation is already running")
    slot_id, state = await _claim_slot("pod" if remote else "local")
    state.update(job=job, variation=variation)
    if remote:
        import pod_bridge
        # The local runner would set these itself; here the UI must see the
        # rerun start before the pod is even reached.
        variation.update(status="running", error=None, approved=None)
        work = pod_bridge.run_dataset_remote(job_id, variation_id)
    else:
        work = rerun_single_variation(job_id, variation_id, _generation_backend)
    job_slots.launch(slot_id, work)
    return {"ok": True, "variation_id": variation_id}


@router.post("/{job_id}/cancel")
async def cancel_job(job_id: str):
    """Signal the running job to stop after the current variation completes."""
    job = dataset_jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
    if job["status"] not in ("queued", "running"):
        return {"ok": False, "detail": f"Job is already {job['status']}"}
    job["cancelled"] = True
    return {"ok": True}


class ExportRequest(BaseModel):
    target_dir: Optional[str] = None   # if omitted, defaults to job's approved/ subfolder


@router.post("/{job_id}/export")
async def export_job(job_id: str, request: ExportRequest = ExportRequest()):
    """Copy all approved images to target_dir (or job's approved/ if not specified)."""
    if job_id not in dataset_jobs:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")

    try:
        count, out_dir = export_approved(job_id, request.target_dir)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    return {"ok": True, "exported": count, "path": out_dir}


# ============================================================================
# SSE helper
# ============================================================================

def _sse(data: dict) -> str:
    return f"data: {json.dumps(data)}\n\n"


# ============================================================================
# Setup
# ============================================================================

def setup_dataset_routes(app, generation_backend, datasets_root: Path, defaults: dict = None, resolve_input_path=None):
    """Register the dataset router and inject dependencies."""
    global _generation_backend, _datasets_root, _prompt_config, _resolve_path
    _generation_backend = generation_backend
    _datasets_root = datasets_root
    lora_dataset_cfg = (defaults or {}).get("lora_dataset", {})
    _prompt_config = lora_dataset_cfg.get("variation_prompts")
    set_prompt_config(_prompt_config)
    set_dataset_model(lora_dataset_cfg.get("model"), lora_dataset_cfg.get("model_options"))
    set_dataset_negative_prompt(lora_dataset_cfg.get("negative_prompt"))
    _resolve_path = resolve_input_path
    _datasets_root.mkdir(parents=True, exist_ok=True)
    app.include_router(router)
