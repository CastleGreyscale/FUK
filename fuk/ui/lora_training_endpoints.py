"""
LoRA Training endpoints — /api/training/*

HTTP layer over lora_training_manager. Dependencies (generation backend, VRAM
eviction, roots) are injected by setup_training_routes(); nothing here imports
fuk_web_server (see the webserver re-import trap).
"""

import asyncio
import json
import os
from pathlib import Path
from typing import List, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from core.lora_training import projects as proj_mod
from core.lora_training.annotate import available_annotators
from core.lora_training.config import ConfigError
from core.lora_training.diffsynth_train import BASE_MODELS
from lora_training_manager import TrainingManager

router = APIRouter(prefix="/api/training", tags=["lora-training"])

_manager: Optional[TrainingManager] = None
_defaults: dict = {}
_config_dir: Optional[Path] = None
_generation_backend = None


def _mgr() -> TrainingManager:
    if _manager is None:
        raise HTTPException(503, "Training routes not initialised")
    return _manager


def _project(path: str) -> Path:
    if not path:
        raise HTTPException(400, "No project given")
    p = Path(path).expanduser()
    if not (p / "project.toml").exists():
        raise HTTPException(404, f"Not a training project (no project.toml): {p}")
    return p


def _bad(e: Exception):
    raise HTTPException(400, str(e))


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

class Settings(BaseModel):
    name: str = ""
    description: str = ""
    trigger_word: str = ""
    caption_prompt: str = ""
    caption_model: str = ""
    caption_max_size: int = 1024
    overwrite_captions: bool = False
    model_id: str = "Qwen/Qwen-Image"
    learning_rate: str = "5e-5"
    network_dim: int = 32
    max_epochs: int = 16
    num_repeats: int = 1
    resolution: int = 1024
    lora_target_modules: str = "musubi_parity"
    enable_model_cpu_offload: bool = True
    enable_optimizer_cpu_offload: bool = False
    control_training: bool = False
    control_source: str = "annotate"     # annotate | folder
    control_dir: str = ""
    annotator: str = "openpose"
    control_fallback: str = "canny"


class CreateRequest(BaseModel):
    source_dir: str
    settings: Settings
    replace_existing: bool = False


class ProjectRequest(BaseModel):
    project: str


class TrainRequest(BaseModel):
    project: str
    remote: bool = False                # on the connected RunPod pod (pod_bridge)


class SettingsRequest(BaseModel):
    project: str
    settings: Settings


class CaptionEdit(BaseModel):
    project: str
    filename: str
    caption: str


class DeleteRequest(BaseModel):
    project: str
    filenames: List[str]


class CaptionStart(BaseModel):
    project: str
    overwrite: Optional[bool] = None


class AnnotateStart(BaseModel):
    project: str
    overwrite: bool = False


class RegisterRequest(BaseModel):
    project: str
    checkpoint: str                     # LoRA key, e.g. "my_char/epoch-11"
    display_name: str = ""
    inject_text: str = ""
    default_strength: float = 0.8


# ---------------------------------------------------------------------------
# Config / projects
# ---------------------------------------------------------------------------

@router.get("/config")
async def training_config():
    m = _mgr()
    t = _defaults.get("lora_training", {})
    return {
        "projects_root": str(m.projects_root),
        "loras_root": str(m.loras_root),
        "models_root": str(m.models_root),
        "default_caption_model": m.llm.LLM_MODEL,
        "base_models": [{"id": k, "label": v} for k, v in BASE_MODELS.items()],
        "annotators": available_annotators(m.models_root),
        "presets": t.get("presets", {}),
        "new_project": t.get("new_project", {}),
    }


@router.get("/projects")
async def list_projects():
    return {"projects": await asyncio.to_thread(proj_mod.list_projects, _mgr().projects_root)}


@router.post("/create")
async def create_project(req: CreateRequest):
    m = _mgr()
    if m.running() and m.job.project.name == req.settings.name:
        raise HTTPException(409, "That project has a job running")
    try:
        result = await asyncio.to_thread(
            proj_mod.create_project, m.projects_root, req.settings.model_dump(),
            req.source_dir, m.models_root, req.replace_existing)
    except ConfigError as e:
        exists = "already has" in str(e)
        raise HTTPException(409 if exists else 400, str(e))
    return result


@router.get("/project")
async def get_project(project: str):
    p = _project(project)
    m = _mgr()
    raw_backend = proj_mod._read(p / "project.toml").get("training", {}).get("backend", "")
    try:
        settings = proj_mod.read_settings(p)
    except Exception as e:
        _bad(e)
    return {
        "path": str(p),
        "name": p.name,
        "settings": settings,
        # A curator project set up for musubi switches to DiffSynth on save.
        "foreign_backend": raw_backend if raw_backend not in ("", "diffsynth") else None,
        "last_run": m.last_run(p),
        "outputs": await asyncio.to_thread(m.outputs, p),
    }


@router.post("/settings")
async def save_settings(req: SettingsRequest):
    p = _project(req.project)
    m = _mgr()
    if m.running() and m.job.project == p and m.job.kind == "train":
        raise HTTPException(409, "Training is running for this project")
    try:
        settings = proj_mod.save_settings(p, req.settings.model_dump(), m.models_root)
    except ConfigError as e:
        _bad(e)
    return {"settings": settings}


@router.get("/preflight")
async def preflight(project: str, remote: bool = False):
    try:
        return await asyncio.to_thread(_mgr().preflight, _project(project), remote)
    except ConfigError as e:
        _bad(e)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

@router.get("/dataset")
async def dataset(project: str):
    return await asyncio.to_thread(proj_mod.list_dataset, _project(project))


@router.post("/dataset/caption")
async def edit_caption(req: CaptionEdit):
    try:
        proj_mod.set_caption(_project(req.project), req.filename, req.caption)
    except ConfigError as e:
        _bad(e)
    return {"ok": True}


@router.post("/dataset/delete")
async def delete_images(req: DeleteRequest):
    m = _mgr()
    p = _project(req.project)
    if m.running() and m.job.project == p:
        raise HTTPException(409, "A job is running on this dataset")
    return proj_mod.delete_images(p, req.filenames)


@router.get("/control-images")
async def control_images(project: str):
    try:
        cfg = _mgr().config(_project(project))
    except ConfigError as e:
        _bad(e)
    return await asyncio.to_thread(proj_mod.list_control_images, cfg)


# ---------------------------------------------------------------------------
# Jobs
# ---------------------------------------------------------------------------

@router.post("/caption")
async def start_caption(req: CaptionStart):
    try:
        return await asyncio.to_thread(_mgr().start_caption, _project(req.project), req.overwrite)
    except ConfigError as e:
        raise HTTPException(409, str(e))


@router.post("/annotate")
async def start_annotate(req: AnnotateStart):
    try:
        return await asyncio.to_thread(_mgr().start_annotate, _project(req.project), req.overwrite)
    except ConfigError as e:
        raise HTTPException(409, str(e))


@router.post("/train")
async def start_train(req: TrainRequest):
    m = _mgr()
    start = m.start_train_remote if req.remote else m.start_train
    try:
        return await asyncio.to_thread(start, _project(req.project))
    except ConfigError as e:
        raise HTTPException(409, str(e))


@router.post("/stop")
async def stop():
    return {"stopping": _mgr().stop()}


@router.get("/status")
async def status(log_from: int = 0):
    m = _mgr()
    return {"job": m.job.to_dict(log_from) if m.job else None, "running": m.running()}


# ---------------------------------------------------------------------------
# After training
# ---------------------------------------------------------------------------

@router.post("/analyze-captions")
async def analyze_captions(req: ProjectRequest):
    try:
        result = await asyncio.to_thread(_mgr().analyze_captions, _project(req.project))
    except FileNotFoundError as e:
        _bad(e)
    stats = result["stats"]
    return {
        "paths": result["paths"],
        "captions_analyzed": stats["captions_analyzed"],
        "captions_total": stats["captions_total"],
        "trigger_word": stats["trigger_word"],
        "generated_at": stats["generated_at"],
        "unigrams": stats["unigrams"][:30],
        "bigrams": stats["bigrams"][:30],
        "trigrams": stats["trigrams"][:30],
    }


@router.get("/caption-analysis")
async def caption_analysis(project: str):
    path = _project(project) / "caption_analysis.json"
    if not path.exists():
        return {"exists": False}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {"exists": True, **{k: data.get(k) for k in (
        "generated_at", "trigger_word", "captions_analyzed", "captions_total")},
        "unigrams": data.get("unigrams", [])[:30], "bigrams": data.get("bigrams", [])[:30],
        "trigrams": data.get("trigrams", [])[:30]}


# Which generation models a trained LoRA is offered for, by base model. A
# control-trained LoRA continues the control-union adapter, so it belongs with
# the control-union pipeline.
_LORA_MODELS = {
    ("Qwen/Qwen-Image", False): ["qwen_image", "qwen_image_control_union", "qwen_eligen"],
    ("Qwen/Qwen-Image", True): ["qwen_image_control_union"],
    ("Qwen/Qwen-Image-2512", False): ["qwen_image_2512", "qwen_image_control_union_2512"],
    ("Qwen/Qwen-Image-2512", True): ["qwen_image_control_union_2512"],
}


@router.post("/register")
async def register_lora(req: RegisterRequest):
    """Add a checkpoint to defaults_loras.json, with trigger word and inject text."""
    m = _mgr()
    p = _project(req.project)
    settings = proj_mod.read_settings(p)
    match = next((o for o in m.outputs(p) if o["key"] == req.checkpoint), None)
    if not match:
        raise HTTPException(404, f"Checkpoint not found: {req.checkpoint}")

    path = _config_dir / "defaults_loras.json"
    data = json.loads(path.read_text())
    base = Path(data.get("defined_loras_path") or "").expanduser()
    file_path = Path(match["path"])
    try:
        rel = str(file_path.relative_to(base)) if str(base) not in ("", ".") else str(file_path)
    except ValueError:
        rel = str(file_path)

    name = (req.display_name or p.name).strip()
    trigger = settings["trigger_word"].strip()
    entry = {
        "name": name,
        "path": rel,
        "model": _LORA_MODELS.get((settings["model_id"], settings["control_training"]), ["qwen_image"]),
        "default_strength": req.default_strength,
        "trigger_word": trigger,
        "inject_text": req.inject_text.strip() or trigger,
    }
    loras = [l for l in data.get("loras", []) if l.get("name") != name]
    loras.append(entry)
    data["loras"] = loras
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    os.replace(tmp, path)
    await asyncio.to_thread(_generation_backend.reload_config)
    return {"ok": True, "entry": entry}


# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------

def setup_training_routes(app, *, generation_backend, evict_gpu, gpu_busy, output_root: Path,
                          config_dir: Path, defaults: dict, log=print):
    """Register /api/training/* and reattach to any run that survived a restart."""
    global _manager, _defaults, _config_dir, _generation_backend
    import llm_endpoints
    import pod_bridge

    _defaults = defaults or {}
    _config_dir = Path(config_dir)
    _generation_backend = generation_backend
    t = _defaults.get("lora_training", {})

    models_root = Path(_defaults.get("models_root") or "").expanduser()
    loras_root = Path(_defaults.get("scanned_loras_path") or models_root / "loras").expanduser()
    projects_root = Path(t.get("projects_root") or output_root / "lora_training").expanduser()

    _manager = TrainingManager(
        projects_root=projects_root, models_root=models_root, loras_root=loras_root,
        captions_data_dir=Path(llm_endpoints.CAPTIONS_DIR),
        evict_gpu=evict_gpu, gpu_busy=gpu_busy,
        rescan_loras=generation_backend._scan_lora_dirs,
        llm=llm_endpoints, log=log, remote_train=pod_bridge.train_remote,
    )
    try:
        _manager.reattach()
    except Exception as e:
        log(f"[TRAINING] Reattach check failed: {e}")
    app.include_router(router)
    log(f"[TRAINING] Projects: {projects_root} · LoRAs → {loras_root}")
