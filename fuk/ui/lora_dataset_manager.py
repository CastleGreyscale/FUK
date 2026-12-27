"""
LoRA Dataset Manager
Manages dataset jobs: variation presets, job state, and sequential generation
using qwen_edit to produce structured training image sets.
"""

import json
import uuid
import shutil
import asyncio
import random
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Dict, Any

import gpu_neighbours

# ============================================================================
# Variation Presets — derived from defaults.json at runtime
# ============================================================================

_prompt_config: Optional[Dict] = None


def set_prompt_config(cfg: Optional[Dict]):
    global _prompt_config
    _prompt_config = cfg or {}


# Edit model the builder generates with — "model" in the lora_dataset block of
# defaults_dataset.json, any models.json key or alias that supports edit_image.
_dataset_model: str = "qwen_edit"
# Per-model overrides from "model_options" in the same block — what the Setup
# panel offers as a switch. Empty means the default model is the only choice.
_dataset_model_options: Dict[str, Dict] = {}


def set_dataset_model(model: Optional[str], options: Optional[Dict] = None):
    global _dataset_model, _dataset_model_options
    _dataset_model = model or "qwen_edit"
    _dataset_model_options = {
        k: v for k, v in (options or {}).items()
        if not k.startswith("_") and isinstance(v, dict)
    }


# "negative_prompt" in the lora_dataset block. Without it the builder inherits
# the Image tab's negative, which has nothing against drawn styles.
_dataset_negative_prompt: str = ""


def set_dataset_negative_prompt(negative_prompt: Optional[str]):
    global _dataset_negative_prompt
    _dataset_negative_prompt = negative_prompt or ""


def get_dataset_models() -> List[str]:
    """Models a job may be created with: the default plus every configured option."""
    return list(dict.fromkeys([_dataset_model, *_dataset_model_options]))


def _generation_kwargs(params: Dict) -> Dict[str, Any]:
    """Sampling kwargs for one variation, from the job's stamped params.

    cfg_scale and denoising_strength are sent only when the job carries a
    value: a model option sets them to null when the model has no use for them
    (Qwen-Image-2.1 is CFG-free and has no img2img), and omitting them keeps
    its runner from logging a dropped-parameter warning on every variation.
    Jobs saved before the model switch have neither key and get the old values.
    Jobs saved before the dataset negative prompt existed get the current one;
    an empty negative is not sent, so the runner falls back to its family default.
    """
    kwargs = {
        "model": params.get("model") or "qwen_edit",
        "steps": params.get("steps", 28),
        "lora": params.get("lora") or None,
        "lora_multiplier": params.get("lora_alpha", 1.0),
    }
    negative = params.get("negative_prompt", _dataset_negative_prompt)
    if negative:
        kwargs["negative_prompt"] = negative
    cfg = params.get("cfg_scale", 5.0)
    if cfg is not None:
        kwargs["guidance_scale"] = cfg
    denoise = params.get("denoising_strength", 1.0)
    if denoise is not None:
        kwargs["denoising_strength"] = denoise
    return kwargs


def _key_to_label(key: str) -> str:
    return key.replace('_', ' ').title()


def get_variation_presets() -> Dict:
    """Build the presets structure from the loaded prompt config."""
    if not _prompt_config:
        return {}
    presets = {}
    for subject_type, subject_data in _prompt_config.items():
        if not isinstance(subject_data, dict):
            continue
        presets[subject_type] = {}
        for pack_key, pack_data in subject_data.items():
            if pack_key == 'base' or not isinstance(pack_data, dict):
                continue
            presets[subject_type][pack_key] = {
                'label': _key_to_label(pack_key),
                'variations': [
                    {'id': var_id, 'label': _key_to_label(var_id)}
                    for var_id in pack_data
                ],
            }
    return presets


# ============================================================================
# Job state tracking (module-level, shared across endpoints)
# ============================================================================

# job_id -> dict with full job state
dataset_jobs: Dict[str, Dict[str, Any]] = {}


# ============================================================================
# Helpers
# ============================================================================

def _safe_name(name: str) -> str:
    """Slug-safe subject name."""
    import re
    return re.sub(r"[^\w\-]", "_", name.lower().strip()).strip("_") or "dataset"


def _build_variation_list(
    subject_type: str,
    selected_packs: List[str],
    seed_strategy: str,
    base_seed: int,
    prompt_config: Optional[Dict] = None,
    excluded_variation_ids: Optional[List[str]] = None,
) -> List[Dict]:
    """Resolve selected pack keys into an ordered variation list with seeds.
    Variations and prompts are sourced entirely from prompt_config
    (defaults.json lora_dataset.variation_prompts).
    """
    excluded = set(excluded_variation_ids or [])
    cfg = prompt_config or _prompt_config or {}
    type_cfg = cfg.get(subject_type, {})
    base_prompt = type_cfg.get("base", "")
    variations = []
    idx = 1
    for pack_key in selected_packs:
        pack_prompts = type_cfg.get(pack_key)
        if not isinstance(pack_prompts, dict):
            continue
        for var_id, var_prompt in pack_prompts.items():
            if var_id in excluded:
                continue
            prompt = f"{base_prompt} {var_prompt}".strip() if base_prompt else var_prompt
            seed = (base_seed + idx) % (2**32) if seed_strategy == "fixed" else random.randint(0, 2**32 - 1)
            variations.append({
                "id":       f"{idx:03d}_{var_id}",
                "pack":     pack_key,
                "label":    _key_to_label(var_id),
                "prompt":   prompt,
                "seed":     seed,
                "status":   "pending",
                "approved": None,
                "error":    None,
            })
            idx += 1
    return variations


def _manifest_dict(job: Dict) -> Dict:
    """Return the dataset_manifest.json representation of a job."""
    return {
        "subject_name": job["subject_name"],
        "subject_type": job["subject_type"],
        "created":      job["created"],
        "sources":      [f"sources/{Path(p).name}" for p in job["source_paths"]],
        "params":       job["params"],
        "variations":   job["variations"],
    }


def _save_manifest(job: Dict):
    job_dir = Path(job["job_dir"])
    manifest_path = job_dir / "dataset_manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(_manifest_dict(job), f, indent=2)


# ============================================================================
# Job creation
# ============================================================================

def create_dataset_job(
    datasets_root: Path,
    subject_name: str,
    subject_type: str,
    source_paths: List[str],
    selected_packs: List[str],
    params: Dict,
    prompt_config: Optional[Dict] = None,
    excluded_variation_ids: Optional[List[str]] = None,
) -> str:
    """Create a new dataset job, set up directories, copy sources. Returns job_id."""
    job_id = str(uuid.uuid4())[:8]
    date_str = datetime.now().strftime("%Y%m%d")
    dir_name = f"{_safe_name(subject_name)}_{date_str}_{job_id}"
    job_dir = datasets_root / dir_name
    job_dir.mkdir(parents=True, exist_ok=True)
    (job_dir / "sources").mkdir(exist_ok=True)
    (job_dir / "generated").mkdir(exist_ok=True)
    (job_dir / "approved").mkdir(exist_ok=True)

    # Copy source images
    copied_sources = []
    for i, src in enumerate(source_paths):
        src_path = Path(src)
        if src_path.exists():
            dst = job_dir / "sources" / f"source_{i+1:03d}{src_path.suffix}"
            shutil.copy2(src_path, dst)
            copied_sources.append(str(dst))

    # Stamped on the job so reruns keep the model the set was started with,
    # even if the config changes underneath it.
    if not params.get("model"):
        params["model"] = _dataset_model
    params.setdefault("negative_prompt", _dataset_negative_prompt)

    seed_strategy = params.get("seed_strategy", "fixed")
    base_seed = params.get("seed", 42)
    base_variations = _build_variation_list(
        subject_type, selected_packs, seed_strategy, base_seed, prompt_config, excluded_variation_ids
    )

    # When multiple sources, replicate variations per source so each image is generated independently
    if len(copied_sources) > 1:
        variations = []
        for src_idx, _ in enumerate(copied_sources):
            src_num = src_idx + 1
            for v in base_variations:
                new_v = {**v,
                         "id": f"s{src_num}_{v['id']}",
                         "label": f"[Src {src_num}] {v['label']}",
                         "source_idx": src_idx}
                if seed_strategy == "random":
                    new_v["seed"] = random.randint(0, 2**32 - 1)
                variations.append(new_v)
    else:
        variations = [{**v, "source_idx": 0} for v in base_variations]

    job = {
        "job_id":       job_id,
        "job_dir":      str(job_dir),
        "subject_name": subject_name,
        "subject_type": subject_type,
        "source_paths": copied_sources,
        "variations":   variations,
        "params":       params,
        "created":      datetime.now().isoformat(),
        "status":       "queued",
        "progress":     0.0,
        "current_idx":  0,
        "error":        None,
    }

    dataset_jobs[job_id] = job
    _save_manifest(job)
    return job_id


def adopt_dataset_job(job_id: str, job_dir: Path, status: str = "queued") -> Dict:
    """Register a job created by another FUK from its folder (pod side of pod_bridge).

    The folder holds dataset_manifest.json and sources/, as create_dataset_job
    wrote them. Returns the job, now in dataset_jobs under job_id.
    """
    job_dir = Path(job_dir)
    manifest_path = job_dir / "dataset_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"No dataset_manifest.json in {job_dir}")
    manifest = json.loads(manifest_path.read_text())
    (job_dir / "generated").mkdir(exist_ok=True)
    job = {
        "job_id":       job_id,
        "job_dir":      str(job_dir),
        "subject_name": manifest["subject_name"],
        "subject_type": manifest["subject_type"],
        "source_paths": [str(job_dir / s) for s in manifest.get("sources", [])],
        "variations":   manifest["variations"],
        "params":       manifest.get("params", {}),
        "created":      manifest.get("created") or datetime.now().isoformat(),
        "status":       status,
        "progress":     1.0 if status == "complete" else 0.0,
        "current_idx":  0,
        "error":        None,
    }
    dataset_jobs[job_id] = job
    return job


# ============================================================================
# Runner
# ============================================================================

@gpu_neighbours.local_gpu_job
async def run_dataset_job(job_id: str, generation_backend):
    """
    Sequentially generate all variations for the job.
    Updates dataset_jobs[job_id] in place so the SSE stream can report progress.
    """
    job = dataset_jobs.get(job_id)
    if not job:
        return

    job_dir = Path(job["job_dir"])
    params = job["params"]
    source_paths = [Path(p) for p in job["source_paths"] if Path(p).exists()]
    total = len(job["variations"])

    job["status"] = "running"
    job["current_idx"] = 0

    for idx, variation in enumerate(job["variations"]):
        # Check for cancellation
        if job.get("cancelled"):
            job["status"] = "cancelled"
            _save_manifest(job)
            return

        var_dir = job_dir / "generated" / variation["id"]
        var_dir.mkdir(parents=True, exist_ok=True)
        output_path = var_dir / "generated.png"

        variation["status"] = "running"
        job["current_idx"] = idx
        job["progress"] = idx / total

        print(f"[LoRA Dataset] Generating {idx+1}/{total} — {variation['label']}")

        # Use per-variation source when multiple inputs were provided
        src_idx = variation.get("source_idx", 0)
        ctrl_image = [source_paths[src_idx]] if source_paths and src_idx < len(source_paths) else (source_paths or None)

        try:
            seed = variation["seed"]
            result = await asyncio.to_thread(
                generation_backend.run,
                "image",
                prompt=variation["prompt"],
                output_path=output_path,
                seed=seed,
                control_image=ctrl_image,
                **_generation_kwargs(params),
            )
            variation["status"] = "completed"
            print(f"[LoRA Dataset] Done: {variation['label']}")

        except Exception as e:
            variation["status"] = "failed"
            variation["error"] = str(e)
            print(f"[LoRA Dataset] Failed: {variation['label']} — {e}")

        job["progress"] = (idx + 1) / total
        _save_manifest(job)

    job["status"] = "complete"
    job["progress"] = 1.0
    _save_manifest(job)
    print(f"[LoRA Dataset] Job {job_id} complete — {total} variations")


# ============================================================================
# Rerun a single variation
# ============================================================================

@gpu_neighbours.local_gpu_job
async def rerun_single_variation(job_id: str, variation_id: str, generation_backend):
    """Re-generate one variation in place, replacing its previous output."""
    job = dataset_jobs.get(job_id)
    if not job:
        raise ValueError(f"Job {job_id} not found")

    variation = next((v for v in job["variations"] if v["id"] == variation_id), None)
    if not variation:
        raise ValueError(f"Variation {variation_id!r} not found")

    job_dir = Path(job["job_dir"])
    params = job["params"]
    source_paths = [Path(p) for p in job["source_paths"] if Path(p).exists()]

    var_dir = job_dir / "generated" / variation["id"]
    var_dir.mkdir(parents=True, exist_ok=True)
    output_path = var_dir / "generated.png"

    variation["status"] = "running"
    variation["error"] = None
    variation["approved"] = None
    variation["seed"] = random.randint(0, 2**32 - 1)
    _save_manifest(job)

    src_idx = variation.get("source_idx", 0)
    ctrl_image = [source_paths[src_idx]] if source_paths and src_idx < len(source_paths) else (source_paths or None)

    try:
        await asyncio.to_thread(
            generation_backend.run,
            "image",
            prompt=variation["prompt"],
            output_path=output_path,
            seed=variation["seed"],
            control_image=ctrl_image,
            **_generation_kwargs(params),
        )
        variation["status"] = "completed"
        print(f"[LoRA Dataset] Rerun done: {variation['label']}")
    except Exception as e:
        variation["status"] = "failed"
        variation["error"] = str(e)
        print(f"[LoRA Dataset] Rerun failed: {variation['label']} — {e}")

    _save_manifest(job)


# ============================================================================
# Export approved images
# ============================================================================

def export_approved(job_id: str, target_dir: Optional[str] = None) -> tuple:
    """Copy all approved generated images to target_dir (or job's approved/ if not given).
    Returns (count, resolved_dir_str).
    """
    job = dataset_jobs.get(job_id)
    if not job:
        raise ValueError(f"Job {job_id} not found")

    job_dir = Path(job["job_dir"])

    if target_dir:
        out_dir = Path(target_dir)
    else:
        out_dir = job_dir / "approved"

    out_dir.mkdir(parents=True, exist_ok=True)

    count = 0
    for variation in job["variations"]:
        if variation.get("approved") is True and variation["status"] == "completed":
            src = job_dir / "generated" / variation["id"] / "generated.png"
            if src.exists():
                dst = out_dir / f"{variation['id']}.png"
                shutil.copy2(src, dst)
                count += 1

    return count, str(out_dir)
