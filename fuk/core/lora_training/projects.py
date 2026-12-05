"""
Training projects on disk: create, list, settings <-> project.toml, dataset.

A project is a folder holding project.toml, dataset/ (images + .txt captions)
and, for control training, control/. The layout and the TOML schema are the
ones ~/ai/training uses, so projects move freely between FUK and the CLI.
"""

import math
import shutil
import tomllib
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

from .config import ConfigError, deep_update, write_toml
from .diffsynth_train import (BASE_MODELS, CONTROL_UNION_CHECKPOINT, IMAGE_EXTENSIONS,
                              BLANK_COVERAGE, DiffSynthTrainer, control_coverage)

SOURCE_EXTENSIONS = IMAGE_EXTENSIONS + (".tif", ".tiff")
_NAME_OK = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-")

# Control training continues the In-Context-Control-Union LoRA, whose rank and
# module set are fixed by that checkpoint. The trainer refuses a mismatch, so
# these are forced rather than taken from the form.
CONTROL_RANK = 64


def valid_name(name: str) -> bool:
    return bool(name) and len(name) <= 64 and all(c in _NAME_OK for c in name)


def _read(path: Path) -> dict:
    with open(path, "rb") as f:
        return tomllib.load(f)


def project_dir(projects_root: Path, name: str) -> Path:
    if not valid_name(name):
        raise ConfigError("Project name: 1-64 chars, letters, digits, underscore or hyphen")
    return Path(projects_root) / name


def list_projects(projects_root: Path) -> List[dict]:
    root = Path(projects_root)
    if not root.exists():
        return []
    out = []
    for d in sorted(root.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        toml = d / "project.toml"
        if not d.is_dir() or not toml.exists():
            continue
        try:
            raw = _read(toml)
        except Exception:
            raw = {}
        dataset = d / "dataset"
        images = [f for f in dataset.iterdir() if f.suffix.lower() in IMAGE_EXTENSIONS] if dataset.exists() else []
        out.append({
            "name": d.name,
            "path": str(d),
            "description": raw.get("project", {}).get("description", ""),
            "backend": raw.get("training", {}).get("backend", ""),
            "image_count": len(images),
            "caption_count": sum(1 for f in images if f.with_suffix(".txt").exists()),
            "modified": datetime.fromtimestamp(toml.stat().st_mtime).isoformat(timespec="seconds"),
        })
    return out


# ---------------------------------------------------------------------------
# Settings (the UI form) <-> project.toml
# ---------------------------------------------------------------------------

def settings_from_toml(raw: dict) -> dict:
    """Flatten a project.toml into the form the settings panel edits."""
    tagging = raw.get("tagging", {})
    training = raw.get("training", {})
    ds = training.get("diffsynth", {})
    dataset = raw.get("dataset", {})

    max_pixels = ds.get("max_pixels")
    resolution = int(math.isqrt(int(max_pixels))) if max_pixels else int(
        dataset.get("resolution", 1024) if not isinstance(dataset.get("resolution"), list)
        else dataset["resolution"][0])

    control_dir = ds.get("control_dir")
    return {
        "name": raw.get("project", {}).get("name", ""),
        "description": raw.get("project", {}).get("description", ""),
        "trigger_word": tagging.get("trigger_word", ""),
        "caption_prompt": tagging.get("prompt", ""),
        "caption_model": tagging.get("model", ""),
        "caption_max_size": int(tagging.get("max_size", 1024)),
        "overwrite_captions": bool(tagging.get("overwrite_existing", False)),
        "backend": training.get("backend", ""),
        # A musubi-era project names a DiT file instead; map it the way the
        # curator did, so a 2512 project stays on 2512.
        "model_id": ds.get("model_id") or {
            "qwen_image_2512_bf16.safetensors": "Qwen/Qwen-Image-2512",
        }.get(training.get("models", {}).get("dit_model", ""), "Qwen/Qwen-Image"),
        "learning_rate": str(training.get("learning_rate", "5e-5")),
        "network_dim": int(training.get("network_dim", 32)),
        "max_epochs": int(training.get("max_epochs", 16)),
        "num_repeats": int(dataset.get("num_repeats", 1)),
        "resolution": resolution,
        "lora_target_modules": ds.get("lora_target_modules", "musubi_parity"),
        "enable_model_cpu_offload": bool(ds.get("enable_model_cpu_offload", True)),
        "enable_optimizer_cpu_offload": bool(ds.get("enable_optimizer_cpu_offload", False)),
        "control_training": bool(control_dir),
        "control_source": "folder" if control_dir and control_dir not in ("./control", "control") else "annotate",
        "control_dir": control_dir or "",
        "annotator": ds.get("annotator", "openpose"),
        "control_fallback": ds.get("control_fallback", "canny"),
    }


def toml_updates_from_settings(s: dict, models_root: Path) -> dict:
    """The project.toml keys the settings panel owns, as a nested update.

    None deletes a key, so switching control training off removes the control
    keys rather than leaving a stale control_dir that would keep training on.
    """
    control = bool(s.get("control_training"))
    rank = CONTROL_RANK if control else int(s.get("network_dim", 32))
    resolution = int(s.get("resolution", 1024))
    model_id = s.get("model_id") or "Qwen/Qwen-Image"
    if model_id not in BASE_MODELS:
        raise ConfigError(f"Unknown base model {model_id!r}")

    if control:
        control_dir = (s.get("control_dir") or "").strip() if s.get("control_source") == "folder" else "./control"
        if not control_dir:
            raise ConfigError("Pick the folder holding the control images")
        control_keys = {
            "control_dir": control_dir,
            "annotator": s.get("annotator") or "openpose",
            "control_fallback": s.get("control_fallback") or "",
            "lora_checkpoint": str(Path(models_root) / CONTROL_UNION_CHECKPOINT),
            # The control-union model uses DiffSynth's 12-module set.
            "lora_target_modules": "default",
            "enable_optimizer_cpu_offload": True,
        }
    else:
        control_keys = {
            "control_dir": None, "annotator": None, "control_fallback": None,
            "lora_checkpoint": None,
            "lora_target_modules": s.get("lora_target_modules") or "musubi_parity",
            "enable_optimizer_cpu_offload": bool(s.get("enable_optimizer_cpu_offload", False)),
        }

    return {
        "project": {"name": s["name"], "description": s.get("description", "")},
        "paths": {"dataset_dir": "./dataset", "cache_dir": "./cache_directory"},
        "tagging": {
            "model": s.get("caption_model") or "",
            "temperature": 0.3,
            "trigger_word": (s.get("trigger_word") or "").strip(),
            "overwrite_existing": bool(s.get("overwrite_captions", False)),
            "max_size": int(s.get("caption_max_size", 1024)),
            "prompt": (s.get("caption_prompt") or "").strip(),
        },
        "training": {
            # Always explicit: the CLI's package default would otherwise decide.
            "backend": "diffsynth",
            "learning_rate": str(s.get("learning_rate", "5e-5")),
            "network_dim": rank,
            # DiffSynth has no lora_alpha; it is always rank.
            "network_alpha": rank,
            "max_epochs": int(s.get("max_epochs", 16)),
            "save_every_n_epochs": 1,
            "diffsynth": {
                "model_id": model_id,
                "enable_model_cpu_offload": bool(s.get("enable_model_cpu_offload", True)),
                "max_pixels": resolution * resolution,
                "dataset_num_workers": 2,
                **control_keys,
            },
        },
        "dataset": {
            "caption_extension": ".txt",
            "resolution": resolution,
            "num_repeats": int(s.get("num_repeats", 1)),
            "batch_size": 1,
        },
    }


def read_settings(proj: Path) -> dict:
    return settings_from_toml(_read(Path(proj) / "project.toml"))


def save_settings(proj: Path, settings: dict, models_root: Path) -> dict:
    """Merge the settings panel's keys into project.toml, keeping everything else."""
    proj = Path(proj)
    toml = proj / "project.toml"
    raw = _read(toml) if toml.exists() else {}
    settings = {**settings, "name": settings.get("name") or proj.name}
    deep_update(raw, toml_updates_from_settings(settings, models_root))
    # Keys from musubi-era projects that DiffSynth cannot honour and validate()
    # would refuse; the settings panel offers no way to clear them otherwise.
    adv = raw.get("training", {}).get("advanced", {})
    for key in ("lr_scheduler", "lr_warmup_steps", "min_snr_gamma", "noise_offset", "adaptive_noise_scale"):
        adv.pop(key, None)
    raw.get("training", {}).pop("text_encoder_lr", None)
    write_toml(toml, raw)
    return settings_from_toml(raw)


# ---------------------------------------------------------------------------
# Creating projects
# ---------------------------------------------------------------------------

def _dataset_count(dataset_dir: Path) -> int:
    if not dataset_dir.exists():
        return 0
    return sum(1 for f in dataset_dir.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS)


def create_project(projects_root: Path, settings: dict, source_dir: str, models_root: Path,
                   replace_existing: bool = False, log=print) -> dict:
    """Make a project folder, copy images (+ paired captions) in, write project.toml."""
    proj = project_dir(projects_root, settings.get("name", ""))
    source = Path(source_dir).expanduser()
    if not source.is_dir():
        raise ConfigError(f"Source folder not found: {source}")

    dataset = proj / "dataset"
    if source.resolve() == dataset.resolve():
        raise ConfigError("Source folder is this project's own dataset")
    existing = _dataset_count(dataset)
    if existing and not replace_existing:
        raise ConfigError(f"Project '{proj.name}' already has {existing} images", )

    images = sorted(f for f in source.iterdir() if f.is_file() and f.suffix.lower() in SOURCE_EXTENSIONS)
    if not images:
        raise ConfigError(f"No images in {source}")

    if existing:
        # A re-export replaces the dataset rather than piling _1 copies on it.
        for f in dataset.iterdir():
            if f.is_file() and (f.suffix.lower() in IMAGE_EXTENSIONS or f.suffix.lower() == ".txt"):
                f.unlink()
        log(f"Cleared previous dataset ({existing} images)")

    dataset.mkdir(parents=True, exist_ok=True)
    copied = captions = 0
    for src in images:
        dest = dataset / src.name
        n = 1
        while dest.exists():
            dest = dataset / f"{src.stem}_{n}{src.suffix}"
            n += 1
        shutil.copy2(src, dest)
        copied += 1
        if src.with_suffix(".txt").exists():
            shutil.copy2(src.with_suffix(".txt"), dest.with_suffix(".txt"))
            captions += 1

    save_settings(proj, {**settings, "name": proj.name}, models_root)
    log(f"Created {proj.name}: {copied} images, {captions} existing captions")
    return {"path": str(proj), "images": copied, "captions": captions}


# ---------------------------------------------------------------------------
# Dataset review
# ---------------------------------------------------------------------------

def list_dataset(proj: Path) -> dict:
    dataset = Path(proj) / "dataset"
    items = []
    if dataset.exists():
        for f in sorted(dataset.iterdir()):
            if not f.is_file() or f.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            cap = f.with_suffix(".txt")
            items.append({
                "filename": f.name,
                "path": str(f),
                "caption": cap.read_text(encoding="utf-8", errors="replace").strip() if cap.exists() else "",
                "has_caption": cap.exists(),
            })
    return {"dataset_dir": str(dataset), "images": items}


def _dataset_file(proj: Path, filename: str) -> Path:
    if not filename or "/" in filename or "\\" in filename or filename in (".", ".."):
        raise ConfigError(f"Invalid filename: {filename}")
    dataset = (Path(proj) / "dataset").resolve()
    path = (dataset / filename).resolve()
    if path.parent != dataset:
        raise ConfigError(f"Outside the dataset: {filename}")
    return path


def set_caption(proj: Path, filename: str, caption: str):
    image = _dataset_file(proj, filename)
    if not image.exists():
        raise ConfigError(f"Not found: {filename}")
    image.with_suffix(".txt").write_text(caption.strip(), encoding="utf-8")


def delete_images(proj: Path, filenames: List[str]) -> dict:
    deleted, errors = [], []
    for name in filenames:
        try:
            image = _dataset_file(proj, name)
            if not image.exists():
                errors.append(f"Not found: {name}")
                continue
            image.unlink()
            image.with_suffix(".txt").unlink(missing_ok=True)
            deleted.append(name)
        except Exception as exc:
            errors.append(f"{name}: {exc}")
    return {"deleted": deleted, "errors": errors}


def list_control_images(config) -> dict:
    """Dataset images paired with their control images, gaps included."""
    trainer = DiffSynthTrainer()
    control_dir = trainer.control_dir(config)
    manifest = {}
    if control_dir and (control_dir / "_annotator_manifest.json").exists():
        try:
            import json
            manifest = json.loads((control_dir / "_annotator_manifest.json").read_text())
        except Exception:
            manifest = {}

    out = {"control_dir": str(control_dir) if control_dir else None,
           "images": [], "blank_count": 0, "missing_count": 0}
    for image in trainer.dataset_images(config):
        entry = {"filename": image.name, "source_path": str(image),
                 "control_path": None, "coverage": None, "blank": False, "annotator": None}
        control = trainer.control_for(image, control_dir) if control_dir and control_dir.exists() else None
        if control:
            entry["control_path"] = str(control)
            entry["annotator"] = manifest.get(control.name)
            try:
                cov = control_coverage(control)
                entry["coverage"] = round(cov, 5)
                entry["blank"] = cov < BLANK_COVERAGE
            except Exception:
                pass
        if not entry["control_path"]:
            out["missing_count"] += 1
        elif entry["blank"]:
            out["blank_count"] += 1
        out["images"].append(entry)
    return out
