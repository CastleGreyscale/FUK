"""
PhotoCraft panel: generate from the open PhotoCraft document without leaving it.

The Blender addon's loop, for PhotoCraft. PhotoCraft can't host a panel or
call out (see photocraft_bridge.py), so the controls live in two places:

  - the FUK panel page (/photocraft), a narrow window beside PhotoCraft;
  - PhotoCraft's own function keys: an installed "FUK" action set whose actions
    leave a `fuk:<verb>` snapshot that the watcher here picks up.

Everything a run needs lives on the server, so a key pressed in PhotoCraft
works with the panel closed. A run:

  1. exports the active document (composite, selection or `_mask`, `@` layers);
  2. picks the input for the model: inpaint, EliGen, the composite as its
     control/edit image, or none (text to image at the document's size);
  3. builds the request from the open shot's slot for the panel's model, the
     way the Image tab does, and starts it in-process;
  4. shows the diffusion preview as a `_fuk_preview` layer, then rewinds the
     history so only the final layer remains;
  5. places the result as a layer. A full run keeps its history entry and
     writes the seed back to the shot; a quick preview parks its entry, and
     Save to History brings it back.

PhotoCraft runs follow the shot open in FUK: new entries go to that shot's
cache, the same as anything else generated. The panel's own settings sit in
the shot under `tabs.image.photocraft`; prompt, seed, steps and guidance are
read from and written to `tabs.image.modelSettings[<panel model>]`, and
`activeModel` is never rewritten.

    GET  /api/photocraft/session               state for the panel (no PhotoCraft calls)
    POST /api/photocraft/session/settings      patch the panel's settings in the shot
    POST /api/photocraft/session/run           {mode: full|preview, input?}
    POST /api/photocraft/session/cancel
    POST /api/photocraft/session/save-preview  promote the last quick preview to History
    POST /api/photocraft/session/install-actions
    POST /api/photocraft/session/watch         {on}
"""

from __future__ import annotations

import asyncio
import json
import random
import shutil
import threading
import time
import uuid
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import cv2
import photocraft_endpoints as pce
from blender_endpoints import bump_version
from fastapi import APIRouter, HTTPException
from photocraft_bridge import (
    ACTIONS,
    DEFAULT_KEYS,
    ENTITY_PREFIX,
    MASK_LAYER,
    SELECTION_LAYER,
    PhotoCraftClient,
    PhotoCraftError,
    PreviewLayer,
    actions_status,
    consume_triggers,
    export_document,
    find_document,
    find_mask_layer,
    fit_max_side,
    flatten_rgb,
    install_actions,
    layer_name,
    mask_from_layer,
    notice,
    place_array,
    read_image,
    to_8bit,
    write_eligen_masks,
    write_png,
)
from project_endpoints import (
    get_cache_root,
    get_current_filename,
    get_current_project_info,
    get_generation_output_dir,
    get_project_cache_dir,
    get_project_relative_url,
    get_project_state,
    patch_shot_file,
)
from pydantic import BaseModel

router = APIRouter(prefix="/api/photocraft/session", tags=["photocraft"])

WORKDIR = "_photocraft_io"     # under the shot's cache; history lists only known prefixes
KEEP_RUNS = 8
IMAGE_INPUTS = {"context_image", "controlnet", "edit_image"}
INPUT_MODES = ("auto", "composite", "inpaint", "eligen", "text")
PANEL_DEFAULTS = {"model": None, "input": "auto", "diffusion_preview": True,
                  "preview_scale": 0.5, "preview_steps": None}
SEED_MAX = 2**32 - 1

_ctx: dict[str, Any] = {}
_lock = threading.RLock()       # guards _state
_state: dict[str, Any] = {
    "version": 0,
    "watch": True,
    "reachable": False,
    "error": None,
    "doc": None,                # the active PhotoCraft document, as the watcher last saw it
    "actions": None,            # actions_status(), refreshed now and then
    "run": None,                # the current or last run
    "parked": None,             # the last quick preview's entry, for Save to History
}
_stop = threading.Event()
_watcher: threading.Thread | None = None


class RunError(Exception):
    """A run that can't start or went wrong in a way worth telling the user plainly."""


def _bump(**changes) -> None:
    with _lock:
        _state.update(changes)
        _state["version"] += 1


def _run_update(**changes) -> None:
    with _lock:
        if _state["run"] is not None:
            _state["run"].update(changes)
        _state["version"] += 1


def _cfg() -> dict:
    return pce._cfg()


def _log(message: str, level: str = "info") -> None:
    pce._log(message, level)


@contextmanager
def _photocraft(timeout: float = 30.0):
    """One PhotoCraft connection, holding the bridge lock the routes share."""
    if not pce._op_lock.acquire(timeout=timeout):
        raise PhotoCraftError("timeout", "The PhotoCraft bridge is busy with another operation")
    try:
        with pce._client() as pc:
            yield pc
    finally:
        pce._op_lock.release()


# ============================================================================
# Shot settings (pure: dicts in, dicts out)
# ============================================================================

def _is_blank(slot: dict) -> bool:
    """A slot the web UI made by switching models but never filled in."""
    return not (slot.get("prompt") or slot.get("seed") is not None or slot.get("lastUsedSeed") is not None)


def panel_settings(image_tab: dict) -> dict:
    return {**PANEL_DEFAULTS, **(image_tab.get("photocraft") or {})}


def panel_model(image_tab: dict, fallback: str = "qwen_image") -> str:
    return (panel_settings(image_tab).get("model") or image_tab.get("activeModel")
            or image_tab.get("model") or fallback)


def read_slot(image_tab: dict, model: str) -> dict:
    """The settings `model` generates with: its own slot, else the active model's.

    Same rule as the Blender addon, so a model picked here for the first time
    starts from the prompt you were already using.
    """
    slots = image_tab.get("modelSettings")
    if not isinstance(slots, dict):
        return dict(image_tab)      # old flat format: one slot for everything
    own = slots.get(model)
    if isinstance(own, dict) and not _is_blank(own):
        return dict(own)
    active = image_tab.get("activeModel") or image_tab.get("model") or ""
    return dict(slots.get(active) or {})


def writable_slot(state: dict, model: str) -> dict:
    """The slot to write `model`'s settings into, made from the inherited one if new."""
    image = state.setdefault("tabs", {}).setdefault("image", {})
    slots = image.get("modelSettings")
    if not isinstance(slots, dict):
        return image
    own = slots.get(model)
    if not isinstance(own, dict) or _is_blank(own):
        inherited = read_slot(image, model)
        own = {**inherited, **(own if isinstance(own, dict) else {}), "model": model}
        slots[model] = own
    image.setdefault("activeModel", model)
    return own


def effective_seed(slot: dict, rng: random.Random | None = None) -> int:
    """The seed the Image tab would use for this slot's seed mode."""
    rng = rng or random.SystemRandom()
    mode = (slot.get("seedMode") or "random").lower()
    seed, last = slot.get("seed"), slot.get("lastUsedSeed")
    if mode == "fixed" and seed is not None:
        return int(seed)
    if mode == "increment":
        if last is not None:
            return (int(last) + 1) % (SEED_MAX + 1)
        if seed is not None:
            return int(seed)
    return rng.randint(0, SEED_MAX)


def record_seed(slot: dict, seed: int) -> None:
    """What the Image tab writes after a generation."""
    slot["lastUsedSeed"] = int(seed)
    if (slot.get("seedMode") or "random").lower() == "increment":
        slot["seed"] = int(seed)


def resolve_input(requested: str, supports: set, model: str, *, has_mask: bool,
                  has_entities: bool) -> tuple[str, list[str]]:
    """What the document feeds the model: inpaint | eligen | control | text.

    `auto` takes the first of: a selection or `_mask` for a model that inpaints,
    `@` layers for an EliGen model, the composite for a model that reads an
    image (control union, ControlNet, edit), else text to image.
    """
    takes_image = bool(supports & IMAGE_INPUTS)
    warnings: list[str] = []
    if requested == "auto":
        if has_mask and "inpaint" in supports:
            return "inpaint", warnings
        if has_mask:
            warnings.append(f"{model} doesn't inpaint, so the selection / {MASK_LAYER} is ignored")
        if has_entities and "eligen" in supports:
            return "eligen", warnings
        if takes_image:
            return "control", warnings
        return "text", warnings
    if requested == "inpaint":
        if "inpaint" not in supports:
            raise RunError(f"{model} doesn't inpaint")
        if not has_mask:
            warnings.append(f"No selection and no {MASK_LAYER} layer: repainting the whole picture")
        return "inpaint", warnings
    if requested == "eligen":
        if "eligen" not in supports:
            raise RunError(f"{model} isn't an EliGen model")
        if not has_entities:
            raise RunError(f"No layers named '{ENTITY_PREFIX}<prompt>' in the document")
        return "eligen", warnings
    if requested == "composite":
        if takes_image:
            return "control", warnings
        if "inpaint" in supports:
            return "inpaint", warnings      # no mask: image to image over the whole picture
        raise RunError(f"{model} doesn't take an input image")
    if requested == "text":
        return "text", warnings
    raise RunError(f"Unknown input {requested!r} (one of {', '.join(INPUT_MODES)})")


def build_payload(slot: dict, model: str, supports: set, kind: str, inputs: dict, *,
                  steps: int, seed: int, live_preview: bool) -> dict:
    """The /api/generate/image request the Image tab would send for this slot."""
    loras = slot.get("loras") or []
    if not loras and slot.get("lora"):
        loras = [{"key": slot["lora"], "multiplier": slot.get("lora_multiplier", 1.0)}]
    p: dict[str, Any] = {
        "prompt": slot.get("prompt") or "",
        "negative_prompt": slot.get("negative_prompt") or None,
        "model": model,
        "width": inputs["width"],
        "height": inputs["height"],
        "steps": int(steps),
        "guidance_scale": float(slot.get("guidance_scale") if slot.get("guidance_scale") is not None else 5.0),
        "seed": int(seed),
        "lora": None,
        "lora_multiplier": 1.0,
        "loras": loras,
        "output_format": "png",
        "live_preview": bool(live_preview),
    }
    detail = slot.get("detail_bias")
    if detail is not None and float(detail) < 1.0:
        p["denoising_strength"] = float(detail)
    for key in ("exponential_shift_mu", "vram_preset", "precision"):
        if slot.get(key) is not None:
            p[key] = slot[key]
    if "controlnet" in supports:
        p["control_scale"] = float(slot.get("control_scale", 1.0))
    if "context_image" in supports:
        p["control_refine_drop_lora"] = bool(slot.get("control_refine_drop_lora", True))
        p["control_refine_denoise"] = float(slot.get("control_refine_denoise", 0.4))
        p["control_defer_loras"] = bool(slot.get("control_defer_loras", False))
        p["eligen_alpha"] = float(slot.get("eligen_alpha", 1.0))
    if kind == "control":
        p["control_image_paths"] = [inputs["composite"]]
    elif kind == "inpaint":
        p["inpaint_image_path"] = inputs["composite"]
        p["inpaint_mask_path"] = inputs.get("mask")
        p["inpaint_feather"] = int(slot.get("inpaint_feather", 16))
        p["inpaint_preserve"] = bool(slot.get("inpaint_preserve", True))
    elif kind == "eligen":
        p["eligen_source"] = inputs["eligen_dir"]
        p["eligen_alpha"] = float(slot.get("eligen_alpha", 1.0))
    return p


def _ceil16(v: int) -> int:
    return max(16, (int(v) + 15) // 16 * 16)


# ============================================================================
# Settings view and edits
# ============================================================================

def _image_tab() -> dict:
    return ((get_project_state() or {}).get("tabs") or {}).get("image") or {}


def _image_defaults() -> dict:
    return ((pce._ctx.get("defaults") or {}).get("image")) or {}


def settings_view() -> dict:
    """What the panel shows: the panel's own settings plus its model's slot."""
    image = _image_tab()
    model = panel_model(image, _image_defaults().get("model") or "qwen_image")
    slot = {**_image_defaults(), **read_slot(image, model)}
    return {
        **panel_settings(image),
        "model": model,
        "prompt": slot.get("prompt") or "",
        "negative_prompt": slot.get("negative_prompt") or "",
        "steps": slot.get("steps"),
        "guidance_scale": slot.get("guidance_scale"),
        "seed": slot.get("seed"),
        "seedMode": slot.get("seedMode") or "random",
        "lastUsedSeed": slot.get("lastUsedSeed"),
        "loras": len(slot.get("loras") or []),
    }


SLOT_KEYS = {"prompt", "negative_prompt", "steps", "guidance_scale", "seed", "seedMode"}
PANEL_KEYS = set(PANEL_DEFAULTS)


def apply_settings(state: dict, patch: dict) -> None:
    """Write a panel edit into a shot dict: panel keys to tabs.image.photocraft,
    the rest to the panel model's slot (after a model change, the new one's)."""
    unknown = set(patch) - SLOT_KEYS - PANEL_KEYS
    if unknown:
        raise ValueError(f"Unknown settings: {', '.join(sorted(unknown))}")
    image = state.setdefault("tabs", {}).setdefault("image", {})
    panel = image.setdefault("photocraft", {})
    for key in PANEL_KEYS & set(patch):
        panel[key] = patch[key]
    if panel.get("input", "auto") not in INPUT_MODES:
        raise ValueError(f"input must be one of {', '.join(INPUT_MODES)}")
    slot_patch = {k: v for k, v in patch.items() if k in SLOT_KEYS}
    if slot_patch:
        slot = writable_slot(state, panel_model(image))
        slot.update(slot_patch)


def _current_shot() -> str:
    filename = get_current_filename()
    if not filename:
        raise RunError("No shot is open in FUK")
    return filename


# ============================================================================
# Runs
# ============================================================================

def _workdir() -> Path:
    root = get_project_cache_dir() / WORKDIR
    root.mkdir(parents=True, exist_ok=True)
    return root


def _prune_runs(root: Path) -> None:
    runs = sorted((p for p in root.iterdir() if p.is_dir() and p.name.startswith("run_")),
                  key=lambda p: p.stat().st_mtime, reverse=True)
    for old in runs[KEEP_RUNS:]:
        shutil.rmtree(old, ignore_errors=True)


def _busy_generation() -> str | None:
    for g in (_ctx.get("active_generations") or {}).values():
        if g.get("slot") == "pod":
            continue                    # runs elsewhere
        if g.get("status") in ("queued", "running") or g.get("phase") == "cancelling":
            return g.get("type") or "generation"
    return None


def _prepare_inputs(pc: PhotoCraftClient, run_dir: Path, max_side: int, scale: float, requested: str,
                    supports: set, model: str) -> tuple[dict, dict, str, list[str]]:
    """Export the active document and write what the run feeds the model.

    The composite is capped at `max_side`, then scaled by `scale` (a quick
    preview's fraction of the full run's size, never under 256 px).
    """
    ex = pce._exchange()
    export = export_document(pc, ex, None, selection_mask=True)
    ora = export.ora
    mask_layer = find_mask_layer(export)
    entities = ora.entities(ENTITY_PREFIX)
    kind, warnings = resolve_input(requested, supports, model, has_mask=mask_layer is not None,
                                   has_entities=bool(entities))

    composite = fit_max_side(flatten_rgb(ora.composite), max_side)
    if scale < 1.0:
        longest = max(composite.shape[:2])
        composite = fit_max_side(composite, max(256, round(longest * scale)))
    h, w = composite.shape[:2]
    inputs: dict[str, Any] = {"width": _ceil16(w), "height": _ceil16(h), "pulled": [w, h]}
    inputs["composite"] = str(write_png(run_dir / "composite.png", composite))
    if kind == "inpaint" and mask_layer is not None:
        mask = mask_from_layer(mask_layer.canvas(ora.width, ora.height))
        if mask.max() < 128:
            warnings.append(f"The {mask_layer.name!r} mask is empty")
        if mask.shape[:2] != (h, w):
            mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_AREA)
        inputs["mask"] = str(write_png(run_dir / "mask.png", mask))
        inputs["mask_from"] = "selection" if mask_layer.name == SELECTION_LAYER else mask_layer.name
    if kind == "eligen":
        written, more, _ = write_eligen_masks(ora, run_dir / "eligen", (w, h))
        warnings += more
        if not written:
            raise RunError("Every @ layer is empty")
        inputs["eligen_dir"] = str(run_dir / "eligen")
        inputs["entities"] = written
    doc = dict(export.doc)
    return inputs, doc, kind, warnings


def start_run(mode: str = "full", requested: str | None = None, origin: str = "panel") -> dict:
    """Start a run in the background. Raises RunError when one can't start."""
    if mode not in ("full", "preview"):
        raise RunError("mode must be full or preview")
    with _lock:
        current = _state["run"]
        if current and current.get("status") not in ("done", "failed", "cancelled"):
            raise RunError("A PhotoCraft run is already going")
        if not get_cache_root():
            raise RunError("No project is open in FUK")
        busy = _busy_generation()
        if busy:
            raise RunError(f"FUK is busy with another {busy} generation")
        blocked = _ctx.get("gpu_blocked")
        if blocked and blocked():
            raise RunError("LoRA training is using the GPU")
        filename = _current_shot()
        run = {
            "id": uuid.uuid4().hex[:8], "mode": mode, "origin": origin,
            "input": requested, "kind": None, "status": "starting", "phase": "starting",
            "progress": 0.0, "shot": filename, "model": None, "seed": None, "doc": None,
            "started_at": time.time(), "finished_at": None, "error": None, "warnings": [],
            "generation_id": None, "entry": None, "preview_url": None, "result_url": None,
            "layer": None, "cancel": False,
        }
        _state["run"] = run
        _state["version"] += 1
    threading.Thread(target=_run_thread, args=(run,), name=f"photocraft-run-{run['id']}", daemon=True).start()
    return dict(run)


def cancel_run() -> bool:
    with _lock:
        run = _state["run"]
        if not run or run.get("status") in ("done", "failed", "cancelled"):
            return False
        run["cancel"] = True
        gen_id = run.get("generation_id")
        _state["version"] += 1
    gens = _ctx.get("active_generations") or {}
    gen = gens.get(gen_id) if gen_id else None
    if gen and gen.get("status") in ("queued", "running"):
        gen["status"] = "cancelled"       # what /api/cancel does: aborts at the next step
        gen["phase"] = "cancelling"
    return True


def _notice(title: str, lines: list | None = None, tone: str = "neutral") -> None:
    try:
        with _photocraft(timeout=5.0) as pc:
            notice(pc, title, lines, tone)
    except Exception:       # best effort: a notice must never decide how a run ends
        pass


def _shot_label(filename: str) -> str:
    info = get_current_project_info() or {}
    if info.get("shot"):
        return f"shot {info['shot']}"
    return Path(filename).stem


def _run_thread(run: dict) -> None:
    preview: PreviewLayer | None = None
    label = "Quick preview" if run["mode"] == "preview" else "Generate"
    try:
        image = _image_tab()
        panel = panel_settings(image)
        model = panel_model(image, _image_defaults().get("model") or "qwen_image")
        slot = {**_image_defaults(), **read_slot(image, model)}
        supports = set(_ctx["model_supports"](model))
        requested = run["input"] or panel.get("input") or "auto"
        max_side = pce._max_side(None)
        steps = int(slot.get("steps") or 20)
        scale = 1.0
        if run["mode"] == "preview":
            scale = float(panel.get("preview_scale") or 0.5)
            steps = int(panel.get("preview_steps") or steps)
        seed = effective_seed(slot)
        _run_update(model=model, seed=seed, input=requested, phase="reading the document")

        root = _workdir()
        _prune_runs(root)
        run_dir = root / f"run_{time.strftime('%Y%m%d_%H%M%S')}_{run['id']}"
        run_dir.mkdir()
        with _photocraft() as pc:
            try:
                pce._exchange().prune()
            except OSError:
                pass
            inputs, doc, kind, warnings = _prepare_inputs(pc, run_dir, max_side, scale, requested,
                                                          supports, model)
            ident = {"index": doc.get("index"), "name": doc.get("name"), "path": doc.get("path")}
            notice(pc, f"FUK · {label}", [f"{_shot_label(run['shot'])} · {model}",
                                          f"seed {seed} · {kind}"], "accent")
        _run_update(kind=kind, doc=doc.get("name"), warnings=warnings, phase="queued")
        if run["cancel"]:
            raise _Cancelled()

        payload = build_payload(slot, model, supports, kind, inputs, steps=steps, seed=seed,
                                live_preview=bool(panel.get("diffusion_preview", True)))
        gen_id = _ctx["start_generation"](payload)
        _run_update(generation_id=gen_id, status="running")
        _log(f"{label} from {doc.get('name')}: {model}, {kind}, seed {seed} ({gen_id})")

        gens = _ctx["active_generations"]
        preview = PreviewLayer(pce._exchange(), ident)
        shown = None
        missing_since = None
        while True:
            gen = gens.get(gen_id) or {}
            status = gen.get("status")
            if not gen:
                missing_since = missing_since or time.time()
                if time.time() - missing_since > 15:
                    raise RunError("The generation disappeared from the server's list")
            if run["cancel"] and status in ("queued", "running"):
                cancel_run()
            _run_update(phase=gen.get("phase") or status, progress=float(gen.get("progress") or 0.0))
            if status == "complete" or status == "failed" or (status == "cancelled" and gen.get("phase") == "cancelled"):
                break
            url = (gen.get("outputs") or {}).get("preview")
            if url and url != shown and status == "running" and not run["cancel"]:
                shown = url
                _show_preview(preview, gen, url)
            time.sleep(0.4)

        if status == "failed":
            raise RunError(gen.get("error") or "Generation failed")
        if status == "cancelled":
            raise _Cancelled()

        gen_dir = Path(gen["gen_dir"])
        seed_used = int(gen.get("seed_used") or seed)
        result = read_image(gen_dir / "generated.png")
        if result.shape[2] == 4 and to_8bit(result)[..., 3].min() == 255:
            result = result[..., :3]
        _enrich_entry(gen_dir, run, doc, kind, inputs)
        name = (f"FUK {gen_dir.name} s{seed_used}" if run["mode"] == "full"
                else f"FUK preview s{seed_used}")
        _run_update(phase="placing")
        with _photocraft() as pc:
            preview.clear(pc)
            placed = place_array(pc, pce._exchange(), result, layer_name(name), find_document(pc, ident))
        if placed["size"] != placed["doc_size"] and not placed["resized"]:
            warnings.append("The result's aspect ratio differs from the document's; placed unscaled")

        entry = None
        if run["mode"] == "full":
            entry = _entry_id(gen_dir)
            _write_back_seed(run["shot"], model, seed_used)
            result_url = get_project_relative_url(gen_dir / "generated.png")
        else:
            parked = _park(gen_dir, run, seed_used)
            result_url = get_project_relative_url(parked / "generated.png")
        bump_version()
        elapsed = time.time() - run["started_at"]
        # Notices go up before the status flips, so whoever sees "done" sees the notice too.
        _notice(f"FUK · Done in {elapsed:.0f} s", [placed["name"]] + warnings[:2], "good")
        _run_update(status="done", phase="done", progress=1.0, seed=seed_used, layer=placed["name"],
                    entry=entry, result_url=result_url, warnings=warnings, finished_at=time.time())
        _log(f"{label} placed {placed['name']!r} in {doc.get('name')} ({elapsed:.0f}s)")
    except _Cancelled:
        _cleanup_preview(preview)
        _notice("FUK · Cancelled", [], "neutral")
        _run_update(status="cancelled", phase="cancelled", finished_at=time.time())
    except Exception as e:      # the thread's top level: a run must never stay "running"
        message = str(e) or type(e).__name__
        _cleanup_preview(preview)
        _notice("FUK · Failed", [message[:200]], "bad")
        _run_update(status="failed", phase="failed", error=message, finished_at=time.time())
        _log(f"{label} failed: {message}", "warning")


class _Cancelled(Exception):
    pass


def _show_preview(preview: PreviewLayer, gen: dict, url: str) -> None:
    """Put the newest mid-diffusion frame in PhotoCraft. Skipped when the file is
    mid-write or the bridge is busy: the next frame comes soon."""
    path = Path(gen.get("gen_dir") or "") / "preview.png"
    try:
        frame = read_image(path)
    except (OSError, ValueError):
        return
    if frame.shape[2] == 4:
        frame = frame[..., :3]
    try:
        with _photocraft(timeout=2.0) as pc:
            preview.update(pc, frame)
        _run_update(preview_url=url)
    except PhotoCraftError as e:
        _log(f"Preview frame skipped: {e}", "warning")


def _cleanup_preview(preview: PreviewLayer | None) -> None:
    if preview is None or preview.layer is None:
        return
    try:
        with _photocraft(timeout=10.0) as pc:
            preview.clear(pc)
    except PhotoCraftError:
        pass


def _entry_id(gen_dir: Path) -> str:
    try:
        return str(Path(gen_dir).relative_to(get_cache_root()).as_posix())
    except (ValueError, TypeError):
        return Path(gen_dir).name


def _enrich_entry(gen_dir: Path, run: dict, doc: dict, kind: str, inputs: dict) -> None:
    """Make the entry self-contained: the document composite as its source, the
    EliGen masks it used, and where it came from."""
    gen_dir = Path(gen_dir)
    shutil.copy(inputs["composite"], gen_dir / "source.png")
    meta_path = gen_dir / "metadata.json"
    try:
        meta = json.loads(meta_path.read_text())
    except (OSError, json.JSONDecodeError):
        meta = {}
    if inputs.get("eligen_dir"):
        dest = gen_dir / "eligen"
        shutil.copytree(inputs["eligen_dir"], dest, dirs_exist_ok=True)
        meta["eligen_source"] = str(dest)
    meta["source"] = get_project_relative_url(gen_dir / "source.png")
    meta["source_app"] = "photocraft"
    meta["photocraft"] = {
        "doc": doc.get("name"),
        "doc_size": [doc.get("width"), doc.get("height")],
        "pulled_size": inputs.get("pulled"),
        "input": run.get("input"),
        "kind": kind,
        "mask": inputs.get("mask_from"),
        "entities": [e["prompt"] for e in inputs.get("entities") or []],
        "mode": run["mode"],
    }
    meta_path.write_text(json.dumps(meta, indent=2))


def _write_back_seed(filename: str, model: str, seed: int) -> None:
    """Record the seed in the shot like the Image tab does. Best effort."""
    def edit(state):
        record_seed(writable_slot(state, model), seed)
    try:
        patch_shot_file(filename, edit)
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as e:
        _log(f"Could not record the seed in {filename}: {e}", "warning")


def _park(gen_dir: Path, run: dict, seed: int) -> Path:
    """Move a quick preview's entry out of History, keeping it for Save to History."""
    dest = _workdir() / "last_preview"
    if dest.exists():
        shutil.rmtree(dest)
    shutil.move(str(gen_dir), str(dest))
    with _lock:
        _state["parked"] = {"dir": str(dest), "was": str(gen_dir), "was_id": _entry_id(gen_dir),
                            "run": run["id"], "seed": seed, "shot": run["shot"], "model": run.get("model")}
    return dest


def save_preview() -> dict:
    """Bring the parked quick preview back into History as a normal entry."""
    with _lock:
        parked = _state["parked"]
    if not parked or not Path(parked["dir"]).is_dir():
        raise RunError("There is no quick preview to save")
    src = Path(parked["dir"])
    new_dir = get_generation_output_dir("img_gen")
    for item in src.iterdir():
        shutil.move(str(item), str(new_dir / item.name))
    shutil.rmtree(src, ignore_errors=True)
    # URLs and paths in the metadata still name the folder it was generated in.
    meta_path = new_dir / "metadata.json"
    if meta_path.exists():
        # Rewrite the parsed strings, not the file text: JSON escapes the
        # backslashes in Windows paths, so a text replace would never match.
        old_id, new_id = parked["was_id"] + "/", _entry_id(new_dir) + "/"

        def moved(value):
            if isinstance(value, str):
                return value.replace(parked["was"], str(new_dir)).replace(old_id, new_id)
            if isinstance(value, list):
                return [moved(v) for v in value]
            if isinstance(value, dict):
                return {k: moved(v) for k, v in value.items()}
            return value

        meta = moved(json.loads(meta_path.read_text()))
        meta_path.write_text(json.dumps(meta, indent=2))
    _write_back_seed(parked["shot"], parked["model"], parked["seed"])
    bump_version()
    with _lock:
        _state["parked"] = None
        if _state["run"] and _state["run"]["id"] == parked["run"]:
            _state["run"]["entry"] = _entry_id(new_dir)
            _state["run"]["result_url"] = get_project_relative_url(new_dir / "generated.png")
        _state["version"] += 1
    return {"entry": _entry_id(new_dir)}


# ============================================================================
# Watcher: hotkeys pressed in PhotoCraft
# ============================================================================

def _doc_summary(info: dict) -> dict:
    rows = []

    def walk(layers):
        for layer in layers or []:
            rows.append(layer.get("name") or "")
            walk(layer.get("children"))

    walk(info.get("layers"))
    return {
        "name": info.get("name"), "path": info.get("path"),
        "width": info.get("width"), "height": info.get("height"), "depth": info.get("depth"),
        "has_selection": bool(info.get("hasSelection")),
        "has_mask": MASK_LAYER in rows,
        "entities": sum(1 for n in rows if n.startswith(ENTITY_PREFIX) and n[1:].strip()),
        "layers": len(rows),
    }


def _dispatch(verb: str) -> None:
    if verb == "cancel":
        if not cancel_run():
            _notice("FUK · Nothing to cancel")
        return
    if verb not in ("generate", "preview"):
        return
    try:
        start_run("full" if verb == "generate" else "preview", origin="hotkey")
    except RunError as e:
        key = (_cfg().get("keys") or DEFAULT_KEYS).get("cancel", DEFAULT_KEYS["cancel"])
        busy = "already going" in str(e)
        _notice("FUK · Not started", [str(e)] + ([f"{key} cancels it"] if busy else []), "warn")


def _watch_loop() -> None:
    pc: PhotoCraftClient | None = None
    last_actions = 0.0
    while not _stop.is_set():
        interval = float(_cfg().get("watch_interval", 0.75))
        if not _state["watch"]:
            _stop.wait(1.0)
            continue
        verbs: list[str] = []
        if pce._op_lock.acquire(blocking=False):
            try:
                if pc is None:
                    pc = pce._client()
                    pc.connect()
                try:
                    info = pc.execute("document.inspect") or {}
                except PhotoCraftError as e:
                    if e.kind != "remote":
                        raise
                    info = {}       # no document open
                verbs = consume_triggers(pc, info) if info else []
                changes = {"reachable": True, "error": None,
                           "doc": _doc_summary(info) if info else None}
                if time.time() - last_actions > 10.0:
                    changes["actions"] = actions_status(pc)
                    last_actions = time.time()
                changed = (changes["doc"] != _state["doc"] or not _state["reachable"]
                           or ("actions" in changes and changes["actions"] != _state["actions"]))
                if changed:
                    _bump(**changes)
            except PhotoCraftError as e:
                if pc is not None:
                    pc.close()
                pc = None
                if _state["reachable"] or _state["error"] != str(e):
                    _bump(reachable=False, error=str(e), doc=None)
                interval = 3.0
            finally:
                pce._op_lock.release()
        for verb in verbs:
            _dispatch(verb)
        _stop.wait(interval)
    if pc is not None:
        pc.close()


def start_watcher() -> None:
    global _watcher
    if _watcher is not None and _watcher.is_alive():
        return
    _stop.clear()
    _watcher = threading.Thread(target=_watch_loop, name="photocraft-watcher", daemon=True)
    _watcher.start()


def stop_watcher() -> None:
    _stop.set()


# ============================================================================
# Routes
# ============================================================================

class SettingsPatch(BaseModel):
    values: dict


class RunRequest(BaseModel):
    mode: str = "full"
    input: str | None = None


class WatchRequest(BaseModel):
    on: bool


class InstallRequest(BaseModel):
    keys: dict | None = None


def _public_run(run: dict | None) -> dict | None:
    if run is None:
        return None
    out = {k: v for k, v in run.items() if k != "cancel"}
    out["cancelling"] = bool(run.get("cancel")) and run.get("status") not in ("done", "failed", "cancelled")
    end = run.get("finished_at") or time.time()
    out["elapsed"] = round(end - run["started_at"], 1)
    return out


@router.get("")
async def session_state():
    with _lock:
        state = {k: v for k, v in _state.items() if k not in ("run", "parked")}
        state["run"] = _public_run(_state["run"])
        state["parked"] = bool(_state["parked"])
    filename = get_current_filename()
    state["shot"] = {"filename": filename, **(get_current_project_info() or {})} if filename else None
    state["settings"] = settings_view() if filename else None
    state["keys"] = {**DEFAULT_KEYS, **(_cfg().get("keys") or {})}
    state["actions_names"] = ACTIONS
    return state


@router.post("/settings")
async def update_settings(req: SettingsPatch):
    try:
        filename = _current_shot()
        await asyncio.to_thread(patch_shot_file, filename, lambda s: apply_settings(s, req.values))
    except RunError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    _bump()
    return {"settings": settings_view()}


@router.post("/run")
async def run(req: RunRequest):
    try:
        return {"run": _public_run(start_run(req.mode, req.input))}
    except RunError as e:
        raise HTTPException(status_code=409, detail=str(e))


@router.post("/cancel")
async def cancel():
    return {"cancelled": cancel_run()}


@router.post("/save-preview")
async def save_preview_route():
    try:
        return await asyncio.to_thread(save_preview)
    except RunError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.post("/install-actions")
async def install_actions_route(req: InstallRequest):
    keys = {**DEFAULT_KEYS, **(_cfg().get("keys") or {}), **(req.keys or {})}

    def run_install():
        with _photocraft() as pc:
            out = install_actions(pc, keys)
            notice(pc, "FUK actions installed",
                   [f"{ACTIONS[v]}: {out['actions'][v]['key'] or 'no key'}" for v in ACTIONS], "good")
            return out

    try:
        out = await asyncio.to_thread(run_install)
    except PhotoCraftError as e:
        raise HTTPException(status_code=pce._STATUS_CODES.get(e.kind, 502), detail=str(e))
    _bump(actions=out)
    return out


@router.post("/watch")
async def watch(req: WatchRequest):
    _bump(watch=bool(req.on))
    return {"watch": _state["watch"]}


def setup_photocraft_session(app, *, start_generation: Callable[[dict], str],
                             active_generations: dict, model_supports: Callable[[str], list],
                             gpu_blocked: Callable[[], bool] | None = None) -> None:
    _ctx.update(start_generation=start_generation, active_generations=active_generations,
                model_supports=model_supports, gpu_blocked=gpu_blocked)
    if (_cfg().get("watch") is False):
        _state["watch"] = False
    app.include_router(router)

