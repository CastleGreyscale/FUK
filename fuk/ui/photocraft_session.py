"""
PhotoCraft panel: generate from the open PhotoCraft document without leaving it.

The Blender addon's loop, for PhotoCraft. PhotoCraft can't host a panel or
call out (see photocraft_bridge.py), so the controls live in two places:

  - the FUK panel page (/photocraft), a narrow window beside PhotoCraft;
  - PhotoCraft's own function keys: an installed "FUK" action set whose actions
    leave a `fuk:<verb>` snapshot that the watcher here picks up.

Everything a run needs lives on the server, so a key pressed in PhotoCraft
works with the panel closed. A run:

  1. exports the active document (composite, selection or `_mask`, `@` layers,
     and `_ref` layers as the edit model's extra images);
  2. picks the input for the model: inpaint, EliGen, the composite as its
     control/edit image, or none (text to image at the document's size);
  3. builds the request from the open shot's slot for the panel's model, the
     way the Image tab does, and starts it in-process;
  4. shows the diffusion preview as a `_fuk_preview` layer, then rewinds the
     history so only the final layer remains;
  5. places the result as a layer. A full run keeps its history entry and
     writes the seed back to the shot; a quick preview parks its entry, and
     Save to History brings it back.

PhotoCraft runs follow the shot open in FUK, or stay on one picked in the panel
(POST session/shot) whatever FUK has open. New entries go to that shot's cache,
the same as anything else generated, and a run keeps the shot it started in.
The pick lasts until the server restarts or another project is opened. The panel's own settings sit in
the shot under `tabs.image.photocraft`; prompt, seed, steps and guidance are
read from and written to `tabs.image.modelSettings[<panel model>]`, and
`activeModel` is never rewritten.

A document can hold several edits: `_mask door` and `_ref door` make the edit
"door", which keeps its own prompt in `tabs.image.photocraft.edits`. A result
layer can be run again: `tabs.image.photocraft.rerun` then holds its entry and
settings, and stands in for the slot and the document until it is stopped.

    GET  /api/photocraft/session               state for the panel (no PhotoCraft calls)
    POST /api/photocraft/session/settings      patch the panel's settings in the shot
    POST /api/photocraft/session/shot          {filename}: work on this shot; null follows FUK
    POST /api/photocraft/session/run           {mode: full|preview, input?}
    POST /api/photocraft/session/cancel
    POST /api/photocraft/session/rerun         {on}: run the selected result layer again / stop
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
import numpy as np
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
    adaptive_alpha,
    blend,
    consume_triggers,
    edit_layers,
    export_document,
    find_document,
    find_mask_layer,
    fit_max_side,
    flatten_rgb,
    grow_mask,
    install_actions,
    layer_name,
    mask_from_layer,
    name_references,
    notice,
    parse_result,
    place_array,
    read_image,
    reference_image,
    resolve_document,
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
    get_project_folder,
    get_project_relative_url,
    get_project_state,
    patch_shot_file,
    pinned_shot,
)
from pydantic import BaseModel
from shot_files import is_shot_file

router = APIRouter(prefix="/api/photocraft/session", tags=["photocraft"])

WORKDIR = "_photocraft_io"     # under the shot's cache; history lists only known prefixes
KEEP_RUNS = 8
SMALL_REFERENCE = 256       # px on the longer side; below this a reference carries little detail
IMAGE_INPUTS = {"context_image", "controlnet", "edit_image"}
INPUT_MODES = ("auto", "composite", "inpaint", "eligen", "text")
PANEL_DEFAULTS = {"model": None, "input": "auto", "diffusion_preview": True,
                  "preview_scale": 0.5, "preview_steps": None, "edit": "", "mask_reach": 32}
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
    "pick": None,               # {folder, filename}: the shot picked in the panel; None follows FUK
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
    """The seed for this slot's mode, as the Image tab picks it."""
    rng = rng or random.SystemRandom()
    mode = (slot.get("seedMode") or "random").lower()
    seed, last = slot.get("seed"), slot.get("lastUsedSeed")
    if mode == "fixed" and (seed is not None or last is not None):
        return int(seed if seed is not None else last)  # an empty box keeps the last run's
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
    refs = [r["path"] for r in inputs.get("references") or []]
    p["prompt"] = name_references(p["prompt"], [r["layer"] for r in inputs.get("references") or []])
    if kind == "control":
        p["control_image_paths"] = [inputs["composite"], *refs]
    elif kind == "inpaint":
        p["inpaint_image_path"] = inputs["composite"]
        p["inpaint_mask_path"] = inputs.get("mask")
        p["inpaint_feather"] = int(slot.get("inpaint_feather", 16))
        p["inpaint_preserve"] = bool(slot.get("inpaint_preserve", True))
        if "edit_image" in supports:
            # An edit model only sees its edit images: without the document
            # there it repaints the mask blind to the scene. It goes first, so
            # "image 2" is the same layer in either kind of run.
            p["control_image_paths"] = [inputs["composite"], *refs]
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


def run_context(image: dict) -> tuple[str, dict, dict]:
    """(model, slot, panel settings) for the next run: a re-run's own settings,
    or the model's slot with the chosen edit's prompt over it."""
    panel = panel_settings(image)
    rerun = panel.get("rerun")
    defaults = _image_defaults()
    model = (rerun or {}).get("model") or panel_model(image, defaults.get("model") or "qwen_image")
    slot = {**defaults, **read_slot(image, model)}
    if rerun:
        slot.update(rerun["slot"])
    elif panel["edit"]:
        slot.update({"prompt": "", **((panel.get("edits") or {}).get(panel["edit"]) or {})})
    return model, slot, panel


def settings_view() -> dict:
    """What the panel shows: the panel's own settings plus its model's slot."""
    model, slot, panel = run_context(_image_tab())
    rerun = panel.get("rerun")
    return {
        **{k: panel[k] for k in PANEL_DEFAULTS},
        "rerun": {k: rerun.get(k) for k in ("entry", "layer", "edit", "kind", "references")} if rerun else None,
        "model": model,
        "prompt": slot.get("prompt") or "",
        "negative_prompt": slot.get("negative_prompt") or "",
        "steps": slot.get("steps"),
        "guidance_scale": slot.get("guidance_scale"),
        "seed": slot.get("seed"),
        "seedMode": slot.get("seedMode") or "random",
        "lastUsedSeed": slot.get("lastUsedSeed"),
        "loras": len(slot.get("loras") or []),
        "inpaint_feather": int(slot.get("inpaint_feather", 16)),
    }


SLOT_KEYS = {"prompt", "negative_prompt", "steps", "guidance_scale", "seed", "seedMode", "inpaint_feather"}
EDIT_KEYS = {"prompt", "negative_prompt"}       # what each named edit keeps for itself
PANEL_KEYS = set(PANEL_DEFAULTS)


def apply_settings(state: dict, patch: dict) -> None:
    """Write a panel edit into a shot dict: panel keys to tabs.image.photocraft,
    the rest to the panel model's slot (after a model change, the new one's).

    A named edit keeps its own prompts, and a re-run keeps everything. A change
    of edit applies last, so a prompt sent with it belongs to the edit left.
    """
    unknown = set(patch) - SLOT_KEYS - PANEL_KEYS
    if unknown:
        raise ValueError(f"Unknown settings: {', '.join(sorted(unknown))}")
    image = state.setdefault("tabs", {}).setdefault("image", {})
    panel = image.setdefault("photocraft", {})
    rerun = panel.get("rerun")
    for key in (PANEL_KEYS - {"edit"}) & set(patch):
        (rerun if rerun and key == "model" else panel)[key] = patch[key]
    if panel.get("input", "auto") not in INPUT_MODES:
        raise ValueError(f"input must be one of {', '.join(INPUT_MODES)}")
    slot_patch = {k: v for k, v in patch.items() if k in SLOT_KEYS}
    if rerun:
        rerun["slot"].update(slot_patch)
        slot_patch = {}
    elif panel.get("edit"):
        own = {k: slot_patch.pop(k) for k in EDIT_KEYS & set(slot_patch)}
        if own:
            panel.setdefault("edits", {}).setdefault(panel["edit"], {}).update(own)
    if slot_patch:
        slot = writable_slot(state, panel_model(image))
        slot.update(slot_patch)
    if "edit" in patch:
        panel["edit"] = str(patch["edit"] or "")


def _picked_shot() -> str | None:
    """The shot picked in the panel, while its project is open and it exists."""
    pick, folder = _state["pick"], get_project_folder()
    if pick and folder and pick["folder"] == str(folder) and (Path(folder) / pick["filename"]).is_file():
        return pick["filename"]
    return None


def pick_shot(filename: str | None) -> None:
    """Keep the panel and the hotkeys on one shot; None follows FUK again."""
    pick = None
    if filename:
        folder = get_project_folder()
        path = Path(folder) / Path(filename).name if folder else None
        if path is None or not is_shot_file(path) or not path.is_file():
            raise RunError(f"{filename} isn't a shot in the open project")
        pick = {"folder": str(folder), "filename": path.name}
    _bump(pick=pick)


def _current_shot() -> str:
    filename = _picked_shot() or get_current_filename()
    if not filename:
        raise RunError("No shot is open in FUK")
    return filename


@contextmanager
def _in_shot(filename: str | None = None):
    """Point the project functions at a shot (default: the panel's), as it is now."""
    filename = filename or _current_shot()
    with pinned_shot(filename) as found:
        if not found:
            raise RunError(f"{filename} isn't in the open project any more")
        yield filename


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
                    supports: set, model: str, edit: str = "") -> tuple[dict, dict, str, list[str]]:
    """Export the active document and write what the run feeds the model.

    The composite is capped at `max_side`, then scaled by `scale` (a quick
    preview's fraction of the full run's size, never under 256 px).
    """
    ex = pce._exchange()
    # A named edit has its own mask; a selection left standing isn't meant for it.
    export = export_document(pc, ex, None, selection_mask=not edit)
    ora = export.ora
    if edit:
        found = edit_layers([layer.name for layer in ora.layers]).get(edit)
        if found is None:
            raise RunError(f"No painted layer named '{MASK_LAYER} {edit}' in the document")
        mask_layer = ora.layers[found["mask"]]
    else:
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
    inputs["references"], more = _write_references(ora, run_dir, max_side, kind, supports, model, edit)
    warnings += more
    doc = dict(export.doc)
    return inputs, doc, kind, warnings


def _write_references(ora, run_dir: Path, max_side: int, kind: str, supports: set,
                      model: str, edit: str = "") -> tuple[list[dict], list[str]]:
    """Write the edit's `_ref` layers, which an edit model gets as image 2, 3, ..."""
    layers = [ora.layers[i] for i in edit_layers([layer.name for layer in ora.layers])[edit]["refs"]]
    if not layers:
        return [], []
    if "edit_image" not in supports:
        return [], [f"{model} doesn't take reference images, so the _ref layers are ignored"]
    if kind not in ("control", "inpaint"):
        return [], [f"The _ref layers are ignored in a {kind} run"]
    refs, warnings = [], []
    for layer in layers:
        image = reference_image(layer.pixels)
        if image is None:
            warnings.append(f"Skipped {layer.name!r}: nothing painted")
            continue
        image = fit_max_side(image, max_side)
        h, w = image.shape[:2]
        number = len(refs) + 2
        if max(w, h) < SMALL_REFERENCE:
            warnings.append(f"{layer.name!r} is only {w}×{h} px; a larger layer gives the model more detail")
        path = write_png(run_dir / f"reference_{number}.png", image)
        refs.append({"image": number, "layer": layer.name, "path": str(path), "size": [w, h]})
    return refs, warnings


# ---- running a result layer again ------------------------------------------

def _entry_meta(entry: str) -> tuple[Path, dict]:
    """A panel run's History folder in the open shot, and its metadata."""
    folder = get_project_cache_dir() / entry
    try:
        meta = json.loads((folder / "metadata.json").read_text())
    except (OSError, json.JSONDecodeError):
        raise RunError(f"{entry} isn't in this shot's History; pick the shot it was made in") from None
    if not (meta.get("photocraft") or {}).get("kind"):
        raise RunError(f"{entry} wasn't generated from this panel, so it can't be run again here")
    return folder, meta


def load_rerun() -> dict:
    """Take the selected result layer's run as the panel's settings."""
    with _in_shot() as filename:
        return _load_rerun(filename)


def _load_rerun(filename: str) -> dict:
    with _photocraft() as pc:
        doc = resolve_document(pc)
        info = pc.execute("document.inspect", document=doc["index"]) or {}
    result = _doc_summary(info)["result"]
    if not result:
        raise RunError("Select a layer named 'FUK img_gen_… s…' in PhotoCraft first")
    _, meta = _entry_meta(result["entry"])
    if int(meta.get("seed") or 0) != result["seed"]:
        raise RunError(f"This shot's {result['entry']} is a different picture; "
                       "pick the shot this layer was made in")
    origin = meta["photocraft"]
    slot = {
        "prompt": meta.get("prompt_source") or meta.get("prompt") or "",
        "negative_prompt": meta.get("negative_prompt") or "",
        "steps": meta.get("infer_steps"), "guidance_scale": meta.get("guidance_scale"),
        "seed": result["seed"], "seedMode": "fixed", "lastUsedSeed": result["seed"],
        "loras": meta.get("loras") or [], "lora": None,
        "detail_bias": meta.get("denoising_strength") or 1.0,
        "exponential_shift_mu": meta.get("exponential_shift_mu"),
    }
    for key in ("inpaint_feather", "inpaint_preserve", "eligen_alpha", "control_scale"):
        if meta.get(key) is not None:
            slot[key] = meta[key]
    rerun = {
        "entry": result["entry"], "layer": result["layer"], "model": meta.get("model"),
        "doc": {k: doc.get(k) for k in ("index", "name", "path")},
        "edit": origin.get("edit") or "", "kind": origin["kind"],
        "references": [r["layer"] for r in origin.get("references") or []], "slot": slot,
    }

    def write(state):
        image = state.setdefault("tabs", {}).setdefault("image", {})
        image.setdefault("photocraft", {})["rerun"] = rerun
    patch_shot_file(filename, write)
    return rerun


def stop_rerun() -> None:
    """Back to the document and the settings the panel had before."""
    def write(state):
        panel = ((state.get("tabs") or {}).get("image") or {}).get("photocraft") or {}
        panel["rerun"] = None
    patch_shot_file(_current_shot(), write)


def _inputs_from_entry(rerun: dict, run_dir: Path, scale: float, supports: set,
                       model: str) -> tuple[dict, str, list[str]]:
    """The inputs a run used, from its History entry: the same picture, mask and
    references, so only the settings differ between takes."""
    folder, meta = _entry_meta(rerun["entry"])
    origin, kind, warnings = meta["photocraft"], rerun["kind"], []
    if kind in ("inpaint", "eligen") and kind not in supports:
        raise RunError(f"{model} can't redo this layer: it doesn't support {kind}")
    if kind == "control" and not supports & IMAGE_INPUTS:
        raise RunError(f"{model} doesn't take an input image")

    def sized(source: Path, name: str, gray: bool = False) -> tuple[str, int, int]:
        if not source.is_file():
            raise RunError(f"{rerun['entry']} has lost its {source.name}, so it can't be run again")
        image = flatten_rgb(read_image(source))
        if scale < 1.0:
            image = fit_max_side(image, max(256, round(max(image.shape[:2]) * scale)))
        h, w = image.shape[:2]
        return str(write_png(run_dir / name, image[..., 0] if gray else image)), w, h

    path, w, h = sized(folder / "source.png", "composite.png")
    inputs: dict[str, Any] = {"composite": path, "width": _ceil16(w), "height": _ceil16(h), "pulled": [w, h],
                              "references": []}
    if kind == "inpaint" and origin.get("mask"):
        inputs["mask"] = sized(folder / "control" / "inpaint_mask.png", "mask.png", gray=True)[0]
        inputs["mask_from"] = origin["mask"]
    if kind == "eligen":
        inputs["eligen_dir"] = str(folder / "eligen")
        inputs["entities"] = [{"prompt": p} for p in origin.get("entities") or []]
    refs = origin.get("references") or []
    if refs and "edit_image" not in supports:
        warnings.append(f"{model} doesn't take reference images, so this layer's are ignored")
    elif refs:
        for ref in refs:
            path = folder / "control" / f"control_{ref['image'] - 1}.png"
            if not path.is_file():
                raise RunError(f"{rerun['entry']} has lost its reference {ref['layer']!r}")
            inputs["references"].append({**ref, "path": str(path)})
    return inputs, kind, warnings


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
    """One run, in the shot it was started for whatever is opened or picked meanwhile."""
    try:
        with _in_shot(run["shot"]):
            _run(run)
    except RunError as e:       # the shot went away before the run began
        _run_update(status="failed", phase="failed", error=str(e), finished_at=time.time())


def _run(run: dict) -> None:
    preview: PreviewLayer | None = None
    label = "Quick preview" if run["mode"] == "preview" else "Generate"
    try:
        model, slot, panel = run_context(_image_tab())
        rerun = panel.get("rerun")
        edit = rerun["edit"] if rerun else panel["edit"]
        if edit and not (slot.get("prompt") or "").strip():
            raise RunError(f"Write a prompt for the edit '{edit}' first")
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
            if rerun:
                inputs, kind, warnings = _inputs_from_entry(rerun, run_dir, scale, supports, model)
                doc = resolve_document(pc, find_document(pc, rerun["doc"]))
                was = _entry_meta(rerun["entry"])[1]["photocraft"].get("doc_size")
                if was and list(was) != [doc.get("width"), doc.get("height")]:
                    warnings.append(f"The document was {was[0]}×{was[1]} when this layer was made; "
                                    "check that the new one lines up")
            else:
                inputs, doc, kind, warnings = _prepare_inputs(pc, run_dir, max_side, scale, requested,
                                                              supports, model, edit)
            inputs["edit"] = edit
            inputs["version_of"] = rerun["entry"] if rerun else None
            ident = {"index": doc.get("index"), "name": doc.get("name"), "path": doc.get("path")}
            notice(pc, f"FUK · {label}", [f"{_shot_label(run['shot'])} · {model}",
                                          f"seed {seed} · {kind}"], "accent")
        _run_update(kind=kind, doc=doc.get("name"), warnings=warnings, phase="queued")
        if run["cancel"]:
            raise _Cancelled()

        payload = build_payload(slot, model, supports, kind, inputs, steps=steps, seed=seed,
                                live_preview=bool(panel.get("diffusion_preview", True)))
        # The layer gets the model's whole picture under a layer mask, so the
        # paste-back that FUK would bake in is done here, for the entry only.
        masked = bool(kind == "inpaint" and payload["inpaint_mask_path"] and payload["inpaint_preserve"])
        if masked:
            payload["inpaint_preserve"] = False
            # The model works a little past the paint, so it can finish edges
            # there; _mask_result keeps what it changed.
            reach = round(min(256, max(0, int(panel.get("mask_reach") or 0))) * scale)
            inputs["mask_reach"] = reach
            if reach:
                grown = grow_mask(read_image(inputs["mask"]), reach)
                payload["inpaint_mask_path"] = str(write_png(run_dir / "mask_reach.png", grown))
        payload["shot_file"] = run["shot"]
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
        if masked:
            result = _mask_result(gen_dir, result, inputs, payload["inpaint_feather"])
        _enrich_entry(gen_dir, run, doc, kind, inputs, masked)
        name = (f"FUK {gen_dir.name} s{seed_used}" if run["mode"] == "full"
                else f"FUK preview s{seed_used}") + (f" {edit}" if edit else "")
        _run_update(phase="placing")
        with _photocraft() as pc:
            preview.clear(pc)
            placed = place_array(pc, pce._exchange(), result, layer_name(name), find_document(pc, ident),
                                 layer_mask=masked, above=rerun["layer"] if rerun else None,
                                 hide_below=bool(rerun) and run["mode"] == "full")
        if placed["size"] != placed["doc_size"] and not placed["resized"]:
            warnings.append("The result's aspect ratio differs from the document's; placed unscaled")

        entry = None
        if run["mode"] == "full":
            entry = _entry_id(gen_dir)
            if rerun:
                _record_take(run["shot"], rerun, placed["name"], seed_used)
            else:
                _write_back_seed(run["shot"], model, seed_used)
            result_url = get_project_relative_url(gen_dir / "generated.png")
        else:
            parked = _park(gen_dir, run, seed_used, rerun, layer=placed["name"], doc=ident, edit=edit)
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


def _mask_result(gen_dir: Path, result, inputs: dict, feather: int):
    """Split an inpaint: the entry's image becomes the edit pasted onto the
    document; the return is the model's whole picture with the mask as alpha."""
    rgb = flatten_rgb(result)
    base = flatten_rgb(read_image(inputs["composite"]))
    alpha = adaptive_alpha(read_image(inputs["mask"]), base, rgb, feather, inputs.get("mask_reach") or 0)
    write_png(gen_dir / "generated.png", blend(base, rgb, alpha))
    return np.dstack([rgb, alpha])


def _enrich_entry(gen_dir: Path, run: dict, doc: dict, kind: str, inputs: dict,
                  masked: bool = False) -> None:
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
    if masked:
        meta["inpaint_preserve"] = True         # done in _mask_result
        if inputs.get("mask_reach"):
            # Keep the mask as painted, or running the entry again would grow it twice.
            (gen_dir / "control").mkdir(exist_ok=True)
            shutil.copy(inputs["mask"], gen_dir / "control" / "inpaint_mask.png")
    meta["source"] = get_project_relative_url(gen_dir / "source.png")
    meta["source_app"] = "photocraft"
    meta["photocraft"] = {
        "doc": doc.get("name"),
        "doc_size": [doc.get("width"), doc.get("height")],
        "pulled_size": inputs.get("pulled"),
        "input": run.get("input"),
        "kind": kind,
        "edit": inputs.get("edit") or "",
        "version_of": inputs.get("version_of"),
        "mask": inputs.get("mask_from"),
        "mask_reach": inputs.get("mask_reach") or 0,
        "entities": [e["prompt"] for e in inputs.get("entities") or []],
        "references": [{k: r[k] for k in ("image", "layer", "size")} for r in inputs.get("references") or []],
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


def _record_take(filename: str, rerun: dict, layer: str, seed: int) -> None:
    """The next take goes above this one. Nothing to do if the re-run was stopped."""
    def edit(state):
        now = (((state.get("tabs") or {}).get("image") or {}).get("photocraft") or {}).get("rerun")
        if now and now.get("entry") == rerun["entry"]:
            now["layer"] = layer
            record_seed(now["slot"], seed)
    try:
        patch_shot_file(filename, edit)
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as e:
        _log(f"Could not record the new take in {filename}: {e}", "warning")


def _park(gen_dir: Path, run: dict, seed: int, rerun: dict | None = None, **placed) -> Path:
    """Move a quick preview's entry out of History, keeping it for Save to History."""
    dest = _workdir() / "last_preview"
    if dest.exists():
        shutil.rmtree(dest)
    shutil.move(str(gen_dir), str(dest))
    with _lock:
        _state["parked"] = {"dir": str(dest), "was": str(gen_dir), "was_id": _entry_id(gen_dir),
                            "run": run["id"], "seed": seed, "shot": run["shot"], "model": run.get("model"),
                            "rerun": rerun, **placed}
    return dest


def _rename_layer(ident: dict, old: str, new: str) -> bool:
    try:
        with _photocraft(timeout=10.0) as pc:
            index = find_document(pc, ident)
            rows = (pc.execute("layer.list", document=index, flat=True) or {}).get("layers") or []
            row = next((r for r in rows if r.get("name") == old), None)
            if row is None:
                return False
            pc.execute("document.activate", document=index)
            pc.execute("layer.setProps", layer=row["id"], name=new)
            return True
    except PhotoCraftError as e:
        _log(f"Saved the preview, but its layer kept its name: {e}", "warning")
        return False


def save_preview() -> dict:
    """Bring the parked quick preview back into History as a normal entry."""
    with _lock:
        parked = _state["parked"]
    if not parked or not Path(parked["dir"]).is_dir():
        raise RunError("There is no quick preview to save")
    with _in_shot(parked["shot"]):      # the shot it was made in, not the one open now
        return _save_preview(parked)


def _save_preview(parked: dict) -> dict:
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
    # The layer's name is its link to the entry, which only now has one.
    name = layer_name(f"FUK {new_dir.name} s{parked['seed']} {parked['edit']}".strip())
    if _rename_layer(parked["doc"], parked["layer"], name) and parked["rerun"]:
        _record_take(parked["shot"], parked["rerun"], name, parked["seed"])
    if not parked["rerun"]:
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
    leaves = []         # what the export lists: layers, not the groups around them
    active = None

    def walk(layers):
        nonlocal active
        for layer in layers or []:
            name = layer.get("name") or ""
            if layer.get("id") is not None and layer.get("id") == info.get("activeLayer"):
                active = name
            rows.append(name)
            if not layer.get("children") and layer.get("kind") != "Group":
                leaves.append(name)
            walk(layer.get("children"))

    walk(info.get("layers"))
    edits = edit_layers(leaves)
    return {
        "name": info.get("name"), "path": info.get("path"),
        "width": info.get("width"), "height": info.get("height"), "depth": info.get("depth"),
        "has_selection": bool(info.get("hasSelection")),
        "has_mask": MASK_LAYER in rows,
        "entities": sum(1 for n in rows if n.startswith(ENTITY_PREFIX) and n[1:].strip()),
        "references": [leaves[i] for i in edits[""]["refs"]],
        "edits": [{"name": label, "references": [leaves[i] for i in edit["refs"]]}
                  for label, edit in edits.items() if label],
        "result": parse_result(active or ""),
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


class ShotRequest(BaseModel):
    filename: str | None = None


class RerunRequest(BaseModel):
    on: bool = True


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
        state = {k: v for k, v in _state.items() if k not in ("run", "parked", "pick")}
        state["run"] = _public_run(_state["run"])
        state["parked"] = bool(_state["parked"])
    state["open_shot"] = get_current_filename()
    try:
        with _in_shot() as filename:
            state["shot"] = {"filename": filename, "picked": _picked_shot() is not None,
                             **(get_current_project_info() or {})}
            state["settings"] = settings_view()
    except RunError:
        state["shot"] = state["settings"] = None
    state["keys"] = {**DEFAULT_KEYS, **(_cfg().get("keys") or {})}
    state["actions_names"] = ACTIONS
    return state


@router.post("/settings")
async def update_settings(req: SettingsPatch):
    try:
        filename = _current_shot()
        await asyncio.to_thread(patch_shot_file, filename, lambda s: apply_settings(s, req.values))
        _bump()
        with _in_shot(filename):
            return {"settings": settings_view()}
    except (RunError, ValueError) as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.post("/shot")
async def shot_route(req: ShotRequest):
    try:
        pick_shot(req.filename)
    except RunError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return await session_state()


@router.post("/run")
async def run(req: RunRequest):
    try:
        return {"run": _public_run(start_run(req.mode, req.input))}
    except RunError as e:
        raise HTTPException(status_code=409, detail=str(e))


@router.post("/cancel")
async def cancel():
    return {"cancelled": cancel_run()}


@router.post("/rerun")
async def rerun_route(req: RerunRequest):
    try:
        await asyncio.to_thread(load_rerun if req.on else stop_rerun)
        _bump()
        with _in_shot():
            return {"settings": settings_view()}
    except RunError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except PhotoCraftError as e:
        raise HTTPException(status_code=pce._STATUS_CODES.get(e.kind, 502), detail=str(e))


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

