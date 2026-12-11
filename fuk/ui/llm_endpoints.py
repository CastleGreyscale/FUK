"""
LLM Endpoints — Ollama integration for FUK

Phase 1: image description only. Prompt construction and storyboard assist
land later (see docs/LLM_INTEGRATION.md).

The Ollama server is expected to be running externally at OLLAMA_HOST
(default http://localhost:11434). FUK does not spawn or manage it.

VRAM strategy: every request passes keep_alive=0 so the model is evicted
from VRAM immediately after the response — the generation pipeline is the
primary VRAM tenant, the LLM is a transient guest.

Text-only work (Expand, the describe cleanup pass) can run on a separate text
model on the CPU instead: defaults.json "llm" (see text_llm). On the CPU it
stays loaded in RAM between calls and never touches VRAM.
"""

import base64
import io
import json
import os
import re
import uuid
from datetime import datetime
from pathlib import Path
from typing import Callable, List, NamedTuple, Optional

import requests
from fastapi import HTTPException, Query
from PIL import Image
from pydantic import BaseModel

import gpu_lease
import prompt_slots as ps
import tag_history as th
import tag_rules as tr


OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
LLM_MODEL = os.environ.get("FUK_LLM_MODEL", "qwen3-vl:8b")
DESCRIBE_MAX_SIZE = 1024
VIDEO_FRAME_MAX_SIZE = 512   # per-frame size for video describe — smaller because we send several
VIDEO_FRAME_COUNT = 6        # frames sampled evenly across the clip
VIDEO_REQUEST_TIMEOUT = 120  # multi-frame requests take longer
REQUEST_TIMEOUT = 60
# The first call to a CPU text model reads ~19 GB from disk and then processes
# the prompt on the CPU, which can pass a minute.
CPU_REQUEST_TIMEOUT = 240
# Output caps (Ollama num_predict). Uncapped, a model that loses its way keeps
# writing until the timeout, and at ~16 tok/s on the CPU that is minutes. An
# Expand reply (a ~300-word prompt, a negative and notes, as JSON) is ~700
# tokens; a cleaned tag is never longer than the tag it was given.
EXPAND_MAX_TOKENS = 900
CLEANUP_MAX_TOKENS = 800

VIDEO_EXTS = {".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v"}

# The description is re-used as generation prompt text, where "frame" reads as a
# literal picture frame / border. The VLM reaches for it constantly ("hair frames
# her face", "in the frame"), so the prompts below avoid the word themselves and
# this rule bans it outright.
DESCRIBE_NO_FRAME_RULE = (
    "Never use the words \"frame\", \"frames\", \"framed\" or \"framing\" in any "
    "sense. Hair falls beside, around or past the face; a subject sits in the "
    "image or the shot; composition is given by position and shot size "
    "(centered, left of image, close-up)."
)

DESCRIBE_SYSTEM = (
    "You are a visual description assistant for a VFX production pipeline. "
    "Describe images with the precision and language of a cinematographer or "
    "VFX supervisor.\n\n"
    "Focus on: subject, action, lighting quality and direction, color palette, "
    "atmosphere, camera angle/lens feel, depth of field, and any notable visual "
    "effects or stylistic choices.\n\n"
    "Be concrete. Avoid vague qualitative adjectives (\"beautiful\", \"stunning\"). "
    "Write in present tense. {length} No preamble.\n\n"
    + DESCRIBE_NO_FRAME_RULE
)

DESCRIBE_VIDEO_SYSTEM = (
    "You are a visual description assistant for a VFX production pipeline. "
    "You are given several stills sampled evenly across a short video clip, "
    "ordered from earliest to latest. Describe the clip with the language of a "
    "cinematographer or VFX supervisor.\n\n"
    "Cover, in this order: subject and action, how the action evolves across the "
    "clip, camera movement (push, pull, pan, tilt, handheld, static), lighting and "
    "color, atmosphere, and any notable stylistic choices.\n\n"
    "Treat the stills as a single continuous shot — do not describe them as separate "
    "images. Be concrete. Avoid vague qualitative adjectives. Write in present tense. "
    "{length} No preamble.\n\n"
    + DESCRIBE_NO_FRAME_RULE
)

# When the user supplies a focus, we swap the balanced "cover everything" brief
# for a directed one: nearly the whole description goes to the focus target, with
# at most a single clause of surrounding context. {focus} is the user's text.
DESCRIBE_FOCUS_SYSTEM = (
    "You are a visual description assistant for a VFX production pipeline, "
    "writing with the precision and language of a cinematographer or VFX "
    "supervisor.\n\n"
    "The description must concentrate almost entirely on this element:\n"
    "  \"{focus}\"\n\n"
    "Devote nearly the whole description to that element — its form, structure, "
    "materials and texture, color, condition, pose or action, and how it reads in "
    "the image. Be exhaustive and concrete about it. Mention lighting, setting, "
    "mood, camera, or other subjects only in a single brief clause, and only where "
    "they directly bear on the focus element. Do NOT write a balanced scene "
    "description.\n\n"
    "If the element is not visible, say so in one sentence instead of inventing it. "
    "Avoid vague qualitative adjectives (\"beautiful\", \"stunning\"). Write in "
    "present tense. {length} No preamble.\n\n"
    + DESCRIBE_NO_FRAME_RULE
)

DESCRIBE_FOCUS_VIDEO_SYSTEM = (
    "You are a visual description assistant for a VFX production pipeline. You are "
    "given several stills sampled evenly across a short video clip, ordered from "
    "earliest to latest. Write with the language of a cinematographer or VFX "
    "supervisor.\n\n"
    "The description must concentrate almost entirely on this element:\n"
    "  \"{focus}\"\n\n"
    "Devote nearly the whole description to that element — its form, materials and "
    "texture, color, condition, and how it moves or changes across the clip. Be "
    "exhaustive and concrete about it. Mention camera movement, lighting, setting, "
    "mood, or other subjects only in a single brief clause, and only where they "
    "directly bear on the focus element. Do NOT write a balanced scene description.\n\n"
    "Treat the stills as a single continuous shot. If the element is not visible, "
    "say so in one sentence instead of inventing it. Avoid vague qualitative "
    "adjectives. Write in present tense. {length} No preamble.\n\n"
    + DESCRIBE_NO_FRAME_RULE
)

# Strict focus — for descriptions that become prompt tags. The {rules} block comes
# from tag_rules.strict_rules(): what to cover for this kind of element and which
# other categories (lighting, backdrop, hair, makeup …) to leave out, so the tag
# doesn't drag its own light or surroundings into every scene it is used in.
DESCRIBE_FOCUS_STRICT_SYSTEM = (
    "You are a visual description assistant for a VFX production pipeline, "
    "writing with the precision of a costume, makeup or props department "
    "breakdown.\n\n"
    "Describe only this element:\n"
    "  \"{focus}\"\n\n"
    "{rules}\n\n"
    "If the element is not visible, say so in one sentence instead of inventing it. "
    "Avoid vague qualitative adjectives (\"beautiful\", \"stunning\"). Write in "
    "present tense. {length} No preamble.\n\n"
    + DESCRIBE_NO_FRAME_RULE
)

DESCRIBE_FOCUS_STRICT_VIDEO_SYSTEM = (
    "You are a visual description assistant for a VFX production pipeline. You are "
    "given several stills sampled evenly across a short video clip, ordered from "
    "earliest to latest, and treat them as one continuous shot.\n\n"
    "Describe only this element:\n"
    "  \"{focus}\"\n\n"
    "{rules}\n\n"
    "If the element is not visible, say so in one sentence instead of inventing it. "
    "Avoid vague qualitative adjectives. Write in present tense. {length} No "
    "preamble.\n\n"
    + DESCRIBE_NO_FRAME_RULE
)

EXPAND_SYSTEM_BASE = (
    "You are a prompt engineer for an AI media generation pipeline used in "
    "professional VFX and animation production. Your job is to refine the "
    "author's working draft into a clean, directive, generation-ready prompt "
    "while preserving their intent and any specific named phrases.\n\n"
    "Rules:\n"
    "- Treat the input as the author's draft. Refine and integrate; do not "
    "rewrite from scratch.\n"
    "- Write as a visual description, not an instruction. Subject, action, "
    "framing, lighting, mood, style. Concrete language. No filler.\n"
    "- Preserve the existing 'Style: ...' sentence if present — the listed "
    "phrases are authoritative style intent. Integrate them naturally rather "
    "than reworording them.\n"
    "- Use vocabulary phrases verbatim where they apply. Prefer them over "
    "inventing new style claims.\n"
    "- Negative prompt: technical failure modes relevant to the shot. No vague "
    "catch-alls.\n"
    "{mode_rule}\n\n"
    "Integration rules. These override 'refine, do not rewrite' and 'use "
    "vocabulary phrases verbatim': rewrite or cut the draft wherever it breaks "
    "them.\n"
    "- Put the subject in the scene: say where they are and what they are "
    "near, rather than describing a portrait and then a background.\n"
    "- Light the subject with the scene's own light sources: say where each "
    "light falls on their face, hair and body, in the same colour and "
    "direction as it falls on the set, which side falls into shadow, and "
    "where their shadow lands. A subject left evenly lit against a lit set "
    "looks pasted on.\n"
    "- Clothing, fur, fabric, props and skin take the scene's light too: say "
    "what colour each light turns them (white fur goes amber on the lamp "
    "side and pink-red on the red side; saturated red falls to near-black in "
    "shadow), or they render in their catalogue colours.\n"
    "- Keep wardrobe inside the subject sentence, in about 40 words at most: "
    "only what the shot shows, as worn. No item inventories, condition notes "
    "or objects outside the shot.\n"
    "- Order: setting, then the subject in it, then the light on the subject, "
    "then style. The lighting goes straight after the subject, never at the "
    "end of a long paragraph.\n"
    "\n"
    "- Output JSON only. No preamble, no markdown fences.\n\n"
    "Output schema:\n"
    "{{\"positive\": \"...\", \"negative\": \"...\", \"notes\": \"...\"}}\n\n"
    "The \"notes\" field is optional — use it only if there's a meaningful "
    "caveat or suggestion the author should know about."
)

EXPAND_MODE_RULE_IMAGE = (
    "- This is a still-image prompt. Do not describe motion or temporal action."
)
EXPAND_MODE_RULE_VIDEO = (
    "- This is a video prompt. Include motion description: subject action, "
    "camera move (push, pull, pan, tilt, handheld, static). Keep action "
    "language grounded and physically plausible."
)


# Length briefs dropped into the {length} slot of the describe prompts. Standard
# is the short, tag-sized output; detailed opens it up for when one element (a
# face, a costume) needs every visible feature captured. Detailed stays well
# under the 4000-char tag limit so "Tag all" still works.
DESCRIBE_LENGTH = {
    # (image, video) × (balanced, focus)
    False: {
        "image": "2-4 sentences.",
        "video": "3-5 sentences.",
        "image_focus": "2-4 sentences.",
        "video_focus": "3-5 sentences.",
    },
    True: {
        "image": (
            "Write one dense paragraph of 6-10 sentences. Work through each aspect "
            "in turn and record every concrete detail you can see — fine features, "
            "materials, textures, small objects, exact colors and where they sit."
        ),
        "video": (
            "Write one dense paragraph of 6-10 sentences. Record every concrete "
            "detail you can see and every change across the clip."
        ),
        "image_focus": (
            "Write one dense paragraph of 8-14 sentences. Work through the element "
            "systematically, part by part, giving each distinct feature its own "
            "concrete detail — shape, proportions, color, texture, markings, "
            "asymmetries, condition. Leave nothing visible out."
        ),
        "video_focus": (
            "Write one dense paragraph of 8-14 sentences. Work through the element "
            "systematically, part by part, giving each distinct feature its own "
            "concrete detail, and note how each changes across the clip."
        ),
    },
}
# Detailed mode sends a larger image so fine features survive the downscale.
DESCRIBE_DETAILED_MAX_SIZE = 1536
VIDEO_FRAME_DETAILED_MAX_SIZE = 768
DESCRIBE_DETAILED_NUM_CTX = 8192   # larger image + longer answer; keeps both in context


class DescribeRequest(BaseModel):
    image_path: str
    max_size: Optional[int] = None   # None → per-mode default below
    focus: Optional[str] = None
    detailed: bool = False
    strict: bool = True              # with a focus: tag-ready, other categories kept out


# ---------------------------------------------------------------------------
# Prompt tags — shorthand → full description expansion.
# Stored as a single JSON file under fuk/ui/data/prompt_tags.json. The format
# is intentionally simple so the same file can be consumed later by the
# storyboard / prompt-construction features without migration.
# ---------------------------------------------------------------------------

from fuk.paths import CONFIG_DIR as _CONFIG_DIR, DATA_DIR as _DATA_DIR

TAGS_FILE = _DATA_DIR / "prompt_tags.json"
# Superseded and deleted tag versions, `{tag_id: [version, ...]}` — see tag_history.py.
TAG_HISTORY_FILE = _DATA_DIR / "prompt_tag_history.json"
CATEGORIES_FILE = _DATA_DIR / "prompt_tag_categories.json"
_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 _\-]{0,63}$")
_SUBCATEGORY_RE = re.compile(r"^[a-z0-9][a-z0-9 _\-]{0,31}$")

# Two-level categories: a prime category plus an optional free-text
# subcategory. The prime list is shared by workspace and project (storyboard)
# tags so a tag keeps its category when it moves between them. Subcategories
# listed here are only suggestions — any subcategory already in use is offered
# too. Auto-written to CATEGORIES_FILE on first run; the user can edit that
# file freely afterwards — it is the source of truth from then on.
CATEGORIES_VERSION = 2
DEFAULT_CATEGORY_TREE = [
    {"name": "subject",     "subcategories": []},
    {"name": "character",   "subcategories": []},
    {"name": "wardrobe",    "subcategories": ["outfit", "top", "bottom", "outerwear", "footwear", "accessories"]},
    {"name": "prop",        "subcategories": []},
    {"name": "location",    "subcategories": []},
    {"name": "setting",     "subcategories": ["interior", "exterior"]},
    {"name": "lighting",    "subcategories": ["key", "fill", "rim", "practical", "natural", "time of day"]},
    {"name": "composition", "subcategories": ["framing", "shot size", "angle", "depth"]},
    {"name": "camera",      "subcategories": ["lens", "movement", "focus"]},
    {"name": "color",       "subcategories": ["palette", "grade"]},
    {"name": "style",       "subcategories": []},
    {"name": "atmosphere",  "subcategories": ["weather", "haze"]},
    {"name": "other",       "subcategories": []},
]


class TagPayload(BaseModel):
    name: str
    value: str
    category: Optional[str] = None
    subcategory: Optional[str] = None


class TagRecategorizePayload(BaseModel):
    ids: List[str]
    category: Optional[str] = None
    subcategory: Optional[str] = None


class TagPushPayload(BaseModel):
    """Workspace <-> project transfer. `ids` are tags in the source scope."""
    ids: List[str]
    move: bool = False        # remove from the source once the tag is in the destination
    overwrite: bool = False   # replace destination tags whose marker collides


def _load_tags() -> List[dict]:
    if not TAGS_FILE.exists():
        return []
    try:
        with open(TAGS_FILE) as f:
            data = json.load(f)
        return data.get("tags", []) if isinstance(data, dict) else []
    except Exception:
        return []


def _save_tags(tags: List[dict]) -> None:
    TAGS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(TAGS_FILE, "w") as f:
        json.dump({"tags": tags}, f, indent=2)


def _load_tag_history() -> dict:
    if not TAG_HISTORY_FILE.exists():
        return {}
    try:
        with open(TAG_HISTORY_FILE) as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_tag_history(history: dict) -> None:
    TAG_HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(TAG_HISTORY_FILE, "w") as f:
        json.dump(history, f, indent=2)


def _normalize_name(name: str) -> str:
    return " ".join(name.strip().split()).lower()


def _clean_tree(raw) -> List[dict]:
    """Normalize a category file's list — `"name"` or `{name, subcategories}`
    entries — into `[{name, subcategories}]`, dropping blanks and duplicates."""
    out: List[dict] = []
    seen = set()
    for entry in raw or []:
        if isinstance(entry, dict):
            name, subs = entry.get("name"), entry.get("subcategories") or []
        else:
            name, subs = entry, []
        name = str(name or "").strip().lower()
        if not name or name in seen:
            continue
        seen.add(name)
        clean_subs = list(dict.fromkeys(
            str(x).strip().lower() for x in subs if str(x).strip()
        ))
        out.append({"name": name, "subcategories": clean_subs})
    return out


def _write_category_tree(tree: List[dict]) -> None:
    CATEGORIES_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(CATEGORIES_FILE, "w") as f:
        json.dump({"version": CATEGORIES_VERSION, "categories": tree}, f, indent=2)


def _load_category_tree() -> List[dict]:
    """Read the user-editable category tree, seeding the file on first run.

    A version-1 file (a flat name list) is upgraded once, in place: the default
    categories it lacks are added in the default order, the user's own extras
    are kept after them, and known categories get their suggested
    subcategories. After that the file is left alone, so a category the user
    deletes stays deleted.
    """
    if not CATEGORIES_FILE.exists():
        tree = _clean_tree(DEFAULT_CATEGORY_TREE)
        _write_category_tree(tree)
        return tree
    try:
        with open(CATEGORIES_FILE) as f:
            data = json.load(f)
    except Exception:
        return _clean_tree(DEFAULT_CATEGORY_TREE)
    data = data if isinstance(data, dict) else {}
    tree = _clean_tree(data.get("categories"))
    if (data.get("version") or 1) < CATEGORIES_VERSION:
        defaults = {c["name"]: c for c in _clean_tree(DEFAULT_CATEGORY_TREE)}
        upgraded = [
            {"name": n, "subcategories": list(dict.fromkeys(
                defaults[n]["subcategories"]
                + next((c["subcategories"] for c in tree if c["name"] == n), [])
            ))}
            for n in defaults
        ]
        upgraded += [c for c in tree if c["name"] not in defaults]
        tree = upgraded
        try:
            _write_category_tree(tree)
        except Exception:
            pass
    return tree


def _load_categories() -> List[str]:
    """Prime category names, in display order."""
    return [c["name"] for c in _load_category_tree()]


def _clean_category(category: Optional[str], subcategory: Optional[str]) -> tuple[Optional[str], Optional[str]]:
    """Validate a (category, subcategory) pair against the shared prime list."""
    category = (category or "").strip().lower() or None
    subcategory = " ".join((subcategory or "").strip().lower().split()) or None
    if category is not None:
        allowed = _load_categories()
        if category not in allowed:
            raise HTTPException(
                status_code=400,
                detail=f"Unknown category '{category}'. Allowed: {', '.join(allowed)}",
            )
    if subcategory is not None:
        if category is None:
            raise HTTPException(status_code=400, detail="A subcategory needs a category")
        if not _SUBCATEGORY_RE.match(subcategory):
            raise HTTPException(
                status_code=400,
                detail="Subcategory: 1-32 chars, letters/digits/space/underscore/hyphen",
            )
    return category, subcategory


def _validate_payload(payload: TagPayload) -> tuple[str, str, Optional[str], Optional[str]]:
    name = _normalize_name(payload.name)
    value = payload.value.strip()
    if not name:
        raise HTTPException(status_code=400, detail="Tag name is required")
    if not _NAME_RE.match(name):
        raise HTTPException(
            status_code=400,
            detail="Tag name: 1-64 chars, letters/digits/space/underscore/hyphen, must start alphanumeric",
        )
    if not value:
        raise HTTPException(status_code=400, detail="Tag value is required")
    if len(value) > 4000:
        raise HTTPException(status_code=400, detail="Tag value too long (max 4000 chars)")
    category, subcategory = _clean_category(payload.category, payload.subcategory)
    return name, value, category, subcategory


def _encode_image_for_describe(image_path: Path, max_size: int) -> str:
    img = Image.open(image_path).convert("RGB")
    img.thumbnail((max_size, max_size), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode()


def _encode_pil_for_describe(img: "Image.Image", max_size: int) -> str:
    img = img.convert("RGB")
    img.thumbnail((max_size, max_size), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=82)
    return base64.b64encode(buf.getvalue()).decode()


def _sample_video_frames(video_path: Path, n: int, max_size: int) -> List[str]:
    """Pull N evenly-spaced frames from a video, return them as base64 JPEGs."""
    # cv2 is a heavy import — defer it so the LLM module doesn't pay the cost
    # unless a video is actually being described.
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path.name}")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total <= 0:
        cap.release()
        raise RuntimeError("Video has no frames")

    # Even spacing, biased slightly inward so we don't waste a sample on a
    # black first/last frame.
    if total <= n:
        indices = list(range(total))
    else:
        indices = [int((i + 0.5) * total / n) for i in range(n)]

    frames_b64: List[str] = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame_bgr = cap.read()
        if not ok or frame_bgr is None:
            continue
        # cv2 gives BGR; PIL expects RGB
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(frame_rgb)
        frames_b64.append(_encode_pil_for_describe(img, max_size))

    cap.release()
    if not frames_b64:
        raise RuntimeError("Could not decode any frames from the video")
    return frames_b64


class OllamaError(Exception):
    """An Ollama failure, carrying the HTTP status the web layer should return."""

    def __init__(self, status_code: int, detail: str):
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


def ollama_chat(
    messages: List[dict],
    *,
    model: Optional[str] = None,
    options: Optional[dict] = None,
    keep_alive=0,
    timeout: float = REQUEST_TIMEOUT,
    think: Optional[bool] = None,
) -> str:
    """One non-streaming /api/chat call; returns the reply with any <think> block
    stripped (possibly empty — the caller decides whether that is an error).

    keep_alive defaults to 0 (evict right after) because the generation pipeline
    is the primary VRAM tenant. A batch caller such as the LoRA captioner passes
    a duration instead, so the model is not reloaded for every image, and calls
    ollama_unload() once at the end.

    think=False turns off a thinking model's reasoning pass (omitted: the model's
    default) — for mechanical text edits, where reasoning only costs time.
    """
    model = model or LLM_MODEL
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "keep_alive": keep_alive,
        "options": options or {},
    }
    if think is not None:
        payload["think"] = think
    try:
        r = requests.post(f"{OLLAMA_HOST}/api/chat", json=payload, timeout=timeout)
    except requests.Timeout:
        raise OllamaError(504, "LLM request timed out")
    except requests.ConnectionError:
        raise OllamaError(503, f"Ollama unavailable at {OLLAMA_HOST}. Is `ollama serve` running?")

    if r.status_code == 404:
        raise OllamaError(404, f"Model {model} not pulled. Run: ollama pull {model}")
    if not r.ok:
        raise OllamaError(r.status_code, f"Ollama error: {r.text[:300]}")

    content = ((r.json().get("message") or {}).get("content") or "").strip()
    if "<think>" in content:
        content = content.split("</think>")[-1].strip()
    return content


def ollama_unload(model: Optional[str] = None) -> None:
    """Evict a model from VRAM now (keep_alive=0). Never raises."""
    try:
        requests.post(f"{OLLAMA_HOST}/api/generate",
                      json={"model": model or LLM_MODEL, "keep_alive": 0}, timeout=10)
    except requests.RequestException:
        pass


class TextLLM(NamedTuple):
    """Where text-only LLM work runs. See text_llm()."""
    model: str
    device: str          # "cpu" | "gpu"
    options: dict        # extra Ollama options (num_gpu: 0 on the CPU)
    keep_alive: object   # 0 on the GPU (evict), a duration on the CPU
    timeout: float


def _llm_settings(config_dir: Optional[Path]) -> dict:
    """The "llm" section of defaults.json, or {} when absent or unreadable.
    Read per call, so editing it takes effect without a restart."""
    if not config_dir:
        return {}
    try:
        with open(Path(config_dir) / "defaults.json") as f:
            section = json.load(f).get("llm")
        return section if isinstance(section, dict) else {}
    except (OSError, ValueError):
        return {}


def text_llm(config_dir: Optional[Path]) -> TextLLM:
    """The model, device and Ollama options for text-only work: Expand and the
    strict-describe cleanup pass. Describe itself and the LoRA captioner need
    vision and stay on LLM_MODEL.

    defaults.json "llm": {"text_model", "text_device": "cpu"|"gpu",
    "text_keep_alive"}; FUK_LLM_TEXT_MODEL / FUK_LLM_TEXT_DEVICE override.
    With none of it set this is LLM_MODEL on the GPU, evicted after each call,
    as before. On the CPU, Ollama is told num_gpu=0 and the model stays loaded
    in RAM (text_keep_alive, default 30m) so later calls skip the load and
    reuse the cached system prompt.
    """
    cfg = _llm_settings(config_dir)
    model = (os.environ.get("FUK_LLM_TEXT_MODEL") or cfg.get("text_model") or LLM_MODEL).strip()
    device = (os.environ.get("FUK_LLM_TEXT_DEVICE") or cfg.get("text_device") or "gpu").strip().lower()
    if device != "cpu":
        return TextLLM(model, "gpu", {}, 0, REQUEST_TIMEOUT)
    return TextLLM(model, "cpu", {"num_gpu": 0}, cfg.get("text_keep_alive") or "30m",
                   CPU_REQUEST_TIMEOUT)


def text_llm_on_cpu(config_dir: Optional[Path]) -> bool:
    return text_llm(config_dir).device == "cpu"


def _ollama_health(config_dir: Optional[Path] = None) -> dict:
    """Probe Ollama and report whether the configured model is available."""
    try:
        r = requests.get(f"{OLLAMA_HOST}/api/tags", timeout=3)
        r.raise_for_status()
    except requests.RequestException as e:
        return {"available": False, "model_present": False, "error": str(e)}

    tags = r.json().get("models", []) or []
    names = {m.get("name", "") for m in tags}
    text = text_llm(config_dir)
    return {
        "available": True,
        "model": LLM_MODEL,
        "model_present": LLM_MODEL in names,
        "text_model": text.model,
        "text_device": text.device,
        "text_model_present": text.model in names,
        "models": sorted(names),
    }


# ---------------------------------------------------------------------------
# Prompt token unification — tags + LoRA triggers + caption-analysis phrases
# all surface through a single /api/prompt/tokens endpoint so the frontend
# autocomplete and slot picker only need to know one shape.
# ---------------------------------------------------------------------------

CAPTIONS_DIR = _DATA_DIR / "lora_captions"

# Markers must be safe in a prompt textarea. Underscores, digits, hyphen.
_MARKER_CHAR_RE = re.compile(r"[^A-Za-z0-9_\-]+")
# An optional `:framing` suffix picks one wording of the expansion (`#al:wide`).
_MARKER_SCAN_RE = re.compile(r"#([A-Za-z0-9][A-Za-z0-9_\-]*)(?::([A-Za-z_]+))?")

# Framing variants. A long character description drags every image back toward
# a portrait, and one that mentions shoes puts shoes into a knees-up image (see
# the Blender addon's framing.py), so a LoRA may carry narrower and wider
# wordings of its inject text under `inject_variants`. All of it is optional:
# an entry with no variants, or none for the framing asked for, expands to its
# plain `inject_text` exactly as before.
FRAMINGS = ("close", "medium", "wide")
# The shot sizes the Blender addon measures (framing.EXTENT_PREFIX keys) and the
# variant each one falls back to. A variant may also be keyed by the shot size
# itself when one of them needs its own wording.
SHOT_TO_FRAMING = {
    "extreme_close_up": "close",
    "close_up": "close",
    "chest_up": "medium",
    "waist_up": "medium",
    "thighs_up": "medium",
    "knees_up": "medium",
    "full_body": "wide",
    "wide": "wide",
}
_FRAMING_NAMES = set(FRAMINGS) | set(SHOT_TO_FRAMING)


def _normalize_framing(framing: Optional[str]) -> str:
    """A framing name as the variant tables spell it, or "" if it names none."""
    f = (framing or "").strip().lower().replace("-", "_").replace(" ", "_")
    return f if f in _FRAMING_NAMES else ""


def _clean_variants(raw) -> dict:
    """`inject_variants` from config -> {framing: text}, dropping blanks and unknown keys."""
    if not isinstance(raw, dict):
        return {}
    out = {}
    for key, value in raw.items():
        name = _normalize_framing(key)
        text = value.strip() if isinstance(value, str) else ""
        if name and text:
            out[name] = text
    return out


def _pick_variant(variants: Optional[dict], framing: Optional[str]) -> tuple[Optional[str], str]:
    """(text, variant key used) for a framing, or (None, "") to use the default.

    The exact name wins, then the close/medium/wide it belongs to.
    """
    f = _normalize_framing(framing)
    if not variants or not f:
        return None, ""
    for key in (f, SHOT_TO_FRAMING.get(f)):
        if key and key in variants:
            return variants[key], key
    return None, ""

# Min share of captions a phrase must appear in to be surfaced as a token.
CAPTION_MIN_DOC_SHARE = 0.05
CAPTION_TOP_N = 30  # per LoRA, taken from bigrams+trigrams pool

# Small keyword map for auto-categorizing caption phrases. Cheap but covers
# the obvious cases; anything that doesn't match falls into "uncategorized".
_CAPTION_CATEGORY_KEYWORDS = [
    ("lighting",    ("light", "lit", "shadow", "key", "backlit", "rim", "glow", "silhouette")),
    ("camera",      ("lens", "frame", "framing", "angle", "shot", "focus", "dof", "depth of field", "telephoto", "wide-angle", "close-up")),
    ("composition", ("composition", "centered", "rule of thirds", "negative space", "symmetr")),
    ("color",       ("color", "colour", "palette", "tone", "hue", "saturation", "muted", "warm", "cool")),
    ("style",       ("cinematic", "aesthetic", "grain", "film", "noir", "style", "stylized", "vintage", "retro", "nostalgic")),
    ("atmosphere",  ("mood", "atmosphere", "ambience", "ambient", "haze", "fog", "smoke")),
    ("setting",     ("interior", "exterior", "scene", "backdrop", "environment", "urban", "rural")),
    ("subject",     ("subject", "figure", "person", "character", "portrait")),
]


def _name_to_marker(name: str) -> str:
    """Slug a token name into a `#marker` form."""
    slug = _MARKER_CHAR_RE.sub("_", name.strip()).strip("_")
    return f"#{slug}" if slug else ""


def _model_family(model: Optional[str]) -> Optional[str]:
    """qwen_image -> qwen, wan_2_2 -> wan, etc. None passes through."""
    if not model:
        return None
    return str(model).split("_", 1)[0].lower()


_PIPELINES_CACHE: dict = {}   # path -> (mtime, {model id: pipeline})


def _model_pipeline(config_dir: Optional[Path], model: Optional[str]) -> Optional[str]:
    """models.json `pipeline` for a model id (qwen_image_2512 -> qwen,
    qwen_image_21 -> qwen21), or None. Not _model_family: that reads the id's
    first word, which makes both of those "qwen" though their prompt limits
    differ by 16x. Cached until models.json changes."""
    if not config_dir or not model:
        return None
    path = Path(config_dir) / "models.json"
    try:
        mtime = path.stat().st_mtime
        cached = _PIPELINES_CACHE.get(path)
        if not cached or cached[0] != mtime:
            with open(path) as f:
                data = json.load(f)
            table = {k: v.get("pipeline") for k, v in data.items()
                     if isinstance(v, dict) and v.get("pipeline")}
            cached = _PIPELINES_CACHE[path] = (mtime, table)
        return cached[1].get(str(model))
    except (OSError, ValueError):
        return None


def _model_ids(model) -> List[str]:
    """Normalize a config `model` field to a list of model ids.

    A LoRA's `model` may be a single id (``"qwen_image"``) or a list of the
    variants it ships for (``["qwen_image", "qwen_image_2512"]``). Both forms
    flow through here so downstream filtering/keying never has to care which.
    """
    if not model:
        return []
    items = model if isinstance(model, list) else [model]
    return [s for s in (str(m).strip() for m in items) if s]


def _categorize_caption_phrase(phrase: str) -> Optional[str]:
    p = phrase.lower()
    for cat, kws in _CAPTION_CATEGORY_KEYWORDS:
        if any(kw in p for kw in kws):
            return cat
    return None


def _load_loras_config(config_dir: Path) -> List[dict]:
    """Read defaults_loras.json -> list of lora dicts. Empty list if missing."""
    path = config_dir / "defaults_loras.json"
    if not path.exists():
        return []
    try:
        with open(path) as f:
            data = json.load(f)
        loras = data.get("loras", [])
        return loras if isinstance(loras, list) else []
    except Exception:
        return []


def _tag_tokens() -> List[dict]:
    """Render saved prompt tags into the unified token shape."""
    out = []
    for t in _load_tags():
        name = t.get("name", "").strip()
        value = t.get("value", "").strip()
        if not name or not value:
            continue
        marker = _name_to_marker(name)
        if not marker:
            continue
        out.append({
            "id": f"tag:{t.get('id') or name}",
            "source": "tag",
            "name": name,
            "marker": marker,
            "expansion": value,
            "category": t.get("category"),
            "subcategory": t.get("subcategory"),
        })
    return out


def _lora_tokens(config_dir: Path, model_family: Optional[str]) -> List[dict]:
    """Synthesize tokens from defaults_loras.json trigger words.

    The same trigger often appears across multiple model variants (e.g. an
    Italian_Horror LoRA shipped for both qwen_image and qwen_image_2512).
    They collapse to one token here so the dropdown doesn't repeat itself —
    the resolved entry just records that more than one variant exists.
    """
    by_marker: dict[str, dict] = {}
    for entry in _load_loras_config(config_dir):
        trigger = (entry.get("trigger_word") or "").strip()
        inject = (entry.get("inject_text") or "").strip()
        if not trigger or not inject:
            continue
        entry_models = _model_ids(entry.get("model"))
        if model_family and not any(_model_family(m) == model_family for m in entry_models):
            continue
        marker = _name_to_marker(trigger)
        if not marker:
            continue
        lora_name = entry.get("name") or trigger
        entry_model = entry_models[0] if entry_models else ""
        lora_key = f"{entry_model}/{lora_name}" if entry_model else lora_name
        existing = by_marker.get(marker)
        if existing:
            existing.setdefault("lora_keys", []).append(lora_key)
            continue
        by_marker[marker] = {
            "id": f"lora:{trigger}",
            "source": "lora",
            "name": trigger,
            "marker": marker,
            "expansion": inject,
            "category": "style",
            "lora": lora_name,
            "lora_key": lora_key,
            "lora_keys": [lora_key],
            "model": entry_model or None,
            "default_strength": entry.get("default_strength"),
            "variants": _clean_variants(entry.get("inject_variants")),
        }
    return list(by_marker.values())


def _read_caption_analysis(path: Path) -> Optional[dict]:
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return None


def _caption_tokens_for_lora(analysis: dict) -> List[dict]:
    """Extract top bigrams/trigrams as tokens, filtered by doc_freq share."""
    captions_total = int(analysis.get("captions_total") or 0)
    trigger = (analysis.get("trigger_word") or "").strip()
    if captions_total <= 0 or not trigger:
        return []

    # Pool bigrams + trigrams; rank by doc_freq descending.
    pool = []
    for src in ("bigrams", "trigrams"):
        for item in analysis.get(src) or []:
            term = (item.get("term") or "").strip()
            doc_freq = int(item.get("doc_freq") or 0)
            if not term or doc_freq <= 0:
                continue
            share = doc_freq / captions_total
            if share < CAPTION_MIN_DOC_SHARE:
                continue
            pool.append((term, doc_freq, share, item.get("count") or doc_freq))

    pool.sort(key=lambda x: x[1], reverse=True)
    pool = pool[:CAPTION_TOP_N]

    out = []
    for term, doc_freq, share, count in pool:
        out.append({
            "id": f"caption:{trigger}:{term}",
            "source": "caption",
            "name": term,
            # Caption phrases are already short natural language — insert
            # them as raw text rather than a marker. The frontend treats
            # marker=null as "paste expansion directly, no compile step."
            "marker": None,
            "expansion": term,
            "category": _categorize_caption_phrase(term),
            "lora_trigger": trigger,
            "score": round(share, 3),
            "count": count,
        })
    return out


def _caption_tokens(active_lora_triggers: set) -> List[dict]:
    """Load caption analyses, filter to active LoRA trigger words."""
    if not CAPTIONS_DIR.exists() or not active_lora_triggers:
        return []
    out = []
    for path in sorted(CAPTIONS_DIR.glob("*.json")):
        analysis = _read_caption_analysis(path)
        if not analysis:
            continue
        trigger = (analysis.get("trigger_word") or "").strip()
        if trigger and trigger in active_lora_triggers:
            out.extend(_caption_tokens_for_lora(analysis))
    return out


def _resolve_active_lora_triggers(
    config_dir: Path,
    active_loras: List[str],
) -> set:
    """Map active LoRA identifiers (name, key, or trigger) to their triggers.

    Anything that doesn't resolve via defaults_loras.json falls through as
    its raw form — that lets a caption analysis file work even when its LoRA
    isn't registered yet, which is common during LoRA-builder iteration.
    """
    if not active_loras:
        return set()
    cfg = _load_loras_config(config_dir)
    requested = {s.strip() for s in active_loras if s and s.strip()}
    triggers = set()
    matched = set()
    for entry in cfg:
        trigger = (entry.get("trigger_word") or "").strip()
        if not trigger:
            continue
        name = entry.get("name") or ""
        composites = {f"{m}/{name}" for m in _model_ids(entry.get("model"))}
        for r in requested:
            if r == name or r == trigger or r in composites:
                triggers.add(trigger)
                matched.add(r)
    # Anything the user passed that didn't match a registered LoRA still
    # gets a shot at lining up with a caption analysis file by trigger word.
    triggers.update(requested - matched)
    return triggers


class CompileRequest(BaseModel):
    text: str
    model: Optional[str] = None
    active_loras: Optional[List[str]] = None
    # Style chips assembled via the slot picker. Each entry is either a
    # `#marker` (resolved against the same vocabulary as inline expansion)
    # or a literal phrase (caption-derived tokens have no marker). They
    # are joined into one trailing "Style: …" sentence so the compiled
    # prompt retains a disciplined structure even without the LLM path.
    style_chips: Optional[List[str]] = None
    style_label: Optional[str] = "Style"


_SENTENCE_END_RE = re.compile(r"[.!?]['\")\]]*\s*$")
_MOOD_LABEL = "Mood"

# One auto-appended mood tail: blank-line separator + "Mood: …" running to EOL.
# Anchored to the end of the string so an author's inline "Mood:" mid-prompt is
# left untouched — we only peel stacked tails off the end.
_MOOD_TAIL_RE = re.compile(r"\s*\n\s*" + re.escape(_MOOD_LABEL) + r":[^\n]*$", re.IGNORECASE)


def _strip_trailing_mood_blocks(text: str) -> str:
    """Remove any trailing auto-appended `Mood: …` block(s) from a resolved
    prompt so regenerating a round-tripped prompt doesn't stack them."""
    prev = None
    while prev != text:
        prev = text
        text = _MOOD_TAIL_RE.sub("", text).rstrip()
    return text


def _normalize_mood_mode(mode: Optional[str]) -> str:
    """Which storyboard mood applies: "video" for the Video tab, else "image"."""
    return "video" if (mode or "").strip().lower() == "video" else "image"


def _storyboard_context() -> tuple[List[dict], dict]:
    """Lazy-load storyboard project-tag tokens and the image/video moods for
    the active project. Moods come back as {"image": str, "video": str}.

    Imported lazily so this module stays usable in test contexts where the
    project folder isn't set. Failures are silent — the storyboard is optional.
    """
    empty = {"image": "", "video": ""}
    try:
        import storyboard_manager as sm
        from project_endpoints import get_project_folder
        folder = get_project_folder()
        if not folder:
            return [], empty
        manifest = sm.load_manifest(folder)
        moods = {k: sm.get_mood(manifest, k) for k in sm.MOOD_KINDS}
        return sm.tag_tokens(manifest), moods
    except Exception:
        return [], empty


def _storyboard_active_loras() -> List[str]:
    """Project-wide active LoRAs from the storyboard manifest.

    These are unioned with whatever the caller passes so the storyboard's
    LoRA picker activates caption autocomplete across the storyboard tab
    AND adds context on the per-shot Image/Video panels.
    """
    try:
        import storyboard_manager as sm
        from project_endpoints import get_project_folder
        folder = get_project_folder()
        if not folder:
            return []
        manifest = sm.load_manifest(folder)
        return sm.get_active_loras(manifest)
    except Exception:
        return []


def _marker_tokens(config_dir: Path, model_family: Optional[str]) -> dict:
    """`marker -> token` for every marker the vocabulary knows.

    Precedence (first one to claim a marker wins):
      1. Storyboard tags — project-local, live with the manifest.
      2. Workspace tags (prompt_tags.json) — shared across projects.
      3. LoRA triggers (defaults_loras.json) — auto-generated shorthand.

    Project tags shadow workspace tags by design — the user opted into the
    project, so their named entities override generic shorthand.
    """
    sb_tag_tokens, _ = _storyboard_context()
    out: dict[str, dict] = {}
    for tok in [*sb_tag_tokens, *_tag_tokens(), *_lora_tokens(config_dir, model_family)]:
        m = tok.get("marker")
        if m and m not in out:
            out[m] = tok
    return out


def _vocabulary(config_dir: Path, model_family: Optional[str]) -> tuple[dict, dict, dict]:
    """The `marker -> expansion` map used by compile and resolve, the
    `marker -> {framing: expansion}` variants for the markers that have any,
    and `marker -> category` (None where a token has none). Precedence is
    `_marker_tokens`'.
    """
    tokens = _marker_tokens(config_dir, model_family)
    marker_to_expansion = {m: t["expansion"] for m, t in tokens.items()}
    # Only LoRA tokens carry variants, so a tag that shadows a LoRA's marker
    # is never swapped for the LoRA's wording by a framing.
    marker_to_variants = {m: t["variants"] for m, t in tokens.items() if t.get("variants")}
    marker_to_category = {m: t.get("category") for m, t in tokens.items()}
    return marker_to_expansion, marker_to_variants, marker_to_category


def _vocabulary_map(config_dir: Path, model_family: Optional[str]) -> dict:
    """The `marker -> expansion` part of `_vocabulary`."""
    return _vocabulary(config_dir, model_family)[0]


def _compile_prompt(
    text: str,
    config_dir: Path,
    model: Optional[str],
    active_loras: Optional[List[str]],
    style_chips: Optional[List[str]] = None,
    style_label: str = "Style",
) -> dict:
    """Place slot-picker chips around the author's text, in slot order.

    Each chip goes where its tag's category belongs (see prompt_slots):
    framing, then the place, then the author's text with the subject chips,
    then lighting, so the light reads as falling on the subject rather than
    on a separate background. Those chips go in as raw `#markers`, like inline
    ones. Style chips, and any chip with no category or that is a raw phrase,
    drain into the trailing "Style: …" sentence as before, expanded.

    Inline `#markers` in `text` are NOT expanded here — they stay raw and are
    resolved at generation time (see `_resolve_prompt`). This keeps subjects
    like `#sarah` live: editing the global description changes every shot's
    output without rewriting the prompt textareas.
    """
    family = _model_family(model)
    marker_to_expansion, _, marker_to_category = _vocabulary(config_dir, family)

    expanded_markers: List[str] = []   # only chips that were resolved
    unknown_markers: List[str] = []

    # A chip is either a marker (`#noir`) or a raw phrase. Marker chips
    # resolve through the same vocabulary as inline markers.
    chips: List[dict] = []
    seen: set = set()
    for raw in (style_chips or []):
        chip = (raw or "").strip()
        if not chip:
            continue
        slot = "style"
        if chip.startswith("#"):
            exp = marker_to_expansion.get(chip)
            if exp is None:
                unknown_markers.append(chip)
                continue
            expanded_markers.append(chip)
            slot = ps.slot_of(marker_to_category.get(chip))
            piece = chip if slot != "style" else exp.strip()
        else:
            piece = chip
        # De-dupe case-insensitively so two LoRAs with the same inject text
        # don't double up in the style sentence.
        key = piece.lower()
        if not piece or key in seen:
            continue
        seen.add(key)
        chips.append({"slot": slot, "piece": piece})

    label = (style_label or "Style").strip() or "Style"
    style_parts = [c["piece"] for c in chips if c["slot"] == "style"]
    style_sentence = f"{label}: " + ", ".join(style_parts) + "." if style_parts else ""

    compiled = ps.assemble(text, chips, _SENTENCE_END_RE, style_label=label)

    # Trigger words for the active LoRAs that didn't make it into the text.
    # We surface this so the UI can flag "you have LoRA X enabled but didn't
    # reference its trigger" — no auto-injection.
    triggers = _resolve_active_lora_triggers(config_dir, active_loras or [])
    missing_triggers = sorted(t for t in triggers if t.lower() not in compiled.lower())

    return {
        "compiled": compiled,
        "expanded_markers": expanded_markers,
        "unknown_markers": sorted(set(unknown_markers)),
        "missing_lora_triggers": missing_triggers,
        "style_sentence": style_sentence,
    }


class ResolveRequest(BaseModel):
    text: str
    model: Optional[str] = None
    active_loras: Optional[List[str]] = None
    apply_mood: Optional[bool] = True
    mode: Optional[str] = None      # image | video — picks which storyboard mood is appended
    framing: Optional[str] = None   # close | medium | wide, or a measured shot size


# ----------------------------------------------------------------------------
# Segment helpers — /api/prompt/resolve returns the resolved string as a list
# of labeled chunks ({text, kind, marker}) so the UI can highlight which spans
# came from a `#marker` expansion vs. the author's literal text. joining the
# segment texts always reproduces `resolved` exactly.
# ----------------------------------------------------------------------------
def _join_segments(segments: List[dict]) -> str:
    return "".join(s["text"] for s in segments)


def _strip_segment_edges(segments: List[dict]) -> List[dict]:
    """Mirror str.strip() over a segment list: trim outer whitespace, dropping
    segments that empty out, so the joined text and its labels stay aligned."""
    while segments:
        lstripped = segments[0]["text"].lstrip()
        if lstripped:
            segments[0] = {**segments[0], "text": lstripped}
            break
        segments.pop(0)
    while segments:
        rstripped = segments[-1]["text"].rstrip()
        if rstripped:
            segments[-1] = {**segments[-1], "text": rstripped}
            break
        segments.pop()
    return segments


def _truncate_segments(segments: List[dict], length: int) -> List[dict]:
    """Keep only the first `length` characters of the joined segment text."""
    out: List[dict] = []
    total = 0
    for s in segments:
        t = s["text"]
        if total + len(t) <= length:
            out.append(s)
            total += len(t)
        else:
            keep = length - total
            if keep > 0:
                out.append({**s, "text": t[:keep]})
            break
    return out


def _merge_segments(segments: List[dict]) -> List[dict]:
    """Coalesce adjacent segments sharing a kind + marker + injection path
    (and drop empties). Path is part of the key so the same marker appearing at
    two different nesting depths stays as distinct runs."""
    merged: List[dict] = []
    for s in segments:
        if not s["text"]:
            continue
        if (merged
                and merged[-1]["kind"] == s["kind"]
                and merged[-1]["marker"] == s["marker"]
                and merged[-1].get("path") == s.get("path")):
            merged[-1] = {**merged[-1], "text": merged[-1]["text"] + s["text"]}
        else:
            merged.append(dict(s))
    return merged


def _resolve_prompt(
    text: str,
    config_dir: Path,
    model: Optional[str],
    active_loras: Optional[List[str]],
    apply_mood: bool = True,
    framing: Optional[str] = None,
    mode: Optional[str] = None,
) -> dict:
    """Expand `#markers` and (optionally) append the storyboard's mood sentence.

    `mode` ("image" | "video", default image) picks which mood: the storyboard
    keeps a separate one for stills and for video.

    Called server-side just before generation. The result is what's actually
    sent to the model. Returns the resolved text plus enough provenance for
    metadata capture.

    `framing` picks, for every marker that has framing variants, the wording
    written for that framing. A `:framing` suffix on a marker (`#al:wide`)
    overrides it for that marker and whatever it pulls in.
    """
    family = _model_family(model)
    marker_to_expansion, marker_to_variants, marker_to_category = _vocabulary(config_dir, family)
    framing = _normalize_framing(framing)

    expanded_markers: List[str] = []
    # Categories of the markers the author wrote, not of the ones their tags
    # pull in: a prop named inside a setting tag is part of the set.
    top_categories: List[Optional[str]] = []
    unknown_markers: List[str] = []
    variants_used: List[str] = []   # "#marker:variant" for each variant picked
    expanding: set = set()   # markers on the current expansion stack (cycle guard)

    def _segment(src: str, path: List[str], framing: str = framing) -> List[dict]:
        # Walk `src`, expanding #markers into labeled segments. `path` is the
        # chain of markers whose expansions produced this text — empty at the
        # top level, so author text stays "literal" and everything a marker
        # pulled in becomes "expanded". Each chunk carries its immediate
        # `marker`, its nesting `depth`, and the full `path` (outermost →
        # innermost) so the UI can show which tag injected into which. Recurses
        # so markers *inside* an expansion resolve too (#sarah -> "... #redcoat"
        # -> "..."), deepening the path one level per hop.
        origin = path[-1] if path else None
        kind = "expanded" if origin else "literal"
        depth = len(path)

        def _chunk(t: str) -> dict:
            return {"text": t, "kind": kind, "marker": origin,
                    "depth": depth, "path": list(path)}

        out: List[dict] = []
        pos = 0
        for m in _MARKER_SCAN_RE.finditer(src):
            if m.start() > pos:
                out.append(_chunk(src[pos:m.start()]))
            marker = "#" + m.group(1)
            # A `:word` that names no framing is the author's own text
            # ("#sarah:she turns"), so the marker ends before the colon.
            asked = _normalize_framing(m.group(2))
            end = m.end() if asked else m.end(1)
            raw = src[m.start():end]
            if marker not in marker_to_expansion:
                unknown_markers.append(marker)
                out.append(_chunk(raw))
            elif marker in expanding:
                # Self-referential expansion (#a -> "#b", #b -> "#a"). Leave the
                # marker raw rather than recurse forever.
                out.append(_chunk(raw))
            else:
                expanded_markers.append(marker)
                if not path:
                    top_categories.append(marker_to_category.get(marker))
                wanted = asked or framing
                variant, used = _pick_variant(marker_to_variants.get(marker), wanted)
                # The variant shows in the path, so the preview says which
                # wording a span came from.
                label = f"{marker}:{used}" if used else marker
                if used:
                    variants_used.append(label)
                expanding.add(marker)
                out.extend(_segment(
                    marker_to_expansion[marker] if variant is None else variant,
                    path + [label], wanted))
                expanding.discard(marker)
            pos = end
        if pos < len(src):
            out.append(_chunk(src[pos:]))
        return out

    segments = _strip_segment_edges(_segment(text or "", []))  # mirror .strip()

    mode = _normalize_mood_mode(mode)
    _, moods = _storyboard_context()
    mood = moods.get(mode, "")
    mood_applied = ""
    if apply_mood and mood:
        body = _join_segments(segments)
        # Self-heal: strip any previously auto-appended "Mood: …" tail(s) before
        # re-appending. Resolved prompts get round-tripped back into editable
        # fields (restore-from-history, send-to-storyboard, Blender), and the
        # guard below only matches the *current* mood — so an older/different
        # mood line would otherwise stack "Mood:" over and over each regen.
        stripped = _strip_trailing_mood_blocks(body)
        if stripped != body:
            # The stripped result is always a prefix of `body`, so truncating to
            # its length keeps segment text and labels in lockstep.
            segments = _truncate_segments(segments, len(stripped))
            body = _join_segments(segments)
        # Only append if the mood isn't already present verbatim — author may
        # have written it explicitly in the prompt and we shouldn't double up.
        if mood.lower() not in body.lower():
            if body and not _SENTENCE_END_RE.search(body):
                segments.append({"text": ".", "kind": "literal", "marker": None, "depth": 0, "path": []})
                body = body + "."
            sep = "\n\n" if body else ""
            segments.append({"text": f"{sep}{_MOOD_LABEL}: ", "kind": "mood", "marker": None, "depth": 0, "path": []})
            # Resolve `#markers` inside the mood too — a subject/tag referenced in
            # the mood should expand just like one in the prompt. Literal mood
            # prose is tagged "mood"; markers it pulls in keep the "expanded"
            # highlight. (rstrip('.') mirrors the old single-period tail.)
            mood_segs = _segment(mood.rstrip('.'), [])
            for s in mood_segs:
                if s["kind"] == "literal":
                    s["kind"] = "mood"
            segments.extend(mood_segs)
            segments.append({"text": ".", "kind": "mood", "marker": None, "depth": 0, "path": []})
            mood_applied = mood

    resolved = _join_segments(segments)
    return {
        "resolved": resolved,
        "segments": _merge_segments(segments),
        "slot_warnings": ps.slot_warnings(
            top_categories, resolved, ps.token_budget(_model_pipeline(config_dir, model))),
        "expanded_markers": expanded_markers,
        "unknown_markers": sorted(set(unknown_markers)),
        "mood_applied": mood_applied,
        "mood_mode": mode,
        "framing": framing,
        "variants_used": variants_used,
    }


class ExpandRequest(BaseModel):
    text: str
    model: Optional[str] = None
    active_loras: Optional[List[str]] = None
    style_chips: Optional[List[str]] = None
    mode: Optional[str] = "image"   # "image" | "video"
    intent: Optional[str] = None    # optional free-text steer; appended to the user message


def _vocabulary_list(config_dir: Path, model_family: Optional[str], char_budget: int = 4000) -> str:
    """Render a compact vocabulary list for the LLM to consume verbatim.

    Format: [source:category] name: "expansion"
    Truncated to keep the system message bounded — most prompts won't need
    more than a few dozen entries.
    """
    lines: List[str] = []
    total = 0

    def _add(prefix: str, name: str, expansion: str) -> bool:
        nonlocal total
        line = f'{prefix} {name}: "{expansion}"'
        if total + len(line) + 1 > char_budget:
            return False
        lines.append(line)
        total += len(line) + 1
        return True

    for t in _tag_tokens():
        cat = "/".join(filter(None, (t.get("category"), t.get("subcategory")))) or "tag"
        if not _add(f"[tag:{cat}]", t["name"], t["expansion"]):
            break

    for t in _lora_tokens(config_dir, model_family):
        if not _add("[lora]", t["name"], t["expansion"]):
            break

    return "\n".join(lines)


def _build_expand_messages(
    text: str,
    config_dir: Path,
    mode: str,
    model: Optional[str],
    active_loras: Optional[List[str]],
    style_chips: Optional[List[str]],
    intent: Optional[str],
) -> List[dict]:
    """Compose the chat messages for /api/prompt/expand."""
    mode_norm = (mode or "image").lower()
    mode_rule = EXPAND_MODE_RULE_VIDEO if mode_norm == "video" else EXPAND_MODE_RULE_IMAGE
    system = EXPAND_SYSTEM_BASE.format(mode_rule=mode_rule)

    vocab = _vocabulary_list(config_dir, _model_family(model))
    if vocab:
        system = f"{system}\n\nVocabulary:\n{vocab}"

    # Pre-resolve the draft so the LLM sees the author's intent in concrete
    # form. Two passes: Compile drains style chips into a "Style:" sentence,
    # then Resolve expands `#markers` against the live vocabulary (globals +
    # tags + LoRA triggers). Mood is *not* applied here — it's appended at
    # generation time, and the LLM shouldn't try to refine it.
    pre = _compile_prompt(
        text=text,
        config_dir=config_dir,
        model=model,
        active_loras=active_loras,
        style_chips=style_chips,
    )
    resolved = _resolve_prompt(
        text=pre["compiled"],
        config_dir=config_dir,
        model=model,
        active_loras=active_loras,
        apply_mood=False,
    )
    draft = resolved["resolved"]
    gaps = [w["message"] for w in resolved.get("slot_warnings") or []]
    # Words per token is about 0.75 on English prose; 0.6 leaves room for the
    # mood appended at generation and keeps the lighting well inside.
    budget = ps.token_budget(_model_pipeline(config_dir, model))
    max_words = int(budget[0] * 0.6) if budget else None

    triggers = sorted(_resolve_active_lora_triggers(config_dir, active_loras or []))

    user_parts = []
    if intent and intent.strip():
        user_parts.append(f"Intent: {intent.strip()}")
    user_parts.append("Draft:\n" + (draft or "(empty)"))
    if gaps:
        user_parts.append("Gaps to fix: " + " ".join(gaps))
    if max_words:
        user_parts.append(f"Length: keep the positive prompt under {max_words} words "
                          f"({budget[1]} handles about {budget[0]} tokens well).")
    if triggers:
        user_parts.append("Active LoRA triggers: " + ", ".join(triggers))
    user_parts.append(f"Mode: {mode_norm}")
    user_parts.append("/no_think")

    return [
        {"role": "system", "content": system},
        {"role": "user", "content": "\n\n".join(user_parts)},
    ]


def _parse_expand_response(content: str) -> dict:
    """Extract JSON {positive, negative?, notes?} from the LLM raw output."""
    raw = (content or "").strip()
    if "<think>" in raw:
        raw = raw.split("</think>")[-1].strip()
    # Strip a code fence if the model returned one despite instructions.
    fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$", raw, re.DOTALL)
    if fence:
        raw = fence.group(1).strip()
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        # Try to locate the first JSON object in the response.
        start = raw.find("{")
        end = raw.rfind("}")
        if start >= 0 and end > start:
            try:
                data = json.loads(raw[start:end + 1])
            except json.JSONDecodeError:
                return {"positive": raw, "negative": "", "notes": "Model did not return valid JSON; raw text used."}
        else:
            return {"positive": raw, "negative": "", "notes": "Model did not return valid JSON; raw text used."}

    return {
        "positive": str(data.get("positive") or "").strip(),
        "negative": str(data.get("negative") or "").strip(),
        "notes": str(data.get("notes") or "").strip() or None,
    }


def setup_llm_routes(app, *, resolve_input_path: Callable[[str], Path], log, config_dir: Optional[Path] = None):
    """Register /api/llm/* and /api/prompt/* endpoints."""
    cfg_dir = config_dir or _CONFIG_DIR

    # Expand on the CPU needs no GPU, so LoRA training's lease lets it through.
    gpu_lease.exempt(lambda path: path == "/api/prompt/expand" and text_llm_on_cpu(cfg_dir))

    @app.get("/api/llm/health")
    async def llm_health():
        return _ollama_health(cfg_dir)

    @app.post("/api/llm/describe")
    async def llm_describe(request: DescribeRequest):
        try:
            image_path = resolve_input_path(request.image_path)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Invalid image path: {e}")

        if image_path is None or not image_path.exists() or not image_path.is_file():
            raise HTTPException(status_code=404, detail=f"Media not found: {request.image_path}")

        is_video = image_path.suffix.lower() in VIDEO_EXTS
        detailed = request.detailed
        if detailed:
            default_size = VIDEO_FRAME_DETAILED_MAX_SIZE if is_video else DESCRIBE_DETAILED_MAX_SIZE
        else:
            default_size = VIDEO_FRAME_MAX_SIZE if is_video else DESCRIBE_MAX_SIZE
        max_size = request.max_size or default_size
        timeout = VIDEO_REQUEST_TIMEOUT if is_video else REQUEST_TIMEOUT
        if detailed:
            timeout *= 2   # longer answer + bigger image
        focus = (request.focus or "").strip()
        lengths = DESCRIBE_LENGTH[detailed]
        strict = bool(focus) and request.strict
        kinds = tr.focus_kinds(focus) if strict else []
        groups = tr.excluded_groups(kinds) if strict else []

        try:
            if is_video:
                images = _sample_video_frames(image_path, VIDEO_FRAME_COUNT, max_size)
                if strict:
                    system_prompt = DESCRIBE_FOCUS_STRICT_VIDEO_SYSTEM.format(
                        focus=focus, rules=tr.strict_rules(kinds),
                        length=lengths["video_focus"])
                    user_text = (
                        f"{len(images)} stills from a short clip, ordered earliest to latest. "
                        f"Describe only: {focus}"
                    )
                elif focus:
                    system_prompt = DESCRIBE_FOCUS_VIDEO_SYSTEM.format(
                        focus=focus, length=lengths["video_focus"])
                    user_text = (
                        f"{len(images)} stills from a short clip, ordered earliest to latest. "
                        f"Describe the clip as a single continuous shot, concentrating on: {focus}"
                    )
                else:
                    system_prompt = DESCRIBE_VIDEO_SYSTEM.format(length=lengths["video"])
                    user_text = (
                        f"{len(images)} stills from a short clip, ordered earliest to latest. "
                        "Describe the clip as a single continuous shot."
                    )
            else:
                images = [_encode_image_for_describe(image_path, max_size)]
                if strict:
                    system_prompt = DESCRIBE_FOCUS_STRICT_SYSTEM.format(
                        focus=focus, rules=tr.strict_rules(kinds),
                        length=lengths["image_focus"])
                    user_text = f"Describe only: {focus}"
                elif focus:
                    system_prompt = DESCRIBE_FOCUS_SYSTEM.format(
                        focus=focus, length=lengths["image_focus"])
                    user_text = f"Describe this image, concentrating on: {focus}"
                else:
                    system_prompt = DESCRIBE_SYSTEM.format(length=lengths["image"])
                    user_text = "Describe this image."
            if detailed:
                user_text += " Be thorough and detailed."
        except HTTPException:
            raise
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Could not read media: {e}")

        payload = {
            "model": LLM_MODEL,
            "messages": [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": user_text,
                    "images": images,
                },
            ],
            "stream": False,
            "keep_alive": 0,
            "options": {"temperature": 0.3},
        }
        if detailed:
            payload["options"]["num_ctx"] = DESCRIBE_DETAILED_NUM_CTX

        try:
            content = ollama_chat(
                payload["messages"], model=payload["model"], options=payload["options"],
                keep_alive=payload["keep_alive"], timeout=timeout,
            )
        except OllamaError as e:
            raise HTTPException(status_code=e.status_code, detail=e.detail)

        if not content:
            raise HTTPException(status_code=502, detail="LLM returned empty response")

        # Strict: a small VLM doesn't always obey the exclusions, so lint the result
        # and, if anything from an excluded category slipped in, run one text-only
        # pass that strips it. Whatever survives is returned as warnings.
        cleaned_out: List[str] = []
        findings: List[dict] = []
        if strict:
            findings = tr.lint(content, groups)
            if findings:
                text = text_llm(cfg_dir)
                try:
                    revised = ollama_chat(
                        [
                            {"role": "system",
                             "content": tr.cleanup_instructions([f["group"] for f in findings])},
                            {"role": "user", "content": content},
                        ],
                        model=text.model,
                        options={"temperature": 0.0, "num_predict": CLEANUP_MAX_TOKENS,
                                 **text.options},
                        keep_alive=text.keep_alive, timeout=text.timeout, think=False,
                    ).strip().strip('"')
                except OllamaError as e:
                    log.warning("LLM", f"describe cleanup pass failed: {e.detail}")
                    revised = ""
                if revised:
                    before = {f["label"] for f in findings}
                    content = revised
                    findings = tr.lint(content, groups)
                    cleaned_out = sorted(before - {f["label"] for f in findings})

        kind = "video" if is_video else "image"
        focus_note = f" [focus: {focus}]" if focus else ""
        log.info("LLM", f"describe ({kind}): {image_path.name}{focus_note} -> {len(content)} chars")

        return {
            "description": content,
            "model": LLM_MODEL,
            "image_path": str(image_path),
            "kind": kind,
            "focus": focus or None,
            "frames_used": len(images) if is_video else None,
            "strict": strict,
            "focus_kinds": kinds,
            "excluded": [tr.GROUPS[g]["label"] for g in groups],
            "cleaned": cleaned_out,     # categories the cleanup pass removed
            "warnings": findings,       # what is still there after cleanup
        }

    # -----------------------------------------------------------------------
    # Prompt tags
    # -----------------------------------------------------------------------

    @app.get("/api/tags/categories")
    async def list_tag_categories():
        """Prime categories (shared by workspace and project tags) and, per
        category, subcategory suggestions: the file's plus any already in use
        by a workspace or project tag."""
        tree = _load_category_tree()
        subs = {c["name"]: list(c["subcategories"]) for c in tree}
        sb_tag_toks, _ = _storyboard_context()
        for t in [*_load_tags(), *sb_tag_toks]:
            cat, sub = t.get("category"), t.get("subcategory")
            if cat and sub and sub not in subs.setdefault(cat, []):
                subs[cat].append(sub)
        return {"categories": [c["name"] for c in tree], "subcategories": subs}

    @app.get("/api/tags")
    async def list_tags():
        tags = _load_tags()
        tags.sort(key=lambda t: (
            (t.get("category") or "~"), (t.get("subcategory") or ""), t.get("name", ""),
        ))
        return {"tags": tags}

    @app.post("/api/tags")
    async def create_tag(payload: TagPayload):
        name, value, category, subcategory = _validate_payload(payload)
        tags = _load_tags()
        if any(_normalize_name(t.get("name", "")) == name for t in tags):
            raise HTTPException(status_code=409, detail=f"Tag '{name}' already exists")
        now = datetime.now().isoformat()
        entry = {
            "id": uuid.uuid4().hex,
            "name": name,
            "value": value,
            "category": category,
            "subcategory": subcategory,
            "created": now,
            "updated": now,
        }
        tags.append(entry)
        _save_tags(tags)
        log.info("LLM", f"tag created: {name}")
        return entry

    @app.put("/api/tags/{tag_id}")
    async def update_tag(tag_id: str, payload: TagPayload):
        name, value, category, subcategory = _validate_payload(payload)
        tags = _load_tags()
        idx = next((i for i, t in enumerate(tags) if t.get("id") == tag_id), -1)
        if idx < 0:
            raise HTTPException(status_code=404, detail="Tag not found")
        if any(
            i != idx and _normalize_name(t.get("name", "")) == name
            for i, t in enumerate(tags)
        ):
            raise HTTPException(status_code=409, detail=f"Tag '{name}' already exists")
        new = {"name": name, "value": value, "category": category, "subcategory": subcategory}
        if not th.same_content(tags[idx], new):
            history = _load_tag_history()
            if th.record(history, tags[idx], "edit"):
                _save_tag_history(history)
        tags[idx].update({**new, "updated": datetime.now().isoformat()})
        _save_tags(tags)
        return tags[idx]

    @app.delete("/api/tags/{tag_id}")
    async def delete_tag(tag_id: str):
        tags = _load_tags()
        gone = next((t for t in tags if t.get("id") == tag_id), None)
        if gone is None:
            raise HTTPException(status_code=404, detail="Tag not found")
        history = _load_tag_history()
        th.record(history, gone, "delete")
        _save_tag_history(history)
        _save_tags([t for t in tags if t.get("id") != tag_id])
        return {"success": True}

    @app.post("/api/tags/recategorize")
    async def recategorize_tags(payload: TagRecategorizePayload):
        """Set category + subcategory on many tags at once. Each changed tag's
        previous version goes into its history, same as a single edit."""
        category, subcategory = _clean_category(payload.category, payload.subcategory)
        wanted = set(payload.ids)
        tags = _load_tags()
        history = _load_tag_history()
        now = datetime.now().isoformat()
        changed = 0
        for t in tags:
            if t.get("id") not in wanted:
                continue
            new = {**t, "category": category, "subcategory": subcategory}
            if th.same_content(t, new):
                continue
            th.record(history, t, "edit")
            t.update({"category": category, "subcategory": subcategory, "updated": now})
            changed += 1
        if changed:
            _save_tag_history(history)
            _save_tags(tags)
        return {"changed": changed}

    @app.get("/api/tags/deleted")
    async def list_deleted_tags():
        """Deleted (or moved-to-project) tags still restorable from history."""
        live = [t.get("id") for t in _load_tags()]
        return {"tags": th.deleted(_load_tag_history(), live)}

    @app.get("/api/tags/{tag_id}/history")
    async def get_tag_history(tag_id: str):
        """Superseded versions of a tag, newest first."""
        return {"versions": th.versions(_load_tag_history(), tag_id)}

    @app.post("/api/tags/{tag_id}/history/{vid}/restore")
    async def restore_tag_version(tag_id: str, vid: str):
        """Restore a version. A live tag is updated in place, its current
        content going into history so the restore can be undone; a deleted
        tag is recreated under its old id."""
        history = _load_tag_history()
        version = th.find_version(history, tag_id, vid)
        if version is None:
            raise HTTPException(status_code=404, detail="Version not found")
        name, value, category, subcategory = _validate_payload(TagPayload(
            name=version.get("name") or "",
            value=version.get("value") or "",
            category=version.get("category"),
            subcategory=version.get("subcategory"),
        ))
        tags = _load_tags()
        if any(
            t.get("id") != tag_id and _normalize_name(t.get("name", "")) == name
            for t in tags
        ):
            raise HTTPException(status_code=409, detail=f"Another tag is already named '{name}'")
        now = datetime.now().isoformat()
        idx = next((i for i, t in enumerate(tags) if t.get("id") == tag_id), -1)
        if idx >= 0:
            th.record(history, tags[idx], "restore")
            tags[idx].update({
                "name": name, "value": value, "category": category,
                "subcategory": subcategory, "updated": now,
            })
            entry = tags[idx]
        else:
            entry = {
                "id": tag_id, "name": name, "value": value, "category": category,
                "subcategory": subcategory, "created": now, "updated": now,
            }
            tags.append(entry)
        _save_tag_history(history)
        _save_tags(tags)
        log.info("LLM", f"tag restored: {name}")
        return entry

    @app.post("/api/tags/push-to-storyboard")
    async def push_tags_to_storyboard(payload: TagPushPayload):
        """Copy (or move) workspace tags into the active project's storyboard.

        Collisions with an existing project marker come back as `conflicts`
        and are left alone unless `overwrite` is set. On a move, only tags
        that actually landed in the project leave the workspace, and each is
        recorded in history as `moved` so it can be restored.
        """
        # Lazy for the same reason as _storyboard_context.
        import storyboard_manager as sm
        from project_endpoints import get_project_folder
        folder = get_project_folder()
        if not folder:
            raise HTTPException(status_code=400, detail="No project folder set")

        tags = _load_tags()
        wanted = set(payload.ids)
        selected = [t for t in tags if t.get("id") in wanted]
        if not selected:
            raise HTTPException(status_code=404, detail="No matching tags")

        history = _load_tag_history()
        manifest = sm.ensure_manifest(folder)
        try:
            result = sm.import_tags(manifest, selected, payload.overwrite, history)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        sm.save_manifest(folder, manifest)

        moved: List[str] = []
        if payload.move:
            landed = {r["id"] for k in ("added", "replaced", "unchanged") for r in result[k]}
            for t in selected:
                if t.get("id") in landed:
                    th.record(history, t, "moved")
                    moved.append(t["id"])
            if moved:
                _save_tag_history(history)
                _save_tags([t for t in tags if t.get("id") not in set(moved)])
        log.info(
            "LLM",
            f"tags pushed to storyboard: {len(result['added'])} added, "
            f"{len(result['replaced'])} replaced, {len(result['conflicts'])} conflicts, "
            f"{len(moved)} moved",
        )
        return {**result, "moved": moved}

    @app.post("/api/tags/pull-from-storyboard")
    async def pull_tags_from_storyboard(payload: TagPushPayload):
        """Copy (or move) project tags back into the workspace library.

        The mirror of push-to-storyboard: a marker the library already uses is
        `unchanged` if the values match, replaced when `overwrite` is set, and
        otherwise a conflict. Project tags aren't held to library rules (value
        cap, prime categories), so any that fail them come back as `rejected`
        with the reason. On a move, only tags that landed leave the project,
        recorded in its history as `moved`.
        """
        import storyboard_manager as sm
        from project_endpoints import get_project_folder
        folder = get_project_folder()
        if not folder:
            raise HTTPException(status_code=400, detail="No project folder set")

        manifest = sm.ensure_manifest(folder)
        wanted = set(payload.ids)
        selected = [t for t in manifest["globals"].get("tags") or [] if t.get("id") in wanted]
        if not selected:
            raise HTTPException(status_code=404, detail="No matching tags")

        tags = _load_tags()
        history = _load_tag_history()
        sb_history = manifest.get("tag_history") or {}
        out: dict = {"added": [], "replaced": [], "unchanged": [], "conflicts": [], "rejected": []}
        now = datetime.now().isoformat()
        for src in selected:
            row = {"id": src.get("id"), "name": src.get("name"), "marker": src.get("marker")}
            try:
                name, value, category, subcategory = _validate_payload(TagPayload(
                    name=src.get("name") or "",
                    value=src.get("value") or "",
                    category=src.get("category"),
                    subcategory=src.get("subcategory"),
                ))
            except HTTPException as e:
                out["rejected"].append({**row, "reason": e.detail})
                continue
            marker = _name_to_marker(name)
            row["marker"] = marker
            existing = next((t for t in tags if _name_to_marker(t.get("name", "")) == marker), None)
            if existing is not None:
                if (existing.get("value") or "").strip() == value:
                    out["unchanged"].append(row)
                elif not payload.overwrite:
                    out["conflicts"].append(row)
                elif any(
                    t is not existing and _normalize_name(t.get("name", "")) == name for t in tags
                ):
                    out["rejected"].append({**row, "reason": f"Another library tag is named '{name}'"})
                else:
                    th.record(history, existing, "replaced")
                    existing.update({
                        "name": name, "value": value, "category": category,
                        "subcategory": subcategory, "updated": now,
                    })
                    out["replaced"].append(row)
                continue
            src_id = src.get("id")
            tag_id = src_id if src_id and not any(t.get("id") == src_id for t in tags) else uuid.uuid4().hex
            tags.append({
                "id": tag_id, "name": name, "value": value, "category": category,
                "subcategory": subcategory, "created": src.get("created") or now, "updated": now,
            })
            if src_id in sb_history:
                th.merge(history, tag_id, sb_history[src_id])
            out["added"].append(row)

        if out["added"] or out["replaced"]:
            _save_tag_history(history)
            _save_tags(tags)

        moved: List[str] = []
        if payload.move:
            landed = {r["id"] for k in ("added", "replaced", "unchanged") for r in out[k]}
            moved = sm.take_tags(manifest, list(landed))
            if moved:
                sm.save_manifest(folder, manifest)
        log.info(
            "LLM",
            f"tags pulled from storyboard: {len(out['added'])} added, "
            f"{len(out['replaced'])} replaced, {len(out['conflicts'])} conflicts, "
            f"{len(out['rejected'])} rejected, {len(moved)} moved",
        )
        return {**out, "moved": moved}

    # -----------------------------------------------------------------------
    # Unified prompt tokens — tags + LoRA triggers + caption phrases
    # -----------------------------------------------------------------------

    @app.get("/api/prompt/tokens")
    async def list_prompt_tokens(
        model: Optional[str] = Query(None, description="Model id, e.g. qwen_image; used to filter LoRA tokens by family"),
        active_loras: Optional[str] = Query(None, description="Comma-separated LoRA keys/names/triggers currently enabled"),
    ):
        family = _model_family(model)
        active_list = [s for s in (active_loras or "").split(",") if s.strip()]
        # Union the storyboard's project-wide LoRA picks. Preserves caller
        # order first, then appends any storyboard additions.
        sb_loras = _storyboard_active_loras()
        seen = {s for s in active_list}
        for s in sb_loras:
            if s and s not in seen:
                active_list.append(s)
                seen.add(s)
        active_triggers = _resolve_active_lora_triggers(cfg_dir, active_list)

        # Project tags shadow workspace tags on marker collision; emit them
        # first so the autocomplete surfaces the project version.
        sb_tag_toks, moods = _storyboard_context()

        tokens: List[dict] = []
        seen_markers = {t.get("marker") for t in sb_tag_toks if t.get("marker")}
        tokens.extend(sb_tag_toks)
        tokens.extend(t for t in _tag_tokens() if t.get("marker") not in seen_markers)

        lora_toks = _lora_tokens(cfg_dir, family)
        # Mark which LoRA tokens correspond to currently-active LoRAs so the
        # UI can highlight or auto-include them.
        for t in lora_toks:
            t["active"] = t.get("name") in active_triggers
        tokens.extend(lora_toks)

        tokens.extend(_caption_tokens(active_triggers))

        categories = _load_categories()
        # Surface any category the storyboard tags use (character, prop, etc.)
        # even if the workspace category list doesn't include it — otherwise
        # the slot picker would dump them all into "other".
        extra = [
            c for c in dict.fromkeys(t.get("category") for t in sb_tag_toks if t.get("category"))
            if c not in categories
        ]
        if extra:
            categories = [*extra, *categories]

        return {
            "tokens": tokens,
            "categories": categories,
            "model_family": family,
            "framings": list(FRAMINGS),
            "active_lora_triggers": sorted(active_triggers),
            "image_mood": moods["image"],
            "video_mood": moods["video"],
        }

    @app.post("/api/prompt/compile")
    async def compile_prompt(req: CompileRequest):
        return _compile_prompt(
            text=req.text,
            config_dir=cfg_dir,
            model=req.model,
            active_loras=req.active_loras,
            style_chips=req.style_chips,
            style_label=req.style_label or "Style",
        )

    @app.post("/api/prompt/resolve")
    async def resolve_prompt(req: ResolveRequest):
        """Resolve `#markers` and append the storyboard image/video mood. Called by the
        generation pipeline (server-side) and exposed as an endpoint so the
        frontend can preview the final string before submit."""
        return _resolve_prompt(
            text=req.text,
            config_dir=cfg_dir,
            model=req.model,
            active_loras=req.active_loras,
            apply_mood=bool(req.apply_mood) if req.apply_mood is not None else True,
            framing=req.framing,
            mode=req.mode,
        )

    @app.post("/api/prompt/expand")
    async def expand_prompt(req: ExpandRequest):
        if not (req.text or "").strip() and not (req.style_chips or []) and not (req.intent or "").strip():
            raise HTTPException(status_code=400, detail="Nothing to expand — provide text, style chips, or intent.")

        messages = _build_expand_messages(
            text=req.text,
            config_dir=cfg_dir,
            mode=req.mode or "image",
            model=req.model,
            active_loras=req.active_loras,
            style_chips=req.style_chips,
            intent=req.intent,
        )

        text = text_llm(cfg_dir)
        try:
            content = ollama_chat(
                messages, model=text.model,
                options={"temperature": 0.7, "num_predict": EXPAND_MAX_TOKENS, **text.options},
                keep_alive=text.keep_alive, timeout=text.timeout, think=False,
            )
        except OllamaError as e:
            raise HTTPException(status_code=e.status_code, detail=e.detail)

        parsed = _parse_expand_response(content)
        if not parsed["positive"]:
            raise HTTPException(status_code=502, detail="LLM returned empty positive prompt")

        log.info("LLM", f"expand ({req.mode}, {text.model} on {text.device}): "
                        f"-> {len(parsed['positive'])} chars positive")

        return {
            **parsed,
            "model": text.model,
            "mode": req.mode or "image",
        }
