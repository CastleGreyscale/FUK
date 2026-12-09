"""
FukProps — the in-Blender working copy of a shot's image settings.

The shot JSON on disk (served by FUK) stays the source of truth; these props are
synced from it on Load and merged back on Save (see shot.py). Blender-specific
fields (control source, openpose layer) are persisted into the shot JSON under
`tabs.image.blender_*` keys so they travel with the shot.
"""

from __future__ import annotations

import bpy

# Populated by the Connect/Refresh operator: list of {"name","path","modifiedAt"}.
SHOT_CACHE: list[dict] = []

# Populated by the Refresh Tags operator: prompt tokens from /api/prompt/tokens.
# Each: {"marker": "#hero", "name": "...", "expansion": "...", "category": "..."}.
TOKEN_CACHE: list[dict] = []

# Blender does not keep its own reference to the strings a dynamic enum callback
# returns, so we must hold them here — otherwise they can be garbage collected and
# the dropdown renders corrupted labels. Matters more now that the shot list is
# re-listed on demand (Refresh) rather than only once at Connect.
_SHOT_ENUM_ITEMS: list[tuple] = []


def shot_enum_items(self, context):
    """EnumProperty items from the cached shot list (filenames)."""
    items = []
    for entry in SHOT_CACHE:
        name = entry.get("name", "")
        if name:
            items.append((name, name, entry.get("modifiedAt", "")))
    if not items:
        items = [("", "<no shots — Connect first>", "")]
    _SHOT_ENUM_ITEMS[:] = items
    return _SHOT_ENUM_ITEMS


def _on_shot_change(self, context):
    """Mirror the picked shot into a plain string that survives file save/load.

    The shot dropdown is a dynamic enum whose value can't persist while the shot
    cache is empty (right after a file loads), so we stash the name here and restore
    it on (auto)connect.
    """
    if self.shot_file:
        self.last_shot = self.shot_file


def token_enum_items(self, context):
    """EnumProperty items (searchable) for the #marker tag inserter."""
    items = []
    seen = set()
    for tok in TOKEN_CACHE:
        marker = tok.get("marker", "")
        if not marker or marker in seen:
            continue
        seen.add(marker)
        name = tok.get("name") or marker
        category = tok.get("category") or tok.get("source") or ""
        label = f"{marker}  ({name})" if name != marker else marker
        desc = (tok.get("expansion") or "")[:120]
        if category:
            desc = f"[{category}] {desc}"
        items.append((marker, label, desc))
    if not items:
        items = [("", "<no tags — Refresh Tags>", "")]
    return items


# Generation models the Blender flow can drive. control_union variants are the
# ControlNet-style structural-control path (FUK routes control_image -> context_image).
MODEL_ITEMS = [
    ("qwen_image_control_union_2512", "Control Union 2512", "ControlNet-style structural control (2512 base)"),
    ("qwen_image_control_union", "Control Union", "ControlNet-style structural control"),
]

CONTROL_SOURCE_ITEMS = [
    ("depth", "Depth", "Blender Z-pass, normalized (native, exact)"),
    ("normals", "Normals", "Blender normal pass, remapped (native; experimental encoding)"),
    ("openpose", "OpenPose", "From a rig view layer (native) or FUK estimate (fallback)"),
    ("canny", "Canny",
     "From a canny view layer (native) or derived by FUK from the beauty (fallback)"),
    ("depth_openpose", "Depth + OpenPose",
     "Rig-layer skeleton keyed over the Z-pass depth, as one control map (native)"),
    ("depth_canny", "Depth + Canny",
     "Canny-layer line work keyed over the Z-pass depth, as one control map (native)"),
    ("canny_openpose", "Canny + OpenPose",
     "Rig-layer skeleton keyed over the canny-layer line work, as one control map (native)"),
    ("depth_canny_openpose", "Depth + Canny + OpenPose",
     "All three in one control map: depth, then the canny lines, then the skeleton on top (native)"),
]

CONTROL_MODELS = {m[0] for m in MODEL_ITEMS}
CONTROL_SOURCES = {c[0] for c in CONTROL_SOURCE_ITEMS}

# FUK seeds are uint32 (the web UI rolls them with crypto.getRandomValues on a
# Uint32Array). Blender's IntProperty is a C int — assigning anything above
# 0x7fffffff raises ValueError, and a max above it won't even register. So seeds
# live in StringProperty and are parsed on the way in and out; storing them as ints
# silently dropped over half of all seeds FUK produces.
SEED_MAX = 2**32 - 1
_SEED_DIGITS = len(str(SEED_MAX))


def parse_seed(value):
    """Coerce a seed from the shot JSON or a props field to a uint32, or None."""
    if value is None:
        return None
    try:
        n = int(str(value).strip())
    except (TypeError, ValueError):
        return None
    return max(0, min(SEED_MAX, n))


def seed_text(value) -> str:
    """Format a seed for a props field ('' when there is no seed)."""
    n = parse_seed(value)
    return "" if n is None else str(n)


SEED_MODE_ITEMS = [
    ("random", "Random", "New random seed each run"),
    ("fixed", "Fixed", "Reuse the seed below"),
    ("increment", "Increment", "Seed +1 after each run"),
]

# (mode, seed, last_used) prop names per tab, so shot.py and ops.py can drive the
# image and video seed state through one code path instead of two near-copies.
IMAGE_SEED_FIELDS = ("seed_mode", "seed", "last_used_seed")
VIDEO_SEED_FIELDS = ("video_seed_mode", "video_seed", "video_last_used_seed")
_SEED_TEXT_FIELDS = IMAGE_SEED_FIELDS[1:] + VIDEO_SEED_FIELDS[1:]

# Video models the Blender control path can drive: each takes a motion signal
# rendered from the scene. The key is the FUK task and the shot's modelSettings
# key. `grid` is the model's frame grid (frames = factor*n + remainder, at least
# `min_frames`): the control sequence is trimmed onto it so what is sent is what
# runs, rather than the runner rounding up and padding the control. steps/cfg
# are the defaults used when the shot has no slot for the model yet.
VIDEO_MODELS = {
    "wan_vace_a14b": dict(
        label="Wan VACE", grid=(4, 1), min_frames=5, steps=20, cfg=5.0, fps=24,
        help="Any native control pass, with the last still as the reference"),
    "wan_animate_a14b": dict(
        label="Wan Animate", grid=(4, 1), min_frames=5, steps=20, cfg=1.0, fps=24,
        help="Pose from the OpenPose rig; the face clip is cropped from the last still"),
    "minimax_h3_control": dict(
        label="MiniMax-H3 Control", grid=(17, 5), min_frames=22, steps=50, cfg=1.0, fps=24,
        help="Any native control pass, with the last still as the first frame; makes audio"),
    "ltx2": dict(
        label="LTX-2.5", grid=(8, 1), min_frames=9, steps=30, cfg=3.0, fps=24,
        help="An IC-LoRA steers it: Union (the control pass) or Layout (a viewport "
             "playblast); the still is the first frame; makes audio"),
}

# LTX-2.5's in-context LoRAs, by what drives them. The value is the registry
# name in defaults_loras.json (ltx2/<name>), sent in the request's `loras`.
LTX_IC_LORAS = {
    "union": "ltx2/IC_Union_Control",
    "layout": "ltx2/IC_Layout_To_Render",
}
LTX_IC_ITEMS = [
    ("union", "Union Control",
     "Pose / depth / canny: the Control pass, rendered over the range"),
    ("layout", "Layout-To-Render",
     "A plain viewport playblast of the scene, rendered in the look of the still"),
]
VIDEO_MODEL_ITEMS = [(k, v["label"], v["help"]) for k, v in VIDEO_MODELS.items()]
VIDEO_TASK = "wan_vace_a14b"   # the default, and the task old shots/blends used


def _video_task_changed(self, context):
    """Switching model swaps in that model's steps/CFG: from the shot's slot
    for it if the loaded shot has one, else the model's defaults. The prompt and
    seed stay as typed."""
    from . import shot as shot_mod
    shot_mod.apply_video_model_settings(self)


def _sanitize_seed(self, context):
    """Hold every seed field to digits inside the uint32 range as it is typed."""
    for field in _SEED_TEXT_FIELDS:
        raw = getattr(self, field)
        digits = "".join(c for c in raw if c.isdigit())[:_SEED_DIGITS]
        if digits:
            digits = str(min(int(digits), SEED_MAX))
        if raw != digits:
            setattr(self, field, digits)


# Artifacts FUK parks in the camera's background slots (mirrors viewer._FUK_ARTIFACTS).
_OVERLAY_FILES = {"result.png", "preview.png", "result.mp4"}


def _update_bg_alpha(self, context):
    """Live-apply the opacity slider to the current camera-background overlay,
    so it can be adjusted after a render without re-running anything."""
    cam = context.scene.camera
    if cam is None or getattr(cam, "type", None) != "CAMERA":
        return
    for bg in cam.data.background_images:
        # Covers the still, the live-diffusion preview and the video clip alike.
        for datablock in (bg.image, bg.clip):
            if datablock and bpy.path.basename(datablock.filepath) in _OVERLAY_FILES:
                bg.alpha = self.bg_alpha


class FukProps(bpy.types.PropertyGroup):
    # Which half of the addon the sidebar shows. Image and video carry independent
    # prompts and seeds, so showing both stacks at once made the N-panel unusable.
    mode: bpy.props.EnumProperty(
        name="Mode",
        items=[("image", "Image", "Still image generation"),
               ("video", "Video", "Control-driven video generation")],
        default="image",
    )

    # --- connection / shot binding (runtime, not saved to shot) ---
    project_folder: bpy.props.StringProperty(
        name="Project Folder",
        description="FUK project folder (the one containing your shot .json files)",
        subtype="DIR_PATH",
        default="",
    )
    shot_file: bpy.props.EnumProperty(
        name="Shot",
        description="Shot .json to drive (source of truth)",
        items=shot_enum_items,
        update=_on_shot_change,
    )
    # Persisted copy of the selected shot filename, restored on (auto)connect.
    last_shot: bpy.props.StringProperty(default="")

    # --- mirrored shot.tabs.image fields ---
    prompt: bpy.props.StringProperty(name="Prompt", default="")
    negative_prompt: bpy.props.StringProperty(name="Negative", default="")
    model: bpy.props.EnumProperty(name="Model", items=MODEL_ITEMS, default="qwen_image_control_union_2512")
    steps: bpy.props.IntProperty(name="Steps", default=20, min=1, max=200)
    guidance_scale: bpy.props.FloatProperty(name="Guidance", default=2.5, min=0.0, max=30.0)
    seed_mode: bpy.props.EnumProperty(
        name="Seed Mode", items=SEED_MODE_ITEMS, default="random")
    # Text, not int — see SEED_MAX above. Empty means "no seed set".
    seed: bpy.props.StringProperty(
        name="Seed", default="", update=_sanitize_seed,
        description=f"Seed value (0–{SEED_MAX}); blank lets FUK roll one",
    )
    output_format: bpy.props.EnumProperty(
        name="Output",
        items=[("png", "PNG", ""), ("exr", "EXR", ""), ("both", "Both", "")],
        default="png",
    )

    # --- control wiring (Blender-specific; saved as tabs.image.blender_*) ---
    control_source: bpy.props.EnumProperty(
        name="Control", items=CONTROL_SOURCE_ITEMS, default="depth",
        description="Which structural control map drives the generation",
    )
    openpose_view_layer: bpy.props.StringProperty(
        name="OpenPose Layer",
        description="View layer that renders your OpenPose rig skeleton (leave blank to use FUK estimation)",
        default="",
    )
    canny_view_layer: bpy.props.StringProperty(
        name="Canny Layer",
        description=(
            "View layer that renders your line work — light lines on black, the way "
            "a canny map looks. Rendered as it is, with no edge detection applied "
            "(leave blank on plain Canny to have FUK derive it from the beauty)"
        ),
        default="",
    )
    auto_shot: bpy.props.BoolProperty(
        name="Describe Shot",
        description=(
            "Prepend a description of the shot — its size, camera angle, which way "
            "the figure faces and where it sits — measured from the camera and the "
            "rig. The control map alone does not make the model want that shot. "
            "The measured size also picks the close, medium or wide wording of any "
            "LoRA #marker that has one"
        ),
        default=True,
    )
    preview_percentage: bpy.props.IntProperty(
        name="Preview %", default=50, min=10, max=100,
        description="Resolution percentage used for Quick Preview renders",
    )
    preview_steps: bpy.props.IntProperty(
        name="Preview Steps", default=8, min=1, max=100,
        description="Diffusion steps used for Quick Preview generations",
    )
    show_diffusion: bpy.props.BoolProperty(
        name="Diffusion Preview", default=True,
        description="Show the image forming step-by-step during generation "
                    "(decodes a few mid-diffusion frames — adds a little time)",
    )

    # --- video — mirrors tabs.video, independent of the image fields ---
    video_task: bpy.props.EnumProperty(
        name="Video Model", items=VIDEO_MODEL_ITEMS, default=VIDEO_TASK,
        update=_video_task_changed,
        description="Which FUK video model the control sequence drives",
    )
    video_prompt: bpy.props.StringProperty(name="Video Prompt", default="")
    video_negative_prompt: bpy.props.StringProperty(name="Video Negative", default="")
    video_seed_mode: bpy.props.EnumProperty(
        name="Video Seed Mode", items=SEED_MODE_ITEMS, default="random")
    video_seed: bpy.props.StringProperty(
        name="Video Seed", default="", update=_sanitize_seed,
        description=f"Seed value (0–{SEED_MAX}); blank lets FUK roll one",
    )
    video_last_used_seed: bpy.props.StringProperty(
        name="Video Last Seed", default="", update=_sanitize_seed)
    ltx_ic: bpy.props.EnumProperty(
        name="IC-LoRA", items=LTX_IC_ITEMS, default="union",
        description="Which in-context LoRA steers LTX-2.5, and so what is rendered for it",
    )
    ltx_ic_strength: bpy.props.FloatProperty(
        name="Strength", default=1.0, min=0.0, max=2.0,
        description="IC-LoRA strength (Lightricks' default is full, 1.0)",
    )
    video_two_stage: bpy.props.BoolProperty(
        name="Two-Stage", default=True,
        description="Denoise at half size, upscale the latent 2x and refine. Lightricks' "
                    "IC-LoRA examples all run this way",
    )
    video_percentage: bpy.props.IntProperty(
        name="Video %", default=50, min=10, max=100,
        description="Resolution percentage for the video render (scales the control "
                    "sequence and the output video — lower is much faster)",
    )
    video_steps: bpy.props.IntProperty(
        name="Video Steps", default=20, min=1, max=100,
        description="Diffusion steps for the video generation",
    )
    video_guidance: bpy.props.FloatProperty(
        name="Video Guidance", default=5.0, min=0.0, max=30.0,
        description="CFG scale for the video generation",
    )

    # --- live (IPR-style auto-update) ---
    live_mode: bpy.props.BoolProperty(
        name="Live", default=False,
        description="Auto-run a Quick Preview after camera/object edits settle",
    )
    live_delay: bpy.props.FloatProperty(
        name="Delay", default=0.6, min=0.1, max=5.0,
        description="Seconds of stillness after a change before auto-previewing",
    )
    live_interrupt: bpy.props.BoolProperty(
        name="Interrupt", default=True,
        description="In Live mode, cancel an in-flight preview and restart when you "
                    "make a new edit (instead of waiting for it to finish)",
    )

    # --- result display ---
    result_display: bpy.props.EnumProperty(
        name="Show Result",
        items=[
            ("viewport", "Viewport", "Overlay the result as the camera's background and switch to camera view"),
            ("window", "New Window", "Open the result in a standalone Image Editor window"),
            ("editor", "Image Editor", "Use an open Image Editor (or a new window if none)"),
        ],
        default="viewport",
    )
    bg_alpha: bpy.props.FloatProperty(
        name="Overlay Opacity", default=1.0, min=0.0, max=1.0,
        description="Opacity of the camera-background result overlay (live-adjustable after a render)",
        update=_update_bg_alpha,
    )

    # --- prompt resolution preview (read-only), one per tab ---
    resolved_preview: bpy.props.StringProperty(name="Resolved", default="")
    video_resolved_preview: bpy.props.StringProperty(name="Video Resolved", default="")

    # The actual seed FUK used last (random or fixed); shown so the panel always
    # surfaces a concrete number even in random mode. Text, like `seed`.
    last_used_seed: bpy.props.StringProperty(
        name="Last Seed", default="", update=_sanitize_seed)

    # --- runtime status (not saved) ---
    status: bpy.props.StringProperty(name="Status", default="Not connected")
    connected: bpy.props.BoolProperty(name="Connected", default=False)
    busy: bpy.props.BoolProperty(name="Busy", default=False)
    last_result: bpy.props.StringProperty(name="Last Result", default="", subtype="FILE_PATH")
    # Scene frame the last still's control was rendered at: Wan Animate crops the
    # face clip out of that still, at where the rig's face was on that frame.
    # -1 = unknown (a still from before this was recorded).
    last_result_frame: bpy.props.IntProperty(name="Last Result Frame", default=-1)
    # Whether the current result is already a FUK history entry (Full auto-saves;
    # Quick Preview does not). Drives the Save-to-History button.
    result_persisted: bpy.props.BoolProperty(name="Saved", default=False)
    # The per-shot working dir holding the latest beauty/control/result/meta.
    working_dir: bpy.props.StringProperty(name="Working Dir", default="", subtype="DIR_PATH")
