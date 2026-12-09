"""Operators: connect, load/save shot, and the render+generate round trip."""

from __future__ import annotations

import os
import json
import time
import bpy

from . import props as props_mod
from . import shot as shot_mod
from . import render as render_mod
from . import controls as controls_mod
from . import viewer as viewer_mod
from . import framing as framing_mod
from . import ui as ui_mod
from .client import FukClient, FukError
from .prefs import get_server_url


def _client(context) -> FukClient:
    return FukClient(get_server_url(context))


def _abs_folder(props) -> str:
    return bpy.path.abspath(props.project_folder) if props.project_folder else ""


def _refresh_tokens(client, props) -> int:
    """Pull prompt tokens into the cache; best-effort. Returns token count."""
    resp = client.prompt_tokens(model=props.model)
    props_mod.TOKEN_CACHE.clear()
    props_mod.TOKEN_CACHE.extend(resp.get("tokens", []))
    return len(props_mod.TOKEN_CACHE)


# Live-mode shared state.
#   count    monotonic counter the handler bumps on real edits
#   rendered count snapshot taken when the last render started
#   suspend  set by the generate operator around its OWN render/display mutations
#            (those emit geometry updates too, so we must gate them out)
# A trailing render is owed whenever count != rendered — this coalesces any number
# of edits made during a render down to a single follow-up render of the latest state.
_LIVE = {"count": 0, "rendered": 0, "last_change": 0.0, "suspend": False}

# The generation currently in flight (so Live can interrupt it). Set by the generate
# operator on submit, cleared when it finishes.
_ACTIVE_GEN = {"id": "", "mode": ""}


# Object types whose geometry updates are genuine edits. The render + display
# re-evaluations show up as geometry updates on the CAMERA and on collections/scene
# (which aren't Objects) — those must be ignored or Live re-triggers itself forever.
_GEOMETRY_TYPES = {"MESH", "CURVE", "SURFACE", "META", "FONT",
                   "VOLUME", "GREASEPENCIL", "GPENCIL", "POINTCLOUD"}


def _depsgraph_handler(scene, depsgraph):
    """Count only genuine transform/geometry edits.

    Filtered out: selection/active-object clicks (no transform/geometry flag), and
    our OWN render/display, which emit `is_updated_geometry` on the camera and the
    scene collections. A camera *move* is a transform; the render artifact is
    geometry-on-camera — so we count object transforms, and geometry only on real
    geometry objects.
    """
    if _LIVE["suspend"]:
        return
    for upd in depsgraph.updates:
        idd = getattr(upd, "id", None)
        is_object = isinstance(idd, bpy.types.Object)
        if upd.is_updated_transform and is_object:
            _LIVE["count"] += 1
            _LIVE["last_change"] = time.time()
            return
        if upd.is_updated_geometry and is_object and idd.type in _GEOMETRY_TYPES:
            _LIVE["count"] += 1
            _LIVE["last_change"] = time.time()
            return


def _live_suspend(on: bool):
    _LIVE["suspend"] = on


def _live_snapshot_rendered():
    """Mark the current edit count as 'rendered' (called when a render starts)."""
    _LIVE["rendered"] = _LIVE["count"]


def _gen_id_from_url(png_url: str) -> str:
    """api/project/cache/<rel>/generated.png -> <rel> (cache-relative entry id)."""
    s = png_url
    for pref in ("/api/project/cache/", "api/project/cache/"):
        if s.startswith(pref):
            s = s[len(pref):]
            break
    return s.rsplit("/", 1)[0]


def _effective_seed(props, fields=props_mod.IMAGE_SEED_FIELDS):
    """The seed to send to FUK, mirroring the web tabs' mode resolution.

    None means "roll one" — the server picks, and we read back what it used.
    """
    mode_attr, seed_attr, last_attr = fields
    mode = getattr(props, mode_attr)
    if mode == "random":
        return None
    if mode == "increment":
        last_used = props_mod.parse_seed(getattr(props, last_attr))
        if last_used is not None:
            return (last_used + 1) % (props_mod.SEED_MAX + 1)
    return props_mod.parse_seed(getattr(props, seed_attr))


def _record_seed_used(props, client, png_url, fields):
    """Read back the seed FUK actually used and mirror it into the props.

    Must run BEFORE the entry is touched — previews delete it. Returns the seed, or
    None if the metadata was unreadable.
    """
    _, seed_attr, last_attr = fields
    try:
        meta = client.generation_metadata(png_url)
        seed_used = props_mod.parse_seed(meta.get("seed"))
    except (FukError, ValueError, TypeError):
        return None
    if seed_used is not None:
        setattr(props, last_attr, props_mod.seed_text(seed_used))
        setattr(props, seed_attr, props_mod.seed_text(seed_used))
    return seed_used


def _resolved_seed(props, seed_used=None):
    """The concrete seed to record (actual used > last used > fixed value)."""
    used = props_mod.parse_seed(seed_used)
    if used is not None:
        return used
    last_used = props_mod.parse_seed(props.last_used_seed)
    if last_used is not None:
        return last_used
    return None if props.seed_mode == "random" else props_mod.parse_seed(props.seed)


def shot_description(context, props, frame=None):
    """(label, facts) the camera and rig add to the prompt — ("", None) if none.

    `facts` holds the words themselves (a prefix and a suffix around the user's
    prompt); `label` is that injection as one line, for display and metadata.

    Never raises: a shot description is a help to the prompt, and a rig it cannot
    read must cost the phrase, not the generation. `frame` measures at that frame
    (the first of a video) and puts the scene back afterwards.
    """
    if not props.auto_shot or not props.openpose_view_layer:
        return "", None
    scene = context.scene
    restore = None
    try:
        if frame is not None and frame != scene.frame_current:
            restore = scene.frame_current
            scene.frame_set(frame)
        return framing_mod.describe(scene, props.openpose_view_layer,
                                    context.evaluated_depsgraph_get())
    except Exception:
        return "", None
    finally:
        if restore is not None:
            scene.frame_set(restore)


def shot_framing(shot):
    """The measured shot size, which the server uses to pick each LoRA's wording.

    A character LoRA can carry a close, a medium and a wide version of its
    description, and the server expands `#markers` to the one that fits. None
    when nothing was measured, which leaves every marker on its default text.
    """
    facts = (shot or ("", None))[1]
    return (facts or {}).get("shot") or None


def _server_prompts(client, output_url):
    """(prompt, prompt_source) as the server recorded them for a generation.

    `prompt` is what the model saw — markers expanded — which Blender cannot
    reconstruct itself. Read before a preview's entry is deleted, so that a later
    Save to History can still write the true model input.
    """
    try:
        meta = client.generation_metadata(output_url)
        return meta.get("prompt") or "", meta.get("prompt_source") or ""
    except (FukError, ValueError, TypeError, AttributeError):
        return "", ""


def _shot_fields(props, shot):
    """The prompt-provenance fields every saved Blender entry carries."""
    phrase, facts = shot or ("", None)
    return {
        "prompt_user": props.prompt,
        "shot_injection": phrase or "",
        "shot_facts": facts,
    }


def _enrich_payload(props, render, control_path, gen_id, shot=None):
    """save-entry payload that enriches the just-generated entry in place.

    Carries no `prompt` or `negative_prompt`: the entry already holds the ones
    the server recorded, which are the strings the model saw. Sending the
    Blender drafts here used to overwrite the prompt with unexpanded `#marker`
    text, and would drop the terms added to the negative.
    """
    payload = {
        "generation_id": gen_id,
        "control_path": control_path or None,
        "beauty_path": (render or {}).get("beauty"),
        "control_kind": props.control_source,
        "register_control": True,
        "prompt": "",
        "negative_prompt": "",
        "model": props.model,
        "seed": _resolved_seed(props),
        "width": (render or {}).get("width", 0),
        "height": (render or {}).get("height", 0),
    }
    payload.update(_shot_fields(props, shot))
    return payload


def _write_io_meta(out_dir, props, render, control_path, result_path, seed_used,
                   shot=None, server_prompts=("", "")):
    """Persist the working set in blender_io so Save-to-History can package it."""
    composed = framing_mod.compose((shot or ("", None))[1], props.prompt)
    meta = {
        # What the model saw if the server told us, else the composed draft.
        "prompt": server_prompts[0] or composed,
        "prompt_source": server_prompts[1] or composed,
        **_shot_fields(props, shot),
        "negative_prompt": framing_mod.compose_negative(
            (shot or ("", None))[1], props.negative_prompt),
        "model": props.model,
        "seed": _resolved_seed(props, seed_used),
        "control_kind": props.control_source,
        "control": control_path or "",
        "beauty": (render or {}).get("beauty", ""),
        "result": result_path,
        "width": (render or {}).get("width", 0),
        "height": (render or {}).get("height", 0),
    }
    try:
        with open(os.path.join(out_dir, "meta.json"), "w") as f:
            json.dump(meta, f, indent=2)
    except OSError:
        pass


def _create_payload_from_meta(meta):
    """save-entry payload that creates a fresh entry from a working-set meta dict."""
    return {
        "result_path": meta.get("result"),
        "control_path": meta.get("control") or None,
        "beauty_path": meta.get("beauty") or None,
        "control_kind": meta.get("control_kind", "control"),
        "register_control": True,
        "prompt": meta.get("prompt", ""),
        "prompt_source": meta.get("prompt_source") or None,
        "prompt_user": meta.get("prompt_user"),
        "shot_injection": meta.get("shot_injection"),
        "shot_facts": meta.get("shot_facts"),
        "negative_prompt": meta.get("negative_prompt", ""),
        "model": meta.get("model", ""),
        "seed": meta.get("seed"),
        "width": meta.get("width", 0),
        "height": meta.get("height", 0),
    }


def _apply_shot_list(props, files) -> tuple[int, int]:
    """Swap SHOT_CACHE for `files`, keeping the current selection if it survived.

    Returns (total, added). The server sorts the list by mtime, so the enum's item
    order changes every time a shot is saved — the selection has to be re-asserted
    *by name*, or the dropdown silently points at whatever now occupies that index.
    """
    wanted = props.last_shot or props.shot_file
    previous = {e.get("name") for e in props_mod.SHOT_CACHE}

    props_mod.SHOT_CACHE.clear()
    props_mod.SHOT_CACHE.extend(files or [])
    names = [e["name"] for e in props_mod.SHOT_CACHE if e.get("name")]

    # Restore the shot last used in this .blend if it still exists; else first.
    if wanted and wanted in names:
        props.shot_file = wanted
    elif names:
        props.shot_file = names[0]

    return len(names), sum(1 for n in names if n not in previous)


def refresh_shots(context):
    """Re-list the project's shots, picking up any created since Connect.

    Re-asserts the project folder first: the server holds a single global folder, so
    the web UI (or another .blend) may have pointed it elsewhere since we connected.
    Returns (ok: bool, message: str).
    """
    props = context.scene.fuk
    folder = _abs_folder(props)
    if not folder or not os.path.isdir(folder):
        return False, "Pick a valid project folder first"
    client = _client(context)
    try:
        client.set_project_folder(folder)
        resp = client.list_shots()
    except FukError as e:
        props.connected = False
        props.status = "Not connected"
        return False, str(e)

    total, added = _apply_shot_list(props, resp.get("files", []))
    props.connected = True
    props.status = f"{total} shot(s)" + (f" — {added} new" if added else "")
    return True, props.status


def connect_to_server(context):
    """Reach the server, set the project folder, list shots + tags. Sets props.connected
    and props.status. Returns (ok: bool, message: str). Used by the operator and by the
    auto-connect handler."""
    props = context.scene.fuk
    folder = _abs_folder(props)
    if not folder or not os.path.isdir(folder):
        props.connected = False
        return False, "Pick a valid project folder first"
    client = _client(context)
    try:
        client.health()
        client.set_project_folder(folder)
        resp = client.list_shots()
    except FukError as e:
        props.connected = False
        props.status = "Not connected"
        return False, str(e)

    count, _ = _apply_shot_list(props, resp.get("files", []))

    tag_count = 0
    try:
        tag_count = _refresh_tokens(client, props)
    except FukError:
        pass  # tags are optional; don't block connect
    props.connected = True
    props.status = f"Connected — {count} shot(s), {tag_count} tag(s)"
    return True, props.status


class FUK_OT_connect(bpy.types.Operator):
    bl_idname = "fuk.connect"
    bl_label = "Connect"
    bl_description = "Reach the FUK server, set the project folder, and list shots"

    def execute(self, context):
        ok, msg = connect_to_server(context)
        self.report({"INFO"} if ok else {"ERROR"}, msg)
        return {"FINISHED"} if ok else {"CANCELLED"}


class FUK_OT_refresh_shots(bpy.types.Operator):
    bl_idname = "fuk.refresh_shots"
    bl_label = "Refresh Shots"
    bl_description = ("Re-scan the project folder for shot files — picks up shots "
                      "created in FUK since you connected")

    def execute(self, context):
        ok, msg = refresh_shots(context)
        self.report({"INFO"} if ok else {"ERROR"}, msg)
        return {"FINISHED"} if ok else {"CANCELLED"}


class FUK_OT_load_shot(bpy.types.Operator):
    bl_idname = "fuk.load_shot"
    bl_label = "Load Shot"
    bl_description = "Load the selected shot JSON into the panel (shot is the source of truth)"

    def execute(self, context):
        props = context.scene.fuk
        if not props.shot_file:
            self.report({"ERROR"}, "No shot selected — Connect first")
            return {"CANCELLED"}
        try:
            shot_mod.pull(_client(context), props.shot_file, props)
        except FukError as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        self.report({"INFO"}, props.status)
        return {"FINISHED"}


class FUK_OT_save_shot(bpy.types.Operator):
    bl_idname = "fuk.save_shot"
    bl_label = "Save to Shot"
    bl_description = "Write the panel settings back into the shot JSON"

    def execute(self, context):
        props = context.scene.fuk
        if not props.shot_file:
            self.report({"ERROR"}, "No shot selected")
            return {"CANCELLED"}
        try:
            shot_mod.push(_client(context), props.shot_file, props)
        except FukError as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        self.report({"INFO"}, props.status)
        return {"FINISHED"}


class FUK_OT_refresh_tags(bpy.types.Operator):
    bl_idname = "fuk.refresh_tags"
    bl_label = "Refresh Tags"
    bl_description = "Reload the available #marker prompt tags from FUK"

    def execute(self, context):
        props = context.scene.fuk
        try:
            n = _refresh_tokens(_client(context), props)
        except FukError as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        self.report({"INFO"}, f"{n} tag(s) available")
        return {"FINISHED"}


# Dialog width in Blender UI units. Wrap the echo a little narrower than the dialog
# so the text can't overrun its box once UI scale is applied.
_PROMPT_DIALOG_WIDTH = 700
_PROMPT_WRAP_WIDTH = 660

# Image and video carry independent prompts and seeds, so the shared operators take a
# `video` flag naming which set of props to act on. The panels pass it explicitly;
# invoking from search (F3) gets the image side.
_VIDEO_FLAG = bpy.props.BoolProperty(
    name="Video", default=False, options={"SKIP_SAVE"},
    description="Act on the video prompt/seed instead of the image's")


def _prompt_attrs(video: bool):
    """(prompt, negative, resolved) prop names for the image or video tab."""
    if video:
        return "video_prompt", "video_negative_prompt", "video_resolved_preview"
    return "prompt", "negative_prompt", "resolved_preview"


class FUK_OT_edit_prompt(bpy.types.Operator):
    bl_idname = "fuk.edit_prompt"
    bl_label = "Edit Prompt"
    bl_description = ("Edit the prompt and negative prompt in a wide dialog. Blender has "
                      "no multi-line text field, so this gives the single line much more "
                      "room — edits apply as you type")

    video: _VIDEO_FLAG

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(
            self, width=_PROMPT_DIALOG_WIDTH,
            title="Video Prompt" if self.video else "Prompt", confirm_text="Done")

    def draw(self, context):
        # The scene properties are drawn directly, so edits land live and closing the
        # dialog (however) never reverts them — it's a wider window onto the same data,
        # not a buffered editor. No operator buttons here on purpose: invoking a search
        # popup (Insert #tag) from inside a dialog dismisses the dialog.
        layout = self.layout
        props = context.scene.fuk
        prompt_attr, negative_attr, resolved_attr = _prompt_attrs(self.video)

        layout.label(text="Prompt")
        layout.prop(props, prompt_attr, text="")
        ui_mod.draw_wrapped(layout, getattr(props, prompt_attr), _PROMPT_WRAP_WIDTH)

        layout.separator()
        layout.label(text="Negative")
        layout.prop(props, negative_attr, text="")
        ui_mod.draw_wrapped(layout, getattr(props, negative_attr), _PROMPT_WRAP_WIDTH)

        resolved = getattr(props, resolved_attr)
        if resolved:
            layout.separator()
            box = layout.box().column(align=True)
            box.scale_y = 0.85
            box.label(text="Last resolved to:", icon="SORTALPHA")
            for line in ui_mod.wrap_text(resolved, _PROMPT_WRAP_WIDTH):
                box.label(text=line)

    def execute(self, context):
        return {"FINISHED"}  # editing already happened live in draw()


class FUK_OT_insert_tag(bpy.types.Operator):
    bl_idname = "fuk.insert_tag"
    bl_label = "Insert Tag"
    bl_description = "Search the FUK vocabulary and insert a #marker into the prompt"
    bl_property = "token"

    token: bpy.props.EnumProperty(name="Tag", items=props_mod.token_enum_items)
    video: _VIDEO_FLAG

    def invoke(self, context, event):
        if not props_mod.TOKEN_CACHE:
            try:
                _refresh_tokens(_client(context), context.scene.fuk)
            except FukError as e:
                self.report({"ERROR"}, str(e))
                return {"CANCELLED"}
        context.window_manager.invoke_search_popup(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        props = context.scene.fuk
        marker = self.token
        if not marker:
            return {"CANCELLED"}
        attr = _prompt_attrs(self.video)[0]
        text = getattr(props, attr)
        sep = "" if (not text or text.endswith((" ", "\n", ","))) else " "
        setattr(props, attr, f"{text}{sep}{marker} ")
        return {"FINISHED"}


class FUK_OT_resolve_preview(bpy.types.Operator):
    bl_idname = "fuk.resolve_preview"
    bl_label = "Preview Expansion"
    bl_description = "Resolve #markers (and mood) exactly as generation will — preview the final prompt"

    video: _VIDEO_FLAG

    def execute(self, context):
        props = context.scene.fuk
        prompt_attr, _, resolved_attr = _prompt_attrs(self.video)
        model = props.video_task if self.video else props.model
        # "Exactly as generation will" includes the shot description, measured
        # where generation would measure it.
        frame = context.scene.frame_start if self.video else None
        shot = shot_description(context, props, frame=frame)
        text = framing_mod.compose(shot[1], getattr(props, prompt_attr))
        try:
            res = _client(context).prompt_resolve(text, model=model, apply_mood=True,
                                                  framing=shot_framing(shot),
                                                  mode="video" if self.video else "image")
        except FukError as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        setattr(props, resolved_attr, res.get("resolved", ""))
        unknown = res.get("unknown_markers", [])
        if unknown:
            self.report({"WARNING"}, f"Unknown markers: {', '.join(unknown)}")
        else:
            self.report({"INFO"}, "Prompt resolved")
        return {"FINISHED"}


class FUK_OT_copy_prompt_to_video(bpy.types.Operator):
    bl_idname = "fuk.copy_prompt_to_video"
    bl_label = "Copy from Image"
    bl_description = "Replace the video prompt and negative with the image tab's"

    def execute(self, context):
        props = context.scene.fuk
        props.video_prompt = props.prompt
        props.video_negative_prompt = props.negative_prompt
        self.report({"INFO"}, "Copied image prompt to video")
        return {"FINISHED"}


class FUK_OT_use_last_seed(bpy.types.Operator):
    bl_idname = "fuk.use_last_seed"
    bl_label = "Reuse Last Seed"
    bl_description = "Switch to Fixed mode using the last seed FUK actually used"

    video: _VIDEO_FLAG

    def execute(self, context):
        props = context.scene.fuk
        fields = (props_mod.VIDEO_SEED_FIELDS if self.video
                  else props_mod.IMAGE_SEED_FIELDS)
        mode_attr, seed_attr, last_attr = fields
        last = getattr(props, last_attr)
        if not last:
            self.report({"WARNING"}, "No seed recorded yet")
            return {"CANCELLED"}
        setattr(props, mode_attr, "fixed")
        setattr(props, seed_attr, last)
        return {"FINISHED"}


class FUK_OT_save_to_history(bpy.types.Operator):
    bl_idname = "fuk.save_to_history"
    bl_label = "Save to History"
    bl_description = "Save the current result as a complete FUK history entry (result + control + source)"

    def execute(self, context):
        props = context.scene.fuk
        if props.result_persisted:
            self.report({"INFO"}, "Already in history")
            return {"CANCELLED"}
        meta_path = os.path.join(props.working_dir, "meta.json") if props.working_dir else ""
        if not meta_path or not os.path.exists(meta_path):
            self.report({"ERROR"}, "Nothing to save — run a Quick Preview first")
            return {"CANCELLED"}
        try:
            with open(meta_path) as f:
                meta = json.load(f)
        except (OSError, ValueError) as e:
            self.report({"ERROR"}, f"Could not read working set: {e}")
            return {"CANCELLED"}
        if not meta.get("result") or not os.path.exists(meta["result"]):
            self.report({"ERROR"}, "Result image missing from working set")
            return {"CANCELLED"}

        client = _client(context)
        try:
            # Make sure the server is on this shot so the entry lands in its cache.
            client.set_project_folder(_abs_folder(props))
            if props.shot_file:
                client.load_shot(props.shot_file)
            client.save_entry(_create_payload_from_meta(meta))
        except FukError as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        props.result_persisted = True
        props.status = "Saved to history"
        self.report({"INFO"}, "Saved to history")
        return {"FINISHED"}


class FUK_OT_generate(bpy.types.Operator):
    bl_idname = "fuk.generate"
    bl_label = "Generate"
    bl_description = "Render the scene's control passes and send them to FUK"

    mode: bpy.props.EnumProperty(
        items=[("preview", "Preview", ""), ("full", "Full", "")],
        default="full",
        options={"HIDDEN"},
    )

    _timer = None
    _client = None
    _gen_id = ""
    _out_dir = ""
    _t0 = 0.0
    _render = None        # render_passes result (beauty, control, kind, w, h)
    _control_path = ""    # the structural map actually sent to FUK
    _last_preview = ""    # last diffusion-preview URL displayed
    _cancelling = False   # an Esc-stop is in progress
    _shot = None          # (phrase, facts) prepended to this run's prompt
    _frame = -1           # scene frame the control was rendered at

    def invoke(self, context, event):
        props = context.scene.fuk
        if props.busy:
            self.report({"WARNING"}, "A generation is already running")
            return {"CANCELLED"}
        if not props.shot_file:
            self.report({"ERROR"}, "No shot selected — Connect and Load a shot first")
            return {"CANCELLED"}
        self._frame = context.scene.frame_current

        folder = _abs_folder(props)
        client = _client(context)
        shot_stem = os.path.splitext(props.shot_file)[0]
        # One working dir per shot — preview and full overwrite it; "current result".
        out_dir = os.path.join(folder, "cache", "_blender_io", shot_stem)

        # Snapshot the live edit count now, and suspend live change-detection: the
        # render itself emits geometry updates that must not look like user edits.
        _live_snapshot_rendered()
        _live_suspend(True)

        try:
            # Point the server at this shot AND refresh the local cache, so shot-only
            # settings (LoRAs, detail, VRAM) edited in the web UI are current without a
            # manual Load Shot. (Prompt/seed stay as edited here in Blender.)
            client.set_project_folder(folder)
            shot_mod.load_current(client, props.shot_file)

            # Measured before the render, from the same camera and pose it will use.
            self._shot = shot_description(context, props)

            props.status = "Rendering passes..."
            preview = self.mode == "preview"
            result = render_mod.render_passes(
                context, out_dir, props.control_source,
                preview=preview,
                preview_percentage=props.preview_percentage,
                openpose_view_layer=props.openpose_view_layer,
                canny_view_layer=props.canny_view_layer,
            )

            props.status = "Preparing control map..."
            control_path = controls_mod.derive_control(client, result, props.control_source)
            if props.control_source not in render_mod.FUK_DERIVED and not control_path:
                # The compositor wrote no EXR this run. Previously the stale one from
                # an earlier render was picked up instead, so generation quietly used
                # an old control map; now it's surfaced.
                self.report({"WARNING"},
                            f"No {props.control_source} pass written by the compositor — "
                            f"generating WITHOUT control. Check the {props.control_source} "
                            f"pass is available on the current render engine.")

            steps = props.preview_steps if preview else props.steps
            payload = {
                "prompt": framing_mod.compose(self._shot[1], props.prompt),
                "negative_prompt": framing_mod.compose_negative(
                    self._shot[1], props.negative_prompt) or None,
                "framing": shot_framing(self._shot),
                "model": props.model,
                "steps": int(steps),
                "guidance_scale": float(props.guidance_scale),
                "seed": _effective_seed(props),
                "width": result["width"],
                "height": result["height"],
                "output_format": props.output_format,
                "live_preview": bool(props.show_diffusion),
            }
            # Carry the shot's advanced settings (LoRAs, detail bias, EliGen, VRAM
            # preset) that the Blender panel doesn't expose — set in FUK's web UI.
            payload.update(shot_mod.generation_extras(client, props.shot_file, props.model))
            if control_path:
                payload["control_image_paths"] = [control_path]

            props.status = "Submitting to FUK..."
            resp = client.generate_image(payload)
            self._gen_id = resp.get("generation_id", "")
            if not self._gen_id:
                raise FukError("Server did not return a generation id")
        except (FukError, RuntimeError, KeyError, OSError) as e:
            props.busy = False
            props.status = "Failed"
            _live_suspend(False)
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}

        # Render + submit done; resume live detection during the diffusion wait so
        # edits made now are noticed and a trailing render runs when this finishes.
        _live_suspend(False)

        self._client = client
        self._out_dir = out_dir
        self._render = result
        self._control_path = control_path or ""
        self._last_preview = ""
        self._cancelling = False
        self._t0 = time.time()
        props.busy = True
        _ACTIVE_GEN.update({"id": self._gen_id, "mode": self.mode})
        props.status = "Queued..."

        wm = context.window_manager
        self._timer = wm.event_timer_add(0.6, window=context.window)
        wm.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        props = context.scene.fuk
        if event.type == "ESC" and not self._cancelling:
            # Request a real stop, but keep the modal alive (busy=True) until the
            # server confirms the abort finished — so nothing starts concurrently.
            try:
                self._client.cancel(self._gen_id)
            except FukError:
                pass
            self._cancelling = True
            props.status = "Cancelling…"
            return {"PASS_THROUGH"}
        if event.type != "TIMER":
            return {"PASS_THROUGH"}

        try:
            st = self._client.status(self._gen_id)
        except FukError as e:
            self.report({"ERROR"}, str(e))
            return self._finish(context, "Failed")

        status = st.get("status", "")
        phase = st.get("phase", "")
        progress = st.get("progress", 0.0) or 0.0
        elapsed = time.time() - self._t0

        if status in ("running", "queued"):
            props.status = f"{phase or status} {progress*100:.0f}% ({elapsed:.0f}s)"
            # Live diffusion view: show each mid-denoise preview as it arrives.
            preview_url = (st.get("outputs", {}) or {}).get("preview")
            if preview_url and preview_url != self._last_preview:
                self._last_preview = preview_url
                try:
                    pdest = os.path.join(self._out_dir, "preview.png")
                    self._client.download(preview_url, pdest)
                    pimg = viewer_mod.load_result_image(pdest)
                    viewer_mod.show_result(context, pimg, props.result_display,
                                           props.bg_alpha, reuse_only=True)
                except (FukError, RuntimeError):
                    pass
            return {"PASS_THROUGH"}

        if status == "complete":
            png_url = (st.get("outputs", {}) or {}).get("png")
            if not png_url:
                return self._finish(context, "Complete (no image returned)")

            # Capture the seed FUK actually used (esp. for random mode) BEFORE we
            # touch the entry, since previews delete it.
            seed_used = _record_seed_used(props, self._client, png_url,
                                          props_mod.IMAGE_SEED_FIELDS)
            server_prompts = _server_prompts(self._client, png_url)

            dest = os.path.join(self._out_dir, "result.png")
            try:
                self._client.download(png_url, dest)
                img = viewer_mod.load_result_image(dest)
                props.last_result = dest
                props.last_result_frame = self._frame
                # Displaying mutates the camera (background image) and emits geometry
                # updates — suspend live detection across it so it isn't seen as an edit.
                _live_suspend(True)
                shown = viewer_mod.show_result(context, img, props.result_display, props.bg_alpha)
            except (FukError, RuntimeError) as e:
                self.report({"WARNING"}, f"Generated, but display failed: {e}")
                shown = None
            finally:
                _live_suspend(False)

            # Record the working set so Save-to-History can package it later.
            props.working_dir = self._out_dir
            _write_io_meta(self._out_dir, props, self._render, self._control_path, dest,
                           seed_used, shot=self._shot, server_prompts=server_prompts)

            # Apply the persistence policy: previews are ephemeral, Full persists.
            gen_id = _gen_id_from_url(png_url)
            note = ""
            try:
                if self.mode == "preview":
                    self._client.delete_generation(gen_id)  # drop the auto-created entry
                    props.result_persisted = False
                    note = " (preview — not saved)"
                else:
                    self._client.save_entry(_enrich_payload(
                        props, self._render, self._control_path, gen_id, shot=self._shot))
                    props.result_persisted = True
                    note = " — saved to history"
                    # Record the seed FUK rolled (and the control that drove it) in the
                    # shot, so the file reflects what was actually run.
                    shot_mod.record_run(self._client, props.shot_file, props, seed_used)
            except FukError as e:
                self.report({"WARNING"}, f"History update failed: {e}")

            tail = (f" — shown in {shown}" if shown else "") + note
            return self._finish(context, f"Done in {elapsed:.0f}s{tail}")

        if status == "failed":
            return self._finish(context, f"Failed: {st.get('error','')}")

        if status == "cancelled":
            # Hold busy until the server's diffusion thread has actually aborted
            # (phase flips 'cancelling' -> 'cancelled'), so a restart can't overlap
            # the still-running pipeline (DiffSynth isn't thread-safe).
            if phase == "cancelled":
                return self._finish(context, "Cancelled")
            props.status = "Cancelling…"
            return {"PASS_THROUGH"}

        return {"PASS_THROUGH"}

    def _finish(self, context, message):
        props = context.scene.fuk
        props.busy = False
        props.status = message
        _ACTIVE_GEN.update({"id": "", "mode": ""})
        _live_suspend(False)  # safety: never leave live detection suspended
        if self._timer is not None:
            context.window_manager.event_timer_remove(self._timer)
            self._timer = None
        self.report({"INFO"}, message)
        return {"FINISHED"}


class FUK_OT_generate_video(bpy.types.Operator):
    bl_idname = "fuk.generate_video"
    bl_label = "Generate Video"
    bl_description = ("Render the control-pass sequence over the frame range and run "
                     "the selected video model, using the last generated still as the "
                     "reference")

    _timer = None
    _client = None
    _gen_id = ""
    _out_dir = ""
    _t0 = 0.0

    def invoke(self, context, event):
        props = context.scene.fuk
        if props.busy:
            self.report({"WARNING"}, "A generation is already running")
            return {"CANCELLED"}
        if not props.shot_file:
            self.report({"ERROR"}, "Connect and load a shot first")
            return {"CANCELLED"}
        ref = bpy.path.abspath(props.last_result) if props.last_result else ""
        if not ref or not os.path.exists(ref):
            self.report({"ERROR"}, "No reference still yet — generate an image first "
                                   "(it's the video's reference)")
            return {"CANCELLED"}
        task = props.video_task
        spec = props_mod.VIDEO_MODELS[task]
        animate = task == "wan_animate_a14b"
        ltx = task == "ltx2"
        playblast = ltx and props.ltx_ic == "layout"
        # Animate's pose clip is the rig itself, whatever the image control is.
        source = "openpose" if animate else props.control_source
        if animate and not props.openpose_view_layer:
            self.report({"ERROR"}, "Wan Animate needs the OpenPose rig: set the Rig Layer "
                                   "under Control")
            return {"CANCELLED"}

        folder = _abs_folder(props)
        client = _client(context)
        shot_stem = os.path.splitext(props.shot_file)[0]
        out_dir = os.path.join(folder, "cache", "_blender_io", shot_stem, "video")
        try:
            client.set_project_folder(folder)
            shot_mod.load_current(client, props.shot_file)
            grid = (*spec["grid"], spec["min_frames"])
            if playblast:
                props.status = "Rendering playblast…"
                seq = render_mod.render_playblast_sequence(
                    context, out_dir, props.openpose_view_layer,
                    percentage=props.video_percentage, frame_grid=grid)
            else:
                props.status = "Rendering control sequence…"
                seq = render_mod.render_control_sequence(
                    context, out_dir, source, props.openpose_view_layer,
                    percentage=props.video_percentage,
                    canny_view_layer=props.canny_view_layer, frame_grid=grid,
                    # Animate takes the face as its own clip; its pose clip has no face dots.
                    pose_face=not animate)
            if not seq["frames"]:
                raise FukError("No frames rendered — check the scene frame range")
            if seq["frames"] < spec["min_frames"]:
                raise FukError(f"{spec['label']} needs at least {spec['min_frames']} frames; "
                               f"the range gives {seq['frames']}")
            if seq["fps"] != spec["fps"]:
                # Control frames map 1:1 onto output frames, so a 30fps scene
                # comes back playing faster at the model's rate. Not an error.
                self.report({"WARNING"}, f"Scene is {seq['fps']}fps; {spec['label']} plays "
                                         f"the frames back at {spec['fps']}fps")
            # One description for the clip, read at its first frame. A move that
            # changes the shot size part-way through is not followed.
            video_shot = shot_description(context, props, frame=context.scene.frame_start)
            payload = {
                "task": task,
                "prompt": framing_mod.compose(video_shot[1], props.video_prompt),
                "negative_prompt": framing_mod.compose_negative(
                    video_shot[1], props.video_negative_prompt) or None,
                "framing": shot_framing(video_shot),
                # VACE: the reference. MiniMax: the first keyframe. Animate: the
                # character image. Each model's parameter_map routes it.
                "image_path": ref,
                # VACE/MiniMax: the control clip. Animate: the pose clip.
                "control_path": seq["control_dir"],
                "video_length": seq["frames"],
                "width": seq["width"],
                "height": seq["height"],
                "steps": int(props.video_steps),
                "guidance_scale": float(props.video_guidance),
                "seed": _effective_seed(props, props_mod.VIDEO_SEED_FIELDS),
            }
            if ltx:
                # The IC-LoRA is what reads control_path; without it LTX would
                # just animate the still. Any other LoRAs the shot's LTX slot
                # stacks (set in the web tab) ride along. The reference scale
                # the clip is encoded at comes from the LoRA's own metadata.
                payload["loras"] = shot_mod.ltx_shot_loras(props) + [{
                    "key": props_mod.LTX_IC_LORAS[props.ltx_ic],
                    "multiplier": float(props.ltx_ic_strength),
                }]
                payload["use_two_stage_pipeline"] = bool(props.video_two_stage)
            if animate:
                props.status = "Cropping the face clip from the still…"
                frame = (props.last_result_frame if props.last_result_frame >= 0
                         else context.scene.frame_start)
                face = render_mod.face_clip_from_still(
                    context, ref, frame, out_dir, seq["frames"])
                payload["animate_face_video"] = face["face_dir"]
                if face["box"][2] < 128:
                    # Upscaled to 512 from this little, the face clip is mostly blur.
                    self.report({"WARNING"}, f"The face is only {face['box'][2]}px in the "
                                             "still; Animate's face will be soft. A closer "
                                             "shot or a larger still helps")
            props.status = f"Submitting {seq['frames']}f {spec['label']} video to FUK…"
            resp = client.generate_video(payload)
            self._gen_id = resp.get("generation_id", "")
            if not self._gen_id:
                raise FukError("Server did not return a generation id")
        except (FukError, RuntimeError, OSError) as e:
            props.busy = False
            props.status = "Failed"
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}

        self._client = client
        self._out_dir = out_dir
        self._t0 = time.time()
        props.busy = True
        _ACTIVE_GEN.update({"id": self._gen_id, "mode": "video"})
        wm = context.window_manager
        self._timer = wm.event_timer_add(0.8, window=context.window)
        wm.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        props = context.scene.fuk
        if event.type == "ESC":
            # Video isn't truly abortable server-side yet, so just stop waiting.
            try:
                self._client.cancel(self._gen_id)
            except FukError:
                pass
            return self._finish(context, "Cancelled (video keeps rendering on the server)")
        if event.type != "TIMER":
            return {"PASS_THROUGH"}
        try:
            st = self._client.status(self._gen_id)
        except FukError as e:
            self.report({"ERROR"}, str(e))
            return self._finish(context, "Failed")

        status = st.get("status", "")
        phase = st.get("phase", "")
        progress = st.get("progress", 0.0) or 0.0
        elapsed = time.time() - self._t0
        if status in ("running", "queued"):
            props.status = f"video {phase or status} {progress*100:.0f}% ({elapsed:.0f}s)"
            return {"PASS_THROUGH"}
        if status == "complete":
            mp4 = (st.get("outputs", {}) or {}).get("mp4")
            if not mp4:
                return self._finish(context, "Complete (no video returned)")

            # metadata.json sits next to generated.mp4 just as it does for stills.
            seed_used = _record_seed_used(props, self._client, mp4,
                                          props_mod.VIDEO_SEED_FIELDS)
            shot_mod.record_run(self._client, props.shot_file, props, seed_used, video=True)

            dest = os.path.join(self._out_dir, "result.mp4")
            shown = None
            try:
                self._client.download(mp4, dest)
                shown = viewer_mod.show_video(context, dest, props.result_display,
                                              props.bg_alpha)
            except (FukError, RuntimeError) as e:
                self.report({"WARNING"}, f"Video done, display failed: {e}")
            tail = f" — in {shown}" if shown else " (open the mp4 manually)"
            return self._finish(context, f"Video done in {elapsed:.0f}s{tail}")
        if status in ("failed", "cancelled"):
            return self._finish(context, f"{status.capitalize()}: {st.get('error','')}")
        return {"PASS_THROUGH"}

    def _finish(self, context, message):
        props = context.scene.fuk
        props.busy = False
        props.status = message
        _ACTIVE_GEN.update({"id": "", "mode": ""})
        if self._timer is not None:
            context.window_manager.event_timer_remove(self._timer)
            self._timer = None
        self.report({"INFO"}, message)
        return {"FINISHED"}


class FUK_OT_cancel(bpy.types.Operator):
    bl_idname = "fuk.cancel"
    bl_label = "Cancel"
    bl_description = "Stop the current generation (aborts at the next diffusion step)"

    def execute(self, context):
        gid = _ACTIVE_GEN.get("id")
        if not gid:
            self.report({"WARNING"}, "Nothing to cancel")
            return {"CANCELLED"}
        try:
            _client(context).cancel(gid)
        except FukError as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        context.scene.fuk.status = "Cancelling…"
        return {"FINISHED"}


class FUK_OT_live(bpy.types.Operator):
    bl_idname = "fuk.live"
    bl_label = "Live"
    bl_description = "Toggle live mode: auto-run a Quick Preview after camera/object edits settle"

    _timer = None

    def invoke(self, context, event):
        props = context.scene.fuk
        # Button acts as a toggle — a second press turns the running watcher off.
        if props.live_mode:
            props.live_mode = False
            return {"FINISHED"}
        if not props.shot_file:
            self.report({"ERROR"}, "Connect and load a shot first")
            return {"CANCELLED"}

        # Clear any stale lock (e.g. left set by an interrupted run) — enabling Live
        # is a deliberate fresh start, so nothing should be mid-generation here.
        props.busy = False
        props.live_mode = True
        # Start clean: nothing owed until the next real edit.
        _LIVE.update({"count": 0, "rendered": 0, "last_change": time.time(), "suspend": False})
        if _depsgraph_handler not in bpy.app.handlers.depsgraph_update_post:
            bpy.app.handlers.depsgraph_update_post.append(_depsgraph_handler)
        self._timer = context.window_manager.event_timer_add(0.25, window=context.window)
        context.window_manager.modal_handler_add(self)
        props.status = "Live: watching"
        self.report({"INFO"}, "Live mode on")
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        props = context.scene.fuk
        if not props.live_mode:
            return self._stop(context, "Live: off")
        if event.type != "TIMER":
            return {"PASS_THROUGH"}

        # A generation is running (this one's, or a manual Render Full). The generate
        # operator owns suspend + the rendered snapshot; edits made during its
        # diffusion wait bump `count` past `rendered`, owing one trailing render.
        if props.busy:
            owed = _LIVE["count"] != _LIVE["rendered"]
            settled = (time.time() - _LIVE["last_change"]) >= props.live_delay
            # Interrupt & restart: a new edit settled while a Live *preview* is running.
            if (props.live_interrupt and owed and settled
                    and _ACTIVE_GEN.get("mode") == "preview" and _ACTIVE_GEN.get("id")):
                try:
                    _client(context).cancel(_ACTIVE_GEN["id"])
                except FukError:
                    pass
                _ACTIVE_GEN["id"] = ""  # one request; the generate op handles the rest
                props.status = "Live: restarting…"
            return {"PASS_THROUGH"}

        # Visible state so the loop is observable: did it see your edit? is it settling?
        owed = _LIVE["count"] != _LIVE["rendered"]
        if not owed:
            props.status = "Live: watching"
        elif (time.time() - _LIVE["last_change"]) < props.live_delay:
            props.status = "Live: change — settling…"
        else:
            props.status = "Live: rendering…"
            try:
                bpy.ops.fuk.generate("INVOKE_DEFAULT", mode="preview")
            except RuntimeError as e:
                self.report({"WARNING"}, f"Live preview failed: {e}")
        return {"PASS_THROUGH"}

    def _stop(self, context, message):
        if self._timer is not None:
            context.window_manager.event_timer_remove(self._timer)
            self._timer = None
        if _depsgraph_handler in bpy.app.handlers.depsgraph_update_post:
            bpy.app.handlers.depsgraph_update_post.remove(_depsgraph_handler)
        _LIVE["suspend"] = False
        context.scene.fuk.status = message
        return {"FINISHED"}


CLASSES = (
    FUK_OT_connect,
    FUK_OT_refresh_shots,
    FUK_OT_load_shot,
    FUK_OT_save_shot,
    FUK_OT_refresh_tags,
    FUK_OT_edit_prompt,
    FUK_OT_insert_tag,
    FUK_OT_resolve_preview,
    FUK_OT_copy_prompt_to_video,
    FUK_OT_use_last_seed,
    FUK_OT_save_to_history,
    FUK_OT_generate,
    FUK_OT_generate_video,
    FUK_OT_cancel,
    FUK_OT_live,
)
