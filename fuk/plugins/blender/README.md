# FUK Bridge — Blender addon

Drive the FUK generation server from inside Blender. Render a shot's structural
control passes in Blender and round-trip them through FUK to get a generated
still back — without leaving the viewport.

**Status:** images first. Video is a later milestone.

## How it works

```
Blender scene ─► beauty.png (write_still)
              └► depth / normals / openpose  (native render passes → OpenImageIO → PNG)
                                   │
                                   ▼
        POST /api/generate/image  (model = qwen_image_control_union_2512,
                                    control_image_paths = [<control map>])
                                   │
                                   ▼
        result.png  ◄── downloaded and loaded into Blender's Image Editor
```

- **Control passes are Blender-native.** Depth comes from the exact Z pass, normals
  from the Normal pass, and OpenPose from a rig view layer you set up. **Canny** is
  the one map FUK derives from the beauty render. (If OpenPose has no rig layer, FUK
  estimates it from the beauty render as a fallback.)
  - **Depth + OpenPose** uses both in one scene: depth for the set, the skeleton for
    the figure. The control-union model reads a single control image, so the two
    are composited — the rig layer's skeleton keyed over the depth map — into
    `depth_openpose.png`. `depth.png` and `openpose.png` are written beside it so
    either half can be inspected. It needs a rig layer (there is no estimator
    fallback) and works for video too, composited per frame.
  - With a rig layer set, the collections that draw the skeleton are **excluded
    from the active view layer for the render** (and restored after), whichever
    control is selected. Otherwise the emission sticks are real geometry in the
    main layer and end up in the depth map and the beauty. Only collections the rig
    layer actually renders are touched — anything else that should stay out of the
    depth map (an older rig, viewport helpers) has to be excluded from the main
    view layer by hand.
  - Renders temporarily force **Sequencer off**. Blender renders Render Layers →
    Compositor → Sequencer, and *any* strip in the sequencer replaces the render
    output: the compositor is skipped (no control pass) and the beauty PNG becomes a
    frame of that strip. Since the video flow parks a `FUK_result` strip there, one
    video generation would otherwise silently feed every later still a stale beauty
    and no control. The original setting is restored afterwards.
- **Image and Video are separate modes.** The toggle under the shot header swaps the
  whole panel stack. Each mode has its **own prompt, negative and seed** — the video
  side has a *Copy from Image* button when you want them to match. Connection, shot
  binding and **Control** are shared; one *Load Shot* / *Save to Shot* covers both.
- **The shot `.json` is the source of truth.** *Load Shot* mirrors `tabs.image` and
  `tabs.video` (prompt, seed, model, steps, guidance…) into the panel; *Save to Shot*
  writes both back. Blender-only fields are stored under `tabs.<tab>.blender_*`.
  - Settings are read from and written to the slot of **the model Blender generates
    with** — `tabs.image.modelSettings[<control model>]` and
    `tabs.video.modelSettings["wan_vace_a14b"]` — not whatever the web UI has active,
    so the seed Blender sends is the seed recorded against that model. Neither tab's
    `activeModel` is ever rewritten. A model with no slot yet inherits the active
    model's prompt/seed on first Load.
  - Seeds are uint32 (0–4294967295), so the panel's seed is a **text field** —
    Blender's integer properties top out at 2147483647 and cannot hold half of them.
  - A full generation writes the seed it actually used (and the control source) back
    into the shot immediately. Prompt, steps and guidance still need *Save to Shot*.
  - **Control** and the OpenPose layer persist in the `.blend` and are only overridden
    by a Load when the shot actually carries a `blender_*` key.
- Blender and FUK run on the **same machine**, so renders are exchanged by path —
  no uploads. Only Blender's bundled Python is used (`urllib`, `OpenImageIO`, `numpy`).

## Install

1. Start the FUK server: `python fuk/start_web_ui.py` (listens on `http://localhost:8000`).
2. In Blender: *Edit ▸ Preferences ▸ Add-ons ▸ Install from Disk…* and pick a zip of the
   `fuk_blender/` folder (or point your scripts path at `fuk/plugins/blender`). Enable
   **FUK Bridge**.
3. Set the **Server URL** in the addon preferences if it isn't the default.

## Use

1. Open the **FUK** tab in the 3D viewport sidebar (press `N`). The shot binding, the
   **Image | Video** toggle and the run status sit on the **FUK** panel itself;
   *Prompt*, *Generation*, *Control*, *Result* and *Render* are collapsible sub-panels
   beneath it. Flipping to **Video** swaps in the video's own *Prompt*, *Generation*
   and *Render* panels — *Control* stays put, since it drives both.
2. Pick your **project folder** (the one holding the shot `.json` files) and press
   **Connect**, then choose a shot and **Load Shot**. The shot list is a snapshot
   taken at connect — press the ⟳ button beside the dropdown to re-scan the folder
   after creating shots in FUK (your current selection is kept).
3. Edit the prompt / seed / settings, choose a **Control** (depth, normals, openpose,
   depth + openpose, canny), frame your camera, and press **Quick Preview** (fast, low-res) or
   **Render Full**.
4. The result is shown per the **Result** mode (see below); *Save to Shot* persists
   your settings. Press **Esc** during a run to cancel.

### History entries (FUK side)

- **Quick Preview is ephemeral** — it comes back to Blender but does *not* leave a
  permanent FUK history entry (no clutter while iterating).
- **Render Full auto-saves** a complete, native-looking entry: `generated.png` +
  the control map (`control.png`) + the Blender beauty as `source.png` + metadata.
  The control map is also registered as a preprocess entry, so it shows in FUK's
  control/history panel and is draggable into the control input.
- **Save to History** promotes the *current* result (e.g. a preview you liked) into
  that same complete entry on demand. The button reads **In History** once saved.
- The FUK web history **auto-refreshes** when Blender saves (no manual refresh).
- The latest beauty/control/result + a `meta.json` live in
  `<project>/cache/_blender_io/<shot>/` as the working set.

### Live mode (auto-update)

Toggle **Live** for an IPR-style loop: after you move the camera or edit objects and
the scene settles for **Delay** seconds, it auto-runs a Quick Preview and updates the
viewport — like Cycles/Redshift interactive rendering (gated by generation time, not
real-time). It reacts only to real **transform/geometry** edits — selection clicks are
ignored — and **prompt/seed/setting edits stay manual**. Edits made *while* a preview
is rendering aren't lost: they coalesce into a single **trailing** render of the latest
state once the current one finishes (no growing backlog). Live previews are ephemeral
(no history entries).

**Interrupt** (the small button next to Delay, on by default): in Live mode a new edit
**cancels the in-flight preview and restarts** with the latest state instead of waiting
for it to finish — true IPR responsiveness. With it off, edits made mid-render coalesce
into one trailing render instead.

Press **Esc** (or the **Cancel** button that appears while generating) to stop a
generation for real — it aborts at the next diffusion step, not just stops waiting.

The addon **auto-connects** on launch / file open when the project folder is saved in
the .blend; the **Connect** button reads *Connected* once it's reached the server.

Shortcuts (3D View): **Ctrl+Shift+P** runs a Quick Preview, **Ctrl+Shift+L** toggles
Live. (Rebind in Blender's Keymap editor under *3D View*.)

### Video

Animate a still with your scene's motion. Pick the **Model** at the top of the video
Generation panel:

| Model | Still is | Control clip | Notes |
|---|---|---|---|
| **Wan VACE** (`wan_vace_a14b`) | the reference (the look) | any native pass | the default |
| **Wan Animate** (`wan_animate_a14b`) | the character | the OpenPose rig, always | needs the Rig Layer set; face clip cut from the still |
| **MiniMax-H3 Control** (`minimax_h3_control`) | the first frame | any native pass | makes audio too; 17n+5 frames, 22 minimum |
| **LTX-2.5** (`ltx2`) | the first frame | Union: any native pass. Layout: a Workbench playblast | makes audio too; 8n+1 frames; an IC-LoRA does the steering (below) |

Steps and CFG are kept per model in the shot's `modelSettings`, so switching models
brings back that model's own values (or its defaults: VACE 20/5, Animate 20/1,
MiniMax 50/1, LTX 30/3).

Workflow:

1. Generate a **still** first (image flow) — its role depends on the model (table above).
2. Set the scene **frame range** (the motion) and pick a **depth / normals / openpose**
   control. (Wan Animate ignores this and always uses the rig.)
3. Flip the header toggle to **Video** and write the video's **own prompt and seed**
   (*Copy from Image* if you want the still's). These live in `tabs.video`, so they are
   completely independent of the image tab's — changing one never disturbs the other.
4. Press **Generate Video**. The addon renders the control pass over the whole frame
   range into a folder (depth is normalized over a *global* range so it doesn't
   flicker) and sends it with the still; each model's `parameter_map` routes them
   (`vace_video`/`vace_reference_image`, `animate_pose_video`/`input_image`,
   `control_video`/`keyframes`).
5. The result follows the **Result** mode, same as stills: in *Viewport* the mp4 becomes
   the camera's background clip, so scrubbing the timeline plays the generated video
   over your scene and the opacity slider works on it exactly as it does for an image.
   The other modes load it into the **Video Sequencer**. The seed it used is written
   straight back into `tabs.video`, as with stills.

**Wan Animate's face.** Animate needs real face pixels beside the pose, which a
skeleton doesn't have. The addon projects the rig's 70 face landmarks onto the still
at the frame the still was generated on, cuts a square around them (1.5× the
landmark box), scales it to 512×512 and holds it for every frame. So the expression
is the still's, the motion is the rig's. The pose clip is rendered with the face dots
off. In a wide full-body shot the face may be only ~50px in the still, which makes a
soft face clip; the addon warns under 128px.

**LTX-2.5 and its IC-LoRAs.** LTX reads a control clip only through an in-context
LoRA, picked under the model as **IC-LoRA**:

- **Union Control** — pose, depth and canny in one adapter, fed the Control pass
  rendered over the range (the same passes the other models take). It's the 22B
  LTX-2.3 file (`IC_Union_Control`); Lightricks lists it as the 2.5 pose/depth
  control, and every layer matches the 2.5 DiT.
- **Layout-To-Render** — fed a plain playblast: the active view layer through
  Workbench, shaded by the scene's Workbench settings, with the OpenPose skeleton
  stripped as for every pass. It keeps the layout's motion and camera and paints it
  in the still's look. *It sees geometry only* — with the OpenPose base rig (no body
  mesh) the character isn't in it, so use it for sets, props and camera, or with
  proxy meshes; character motion is Union's job.

**Strength** (default 1.0) and **Two-Stage** (denoise at half size, upscale, refine —
how Lightricks run every IC-LoRA example; on by default) sit beside it. Any non-IC
LoRAs stacked in the shot's LTX slot in the web tab are sent along; IC ones there are
replaced by Blender's pick. The scale the control clip is encoded at is read from
the LoRA's own metadata (Union 1/2, Layout 1/1). Both LoRAs are gated on
HuggingFace and must be downloaded (Model Manager, LTX-2.5 row).

Notes: video is slow (minutes) and runs on demand — no live mode. Control must be a
native pass (depth/normals/openpose-rig); canny/estimated openpose aren't supported for
sequences. Requires the chosen model's weights on the server. Each model plays frames
back at its own rate (all 24fps): a 30fps scene comes back faster, and the panel says
so. Esc stops *waiting* but video isn't abortable mid-render yet (unlike images).

Not offered, because they take no control clip: `wan_i2v`/`wan_inp`, MiniMax
FL2VA/Ref2VA, and `qwen_video_edit`.

**Frame count is trimmed to the model's grid** — 4n+1 for Wan, 17n+5 for MiniMax, 8n+1 for LTX. Wan only runs at those lengths and rounds up
internally; a control sequence of any other length lands on a different temporal grid
than the latents, and VACE silently zero-pads it rather than erroring. Up to 3 trailing
frames are dropped so the control matches exactly. The server applies the same rule to
width/height (multiples of 16) — **50% of 720p is 360, which rounds to 368**, and that
mismatch used to shear the control across the frame until it read as noise.

### Writing prompts

Blender has no multi-line text field — a `StringProperty` is always one line, with no
wrapping — so the prompt UI works around it two ways:

- The **pencil** button beside either field opens a wide dialog holding both the
  prompt and the negative. Same single line, roughly three times the width. It edits
  the scene properties directly, so changes apply as you type and dismissing the
  dialog does **not** revert them (there's no cancel; it's a bigger window onto the
  same data, not a buffered editor).
- Below each field, anything too long to fit is echoed word-wrapped in a read-only
  box, so you can at least *read* the whole prompt in the sidebar.

### `#tags` (prompt expansion)

The prompt supports FUK's `#markers`, expanded server-side at generation time — the
same vocabulary the FUK web UI uses.

- **Insert #tag** opens a searchable list of the available markers (pulled on Connect,
  or via the refresh button) and drops the chosen `#marker` into the prompt.
- **Preview** resolves the prompt exactly as generation will (expanding `#markers` and
  appending the storyboard image or video mood) so you can see the final string; unknown markers are
  flagged in a warning.
- **Framing variants.** A LoRA in `defaults_loras.json` may carry `inject_variants`
  (`close`, `medium`, `wide`) beside its `inject_text`. With **Describe Shot** on, the
  measured shot size is sent with the generation and each `#marker` expands to the
  wording that fits: face only and head-and-shoulders use `close`, chest-up to knees-up
  use `medium`, whole body and far use `wide`. `#marker:wide` in the prompt overrides
  the measurement for that marker. A LoRA with no variant for the shot uses its
  `inject_text`, as before.

### Result display

Pick how the generated image comes back under **Result**:

- **Viewport** *(default)* — set as the active camera's background overlay (shown in
  front) and switch the 3D view to camera view, so the result lands registered to your
  framing. Tune **Overlay Opacity** to flip between the render and your scene. Falls
  back to an Image Editor if the scene has no camera.
- **New Window** — open the result in a standalone Image Editor window.
- **Image Editor** — reuse an open Image Editor (or a new window if none).

**Diffusion Preview** *(on by default)* — shows the image **forming** during
generation: the server decodes a few mid-diffusion frames and the addon updates the
display live (like the progressive preview during diffusion). It adds a little time
(each preview is a VAE decode) and is opt-in — turn it off for the fastest renders.
Works in Viewport/Image Editor modes; in New Window mode previews appear once the
window exists. Currently wired for the Qwen (control-union) models.

## OpenPose rig

`openpose_gn_prototype.py` builds an OpenPose skeleton with Geometry Nodes on top
of an Auto-Rig Pro character: body, both hands and a 70-point face, in the
COCO-18 / DWPose colours FUK's preprocessor emits.

The face depends on the rig. With ARP's **face module** on, every landmark sits on
and follows the facial bones, so you pose the face with ARP's own controls (jaw,
lips, lids, brows, eye aim) and the map matches what the mesh does. Without it
(the OPii kit), the face is a template riding the head bone, with expression
sliders as shape keys on `OP_source`; `--no-face-bones` forces that mode. Nothing is
baked, so it regenerates per frame, which is what a control *video* needs. Stick
and dot radii are driven from the camera so they hold their pixel width at any
distance or resolution. It puts the skeleton on its own `OpenPose` view layer; pick
that layer under *Control ▸ OpenPose ▸ Rig Layer*.

### The base rig

`newRig/OP_base.blend` is the skeleton every shot poses: an Auto-Rig Pro human
with the face module, built to anthropometric proportions for a 1.75 m adult
(Drillis & Contini, via Winter), with its neutral face on the calibrated face
template. In FUK the character comes from the model and its LoRAs, so this rig
is the constant; there is no beauty mesh to fit it to. Pose the body and the
face with ARP's controls (add ARP's picker from its panel if you want one).

| file | what |
| --- | --- |
| `newRig/OP_base_rig.blend` | the ARP rig alone, from `build_op_base_rig.py` |
| `newRig/OP_base.blend` | that rig plus the OpenPose generator: **use this one** |
| `newRig/OPii_Rig.blend`, `OPii_OP.blend` | the old OPii kit rig, kept for older test shots |

`newRig/` is gitignored. Both base files are rebuilt from tracked scripts:

```bash
# needs Auto-Rig Pro, and a window: ARP's operators fail under --background
blender --window-geometry 0 0 900 700 \
    --python build_op_base_rig.py -- newRig/OP_base_rig.blend
blender --background --factory-startup --python openpose_gn_prototype.py -- \
    --from newRig/OP_base_rig.blend --out newRig/OP_base.blend
```

Why not ARP's stock human or the OPii kit: they share one body (OPii is ARP's
human with a shorter head), with upper arms about 25% short, shoulders about 40%
narrow and long shins. `build_op_base_rig.py` keeps ARP's bone directions and
changes only lengths and widths, and puts the neck base on the shoulder line,
because OpenPose's neck keypoint is the midpoint of the shoulders.

### Rebuilding

Run from this folder:

```bash
blender --background --factory-startup \
    --python openpose_gn_prototype.py -- \
    --from newRig/OPii_Rig.blend --out newRig/OPii_OP.blend   # the old OPii rig
```

For your own ARP character, run it on the character's file instead (no `--from`).
It finds the rig itself: `OPii_rig`, else `rig`, else the one ARP armature in the
file, or name it with `--rig NAME`. It makes a `SHOT_CAM` if the file has no camera.
Rebuild with `--in-place` after changing the rig's bones in ARP (Match to Rig,
moved face references): the generator records where the bones sit at rest.

The face dots are slid toward the scene camera so they draw over the sticks, as
the detectors draw them. That slide is render-only: the viewport shows the dots
where they really are. `--drive-only` adds this to files built before it, without
touching their expression keys.

`--from` starts an empty file and appends only the armature (with its custom bone
shapes) and `SHOT_CAM`, so the kit's characters, props and legacy stick-figure
generators never come across. If the source has no `SHOT_CAM`, a front-on one is
made. The kit's baked action is dropped so the rig starts at rest
(`--keep-action` keeps it). The ARP picker is not copied; regenerate it from
Auto-Rig Pro if you want it. Other flags (`--no-face`, `--face-min-px`,
`--max-pixels`, `--drive-only`, `--in-place`, `--rig`, `--no-face-bones`) are
listed in the script's docstring.

## Requirements / notes

- Generation with a control map needs the **control-union model weights**
  (`qwen_image_control_union_2512` or `qwen_image_control_union`) present on the
  server — see `config/models.json` / `download_models.sh`. Without them, pick a
  plain `qwen_image*` model (control map is ignored).
- Targets **Blender 4.2+** and is validated on **5.1**. The compositor is rebuilt and
  torn down per render, and all scene/render/compositor settings are restored
  afterward, so your scene is left untouched.
- **OpenPose rig layer:** create a view layer that renders only your OpenPose
  skeleton rig, then select it under *Control ▸ OpenPose ▸ Rig Layer*. Leave it blank
  to use FUK's estimator instead (plain OpenPose only — *Depth + OpenPose* requires it).
- Normal-map encoding (`n*0.5+0.5`) is a first pass; normal space may need tuning per
  scene.
