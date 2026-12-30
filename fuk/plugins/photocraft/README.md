# PhotoCraft bridge

Moves images between FUK and [PhotoCraft](https://getartcraft.com/apps), ArtCraft's
MIT/Apache image editor:

- **Pull:** a document's composite, one of its layers, a selection or `_mask`, or its
  `@` entity layers, into the Image tab's inputs. Stills and masks for the Video tab too.
- **Place:** any FUK result or history entry back into the document as a new layer.
- **Depth:** a depth map of the composite, placed back as a layer for slap comps.
- **Panel and hotkeys:** generate from inside PhotoCraft, like the Blender add-on.
  A small FUK window sits beside PhotoCraft, keys in PhotoCraft start runs, the
  diffusion preview forms on a layer, and the result lands as a layer.

PhotoCraft has no in-app plugin API and can't call out to other programs, so the
controls live in the FUK web UI. The FUK server drives PhotoCraft over its
control channel.

| Piece | Where |
|---|---|
| Control-channel client, ORA reader, image helpers | `fuk/ui/photocraft_bridge.py` |
| Routes (`/api/photocraft/*`) | `fuk/ui/photocraft_endpoints.py` |
| Panel runs, hotkey watcher, routes (`/api/photocraft/session/*`) | `fuk/ui/photocraft_session.py` |
| Web UI | `ui/src/components/PhotoCraft{Card,Button}.jsx`, `ui/src/utils/photocraftApi.js`, buttons in `ImageTab.jsx` and `GenerationHistory.jsx` |
| Pop-out panel (`/photocraft`) | `ui/src/photocraft/PhotoCraftPanel.jsx` |
| Launcher | `launch_photocraft.sh` |
| Self-check against the real app | `pc_probe.py` |
| Tests (fake PhotoCraft) | `tests/test_photocraft_panel.py`, `fuk/testing/test_photocraft_bridge.py` |

## Setup

PhotoCraft is installed as the Flatpak `ai.storyteller.photocraft`. Start it with
the launcher. You can also use **Launch PhotoCraft** on the Image tab's PhotoCraft
card, which runs the same script.

```sh
fuk/plugins/photocraft/launch_photocraft.sh            # this launch only
fuk/plugins/photocraft/launch_photocraft.sh --persist  # also: flatpak override --share=network
```

The launcher adds three things a plain `flatpak run` doesn't have:

- **`--share=network`.** Without it the sandbox gets its own network namespace, and
  the control port (`127.0.0.1:47823`) is invisible to FUK.
- **`--present-mode mailbox`.** Control requests run on PhotoCraft's frame loop. Under
  the default vsync present mode, a hidden window stops drawing, so requests queue
  up and time out after 60 s ("bring its window into view"). If it happens anyway,
  bring the window into view and retry.
- **The control token and automation roots.** Everything is exchanged through
  `<Pictures>/fuk_photocraft/exchange/`, with the token in `control.token` (0600).
  The sandbox already sees the Pictures folder, at the same absolute path.

Config lives in `defaults.json → tools.photocraft`:

| Key | Meaning |
|---|---|
| `port` | Control port. |
| `root` | Exchange root. Empty means `<Pictures>/fuk_photocraft`. |
| `app_id` | Flatpak app id. |
| `max_pull_side` | Default 2048. Pulls are downscaled to this size so a 6K document doesn't become a 6K generation. Placing a result scales it back up to the document size. |
| `watch` | Default true. Listen for the FUK hotkeys in PhotoCraft (the panel can switch it off). |
| `watch_interval` | Default 0.75 s. How often the server looks for a hotkey press. |
| `keys` | The keys **Install PhotoCraft actions** binds. Default `{"generate": "F9", "preview": "Shift+F9", "cancel": "F10"}`. |

## Layer conventions

| Layer | Used for |
|---|---|
| `@<prompt>` (e.g. `@a red car`) | One EliGen entity. Its painted pixels (alpha, or luminance if the layer is opaque) are the region. The layer nearest the top of the Layers panel becomes entity 01. Hidden or visible both work. |
| `_mask` | Inpaint mask when there's no selection. White or painted means repaint. |
| `_ref`, `_ref2`, `_ref container` | Panel runs: a reference picture for an edit model (Qwen Edit, Qwen-Image 2.1, FLUX.2). The document is image 1, the first `_ref` layer image 2, and so on, in edit and inpaint runs alike. Order is by the number in the name, then top to bottom; the panel lists which is which. In the prompt, write either `image 2` or the layer's name: names are sent as their image number. The layer is sent cropped to its pixels, not as part of the canvas, so keep it large: it may be hidden and may hang off the canvas. A layer mask is applied. |
| `_mask door` + `_ref door` | A separate edit, "door", so one document can hold several. It gets its own mask, references (`_ref door`, `_ref2 door`) and prompt; choose it under **Edit** in the panel. `_mask2` works too, and takes a plain `_ref2`. References no edit claims go to the main edit. |
| a selection | Inpaint mask. A selection wins over `_mask`. |

`@` and `_` layers are always left out of the composite FUK receives. The bridge
hides them in a scratch copy, so your document isn't changed. Layers inside
groups are read too, including `@` layers.

## What each action does

- **From PhotoCraft (control/edit input):** a menu with Composite, Active layer, or any
  layer. The result goes into `control_image_paths`.
- **From PhotoCraft (inpaint):** sets the composite as the inpaint image and the
  selection or `_mask` as its mask, in one step. "Mask from PhotoCraft" fills only the
  mask.
- **From PhotoCraft (Video tab):** the same menu under Start Image, End Image and each
  LTX keyframe. Pulling a layer lets one document hold several frames of a shot.
  Video inpaint has "Mask from PhotoCraft": the still mask covers every frame, and the
  document must have the clip's proportions, so paint it on a frame of the clip.
- **@ layers → EliGen:** writes `import_###/eligen/NN_<prompt>.png` and switches the tab
  to the EliGen model with that folder as `eligen_source`. The server sizes the
  generation from the mask folder, a fix added with this bridge.
- **Depth → layer:**
  - Runs Depth Anything 3 (`da3_mono_large`, Apache-2.0) on the composite.
    Non-commercial depth models are refused.
  - Normalises FUK's raw Z buffer itself, min–max with near = white, so the result
    is deterministic and doesn't depend on how the model writes its display PNG.
  - Places the result as `FUK depth preprocess_depth_NNN`.
  - In an 8-bit document the layer has 256 levels. Pick "+ 16-bit doc" or
    "+ 32-bit EXR doc" to also open the full-precision map as its own document.
  - `depth16.png` and `depth.exr` stay in the history entry, which also works as a
    control map.
- **→ PhotoCraft** (result preview, history entries): places the image as
  `FUK img_gen_012 s1234` (generations) or `FUK <entry> <file>` (everything else).
  It is aligned to the canvas and scaled back to the document size when only scale or
  rounding to multiples of 16 differs.

Pulls never start a generation. Each one creates an `import_###` history entry
(a copy, since the exchange folder is reused), and you press Generate.

## Panel and hotkeys

**Pop-out panel** on the PhotoCraft card opens `/photocraft`, a narrow window
to keep beside PhotoCraft. It is served by FUK on FUK's own port
(`http://127.0.0.1:8000/photocraft` by default, `http://localhost:3000/photocraft`
under `fuk dev`), so it can be bookmarked. It holds the prompt, negative, model, seed,
steps/CFG, input mode, the diffusion preview toggle, Generate, Quick Preview,
Cancel and Save to History. **Install PhotoCraft actions** adds an action set
`FUK` to PhotoCraft's Actions panel and binds its keys:

| Key | Action |
|---|---|
| F9 | FUK Generate |
| Shift+F9 | FUK Quick Preview (smaller, fewer steps; not kept unless you save it) |
| F10 | FUK Cancel |

A key PhotoCraft already uses for a command is left unbound and reported
(F2–F7 and F12 are taken). Rebind in PhotoCraft's Keyboard Shortcuts, or set
`keys` in the config and reinstall.

**A run:**
1. The active document is exported. The input follows the input mode. **Auto**
   picks EliGen when there are `@` layers, inpaint when there is a selection
   or a `_mask` layer, and otherwise the composite as control, each only if
   the model supports it.
2. The generation uses the prompt and settings of the shot open in FUK, from
   that model's slot (`tabs.image.modelSettings[<model>]`, the same slot the
   Image tab uses). The panel's own options live in `tabs.image.photocraft`.
   The Image tab's active model is never changed.
3. With diffusion preview on, each preview frame replaces a `_fuk_preview`
   layer. At the end, history is taken back to before the first frame,
   provided you didn't edit meanwhile, so the preview leaves no undo steps.
4. The result lands as a layer `FUK img_gen_012 s1234`. An inpaint result has the
   selection or `_mask`, with its soft edge, as its layer mask: only the edit covers
   your picture, and the rest of the document stays at its own resolution. The layer
   holds the model's whole picture, so paint on the mask to show more or less of it.
   (Turning off the Image tab's keep-the-original option for that model places it unmasked.)
   A full run keeps its
   history entry (with `source.png`, the inputs and a `photocraft` block in
   its metadata) and writes the seed back to the shot. A quick preview is
   parked until **Save preview to History** or the next run.

**Mask reach** lets the model work that many pixels past the mask (32 by default). What
it really changed there joins the layer's mask and the rest stays yours, so a rough
mask settles on the picture's own edges. Set it to 0 to keep strictly to the paint.
**Feather** is the Image tab's Mask Feather.

**Several edits in one document.** Each `_mask <name>` layer adds an entry to the
panel's **Edit** menu. The hotkeys run the chosen one. A named edit ignores the
selection. Edits run on the picture as it stands, so earlier results are included,
and each result layer ends with its edit's name. Prompts are kept per edit name in
the shot, not in the document.

**Another take of a result.** Select a `FUK img_gen_012 s1234` layer and press
**Re-run**. The panel loads that run's prompt, seed, model and LoRAs, and runs use the
picture, mask and references saved in its History entry, not the document as it
is now. A new take lands above the old one, which is hidden, so you can switch
between them. **Stop** brings back your own settings. The start of the layer's name is
the link to its entry: rename after it, not over it. A quick preview can be run
again once it is saved to History.

A result goes above the active layer, or on top of the picture when the active
layer is a `_` or `@` one.

Notices in PhotoCraft say when a run starts, finishes or fails.

**How the hotkeys work.** PhotoCraft actions can only run PhotoCraft
commands, so each FUK action is one step,
`history.newSnapshot {"name": "fuk:<verb>"}`. A snapshot isn't a history state,
so pressing the key adds no undo step and doesn't mark the document modified.
A watcher thread in the FUK server polls `document.inspect` on the active
document, deletes the snapshot and starts the run. All of this is on the
server, so the hotkeys work with the panel closed.

**Shot edits from outside the browser.** The panel and seed write-back change
the shot file on the server (`project_endpoints.patch_shot_file`, which counts
them per file). The web UI polls `/api/project/external-edits` and merges a
change in three ways against what it last saved. Its saves send
`?known_edits=N`, and the server refuses a stale one with 409, so an autosave
can't write a panel edit away.

Runs follow the shot open in FUK. The server has one current shot, and it
decides the cache folder.

## Probe notes (PhotoCraft 0.16, desktop control server)

The protocol docs describe the headless `photocraft-cli serve` server too, and
the desktop app supports much less. What the bridge relies on (re-check with
`pc_probe.py` after a PhotoCraft update):

- **Unavailable on the desktop server:**
  - no `doc.*` methods (`doc.inspect`, `doc.place`, `doc.exportLayers`, `doc.render`
    all return "unknown method")
  - engine commands that take a path or load profiles are refused (`file.saveACopy`,
    `layer.exportAs`, `image.mode.*`), so the bridge **can't change a document's bit
    depth**
- **File I/O:** only `app.open {path}` and `app.save {path}`, with paths relative to the
  automation roots. `app.save` **re-targets** the document it saves, so the bridge
  only saves an `image.duplicate` copy.
- **Duplicates don't keep the selection (0.24.6; they did in 0.16).** The bridge
  loads it into the copy with `select.loadSelection {channel: "selection",
  document: <original>}`, which leaves the original untouched. It then fills it
  white on a `_fuk_selection` layer, and that is how the selection reaches FUK.
- **Saved `.ora` files carry everything needed:**
  - layers listed top-first, trimmed, with offsets
  - hidden layers included
  - `mergedimage.png` as the visible composite
- **Bit depth on import:** `layer.copyToDocument {document, source, layers, name}` keeps
  position and bit depth up to the destination's depth. A 16-bit layer copied into an
  8-bit document is quantised.
- **Commands:** `layer.list` is top-down with `bounds: [x, y, w, h]`. The
  `engine.commands` filter parameter is ignored.
- **Closing:** `file.close` closes a modified document without asking.

Added for the panel (PhotoCraft 0.24.6):

- **Actions:** `actions.newSet`, `actions.record` + `actions.stop` (an empty
  action), `actions.insert {action, id, params}`. Playing one runs its steps on
  the active document.
- **Keys for actions:** no command binds them (`edit.keyboardShortcuts` refuses
  action ids). They are prefs: `prefs.set {path: "shortcuts", value:
  {"actions.play:<name>": "F9"}}`, removed with `prefs.reset
  {path: "shortcuts.actions.play:<name>"}`. `edit.keyboardShortcuts {list: true}`
  shows which keys commands hold.
- **Snapshots:** `history.newSnapshot` adds no history state and leaves
  `revision` unchanged. `history.deleteSnapshot {snapshot: id}` removes it.
- **Preview layer:** placing a frame takes about 0.6 s at 2048 px.
  `history.selectState` back to an earlier state, followed by any edit, drops
  the states after it.
- **Notices:** `ui.notice.post {title, lines, tone}` shows a card. It can't be
  dismissed by automation.
- **Every export shows "Saved document.ora with 1 warning".** The warning is
  that metadata isn't saved to OpenRaster. It can't be suppressed; the existing
  pulls show it too.
- **Latency:** each call waits for a frame, about 47 ms. A run makes a few dozen.

## Security

The control port is bound to loopback and needs the 256-bit token, which is in a
0600 file. Network access is only shared with PhotoCraft instances the launcher
starts, unless you used `--persist`.
