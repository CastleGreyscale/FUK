# Changelog

All notable changes to FUK. Releases are tagged `vX.Y.Z`; the release workflow
publishes the section for that version as the GitHub release notes.

## [Unreleased]

### Added
- **FUK makes room on the GPU.** WTF's AI (search and transcripts), DAMMIT and Ollama keep models loaded between uses, several GB that a pipeline may need. FUK now asks them to unload before anything here uses the GPU: generations, post-processing, layers, exports, the dataset builder and LoRA training. The models load again when next needed, and Ollama models running on the CPU stay. `/health` also says `gpu_busy`, so WTF's indexing and transcribing wait until FUK is done. Generations and post-processing on a pod leave the others alone.
- **Two jobs at once: one on this machine, one on the pod.** Start a pod video, then carry on with local work in any tab.
  - **Job strip** above the tabs: each running job with its step, progress and time. Click one for its popup and console, or cancel it there. It is hidden when nothing runs.
  - **A link to the result.** A job that ends while you are on another shot or tab stays in the strip as *Open result*. Click it to go to its shot and tab with the result showing, or dismiss it with the X. It still works hours later, as long as FUK hasn't been restarted. A failed job links to its console.
  - **Run in background** (or Esc) on the generation popup hides it and leaves the job running. Shift+Esc still cancels.
  - **Alerts:** a message and a sound when a job finishes or fails, on any tab. A batch alerts once, at its end. The speaker button turns the sound off.
  - **One job per place.** While this machine or the pod is busy, Generate for it is disabled and says what is running. Blender, PhotoCraft and WTF get the same answer, so two jobs can't run into each other on one GPU. Pod jobs now also run during local LoRA training.

- **Reference layers in the PhotoCraft panel.** Name a layer `_ref` (then `_ref2`, `_ref3`) and an edit model gets it as image 2, 3 and so on, next to the document as image 1. It works in edit and inpaint runs, and the panel lists which layer is which image. The prompt can say `_ref` or `image 2`. A **Layer names** legend in the panel explains `_ref`, `_mask`, `@` and the rest.

- **Inpaint results land in PhotoCraft with a layer mask.** The panel's selection or `_mask`, soft edge included, becomes the result layer's mask, so only the edit covers your picture and you can paint the mask wider or tighter. It is one undo step and leaves your selection alone.

- **Several edits in one PhotoCraft document.** `_mask door` and `_ref door` make an edit called "door" with its own prompt. Pick it under Edit in the panel; F9 runs it.
- **Re-run a result layer.** Select a FUK layer in PhotoCraft and press Re-run: the panel loads its prompt, seed, model, mask and references. The new take lands above the old one, which is hidden, so you can switch between them.

- **Mask reach in the PhotoCraft panel.** An inpaint may now work a little past a rough mask, and only what really changed there is kept, so the edge follows the picture and no fringe of the old background is left. 0 keeps strictly to the mask. Mask feather is in the panel too.

- **LTX control videos get Union Control by themselves.** Load a depth, canny or pose clip in the Video tab with no in-context LoRA and `IC_Union_Control` is added to the job, here or on a pod. Without one LTX mostly ignored the clip, yet used far more VRAM. The LoRA list shows it before you generate; Edit makes it a normal row to change its strength or bypass it. Any other IC-LoRA you add is used instead.
  - **Two-Stage Sampling turns on with it**, whether FUK or you added it. In one stage it could leave small blocky patches at 1080p; two-stage had none in our test and took under half the time. Untick Two-Stage to go back to one stage.

- **Pick a shot in the PhotoCraft panel.** The panel can stay on one shot while FUK has another open, so you can keep painting on a still while a video runs. Follow FUK, the default, works as before.

- **Pull from PhotoCraft in the Video tab.** Start Image, End Image and each LTX keyframe can take the open document or one of its layers. Video inpaint can take its mask from the selection or a `_mask` layer.

- **Keyframes on any frame for MiniMax-H3 (FL2VA and Control).** As with LTX: add images in the Video tab and give each one its frame, or move the End Image off the last frame. Start and End Image stay optional.

- **First and last frame with a reference video (MiniMax-H3 Ref2VA).** Put a Start and End Image next to the Reference Video, and its motion or effect is applied between your frames. Say in the prompt what to take from the clip, for example `<Video 1>: only the reveal effect and its timing`. The tab lists what the prompt calls each input. Either frame also works alone.
  - **The Reference Image has its own slot now.** In the API it is `reference_image_path`; `image_path` is the first frame on this model too.

- **Manage the pod's models from the Models tab.** While a pod is connected, the **Pod** button at the top of Utilities → Models shows what is on its volume and how much room is left. Download and delete there as you do on this machine, to swap one model for another. Deleting waits until the pod has no job running, and says when a model is on the pod's prefetch list and would be downloaded again.

- **Model downloads check for room first.** A model that won't fit is refused with how much it needs and how much is free, in the Models panel, on a pod job and next to the pod's prefetch list. Other downloads that are still running count too.

### Changed
- Image, Video and Post-Processors settings stay editable while a job runs.
- Restart asks first when jobs are running, and Evict is disabled during a local job.

### Fixed
- Layers: coming back to the tab shows the first generated layer again, not the source.
- Layers and Export: a job that ended after you switched shots put its result in the shot you had open.
- A disk that filled up during a model download could freeze that download until FUK was restarted, even after making room. Downloads now run in their own process and stop at 1 GB free, deleting their unfinished files.
- Downloads that were cut off left files behind, 42 GB in one case, that nothing reused or deleted. FUK clears them out when it next downloads from the same repo, and a pod does it at every start.
- The same model could download twice at once, for example from the pod's prefetch and a job. The second request now follows the first, and downloads that share a file take turns.
- LTX: long 1080p clips with a control video need less VRAM. The model's feed-forward step now runs in slices above 43,000 tokens (just over 1920x1088 at 161 frames), which takes 3.5 GB off it at the same speed. Smaller jobs are unchanged; larger ones differ slightly from before with the same seed.
- Jobs that read or save a video clip could hang for good while starting ffmpeg. That could also leave a frozen copy of the server behind after you closed FUK, holding its port and up to 67 GB of RAM until it was force-killed.
- A job that runs out of memory gives its VRAM back straight away. It used to stay reserved, about 17 GB after a long LTX video, until the next job or Evict, so other apps on the GPU had no room.
- SeedVR2 upscale and SDR to HDR now unload FUK's cached models first, as they were always meant to. A model loaded with offloading off could take most of the card from them. The next generation loads its model again.
- Qwen images: when the final decode runs out of memory, the tiled second try now starts with that memory free.
- PhotoCraft panel: switching the seed to Fixed takes the selected result layer's seed, or the last run's. With an empty seed box it used to pick a random one.
- PhotoCraft panel: a result no longer lands underneath the picture when a `_ref` or `_mask` layer at the bottom is selected.
- PhotoCraft panel: inpainting with an edit model (Qwen Edit, FLUX.2) now shows the model the document. It used to repaint the mask without seeing the scene around it.
- Qwen Edit and FLUX.2: a second or third edit image is no longer stretched to the output's shape. It keeps its own aspect ratio.
- Switching tabs no longer drops the rest of a batch, and switching shots no longer moves a running job's or batch's output to the other shot.
- Upscale, preprocess, interpolation, layers and EXR export no longer freeze the rest of the UI while they run.
- Cancelling a batch just as an item finished could count that item twice.

## [0.1.8] - 2026-12-24

### Fixed
- **`fuk update` failed on Windows** with "Unexpected UTF-8 BOM". The Windows installer saved the install record with a byte-order mark, which `update` couldn't read. The installer now saves it without one, and `update` reads either. Installs from earlier releases: run the installer one-liner again instead of `fuk update`.

## [0.1.7] - 2026-12-24

### Added
- **Generate from inside PhotoCraft.** A Blender-style loop for the PhotoCraft bridge: you can stay in PhotoCraft from prompt to result.
  - **Pop-out panel:** a narrow FUK window beside PhotoCraft, opened from the PhotoCraft card. It has the prompt, negative, model, seed, steps/CFG, input mode, Generate, Quick Preview, Cancel and Save to History. The settings are the open shot's, in the same per-model slot the Image tab uses, and the Image tab's active model isn't changed.
  - **Hotkeys in PhotoCraft:** **Install PhotoCraft actions** adds a FUK action set and binds F9 (Generate), Shift+F9 (Quick Preview) and F10 (Cancel). Keys PhotoCraft already uses are left alone and reported. A key press adds no undo step, and the hotkeys work with the panel closed.
  - **Input from the document:** Auto picks EliGen for `@` layers, inpaint for a selection or `_mask`, and otherwise the composite as control, depending on what the model supports.
  - **Diffusion preview:** the image forms on a `_fuk_preview` layer, which is then rewound out of the document's history.
  - **Result:** the result lands as a layer. Notices in PhotoCraft report start, finish and failure.
  - **Shot edits from the panel** (and seeds written back after a run) appear in an open Image tab within a few seconds. They are merged with edits made there, and autosave can't overwrite them.

- **Video inpainting.** The Video tab's new **Inpaint** toggle repaints a masked area of a clip across every frame: burned-in subtitles, a logo, a rig. It works with LTX-2.5 and Wan VACE.
  - **LTX** uses Lightricks' In/Outpainting IC-LoRA, which is added automatically. The LoRA (`Lightricks/LTX-2.3-22b-IC-LoRA-In-Outpainting`, 1.3 GB) is gated: accept its terms on Hugging Face before the first download. It runs two-stage, as Lightricks do. On a 4090, a 5-second 1080p subtitle fix takes about 7 minutes.
  - **VACE** works, but at 40 steps it is about 12× slower than LTX on the same clip, and its fills are softer.
  - **Mask:** paint one over the clip with the Image tab's mask painter, which now has a scrub bar for checking every frame. Or load a mask image, or a mask video for something that moves. White is repainted.
  - **Box tool:** the mask painter, in both tabs, has a new **Box** tool (R) for dragging a rectangle.
  - **Detail:** only the area around the mask goes to the model. **Full detail** (on by default) upscales that area to the model's full resolution, so a thin mask gets real texture rather than a guess.
  - **Long clips** run in overlapping windows, each continuing from the last, with the overlap crossfaded.
  - **Output:** the repaint is blended back with a Laplacian pyramid. Pixels away from the mask, and the soundtrack, stay the source's own, in the source's colour matrix and range. An optional ProRes 422 HQ `.mov` master is written beside the mp4.
  - **Testing a range:** Start and Length process just part of a clip.
  - **Prompt:** describe what belongs in the masked area, not the edit. With "remove subtitles", LTX painted a licence plate full of letters into a grille. Leave Mood off as well.

### Fixed
- **Windows: FUK starts again when Smart App Control blocks its Python.** Smart App Control can block a venv's `python.exe` that ran fine before ("An Application Control policy has blocked this file"), and keep blocking it for a while. The `fuk` launcher now checks that Python starts. If it doesn't, the launcher writes fresh copies of the Python files so Windows checks them again. If Windows still blocks it, the launcher says why and what to try, and waits for a key press so a Start Menu window doesn't close before you can read it. Installs get the new launcher with their next update.
- **MiniMax-H3 crashed at FP8 precision**, the video default, with "mat2 is on cpu". H3's NF4 checkpoints wrap each block layer in DiffSynth's quantized offload wrapper, and FP8 compute was replacing the wrapper's forward, which is what moves the layer to the GPU. FP8 now hooks the 4-bit layer inside instead: it dequantizes the weight and runs the FP8 matmul. H3 Control at FP8 runs about 5% faster than bf16 (3.65 vs 3.85 s/step on a 4090) and looks the same (36.9 dB). Any other linear with a forward of its own is now left in bf16 rather than hooked.
- **Inpaint from a PhotoCraft selection masked the whole canvas** on PhotoCraft 0.24. Duplicated documents no longer keep the selection, so the bridge now loads it into its scratch copy.

### Changed
- **Normals now come from Lotus-D by default.** Lotus-D predicts surface normals from the image in one deterministic pass, instead of differentiating a depth map. Depth-derived normals turned any shape error in the depth into the normals: on the passesdemo3 test frame, a lit backdrop came out as a fold, and wallpaper stripes as ribs. With Lotus, a flat wall's spread dropped from 29° to 11°. Hands, mugs and glass hold together, and outlines no longer speckle.
  - **Layers tab:** a new **Method** setting (Lotus-D or From depth) and, for Lotus, **Resolution** (768, 1024 by default, or 1536). 1536 gives more detail and smoother fur, but can invent facial features; at 1536, eyes looking down came out open. Depth model and Camera FOV now show only for From depth.
  - **Older projects** switch to Lotus when opened, because From depth was the only option before. Pick it again to keep it; the choice is saved with the project. A `defaults.json` with the old template value `"method": "depth_gradient"` also gets Lotus.
  - **Video** runs Lotus frame by frame, then the same motion-aware temporal filter as before (the Temporal Smoothing setting).
  - **Weights** (about 4.1 GB) download on first use, or from the Models panel's new Lotus-D card, so a pod can prefetch them with `tool:lotus_normals`. Lotus runs in fp16 on the GPU: 3–5 GB of VRAM, under a second a frame on a 4090. fp16 matched fp32 to within 0.05° on average.
  - **Licence:** Apache-2.0 weights and code, on Stable Diffusion 2 (CreativeML Open RAIL++-M: commercial use allowed, with its use restrictions).
- **DiffSynth-Studio 2.2.5** (was 2.1.9). Models load faster from disk and use less RAM.
  - **Loading:** a first load from disk is about 1.3–1.4× faster (Wan 2.2 I2V 40 → 30 s, Qwen-Image-2.1 12 → 9 s on a 980 Pro). A reload of a model still in the OS file cache can take a few seconds longer (Wan 8 → 11 s).
  - **RAM:** Wan with FP8 weights peaks about 18 GB lower while loading and generating.
  - **Qwen fixes from upstream:** Qwen-Image-Edit results no longer depend on what ran before in the session, and Qwen-Image-2.1 no longer slows down over a long session.
  - **Same output:** with the same seed, Qwen-Image-2.1, Qwen-Image-Edit, LTX-2.5 and Wan I2V render identically. Wan VACE with a control clip longer than the shot differs slightly, because the clip is now trimmed to the shot length.
  - **Attention:** SageAttention stays the default. Upstream dropped it from its automatic choice, which would have quietly moved every model to slower PyTorch attention. Qwen-Image (including Edit, Control-Union and EliGen) and Krea 2 keep PyTorch attention, as before: Qwen-Image on SageAttention renders black frames. `fuk run --no-sage` and `--attention` work as before, and Wan's log now reports the kernel that really ran.
  - **LoRA training** now ramps the learning rate up over the first 5 steps, so a new LoRA differs slightly from one trained on the same data before.
  - **Installs** gain one small dependency, `entropack`.

## [0.1.6] - 2026-12-12

### Added
- **TRELLIS.2 in the 3D tab.** TRELLIS.2-4B turns one image into a mesh with a full PBR material (base colour with alpha, plus a metallic/roughness texture) at up to 1536³. It writes GLB or OBJ; TRELLIS stays for splat PLYs. Settings: resolution (512/1024/1536), face target, and texture size up to 4096. The viewer shows real metallic and roughness. It installs into its own environment, so it can't break TRELLIS: opt in with `FUK_INSTALL_TRELLIS2_ENV=1 ./setup.sh`. Its image encoder (DINOv3) is gated on Hugging Face, and the installer explains how to get access. Background removal uses the MIT-licensed BiRefNet. On a 4090: about 5 minutes for a first 1024 run, 3.3 GB VRAM in low-VRAM mode.
- **Blender video with LTX-2.5 and MiniMax-H3 Control.** The add-on's video panel now offers four models: Wan VACE, Wan Animate, MiniMax-H3 Control and LTX-2.5. The last two make audio too. LTX reads the control clip through an IC-LoRA: **Union Control** (pose, depth and canny from the Control pass) or **Layout-To-Render** (a Workbench playblast, for sets, props and camera). Steps and CFG are kept per model in the shot, and the frame count is trimmed to each model's grid.
- **Run on pod for the LoRA Dataset Builder and LoRA training.** Both get the "Run on pod" checkbox that Video and Postprocess have.
  - **Dataset Builder:** the set is planned here and generated on the pod, and each image comes back as soon as it's done. Reruns from curation can go to the pod too. Approving and exporting stay local.
  - **Training:** the Train step runs on the pod. The pod downloads any weights it's missing, and checkpoints come back every two minutes and at the end. Your GPU stays free. If FUK restarts mid-run, it picks the pod run back up. Captioning and control images still run locally.
  - The auto-stop, the "pod is busy" check and the pod's own safety net count training and dataset builds. They won't stop a pod mid-run or before its images and checkpoints are back.
  - Dataset builds on a pod need the 0.1.6 pod image.
- **Strict (tag-ready) describe.** With a focus set, Describe & Tag now describes only that element, the way a tag needs it. It works out what kind of tag the focus is (face, eyes, iris, hair, skin, makeup, expression, pose, wardrobe, lighting, setting, camera, colour, or a prop/subject) and leaves out what other tags or the scene supply. No subject tag gets a backdrop or lighting, so it won't pull a studio look into every scene. A face tag leaves out hair, makeup, eye colour and freckles. A lighting tag describes only the light, not the head angle, skin or hair. If anything excluded slips through, a quick text-only pass removes it, and anything left is listed under the result. On by default; untick **Strict** for the old behaviour. New focus chips: Face, Eyes, Hair, Skin, Makeup, Expression, Pose.
- **Prompt length readout.** The prompt panel counts text-encoder tokens against the selected model's limits. It warns past the length the model was trained on (Qwen-Image: 512) and past the point where the pipeline silently drops the rest (FLUX.2, Krea 2, Wan: about 500).
- **Two-stage control options.** For control runs over the pixel budget:
  - **Drop control LoRA for the full-res refine** (on by default) takes the Control-Union LoRA off for the full-resolution refine, so it stops pulling skin and faces toward the older model's look.
  - **Apply my LoRAs in the refine only** (off by default) holds style and character LoRAs out of stage 1, so they can't drown out the pose.
  - **Refine Strength** is now kept between 0.05 and 0.95.

  The Blender add-on sends all three.
- **Slots build the prompt in order.** Compile now places each chip from the Slots picker by its tag's category: framing, then setting/location, then your text with the character, wardrobe and prop tags, then lighting. Style tags still go into the trailing "Style:" sentence. Lighting sits straight after the subject, so it reads as light falling on them instead of on a separate background. Chips go in as live `#markers`, like typed ones.
- **"Subject unlit" warning.** The prompt panel flags a prompt that has a person (a character or wardrobe tag) and a scene around them, but no lighting tag and no sentence putting light on their face, hair or body. That prompt renders the person evenly lit on top of a lit set. A bare character study with no scene stays quiet. The check costs under a millisecond and runs with the existing resolve. Generations record it in their metadata as `prompt_slot_warnings`.
- **Expand lights the subject.** The LLM refine is now told to put the subject in the scene and to light them with the scene's own sources, saying where each light falls on the face, hair and body and where their shadow lands. When the draft has the gap above, Expand is told about it.
- **Expand lights the costume too, and keeps it short.** Clothing, fur, props and skin get the scene's light colour, so white fur goes amber on the lamp side and pink-red on the red side instead of staying catalogue white. Wardrobe stays inside the subject sentence in about 40 words, lighting comes straight after the subject, and the prompt is held to a word budget from the model's token limit (about 300 words for Qwen-Image).
- **"Light buried" warning.** Flags a prompt whose lighting starts past two thirds of what the model handles well (about token 341 of Qwen-Image's 512). That's where it stops counting: in our dark-room test, lighting from about token 300 integrated and from about token 425 went flat, after a long wardrobe paragraph pushed it back.
- **Prompt helpers can run on the CPU.** A new `llm` section in `defaults.json` gives Expand and the strict-describe cleanup pass their own text model. With `"text_device": "cpu"` it runs in RAM (`num_gpu=0`), stays loaded between calls, never touches VRAM, and is allowed while LoRA training holds the GPU. A mixture-of-experts model fits best, e.g. `qwen3:30b-a3b-instruct-2507-q4_K_M` (~19 GB of RAM). Off by default: describe and the LoRA captioner still use the vision model. `/api/llm/health` reports the text model.

### Changed
- **Searchable Prefetch list.** The Pod panel's Prefetch field is now a picker. Picked models show as chips with their type and download size, and × removes one. The search box lists everything on click and matches every word you type against names, aliases and descriptions, e.g. "qwen edit" or "upscale". Your saved list carries over.
- **Wardrobe describe drops the catalogue voice.** Strict describe for clothing now asks for the clothes as worn, in about 40 words, with visible wear instead of "condition". It removes product-listing wording ("pristine", "all items feature…", "no visible fasteners", things carried or held), which pulled catalogue light into the scene.

### Fixed
- **RunPod image.** The image is down from 29.9 GB to 18.9 GB: uv's download cache is no longer baked in. On a fresh volume, outputs and UI data now land in `/workspace/fuk` instead of under the pod's home folder. Restarting services over SSH now stops and restarts the frontend too.
- Blender depth passes for control are normalised as inverse depth, which matches the depth estimators the control model was trained on. A distant ground plane no longer flattens everything near the camera into near-white.

## [0.1.5] - 2026-12-09

### Added
- **Send to DAMMIT.** Clips with audio (LTX-2.5, MiniMax-H3) get a DAMMIT button in the history. It opens the clip in DAMMIT's Match tab, ready to match its sounds against your library. DAMMIT's mix comes back beside the clip, and the gallery's large view switches between the **Original** and the **DAMMIT mix**.
- Opening a project shares its render folder with DAMMIT (in `cuss.toml`), so DAMMIT lists renders made inside projects too.
- **SDR → HDR takes stills.** Drop a PNG, JPEG, TIFF or WebP on Postprocess → SDR → HDR and get one half-float EXR (ACEScg, Linear Rec.709 or ACEScct) plus a tonemapped PNG preview. Odd image sizes are kept. EXIF rotation and ICC profiles are honoured. A 1277×541 still takes about 45 s and 4.6 GB of VRAM on a 4090 once the weights are cached. EXR/HDR/DPX sources are refused, since they're already HDR.
- **HDR Result card.** After an SDR → HDR conversion (video or still), Postprocess shows what it did:
  - peak brightness, and how many stops it sits above diffuse white
  - the share of pixels brighter than 1.0
  - how much of the source was clipped, and how bright those areas came back
  - the model's midtone exposure shift
  - luminance percentiles
  - a histogram in stops, split into pixels that were clipped in the source and the rest, with a table view

  The numbers are also saved in the run's metadata.

### Changed
- Shared plumbing now comes from the [cuss](https://github.com/CastleGreyscale/cuss) repo (pinned, and shipped inside the release archive), the same code DAMMIT uses, instead of FUK's own copy. Nothing changes for users.
- A few spacing values in the Models panel and 3D views snap to the spacing scale (1–2 px).

### Fixed
- A git checkout whose environment predates the switch to the cuss repo (a pip venv) no longer fails with "No module named 'cuss'" or "No module named 'cuss.paths'". The `fuk` command imported cuss before the fallback to the vendored copy ran, and the old `cuss/` folder's leftover `__pycache__` was mistaken for the package. Run `fuk vendor sync` once after pulling.

## [0.1.4] - 2026-12-07

### Fixed
- **Restart button on Windows:** it used to hang. The server restarted itself with `os.execv`, which on Windows starts a new process and exits the old one, so `fuk run` followed the old one out and the new one shut down with it. The server now asks `fuk run` / `fuk dev` for a fresh process, which works the same on every OS.
- **Windows launcher:** `fuk` now runs `python -m fuk.cli` instead of the generated `fuk.exe`, which Windows Smart App Control can block.
- `fuk run` stops in order on Ctrl+Break (Windows), as it already did on Ctrl+C and SIGTERM.

## [0.1.3] - 2026-12-07

### Fixed
- **Windows installer:** a failure no longer closes the PowerShell window. Run with `irm | iex`, the installer used to `exit` on any error, which closed the window before the message could be read. The error, the failing step and a log path (`%TEMP%\fuk-install.log`) now stay on screen. uv's own installer runs separately so it can't close the window either, and the NVIDIA driver check can't trip Windows PowerShell 5.1 any more.

## [0.1.2] - 2026-12-07

### Changed
- **A tighter, flatter UI** in the style of a compositing app: neutral dark grays, the viewport surround just above black so frame edges stay visible, 12px text, compact controls, square corners and card groups with a header strip. Every panel and control is where it was.
- The footer tabs stay at the exact centre of the window on every tab. On narrower windows, the inactive tabs shrink to their icons.
- Inter is bundled with the UI, so text looks the same on every machine.
- Spacing follows one scale throughout.

### Added
- **Prompt text size.** A slider in the prompt panel makes the prompt and negative text larger or smaller while the rest of the UI stays compact. Double-click it to reset. The default is `ui.prompt_font_px` in `defaults.json`.
- The Expanded prompt preview uses the same text size, and it grows up and to the left to fit the text, scrolling only when it runs out of room.

### Fixed
- The resolution readout and its "→ PhotoCraft" button are no longer hidden behind the prompt panel.

## [0.1.1] - 2026-12-05

### Added
- **Config updates.** `fuk setup` (and so every update) merges the new version's templates into your existing config with a three-way merge: new settings and models are added, defaults you never changed follow the new version, your changes stay, and the previous file is backed up. `fuk config update [--dry-run]` runs it by hand, and `fuk doctor` warns when a config is behind.

### Changed
- CI and releases use uv 0.13.13 and current major versions of the GitHub Actions (Node 24).

### Fixed
- `fuk … | head` no longer prints a broken-pipe traceback.

## [0.1.0] - 2026-12-05

First tagged release. The headline is installing in one command on Linux and Windows.

### Added
- **One-line installers**: `install.sh` for Linux and `install.ps1` for native Windows (no WSL, no admin). They bring their own Python via uv, pick the CUDA 13.2 or 12.6 PyTorch build from your driver, and add a `fuk` command plus a menu / Start Menu entry.
- **The `fuk` command**: `setup`, `run`, `doctor`, `models list|get`, `config show|set`, `update`, `dev`, `vendor sync|status|export`. Status commands take `--json`.
- **`fuk run`** serves the built UI and the API on one port (default 8000). No Node at runtime.
- **`fuk doctor`** checks every layer: GPU, driver vs CUDA build, CPU-only torch, SageAttention, config, models folder and disk space, downloaded models, vendor trees, UI build, ffmpeg/ffprobe, upscaler, port and Ollama. Each problem comes with its fix.
- **`fuk setup`** writes configs from `fuk/config_templates/`, sets the models folder, downloads ffmpeg (LGPL), Real-ESRGAN, RIFE and the SAM2 checkpoint. It never overwrites existing configs. Models are downloaded from Utilities → Models or `fuk models get`, never as part of setup.
- `fuk models list` shows licence notes per model. Every model ships **disabled**: enable the ones you want in Utilities → Models, where you also download them. `fuk models get <key>` enables what it downloads.
- `install/sync_templates.py` regenerates the shipped config templates from a tested live config (with personal paths stripped), so they can't fall months behind again.
- Platform folders for settings, outputs and cache (`~/.config/cuss`, `%APPDATA%\cuss`, …), shared with other CUSS apps through `cuss.toml`. Existing git-checkout layouts keep working unchanged.
- `uv.lock` resolved for Linux and Windows, plus CI (Linux + Windows) and a release workflow that test-installs the archives before publishing.

### Changed
- `setup.sh`, `start.sh` and `download_models.sh` are now thin wrappers around `fuk` (`setup.sh` remains the git-checkout path). Vendor pins moved to `fuk/vendor_manifest.toml`.
- The server port comes from `FUK_PORT` / `cuss.toml` instead of being fixed at 8000.

### Fixed
- The shipped config templates were months stale. They still defined LTX-2 19B (FUK runs LTX-2.5) and lacked every per-model `constraints` block, so new installs showed Wan-only controls (window/tile stride) on MiniMax-H3 and LTX, and were missing the `color` and `qwen21` sections.
- Windows: `install.ps1` failed to parse on Windows PowerShell 5.1 (non-ASCII characters), UI text was garbled (`â€”`; FUK now runs Python in UTF-8 mode), the Models panel crashed (`os.statvfs`), and Ctrl+C didn't stop `fuk run`.
- Depth Anything 3 fell back to V2 on clean installs: its undeclared `addict` dependency used to come in through `basicsr`.
- Fresh clones failed because `fuk/config` and `fuk/ui/data` were committed as absolute symlinks into a private folder.
- Native Windows: the server crashed at import (`os.getuid`); LoRA training stop and cleanup used `/proc` and `killpg`; `/tmp` allow-lists, `xdg-user-dir`, `posix_fadvise`, `.exe` names for the NCNN tools, and `C:\` paths in file URLs.
- Hard-coded paths into the author's home folder (`~/ai/models` and similar).
- The `cu126` torch path: `torchaudio` 2.11.1 doesn't exist on that index, so it now pins 2.11.0.

### Removed
- `basicsr`. It cannot import on torchvision ≥ 0.17, and it was the only dependency that needed `--no-build-isolation`.
