# Vendor patches

Local fixes FUK applies on top of pinned vendor source trees. `fuk vendor sync` (run by
`setup.sh` and CI) clones each vendor repo at the commit pinned in `fuk/vendor_manifest.toml`
and then replays these with `git apply`, so a fresh install gets byte-identical code to a
development machine. Release archives ship the trees already patched, so end users never
apply them. `fuk vendor status` shows whether each tree is at its pin with patches applied.

Everything else under `fuk/vendor/` is gitignored. These patches are the exception —
they are the only record of our changes, so they must stay version-controlled.

## Active patches — DiffSynth-Studio

Base commit: `7388cfb3e3e097fad41a4c657b0c6774fad8d980` (version 2.2.5, 2026-12-17).

Moved from 2.1.9 (`acf2ad2`) on 2026-12-21 for the new safetensors reader. Upstream had
touched every file we patch. 0001, 0002, 0004 and 0006 re-applied unchanged and were
regenerated for exact line numbers; 0005 was rebased by hand onto the rewritten
MiniMax-H3 ControlNet path; 0003 was dropped (see "Dropped patches").

### The 2.2.5 bump

What it brought:
- **Safetensors reader** (#1885, #1886, leak fix #1891): `core/vram/safetensors_io.py`
  reads with `pread`/`preadv` on 8 threads instead of mmap through `safe_open`.
  `DIFFSYNTH_DISK_MAP_BUFFER_SIZE` is gone; `DIFFSYNTH_SAFETENSORS_IO_THREADS`,
  `_MAX_STAGING`, `_CHUNK` and `_SEGMENT` are new. Windows has no `pread`, so there it
  falls back to single-threaded locked reads (unmeasured).
- **Qwen fixes:** Qwen-Image-Edit RoPE caching no longer depends on earlier runs
  (#1808), the Qwen-Image-2.1 text encoder no longer stacks a forward hook per call
  (#1750), and `QwenImageVAE` honours `tiled` (#1720).
- **New base dependency:** `entropack>=0.1.7` (pure Python, torch>=2.10).
- **Training:** `--warm_up_steps` (default 5, a linear LR ramp), `--min_pixels`, JSON
  `--quant_options`. LoRAs trained now differ slightly from 2.1.9 ones.

What it broke, and how FUK handles it:
- **Attention.** Every DiT now goes through `diffsynth.core.attention`, and SageAttention
  left the automatic choice (#1802). FUK ships sage and no flash-attn, so everything
  would have fallen to SDPA, and Wan's old availability flags (which FUK read and
  logged) no longer mean anything. `fuk/core/attention_impl.py` puts sage back as the
  default, except for Qwen-Image's and Krea 2's DiTs: at 2.1.9 they had their own
  attention code and ran SDPA, and Qwen-Image on sage renders **solid black** (Edit-2511,
  measured). An explicit `DIFFSYNTH_ATTENTION_IMPLEMENTATION` (`--no-sage`,
  `--attention`) still wins.
- **Deep copies of 1 GB slabs.** The reader packs up to 1 GB of tensors into one slab
  and hands out views. VRAM management deep-copies an offloaded layer for every
  forward that cannot be prepared on the GPU, and `copy.deepcopy` of a view clones its
  whole storage. MiniMax-H3 Control (NF4) on the `low` preset went from 3.9 to 13.1
  s/step. FUK and DAMMIT set `DIFFSYNTH_SAFETENSORS_IO_SEGMENT=0` (one storage per
  tensor): 3.8 s/step again.

Measured on the 4090 / 3955WX / 980 Pro, 2.1.9 → 2.2.5, `low` preset, fp8 weights for
video. "Cold" means model files evicted from the page cache first.

| Pipeline load | cold | warm | peak RSS |
|---|---|---|---|
| Qwen-Image-2.1 | 11.7 → 8.6 s | 3.4 → 3.6 s | 32.8 → 31.4 GB |
| Wan 2.2 I2V A14B | 40.5 → 29.6 s | 7.8 → 11.2 s | 57.0 → 38.8 GB |
| LTX-2.5 | 29.4 → 23.1 s | 9.3 → 11.8 s | 52.1 → 50.4 GB |
| MiniMax-H3 Control (NF4) | 15.1 → 11.9 s | 4.4 → 5.7 s | 42.7 → 42.0 GB |

Qwen and Wan are with segment 0; LTX and H3 were measured at upstream's 1 GB segment,
which loaded Wan cold in 26.1 s and warm in the same 11.1 s. Cold loads are 1.3–1.4×
faster. A load straight from the page cache is up to ~40% slower, because mmap did not
copy and `pread` does. Wan's fp8 load peaks 18 GB lower, and so do its generations
(I2V 57 → 40 GB, VACE 66 → 46 GB).

Fixed seed, same kernels, old vs new: Qwen-Image-2.1, Qwen-Image-Edit-2511 (two
inputs), LTX-2.5 two-stage i2v and Wan I2V are bit-identical. Wan VACE with 21 frames of
a 49-frame control clip differs slightly (37 dB PSNR, SSIM 0.966), because upstream now
trims the control clip to `num_frames` (#1721). MiniMax-H3 Control with a first frame
(bf16) is 45.6 dB. Per-step times match: Wan I2V 5.14 → 5.21 s, VACE 10.55 → 10.59 s,
H3 3.85 → 3.76 s. LoRA training (4 images, 1 epoch, 512², rank 16) trains, and the LoRA
loads and renders in Qwen-Image.

Not covered by these runs: the `fp8` precision mode on MiniMax-H3 fails on 2.1.9 and
2.2.5 alike (`fuk/core/fp8_compute.py`, "mat2 is on cpu" in `_scaled_mm`), and Windows.

### `0001-wan-vace-seq-len-clamp.patch`

`diffsynth/models/wan_video_vace.py` — `VaceWanModel.forward` right-pads the vace context
to the latent sequence length with `u.new_zeros(1, x.shape[1] - u.size(1), u.size(2))`.
That assumes the context is never *longer* than the latent sequence. When a reference
image pushes it past `x`, the length goes negative and the `cat` raises. Clamp with a
slice when the context is already long enough.

Upstream 2.1.10 (#1721) fixed the same error for one cause, a control video with more
frames than `num_frames`, by trimming the video in `wan_video.py`. A reference image
still adds context beyond the latent sequence, so the clamp stays.

### `0002-wan-vace-vram-and-untiled-ref-encode.patch`

`diffsynth/pipelines/wan_video.py` — `WanVideoUnit_VACE.process`, two related fixes:

1. **VRAM.** Upstream keeps `vace_video`, `inactive`, `reactive` and all their latents
   live simultaneously. At 720p that alone OOMs a 24GB card before denoising starts.
   Free each intermediate as it is consumed and `empty_cache()` once at the end.
2. **Ring artifacts.** Upstream encodes the reference frames with the same `tiled=True`
   settings as the video. Tiled encoding of a single 832x480 frame leaves tile-boundary
   seams in the conditioning latent, which the DiT then reinforces at every denoising
   step — visible as concentric rings on curved surfaces. Reference frames are typically
   1-2 images, so encode them untiled; the extra VRAM is negligible.

   This is the regression signal to watch when upgrading: render a Wan VACE job with a
   reference image and inspect curved surfaces for ringing.

### `0004-ltx2-ref-list-aliasing.patch`

`diffsynth/pipelines/ltx2_audio_video.py` — `model_fn_ltx2`, added when every LTX-2.5
generation that combined a control video with a last frame died with a CUDA OOM of
1-2GB partway into the denoise, at sizes that run fine without the control video.

Upstream builds the reference-token list with
`total_ref_latents = ref_frames_latents if ref_frames_latents is not None else []` and
then `total_ref_latents += [in_context_video_latents]`. When `ref_frames_latents` is a
real list that is an alias, not a copy, and `+=` on a list extends in place — so the
in-context latents are appended to the list living in `inputs_shared`, and it is never
reset. Every forward pass (two per step with CFG on) therefore adds one more copy of the
control video to the sequence. The positions list has the same bug.

It needs both inputs to bite, which is why it reads as "openpose is broken" rather than
"LTX is broken": `ref_frames_latents` is only a list when a keyframe other than index 0 is
given (FUK's last frame), and nothing is appended unless `in_context_videos` is set. A
control video alone starts from a fresh `[]` each call, and a last frame alone appends
nothing.

Measured on CPU with a stub DiT at 832x480x81 (control at half resolution): the video
sequence should be 5824 tokens every call and instead went 5824, 6968, 8112, 9256… —
+1144 per call, about 12x the intended length by the end of a 30-step CFG run. After the
patch it holds at 5824.

The patch copies both lists before extending them. Regression signal when upgrading: an
LTX-2.5 job with a first frame, a last frame and a control video; watch that per-step time
stays flat instead of climbing. Drop the patch if upstream stops mutating its arguments.

### `0005-minimax-h3-control-keyframe-rows.patch`

`diffsynth/pipelines/minimax_h3_audio_video.py` — `model_fn_minimax_h3_controlnet`, added
when every `minimax_h3_control` job with a first or last frame failed on the first step
with *"control_rows hold 57040 rows but the packed sequence has 58880 video rows"*.

In FL2VA keyframe mode the packed sequence puts the keyframe anchor rows at the front of
`img_pos`, ahead of the target video (`model_fn_minimax_h3` writes them to
`img_pos[:cond_rows_count]`). `control_rows` come from the control clip alone, so they
cover only the target rows. Upstream still hands the ControlNet the full `img_pos`, and
its one-row-per-video-row check fails. The gap is exactly the anchors: 1840 rows = two
keyframes x 920 at 1280x736. Upstream's only ControlNet example has no keyframes, which
is why it never shows up there.

The patch hands the ControlNet `img_pos[cond_rows_count:]`, so control rows land on the
target video, and gives no hint to the anchor rows. Without that, the anchors would
carry the control stream's copy of the main embedding plus a residual the ControlNet was
never trained to produce, and the clean keyframes would no longer be clean. With no
keyframes `cond_rows_count` is 0 and nothing changes.

Rebased at 2.2.5. Upstream now returns the hints as `{block_id: hint}` and can write them
into a (possibly compressed) `hint_cache` as each layer produces them, so they can no
longer be zeroed after the call. The patch therefore also touches
`diffsynth/models/minimax_h3_controlnet.py`: `MiniMaxH3ControlNet.forward` takes
`zero_rows` and folds them into the `keep` mask it already uses to keep hints off the
audio rows.

Regression signal when upgrading: a `minimax_h3_control` job with a control video and a
first frame. Drop the patch if upstream starts building anchor rows into `control_rows`
or slicing `img_pos` itself.

### `0006-mps-device-type.patch`

`diffsynth/core/device/npu_compatible_device.py` — DiffSynth's device layer knows CUDA, Huawei
NPU and CPU, so on Apple Silicon `get_device_type()` returned `"cpu"`. That function is the
default `device` for most pipelines, autocast regions and text encoders, so every one of them
silently ran on the CPU. Adds `IS_MPS_AVAILABLE`, checked only after CUDA and NPU, so behaviour
on NVIDIA and AMD (ROCm reports as CUDA) is unchanged. `get_device_id()` returns 0 on MPS,
which has no `current_device()`. Part of the platform work in `docs/PLATFORM_SUPPORT_PLAN.md`.

### `0007-minimax-h3-pinned-reference-frames.patch`

`diffsynth/pipelines/minimax_h3_audio_video.py` — a feature, not a fix: a first and/or last
frame on the Ref2VA checkpoint, next to its reference video, image or audio. Upstream
offers `keyframes` (FL2VA) or `references` (Ref2VA); passed both, it uses the references
and drops the keyframes without a word.

An image reference may now carry `"pin": 0` (first frame) or `"pin": -1` (last frame). It is
encoded at the target size instead of 2048 px, and `_build_packed_ref2va` gives it the
position FL2VA gives a keyframe: the target's own spatial grid, at the time of the first or
last target frame. It takes no time slot of its own, so the other references and the target
sit exactly where they would without it. To the text encoder it is an ordinary
`<Picture N>`. Without `pin`, nothing changes.

Nothing was retrained. That the Ref2VA weights honour frames placed this way is a
measurement: on 2027-01-01 an X-ray wipe was carried from one clip to another first/last
pair, with the reveal within about 4 points of the reference clip at every sampled frame.

`MiniMaxH3Unit_ReferenceEncoder.supports_pinned_images` marks the patch. The runner checks
it and raises, since an unpatched tree would ignore `pin` and use the frames as loose
references.

Regression signal when upgrading: `tests/test_minimax_h3_pinned_frames.py`, which compares
the pinned positions with FL2VA's. Drop the patch if upstream lets Ref2VA take keyframes.

### `0008-minimax-h3-keyframe-index.patch`

`diffsynth/pipelines/minimax_h3_audio_video.py` — a feature, not a fix: `keyframe_indices`
takes any frame number, where upstream asserts 0 or -1. A keyframe's position is a time on
the clip's own axis, one step per frame, so frame `k` is `k` steps after the first. Frames 0
and -1 get exactly the positions they had. A frame past the end raises.

Nothing was retrained, and MiniMax only trained the first and last frame. That others are
honoured is a measurement: on 2027-01-01 (FL2VA NF4 pruned, 640x352, 124 frames, 8 steps) a
half-finished X-ray wipe placed on frame 30, 62 or 95 was in each case closest to exactly
that frame, as near to the picture as the trained first frame is, with no jump around it.

`MiniMaxH3Unit_KeyframeEncoder.supports_any_keyframe_index` marks the patch. The runner
checks it and names the patch in its error.

Regression signal when upgrading: `tests/test_minimax_h3_keyframe_index.py`. Drop the patch
if upstream accepts other indices. Applies on top of 0007.

## Active patches — Depth-Anything-3

Base commit: `2c21ea849ceec7b469a3e62ea0c0e270afc3281a`. Applied from
`depth-anything-3/`.

### `0001-deps-and-cli-kwarg.patch`

`pyproject.toml` — drops `xformers`, plus duplicate `moviepy` (unpinned, alongside
`moviepy==1.0.3`) and `uvicorn` entries. xformers' last release is built for torch
2.10/cu128: on FUK's torch its kernels don't load and it warns on every import. DA3 only
uses `xformers.ops.SwiGLU`, behind an `ImportError` fallback to its own identical
`SwiGLUFFN`, so nothing is lost.

`src/depth_anything_3/cli.py` — the CLI passes `reference_view_strategy=` to the API,
which takes `ref_view_strategy`; renamed at all four call sites.

## Active patches — segment-anything-2

Applied from `fuk/vendor/patches/segment-anything-2/` by `fuk vendor sync`.

### `0001-no-torch-at-build-time.patch`

Drops `torch` from `[build-system] requires` in SAM2's `pyproject.toml`. Its `setup.py`
only needs torch to compile the optional CUDA extension (hole filling), which FUK skips
(`SAM2_BUILD_CUDA=0` via `[tool.uv] extra-build-variables`) and which `setup.py` already
treats as optional. With torch listed, every install built SAM2 in an isolated env that
had to download torch again. Making uv reuse the runtime torch instead needed its
experimental `match-runtime`, which failed with a hash mismatch on a fresh uv cache.

## Dropped patches

### `0003-nonrecurse-wrapper-tensor-device.patch` — dropped at the 2.2.5 bump

`diffsynth/core/vram/layers.py`, `AutoWrappedNonRecurseModule.cast_to`. Added at the LTX-2.5
swap when every generation died with *"Expected all tensors to be on the same device, but
found at least two devices, cuda:0 and cpu"* in the text encoder: the wrapper returned the
block untouched, so `Gemma4UnifiedTextDecoderLayer.layer_scalar` (a frozen Parameter, see
`ltx25_text_encoder.py`) stayed on the CPU whenever `preparing()` was skipped because
resident weights had passed the VRAM limit. On a 24GB card with the 26GB text encoder
that was every run. The patch moved the block's own parameters and buffers
(`recurse=False`) to the computation device.

Upstream fixed it themselves in 2.1.10–2.2.5 (#1773, #1889): `cast_to` now deep-copies
the block with the wrapped children shared, detaches those children, and calls
`.to(dtype=computation_dtype, device=computation_device)` on what is left — the block's own
tensors. That covers the device bug. It also casts *dtype*, which our patch avoided; in
practice those tensors already hold the onload/preparing dtype (`onload()` and
`preparing()` cast the whole wrapper), so the cast is a lossless move to the computation
dtype, and it only runs when the block is not already at computation dtype and device —
the CPU-offload fallback above, or the fp8 storage presets. The deep copy is per forward
on those paths; Wan's per-step times under "The 2.2.5 bump" show no measurable cost.

Regression signal: an LTX-2.5 generation on the `low` preset with the text encoder
resident.

<details><summary>Original write-up</summary>

`diffsynth/core/vram/layers.py` — `AutoWrappedNonRecurseModule.cast_to`, added at the
LTX-2.5 swap when every generation died with *"Expected all tensors to be on the same
device, but found at least two devices, cuda:0 and cpu"* inside the text encoder.

That wrapper deliberately does not move the block it wraps: its children are wrapped
individually and cast themselves at their own forward, which is what "parameter casting is
implemented in the model architecture" in the original comment means. The contract holds
for every block DiffSynth wraps this way, because they are all DiffSynth's own and own
nothing but small modulation / scale-shift tables that their forward casts itself —
`wan_video_dit.DiTBlock`, `ltx2_dit.BasicAVTransformerBlock`,
`ace_step_dit.AceStepDiTLayer` and the rest.

The LTX-2.5 text-encoder map is the exception: it wraps a foreign class, transformers'
`Gemma4UnifiedTextDecoderLayer`, whose forward ends with
`hidden_states *= self.layer_scalar`. By then the wrapped children have put the
activations on the GPU while that scalar sits wherever the block was onloaded.

Worth knowing where `layer_scalar` comes from, because it is not where the traceback
suggests. Gemma4 registers it as a *buffer*, but `ltx25_text_encoder.py` converts it to a
frozen Parameter at construction — deliberately, because DiffSynth's disk-offload reload
restores `named_parameters()` only and a persistent buffer would never be fetched back.
So the stranded tensor is a **parameter**, and a fix that moves only buffers does nothing
at all. (Ask the loaded model: `layer_scalar` is absent from every `_buffers` and present
in `_parameters`, 48 of them.)

It only bites under pressure, which is why it can read as intermittent: with the "low"
preset the onload device is the CPU and `forward` normally calls `preparing()` first,
moving the whole block — scalar included — to CUDA. Once resident weights pass the VRAM
limit, `check_free_vram()` returns False, `preparing()` is skipped, and `computation()`
falls through to `cast_to`, which returned the block untouched. On a 24GB card with a 26GB
text encoder that is every run.

The patch moves the block's own parameters and buffers (`recurse=False` — the children own
the actual weights) to the computation device. That is kilobytes per block, and for
DiffSynth's own blocks it only pre-does what their forward already does each step;
`offload()` moves everything back. Device only, never dtype: some of these tensors are
deliberately kept above the computation precision.

Verified by loading the real 26GB encoder outside the server and encoding a prompt: fails
before, succeeds after, and the offload that follows is clean (the parameters are swapped
under `torch.inference_mode()`, which is how generation runs).

Regression signal when upgrading: run any LTX-2.5 generation on the `low` preset with the
text encoder resident. If upstream fixes this themselves — by moving the block's own
tensors in the wrapper, by leaving `layer_scalar` a buffer, or by dropping
`Gemma4UnifiedTextDecoderLayer` from the map — drop this patch.

</details>

### `0003-ltx25-optional-gemma4-import.patch` — dropped at the LTX-2.5 swap

(The number was freed and immediately reused by the tensor-device patch above. Same day,
same model, different problem — do not confuse the two.)

`diffsynth/models/ltx25_text_encoder.py`. Added at the 2.1.7 upgrade and removed a day
later, when `ltx2` was repointed from LTX-2 to LTX-2.5 and the dependency it worked around
had to be faced rather than deferred.

LTX-2.5's text encoder does
`from transformers import Gemma4UnifiedConfig, Gemma4UnifiedForConditionalGeneration`, and
those symbols did not exist in transformers 5.1.0. The blast radius was much larger than
LTX-2.5: `pipelines/ltx2_audio_video.py` imports that module unconditionally and
`diffsynth_backend._setup_diffsynth_env` imports *that* eagerly at startup, so the missing
symbol took down the entire FUK backend, every model included. `LTX25TextEncoder`
subclasses `Gemma4UnifiedForConditionalGeneration` in its class body, so deferring the
import into a function was not an option — the patch caught the `ImportError` and
substituted stubs that raised a message naming the cause.

The fix is now the pin: `transformers>=5.10,<5.13` in `pyproject.toml`. Gemma4Unified first
ships in **5.10.0** (absent in 5.9.0). The upper bound is what keeps this cheap — 5.10.0
through 5.12.1 still declare `tokenizers>=0.22,<=0.23` and `safetensors>=0.4.3`, which the
existing 0.22.2 and 0.4.5 satisfy, so the upgrade moved only transformers,
huggingface_hub, click and hf-xet. From 5.13.0 `safetensors>=0.8.0` is required and from
5.16 `tokenizers>=0.23.1`; raise the ceiling only with a reason and a regression pass.

What to watch if that ceiling moves: DiffSynth reaches into transformers privates —
`models.qwen3.modeling_qwen3`, `qwen2_5_vl`, `qwen3_vl`, `siglip`, `dinov3_vit`,
`cache_utils`, `processing_utils`, `modeling_flash_attention_utils`. All present at
v5.12.1; none of them are public API and any of them can move in a minor release.

### `layers.py` LoRA device co-location — dropped at the 2.1.5 upgrade

FUK previously patched `AutoWrappedLinear` in `diffsynth/core/vram/layers.py` with a
`_move_lora_weights()` helper, called from `offload`/`onload`/`preparing`. `lora_A_weights`
and `lora_B_weights` are plain Python lists, so `torch.nn.Module.to()` does not see them
and they were left stranded on the wrong device when the surrounding weights moved.

Upstream fixed the same bug independently: LoRA handling moved into a `LoRAHotLoadMixin`,
whose `lora_forward` now casts inline with
`lora_A.T.to(device=x.device, dtype=x.dtype)`. FUK drives LoRA through the ordinary
`load_lora`/`clear_lora` path, which that fix covers, so the patch is redundant.

Caveat worth revisiting: upstream casts on *every* forward rather than moving the tensors
once, which is strictly more work per step. If LoRA generation shows a measurable slowdown
versus 2.0.4, a perf-oriented variant of this patch can come back — but only backed by a
benchmark, not on suspicion. The original is preserved under `.orig-2.0.4/`.

## `.orig-2.0.4/`

Snapshot of the pre-upgrade patched files and the full working-tree diff as it stood
against DiffSynth `c0f7e1db` (2.0.4). Reference material for the upgrade only; nothing
reads these at build time. Safe to delete once 2.1.5 has been in use for a while.
