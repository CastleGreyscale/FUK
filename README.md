# FUK: Framework for Unified Kreation

**Local-first AI rendering pipeline for professional VFX workflows.**

Built for post-production professionals who need AI tools that integrate with existing pipelines rather than replacing them.

---

## Architecture

FUK is built as a modular, extensible pipeline that orchestrates specialized AI models through a unified interface:

```
┌─────────────────────────────────────────────────────────────┐
│                    React UI (Vite + FastAPI)                │
│          Project Management • Generation History            │
│              Drag-and-drop • Real-time Preview              │
└────────────────────────┬────────────────────────────────────┘
                         │
┌────────────────────────▼────────────────────────────────────┐
│                   FUK Core Pipeline Layer                   │
│        Python Managers • Config System • VRAM Control       │
│       Latent Management • EXR Export • File Organization    │
└─┬──────┬──────┬──────┬──────┬──────┬──────┬─────────────────┘
  │      │      │      │      │      │      │
  ▼      ▼      ▼      ▼      ▼      ▼      ▼
┌────┐ ┌────┐ ┌────┐ ┌────┐ ┌────┐ ┌────┐ ┌────┐
│ DS │ │DA3 │ │SAM2│ │SVR2│ │FILM│ │ RE │ │... │  Vendor Layer
│    │ │    │ │    │ │    │ │    │ │GAN │ │    │  (External Models)
└────┘ └────┘ └────┘ └────┘ └────┘ └────┘ └────┘

DS = DiffSynth-Studio (Qwen, Wan generation)
DA3 = Depth-Anything-V3 (monocular depth + normals)
SAM2 = Segment Anything 2 (cryptomattes; SAM 3 text concepts via transformers)
FILM = Frame interpolation (Google FILM)
REGAN = Real-ESRGAN upscaling
SVR2 = SeedVR2 temporal video restoration

⚠ = non-commercial licence, see THIRD_PARTY_LICENSES.md
    (also: VGGT 3D reconstruction, FLUX.2-dev image model)
```

**Design Principles:**
- **Modular vendor integration** - Each AI model is a self-contained module
- **Unified configuration** - Single config system for all tools
- **Extensible by design** - Add new models by extending base classes
- **Stay close to source** - Direct model APIs, minimal wrapper dependencies
- **Professional outputs** - Industry-standard formats (EXR, proper color space)

Adding new capabilities means extending managers and configs, not rewriting core logic.

---

## Core Philosophy

- **Stay in the zone** - Minimize context switching and file wrangling
- **Your files, your structure** - No forced file locations or arbitrary project hierarchies
- **Stability over novelty** - Production tools shouldn't break with every update
- **Professional outputs** - Multi-layer EXR, proper bit depth, real compositing integration
- **Modular design** - Use the components you need, ignore the rest

FUK treats AI generation as source material that enters a professional pipeline, not as final output.

---

## Features

### Current Implementation

**Generation (via DiffSynth-Studio):**
- Image generation via Qwen models (2509, 2512, Edit, Control-Union, EliGen)
- Video generation via Wan models (I2V-A14B, VACE-Fun, FFLFV)
- Direct model integration with flexible configuration
- Seed tracking and management with save/recall functionality
- Latent-space operations and caching

**Preprocessing:**
- Depth: Depth-Anything-V3 (mono, metric and multi-view variants), temporally aligned on video
- Cryptomatte: SAM2 automatic segmentation with re-detection, or SAM 3 named concepts ("person, car")
- Normals: derived from Depth-Anything-V3 depth
- Pose: OpenPose (body, hands, face)
- Edge: Canny edge detection
- Batch video processing with temporal consistency

**Post-Processing:**
- Upscaling: Real-ESRGAN (X4 models)
- Frame interpolation: FILM (Google's Frame Interpolation for Large Motion)
- SDR → HDR: LTX-2.5 IC-LoRA rebuilds clipped range — ACEScg EXR sequence + BT.2020/HLG master
- Video stabilization and temporal coherence
- Sequence-aware processing

**Technical Outputs:**
- Multi-layer 32-bit float EXR export
- Proper AOV organization (beauty, depth, normals, crypto)
- Scene-linear color space workflows
- Lossless latent-to-EXR conversion
- Native compositor/grading compatibility

**Project Management:**
- Industry-standard project/shot/version hierarchy
- Non-destructive file organization
- Comprehensive generation history and metadata
- Per-shot configuration persistence
- Intelligent VRAM management and model offloading

**LoRA Dataset Builder:**
- Generate structured training datasets from a single reference image
- Supports characters, objects, and environments as subject types
- Variation packs cover angles (50+ camera positions) and lighting conditions per subject type
- Uses Qwen-Edit to synthesize each variation from the source reference
- Built-in curation UI: approve or reject individual variations before export
- Re-run any single variation without restarting the job
- Export approved images directly to your training directory
- Fully configurable via `lora_dataset.variation_prompts` in `defaults.json`

### In Development

- **Extended latent operations** - Camera control, lighting adjustment via latent manipulation
- **Scene builder workflows** - Multi-camera coverage from single generations
- **Advanced temporal processing** - Enhanced frame-to-frame coherence
- **Extended model support** - Additional models for image/video generation, upscaling, and interpolation

### Roadmap

- Multi-shot project packaging and delivery
- Per-project configuration inheritance and overrides
- Native sequence handling with automatic metadata extraction
- Render farm integration for batch processing

---

## Installation

### System Requirements

- **OS:** Linux (x86_64) or Windows 10/11 (64-bit). Native Windows needs no WSL and no admin rights.
- **GPU:** NVIDIA GPU with 12GB+ VRAM (24GB recommended for video). FP8 compute needs an RTX 40-series (Ada) or newer. AMD (ROCm) and Apple Silicon are planned.
- **NVIDIA driver:** 580 or newer gets PyTorch built for CUDA 13.2; older drivers get the CUDA 12.6 build automatically. The CUDA runtime ships inside the wheel, so no CUDA toolkit is needed.
- **Storage:** about 10GB for FUK itself, plus 15–40GB per model.
- **Nothing else.** The installer brings its own Python (via [uv](https://docs.astral.sh/uv/)) and downloads ffmpeg if you don't have it.

### Install

**Linux:**

```bash
curl -LsSf https://github.com/CastleGreyscale/fuk/releases/latest/download/install.sh | sh
```

**Windows (PowerShell):**

```powershell
irm https://github.com/CastleGreyscale/fuk/releases/latest/download/install.ps1 | iex
```

The installer puts FUK under your user folder, adds a `fuk` command and a menu / Start Menu entry, then runs `fuk setup`. Setup asks where model weights should go, writes your config, downloads the helper tools (ffmpeg, Real-ESRGAN, RIFE, the SAM2 mask model), and finishes with `fuk doctor`. Then start FUK:

```bash
fuk run
```

It opens in your browser. Every model starts disabled: in **Utilities → Models**, enable the ones you want and download them (see the [Model Manager](https://fuk-ai.io/wiki.html#model-manager) wiki page), or run `fuk models get <key>`, which enables what it downloads.

To **update**, run `fuk update` (or the install command again). Your settings, outputs and models live outside the install folder and are kept. New settings from the new version are merged into your config: defaults you never touched follow the new version, anything you changed stays, and the previous file is saved as `*.bak-<time>`.

### The `fuk` command

| Command | What it does |
|---|---|
| `fuk run` | Start FUK on one port (default 8000) and open the browser. `--port`, `--lan`, `--no-browser` |
| `fuk doctor` | Check every layer (GPU, driver, PyTorch build, config, models, ffmpeg, port…) and say how to fix what's broken |
| `fuk setup` | First-run setup. Safe to re-run; it never overwrites your config |
| `fuk models list` / `get <key>` | See what's downloaded (with sizes and licences) and download more |
| `fuk config show` / `set` | Where everything lives; change the models folder, port, ffmpeg path |
| `fuk config update` | Merge a new version's settings into your config, keeping everything you changed (`--dry-run` to preview). `fuk setup` and updates run it for you |
| `fuk update` | Update a release install |
| `fuk dev` | Backend + Vite dev server with hot reload (contributors) |

Every status command takes `--json`.

### Where things live

| | Linux | Windows |
|---|---|---|
| Settings (`models.json`, `defaults.json`…) | `~/.config/cuss/fuk/` | `%APPDATA%\cuss\fuk\` |
| Shared CUSS settings (`cuss.toml`: models folder, ffmpeg, ports) | `~/.config/cuss/` | `%APPDATA%\cuss\` |
| Outputs, cache, UI data | `~/.local/share/cuss/fuk/` | `%LOCALAPPDATA%\cuss\fuk\` |
| The app itself | `~/.local/share/cuss/apps/fuk/` | `%LOCALAPPDATA%\cuss\apps\fuk\` |

`fuk config show` prints the actual folders. `FUK_CONFIG_DIR`, `FUK_DATA_DIR`, `FUK_OUTPUTS_DIR` and `FUK_CACHE_DIR` override them. The models folder is shared with [DAMMIT](https://dammit-ai.io/), so the two never download the same weights twice.

### From a git checkout (contributors)

```bash
git clone https://github.com/CastleGreyscale/FUK.git
cd FUK
./setup.sh          # uv, pinned + patched vendor trees, locked environment, config
venv/bin/fuk dev    # or ./start.sh
```

`setup.sh` keeps a checkout's config in the repo (`fuk/config`, `fuk/ui/data`), which is also what the RunPod image uses. Vendor pins live in `fuk/vendor_manifest.toml`; `fuk vendor status` checks them. `FUK_CUDA=cu126` picks the older CUDA build. The single-image 3D backends are opt-in and Linux only: TRELLIS (about 18GB) with `FUK_INSTALL_TRELLIS_ENV=1 ./setup.sh`, and TRELLIS.2 (PBR materials, needs a 24GB GPU and access to the gated DINOv3 weights on Hugging Face) with `FUK_INSTALL_TRELLIS2_ENV=1 ./setup.sh`.

---

## Model Downloads

FUK uses DiffSynth-Studio for direct model access. Models are downloaded via Hugging Face.

### Model Manager (Recommended)

Start FUK and open **Utilities → Models**. See the [Model Manager](https://fuk-ai.io/wiki.html#model-manager) wiki page.

### Headless Download

```bash
fuk models list            # what's available, downloaded, sizes, licences
fuk models get qwen_image  # one or more keys
```

Licences differ per model, and some forbid commercial use or are limited by territory. Check `fuk models list` and [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) before downloading for paid work. Gated repos (FLUX.2-dev, SAM 3) need a Hugging Face token, set in Utilities → Models.

### Manual Download

If you prefer to manage downloads yourself or have bandwidth constraints:

**Image Generation (Qwen):**
- Base: `Qwen/Qwen-Image`
- Updated: `Qwen/Qwen-Image-2512`
- Editing: `Qwen/Qwen-Image-Edit-2511`
- Control: `DiffSynth-Studio/Qwen-Image-In-Context-Control-Union`

**Video Generation (Wan):**
- I2V: `Wan-AI/Wan2.2-I2V-A14B`
- VACE: `PAI/Wan2.2-VACE-Fun-A14B`

**Download via Hugging Face CLI:**
```bash
huggingface-cli login  # authenticate first
huggingface-cli download Qwen/Qwen-Image --local-dir /your/models/path/Qwen/Qwen-Image
```

### Auto-Downloaded Models

These download automatically on first use:
- SAM2 segmentation checkpoint (via `fuk setup`)
- Depth-Anything-V3 weights (on first depth generation)
- Real-ESRGAN models (on first upscale operation)
- FILM weights (on first interpolation, via `dajes/frame-interpolation-pytorch`)

---

## Configuration

FUK uses a modular configuration system with separation between git-tracked templates and user-specific settings.

### Core Configuration Files

**`config/models.json`** - Model registry (YOUR PATHS):
```json
{
  "qwen_image": {
    "model_id": "Qwen/Qwen-Image",
    "pipeline": "qwen",
    "components": [
      {"pattern": "transformer/diffusion_pytorch_model*.safetensors"},
      {"pattern": "text_encoder/model*.safetensors"},
      {"pattern": "vae/diffusion_pytorch_model.safetensors"}
    ],
    "tokenizer": {"pattern": "tokenizer/"},
    "supports": ["negative_prompt"]
  }
}
```

**`config/defaults.json`** - Generation defaults:
```json
{
  "image": {
    "width": 1280,
    "height": 720,
    "steps": 20,
    "guidance_scale": 4.0
  },
  "vram": {
    "preset": "low"
  }
}
```

**`config/tools/*.json`** - Tool-specific configs:
- `depth-anything-v3.json` - Depth estimation parameters
- `sam2.json` - Segmentation settings

### VRAM Management and Precision

Two dropdowns in the Generation card of the Image and Video tabs control how a model runs.

**VRAM Management** decides where the weights live:

- **None** - Everything in VRAM (48GB+ VRAM)
- **Low** - CPU offload (16-24GB VRAM, 64GB+ RAM) ← **Default**
- **High** - Disk offload (8GB+ VRAM, slow but functional)

**Precision** decides how much the denoiser is quantized. Text encoders and VAEs always stay in bf16.

- **bf16** - Full quality, the reference look
- **FP8 weights** - Weights stored in FP8: half the RAM and transfer, bf16 maths
- **FP8 compute** - FP8 tensor-core maths on RTX 40-series (Ada) and newer
- **FP8 weights + compute** - Both
- **NF4** - 4-bit weights, last resort for a model that won't otherwise load

The FP8 and NF4 modes are lossy: the same seed gives the same picture with small changes in tone and detail. Switching FP8 compute on or off needs no reload; changing the weight precision reloads the model.

Defaults live in `config/defaults_vram.json`: `vram.preset` for placement and `vram.precision_default` for precision per family, e.g. `{"image": "bf16", "video": "fp8"}`. The old **Medium** preset is now Low + FP8 weights, and saved settings convert automatically.

---

## First Run

```bash
fuk run
```

- **FUK:** http://127.0.0.1:8000 (UI and API on one port; `fuk run --port` changes it)
- **API Docs:** http://127.0.0.1:8000/docs
- Contributors running `fuk dev` get the Vite dev server on http://127.0.0.1:3000.

### UI Workflow

The interface follows a left-to-right pipeline:

1. **Image Tab** - Text-to-image, image-to-image, editing
2. **Video Tab** - Image-to-video, video generation
3. **Preprocess Tab** - Depth, normals, cryptomatte, pose
4. **Postprocess Tab** - Upscale, interpolate, SDR → HDR, temporal processing
5. **Layers Tab** - Multi-layer EXR assembly
6. **Export Tab** - Project delivery and packaging
7. **LoRA Dataset Tab** - Training dataset generation and curation

Projects auto-version using date-based identifiers (`YYMMDD_NN`).

---

## Troubleshooting

### Start with `fuk doctor`

```bash
fuk doctor
```

It checks the OS, GPU and driver, whether PyTorch is a CUDA build that can see the GPU, SageAttention, your config, the models folder and free space, downloaded models, vendor packages, the built UI, ffmpeg/ffprobe, the upscaler, the port and Ollama. Each problem comes with the fix. `fuk doctor --json` gives the same thing to scripts.

### Broken environment / import errors

Run the installer again. It rebuilds the environment from the lockfile in a minute or two, because downloads are cached. In a git checkout: `./setup.sh`.

### CUDA/GPU Issues

If doctor says the driver is too old for CUDA 13.2, update the NVIDIA driver to 580+, or reinstall with the CUDA 12.6 build: `FUK_CUDA=cu126` before the install command (`$env:FUK_CUDA='cu126'` in PowerShell). `FUK_DEVICE=cpu fuk run` forces CPU, which is useful to rule out the GPU stack while debugging.

### VRAM Issues

Pick **High** in the VRAM Management dropdown, or **FP8 weights** in Precision to halve the denoiser's memory. To change the defaults, edit `config/defaults_vram.json`:
```json
{
  "vram": {
    "preset": "high",
    "precision_default": {"image": "bf16", "video": "fp8"}
  }
}
```
If a generation runs out of memory partway through, raise the preset's `buffer_gb`: it is the headroom kept free for activations.

### Model Download Failures

Some models require Hugging Face authentication:
```bash
huggingface-cli login
```

### Frontend Won't Start

```bash
cd fuk/ui
rm -rf node_modules
bun install  # or: npm install
bun run dev
```

### Generation Hangs or Crashes

Check logs at `fuk/logs/fuk.log` for detailed error messages.

Common fixes:
- Reduce batch size in generation config
- Enable more aggressive VRAM offloading
- Verify model files are complete (re-download if corrupted)

---

## Development

### Development Install

From a git checkout (see [From a git checkout](#from-a-git-checkout-contributors)):

```bash
./setup.sh
venv/bin/fuk dev          # backend + Vite with hot reload on http://127.0.0.1:3000
venv/bin/pytest tests     # installer + UI convention tests (no GPU)
```

Shared plumbing (folders, `cuss.toml`, `fuk doctor`'s framework, config updates, the UI's base CSS and spacing check) comes from [cuss](https://github.com/CastleGreyscale/cuss), the same code DAMMIT uses. It's pinned in `fuk/vendor_manifest.toml` and cloned by `./setup.sh` (`fuk vendor sync`) into `fuk/vendor/cuss`. Change it in the cuss repo, then bump the pin.

Releases: bump `fuk/__init__.py`, add a `CHANGELOG.md` entry, tag `vX.Y.Z`. CI builds the archives, test-installs them on Linux and Windows, and publishes the release.

### Adding New Models

1. Add model entry to `config/models.json` following the schema
2. Models are automatically loaded via DiffSynth-Studio registry
3. No code changes needed for compatible models

### Extending Preprocessors

1. Subclass `BasePreprocessor` in `fuk/core/preprocessors/`
2. Implement `process_image()` or `process_video()`
3. Register in preprocessor manager
4. Add config file in `config/tools/`

See `fuk/core/preprocessors/depth.py` as reference implementation.

---

## Why FUK?

Most AI generation tools are built for hobbyists creating single images. FUK is built for professionals who need:

- **Pipeline integration** - AI content that fits into existing compositing workflows
- **Reproducible results** - Proper versioning, seed tracking, generation history
- **Technical outputs** - Depth, normals, mattes for downstream work
- **Stability** - Tools that don't break between projects
- **Local control** - No cloud dependencies, your hardware, your data

FUK doesn't replace your workflow - it extends it.

---

## Technical Notes

### Direct Model Integration

FUK uses DiffSynth-Studio for direct model access rather than wrapper libraries. This provides:
- Stable APIs that don't change with every release
- Access to full model capabilities and parameters
- Better VRAM management and model offloading
- Reduced dependency chains and breakage points

### Latent-Space Operations

FUK maintains latent representations throughout the pipeline for:
- Lossless iteration without quality degradation
- Faster experimentation (no decode/encode cycles)
- Future latent manipulation features (camera control, lighting)

### Temporal Consistency

Video and sequence processing includes:
- Batch-based normalization for depth/normals
- Cross-frame coherence in cryptomatte generation
- Optical flow-guided upscaling and interpolation

### File Organization

FUK respects your project structure. Set your project root and FUK creates necessary subdirectories while leaving existing files untouched. No forced copying, no centralized file dumps.

---

## Known Issues

- Video upscaling UI may freeze when loading large results (processing continues, UI issue only)
- Image dropzone requires precise targeting in some browsers

See GitHub Issues for current bugs and feature requests.

---

## Contributing

This project is in active development. Contribution guidelines coming soon.

For bug reports and feature requests, use GitHub Issues with detailed logs from `fuk/logs/`.

---

## License

FUK itself is MIT licensed - see LICENSE file for details.

**The models it orchestrates are not all MIT, and some are non-commercial.**
FUK is a thin layer; the vendor packages and model weights do the actual work
and carry their own terms. See **[THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)**
for the full audit.

The short version:

| Component | Used for | Licence | Paid work? |
|---|---|---|---|
| **VGGT-1B** *(weights)* | 3D reconstruction utility | CC-BY-NC-4.0 | ❌ No |
| **FLUX.2-dev** | Image editing — alternative to Qwen-Image-Edit | FLUX [dev] Non-Commercial v2.0 | ⚠️ Grey — see below |

For VGGT the restriction attaches to *what you use the tool for*, not to
whether you redistribute FUK. If you are paid for work whose pipeline included
it, that is commercial use. The same goes for the DA3-LARGE and DA3-GIANT depth
weights (CC BY-NC 4.0), which the UI labels "non-commercial".

**FLUX is genuinely ambiguous, not a flat no.** Its licence permits commercial
use of *Outputs* outright, while restricting use of the *Model* to
non-commercial purposes — and BFL define that to exclude revenue-generating
activity. Personal work and R&D are fine; paid client deliverables want one of
BFL's self-serve tiers. See [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)
for the clauses.

All three are optional. A configuration with no restricted component in it —
Qwen-Image for generation, Qwen-Image-Edit 2511 for editing, Wan for video, DA3
for depth **and** normals, SAM2 for mattes, TRELLIS for 3D, Real-ESRGAN and
SeedVR2 for upscaling, FILM for interpolation — covers the whole pipeline.
Everything else in the stack is Apache 2.0, MIT, or BSD-3-Clause, except that
TRELLIS.2 (MIT) loads Meta's DINOv3 encoder, whose own licence allows
commercial use but gates the weights.

FLUX.2-dev is carried as an *alternative* to Qwen-Image-Edit rather than as the
primary editing path, so dropping it costs an option, not a capability.

**Krea 2** (Krea's own from-scratch 13B, *not* the FLUX.1 Krea [dev] finetune,
which carries FLUX's non-commercial terms) is free for commercial use below
$1M company-wide annual revenue, subject to running a content filter and
disclosing AI generation where required. It is text-to-image only — it does not
replace an editing model.

---

## Name

Yes, it's called FUK. **F**ramework for **U**nified **K**reation.

Because professional tools shouldn't require professional patience.

**Get FUKed. Render locally.**