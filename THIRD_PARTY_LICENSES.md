# Third-Party Licenses

FUK itself is MIT licensed. It is an orchestration layer — it ships almost no
model code and no model weights of its own. Nearly everything that does the
actual work is a third-party component with its own licence, and **those
licences are not all the same**.

This file records what is bundled, under what terms, and where the commercial
restrictions are. It is maintained by hand. If you add a vendor package or a
model to `fuk/config/models.json`, add it here too.

> **Not legal advice.** This is a good-faith engineering audit of the licence
> text as published. Verify anything you intend to rely on commercially, and
> re-check before shipping client work — upstream projects relicense.

Last audited: **2026-09-26**

---

## Read this first: commercial use

Several components are **non-commercial only**. The restriction in each case
attaches to *what you use the tool for*, not to whether you redistribute FUK.
Never packaging or selling FUK does not exempt you.

Concretely: if you are paid for work whose pipeline included one of the
components below, that is commercial use under the plain reading of these
licences. CC-BY-NC's "not primarily intended for or directed towards commercial
advantage or monetary compensation" covers exactly the freelance and
studio-work case.

### Restricted components

| Component | Used for | Licence | Commercial |
|---|---|---|---|
| **VGGT-1B** *(weights)* | 3D reconstruction utility | CC-BY-NC-4.0 | ❌ Prohibited |
| **DA3-LARGE / DA3-GIANT** *(weights)* | Depth + normals — multi-view options (`da3_large`, `da3_giant`) | CC-BY-NC-4.0 | ❌ Prohibited — labelled "non-commercial" in the UI |
| **FLUX.2-dev** | Image editing — alternative to Qwen-Image-Edit | FLUX [dev] Non-Commercial Licence v2.0 | ⚠️ Model no, outputs yes — see below |
| **Qwen-Video-Edit** *(weights)* | Prompt-driven video-to-video editing | **None declared** | ⚠️ Unknown — treat as research-only |
| **Qwen-Image-2.1** *(weights)* | Text-to-image + editing with native RGBA | Qwen **Research** Licence (2026-09-20) | ❌ Prohibited — see below |
| **OpenPose body / hand** *(weights)* | Pose control: Preprocess tab, and the LoRA Training control step | CMU OpenPose licence (academic / non-profit, non-commercial) | ❌ Likely prohibited — the lllyasviel `body_pose_model.pth` / `hand_pose_model.pth` are conversions of CMU's models; labelled "non-commercial" in the LoRA Training detector list |

Each has a commercial path if you need it:

- **DA3-LARGE / GIANT** — use `da3_base` (Apache 2.0, also multi-view) or
  the mono/metric presets instead; ByteDance publish no commercial tier.
- **VGGT** — the *code* in `fuk/vendor/VGGT/LICENSE.txt` is a bespoke Meta
  research licence with no NC clause; the **weights** on Hugging Face are
  CC-BY-NC-4.0. The weights are the blocker. Contact Meta.
- **FLUX.2-dev** — Black Forest Labs sell self-serve commercial licences; see
  the FLUX section below for which tier actually fits.
- **Qwen-Video-Edit** — no seller and no stated terms; see below.
- **Qwen-Image-2.1** — Tongyi Lab sell a separate commercial licence:
  `model-business@notice.qwencloud.com`.
- **OpenPose** — CMU license OpenPose commercially for a fee. Otherwise use the
  depth (MiDaS, MIT) or canny (OpenCV) detectors for control training, or
  Blender-rendered control passes, which LoRA Training can take as a folder.
  This also covers the Preprocess tab's OpenPose, which loads the same weights
  (`lllyasviel/ControlNet`). Not yet checked against the licence text itself —
  confirm before treating any OpenPose output as clean.

### Qwen-Image-2.1 — the Qwen family is no longer uniformly Apache-2.0

This is the trap in the Qwen row of the model table below, and the reason that
row is now split. Every Qwen-Image checkpoint FUK carried before this one —
`Qwen-Image`, `Qwen-Image-Edit`, `Qwen-Image-2512`, `Qwen-Image-Edit-2511` — is
**Apache-2.0**, which is exactly why Qwen has been the default image path for
paid work. `Qwen-Image-2.1` is not. It ships under the **Qwen RESEARCH LICENSE
AGREEMENT** (release date 2026-09-20), whose grant reads:

> You are granted a non-exclusive, worldwide, non-transferable and royalty-free
> limited license […] **FOR NON-COMMERCIAL PURPOSES ONLY**.

and which defines *Non-Commercial* as "for research or evaluation purposes
only". So the model ID is not a reliable guide to the terms here: a glob like
`Qwen/Qwen-Image*` covers both an Apache-2.0 model and a research-only one.

Practical position: use it for experiments, look-development and personal work.
Do not put its output — or anything derived from its output, including a matte
or a cut-out lifted from its alpha channel — into paid client deliverables. For
commercial transparent-asset work the alternative is the Apache-2.0
`qwen_image_edit_2511` plus SAM2 for the matte, which is a worse workflow but
carries no restriction.

Note this cuts against the "clean-for-hire configuration" further down: 2.1 is
the first Qwen *image* model that cannot be part of it.

### Qwen-Video-Edit — no licence at all

This one is a different shape of problem from the others, and worth being clear
about. VGGT and FLUX.2-dev both tell you what you may and may not do. The
Qwen-Video-Edit **weights** tell you nothing.

- The DiffSynth-Studio *integration code* is Apache-2.0 like the rest of the
  vendored repo — that part is fine.
- The weights are `yunpeng1998/Qwen-Video-Edit` on ModelScope: a personal
  account, publishing raw training artefacts (`360P/step-30000.safetensors`,
  40.9GB, plus less-converged 480P and 720P checkpoints). The repo's `License`
  field is **empty**, and there is no LICENSE file. The README points at
  [arXiv:2608.14790](https://arxiv.org/abs/2608.14790) and a GitHub repo, but
  states no terms.

An absent licence is not a permissive one. The default position for an
unlicensed work is that no rights are granted, which is *weaker* ground than
an explicit prohibition — with VGGT you at least know who to ask. There
is also a second-order question nobody has answered: the model is derived from
Qwen-Image, so Qwen's own terms plausibly flow through to it regardless of what
the uploader intended.

Practical position: fine for experiments, tests and personal work. Do not put
its output into paid client deliverables until the author states terms. The
registry entry and the model's description in the video dropdown both carry this
warning, so it is visible at the point of use rather than only here.

### FLUX is a special case — read this before assuming

FLUX's licence is not a flat prohibition, and it is easy to read it either way.
Two clauses pull in opposite directions:

**Outputs are explicitly commercial-friendly.** The licence says: *"We claim no
ownership rights in and to the Outputs… You may use Output for any purpose
(including for commercial purposes), except as expressly prohibited herein."*
Outputs are not Derivatives. The only output restriction is that you may not
use them to train a model competitive with FLUX [dev].

**Model use is not.** The same licence: *"You may only access, use, Distribute,
or create Derivatives of the FLUX.1 [dev] Model or Derivatives for
Non-Commercial Purposes"* — and BFL define Non-Commercial Purpose to exclude
**"revenue-generating activity."**

So selling an image you generated is squarely permitted; *running the model as
part of paid work* is the contested act. BFL's own tier structure settles which
way they read it — the **Professional** tier is described as being for agencies
producing work "on behalf of named clients," which would be unnecessary if the
Outputs clause already covered client work. Their entry **Builder** tier
(10K images/month, 1 domain, fine-tune + LoRA rights) is explicitly *"not meant
for client use or downstream applications."*

**Practical reading for FUK:** personal work, R&D and unpaid experiments are
fine on FLUX.2-dev. Paid client deliverables want a Builder or Professional
licence. This is a genuinely grey area and reasonable people read it
differently — the safe path is Qwen-Image or Krea 2 below, both of which permit
paid work outright.

**FLUX.1 Krea [dev]** is the BFL × Krea collaboration finetune and carries the
*same* FLUX.1 [dev] Non-Commercial Licence. It is not a more permissive option
despite the name. Do not confuse it with Krea 2.

### Krea 2 — the permissive alternative

Krea's own from-scratch 13B model (May–June 2026), unrelated to the FLUX
collaboration, released under the **Krea 2 Community License**:

- **Commercial use is free** below **$1,000,000 USD** company-wide annual
  revenue, trailing twelve months, across all affiliated entities.
- Above that threshold, a separate enterprise licence is required.
- You own your outputs; Krea claims no ownership.
- Two conditions apply at every size: implement *"reasonable and appropriate
  Content Filter measures"* (an open-source classifier, a moderation API, or
  human review all qualify), and disclose AI generation where legally or
  platform-required.
- Ships as **Krea 2 Raw** (undistilled, for fine-tuning and LoRA training) and
  **Krea 2 Turbo** (8-step distilled). Gated on Hugging Face — you must accept
  the licence and Acceptable Use Policy to download.

For a freelancer or small studio this is the most permissive frontier-class
image model currently available, and a better default than FLUX.2-dev for
anything client-facing.

### Working around them

All of them are optional paths, not core infrastructure:

- **Depth / normals** — normals are derived from Depth-Anything-3 depth
  (`fuk/core/preprocessors/normals.py`). The default `da3_mono_large`, plus
  `da3_metric_large` and `da3_base`, are Apache 2.0; only `da3_large` and
  `da3_giant` are CC-BY-NC.
- **3D reconstruction** — TRELLIS (MIT, code *and* weights) covers the
  image-to-3D case. TRELLIS.2 is MIT too, but its pipeline loads Meta's
  DINOv3 encoder, which is under the DINOv3 License: commercial use is
  allowed, the weights are gated, and redistributing them carries that
  licence's terms. FUK swaps TRELLIS.2's default background remover
  (briaai/RMBG-2.0, CC BY-NC 4.0) for the MIT BiRefNet, so no NC weights load.
  VGGT is only needed for multi-view pose estimation.
- **Image editing** — FLUX.2-dev is carried as an alternative to
  Qwen-Image-Edit, not as the primary path. `qwen_image_edit_2511` is Apache
  2.0 and covers the same job, so dropping FLUX costs an option rather than a
  capability.
- **Image generation** — Qwen-Image is Apache 2.0 and is the default. Krea 2 is
  free for commercial use below $1M revenue if you want a second option; note
  it is text-to-image only and does not replace an editing model.
- **Transparent assets** — `qwen_image_21` is the only model here that generates
  RGBA directly, and it is research-only, so it has no clean-for-hire
  substitute. The commercial route to a cut-out stays Apache-2.0 generation plus
  a SAM2 matte. This is the one capability where the restricted option is
  genuinely better rather than merely alternative.

A clean-for-hire configuration is therefore: Qwen + Wan for generation,
DA3 for depth and normals, SAM2 for mattes, TRELLIS for 3D, Real-ESRGAN for
upscaling, FILM for interpolation. That covers the full pipeline
with no non-commercial component in it. Note "Qwen" there means the Apache-2.0
Qwen-Image checkpoints specifically — **not** `qwen_image_21`.

---

## Vendored source

Cloned into `fuk/vendor/`. Not redistributed by this repo — `setup.sh` fetches
them — but they execute as part of the pipeline.

| Package | Licence | Commercial | Notes |
|---|---|---|---|
| [DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio) | Apache 2.0 | ✅ | Qwen + Wan inference backbone |
| [Depth-Anything-3](https://github.com/DepthAnything/Depth-Anything-3) | Apache 2.0 | ✅ | |
| [segment-anything-2](https://github.com/facebookresearch/sam2) | Apache 2.0 | ✅ | |
| [TRELLIS](https://github.com/microsoft/TRELLIS) | MIT | ✅ | |
| [TRELLIS.2](https://github.com/microsoft/TRELLIS.2) | MIT | ✅ | Includes o-voxel (MIT). Its env also builds [CuMesh](https://github.com/JeffreyXiang/CuMesh) and [FlexGEMM](https://github.com/JeffreyXiang/FlexGEMM) from source |
| [rife-ncnn-vulkan](https://github.com/nihui/rife-ncnn-vulkan) | MIT | ✅ | **Unused** — superseded by FILM, see below |
| [Real-ESRGAN (ncnn)](https://github.com/xinntao/Real-ESRGAN) | BSD-3-Clause | ✅ | Binary ships without a LICENSE file; terms are upstream's |
| [VGGT](https://github.com/facebookresearch/vggt) | Meta research licence | ⚠️ | Code licence has no NC clause; **weights do** — see above |
| [LTX-2](https://github.com/Lightricks/LTX-2) | LTX-2.x Community | ✅ under $10M revenue | `ltx-core` / `ltx-pipelines`, run from source for the SDR → HDR IC-LoRA only; same terms as the weights below |

`fuk/vendor/realesrgan-ncnn/` contains no LICENSE file — the upstream
BSD-3-Clause terms apply, but a copy should be dropped in for cleanliness.

`fuk/vendor/rife-ncnn/` is dead weight: the interpolator was swapped to FILM
and nothing references the binary. It also carries a 431 MB unextracted zip.
Safe to delete.

### Bundled with the UI

| Package | Licence | Commercial | Notes |
|---|---|---|---|
| [Inter](https://github.com/rsms/inter) via [@fontsource-variable/inter](https://fontsource.org/fonts/inter) | SIL OFL 1.1 | ✅ | UI typeface, built into `fuk/ui/dist`; the licence travels with the font files in the package |

---

## Model weights

Weights are licensed separately from the code that runs them. This is the most
common place to get caught out — VGGT below is exactly that case.

| Model | Repo | Licence | Commercial |
|---|---|---|---|
| Qwen-Image / Edit / 2512 / Edit-2511 | `Qwen/Qwen-Image`, `-Edit`, `-2512`, `-Edit-2511` | Apache 2.0 | ✅ |
| Wan 2.2 I2V A14B | `Wan-AI/Wan2.2-I2V-A14B` | Apache 2.0 | ✅ |
| Wan 2.2 Animate 14B | `Wan-AI/Wan2.2-Animate-14B` | Apache 2.0 | ✅ |
| Wan converted safetensors | `DiffSynth-Studio/Wan-Series-*` | Apache 2.0 | ✅ |
| Qwen EliGen V2 LoRA | `DiffSynth-Studio/Qwen-Image-EliGen-V2` | Apache 2.0 | ✅ |
| Qwen In-Context Control Union LoRA | `DiffSynth-Studio/Qwen-Image-In-Context-Control-Union` | Apache 2.0 | ✅ |
| ControlNet annotators — MiDaS depth | `lllyasviel/Annotators` `dpt_hybrid-midas-501f0c75.pt` | MIT (isl-org/MiDaS) | ✅ |
| **ControlNet annotators — OpenPose body / hand** | `lllyasviel/Annotators` `body_pose_model.pth`, `hand_pose_model.pth` | **CMU OpenPose licence** | ❌ likely non-commercial — see the restricted table |
| ControlNet annotators — HED, line art, normal-BAE | `lllyasviel/Annotators` | ⚠️ **Unverified** (not staged locally) | ⚠️ check before downloading for paid work |
| Depth-Anything-3 mono / metric | `depth-anything/DA3MONO-LARGE`, `DA3METRIC-LARGE` | Apache 2.0 | ✅ |
| Depth-Anything-3 base / small (multi-view) | `depth-anything/DA3-BASE`, `DA3-SMALL` | Apache 2.0 | ✅ |
| **Depth-Anything-3 large / giant (multi-view)** | `depth-anything/DA3-LARGE-1.1`, `DA3-GIANT-1.1`, `DA3NESTED-*` | **CC-BY-NC-4.0** | ❌ non-commercial — per the DA3 model cards; this row read "Apache 2.0" for all DA3* until Nov 2026 |
| SAM 2.1 Hiera | `facebook/sam2.1-hiera-*` | Apache 2.0 | ✅ |
| SAM 3 | `facebook/sam3` (via transformers) | SAM License | ✅ — royalty-free, no NC clause; covers weights. Bars military/weapons/ITAR end uses; redistribution must carry the licence. Gated on Hugging Face. |
| TRELLIS image-large | `microsoft/TRELLIS-image-large` | MIT | ✅ |
| TRELLIS.2 4B | `microsoft/TRELLIS.2-4B` | MIT | ✅ — also loads TRELLIS image-large's sparse-structure decoder |
| DINOv3 ViT-L/16 | `facebook/dinov3-vitl16-pretrain-lvd1689m` | DINOv3 License | ✅ — commercial use allowed; gated on Hugging Face; redistribution must carry the licence; trade-control terms. TRELLIS.2's image encoder |
| BiRefNet | `ZhengPeng7/BiRefNet` | MIT | ✅ — TRELLIS.2 background removal, in place of upstream's `briaai/RMBG-2.0` (CC BY-NC 4.0) |
| FILM | `dajes/frame-interpolation-pytorch` | Apache 2.0 | ✅ |
| Real-ESRGAN x4plus | xinntao release | BSD-3-Clause | ✅ |
| Krea 2 Raw / Turbo | `krea/krea-2-*` | Krea 2 Community | ✅ under $1M revenue |
| LTX-2.5 22B (dev + distilled DiT, VAEs, LoRAs) | `Lightricks/LTX-2.5`, `Lightricks/LTX-2.5-22b-*` | LTX-2.x Community (2026-08-11) | ✅ under $10M revenue — see below |
| LTX-2.5 SDR-To-HDR IC-LoRA | `Lightricks/LTX-2.5-22b-IC-LoRA-SDR-To-HDR` | LTX-2.x Community | ✅ same |
| LTX-2.3 Union Control IC-LoRA (pose / depth / canny, used on 2.5) | `Lightricks/LTX-2.3-22b-IC-LoRA-Union-Control` | LTX-2 Community (2026-01-05) | ✅ same $10M threshold — checked in the licence text embedded in the safetensors |
| LTX-2.5 Layout-To-Render IC-LoRA | `Lightricks/LTX-2.5-22b-IC-LoRA-Layout-To-Render` | LTX-2.x Community | ✅ same |
| **Qwen-Video-Edit** | `yunpeng1998/Qwen-Video-Edit` (ModelScope) | **None declared** | ⚠️ unknown — research only |
| **Qwen-Image-2.1** | `Qwen/Qwen-Image-2.1` | **Qwen Research Licence** | ❌ non-commercial only |
| **Qwen-Image-2.1 Fun ControlNet-Union** | `alibaba-pai/Qwen-Image-2.1-Fun-Controlnet-Union` | **Qwen Research Licence** (inherited) | ❌ same |
| **VGGT-1B** | `facebook/VGGT-1B` | **CC-BY-NC-4.0** | ❌ |
| **FLUX.2-dev** | `black-forest-labs/FLUX.2-dev` | **FLUX [dev] Non-Commercial v2.0** | ⚠️ model no, outputs yes |
| **FLUX.1 Krea [dev]** | `black-forest-labs/FLUX.1-Krea-dev` | **FLUX.1 [dev] Non-Commercial** | ⚠️ same as FLUX.2-dev |
| Wan 2.2 VACE-Fun / Fun-InP | `PAI/Wan2.2-*` | ⚠️ **Unverified** | ⚠️ |
| FLUX.2 [klein] | `black-forest-labs/FLUX.2-klein` | ⚠️ **Unverified** | ⚠️ |
| **MiniMax-H3** (incl. NF4 conversions) | `MiniMax/MiniMax-H3`, `DiffSynth-Studio/MiniMax-H3-NF4` | **MiniMax H3 Community** | ⚠️ **territory-limited** |
| **MiniMax-H3 Fun ControlNet-Union** | `alibaba-pai/MiniMax-H3-Fun-Controlnet-Union` | **MiniMax H3 Community** (inherited) | ⚠️ same |

Two repos could not be read without authentication:

- The `PAI/` repos are Alibaba PAI derivatives of Apache-2.0 Wan 2.2 and are
  *expected* to inherit those terms — **not confirmed**.
- `FLUX.2-klein` is gated. BFL list klein access as part of the paid Builder
  tier, which suggests it is **not** free-for-commercial the way FLUX.1
  [schnell] was under Apache 2.0 — but the model card was unreadable, so treat
  this as unknown rather than either answer.

Check both model cards before relying on them for paid work.

The MiniMax H3 Community License is readable and permits commercial use, but
its terms are unusual and worth reading before any paid job touches an H3
model — the ControlNet-Union included, since it inherits them:

- **Territory.** The licence grants rights only within its "Applicable
  Territory", defined as worldwide **excluding the EU, the UK, South Korea and
  the USA**. There is no grant at all for use in those places; MiniMax invite
  anyone there to contact them for a separate licence.
- **Revenue.** Prior written authorisation from MiniMax is required above **$20M
  yearly revenue** from the products or services involved.
- **Attribution.** A commercial product or service using it must display
  "MiniMax H3" prominently in its interface, and redistribution has to carry the
  licence text and a NOTICE file.

The LTX-2.x Community License (the LTX-2.5 line, its LoRAs and the vendored
`ltx-core` / `ltx-pipelines` code) is free for any purpose, commercial
included, for entities under **$10M annual revenue**; at or above that a paid
Commercial Use Agreement is required for anything but non-commercial testing.
Two clauses matter in practice: Lightricks claim no rights in Outputs, and
section 6 forbids removing or disabling any watermarking, provenance metadata
or latent disclosure the model embeds in its output — do not strip those in
finishing.

---

## Upscaler weights (if you extend the model list)

The upscaling path currently uses only `realesrgan-x4plus` (BSD-3-Clause).
If you add a spandrel-backed model dropdown, note that **architecture licence
and weights licence are independent**:

- [spandrel](https://github.com/chaiNNer-org/spandrel) is MIT, and deliberately
  splits architectures — the main package holds only permissive ones (DAT, HAT,
  SPAN, RealPLKSR, ATD, DRCT, ESRGAN), while `spandrel_extra_arches` quarantines
  restrictive/copyleft ones (SRFormer, CodeFormer, Restormer, MAT, …).
- Community checkpoints on [OpenModelDB](https://openmodeldb.info/) carry their
  own terms and **many are CC-BY-NC**. `4x-UltraSharp` / `4x-UltraSharpV2` are
  CC-BY-NC-SA-4.0 and the author has stated the restriction extends to outputs.

Filter OpenModelDB by licence (CC0 / MIT / Apache / CC-BY) before shortlisting.
Ranking by benchmark score alone will walk you into an NC model.

---

## Python dependencies

Installed from PyPI via `pyproject.toml`, not vendored. The stack is
conventional and permissive — PyTorch (BSD-3), Hugging Face `transformers` /
`diffusers` / `accelerate` (Apache 2.0), FastAPI / Starlette / uvicorn (MIT/BSD),
NumPy / SciPy / scikit-image (BSD), Pillow (MIT-CMU), OpenEXR (BSD-3).

Three worth knowing about:

- **`sageattention`** — Apache 2.0, no commercial restriction. Supplies the INT8
  attention kernels the Wan DiT runs on. Note the deliberate omission alongside
  it: `flash-attn` is *not* installed, because it outranks sage-attn in
  DiffSynth's backend selection chain.
- **`opencv-python`** — Apache 2.0 for OpenCV 4.5.0+. The PyPI wheels bundle
  FFmpeg; if you ever redistribute a packaged build, that pulls in LGPL/GPL
  considerations depending on the build flags.
- **`basicsr`** — Apache 2.0, but effectively unmaintained and the source of the
  torchvision incompatibility that pushed the upscaler onto the ncnn path.

FFmpeg is invoked as an external binary (`subprocess`), not linked. Whether
your system FFmpeg is LGPL or GPL depends on how your distro built it — matters
only if you redistribute it.

---

## Maintenance

When adding a vendor package or model:

1. Record the licence for the **code** and the **weights** separately.
2. If either is non-commercial, add it to the restricted table at the top and
   note the permissive alternative.
3. If a repo is gated and you cannot verify, mark it ⚠️ Unverified rather than
   assuming it inherits its parent's licence.

Re-audit before any commercial engagement.
