# core/preprocessors/lotus_normals.py
"""
Lotus-D surface normals (jingheya/lotus-normal-d-v1-1).

Lotus fine-tunes Stable Diffusion 2 into a one-step predictor: encode the
image with the SD VAE, run the UNet once at t=999 with a task embedding, and
decode the result as a normal map. No noise is added, so the same frame
always gives the same normals, and there is no depth step to get wrong.

Why it is the default over depth-derived normals: those differentiate a depth
map, so any shape error in the depth (a lit wall read as a slope, wallpaper
stripes read as ribs) comes out as a hard fold or noise in the normals. Lotus
predicts surface orientation from the image directly. On the passesdemo3
test frame it took a flat wall's spread from 29 to 11 degrees and removed the
fold depth-derived normals put through the red backdrop.

Licence: weights and code are Apache-2.0. The base model is Stable Diffusion 2
(CreativeML Open RAIL++-M): commercial use is allowed, with its use
restrictions.

Not vendored: the upstream pipeline imports tensorboard and diffusers APIs
that have since moved. The inference is a single UNet call, done here with
diffusers' own building blocks.
"""

from pathlib import Path

import numpy as np

from fuk.paths import models_root

REPO = "jingheya/lotus-normal-d-v1-1"

# Download units as (label, pattern), patterns in the Models panel's
# models_root/<repo>/<pattern> layout ("unet/" = everything under unet/).
# model_index.json and the scheduler are left out: nothing here reads them.
COMPONENTS = [
    ("Lotus UNet", "unet/"),
    ("Lotus VAE", "vae/"),
    ("Lotus text encoder", "text_encoder/"),
    ("Lotus tokenizer", "tokenizer/"),
]

# The files loading actually needs, per component.
REQUIRED_FILES = {
    "unet/": ["config.json", "diffusion_pytorch_model.safetensors"],
    "vae/": ["config.json", "diffusion_pytorch_model.safetensors"],
    "text_encoder/": ["config.json", "model.safetensors"],
    "tokenizer/": ["vocab.json", "merges.txt", "tokenizer_config.json", "special_tokens_map.json"],
}

# Longest edge the image is resized to before inference. Lotus was trained
# around 768; 1024 keeps fine shapes (fingers, lamp pleats) without the high
# setting's tendency to invent facial detail — at 1536 eyes looking down came
# out open on the test frame, though fur and hair are smoother there.
DEFAULT_PROCESS_RES = 1024
PROCESS_RES_CHOICES = (768, 1024, 1536)

# The UNet's timestep for one-step regression (Lotus infer.py default).
_TIMESTEP = 999


def weights_dir() -> Path:
    return models_root() / REPO


def missing_weights() -> list[dict[str, str]]:
    """Components with a required file not on disk, as {label, model_id, pattern}."""
    root = weights_dir()
    missing = []
    for label, pattern in COMPONENTS:
        if not all((root / pattern / f).exists() for f in REQUIRED_FILES[pattern]):
            missing.append({"label": label, "model_id": REPO, "pattern": pattern})
    return missing


def availability() -> dict[str, object]:
    """Models-panel status: ready, or which components are missing."""
    missing = missing_weights()
    if not missing:
        return {"available": True, "detail": str(weights_dir())}
    return {
        "available": False,
        "missing": [f"{m['label']} ({REPO}/{m['pattern']})" for m in missing],
        "hint": "Download here, or it downloads on first use (about 4.1 GB).",
    }


def ensure_weights() -> Path:
    """Fetch any missing components into weights_dir(); return that folder."""
    missing = missing_weights()
    if missing:
        from huggingface_hub import snapshot_download

        root = weights_dir()
        print(f"[Lotus] Downloading {REPO} to {root} (about 4.1 GB, first use only)...")
        snapshot_download(
            REPO,
            local_dir=str(root),
            allow_patterns=[m["pattern"] + "*" for m in missing],
        )
        still = missing_weights()
        if still:
            raise RuntimeError(
                "Lotus normals weights incomplete after download: "
                + ", ".join(m["pattern"] for m in still)
            )
    return weights_dir()


def processing_size(h: int, w: int, process_res: int) -> tuple:
    """(h, w) to run at: longest edge = process_res, aspect kept, multiples of 8."""
    scale = process_res / max(h, w)
    return (max(8, round(h * scale / 8) * 8), max(8, round(w * scale / 8) * 8))


def to_fuk_frame(normals: np.ndarray) -> np.ndarray:
    """Lotus's frame (X left, Y up, Z toward camera) -> FUK's (X right, Y down, Z toward camera).

    Checked on the test frame: the tabletop came out +Y and the left side of a
    bowl +X in Lotus's own output.
    """
    out = normals.copy()
    out[..., 0] = -out[..., 0]
    out[..., 1] = -out[..., 1]
    return out


class LotusNormals:
    """Lotus-D normal estimator. Load once, call predict() per frame."""

    def __init__(self, device: str | None = None):
        import torch

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        # fp16 on GPU matched fp32 to 0.05 degrees mean (3 degrees worst pixel)
        # on the test frame, up to 2048px with no overflow, at about half the
        # VRAM. bf16 was 0.35 mean / 25 worst, so not that. CPU stays fp32.
        self.dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
        self.vae = None
        self.unet = None
        self._prompt_embeds = None
        self._task_emb = None

    @property
    def loaded(self) -> bool:
        return self.unet is not None

    def load(self) -> None:
        if self.loaded:
            return
        import torch
        from diffusers import AutoencoderKL, UNet2DConditionModel
        from transformers import CLIPTextModel, CLIPTokenizer

        root = str(ensure_weights())
        print(f"[Lotus] Loading {REPO} on {self.device} ({str(self.dtype).replace('torch.', '')})")
        self.vae = AutoencoderKL.from_pretrained(root, subfolder="vae", torch_dtype=self.dtype).to(self.device)
        self.unet = UNet2DConditionModel.from_pretrained(root, subfolder="unet", torch_dtype=self.dtype).to(self.device)

        # Lotus runs with an empty prompt, so the text encoder is only needed
        # for one embedding: compute it and let the encoder go.
        tokenizer = CLIPTokenizer.from_pretrained(root, subfolder="tokenizer")
        text_encoder = CLIPTextModel.from_pretrained(root, subfolder="text_encoder", torch_dtype=self.dtype).to(self.device)
        with torch.no_grad():
            ids = tokenizer([""], padding="max_length", max_length=tokenizer.model_max_length,
                            return_tensors="pt").input_ids.to(self.device)
            self._prompt_embeds = text_encoder(ids)[0]
        del text_encoder

        # Task switcher, as in Lotus infer.py: [1, 0] selects the dense
        # prediction (rather than image reconstruction) branch.
        task = torch.tensor([[1.0, 0.0]], device=self.device)
        self._task_emb = torch.cat([torch.sin(task), torch.cos(task)], dim=-1).to(self.dtype)

        if self.device.startswith("cuda"):
            torch.cuda.empty_cache()

    def predict(self, image_rgb: np.ndarray, process_res: int = DEFAULT_PROCESS_RES) -> np.ndarray:
        """
        Normals for one RGB image.

        Args:
            image_rgb: uint8 (H, W, 3) RGB
            process_res: longest edge to run at (see DEFAULT_PROCESS_RES)

        Returns:
            float32 (H, W, 3) unit normals in FUK's frame: X right, Y down,
            Z toward camera.
        """
        import torch
        import torch.nn.functional as F

        self.load()
        h, w = image_rgb.shape[:2]
        ph, pw = processing_size(h, w, int(process_res))

        x = torch.from_numpy(np.ascontiguousarray(image_rgb)).to(self.device)
        x = x.permute(2, 0, 1)[None].float() / 127.5 - 1.0
        if (ph, pw) != (h, w):
            x = F.interpolate(x, size=(ph, pw), mode="bilinear", align_corners=False,
                              antialias=(ph < h))

        with torch.no_grad():
            # The latent's mean, not a sample: keeps a frame's normals
            # identical run to run (the upstream pipeline samples).
            latent = self.vae.encode(x.to(self.dtype)).latent_dist.mode() * self.vae.config.scaling_factor
            pred = self.unet(
                latent,
                torch.tensor(_TIMESTEP, device=self.device),
                encoder_hidden_states=self._prompt_embeds,
                class_labels=self._task_emb,
                return_dict=False,
            )[0]
            out = self.vae.decode(pred / self.vae.config.scaling_factor, return_dict=False)[0].float()

            # Back to input size: bilinear per channel then renormalise, the
            # spherical mean of the neighbours (same rule as depth-derived
            # normals use; Lanczos overshoot would point vectors nowhere).
            if out.shape[-2:] != (h, w):
                out = F.interpolate(out, size=(h, w), mode="bilinear", align_corners=False,
                                    antialias=(h < ph))
            out = out / (out.norm(dim=1, keepdim=True) + 1e-8)

        normals = out[0].permute(1, 2, 0).cpu().numpy().astype(np.float32)
        if not np.isfinite(normals).all():
            raise RuntimeError("Lotus returned non-finite normals (numeric overflow)")
        return to_fuk_frame(normals)

    def unload(self) -> None:
        self.vae = None
        self.unet = None
        self._prompt_embeds = None
        self._task_emb = None
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()


__all__ = [
    "COMPONENTS",
    "DEFAULT_PROCESS_RES",
    "PROCESS_RES_CHOICES",
    "REPO",
    "LotusNormals",
    "availability",
    "ensure_weights",
    "missing_weights",
    "processing_size",
    "to_fuk_frame",
    "weights_dir",
]
