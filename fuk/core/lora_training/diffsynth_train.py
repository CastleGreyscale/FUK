"""
DiffSynth-Studio LoRA training — validation, dataset metadata, commands.

Ported from ~/ai/training/lora_backends/diffsynth.py. What changed in the port:

  * The trainer is FUK's own vendored DiffSynth (fuk/vendor/DiffSynth-Studio),
    run with FUK's own interpreter. Training and generation therefore share one
    tree, and the commit-parity check the external tooling needed is gone.
  * The command is `python -m accelerate.commands.launch` with the launch
    settings spelled out, rather than a bare `accelerate launch` that silently
    read ~/.cache/huggingface/accelerate/default_config.yaml (absent on a pod or
    a clean install).
  * Finished LoRAs land in FUK's scanned LoRA directory under the project name,
    so FUK's picker lists them as "<project>/epoch-N" without any copying.

Everything that decides *what* gets trained — the target module presets, the
model-family component split, the validate() refusals, the metadata format —
is carried over unchanged, because each of those encodes a failure that was
actually hit.

Nothing here imports torch at module level: the web server imports this to
validate and build commands, and the heavy work happens in the subprocess.
"""

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from .progress import ProgressSpec

# fuk/core/lora_training/diffsynth_train.py -> fuk/
FUK_DIR = Path(__file__).resolve().parents[2]
DIFFSYNTH_ROOT = FUK_DIR / "vendor" / "DiffSynth-Studio"
TRAIN_SCRIPT = DIFFSYNTH_ROOT / "examples" / "qwen_image" / "model_training" / "train.py"

# DiffSynth's own Qwen-Image LoRA target set, from
# examples/qwen_image/model_training/lora/Qwen-Image.sh. Matching it exactly is
# what keeps the resulting key names loadable by the generation pipeline.
DEFAULT_LORA_TARGETS = (
    "to_q,to_k,to_v,add_q_proj,add_k_proj,add_v_proj,to_out.0,to_add_out,"
    "img_mlp.net.2,img_mod.1,txt_mlp.net.2,txt_mod.1"
)

# musubi's networks.lora_qwen_image also adapts the MLP *input* projections
# (net.0.proj), 14 modules per block against DiffSynth's 12. net.0.proj is a
# 3072->12288 layer, so this is real adapter capacity, not a rounding detail.
# Verified by diffing the module sets of a musubi-trained LoRA against a
# DiffSynth-trained one.
MUSUBI_PARITY_TARGETS = DEFAULT_LORA_TARGETS + ",img_mlp.net.0.proj,txt_mlp.net.0.proj"

TARGET_PRESETS = {
    "default": DEFAULT_LORA_TARGETS,
    "diffsynth_default": DEFAULT_LORA_TARGETS,
    "musubi_parity": MUSUBI_PARITY_TARGETS,
}

# Component patterns, identical to FUK's model registry entry for qwen_image
# (fuk/config/models.json). Same weights, same layout, no download.
QWEN_IMAGE_COMPONENTS = (
    "transformer/diffusion_pytorch_model*.safetensors",
    "text_encoder/model*.safetensors",
    "vae/diffusion_pytorch_model.safetensors",
)

# Loaded by train.py besides the model components: QwenImageTrainingModule's
# default tokenizer and processor (we pass neither path).
TRAIN_LOADS = (
    ("Qwen/Qwen-Image", "tokenizer/"),
    ("Qwen/Qwen-Image-Edit", "processor/"),
)

# Which repo each component comes from. 2512 ships only a transformer and shares
# the rest with base Qwen-Image. Mirrors fuk/config/models.json, so training and
# generation load the same weights. An unlisted model_id takes every component
# from itself.
MODEL_FAMILIES = {
    "Qwen/Qwen-Image-2512": {
        "transformer/diffusion_pytorch_model*.safetensors": "Qwen/Qwen-Image-2512",
        "text_encoder/model*.safetensors": "Qwen/Qwen-Image",
        "vae/diffusion_pytorch_model.safetensors": "Qwen/Qwen-Image",
    },
}

# Base models the UI offers. Both Apache-2.0 (Qwen-Image-2.1 is not, and none
# of the existing Qwen LoRAs fit its DiT anyway).
BASE_MODELS = {
    "Qwen/Qwen-Image": "Qwen-Image",
    "Qwen/Qwen-Image-2512": "Qwen-Image 2512",
}

# DiffSynth matches --fp8_models / --offload_models by exact string equality
# against the full "<model_id>:<pattern>" entry, so a bare "dit" would match
# nothing and do nothing. These map the short names onto the exact strings.
COMPONENT_ALIASES = {
    "dit": "transformer/diffusion_pytorch_model*.safetensors",
    "transformer": "transformer/diffusion_pytorch_model*.safetensors",
    "text_encoder": "text_encoder/model*.safetensors",
    "vae": "vae/diffusion_pytorch_model.safetensors",
}

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")

# Below this fraction of lit pixels a control image counts as blank — a detector
# that found nothing returns an all-black frame rather than an error.
BLANK_COVERAGE = 0.002

# The In-Context-Control-Union LoRA, relative to models_root. Continuing it is
# what control training means here: rank and module set are fixed by it.
CONTROL_UNION_CHECKPOINT = "DiffSynth-Studio/Qwen-Image-In-Context-Control-Union/model.safetensors"


@dataclass
class Step:
    """One subprocess to run."""

    name: str
    argv: List[str]
    cwd: str
    label: str = ""
    env: Dict[str, str] = field(default_factory=dict)
    summary: Dict[str, str] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)

    def command_string(self) -> str:
        import shlex
        return " ".join(shlex.quote(a) for a in self.argv)


def accelerate_launch(script: Path) -> List[str]:
    """`accelerate launch` for one local GPU, independent of any user config."""
    return [
        sys.executable, "-m", "accelerate.commands.launch",
        "--num_processes", "1",
        "--num_machines", "1",
        "--mixed_precision", "bf16",
        "--dynamo_backend", "no",
        str(script),
    ]


def control_coverage(path: Path) -> float:
    """Fraction of a control image that carries signal.

    Detectors fail silently: openpose returns an all-black frame for a back view
    or a tight profile. Training on (blank control -> finished image) teaches
    "produce the subject regardless of the control", so those pairs are dropped.
    """
    from PIL import Image
    import numpy as np
    array = np.asarray(Image.open(path).convert("RGB"))
    return float((array.sum(axis=2) > 20).mean())


def inspect_lora(path) -> dict:
    """Rank and adapted modules of an existing LoRA, without loading weights."""
    import re
    from safetensors import safe_open

    ranks, modules = set(), set()
    with safe_open(str(path), framework="pt") as f:
        keys = list(f.keys())
        for key in keys:
            if ".lora_A" in key or ".lora_down" in key:
                ranks.add(f.get_slice(key).get_shape()[0])
                name = re.split(r"\.lora_(A|down)", key)[0]
                name = re.sub(r"^.*?transformer_blocks\.\d+\.", "", name)
                name = re.sub(r"^diffusion_model\.", "", name)
                modules.add(name)
    return {"ranks": sorted(ranks), "modules": sorted(modules), "keys": len(keys)}


class DiffSynthTrainer:
    name = "diffsynth"

    def __init__(self, overrides: Optional[Dict] = None):
        #: values that win over [training.diffsynth] (used by the smoke test)
        self.overrides = overrides or {}

    # ------------------------------------------------------------------
    # Config access
    # ------------------------------------------------------------------

    def _opt(self, config, key, default=None):
        if key in self.overrides:
            return self.overrides[key]
        return config.get("training", "diffsynth", key, default=default)

    def _model_id(self, config) -> Optional[str]:
        """Which model repo to train against.

        Only standard mode gets a default: musubi's edit_plus is Edit-2509
        while the repo staged locally is Edit-2511, and guessing between them
        would produce a quietly wrong model rather than an error.
        """
        explicit = self._opt(config, "model_id")
        if explicit:
            return explicit
        mode = config.get("training", "training_mode", default="standard")
        return "Qwen/Qwen-Image" if mode == "standard" else None

    def metadata_path(self, config) -> Path:
        return config.project_dir / f"{config.project_name}_diffsynth.jsonl"

    def control_dir(self, config) -> Optional[Path]:
        """Directory of control images, matched to the dataset by basename."""
        value = self._opt(config, "control_dir", None)
        if not value:
            return None
        path = Path(value)
        if not path.is_absolute():
            path = (config.project_dir / value).resolve()
        return path

    def control_for(self, image: Path, control_dir: Path) -> Optional[Path]:
        for ext in IMAGE_EXTENSIONS:
            candidate = control_dir / f"{image.stem}{ext}"
            if candidate.exists():
                return candidate
        return None

    def _lora_checkpoint(self, config) -> Optional[str]:
        return self._opt(config, "lora_checkpoint", None) or None

    def precompute_dir(self, config) -> Path:
        return Path(config.cache_dir) / "diffsynth_precompute"

    def output_location(self, config) -> Path:
        return config.get_output_dir() / config.project_name

    def dataset_images(self, config) -> List[Path]:
        dataset_dir = Path(config.dataset_dir)
        if not dataset_dir.exists():
            return []
        return sorted(p for p in dataset_dir.rglob("*")
                      if p.suffix.lower() in IMAGE_EXTENSIONS and p.is_file())

    def progress_spec(self, config) -> Optional[ProgressSpec]:
        """DiffSynth's tqdm restarts every epoch and shows no loss, so the run is
        tracked from loss.csv instead.

        One step is one dataset item: on_step_end fires per dataloader item
        whatever gradient_accumulation_steps is, and UnifiedDataset's length is
        rows x dataset_repeat.
        """
        if self._opt(config, "precompute", False):
            items = sum(1 for _ in self.precompute_dir(config).rglob("*.pth"))
        else:
            path = self.metadata_path(config)
            if not path.exists():
                return None
            with open(path, encoding="utf-8") as f:
                items = sum(1 for line in f if line.strip())
        if items == 0:
            return None

        repeat = int(config.get("dataset", "num_repeats", default=1))
        save_steps = int(self._opt(config, "save_steps", 0) or 0)
        return ProgressSpec(
            loss_csv=self.output_location(config) / "loss.csv",
            epochs=int(config.get_training_param("max_epochs", 16)),
            steps_per_epoch=items * repeat,
            epoch_file=None if save_steps else "epoch-{index}",
        )

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def validate(self, config) -> List[str]:
        errors = []

        if not TRAIN_SCRIPT.exists():
            errors.append(f"Training script not found: {TRAIN_SCRIPT}")

        mode = config.get("training", "training_mode", default="standard")
        if self._model_id(config) is None:
            errors.append(
                f"training_mode is {mode!r}, which has no default model.\n"
                f"   Set [training.diffsynth] model_id explicitly."
            )
        else:
            for mid, pattern in self._components(config):
                repo = config.models_root / mid
                if not repo.exists():
                    errors.append(f"Model weights not found: {repo} (needed for {pattern})")

        if not Path(config.dataset_dir).exists():
            errors.append(f"Dataset directory not found: {config.dataset_dir}")
        elif not self.dataset_images(config):
            errors.append(f"No images in {config.dataset_dir}")

        # fp8 turns on DiffSynth's VRAM-management path, whose offload step calls
        # getattr(torch, pipe.device_type).empty_cache(). Under
        # enable_model_cpu_offload the device is "cpu", and torch.cpu has no
        # empty_cache() -- so the pair crashes a few steps in, after the load.
        if self._opt(config, "fp8_models", "") and self._opt(config, "enable_model_cpu_offload", False):
            errors.append(
                "fp8_models and enable_model_cpu_offload cannot be combined: fp8 enables\n"
                "   DiffSynth's VRAM-management path, which calls torch.cpu.empty_cache()\n"
                "   under CPU offload, and that does not exist. Pick one."
            )

        control_dir = self.control_dir(config)
        if control_dir is not None and not control_dir.exists():
            errors.append(f"Control image folder not found: {control_dir} (run the Control step first)")

        # Continuing an existing LoRA only works if rank and adapted modules
        # match. DiffSynth loads the checkpoint with strict=False, so a mismatch
        # is not an error there -- it silently trains a different thing.
        checkpoint = self._lora_checkpoint(config)
        if checkpoint:
            ckpt_path = Path(checkpoint)
            if not ckpt_path.exists():
                errors.append(f"lora_checkpoint not found: {ckpt_path}")
            else:
                try:
                    info = inspect_lora(ckpt_path)
                except Exception as exc:
                    errors.append(f"Could not read lora_checkpoint {ckpt_path}: {exc}")
                    info = None
                if info:
                    network_dim = config.get_training_param("network_dim", 32)
                    if info["ranks"] and network_dim not in info["ranks"]:
                        errors.append(
                            f"lora_checkpoint rank mismatch: {ckpt_path.name} is rank "
                            f"{'/'.join(str(r) for r in info['ranks'])}, but network_dim = {network_dim}."
                        )
                    configured = [t for t in self._target_modules(config).split(",") if t]
                    ckpt_modules = info["modules"]
                    unmatched_ckpt = [m for m in ckpt_modules
                                      if not any(m == t or m.endswith("." + t) for t in configured)]
                    unmatched_cfg = [t for t in configured
                                     if not any(m == t or m.endswith("." + t) for m in ckpt_modules)]
                    if unmatched_ckpt or unmatched_cfg:
                        errors.append(
                            f"lora_checkpoint target mismatch: {ckpt_path.name} adapts "
                            f"{len(ckpt_modules)} module types per block, lora_target_modules names "
                            f"{len(configured)}. The control-union model uses DiffSynth's 12-module "
                            f"set: pair it with lora_target_modules = \"default\"."
                        )

        preset = self._opt(config, "preset_lora_path", "")
        if preset and not Path(preset).exists():
            errors.append(f"preset_lora_path not found: {preset}")

        log_with = config.get("training", "advanced", "log_with", default="")
        if log_with in ("tensorboard", "wandb", "swanlab"):
            import importlib.util
            if importlib.util.find_spec(log_with) is None:
                errors.append(f"log_with = {log_with!r}, but {log_with!r} is not installed.")

        for key in ("fp8_models", "offload_models"):
            unknown = self._unknown_components(self._opt(config, key, ""))
            if unknown:
                errors.append(
                    f"{key}: unknown component name(s) {', '.join(repr(u) for u in unknown)}. "
                    f"Use: {', '.join(sorted(COMPONENT_ALIASES))}, or a full \"<model_id>:<pattern>\"."
                )

        height = self._opt(config, "height", None)
        width = self._opt(config, "width", None)
        if (height is None) != (width is None):
            errors.append("height and width must be set together (or neither).")

        # --- Settings that would change the result if ignored -------------
        advanced = config.get("training", "advanced", default={})

        network_dim = config.get_training_param("network_dim", 32)
        network_alpha = config.get_training_param("network_alpha", None)
        if network_alpha is not None and network_alpha != network_dim:
            errors.append(
                f"network_alpha = {network_alpha} cannot be honoured: DiffSynth always sets "
                f"lora_alpha = lora_rank ({network_dim}), so the LoRA would come out "
                f"{network_dim / network_alpha:.3g}x stronger than configured. Set network_alpha = {network_dim}."
            )

        if config.get_training_param("text_encoder_lr", 0):
            errors.append("text_encoder_lr cannot be honoured: this trains the DiT only. Set it to 0.")
        if config.get_advanced_param("lr_scheduler", None):
            errors.append("lr_scheduler cannot be honoured: DiffSynth uses a constant rate. Clear it.")
        if config.get_advanced_param("lr_warmup_steps", 0):
            errors.append("lr_warmup_steps cannot be honoured: DiffSynth has no warmup. Set it to 0.")
        for key in ("min_snr_gamma", "noise_offset", "adaptive_noise_scale"):
            if advanced.get(key, 0):
                errors.append(f"{key} cannot be honoured: DiffSynth's flow-match loss has no such term.")
        if advanced.get("enable_ip_adapter", False):
            errors.append("enable_ip_adapter cannot be honoured by DiffSynth's training script.")

        return errors

    def warnings(self, config) -> List[str]:
        """Capabilities DiffSynth lacks. Loud, but not worth refusing the run."""
        notes = []
        training = config.get("training", default={})
        advanced = config.get("training", "advanced", default={})
        dataset = config.get("dataset", default={})

        if advanced.get("enable_sample_prompts", False):
            notes.append("Sample prompts are not run during DiffSynth training; "
                         "compare epochs in the Image tab afterwards.")

        save_every = config.get_training_param("save_every_n_epochs", None)
        if save_every and save_every != 1 and not int(self._opt(config, "save_steps", 0) or 0):
            notes.append(f"save_every_n_epochs = {save_every} is not applied: DiffSynth saves every epoch.")

        for key, text in (("blocks_to_swap", "use enable_model_cpu_offload instead"),
                          ("fp8_mode", "use [training.diffsynth] fp8_models instead")):
            if training.get(key):
                notes.append(f"{key} has no DiffSynth equivalent ({text}).")

        optimizer = config.get_training_param("optimizer", None)
        if optimizer and not self._opt(config, "optimizer"):
            notes.append(f"optimizer = {optimizer!r} is not applied: DiffSynth uses torch.optim.AdamW.")

        unsupported = [k for k in ("shuffle_caption", "caption_dropout_rate", "caption_dropout_every_n_epochs",
                                   "caption_tag_dropout_rate", "color_aug", "random_crop", "flip_aug")
                       if dataset.get(k)]
        if unsupported:
            notes.append(f"[dataset] {', '.join(unsupported)} not applied: DiffSynth uses captions verbatim "
                         f"and only resizes to max_pixels.")
        return notes

    # ------------------------------------------------------------------
    # Dataset preparation
    # ------------------------------------------------------------------

    def write_metadata(self, config):
        """Turn dataset/ + sidecar captions into DiffSynth metadata (JSONL).

        JSONL rather than the upstream CSV: captions routinely contain commas
        and quotes, and one mis-parsed row is a silently corrupt training pair.
        """
        dataset_dir = Path(config.dataset_dir)
        extension = config.get("dataset", "caption_extension", default=".txt")
        control_dir = self.control_dir(config)
        min_coverage = float(self._opt(config, "min_control_coverage", BLANK_COVERAGE) or 0)

        rows, missing, no_control, blank = [], [], [], []
        for image in self.dataset_images(config):
            caption_file = image.with_suffix(extension)
            if not caption_file.exists():
                missing.append(image.name)
                continue
            row = {"image": str(image.relative_to(dataset_dir)),
                   "prompt": caption_file.read_text(encoding="utf-8").strip()}
            if control_dir is not None:
                control = self.control_for(image, control_dir)
                if control is None:
                    no_control.append(image.name)
                    continue
                if min_coverage > 0 and control_coverage(control) < min_coverage:
                    blank.append(image.name)
                    continue
                row["context_image"] = str(control)  # absolute; may live outside dataset_dir
            rows.append(row)

        path = self.metadata_path(config)
        with open(path, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        return path, len(rows), missing, no_control, blank

    def prepare(self, config) -> List[str]:
        path, count, missing, no_control, blank = self.write_metadata(config)
        control_dir = self.control_dir(config)
        kind = "image/caption/control triples" if control_dir else "image/caption pairs"
        notes = [f"Dataset metadata: {path.name} ({count} {kind})"]

        def _warn(names, reason):
            shown = ", ".join(names[:5])
            more = f" (+{len(names) - 5} more)" if len(names) > 5 else ""
            notes.append(f"⚠️  {len(names)} image(s) skipped, {reason}: {shown}{more}")

        if missing:
            _warn(missing, "no caption file")
        if no_control:
            _warn(no_control, "no matching control image")
        if blank:
            _warn(blank, "control image is blank (detector found nothing)")
        if count == 0:
            notes.append("⚠️  No usable images — training would have nothing to read.")
        return notes

    # ------------------------------------------------------------------
    # Command building
    # ------------------------------------------------------------------

    def _components(self, config) -> List[tuple]:
        model_id = self._model_id(config)
        family = MODEL_FAMILIES.get(model_id, {})
        return [(family.get(pattern, model_id), pattern) for pattern in QWEN_IMAGE_COMPONENTS]

    def weight_parts(self, config) -> List[tuple]:
        """Every (model_id, pattern) under models_root a run reads.

        The model components, the tokenizer and processor train.py loads by
        default (QwenImageTrainingModule), and the lora_checkpoint a control run
        continues when it sits in models_root. Used to stage a run elsewhere
        (the RunPod pod), where DIFFSYNTH_SKIP_DOWNLOAD makes any gap an error.
        """
        parts = list(self._components(config)) + list(TRAIN_LOADS)
        checkpoint = self._lora_checkpoint(config)
        if checkpoint:
            try:
                rel = Path(checkpoint).relative_to(config.models_root)
            except ValueError:
                rel = None
            if rel is not None and len(rel.parts) > 2:
                parts.append(("/".join(rel.parts[:2]), "/".join(rel.parts[2:])))
        return parts

    def _model_arg(self, config) -> str:
        return ",".join(f"{mid}:{pattern}" for mid, pattern in self._components(config))

    def _expand_components(self, config, value: str) -> str:
        by_pattern = {pattern: mid for mid, pattern in self._components(config)}
        out = []
        for part in str(value).split(","):
            part = part.strip()
            if not part:
                continue
            if ":" in part:
                out.append(part)
            elif part in COMPONENT_ALIASES:
                pattern = COMPONENT_ALIASES[part]
                out.append(f"{by_pattern[pattern]}:{pattern}")
            else:
                raise ValueError(f"unknown component name {part!r}")
        return ",".join(out)

    def _unknown_components(self, value) -> List[str]:
        if not value:
            return []
        return [p.strip() for p in str(value).split(",")
                if p.strip() and ":" not in p and p.strip() not in COMPONENT_ALIASES]

    def env(self, config) -> dict:
        """Point DiffSynth at FUK's staged weights and forbid downloads.

        models_root holds full HF-layout repos under <org>/<repo>, which is
        DIFFSYNTH_MODEL_BASE_PATH's layout. SKIP_DOWNLOAD makes a missing
        component an error instead of a silent multi-gigabyte fetch.
        """
        return {
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "DIFFSYNTH_MODEL_BASE_PATH": str(config.models_root),
            "DIFFSYNTH_SKIP_DOWNLOAD": "TRUE",
            "TOKENIZERS_PARALLELISM": "false",
            # The vendored tree first, whatever the venv has installed.
            "PYTHONPATH": str(DIFFSYNTH_ROOT),
            "PYTHONUNBUFFERED": "1",
        }

    def _common_args(self, config) -> List[str]:
        dataset = config.get("dataset", default={})
        max_pixels = int(self._opt(config, "max_pixels", 0) or 0)
        if not max_pixels:
            resolution = dataset.get("resolution", 1024)
            if isinstance(resolution, (list, tuple)):
                max_pixels = int(resolution[0]) * int(resolution[1] if len(resolution) > 1 else resolution[0])
            else:
                max_pixels = int(resolution) * int(resolution)

        args = [
            "--dataset_base_path", str(config.dataset_dir),
            "--max_pixels", str(max_pixels),
            "--dataset_repeat", str(dataset.get("num_repeats", 1)),
            "--dataset_num_workers", str(self._opt(config, "dataset_num_workers", 2)),
            "--model_id_with_origin_paths", self._model_arg(config),
        ]

        height = self._opt(config, "height", None)
        width = self._opt(config, "width", None)
        if (height is None) != (width is None):
            raise ValueError("diffsynth height and width must be set together")
        if height is not None:
            args.extend(["--height", str(height), "--width", str(width)])

        for flag, key in (("--fp8_models", "fp8_models"), ("--offload_models", "offload_models")):
            value = self._opt(config, key, "")
            if value:
                args.extend([flag, self._expand_components(config, value)])

        value = self._opt(config, "quant_options", "")
        if value:
            args.extend(["--quant_options", str(value)])

        if self._opt(config, "enable_model_cpu_offload", False):
            args.append("--enable_model_cpu_offload")
        # Optimizer moments are ~8 bytes per trainable parameter, so they matter
        # at rank 64. Moving them to CPU keeps a high-rank run on a 24GB card.
        if self._opt(config, "enable_optimizer_cpu_offload", False):
            args.append("--enable_optimizer_cpu_offload")

        threshold = self._opt(config, "cpu_offload_split_threshold", None)
        if threshold:
            args.extend(["--cpu_offload_split_threshold", str(threshold)])

        # data_file_keys tells UnifiedDataset which columns are files to load;
        # extra_inputs forwards them into the pipeline. One without the other
        # silently does nothing.
        extra = self._extra_inputs(config)
        if extra:
            args.extend(["--data_file_keys", "image," + ",".join(extra)])
            args.extend(["--extra_inputs", ",".join(extra)])
        return args

    def _extra_inputs(self, config) -> List[str]:
        explicit = self._opt(config, "extra_inputs", None)
        if explicit:
            return [p.strip() for p in str(explicit).split(",") if p.strip()]
        if self.control_dir(config) is not None:
            return ["context_image"]
        return []

    def _target_modules(self, config) -> str:
        value = str(self._opt(config, "lora_target_modules", "default"))
        return TARGET_PRESETS.get(value, value)

    def _lora_args(self, config) -> List[str]:
        network_dim = config.get_training_param("network_dim", 32)
        args = [
            "--lora_base_model", "dit",
            "--lora_target_modules", self._target_modules(config),
            "--lora_rank", str(network_dim),
            # Strips the training wrapper's prefix so the keys match what the
            # generation pipeline expects to load.
            "--remove_prefix_in_ckpt", "pipe.dit.",
        ]
        checkpoint = self._lora_checkpoint(config)
        if checkpoint:
            args.extend(["--lora_checkpoint", str(checkpoint)])
        preset = self._opt(config, "preset_lora_path", "")
        if preset:
            args.extend(["--preset_lora_path", str(preset)])
            args.extend(["--preset_lora_model", str(self._opt(config, "preset_lora_model", "dit"))])
        return args

    def cache_steps(self, config) -> List[Step]:
        """One precompute pass (latents + text embeddings), only when asked for."""
        if not self._opt(config, "precompute", False):
            return []
        output_dir = self.precompute_dir(config)
        output_dir.mkdir(parents=True, exist_ok=True)
        argv = accelerate_launch(TRAIN_SCRIPT)
        argv += self._common_args(config)
        argv += ["--dataset_metadata_path", str(self.metadata_path(config))]
        argv += self._lora_args(config)
        argv += ["--task", "sft:data_process", "--output_path", str(output_dir)]
        return [Step(name="cache", label="Precomputing latents + text embeddings...",
                     argv=argv, cwd=str(DIFFSYNTH_ROOT), env=self.env(config))]

    def train_step(self, config) -> Step:
        advanced = config.get("training", "advanced", default={})

        learning_rate = config.get_training_param("learning_rate", "1e-4")
        unet_lr = config.get_training_param("unet_lr", None)
        effective_lr = unet_lr if unet_lr is not None else learning_rate
        max_epochs = config.get_training_param("max_epochs", 16)
        network_dim = config.get_training_param("network_dim", 32)

        output_dir = self.output_location(config)
        output_dir.mkdir(parents=True, exist_ok=True)
        precompute = self._opt(config, "precompute", False)

        argv = accelerate_launch(TRAIN_SCRIPT)
        if precompute:
            argv += ["--dataset_base_path", str(self.precompute_dir(config))]
            argv += ["--dataset_repeat", str(config.get("dataset", "num_repeats", default=1))]
            argv += ["--dataset_num_workers", str(self._opt(config, "dataset_num_workers", 2))]
            argv += ["--model_id_with_origin_paths", self._model_arg(config)]
            argv += ["--task", "sft:train"]
        else:
            argv += self._common_args(config)
            argv += ["--dataset_metadata_path", str(self.metadata_path(config))]

        argv += self._lora_args(config)
        argv += ["--learning_rate", str(effective_lr),
                 "--num_epochs", str(max_epochs),
                 "--output_path", str(output_dir)]

        if advanced.get("use_gradient_checkpointing", True):
            argv.append("--use_gradient_checkpointing")
        if self._opt(config, "use_gradient_checkpointing_offload", False):
            argv.append("--use_gradient_checkpointing_offload")

        grad_accum = advanced.get("gradient_accumulation_steps", 1)
        if grad_accum > 1:
            argv.extend(["--gradient_accumulation_steps", str(grad_accum)])

        weight_decay = self._opt(config, "weight_decay", None)
        if weight_decay is not None:
            argv.extend(["--weight_decay", str(weight_decay)])
        optimizer = self._opt(config, "optimizer", "")
        if optimizer:
            argv.extend(["--customized_optimizer", str(optimizer)])
        save_steps = int(self._opt(config, "save_steps", 0) or 0)
        if save_steps:
            argv.extend(["--save_steps", str(save_steps)])

        resume = advanced.get("resume_from_checkpoint", "")
        if resume:
            resume_path = resume if resume.startswith("/") else str(output_dir / resume)
            argv.extend(["--resume_from_checkpoint", resume_path])

        trainable = self._opt(config, "trainable_models", "")
        if trainable:
            argv.extend(["--trainable_models", str(trainable)])
        if self._opt(config, "find_unused_parameters", True):
            argv.append("--find_unused_parameters")

        # Every step's loss to loss.csv: the ETA and loss curve come from it.
        argv.append("--enable_csv_log")

        log_with = advanced.get("log_with", "")
        if log_with == "tensorboard":
            argv.append("--enable_tensorboard_log")
        elif log_with == "wandb":
            argv.append("--enable_wandb_log")

        summary = {
            "Project": config.project_name,
            "Model": self._model_id(config),
            "Output": str(output_dir),
            "Epochs": str(max_epochs),
            "Learning rate": str(effective_lr),
            "LoRA rank": f"{network_dim} (alpha = rank, scale 1.0)",
            "Control": str(self.control_dir(config) or "none"),
        }
        notes = [f"Checkpoints land as {output_dir.name}/epoch-N.safetensors; "
                 f"FUK's LoRA picker lists them as \"{output_dir.name}/epoch-N\"."]

        return Step(name="train", label="Training LoRA (DiffSynth)", argv=argv,
                    cwd=str(DIFFSYNTH_ROOT), env=self.env(config),
                    summary=summary, notes=notes)
