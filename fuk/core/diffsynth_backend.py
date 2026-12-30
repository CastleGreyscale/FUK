"""
DiffSynth Backend for FUK

Unified generation backend using DiffSynth-Studio 2.0 pipelines.
Fully data-driven — all model definitions live in models.json.
Add new models by editing JSON, no code changes needed.
"""

from __future__ import annotations  # Makes type hints lazy (Python 3.7+)

import sys
from pathlib import Path
from fuk.paths import models_root as _fuk_models_root
# Ensure NVRTC can find JIT compilation builtins (pip-installed CUDA libs)
import os, site
_site_packages = site.getsitepackages()[0] if site.getsitepackages() else ""
for _nvrtc_candidate in [
    os.path.join(_site_packages, "nvidia", "cu13", "lib"),
    os.path.join(_site_packages, "nvidia", "cuda_nvrtc", "lib"),
]:
    if os.path.isdir(_nvrtc_candidate):
        os.environ["LD_LIBRARY_PATH"] = (
            _nvrtc_candidate + ":" + os.environ.get("LD_LIBRARY_PATH", "")
        )
        break

# ---------------------------------------------------------------------------
# Vendor path setup – core/ and vendor/ are siblings under the same root
# ---------------------------------------------------------------------------
_THIS_DIR = Path(__file__).resolve().parent          # …/fuk/fuk/core
_VENDOR_DIR = _THIS_DIR.parent / "vendor"            # …/fuk/fuk/vendor
_DIFFSYNTH_DIR = _VENDOR_DIR / "DiffSynth-Studio"

if _DIFFSYNTH_DIR.exists():
    if str(_DIFFSYNTH_DIR) not in sys.path:
        sys.path.insert(0, str(_DIFFSYNTH_DIR))
else:
    print(f"⚠  DiffSynth-Studio not found at {_DIFFSYNTH_DIR}")
    print(f"   Expected vendor layout: vendor/DiffSynth-Studio/diffsynth/...")

# core/ itself must be importable for bare sibling imports (perf_monitor,
# pipeline runners) even when this module is imported as core.diffsynth_backend.
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

# ---------------------------------------------------------------------------

import os
import time
import torch
from core import device as accel
from typing import Optional, Dict, Any, List
import json

from perf_monitor import record_timing
from encode_cache import install_encode_cache
from pipeline_base import cancel_between_steps
# Imported for its import-time side effect: folds Qwen's causal conv3d to a 2D
# conv for single-frame input, which is what keeps a 2048x2048 image decode
# from asking for a 20 GiB im2col workspace. Lives here so every entry point
# that touches a Qwen VAE picks it up, not just the image pipeline.
import qwen_vae_patch  # noqa: F401
import ltx_memory  # noqa: F401
from core import fp8_compute


#from latent_manager import LatentManager


# ---------------------------------------------------------------------------
# Pipeline class registry (populated after DiffSynth import)
# ---------------------------------------------------------------------------
PIPELINE_CLASSES = {}


# Both spellings of the CUDA allocator config variable. torch 2.9 warns that
# the first is deprecated but is still the only one it actually parses; see the
# evidence in _setup_diffsynth_env. Set both, trust neither warning.
ALLOC_CONF_VARS = ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF")


# ---------------------------------------------------------------------------
# Precision modes — orthogonal to the VRAM presets, which only decide *where*
# weights live. "weights" changes what gets loaded, so it is part of the
# pipeline cache key; "compute" is toggled on the cached pipeline per run
# (core/fp8_compute.py). Both apply to the denoiser only — text encoders and
# VAEs always load in bf16, since rounding there shows up as pixel noise.
# The default per family comes from vram.precision_default in defaults_vram.json.
# ---------------------------------------------------------------------------
PRECISIONS = {
    "bf16": {
        "label": "bf16 — full quality",
        "description": "No quantization. The reference look.",
        "weights": None, "compute": False,
    },
    "fp8_weights": {
        "label": "FP8 weights",
        "description": "Denoiser weights stored in FP8: half the RAM and transfer, bf16 math. Minor drift.",
        "weights": "fp8", "compute": False,
    },
    "fp8_compute": {
        "label": "FP8 compute",
        "description": "bf16 weights, FP8 tensor-core matmuls (Ada/Hopper). Faster maths, small tone drift.",
        "weights": None, "compute": True,
    },
    "fp8": {
        "label": "FP8 weights + compute",
        "description": "Both: least memory traffic and fastest maths. Most drift of the FP8 modes.",
        "weights": "fp8", "compute": True,
    },
    "nf4": {
        "label": "NF4 4-bit weights (last resort)",
        "description": "bitsandbytes 4-bit denoiser. Only for a model that will not otherwise load; check the output.",
        "weights": "nf4", "compute": False,
    },
}

# Presets that predate the split mixed precision into placement. They still
# resolve, as (placement preset, precision), so saved settings keep working.
LEGACY_PRESETS = {
    "medium": ("low", "fp8_weights"),
    "quant_nf4": ("low", "nf4"),
}


def _log(category: str, message: str, level: str = "info"):
    """Logging helper matching FUK server style."""
    from datetime import datetime
    timestamp = datetime.now().strftime("%H:%M:%S.%f")[:-3]
    colors = {
        'info': '\033[96m', 'success': '\033[92m',
        'warning': '\033[93m', 'error': '\033[91m', 'end': '\033[0m',
    }
    symbols = {'info': '', 'success': '✔ ', 'warning': '⚠ ', 'error': '✗ '}
    color = colors.get(level, colors['info'])
    symbol = symbols.get(level, '')
    print(f"{color}[{timestamp}] {symbol}[{category}] {message}{colors['end']}", flush=True)


class DiffSynthBackend:
    """
    Unified, data-driven backend for all DiffSynth generation.

    All model definitions come from models.json — adding a new model
    is a JSON edit, not a code change.
    """

    def __init__(self, config_dir: Path):
        self.config_dir = Path(config_dir)
        self.models_config = self._load_config("models.json")
        self.defaults_config = self._load_defaults()

        # Setup DiffSynth environment and import pipelines
        self._setup_diffsynth_env()

        # Build alias lookup  (e.g. "i2v-A14B" → "wan_i2v_a14b")
        self._alias_map: Dict[str, str] = {}
        for key, entry in self.models_config.items():
            if key.startswith("_") or not isinstance(entry, dict):
                continue
            for alias in entry.get("aliases", []):
                self._alias_map[alias] = key

        # Cached pipelines keyed by pipeline_cache_key()
        self.pipelines: Dict[str, Any] = {}
        # Precision for the generation in flight; set by run(). Generations are
        # serialized, so per-run state on the backend is safe.
        self._precision = "bf16"
        self._active_user_loras: Dict[str, List[tuple]] = {}  # cache_key → [(path, alpha), ...]
        self._model_lora_config: Dict[str, dict] = {}  # cache_key → model lora config from models.json
        self._model_lora_alpha: Dict[str, float] = {}   # cache_key → current model LoRA alpha
        #self.latent_manager = LatentManager()

        # Scan for available LoRA files
        self._lora_registry: Dict[str, dict] = {}
        self._scan_lora_dirs()

        # --- Pipeline runners ---
        # Each runner handles one generation family (image, video, chain, etc.)
        # Runners hold a back-reference to this hub for pipeline/LoRA access.
        # Import here to avoid circular imports at module level.
        self.runners: Dict[str, Any] = {}
        self._register_runners()

        model_keys = [k for k in self.models_config if not k.startswith("_") and isinstance(self.models_config[k], dict)]
        _log("BACKEND", "DiffSynth Backend initialized", "success")
        _log("BACKEND", f"Config: {config_dir}")
        _log("BACKEND", f"Models: {model_keys}")
        if self._alias_map:
            _log("BACKEND", f"Aliases: {dict(self._alias_map)}")
        if self._lora_registry:
            _log("BACKEND", f"LoRAs: {list(self._lora_registry.keys())}")

    # ------------------------------------------------------------------
    # Runner registry
    # ------------------------------------------------------------------

    def _register_runners(self):
        import importlib, sys
        
        # Ensure core/ is importable (runner files live alongside this file)
        core_dir = str(Path(__file__).resolve().parent)
        if core_dir not in sys.path:
            sys.path.insert(0, core_dir)
        
        try:
            from qwen_pipeline import QwenPipelineRunner
            self.runners["image"] = QwenPipelineRunner(self)
        except ImportError as e:
            _log("BACKEND", f"QwenPipelineRunner not available: {e}", "warning")

        try:
            from wan_pipeline import WanPipelineRunner
            self.runners["video"] = WanPipelineRunner(self)
        except ImportError:
            _log("BACKEND", "WanPipelineRunner not found — using inline generate_video()", "warning")

        try:
            from flux2_pipeline import Flux2PipelineRunner
            self.runners["flux2"] = Flux2PipelineRunner(self)
        except ImportError as e:
            _log("BACKEND", f"Flux2PipelineRunner not available: {e}", "warning")

        try:
            from ltx2_pipeline import LTX2PipelineRunner
            self.runners["ltx2"] = LTX2PipelineRunner(self)
        except ImportError as e:
            _log("BACKEND", f"LTX2PipelineRunner not available: {e}", "warning")

        try:
            from minimax_h3_pipeline import MiniMaxH3PipelineRunner
            self.runners["minimax_h3"] = MiniMaxH3PipelineRunner(self)
        except ImportError as e:
            _log("BACKEND", f"MiniMaxH3PipelineRunner not available: {e}", "warning")

        try:
            from qwen_video_edit_pipeline import QwenVideoEditPipelineRunner
            self.runners["qwen_video_edit"] = QwenVideoEditPipelineRunner(self)
        except ImportError as e:
            _log("BACKEND", f"QwenVideoEditPipelineRunner not available: {e}", "warning")

        try:
            from krea2_pipeline import Krea2PipelineRunner
            self.runners["krea2"] = Krea2PipelineRunner(self)
        except ImportError as e:
            _log("BACKEND", f"Krea2PipelineRunner not available: {e}", "warning")

        try:
            from qwen21_pipeline import QwenImage21PipelineRunner
            self.runners["qwen21"] = QwenImage21PipelineRunner(self)
        except ImportError as e:
            _log("BACKEND", f"QwenImage21PipelineRunner not available: {e}", "warning")

        try:
            from threed_pipeline import ThreeDPipelineRunner
            self.runners["threed"] = ThreeDPipelineRunner(self)
        except ImportError as e:
            _log("BACKEND", f"ThreeDPipelineRunner not available: {e}", "warning")

        # Future runners:
        # from chained_pipeline import ChainedPipelineRunner
        # self.runners["chain"] = ChainedPipelineRunner(self)

        if self.runners:
            _log("BACKEND", f"Runners: {list(self.runners.keys())}")

    def run(self, family: str, **kwargs) -> Dict[str, Any]:
        """
        Dispatch generation to the appropriate runner.

        When a model is specified, auto-detects the runner from the model's
        pipeline type (e.g. flux2 models route to Flux2PipelineRunner even
        when called with family="image"). Falls back to family-based routing.

        Usage:
            backend.run("image", prompt="...", model="qwen_image", ...)
            backend.run("image", prompt="...", model="flux2_dev", ...)
            backend.run("video", prompt="...", task="wan_i2v_a14b", ...)
        """
        # Precision is consumed here rather than threaded through every runner:
        # get_pipeline() reads it for the cache key and the FP8-compute toggle.
        self._precision = self.resolve_precision(kwargs.pop("precision", None), family)
        # Image runners take cancel_check themselves; this one works for any
        # runner, at the pipeline's step (see pipeline_base.cancel_between_steps).
        step_cancel_check = kwargs.pop("step_cancel_check", None)

        # Auto-detect runner from model pipeline type when possible
        model_name = kwargs.get("model") or kwargs.get("task")
        runner = None
        if model_name:
            # Only the lookup is guarded. The generate() call must stay outside
            # the try: a runner's own ValueError/KeyError (a shape check deep in
            # the pipeline, say) would otherwise be swallowed and the request
            # silently re-run on the family runner — which then calls the cached
            # pipeline with the wrong family's kwargs and buries the real error
            # under an "unexpected keyword argument".
            try:
                model_type = self.resolve_model_type(model_name)
                pipeline_type = self.get_model_entry(model_type).get("pipeline")
                runner = self.runners.get(pipeline_type) if pipeline_type else None
            except (ValueError, KeyError):
                pass
        if not runner:
            runner = self.runners.get(family)
        if runner:
            with cancel_between_steps(step_cancel_check):
                return runner.generate(**kwargs)
        raise ValueError(
            f"No runner for family '{family}'. "
            f"Available: {list(self.runners.keys())}. "
            f"Ensure pipeline runner files are in the core/ directory."
        )

    # ------------------------------------------------------------------
    # DiffSynth environment setup
    # ------------------------------------------------------------------

    def _setup_diffsynth_env(self):
        """
        Setup DiffSynth environment variables and import pipelines.
        Called after configs are loaded so we can read models path from defaults.json.
        """
        global PIPELINE_CLASSES
        
        # Read models base path from config (with fallback)
        # Try top-level first (FUK convention), then nested paths.models_root
        models_root = self.defaults_config.get("models_root")
        if not models_root:
            models_root = self.defaults_config.get("paths", {}).get("models_root") or str(_fuk_models_root())
        
        # Store for constructing local model paths
        self.models_root = Path(models_root)
        
        # Setup environment
        os.environ["DIFFSYNTH_MODEL_BASE_PATH"] = models_root
        os.environ["DIFFSYNTH_SKIP_DOWNLOAD"] = "TRUE"
        # Reduce CUDA allocator fragmentation across repeated generations.
        # This is what keeps a Wan 2.2 expert swap from leaving the pool too
        # fragmented to serve the next large activation.
        #
        # BOTH names are set on purpose. Do not "clean this up" to just the new
        # one on the strength of torch's deprecation warning — the warning is
        # misleading on torch 2.9.1+cu130. Verified empirically:
        #
        #   PYTORCH_CUDA_ALLOC_CONF=bogus:True  -> RuntimeError: Unrecognized
        #                                          CachingAllocator option
        #                                          (parsed and honoured)
        #   PYTORCH_ALLOC_CONF=bogus:True       -> no error at all
        #                                          (not parsed by this build)
        #
        # and via torch.cuda.memory_snapshot()[i]["is_expandable"]:
        #   PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -> True
        #   PYTORCH_ALLOC_CONF=expandable_segments:True      -> False
        #
        # So the deprecated spelling is still the one that works here; the new
        # spelling is set alongside it so this keeps working when a future torch
        # really does drop the old name. The only cost is the deprecation
        # warning on startup, which is cosmetic.
        for _var in ALLOC_CONF_VARS:
            os.environ.setdefault(_var, "expandable_segments:True")

        # One storage per tensor when DiffSynth's safetensors reader loads a
        # checkpoint. Its default packs up to 1 GB of tensors into one slab and
        # hands out views; copy.deepcopy of any one of them clones the whole slab.
        # VRAM management deep-copies an offloaded layer for every forward that
        # cannot be prepared on the GPU (AutoWrappedQuantizedModule.computation,
        # the non-recurse cast_to), so on the low preset MiniMax-H3 Control (NF4)
        # went from 3.9 to 13.1 s/step on DiffSynth 2.2.5. With 0: 3.9 s/step,
        # warm loads unchanged, cold Wan 2.2 load 26 → 30 s (2.1.9: 40 s).
        os.environ.setdefault("DIFFSYNTH_SAFETENSORS_IO_SEGMENT", "0")

        _log("BACKEND", f"Models base path: {models_root}")
        
        # Import DiffSynth pipelines (must happen after env setup)
        from diffsynth.pipelines.qwen_image import QwenImagePipeline, ModelConfig
        # Qwen-Image-2.1 is a separate pipeline, not a qwen_image variant: its own
        # DiT, its own 64-channel RGBA VAE and a Qwen3-VL text encoder. It
        # re-exports the same core ModelConfig, so it needs no *ModelConfig
        # attribute of its own — _get_model_config_class falls through to
        # self.ModelConfig for it.
        from diffsynth.pipelines.qwen_image_21 import QwenImage21Pipeline
        from diffsynth.pipelines.wan_video import WanVideoPipeline, ModelConfig as WanModelConfig
        from diffsynth.pipelines.flux2_image import Flux2ImagePipeline, ModelConfig as Flux2ModelConfig
        from diffsynth.pipelines.ltx2_audio_video import LTX2AudioVideoPipeline, ModelConfig as LTX2ModelConfig
        from diffsynth.pipelines.minimax_h3_audio_video import MiniMaxH3Pipeline, ModelConfig as MiniMaxH3ModelConfig
        from diffsynth.pipelines.krea2 import Krea2Pipeline, ModelConfig as Krea2ModelConfig
        from diffsynth.pipelines.qwen_video_edit import QwenVideoEditPipeline

        # The reader reads its segment size once, at import. If anything
        # imported diffsynth before the env var above was set, apply it here
        # (materialize() looks the module global up on every call).
        from diffsynth.core.vram import safetensors_io as _st_io
        _st_io._MATERIALIZE_SEGMENT_BYTES = int(os.environ["DIFFSYNTH_SAFETENSORS_IO_SEGMENT"])

        # Store ModelConfig classes as instance attributes for use in other methods
        self.ModelConfig = ModelConfig
        self.WanModelConfig = WanModelConfig
        self.Flux2ModelConfig = Flux2ModelConfig
        self.LTX2ModelConfig = LTX2ModelConfig
        self.MiniMaxH3ModelConfig = MiniMaxH3ModelConfig
        self.Krea2ModelConfig = Krea2ModelConfig

        # Populate pipeline registry
        PIPELINE_CLASSES["qwen"] = QwenImagePipeline
        PIPELINE_CLASSES["qwen21"] = QwenImage21Pipeline
        PIPELINE_CLASSES["wan"] = WanVideoPipeline
        PIPELINE_CLASSES["flux2"] = Flux2ImagePipeline
        PIPELINE_CLASSES["ltx2"] = LTX2AudioVideoPipeline
        PIPELINE_CLASSES["minimax_h3"] = MiniMaxH3Pipeline
        PIPELINE_CLASSES["krea2"] = Krea2Pipeline
        # Shares Qwen-Image's ModelConfig — the video-edit pipeline re-exports
        # nothing of its own, so no dedicated *ModelConfig attribute here.
        PIPELINE_CLASSES["qwen_video_edit"] = QwenVideoEditPipeline

    # ------------------------------------------------------------------
    # Config helpers
    # ------------------------------------------------------------------

    def reload_config(self) -> dict:
        """Re-read models.json and the defaults fragments from disk.

        The Models panel writes `enabled` into models.json and needs the change
        reflected in the generation dropdowns immediately. Only the config and
        the derived lookups are rebuilt — loaded pipelines are left alone, since
        toggling a model's visibility says nothing about the weights already
        resident in RAM, and dropping them would cost a multi-minute reload.

        Returns a small summary so callers can log what changed.
        """
        self.models_config = self._load_config("models.json")
        self.defaults_config = self._load_defaults()

        self._alias_map = {}
        for key, entry in self.models_config.items():
            if key.startswith("_") or not isinstance(entry, dict):
                continue
            for alias in entry.get("aliases", []):
                self._alias_map[alias] = key

        self._scan_lora_dirs()

        keys = [k for k in self.models_config
                if not k.startswith("_") and isinstance(self.models_config[k], dict)]
        enabled = [k for k in keys if self.models_config[k].get("enabled", True)]
        _log("BACKEND", f"Config reloaded: {len(enabled)}/{len(keys)} models enabled")
        return {"models": len(keys), "enabled": len(enabled),
                "loras": len(self._lora_registry)}

    def _load_config(self, filename: str) -> dict:
        path = self.config_dir / filename
        if not path.exists():
            _log("BACKEND", f"Config not found: {path}", "warning")
            return {}
        with open(path, "r") as f:
            return json.load(f)

    def _load_defaults(self) -> dict:
        merged = self._load_config("defaults.json")
        for fragment in ("defaults_loras.json", "defaults_vram.json", "defaults_spec_tool.json", "defaults_dataset.json"):
            merged.update(self._load_config(fragment))
        return merged

    # ------------------------------------------------------------------
    # LoRA management
    # ------------------------------------------------------------------

    def _scan_lora_dirs(self):
        """Build LoRA registry from scanned dir + curated defined entries."""
        self._lora_registry = {}

        # Scanned: every .safetensors under scanned_loras_path (no model filter)
        scanned_path = self.defaults_config.get("scanned_loras_path")
        if scanned_path:
            d = Path(scanned_path).expanduser()
            if d.exists():
                for f in sorted(d.rglob("*.safetensors")):
                    rel = f.relative_to(d)
                    key = f"{rel.parent}/{f.stem}" if len(rel.parts) > 1 else f.stem
                    self._lora_registry[key] = {
                        "path": str(f),
                        "name": f.stem,
                        "key": key,
                        "size_mb": round(f.stat().st_size / (1024 * 1024), 1),
                    }
            else:
                _log("BACKEND", f"Scanned LoRA dir not found: {d}", "warning")

        # Defined: curated entries from defaults_loras.json (carry model + metadata)
        defined_base = self.defaults_config.get("defined_loras_path")
        defined_base = Path(defined_base).expanduser() if defined_base else None
        for entry in self.defaults_config.get("loras", []):
            raw_path = entry.get("path")
            if not raw_path:
                continue
            p = Path(raw_path).expanduser()
            if not p.is_absolute() and defined_base is not None:
                p = defined_base / p
            if not p.exists():
                _log("BACKEND", f"Defined LoRA not found: {p}", "warning")
                continue
            name = entry.get("name") or p.stem
            model = entry.get("model")
            model_key = model[0] if isinstance(model, list) else model
            key = f"{model_key}/{name}" if model_key else name
            self._lora_registry[key] = {
                "path": str(p),
                "name": name,
                "key": key,
                "size_mb": round(p.stat().st_size / (1024 * 1024), 1),
                "model": model,
                "default_strength": entry.get("default_strength"),
                "trigger_word": entry.get("trigger_word"),
                "inject_text": entry.get("inject_text"),
            }

        _log("BACKEND", f"LoRA registry built → {len(self._lora_registry)} entries")

    def get_available_loras(self) -> list:
        """Return list of discovered LoRA files for the config endpoint."""
        return list(self._lora_registry.values())

    def _resolve_lora_path(self, lora_name: str) -> Optional[str]:
        """
        Resolve a LoRA name/key to a filesystem path.
        
        Lookup order:
          1. Direct match in registry by key
          2. Match by stem name (first match)
          3. Treat as literal file path
        """
        if not lora_name:
            return None

        # 1. Exact key match
        if lora_name in self._lora_registry:
            return self._lora_registry[lora_name]["path"]

        # 2. Match by stem (friendly name)
        for entry in self._lora_registry.values():
            if entry["name"] == lora_name:
                return entry["path"]

        # 3. Literal path fallback
        p = Path(lora_name).expanduser()
        if p.exists() and p.suffix == ".safetensors":
            return str(p)

        _log("BACKEND", f"LoRA not found: {lora_name}", "warning")
        return None

    def _resolve_lora_specs(
        self,
        lora: Optional[str],
        lora_multiplier: float,
        loras: Optional[List[Dict[str, Any]]],
    ) -> List[tuple]:
        """
        Normalize LoRA inputs into a list of (resolved_path, alpha) tuples.
        
        Handles both the legacy single-LoRA params (lora + lora_multiplier)
        and the new multi-LoRA list (loras). They combine — the legacy param
        is prepended to the list if both are provided.
        
        Returns empty list if no LoRAs requested or none could be resolved.
        """
        specs = []

        # Legacy single-LoRA param
        if lora:
            path = self._resolve_lora_path(lora)
            if path:
                specs.append((path, lora_multiplier))
            else:
                _log("BACKEND", f"LoRA not found, skipping: {lora}", "warning")

        # Multi-LoRA list
        if loras:
            for entry in loras:
                if entry.get("bypass"):
                    continue
                name = entry.get("name") or entry.get("key") or entry.get("path", "")
                alpha = entry.get("alpha") if entry.get("alpha") is not None else entry.get("multiplier", 1.0)
                if not name:
                    continue
                path = self._resolve_lora_path(name)
                if path:
                    # Avoid duplicates (same path already added via legacy param)
                    if not any(p == path for p, _ in specs):
                        specs.append((path, alpha))
                else:
                    _log("BACKEND", f"LoRA not found, skipping: {name}", "warning")

        return specs

    def _load_model_lora(self, pipeline, lora_cfg: dict, alpha_override: float = None):
        """
        Load a model-bundled LoRA (e.g. Control-Union, EliGen) from local models directory.
        
        Constructs path as: {models_root}/{model_id}/{pattern}
        All models should be pre-downloaded via download_models.py.
        
        Args:
            alpha_override: If set, use this alpha instead of models.json default.
        """
        model_id = lora_cfg["model_id"]
        pattern = lora_cfg["pattern"]
        target = lora_cfg.get("target", "dit")
        alpha = alpha_override if alpha_override is not None else lora_cfg.get("alpha", 1.0)

        # Construct local path (models are pre-downloaded)
        lora_path = self.models_root / model_id / pattern
        
        if not lora_path.exists():
            raise FileNotFoundError(
                f"Model LoRA not found: {lora_path}\n"
                f"Run download_models.py to download {model_id}"
            )

        _log("BACKEND", f"Loading model LoRA: {model_id}/{pattern} → pipe.{target} (α={alpha})")

        target_module = getattr(pipeline, target, None)
        if target_module is None:
            raise ValueError(f"Pipeline has no attribute '{target}' for LoRA target")

        # Use standard DiffSynth API (supports alpha parameter)
        pipeline.load_lora(target_module, str(lora_path), alpha=alpha)
        _log("BACKEND", f"Model LoRA loaded: {lora_path.name}", "success")

    def _apply_user_loras(self, pipeline, cache_key: str, lora_specs: List[tuple]):
        """
        Load one or more user-selected LoRAs onto a pipeline.
        
        Args:
            pipeline: The DiffSynth pipeline instance
            cache_key: Pipeline cache key (model_type:preset)
            lora_specs: List of (resolved_path, alpha) tuples
        
        Compares the full spec list (paths + alphas) against what's currently
        loaded. Only clears and rebuilds when something actually changed.
        
        For models with bundled LoRAs: clears all, reloads model LoRA,
        then stacks user LoRAs on top.
        """
        current = self._active_user_loras.get(cache_key, [])
        if current == lora_specs:
            names = ", ".join(f"{Path(p).stem}(α={a})" for p, a in lora_specs)
            _log("BACKEND", f"User LoRA(s) already loaded: {names}")
            return

        # Something changed — need to rebuild the LoRA stack
        _t_lora = time.perf_counter()
        has_model_lora = cache_key in self._model_lora_config
        
        if current or has_model_lora:
            # Must clear and rebuild when:
            #   - swapping user LoRAs (current is non-empty), OR
            #   - pipeline has a model LoRA (e.g. control-union) since
            #     DiffSynth stacks LoRA deltas additively and the model
            #     LoRA needs to be reloaded cleanly before user LoRA(s)
            try:
                pipeline.clear_lora()
                if current:
                    names = ", ".join(Path(p).stem for p, _ in current)
                    _log("BACKEND", f"Cleared previous user LoRA(s): {names}")
                elif has_model_lora:
                    _log("BACKEND", "Cleared model LoRA for clean rebuild")
            except Exception as e:
                _log("BACKEND", f"clear_lora() failed (non-fatal): {e}", "warning")

            # Reload model LoRA since clear_lora() nukes everything (at current alpha)
            model_lora_cfg = self._model_lora_config.get(cache_key)
            if model_lora_cfg:
                active_alpha = self._model_lora_alpha.get(cache_key, model_lora_cfg.get("alpha", 1.0))
                self._load_model_lora(pipeline, model_lora_cfg, alpha_override=active_alpha)
        # else: no model LoRA, no user LoRAs — just load directly

        # Load user LoRA(s) on top
        target_module = getattr(pipeline, "dit", None)
        if target_module is None:
            _log("BACKEND", "Pipeline has no 'dit' — cannot load user LoRA", "error")
            return

        for lora_path, alpha in lora_specs:
            _log("BACKEND", f"Loading user LoRA: {Path(lora_path).stem} (α={alpha})")
            pipeline.load_lora(target_module, lora_path, alpha=alpha)

        self._active_user_loras[cache_key] = lora_specs
        names = ", ".join(f"{Path(p).stem}(α={a})" for p, a in lora_specs)
        _log("BACKEND", f"[timing] LoRA rebuild: {time.perf_counter() - _t_lora:.1f}s — active: {names}", "success")

    def _clear_user_loras(self, pipeline, cache_key: str):
        """
        Clear all user LoRAs if any are active.
        
        For models with bundled LoRAs: clears all, then reloads model LoRA
        at the currently active alpha (which may differ from models.json).
        For models without bundled LoRAs: just clears.
        """
        if cache_key not in self._active_user_loras:
            return
        
        current = self._active_user_loras[cache_key]
        try:
            pipeline.clear_lora()
            names = ", ".join(Path(p).stem for p, _ in current)
            _log("BACKEND", f"Cleared user LoRA(s): {names}")
        except Exception:
            pass
        
        # Reload model LoRA if this pipeline has one (at current alpha)
        model_lora_cfg = self._model_lora_config.get(cache_key)
        if model_lora_cfg:
            active_alpha = self._model_lora_alpha.get(cache_key, model_lora_cfg.get("alpha", 1.0))
            self._load_model_lora(pipeline, model_lora_cfg, alpha_override=active_alpha)
        
        del self._active_user_loras[cache_key]

    def invalidate_lora_stack(self, pipeline, cache_key: str, reason: str = ""):
        """Drop every LoRA on a cached pipeline, tracked or not, and rebuild.

        `_clear_user_loras` only fires when FUK believes a user LoRA is loaded,
        and `_apply_user_loras` early-returns when the requested spec list
        matches what it already recorded. Both are correct for LoRAs FUK itself
        applied — and both are blind to a LoRA the *pipeline* loaded on its own
        behalf mid-generation.

        LTX-2's two-stage sampling does exactly that: at the stage-2 transition
        it calls `pipe.load_lora(pipe.dit, pipe.stage2_lora_config)` and never
        unloads it, because upstream builds a pipeline per script and throws it
        away. FUK caches pipelines across generations, so the distilled refine
        LoRA would still be sitting on the DiT for the next run — silently, at
        full strength, under a one-stage 30-step schedule that was never meant
        to have it. Nothing in the logs or the metadata would say so.

        Clearing the bookkeeping as well as the weights is the point: without
        the pop, the next run with the same user LoRAs would match the recorded
        spec list and skip the reload that this clear just made necessary.
        """
        try:
            pipeline.clear_lora()
        except Exception as e:
            _log("BACKEND", f"clear_lora() during invalidate: {e}", "warning")
            return
        _log("BACKEND", f"LoRA stack invalidated{f' ({reason})' if reason else ''}")

        # A model-bundled LoRA is part of the model, not the request — it has to
        # come back immediately rather than waiting for the next apply_loras.
        model_lora_cfg = self._model_lora_config.get(cache_key)
        if model_lora_cfg:
            active_alpha = self._model_lora_alpha.get(cache_key, model_lora_cfg.get("alpha", 1.0))
            self._load_model_lora(pipeline, model_lora_cfg, alpha_override=active_alpha)

        self._active_user_loras.pop(cache_key, None)

    def suspend_model_lora(self, pipeline, cache_key: str,
                           user_specs: Optional[List[tuple]] = None) -> bool:
        """Take the model-bundled LoRA off the DiT, keeping the user LoRAs.

        For the refine pass of a two-stage control run: stage 1 put the
        structure in the pixels, so the control LoRA has nothing left to do
        there. Left on, its deltas still shape every refine step without the
        context tokens they were trained against. The stock Control-Union
        LoRA was trained on the original Qwen-Image, not 2512, so in practice
        it drags skin and faces back toward the older model's plastic look.

        Needs hot-loaded LoRAs (VRAM management on): a fused LoRA is baked
        into the weights and clear_lora() cannot take it back out. Returns
        True if the model LoRA was removed; the caller MUST then call
        resume_model_lora, or the bookkeeping no longer matches the weights.

        `user_specs` ((path, alpha) as _resolve_lora_specs gives them) replaces
        the user LoRAs for this pass and is recorded as active, so
        resume_model_lora restores it. That is how LoRAs deferred out of
        stage 1 come in for the refine in the same rebuild. None keeps the
        user LoRAs already loaded.
        """
        model_lora_cfg = self._model_lora_config.get(cache_key)
        if not model_lora_cfg:
            return False
        dit = getattr(pipeline, "dit", None)
        if dit is None or not getattr(dit, "vram_management_enabled", False):
            _log("BACKEND", "Model LoRA is fused (no VRAM management) — it cannot be "
                            "dropped for the refine pass; keeping it", "warning")
            return False
        try:
            pipeline.clear_lora(verbose=0)
        except Exception as e:
            _log("BACKEND", f"clear_lora() while suspending model LoRA: {e}", "warning")
            return False
        if user_specs is not None:
            if user_specs:
                self._active_user_loras[cache_key] = list(user_specs)
            else:
                self._active_user_loras.pop(cache_key, None)
        for lora_path, alpha in self._active_user_loras.get(cache_key, []):
            pipeline.load_lora(dit, lora_path, alpha=alpha)
        _log("BACKEND", f"Model LoRA dropped for this pass: {model_lora_cfg['model_id']}")
        return True

    def resume_model_lora(self, pipeline, cache_key: str):
        """Put back exactly the stack suspend_model_lora took apart: the model
        LoRA at its active alpha, then the user LoRAs, in the order recorded.
        Restoring in full (rather than dropping the bookkeeping) means the next
        generation with the same LoRAs still takes the no-reload fast path."""
        model_lora_cfg = self._model_lora_config.get(cache_key)
        if not model_lora_cfg:
            return
        try:
            pipeline.clear_lora(verbose=0)
            active_alpha = self._model_lora_alpha.get(cache_key, model_lora_cfg.get("alpha", 1.0))
            self._load_model_lora(pipeline, model_lora_cfg, alpha_override=active_alpha)
            for lora_path, alpha in self._active_user_loras.get(cache_key, []):
                pipeline.load_lora(pipeline.dit, lora_path, alpha=alpha)
        except Exception as e:
            # Whatever is on the DiT now, it is not what the bookkeeping says.
            # Fall back to the full rebuild: model LoRA back now, user LoRAs
            # forgotten so the next apply_loras reloads them.
            _log("BACKEND", f"Restoring model LoRA failed: {e} — rebuilding the stack",
                 "error")
            self.invalidate_lora_stack(pipeline, cache_key, "model LoRA restore failed")

    def override_model_lora_alpha(self, pipeline, cache_key: str, alpha: float):
        """
        Change the model-bundled LoRA alpha at runtime (e.g. EliGen strength slider).
        
        If the alpha differs from what's currently loaded, clears ALL LoRAs
        and reloads the model LoRA at the new alpha. User LoRAs are marked
        as cleared so the subsequent apply_loras() call will reload them.
        
        No-op if this pipeline has no model LoRA or alpha hasn't changed.
        """
        model_lora_cfg = self._model_lora_config.get(cache_key)
        if not model_lora_cfg:
            return  # No model LoRA on this pipeline
        
        current_alpha = self._model_lora_alpha.get(cache_key, model_lora_cfg.get("alpha", 1.0))
        if abs(current_alpha - alpha) < 1e-4:
            _log("BACKEND", f"Model LoRA alpha unchanged ({alpha:.2f})")
            return
        
        _log("BACKEND", f"Model LoRA alpha: {current_alpha:.2f} → {alpha:.2f}")
        
        # Clear everything and rebuild at new alpha
        try:
            pipeline.clear_lora()
        except Exception as e:
            _log("BACKEND", f"clear_lora() during alpha override: {e}", "warning")
        
        self._load_model_lora(pipeline, model_lora_cfg, alpha_override=alpha)
        self._model_lora_alpha[cache_key] = alpha
        
        # Mark user LoRAs as cleared so apply_loras() knows to reload them
        self._active_user_loras.pop(cache_key, None)

    def _resolve_vram_preset(self, preset_name: str = None) -> tuple:
        """
        Resolve a VRAM preset name to (config_dict_or_None, buffer_gb).
        
        DiffSynth's 4-state offload system:
          offload    → where params live when idle (CPU RAM or disk)
          onload     → intermediate loading state  
          preparing  → pre-computation dtype/device
          computation → active inference (always cuda + bf16)
        
        Returns (None, buffer) for "none" preset (everything stays on GPU).
        """
        vram_section = self.defaults_config.get("vram", {})
        presets = vram_section.get("presets", {})
        
        name = preset_name or vram_section.get("preset", "low")
        preset = presets.get(name)
        if preset is None:
            _log("BACKEND", f"Unknown VRAM preset '{name}', falling back to 'low'", "warning")
            preset = presets.get("low", {})
            name = "low"
        
        config = preset.get("config")
        buffer = preset.get("buffer_gb", 2.0)
        
        if config is None:
            _log("BACKEND", f"VRAM preset: {name} — no offloading")
            # A preset may quantize without offloading — shrinking the weights
            # can be enough on its own. Return a config carrying only that, so
            # the caller still treats the preset as active.
            quantize = self._build_quantize_config(preset, name)
            return ({"quantize": quantize} if quantize is not None else None), buffer

        _log("BACKEND", f"VRAM preset: {name} — {preset.get('label', name)}")
        
        # Map string dtype names to torch dtypes
        dtype_map = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float8_e4m3fn": torch.float8_e4m3fn,
            "float8": torch.float8_e4m3fn,
        }
        
        def resolve(val):
            """Resolve dtype string. 'disk' stays as string (DiffSynth convention)."""
            if isinstance(val, str) and val != "disk":
                return dtype_map.get(val, torch.bfloat16)
            return val  # "disk" or already a torch dtype
        
        resolved = {
            "offload_dtype":      resolve(config["offload_dtype"]),
            "offload_device":     config["offload_device"],
            "onload_dtype":       resolve(config["onload_dtype"]),
            "onload_device":      config["onload_device"],
            "preparing_dtype":    resolve(config["preparing_dtype"]),
            "preparing_device":   config["preparing_device"],
            "computation_dtype":  resolve(config["computation_dtype"]),
            "computation_device": config["computation_device"],
        }
        quantize = self._build_quantize_config(preset, name)
        if quantize is not None:
            resolved["quantize"] = quantize
        return resolved, buffer

    def _build_quantize_config(self, preset: dict, preset_name: str):
        """Build a DiffSynth QuantizeConfig from a preset's optional `quantize` block.

        Quantization is orthogonal to the 4-state offload system: it shrinks the
        weights themselves, where offloading only moves them. The two compose,
        so any preset may carry a `quantize` block alongside its `config`.

        Returns None when the preset does not ask for quantization. Raises with
        an actionable message when it does but the backend package is missing —
        silently falling back to full precision would look like a mysterious
        OOM rather than a missing dependency.
        """
        spec = preset.get("quantize")
        if not spec:
            return None

        from diffsynth.core.quant import QuantizeConfig

        kwargs = {k: v for k, v in spec.items() if k != "_comment"}
        method = kwargs.get("method")
        try:
            quantize = QuantizeConfig(**kwargs)
        except ImportError as e:
            # QuantizeConfig imports its backend lazily, so a missing torchao /
            # comfy-kitchen / bitsandbytes surfaces here rather than at startup.
            pkg = {"torchao": "torchao", "comfy_kitchen": "comfy-kitchen",
                   "bitsandbytes": "bitsandbytes"}.get(str(method).split("_")[0], method)
            raise RuntimeError(
                f"VRAM preset '{preset_name}' asks for quantization method '{method}', "
                f"but its backend is not installed ({e}). Install it with: "
                f"pip install {pkg}"
            ) from e

        _log("BACKEND", f"  Quantization: {method} (mode={kwargs.get('mode', 'dynamic')})")
        return quantize

    # ------------------------------------------------------------------
    # Model resolution
    # ------------------------------------------------------------------

    def resolve_model_type(self, name: str) -> str:
        """
        Resolve any name / task / alias to a canonical models.json key.
        Accepts: "wan_i2v_a14b", "i2v-A14B", "qwen_image_2509_edit", etc.
        """
        if name in self.models_config and not name.startswith("_"):
            return name
        if name in self._alias_map:
            return self._alias_map[name]
        raise ValueError(
            f"Unknown model/task: '{name}'. "
            f"Keys: {[k for k in self.models_config if not k.startswith('_') and isinstance(self.models_config[k], dict)]}  "
            f"Aliases: {list(self._alias_map.keys())}"
        )

    def get_model_entry(self, model_type: str) -> dict:
        """Get the models.json entry for a resolved model_type."""
        model_type = self.resolve_model_type(model_type)
        return self.models_config[model_type]

    def list_models(self, pipeline_filter: str = None) -> Dict[str, dict]:
        """List available models, optionally filtered by pipeline type."""
        return {
            k: v for k, v in self.models_config.items()
            if not k.startswith("_") and isinstance(v, dict) and v.get("pipeline")
            and (pipeline_filter is None or v["pipeline"] == pipeline_filter)
        }

    # ------------------------------------------------------------------
    # Pipeline construction — fully data-driven
    # ------------------------------------------------------------------

    def _get_model_config_class(self, entry: dict):
        """Return the correct ModelConfig class for a pipeline type.
        
        Wan and Qwen pipelines may have different ModelConfig classes
        with different fields/validation. Using the wrong one forces
        unnecessary re-processing during from_pretrained().
        """
        pipeline_type = entry.get("pipeline", "qwen")
        if pipeline_type == "wan":
            return self.WanModelConfig
        if pipeline_type == "flux2":
            return self.Flux2ModelConfig
        if pipeline_type == "ltx2":
            return self.LTX2ModelConfig
        if pipeline_type == "minimax_h3":
            return self.MiniMaxH3ModelConfig
        if pipeline_type == "krea2":
            return self.Krea2ModelConfig
        return self.ModelConfig

    def get_pipeline_class(self, pipeline_type: str):
        """Return the registered pipeline class for a pipeline type, or None.

        PIPELINE_CLASSES is a module global filled in by __init__, so it must be
        read from inside this module. Callers elsewhere have to go through this
        method: importing the name directly re-executes this module under a
        second name (the server imports it as `core.diffsynth_backend`) and
        hands back a fresh, empty registry.
        """
        return PIPELINE_CLASSES.get(pipeline_type)

    def _nf4_quantize_config(self):
        """QuantizeConfig for the nf4 precision. Reuses the legacy quant_nf4
        preset's block (its tuned exclude list) when the config still has one."""
        presets = self.defaults_config.get("vram", {}).get("presets", {})
        spec = presets.get("quant_nf4", {}).get("quantize") or {
            "method": "bitsandbytes_nf4", "mode": "dynamic",
            "exclude_modules": ["time_embedder.proj_in", "time_embedder.proj_out", "proj_out"],
        }
        return self._build_quantize_config({"quantize": spec}, "nf4")

    def _fp8_weight_offload(self, offload: dict = None) -> dict:
        """Offload fields that keep a denoiser's weights in FP8 at rest.

        Every non-disk storage state goes FP8; computation stays bf16, so the
        maths is unchanged and only the stored weights are rounded. With no
        offload preset everything lives on the GPU, still stored in FP8.
        """
        fp8 = torch.float8_e4m3fn
        if not offload:
            dev = accel.device_type()
            return dict(offload_dtype=fp8, offload_device=dev, onload_dtype=fp8, onload_device=dev,
                        preparing_dtype=fp8, preparing_device=dev,
                        computation_dtype=torch.bfloat16, computation_device=dev)
        out = dict(offload)
        for k in ("offload_dtype", "onload_dtype", "preparing_dtype"):
            if out.get(k) != "disk":
                out[k] = fp8
        out["computation_dtype"] = torch.bfloat16
        return out

    def _build_model_configs(self, entry: dict, vram_config: dict = None, weights: str = None) -> list:
        """Build ModelConfig list from a model entry's components.

        Args:
            entry: The models.json entry
            vram_config: Resolved VRAM offload dict, or None for no offloading
            weights: Precision weight mode ("fp8", "nf4" or None) — denoiser only
        """
        primary_id = entry["model_id"]
        ConfigCls = self._get_model_config_class(entry)

        # `quantize` rides in on vram_config but is not an offload field and is
        # not applied to every component — split it out. Copy rather than pop,
        # since the caller reuses the dict.
        quantize = None
        offload = None
        if vram_config is not None:
            quantize = vram_config.get("quantize")
            offload = {k: v for k, v in vram_config.items() if k != "quantize"}

        configs = []
        for comp in entry.get("components", []):
            mid = comp.get("model_id", primary_id)
            kwargs = dict(
                model_id=mid,
                origin_file_pattern=comp["pattern"],
            )
            # Only apply offload config when a preset is active
            if weights == "fp8" and self._should_quantize(comp):
                kwargs.update(self._fp8_weight_offload(offload))
            elif offload:
                kwargs.update(offload)
            if quantize is not None and self._should_quantize(comp):
                kwargs["quantize"] = quantize
            configs.append(ConfigCls(**kwargs))
        return configs

    # Pattern fragments that identify a denoiser (DiT) component. Quantization
    # is applied to these only. VAEs and text encoders are far more sensitive to
    # weight quantization — a 4-bit VAE decoder speckles every frame at pixel
    # level, which is visually much worse than anything the DiT does — and
    # upstream's own examples quantize the transformer alone.
    _DENOISER_PATTERN_MARKERS = (
        "transformer",        # Qwen-Image, FLUX.2
        "high_noise_model",   # Wan 2.2 dual-DiT
        "low_noise_model",
        "dit",
    )

    def _should_quantize(self, comp: dict) -> bool:
        """True if this component is a denoiser and should be quantized.

        A registry entry can override the pattern heuristic explicitly with
        "quantize": true/false on the component.
        """
        override = comp.get("quantize")
        if override is not None:
            return bool(override)
        pattern = comp.get("pattern", "").lower()
        return any(m in pattern for m in self._DENOISER_PATTERN_MARKERS)

    def _build_extra_config(self, entry: dict, key: str):
        """Build a tokenizer_config or processor_config from entry."""
        cfg = entry.get(key)
        if cfg is None:
            return None
        ConfigCls = self._get_model_config_class(entry)
        mid = cfg.get("model_id", entry["model_id"])
        return ConfigCls(model_id=mid, origin_file_pattern=cfg["pattern"])

    def resolve_precision(self, name: str = None, family: str = None) -> str:
        """A PRECISIONS key: the requested one, else the family default, else bf16."""
        if name in PRECISIONS:
            return name
        if name:
            _log("BACKEND", f"Unknown precision '{name}', using the {family or 'default'} default", "warning")
        defaults = self.defaults_config.get("vram", {}).get("precision_default", {})
        default = defaults.get(family) if isinstance(defaults, dict) else None
        return default if default in PRECISIONS else "bf16"

    def _split_preset(self, vram_preset: str = None) -> tuple:
        """(placement preset, precision) for this run. A legacy preset such as
        "medium" carries its own precision, which wins — it was chosen explicitly."""
        name = vram_preset or self.defaults_config.get("vram", {}).get("preset", "low")
        if name in LEGACY_PRESETS:
            return LEGACY_PRESETS[name]
        return name, self._precision

    def pipeline_cache_key(self, model_type: str, vram_preset: str = None) -> str:
        """Cache key for a model under a preset at the current run's precision.

        Weight precision is part of the key (a different load); compute precision
        is not (toggled in place). Runners call this too, via _cache_key, so LoRA
        bookkeeping uses the same key as the cache.
        """
        model_type = self.resolve_model_type(model_type)
        placement, precision = self._split_preset(vram_preset)
        weights = PRECISIONS[precision]["weights"]
        return f"{model_type}:{placement}" + (f"+{weights}" if weights else "")

    def _apply_compute_precision(self, pipeline, precision: str):
        """Switch FP8 matmuls on or off on the pipeline's denoiser(s)."""
        want = PRECISIONS[precision]["compute"]
        if want and not fp8_compute.supported():
            _log("BACKEND", "FP8 compute needs an Ada/Hopper NVIDIA GPU — running bf16 maths", "warning")
            want = False
        switched = fp8_compute.set_enabled(pipeline, want)
        if switched:
            _log("BACKEND", f"FP8 compute on: {switched} block linears")
        elif want and not any(getattr(m, "_fuk_fp8", False)
                              for d in fp8_compute.denoisers(pipeline) for m in d.modules()):
            _log("BACKEND", "FP8 compute: no eligible block linears in this model — running bf16 maths", "warning")

    def get_pipeline(self, model_type: str, vram_preset: str = None):
        """Get or create a cached pipeline.

        Cache key includes the VRAM preset and the weight precision — changing
        either forces a reload. FP8 compute is applied per call, without one.
        """
        model_type = self.resolve_model_type(model_type)

        # Resolve placement + precision (legacy presets carry their own precision)
        active_preset, precision = self._split_preset(vram_preset)
        weights = PRECISIONS[precision]["weights"]
        vram_config, buffer_gb = self._resolve_vram_preset(active_preset)
        cache_key = self.pipeline_cache_key(model_type, vram_preset)

        if cache_key in self.pipelines:
            # Re-insert to mark most-recently-used (dicts preserve insertion order)
            self.pipelines[cache_key] = self.pipelines.pop(cache_key)
            _log("BACKEND", f"Using cached pipeline: {cache_key}")
            self._apply_compute_precision(self.pipelines[cache_key], precision)
            return self.pipelines[cache_key]
        entry = self.get_model_entry(model_type)
        pipeline_name = entry["pipeline"]

        # --- Eviction: LRU with a small slot budget ---
        # Idle pipelines under CPU-offload presets hold ~0 VRAM (their weights
        # rest in system RAM), so keeping e.g. one image + one video pipeline
        # cached avoids a full from_pretrained disk reload on every model
        # switch. Fully-resident pipelines ("none" preset) can't share the GPU,
        # so any involvement of "none" collapses the budget to a single slot.
        import gc
        evicted = []

        # The same model under a different preset is pure waste — always evict.
        for k in [k for k in self.pipelines if k.startswith(f"{model_type}:")]:
            _log("BACKEND", f"Evicting pipeline (same model, different preset): {k}")
            self._evict_pipeline(k)
            evicted.append(k)

        slots = int(self.defaults_config.get("vram", {}).get("pipeline_cache_slots", 2))
        if active_preset == "none" or any(
                k.split(":", 1)[1].split("+")[0] == "none" for k in self.pipelines):
            slots = 1
        # Leave room for the pipeline about to be loaded.
        while len(self.pipelines) > max(0, slots - 1):
            lru = next(iter(self.pipelines))
            _log("BACKEND", f"Evicting pipeline (LRU, budget {slots}): {lru}")
            self._evict_pipeline(lru)
            evicted.append(lru)

        if evicted:
            # GC first so Python releases refs, THEN clear CUDA cache
            gc.collect()
            gc.collect()
            if accel.is_accelerated():
                accel.empty_cache()
            _log("BACKEND", f"Evicted {len(evicted)} pipeline(s), RAM freed", "success")


        PipelineCls = PIPELINE_CLASSES.get(pipeline_name)
        if PipelineCls is None:
            raise ValueError(f"Unknown pipeline '{pipeline_name}'. Available: {list(PIPELINE_CLASSES.keys())}")

        if weights == "nf4":
            vram_config = {**(vram_config or {}), "quantize": self._nf4_quantize_config()}
        model_configs = self._build_model_configs(entry, vram_config=vram_config, weights=weights)

        _log("BACKEND", f"Loading pipeline: {model_type} (preset: {active_preset}, precision: {precision})")
        _log("BACKEND", f"  Model ID: {entry['model_id']}")
        _log("BACKEND", f"  Components: {len(model_configs)}")

        # from_pretrained kwargs
        kwargs = dict(
            torch_dtype=torch.bfloat16,
            device=accel.device_type(),
            model_configs=model_configs,
            redirect_common_files=False,
        )

        # VRAM limit — only set when offloading is active.
        #
        # This budget is what DiffSynth fills with resident weights; activations
        # land on top of it, so buffer_gb has to cover the largest single
        # activation the model produces (Wan 2.2's rope_apply wants >4GB at
        # 720p) plus whatever other processes hold.
        #
        # Memory held by *other* processes is subtracted, but this process's own
        # reserved pool is added back: it is cached weights we are about to
        # evict or reuse, not a constraint. Reading mem_get_info()[0] alone
        # would make the budget depend on whatever happens to be cached at call
        # time — with a Wan pipeline resident, free is under 1GB and the limit
        # would come out near zero.
        if vram_config is not None and accel.is_accelerated():
            free_b, total_b = accel.mem_get_info()
            gib = 1024 ** 3
            total_vram = total_b / gib
            reclaimable = accel.memory_reserved() / gib
            other_procs = max(total_vram - free_b / gib - reclaimable, 0.0)

            # DiffSynth compares vram_limit against device-wide used memory
            # (total − free), which already includes other processes. Subtracting
            # them here as well counted the desktop twice and kept ~2.5GB of
            # weights off a 24GB card for nothing.
            # Floor at 4GB: a hostile desktop should degrade into heavy
            # offloading, not hand DiffSynth a negative or absurd budget.
            vram_limit = max(total_vram - buffer_gb, 4.0)
            kwargs["vram_limit"] = vram_limit
            _log("BACKEND",
                 f"  VRAM: {total_vram:.1f}GB total − {buffer_gb}GB buffer = {vram_limit:.1f}GB limit "
                 f"({other_procs:.1f}GB held by other procs)")
        else:
            _log("BACKEND", f"  VRAM: no limit (preset={active_preset})")

        # Tokenizer or Processor (mutually exclusive in practice)
        tok = self._build_extra_config(entry, "tokenizer")
        if tok:
            kwargs["tokenizer_config"] = tok
        proc = self._build_extra_config(entry, "processor")
        if proc:
            kwargs["processor_config"] = proc
        # LTX-2's two-stage sampling needs a distilled LoRA merged at construction
        # time — it is a from_pretrained argument, not a runtime LoRA. Pipelines
        # that do not accept it drop it in the signature filter below.
        stage2 = self._build_extra_config(entry, "stage2_lora")
        if stage2:
            kwargs["stage2_lora_config"] = stage2
            # DiffSynth's from_pretrained still defaults this to 0.8, which was
            # right for LTX-2. LTX-2.5 wants 1.0 — upstream's own examples pass
            # it explicitly, and below that the dev two-stage output dithers.
            # Registry-driven so the next version can move it again.
            strength = entry["stage2_lora"].get("strength")
            if strength is not None:
                kwargs["stage2_lora_strength"] = float(strength)

        import inspect as _inspect
        valid_params = _inspect.signature(PipelineCls.from_pretrained).parameters
        filtered_kwargs = {k: v for k, v in kwargs.items() if k in valid_params}
        # Attention kernel for every DiffSynth pipeline (sage by default since
        # upstream 2.2 dropped it from its automatic choice; see attention_impl).
        from attention_impl import apply_attention_default, attention_backend
        apply_attention_default()
        _log("BACKEND", f"attention: {attention_backend(pipeline_name)}", "info")
        _t0 = time.perf_counter()
        pipeline = PipelineCls.from_pretrained(**filtered_kwargs)
        _load_s = time.perf_counter() - _t0
        _log("BACKEND", f"[timing] pipeline load {cache_key}: {_load_s:.1f}s", "success")
        record_timing(f"pipeline_load:{cache_key}", _load_s)

        # Skip re-encoding unchanged control/reference/input media across gens
        if self.defaults_config.get("vram", {}).get("vae_encode_cache", True):
            if install_encode_cache(pipeline, log=lambda m: _log("BACKEND", m)):
                _log("BACKEND", "VAE encode cache installed")

        # Model-bundled LoRA (e.g. Control-Union, EliGen) — load and track config
        lora_cfg = entry.get("lora")
        if lora_cfg:
            self._load_model_lora(pipeline, lora_cfg)
            self._model_lora_config[cache_key] = lora_cfg
            self._model_lora_alpha[cache_key] = lora_cfg.get("alpha", 1.0)

        self._apply_compute_precision(pipeline, precision)
        self.pipelines[cache_key] = pipeline
        return pipeline

    def _evict_pipeline(self, cache_key: str):
        """Drop a cached pipeline and its LoRA bookkeeping (caller handles GC)."""
        self.pipelines.pop(cache_key, None)
        self._active_user_loras.pop(cache_key, None)
        self._model_lora_config.pop(cache_key, None)
        self._model_lora_alpha.pop(cache_key, None)

    def unload_pipeline(self, model_type: str):
        """Unload all cached pipelines for a model type (any preset)."""
        model_type = self.resolve_model_type(model_type)
        stale = [k for k in self.pipelines if k.startswith(f"{model_type}:")]
        for k in stale:
            del self.pipelines[k]
            self._active_user_loras.pop(k, None)
            self._model_lora_config.pop(k, None)
            self._model_lora_alpha.pop(k, None)
        if stale and accel.is_accelerated():
            accel.empty_cache()
            _log("BACKEND", f"Unloaded pipeline(s): {stale}")

    # ------------------------------------------------------------------
    # Latent capture and management
    # ------------------------------------------------------------------

    def _save_latent_tensor(self, latent: torch.Tensor, output_path: Path) -> Path:
        """
        Save a raw latent tensor to disk using torch.save().
        
        Args:
            latent: The latent tensor from diffusion (before VAE decode)
            output_path: Where to save the .pt file
            
        Returns:
            Path to saved latent file
        """
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Save with metadata for later reconstruction
        latent_data = {
            'latent': latent.cpu(),  # Move to CPU for storage
            'shape': list(latent.shape),
            'dtype': str(latent.dtype),
        }
        
        torch.save(latent_data, str(output_path))
        _log("BACKEND", f"Latent tensor saved: {output_path} (shape: {latent.shape})")
        return output_path

    # Where the video latent gets decoded, per pipeline family. Both halves
    # matter: the attribute differs (vae / video_vae / video_vae_decoder) and so
    # does the method — MiniMax's pipeline calls decode_video(), not decode(),
    # so hooking `decode` there would install cleanly and then never fire.
    # Ordered most-specific first; `vae` is last because it is the generic name.
    _VIDEO_DECODER_CANDIDATES = (
        ("video_vae", "decode_video"),        # MiniMax-H3
        ("video_vae_decoder", "decode"),      # LTX-2
        ("vae", "decode"),                    # Qwen, Wan, FLUX.2
    )

    def _resolve_video_decoder(self, pipe):
        """Find (decoder_module, method_name) for the pipeline's video decode.

        Returns None when the pipeline exposes none of them — audio-only or
        future families — so latent capture can be skipped rather than raising
        mid-generation. getattr is guarded because these are nn.Modules, whose
        __getattr__ raises AttributeError rather than returning None.
        """
        for attr, method in self._VIDEO_DECODER_CANDIDATES:
            try:
                decoder = getattr(pipe, attr, None)
            except AttributeError:
                continue
            if decoder is not None and callable(getattr(decoder, method, None)):
                return decoder, method
        return None

    def _capture_latent_hook(self, pipe, save_path: Path, model_type: str = None):
        """
        Install a hook to capture latent before VAE decode.

        Uses non-blocking copy to avoid stalling the GPU pipeline during
        the PCIe transfer. The actual torch.save() happens in cleanup,
        AFTER decode completes, so disk I/O doesn't block generation.

        Args:
            pipe: The pipeline instance
            save_path: Where to save the captured latent
            model_type: The model that produced the latent, recorded alongside
                it. Latent channel counts differ per family (Wan 16, MiniMax-H3
                24, LTX-2 128, FLUX.2 32), so anything decoding the file later
                has to know which VAE to reach for — guessing picks the wrong
                one and the decode dies on a channel mismatch.

        Returns:
            Function to remove the hook and save latent
        """
        target = self._resolve_video_decoder(pipe)
        if target is None:
            _log("BACKEND",
                 f"No video decoder found on {type(pipe).__name__} — "
                 f"skipping latent capture", "warning")
            return lambda: None
        decoder, method_name = target

        original_decode = getattr(decoder, method_name)
        # Whether the decoder already had its own attribute, or was inheriting
        # the method from its class. Restoring by assignment either way would
        # leave a bound method sitting on the instance, shadowing the class
        # method and holding a reference cycle back to the instance.
        had_own_attr = method_name in decoder.__dict__
        captured = {}  # Will hold {'latent': cpu_tensor, ...} after first decode

        def hooked_decode(latent, *args, **kwargs):
            if not captured:  # Only capture once
                # non_blocking=True overlaps the PCIe transfer with decode
                # computation instead of stalling the GPU pipeline.
                # pin_memory on the destination enables async DMA.
                cpu_latent = torch.empty_like(latent, device='cpu').pin_memory()
                cpu_latent.copy_(latent.detach(), non_blocking=True)
                captured['latent'] = cpu_latent
                captured['shape'] = list(latent.shape)
                captured['dtype'] = str(latent.dtype)
                if model_type:
                    captured['model_type'] = model_type
                    entry = self.models_config.get(model_type)
                    if isinstance(entry, dict):
                        captured['pipeline'] = entry.get('pipeline')
            return original_decode(latent, *args, **kwargs)

        # Install hook
        setattr(decoder, method_name, hooked_decode)

        # Return cleanup function — saves to disk AFTER generation
        def cleanup():
            if had_own_attr:
                setattr(decoder, method_name, original_decode)
            else:
                try:
                    delattr(decoder, method_name)   # fall back to the class method
                except AttributeError:
                    setattr(decoder, method_name, original_decode)
            if captured:
                _t0 = time.perf_counter()
                # Synchronize to ensure non-blocking copy completed
                if accel.is_accelerated():
                    accel.synchronize()
                save_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(captured, str(save_path))
                _log("BACKEND", f"[timing] latent save: {time.perf_counter() - _t0:.2f}s — {save_path} (shape: {captured['shape']})")
                captured.clear()  # Free the CPU tensor
            
        return cleanup

    def load_latent_tensor(self, latent_path: Path) -> torch.Tensor:
        """
        Load a latent tensor saved with _save_latent_tensor().
        
        Args:
            latent_path: Path to the .pt file
            
        Returns:
            The latent tensor (on CPU)
        """
        if not Path(latent_path).exists():
            raise FileNotFoundError(f"Latent file not found: {latent_path}")
        
        latent_data = torch.load(str(latent_path), map_location='cpu')
        latent = latent_data['latent']
        _log("BACKEND", f"Latent loaded: {latent_path} (shape: {latent.shape})")
        return latent

    def decode_latent_direct(
        self,
        latent_path: Path,
        output_path: Path,
        model_type: str = "qwen_image",
    ) -> Path:
        """
        Decode a saved latent tensor directly to an image/video file.
        
        This bypasses the full generation pipeline and just runs VAE decode
        on a pre-saved latent, useful for re-rendering at different quality
        settings or formats without regenerating.
        
        Args:
            latent_path: Path to saved .pt latent file
            output_path: Where to save the decoded output
            model_type: Which model's VAE to use for decoding
            
        Returns:
            Path to the decoded output file
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Load latent
        latent = self.load_latent_tensor(latent_path)
        
        # Get pipeline for its VAE
        pipe = self.get_pipeline(model_type)
        
        # Move to GPU and decode. Resolved rather than assuming `pipe.vae`,
        # because the audio-video families name theirs differently — and say so
        # plainly instead of surfacing a bare AttributeError from deep in the
        # pipeline object.
        target = self._resolve_video_decoder(pipe)
        if target is None:
            raise RuntimeError(
                f"'{model_type}' exposes no video decoder this path recognises, "
                f"so its latents cannot be decoded here."
            )
        decoder, method_name = target
        device = next(decoder.parameters()).device
        latent = latent.to(device)

        _log("BACKEND", f"Decoding latent with {model_type} VAE ({method_name})...")

        with torch.no_grad():
            decoded = getattr(decoder, method_name)(latent)
        
        # Save based on output format
        if output_path.suffix.lower() in ['.png', '.jpg', '.jpeg']:
            # Image output. This used to call a `save_image` from
            # diffsynth.utils.data that has never existed in any DiffSynth we
            # have vendored, so this branch always raised ImportError. Use the
            # pipeline's own tensor->PIL helper, the same one the live preview
            # path uses in qwen_pipeline.py.
            pipe.vae_output_to_image(decoded).save(str(output_path))
        elif output_path.suffix.lower() in ['.mp4', '.avi', '.mov']:
            # Video output
            from diffsynth.utils.data import save_video
            save_video(decoded, str(output_path), fps=24, quality=5)
        else:
            raise ValueError(f"Unsupported output format: {output_path.suffix}")
        
        _log("BACKEND", f"Decoded output saved: {output_path}", "success")
        return output_path

    # ------------------------------------------------------------------
    # Latent → EXR decode
    # ------------------------------------------------------------------

    def decode_latent_to_exr(
        self,
        latent_path: Path,
        output_exr: Path,
        model_type: str = "qwen_image",
        layer_name: str = "beauty",
    ) -> Path:
        """Decode a saved latent directly to EXR (lossless path)."""
        pipe = self.get_pipeline(model_type)
        return self.latent_manager.decode_to_exr(
            latent_path=latent_path,
            vae=pipe.vae,
            output_exr=output_exr,
            layer_name=layer_name,
        )

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def cleanup(self):
        """Release GPU memory and clear cached pipelines."""
        self.pipelines.clear()
        if accel.is_accelerated():
            accel.empty_cache()
        _log("BACKEND", "Backend cleanup complete", "success")


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("Testing DiffSynth Backend...\n")
    from fuk.paths import CONFIG_DIR as config_dir

    try:
        backend = DiffSynthBackend(config_dir)
        print(f"\n  Vendor dir:  {_VENDOR_DIR}")
        print(f"  DiffSynth:   {_DIFFSYNTH_DIR} ({'found' if _DIFFSYNTH_DIR.exists() else 'NOT FOUND'})")

        # Test model resolution
        print("\n  Model resolution:")
        test_names = [
            "qwen_image", "qwen_image_2512", "qwen_edit",
            "qwen_control_union", "qwen_image_2509_edit",
            "wan_t2v_14b", "t2v-14B", "i2v-14B", "i2v-A14B",
            "wan_vace_fun_a14b", "t2v-14B-FC", "i2v-14B-FC",
        ]
        for name in test_names:
            try:
                resolved = backend.resolve_model_type(name)
                entry = backend.get_model_entry(resolved)
                supports = entry.get("supports", [])
                print(f"    {name:30s} → {resolved:25s} [{entry['pipeline']}] supports: {supports}")
            except ValueError as e:
                print(f"    {name:30s} → ERROR: {e}")

        # List by pipeline type
        print(f"\n  Qwen models: {list(backend.list_models('qwen').keys())}")
        print(f"  Wan models:  {list(backend.list_models('wan').keys())}")

    except Exception as e:
        print(f"✗ Init failed: {e}")
        import traceback
        traceback.print_exc()