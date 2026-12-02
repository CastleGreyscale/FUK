# core/preprocessors/depth.py
"""
Depth Estimation Preprocessor

Handles both single images and video with a unified interface.
Video uses chunked batch inference with GLOBAL normalization for temporal
consistency, streaming raw depth to an on-disk .npy memmap so peak RAM stays
proportional to the chunk size rather than the frame count.

Models (in order of quality):
1. Depth Anything V3 - Latest SOTA with multi-view support
2. Depth Anything V2 - Excellent quality, local checkpoint
3. ZoeDepth - Metric depth estimation
4. MiDaS Large - Good quality, slower
5. MiDaS Small - Fast, lower quality

Good for:
- 3D scene control
- Parallax effects
- Bokeh/DOF effects
- Spatial composition
- EXR depth channel export
"""

from pathlib import Path
from typing import Dict, Any, Optional, Callable, List, Tuple
from collections import deque
from enum import Enum
import tempfile
import shutil
import gc
import cv2
import numpy as np
from PIL import Image
import torch
from core import device as accel
import json

from .base import BasePreprocessor
from core.video_utils import (
    get_video_info, extract_frames, assemble_video,
    apply_depth_greyscale, apply_depth_colormap, is_video_file,
)


class DepthModel(str, Enum):
    """Available depth estimation models"""
    MIDAS_SMALL = "midas_small"
    MIDAS_LARGE = "midas_large"
    DEPTH_ANYTHING_V2 = "depth_anything_v2"
    DEPTH_ANYTHING_V3 = "depth_anything_v3"  # Alias for DA3_MONO_LARGE
    DA3_MONO_LARGE = "da3_mono_large"
    DA3_METRIC_LARGE = "da3_metric_large"
    DA3_BASE = "da3_base"
    DA3_LARGE = "da3_large"
    DA3_GIANT = "da3_giant"
    ZOEDEPTH = "zoedepth"


# Models whose raw inference output is inverse depth (disparity): larger value
# = NEARER. DA3 and ZoeDepth return true depth, where larger = farther.
# Anything that reasons about surface geometry has to know which it is holding.
DISPARITY_MODELS = {
    DepthModel.MIDAS_SMALL,
    DepthModel.MIDAS_LARGE,
    DepthModel.DEPTH_ANYTHING_V2,
}

# Models that return absolute depth in metres, usable as Z with no further
# assumption. Everything else — including the DA3 mono/large/giant series — is
# relative, and needs a near-plane offset before it means anything geometrically.
#
# Do NOT extend this set from documentation alone. DA3's README says the mono
# series "directly predicts depth" rather than disparity, which is true and yet
# does not make the output usable as Z: measured on real footage its near plane
# lands at ~0 (a 960x576 theatre frame returned -0.515 .. 4.162, with the
# foreground subject spanning -0.068 .. 0.167). Z~0 on the nearest subject is
# the worst case for the normal formula — the stabilising +Z term vanishes,
# the perspective term takes over, and the closest thing in frame, the one the
# eye goes to first, is exactly what falls apart.
METRIC_MODELS = {
    DepthModel.ZOEDEPTH,
}

# Relative disparity carries an unknown shift, so disparity -> depth is only
# recoverable up to a choice of how far the background sits. This is the ratio
# of near-plane to far-plane distance used when reciprocating: 0.1 puts the
# farthest surface at 10x the distance of the nearest. Only affects
# DISPARITY_MODELS — prefer a DA3 variant, which returns true depth directly.
DISPARITY_FAR_RATIO = 0.1

# HuggingFace model IDs for DA3 variants
DA3_MODEL_IDS = {
    DepthModel.DEPTH_ANYTHING_V3: "depth-anything/DA3MONO-LARGE",
    DepthModel.DA3_MONO_LARGE: "depth-anything/DA3MONO-LARGE",
    DepthModel.DA3_METRIC_LARGE: "depth-anything/DA3METRIC-LARGE",
    DepthModel.DA3_BASE: "depth-anything/DA3-BASE",
    DepthModel.DA3_LARGE: "depth-anything/DA3-LARGE-1.1",
    DepthModel.DA3_GIANT: "depth-anything/DA3-GIANT-1.1",
}

# DA3 variants that use cross-view (global) attention. Their presets set
# alt_start >= 0, so every view in a batch attends to every other view and
# chunking genuinely changes the result — those chunks need overlap + affine
# alignment. The mono/metric presets use alt_start = -1 (local attention
# only), so each view is computed independently of the others and chunk size
# has no mathematical effect there.
DA3_MULTIVIEW_MODELS = {
    DepthModel.DA3_BASE,
    DepthModel.DA3_LARGE,
    DepthModel.DA3_GIANT,
}

# Weights licensed CC BY-NC 4.0 (per the DA3 model cards): fine to try, not
# for paid work. DA3MONO-LARGE, DA3METRIC-LARGE, DA3-BASE and DA3-SMALL are
# Apache 2.0. Surfaced in the UI so nobody picks one by accident for a client.
NONCOMMERCIAL_DEPTH_MODELS = {
    DepthModel.DA3_LARGE,
    DepthModel.DA3_GIANT,
}

# DA3METRIC derives a single least-squares metric scale per inference call, so
# it also needs overlap alignment to stay consistent across chunk boundaries.
DA3_GLOBAL_SCALE_MODELS = {
    DepthModel.DA3_METRIC_LARGE,
}

# Hardcoded fallback defaults (used if config not found)
#
# Keep the processed resolution near what DA3 was trained at (504 long side).
# Pushed much past it the backbone's interpolated position embedding stops
# behaving and depth gets squeezed along the processing X axis — independent of
# input aspect (a square crop does it too) and following the axis if the image
# is transposed. Measured on a round well shot down its axis, as height/width of
# the iso-depth contours (1.00 = round):
#   upper_bound 504-1008 -> ~1.00    upper_bound 1344 -> ~1.10
#   upper_bound 1904     -> ~1.20    lower_bound 1344 -> ~1.35 (2394x1344 on 16:9)
# upper_bound bounds the LONG side, so widescreen and scope frames can't blow
# the token grid up the way lower_bound does.
_FALLBACK_DEFAULTS = {
    "process_res": 1008,
    "process_res_method": "upper_bound_resize",
    "chunk_size": 0,        # 0 = auto-size from free VRAM
    "chunk_overlap": 2,     # frames re-inferred per chunk (multi-view models only)
}

# Chunk auto-sizing. Rough per-frame VRAM cost of a DA3 forward pass, in bytes
# per processed pixel: fp32 input + the four stashed backbone feature layers +
# DPT head intermediates. Deliberately conservative; an OOM still halves the
# chunk and retries, so over-estimating only costs a little throughput.
_VRAM_BYTES_PER_PIXEL = 420
_VRAM_BUDGET_FRACTION = 0.55
_MIN_CHUNK = 1
_MAX_CHUNK = 64

# Temporal stabilisation (video). Grey levels are 8-bit, measured on a
# blurred frame so sensor/codec grain doesn't count as motion.
_GREY_BLUR_SIGMA = 1.5
_STATIC_GREY_THRESH = 2.0      # |dgrey| below this = pixel didn't change
_MIN_STATIC_FRACTION = 0.05    # below this, align on all pixels (camera move)
_TEMPORAL_FILTER_SIGMA = 6.0   # grey-difference falloff for the temporal filter
# The temporal filter's weights are computed per pixel, and a raw per-pixel
# grey difference is noisy: neighbouring pixels would blend frames in slightly
# different proportions, which writes a fine ~1e-3 texture into the depth.
# Invisible in a depth map, but normals multiply depth gradients by f~1100 —
# measured on a static theatre shot, unblurred weights raised normal spatial
# noise from 1.00 to 1.57 deg. Blurring the difference first fixes it.
_TEMPORAL_WEIGHT_BLUR = 4.0    # px


class DepthPreprocessor(BasePreprocessor):
    """
    Depth map estimation with multiple model options.
    
    Handles both single images and video:
      - process()       -> single image depth
      - process_video() -> batch inference with global normalization + temporal smoothing
    """
    
    # Class-level config cache (loaded once, shared across instances)
    _da3_config: Optional[Dict] = None
    _config_loaded: bool = False
    
    def __init__(
        self,
        model_type: DepthModel = DepthModel.DA3_MONO_LARGE,
        config_path: Optional[Path] = None
    ):
        super().__init__(config_path)
        self.model_type = model_type
        self.requested_model = model_type
        self.model = None
        self.transform = None
        self._is_da3 = model_type in DA3_MODEL_IDS
        
        self._load_da3_config()
        
        print(f"Depth preprocessor initialized: {model_type.value} on {self.device}")
        if self._is_da3:
            print(f"  DA3 config: process_res={self.da3_process_res}, method={self.da3_process_res_method}")
    
    # ========================================================================
    # Config
    # ========================================================================
    
    @classmethod
    def _load_da3_config(cls):
        """Load DA3 config from JSON file (class method, loads once)"""
        if cls._config_loaded:
            return
        cls._config_loaded = True
        
        config_locations = [
            Path(__file__).parent.parent.parent / "config" / "tools" / "depth-anything-v3.json",
            Path("/home/brad/fuk/config/tools/depth-anything-v3.json"),
            Path("/home/brad/fuk/depth-anything-v3.json"),
        ]
        
        for config_path in config_locations:
            if config_path.exists():
                try:
                    with open(config_path, 'r') as f:
                        cls._da3_config = json.load(f)
                    print(f"[Depth] Loaded DA3 config from: {config_path}")
                    return
                except Exception as e:
                    print(f"[Depth] Warning: Failed to load config from {config_path}: {e}")
        
        print(f"[Depth] Warning: DA3 config not found, using fallback defaults")
        cls._da3_config = {}
    
    @property
    def da3_process_res(self) -> int:
        if self._da3_config and "inference_defaults" in self._da3_config:
            return self._da3_config["inference_defaults"].get("process_res", _FALLBACK_DEFAULTS["process_res"])
        return _FALLBACK_DEFAULTS["process_res"]
    
    @property
    def da3_process_res_method(self) -> str:
        if self._da3_config and "inference_defaults" in self._da3_config:
            return self._da3_config["inference_defaults"].get("process_res_method", _FALLBACK_DEFAULTS["process_res_method"])
        return _FALLBACK_DEFAULTS["process_res_method"]

    @property
    def da3_chunk_size(self) -> int:
        """Frames per inference call for video. 0 = auto-size from free VRAM."""
        if self._da3_config and "inference_defaults" in self._da3_config:
            return int(self._da3_config["inference_defaults"].get("chunk_size", _FALLBACK_DEFAULTS["chunk_size"]))
        return _FALLBACK_DEFAULTS["chunk_size"]

    @property
    def da3_chunk_overlap(self) -> int:
        """Frames re-inferred between chunks to align scale (multi-view models)."""
        if self._da3_config and "inference_defaults" in self._da3_config:
            return int(self._da3_config["inference_defaults"].get("chunk_overlap", _FALLBACK_DEFAULTS["chunk_overlap"]))
        return _FALLBACK_DEFAULTS["chunk_overlap"]
    
    # ========================================================================
    # Model Loading
    # ========================================================================
    
    def _initialize(self):
        """Load model based on selected type"""
        if self.model_type == DepthModel.MIDAS_SMALL:
            self._load_midas("MiDaS_small")
        elif self.model_type == DepthModel.MIDAS_LARGE:
            self._load_midas("DPT_Large")
        elif self.model_type == DepthModel.DEPTH_ANYTHING_V2:
            self._load_depth_anything_v2()
        elif self.model_type in DA3_MODEL_IDS:
            self._load_depth_anything_v3()
        elif self.model_type == DepthModel.ZOEDEPTH:
            self._load_zoedepth()
    
    def _load_midas(self, model_name: str = "DPT_Large"):
        print(f"Loading MiDaS {model_name}...")
        self.model = torch.hub.load("intel-isl/MiDaS", model_name)
        self.model.to(self.device)
        self.model.eval()
        
        midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
        if model_name == "DPT_Large":
            self.transform = midas_transforms.dpt_transform
        else:
            self.transform = midas_transforms.small_transform
        
        print("✓ MiDaS loaded")
    
    def _load_depth_anything_v3(self):
        try:
            vendor_path = self._get_vendor_path("Depth-Anything-3")
            if not vendor_path.exists():
                for name in ["depth-anything-3", "DepthAnything3", "DA3"]:
                    alt_path = self._get_vendor_path(name)
                    if alt_path.exists():
                        vendor_path = alt_path
                        break
            
            if vendor_path.exists():
                import sys
                sys.path.insert(0, str(vendor_path))
                print(f"Using Depth Anything 3 from vendor: {vendor_path}")
            
            from depth_anything_3.api import DepthAnything3
            
            model_id = DA3_MODEL_IDS.get(self.model_type, "depth-anything/DA3MONO-LARGE")
            print(f"Loading Depth Anything 3: {model_id}...")
            
            local_model_path = Path.home() / "ai" / "models" / "depth" / model_id.split("/")[-1]
            
            if local_model_path.exists():
                print(f"  Using local model: {local_model_path}")
                self.model = DepthAnything3.from_pretrained(str(local_model_path))
            else:
                print(f"  Downloading from HuggingFace: {model_id}")
                self.model = DepthAnything3.from_pretrained(model_id)
            
            self.model = self.model.to(device=self.device)
            self._suppress_processed_images()
            self._is_da3 = True
            print(f"✓ Depth Anything 3 loaded: {model_id}")

        except ImportError as e:
            print(f"⚠ Depth Anything 3 not available: {e}")
            print("  Falling back to V2...")
            self.model_type = DepthModel.DEPTH_ANYTHING_V2
            self._is_da3 = False
            self._load_depth_anything_v2()
        except Exception as e:
            print(f"⚠ Could not load Depth Anything 3: {e}")
            print("  Falling back to V2...")
            self.model_type = DepthModel.DEPTH_ANYTHING_V2
            self._is_da3 = False
            self._load_depth_anything_v2()
    
    def _suppress_processed_images(self):
        """
        Stop DA3 from building Prediction.processed_images.

        The vendor's DepthAnything3._add_processed_images() denormalises the
        input batch for visualisation. It multiplies the float32 (N,H,W,3)
        batch by float64 ImageNet constants, which promotes the whole thing to
        float64 and then makes two more full-size float64 copies for the clip
        and the *255. That is ~4x the size of the depth output, three times
        over, and FUK never reads processed_images.

        Overriding it with an instance attribute shadows the bound method
        without touching vendor code.
        """
        if self.model is None:
            return
        try:
            self.model._add_processed_images = lambda prediction, imgs_cpu: prediction
        except Exception as e:
            print(f"[Depth] Note: could not disable processed_images allocation: {e}")

    @staticmethod
    def _release_prediction(prediction) -> None:
        """
        Drop the large fields FUK never reads (conf, sky, aux, processed images).

        Without this the whole Prediction stays alive for as long as the caller
        holds a reference to prediction.depth, pinning a second float32
        (N,H,W) confidence map plus whatever else the model emitted.
        """
        for field in ("conf", "sky", "aux", "processed_images", "gaussians"):
            try:
                setattr(prediction, field, None)
            except Exception:
                pass

    def _load_depth_anything_v2(self):
        try:
            try:
                from depth_anything_v2.dpt import DepthAnythingV2
                print("Using installed depth-anything-v2 package")
            except ImportError:
                vendor_path = self._get_vendor_path("Depth-Anything-V2")
                if not vendor_path.exists():
                    raise ImportError(
                        f"depth-anything-v2 not found. Either:\n"
                        f"  1. pip install depth-anything-v2\n"
                        f"  2. Clone to vendor: git clone https://github.com/DepthAnything/Depth-Anything-V2 {vendor_path}"
                    )
                import sys
                sys.path.insert(0, str(vendor_path))
                from depth_anything_v2.dpt import DepthAnythingV2
                print(f"Using depth-anything-v2 from vendor: {vendor_path}")
            
            print("Loading Depth Anything V2...")
            
            model_configs = {
                'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]},
                'vitb': {'encoder': 'vitb', 'features': 128, 'out_channels': [96, 192, 384, 768]},
                'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]},
            }
            
            encoder = 'vitl'
            self.model = DepthAnythingV2(**model_configs[encoder])
            
            checkpoint_path = self._find_v2_checkpoint()
            if checkpoint_path and checkpoint_path.exists():
                print(f"  Loading checkpoint: {checkpoint_path}")
                self.model.load_state_dict(torch.load(checkpoint_path, map_location='cpu'))
            else:
                raise ValueError("Depth Anything V2 checkpoint not found")
            
            self.model.to(self.device)
            self.model.eval()
            self._is_da3 = False
            print("✓ Depth Anything V2 loaded")
            
        except Exception as e:
            print(f"⚠ Could not load Depth Anything V2: {e}")
            print("  Falling back to MiDaS...")
            self.model_type = DepthModel.MIDAS_LARGE
            self._is_da3 = False
            self._load_midas("DPT_Large")
    
    def _find_v2_checkpoint(self) -> Optional[Path]:
        """Find Depth Anything V2 checkpoint"""
        if self.config_path:
            try:
                import importlib.util
                downloader_path = self.config_path.parent / "model_downloader.py"
                if downloader_path.exists():
                    spec = importlib.util.spec_from_file_location("model_downloader", downloader_path)
                    downloader_module = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(downloader_module)
                    checkpoint_path = downloader_module.ensure_model_downloaded(
                        "depth_anything_v2", self.config_path
                    )
                    if checkpoint_path:
                        return Path(checkpoint_path)
            except Exception as e:
                print(f"  Auto-download attempt failed: {e}")
        
        search_paths = [
            Path.home() / "ai" / "models" / "depth" / "depth_anything_v2_vitl.pth",
            Path.home() / "ai" / "models" / "checkpoints" / "depth_anything_v2_vitl.pth",
            self._get_vendor_path("Depth-Anything-V2") / "checkpoints" / "depth_anything_v2_vitl.pth",
        ]
        
        for path in search_paths:
            if path.exists():
                return path
        
        print("✗ Checkpoint not found. Searched:")
        for path in search_paths:
            print(f"    - {path}")
        print("  Download from: https://huggingface.co/depth-anything/Depth-Anything-V2-Large")
        return None
    
    def _load_zoedepth(self):
        try:
            print("Loading ZoeDepth...")
            self.model = torch.hub.load("isl-org/ZoeDepth", "ZoeD_NK", pretrained=True)
            self.model.to(self.device)
            self.model.eval()
            self._is_da3 = False
            print("✓ ZoeDepth loaded")
        except Exception as e:
            print(f"⚠ Could not load ZoeDepth: {e}")
            print("  Falling back to MiDaS...")
            self.model_type = DepthModel.MIDAS_LARGE
            self._load_midas("DPT_Large")
    
    # ========================================================================
    # Single Image Processing
    # ========================================================================
    
    def process(
        self,
        image_path: Path,
        output_path: Path,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Estimate depth map for a single image.
        
        Args:
            image_path: Input image
            output_path: Where to save result
            **kwargs:
                invert: Invert depth (far=white, near=black)
                normalize: Normalize depth to [0, 1]
                range_min: Low end of depth range remap (0.0-1.0)
                range_max: High end of depth range remap (0.0-1.0)
                guided_filter: Apply guided edge refinement (default False)
                exact_output: If True, write to exact output_path (for video frames)
                process_res: DA3 processing resolution (default from config)
                process_res_method: DA3 resize method (default from config)
        """
        self._ensure_initialized()
        
        invert = kwargs.get('invert', False)
        normalize = kwargs.get('normalize', True)
        range_min = kwargs.get('range_min', 0.0)
        range_max = kwargs.get('range_max', 1.0)
        guided_filter = kwargs.get('guided_filter', False)
        exact_output = kwargs.get('exact_output', False)
        process_res = kwargs.get('process_res', self.da3_process_res)
        process_res_method = kwargs.get('process_res_method', self.da3_process_res_method)
        
        image = self.load_image_bgr(image_path)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        native = self._infer_depth(image_rgb, str(image_path), process_res, process_res_method)

        # True Z alongside the display map, for EXR export. Taken from the
        # native output rather than the greyscale PNG: 256 quantisation steps
        # of an already display-oriented map is not a depth channel anything
        # can pull focus against.
        z_map, z_is_metric = self._native_to_z(np.asarray(native, dtype=np.float32))

        depth = native
        if normalize:
            depth = (depth - depth.min()) / (depth.max() - depth.min() + 1e-8)

        if invert:
            depth = 1.0 - depth

        # Optional guided edge refinement (off by default - degrades DA3 quality)
        if guided_filter:
            depth = self._guided_upsample(depth, image)
        
        output_image = apply_depth_greyscale(depth, range_min=range_min, range_max=range_max)
        
        params = {
            'method': 'depth',
            'model': self.model_type.value,
            'invert': invert,
            'normalize': normalize,
            'range_min': range_min,
            'range_max': range_max,
        }
        final_output = self._make_unique_path(output_path, params, exact_output=exact_output)
        cv2.imwrite(str(final_output), output_image)

        # Skipped under exact_output: that means we're one frame of a video
        # driven by the generic per-frame loop, which keeps its own clip-wide
        # raw buffer — a .npy per frame would just litter the sequence dir.
        if not exact_output:
            raw_depth_path = final_output.parent / f"{final_output.stem}_raw.npy"
            if z_map.shape[:2] != image.shape[:2]:
                # Linear, not Lanczos: Lanczos rings at every silhouette, and
                # on a Z buffer that ringing is geometry — negative depth in
                # front of the near plane, a halo behind the subject.
                z_map = cv2.resize(
                    z_map, (image.shape[1], image.shape[0]),
                    interpolation=cv2.INTER_LINEAR,
                )
            try:
                np.save(str(raw_depth_path), z_map.astype(np.float32))
                self._write_depth_z_sidecar(
                    raw_depth_path, z_is_metric,
                    normalize=normalize, invert=invert,
                    z_range=self._z_range(z_map) if z_is_metric else None,
                )
            except OSError as e:
                # A missing raw buffer only costs EXR export its float depth,
                # so don't fail the preprocess over it
                print(f"[Depth] ⚠ Could not write raw depth buffer: {e}")

        return {
            "output_path": str(final_output),
            "method": "depth",
            "model": self.model_type.value,
            "parameters": params,
        }
    
    # ========================================================================
    # Chunked Inference (bounds peak memory for long videos)
    # ========================================================================

    @staticmethod
    def _estimate_processed_size(
        src_w: int,
        src_h: int,
        process_res: int,
        process_res_method: str,
        patch: int = 14,
    ) -> Tuple[int, int]:
        """
        Predict the resolution DA3's InputProcessor will produce.

        Mirrors InputProcessor._resize_image + _make_divisible_by_resize so we
        can size chunks before the first frame is loaded.
        """
        if process_res_method.startswith("lower_bound"):
            scale = process_res / float(min(src_w, src_h))
        else:
            scale = process_res / float(max(src_w, src_h))

        w = max(1, int(round(src_w * scale)))
        h = max(1, int(round(src_h * scale)))

        # Round each dimension to the nearest multiple of the patch size
        w = max(patch, int(round(w / patch)) * patch)
        h = max(patch, int(round(h / patch)) * patch)
        return w, h

    def _auto_chunk_size(self, processed_w: int, processed_h: int) -> int:
        """Pick a frames-per-inference count that fits in free VRAM."""
        pixels = processed_w * processed_h

        if self.device != "cpu":
            try:
                free_bytes, _total = accel.mem_get_info()
            except Exception:
                free_bytes = 8 * 1024 ** 3
        else:
            # CPU inference: bound by system RAM instead
            try:
                import psutil
                free_bytes = psutil.virtual_memory().available
            except Exception:
                free_bytes = 8 * 1024 ** 3

        budget = free_bytes * _VRAM_BUDGET_FRACTION
        per_frame = max(1.0, pixels * _VRAM_BYTES_PER_PIXEL)
        chunk = int(budget // per_frame)
        return max(_MIN_CHUNK, min(_MAX_CHUNK, chunk))

    @staticmethod
    def _is_oom_error(exc: BaseException) -> bool:
        if isinstance(exc, MemoryError):
            return True
        oom_cls = getattr(torch.cuda, "OutOfMemoryError", None)
        if oom_cls is not None and isinstance(exc, oom_cls):
            return True
        text = str(exc).lower()
        return "out of memory" in text or "cuda error: out of memory" in text

    def _infer_chunk(
        self,
        frame_paths: List[str],
        process_res: int,
        process_res_method: str,
    ) -> np.ndarray:
        """
        Run DA3 on one chunk of frames and return float32 depth (K, H, W).

        The returned array is detached from the Prediction so the confidence
        map and friends can be collected immediately.
        """
        prediction = self.model.inference(
            image=frame_paths,
            process_res=process_res,
            process_res_method=process_res_method,
        )

        depths = np.ascontiguousarray(prediction.depth, dtype=np.float32)
        self._release_prediction(prediction)
        prediction.depth = None
        del prediction

        if self.device != "cpu":
            accel.empty_cache()

        return depths

    @staticmethod
    def _fit_affine(
        current: np.ndarray,
        reference: np.ndarray,
        mask: Optional[np.ndarray] = None,
        trim: float = 0.0,
        method: str = "ols",
    ) -> Tuple[float, float]:
        """
        Least-squares scale/shift mapping `current` onto `reference`.

        Used on the overlapping frames between chunks so multi-view and metric
        models don't drift in scale across chunk boundaries, and frame to frame
        by the temporal alignment pass. Returns (a, b) for a * current + b;
        falls back to identity if the fit is degenerate.

        Args:
            mask: optional bool array (same shape) restricting which pixels
                  vote — the alignment pass passes "RGB didn't change here",
                  so a moving subject can't drag the background's scale.
            trim: fraction of worst residuals dropped before a second fit.
                  Occlusion edges and depth-model ringing are a few percent of
                  pixels but can carry most of the squared error.
            method: "ols" regresses reference on current — right when
                  `current` is the clean side, as with re-inferred chunk
                  overlaps. "tls" (orthogonal regression) treats both sides as
                  equally noisy. Frame-to-frame alignment needs it: OLS slope is
                  biased toward zero when x is noisy (regression dilution), so
                  every frame came out slightly shrunk and chaining 124 frames
                  collapsed the depth range by a third. TLS holds the range
                  (span ratio 0.98-1.01 over a clip) with the same per-pixel fit.
        """
        x = current.reshape(-1)
        y = reference.reshape(-1)
        if mask is not None:
            m = mask.reshape(-1)
            x = x[m]
            y = y[m]
        x = x.astype(np.float64)
        y = y.astype(np.float64)

        # Subsample - a few hundred thousand pixels is plenty for two unknowns
        max_samples = 200_000
        if x.size > max_samples:
            step = x.size // max_samples
            x = x[::step]
            y = y[::step]

        finite = np.isfinite(x) & np.isfinite(y)
        if finite.sum() < 16:
            return 1.0, 0.0
        x = x[finite]
        y = y[finite]

        def solve(x, y):
            var = float(np.var(x))
            if not np.isfinite(var) or var < 1e-12:
                return None
            sxy = float(np.cov(x, y, bias=True)[0, 1])
            if method == "tls":
                syy = float(np.var(y))
                if abs(sxy) < 1e-12:
                    return None
                a = (syy - var + np.sqrt((syy - var) ** 2 + 4 * sxy * sxy)) / (2 * sxy)
            else:
                a = sxy / var
            if not np.isfinite(a) or abs(a) < 1e-8:
                return None
            b = float(np.mean(y) - a * np.mean(x))
            if not np.isfinite(b):
                return None
            return a, b

        ab = solve(x, y)
        if ab is None:
            return 1.0, 0.0
        if trim > 0 and x.size > 64:
            resid = np.abs(ab[0] * x + ab[1] - y)   # ranking only; scale-free
            keep = resid <= np.quantile(resid, 1.0 - trim)
            ab2 = solve(x[keep], y[keep])
            if ab2 is not None:
                ab = ab2
        return ab

    def _stream_depth_to_memmap(
        self,
        frame_path_strs: List[str],
        raw_depth_path: Path,
        process_res: int,
        process_res_method: str,
        chunk_size: int,
        overlap: int,
        progress_callback: Optional[Callable[[float, str], None]] = None,
        progress_span: Tuple[float, float] = (0.1, 0.6),
    ) -> Tuple[np.memmap, float, float]:
        """
        Infer depth in chunks, writing each chunk straight to an on-disk .npy.

        Returns (memmap, global_min, global_max). Peak RAM is one chunk of
        depth plus one chunk of preprocessed input, not the whole video.
        """
        n_frames = len(frame_path_strs)
        mm: Optional[np.memmap] = None
        global_min = np.inf
        global_max = -np.inf

        p_start, p_end = progress_span
        idx = 0
        written_upto = 0   # frames [0, written_upto) already committed to mm
        cur_chunk = max(_MIN_CHUNK, chunk_size)

        while idx < n_frames:
            # Overlap only makes sense if the chunk is strictly bigger than it
            cur_overlap = min(overlap, max(0, cur_chunk - 1))
            end = min(n_frames, idx + cur_chunk)

            try:
                depths = self._infer_chunk(
                    frame_path_strs[idx:end], process_res, process_res_method
                )
            except Exception as e:
                if not self._is_oom_error(e) or cur_chunk <= _MIN_CHUNK:
                    raise
                cur_chunk = max(_MIN_CHUNK, cur_chunk // 2)
                print(f"[Depth] OOM on chunk at frame {idx}; retrying with chunk_size={cur_chunk}")
                if accel.is_accelerated():
                    accel.empty_cache()
                gc.collect()
                continue

            if mm is None:
                h, w = depths.shape[1], depths.shape[2]
                print(f"[Depth] Raw depth buffer: {n_frames}x{h}x{w} float32 "
                      f"({n_frames * h * w * 4 / 1024 ** 3:.2f} GB) -> {raw_depth_path}")
                mm = np.lib.format.open_memmap(
                    str(raw_depth_path), mode="w+", dtype=np.float32, shape=(n_frames, h, w)
                )
            elif depths.shape[1:] != mm.shape[1:]:
                # Would otherwise surface as an opaque broadcast error
                raise ValueError(
                    f"Chunk at frame {idx} returned {depths.shape[1:]} but the buffer "
                    f"is {mm.shape[1:]}; frames must share a resolution"
                )

            # Frames before write_from were already committed by the previous
            # chunk; they exist only to align this chunk's scale to it. Derive
            # this from the write cursor, not from cur_overlap, which an OOM
            # retry may have shrunk since the previous chunk.
            write_from = min(max(idx, written_upto), end)

            if write_from > idx:
                a, b = self._fit_affine(
                    depths[: write_from - idx], np.asarray(mm[idx:write_from])
                )
                if a != 1.0 or b != 0.0:
                    depths *= a
                    depths += b

            new = depths[write_from - idx:]
            if new.size:
                mm[write_from:end] = new
                chunk_min = float(np.nanmin(new))
                chunk_max = float(np.nanmax(new))
                global_min = min(global_min, chunk_min)
                global_max = max(global_max, chunk_max)
                written_upto = end

            del depths, new

            if progress_callback:
                frac = end / float(n_frames)
                progress_callback(
                    p_start + (p_end - p_start) * frac,
                    f"Depth inference {end}/{n_frames} frames",
                )
            print(f"[Depth]   Inferred {end}/{n_frames} frames (chunk={cur_chunk})")

            if end >= n_frames:
                break
            idx = end - cur_overlap

        if mm is None:
            raise ValueError("No frames were inferred")

        if not np.isfinite(global_min) or not np.isfinite(global_max):
            raise ValueError("Depth inference produced no finite values")

        return mm, global_min, global_max

    @staticmethod
    def _build_grey_cache(
        frame_paths: List[Path], shape_hw: Tuple[int, int], cache_path: Path
    ) -> np.memmap:
        """
        Blurred greyscale copies of the source frames at depth resolution.

        The alignment and temporal filter both ask "did the picture change at
        this pixel between these two frames?", which needs the RGB on the depth
        grid. float16 on disk: ~1 MB per frame at DA3's ~1000px working size.
        """
        h, w = shape_hw
        cache = np.lib.format.open_memmap(
            str(cache_path), mode="w+", dtype=np.float16, shape=(len(frame_paths), h, w)
        )
        for i, fp in enumerate(frame_paths):
            g = cv2.imread(str(fp), cv2.IMREAD_GRAYSCALE)
            g = cv2.resize(g, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32)
            cache[i] = cv2.GaussianBlur(g, (0, 0), _GREY_BLUR_SIGMA)
        return cache

    def _align_temporal_memmap(
        self, mm: np.memmap, greys: np.memmap
    ) -> Tuple[float, float, List[Tuple[float, float]]]:
        """
        Chain-align every frame's depth scale/shift onto the frame before it.

        The mono and metric presets estimate each frame independently, and a
        relative model's scale is set by whatever is in frame — so the same
        wall comes out at a slightly different depth every frame. A clip-global
        min/max can't fix that (it applies one map to all frames); this fits a
        per-frame affine instead, voting only with pixels whose RGB didn't
        change, so a subject walking through can't drag the background.

        When almost nothing is static (a fast camera move) every pixel votes,
        trimmed. That flattens any genuine global depth change between frames,
        but a per-frame relative model never carried that information in the
        first place; the multi-view presets do, and they're the right choice
        for moving-camera shots.

        Returns (new_min, new_max, per-frame (a, b)).
        """
        n = mm.shape[0]
        prev = np.array(mm[0], dtype=np.float32)
        g_min = float(np.nanmin(prev))
        g_max = float(np.nanmax(prev))
        params = [(1.0, 0.0)]
        for t in range(1, n):
            cur = np.array(mm[t], dtype=np.float32)
            static = np.abs(greys[t].astype(np.float32) - greys[t - 1].astype(np.float32)) < _STATIC_GREY_THRESH
            mask = static if static.mean() >= _MIN_STATIC_FRACTION else None
            a, b = self._fit_affine(cur, prev, mask=mask, trim=0.2, method="tls")
            if a != 1.0 or b != 0.0:
                cur *= a
                cur += b
                mm[t] = cur
            params.append((a, b))
            g_min = min(g_min, float(np.nanmin(cur)))
            g_max = max(g_max, float(np.nanmax(cur)))
            prev = cur
        return g_min, g_max, params

    @staticmethod
    def _temporal_filter_memmap(
        mm: np.memmap, greys: np.memmap, window: int, sigma: float = _TEMPORAL_FILTER_SIGMA
    ) -> None:
        """
        Motion-aware temporal smoothing, in place.

        Each output pixel is a weighted mean of the same pixel over the window,
        with each neighbour weighted by how similar its (blurred) RGB is to the
        centre frame: exp(-(dgrey / sigma)^2), dgrey itself blurred spatially
        (_TEMPORAL_WEIGHT_BLUR) so the weights are smooth across the image.
        Where the picture is still the neighbours count fully and estimator
        noise averages out; where
        something moved they get ~zero weight, so moving edges keep their own
        depth instead of ghosting — the failure mode of the old plain median.

        Keeps a rolling buffer of the original frames so writing frame i
        doesn't feed into frames i+1 .. i+half. RAM cost is `window` frames.
        """
        if window <= 1:
            return
        n = mm.shape[0]
        half = window // 2
        buf: deque = deque()  # (index, depth, grey)
        inv_s2 = 1.0 / (sigma * sigma)

        for i in range(n):
            lo = max(0, i - half)
            hi = min(n - 1, i + half)
            while not buf or buf[-1][0] < hi:
                j = buf[-1][0] + 1 if buf else lo
                buf.append((j, np.array(mm[j], dtype=np.float32), greys[j].astype(np.float32)))
            while buf and buf[0][0] < lo:
                buf.popleft()
            if len(buf) == 1:
                continue

            centre = next(item for item in buf if item[0] == i)
            g_i = centre[2]
            acc = centre[1].copy()
            wsum = np.ones_like(acc)
            for j, d_j, g_j in buf:
                if j == i:
                    continue
                diff = cv2.GaussianBlur(np.abs(g_j - g_i), (0, 0), _TEMPORAL_WEIGHT_BLUR)
                w = np.exp(-np.square(diff) * inv_s2)
                acc += w * d_j
                wsum += w
            mm[i] = acc / wsum

    @staticmethod
    def _robust_range(mm: np.memmap, lo_pct: float = 0.5, hi_pct: float = 99.5) -> Tuple[float, float]:
        """
        Clip-global robust depth range from a strided sample of every frame.

        Same percentiles get_depth_z uses per image, so a single-frame result
        and the matching video frame land on the same Z scale — and one blown
        sky pixel can't crush the subject's depth for the whole clip.
        """
        n, h, w = mm.shape
        step = max(1, int(np.sqrt(h * w * n / 2_000_000)))
        sample = np.concatenate([
            np.asarray(mm[t, ::step, ::step], dtype=np.float32).reshape(-1) for t in range(n)
        ])
        sample = sample[np.isfinite(sample)]
        return float(np.percentile(sample, lo_pct)), float(np.percentile(sample, hi_pct))

    # ========================================================================
    # Video Batch Processing (overrides BasePreprocessor.process_video)
    # ========================================================================

    def process_video(
        self,
        video_path: Path,
        output_path: Path,
        output_mode: str = "mp4",
        progress_callback: Optional[Callable[[float, str], None]] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Process video with chunked inference and global normalization.

        For DA3 models, frames are inferred in chunks and streamed to an
        on-disk float32 .npy memmap, then normalized using the GLOBAL min/max
        across all frames. Global normalization prevents the temporal jitter
        caused by per-frame normalization; chunking keeps peak memory
        proportional to chunk_size instead of the frame count.

        Chunk size has no mathematical effect on the mono presets: their
        backbone uses local (per-view) attention only, so each frame is
        computed independently. It is not bit-exact, because the model runs
        under bfloat16 autocast and is not reproducible run to run even at a
        fixed batch size — measured drift between chunk sizes is ~1e-3 of the
        depth range on ~0.4% of pixels, concentrated on depth edges, i.e.
        below one 8-bit level.

        Multi-view presets (da3_base, da3_large, da3_giant) and the metric
        preset do depend on batch composition, so they re-infer
        `chunk_overlap` frames per chunk and affine-align each chunk to the
        previous one to keep depth scale continuous across boundaries.

        Independently of chunking, every frame is then chain-aligned onto the
        previous one (temporal_align) and optionally motion-aware smoothed
        (temporal_smooth) — see _align_temporal_memmap / _temporal_filter_memmap.

        Non-DA3 models fall back to frame-by-frame processing via the base class.

        Args:
            video_path: Input video file
            output_path: Output video file or directory
            output_mode: 'mp4' or 'sequence'
            progress_callback: Optional (progress, message) callback
            **kwargs:
                invert: Invert depth values
                normalize: Normalize to 0-1 (uses GLOBAL min/max)
                range_min: Low end of depth range remap (0.0-1.0)
                range_max: High end of depth range remap (0.0-1.0)
                process_res: DA3 processing resolution
                process_res_method: DA3 resize method
                guided_filter: Apply guided edge refinement per-frame (default False)
                temporal_align: Per-frame scale/shift alignment on static pixels (default True)
                temporal_smooth: Motion-aware temporal filter window (0/1=off, default 0)
                chunk_size: Frames per inference call (0/None = auto from free VRAM)
                chunk_overlap: Frames re-inferred per chunk for scale alignment
        """
        self._ensure_initialized()
        
        # Non-DA3 models: fall back to frame-by-frame (base class)
        if not self._is_da3:
            return super().process_video(
                video_path=video_path,
                output_path=output_path,
                output_mode=output_mode,
                progress_callback=progress_callback,
                **kwargs
            )
        
        # DA3 batch path
        video_path = Path(video_path)
        output_path = Path(output_path)
        
        invert = kwargs.get('invert', False)
        normalize = kwargs.get('normalize', True)
        range_min = kwargs.get('range_min', 0.0)
        range_max = kwargs.get('range_max', 1.0)
        process_res = kwargs.get('process_res', self.da3_process_res)
        process_res_method = kwargs.get('process_res_method', self.da3_process_res_method)
        temporal_smooth = kwargs.get('temporal_smooth', 0)
        temporal_align = kwargs.get('temporal_align', True)
        guided_filter = kwargs.get('guided_filter', False)
        chunk_size = kwargs.get('chunk_size') or self.da3_chunk_size
        overlap = kwargs.get('chunk_overlap')
        if overlap is None:
            overlap = self.da3_chunk_overlap

        # Chunk composition only matters when the backbone mixes views or a
        # batch-global scale is fitted. Neither is true for the mono presets,
        # so they skip the overlap entirely and pay no re-inference cost.
        needs_alignment = (
            self.model_type in DA3_MULTIVIEW_MODELS
            or self.model_type in DA3_GLOBAL_SCALE_MODELS
        )
        if not needs_alignment:
            overlap = 0

        video_info = get_video_info(video_path)
        fps = video_info["fps"]
        original_size = (video_info["width"], video_info["height"])

        if chunk_size <= 0:
            proc_w, proc_h = self._estimate_processed_size(
                original_size[0], original_size[1], process_res, process_res_method
            )
            chunk_size = self._auto_chunk_size(proc_w, proc_h)
            auto_note = f" (auto, est. {proc_w}x{proc_h} processed)"
        else:
            auto_note = " (configured)"

        print(f"\n[Depth] ===== CHUNKED VIDEO DEPTH PROCESSING =====")
        print(f"[Depth] Model: {self.model_type.value}")
        print(f"[Depth] Input: {video_path}")
        print(f"[Depth] Output: {output_path}")
        print(f"[Depth] Chunk size: {chunk_size} frames{auto_note}")
        print(f"[Depth] Chunk overlap: {overlap} frames"
              f"{' (scale alignment)' if overlap else ' (not needed - local attention)'}")
        print(f"[Depth] Temporal align: {'on' if temporal_align else 'off'}")
        print(f"[Depth] Temporal smoothing: {temporal_smooth if temporal_smooth > 1 else 'off'} (motion-aware)")
        print(f"[Depth] Guided filter: {'on' if guided_filter else 'off'}")

        print(f"[Depth] Frames: {video_info['frame_count']} @ {fps:.2f}fps, {original_size[0]}x{original_size[1]}")

        # The raw depth buffer is written directly to its final destination so
        # it never has to live in RAM (and never lands on a tmpfs scratch dir).
        if output_mode == "sequence":
            output_path.mkdir(parents=True, exist_ok=True)
            raw_depth_path = output_path / "depth_raw.npy"
        else:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            raw_depth_path = output_path.parent / f"{output_path.stem}_raw.npy"

        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            input_frames_dir = temp_path / "input_frames"
            output_frames_dir = temp_path / "output_frames"
            input_frames_dir.mkdir()
            output_frames_dir.mkdir()

            # Step 1: Extract frames
            if progress_callback:
                progress_callback(0.0, "Extracting frames...")

            frame_paths = extract_frames(video_path, input_frames_dir)

            if not frame_paths:
                raise ValueError("No frames extracted from video")

            # Step 2: Chunked inference, streamed to the on-disk raw buffer
            if progress_callback:
                progress_callback(0.1, f"Running inference on {len(frame_paths)} frames...")

            frame_path_strs = [str(p) for p in frame_paths]
            mm = None

            try:
                mm, global_min, global_max = self._stream_depth_to_memmap(
                    frame_path_strs=frame_path_strs,
                    raw_depth_path=raw_depth_path,
                    process_res=process_res,
                    process_res_method=process_res_method,
                    chunk_size=chunk_size,
                    overlap=overlap,
                    progress_callback=progress_callback,
                    progress_span=(0.1, 0.55),
                )
                print(f"[Depth] Inference complete - shape: {mm.shape}")

                # Step 3: Temporal stabilisation (in place, on disk).
                # Both passes need to know where the picture changed, so cache
                # blurred greys on the depth grid once. Kept beside the raw
                # buffer rather than in the temp dir, which may be tmpfs.
                greys = None
                grey_path = raw_depth_path.with_name(f".{raw_depth_path.stem}_grey.npy")
                if (temporal_align or temporal_smooth > 1) and mm.shape[0] > 1:
                    if progress_callback:
                        progress_callback(0.55, "Temporal stabilisation...")
                    greys = self._build_grey_cache(frame_paths, mm.shape[1:], grey_path)

                if greys is not None and temporal_align:
                    print(f"[Depth] Aligning per-frame scale/shift...")
                    global_min, global_max, ab = self._align_temporal_memmap(mm, greys)
                    scales = np.array([a for a, _ in ab])
                    print(f"[Depth]   Frame-to-frame scale corrections: "
                          f"median |1-a| = {np.median(np.abs(1 - scales[1:])) * 100:.2f}%, "
                          f"max = {np.max(np.abs(1 - scales[1:])) * 100:.2f}%")

                if greys is not None and temporal_smooth > 1:
                    print(f"[Depth] Motion-aware temporal filter (window={temporal_smooth})...")
                    self._temporal_filter_memmap(mm, greys, window=temporal_smooth)

                if greys is not None:
                    del greys
                    grey_path.unlink(missing_ok=True)

                # Z for EXR (and normals) uses a robust clip-global range: the
                # same 0.5/99.5 percentiles get_depth_z uses per image. Display
                # normalisation keeps min/max so the greyscale never clips.
                z_lo, z_hi = self._robust_range(mm)

                if normalize:
                    print(f"[Depth] Global depth range: [{global_min:.4f}, {global_max:.4f}]")
                    inv_range = 1.0 / (global_max - global_min + 1e-8)

                if progress_callback:
                    progress_callback(0.6, "Post-processing depth maps...")

                # Step 4: Normalize + invert per frame, then write greyscale.
                # Each frame is read from disk, finished in place, and written
                # back, so only one frame is resident at a time.
                print(f"[Depth] Post-processing depth maps...")
                depth_is_metric = False
                for i, frame_path in enumerate(frame_paths):
                    output_frame_path = output_frames_dir / frame_path.name

                    native = np.array(mm[i], dtype=np.float32)

                    # True Z for the .npy, before the display map overwrites it.
                    # The buffer's only consumer is EXR export, which needs a Z
                    # channel: near = small, far = large, and no invert toggle
                    # baked in. The greyscale frames below keep the display
                    # convention (near = white) that people and ControlNet read.
                    z_map, depth_is_metric = self._native_to_z(
                        native, lo=z_lo, hi=z_hi
                    )

                    depth_map = native
                    if normalize:
                        np.subtract(depth_map, global_min, out=depth_map)
                        np.multiply(depth_map, inv_range, out=depth_map)

                    if invert:
                        np.subtract(1.0, depth_map, out=depth_map)

                    mm[i] = z_map
                    del z_map

                    # Resize to original dimensions if needed
                    if depth_map.shape[:2] != (original_size[1], original_size[0]):
                        depth_map = cv2.resize(depth_map, original_size, interpolation=cv2.INTER_LANCZOS4)

                    # Optional guided edge refinement (off by default)
                    if guided_filter:
                        try:
                            guide_bgr = self.load_image_bgr(frame_path)
                            depth_map = self._guided_upsample(depth_map, guide_bgr)
                        except ValueError:
                            pass

                    output_image = apply_depth_greyscale(depth_map, range_min=range_min, range_max=range_max)
                    cv2.imwrite(str(output_frame_path), output_image)

                    del depth_map

                    if (i + 1) % 10 == 0:
                        print(f"[Depth]   Processed {i+1}/{len(frame_paths)} frames")
                        if progress_callback:
                            progress_callback(
                                0.6 + 0.3 * ((i + 1) / len(frame_paths)),
                                f"Processing frame {i+1}/{len(frame_paths)}"
                            )

                mm.flush()
                self._write_depth_z_sidecar(
                    raw_depth_path, depth_is_metric,
                    normalize=normalize, invert=invert,
                    # Metric Z passes through _native_to_z untouched, so the
                    # clip-global native range is the Z range too.
                    z_range=(z_lo, z_hi) if depth_is_metric else None,
                )
                print(f"[Depth] Saved raw depth data: {raw_depth_path} "
                      f"(true Z, {'metres' if depth_is_metric else 'relative'})")

            except Exception:
                # Don't leave a half-written buffer behind for EXR export to find
                if mm is not None:
                    del mm
                    mm = None
                raw_depth_path.unlink(missing_ok=True)
                raw_depth_path.with_suffix(".json").unlink(missing_ok=True)
                raw_depth_path.with_name(f".{raw_depth_path.stem}_grey.npy").unlink(missing_ok=True)
                raise
            finally:
                if mm is not None:
                    del mm
                gc.collect()

            # Step 5: Assemble output
            if progress_callback:
                progress_callback(0.9, "Assembling output...")

            if output_mode == "sequence":
                for frame_path in sorted(output_frames_dir.glob("frame_*.png")):
                    shutil.copy(frame_path, output_path / frame_path.name)

                frames = sorted([f.name for f in output_path.glob("*.png")])

                if progress_callback:
                    progress_callback(1.0, "Complete")

                return {
                    "output_path": str(output_path),
                    "is_sequence": True,
                    "frame_count": len(frame_paths),
                    "fps": fps,
                    "first_frame": frames[0] if frames else None,
                    "frames": frames,
                    "raw_data_path": str(raw_depth_path),
                }
            else:
                assemble_video(output_frames_dir, output_path, fps)

                if progress_callback:
                    progress_callback(1.0, "Complete")

                return {
                    "output_path": str(output_path),
                    "is_sequence": False,
                    "frame_count": len(frame_paths),
                    "fps": fps,
                    "raw_data_path": str(raw_depth_path),
                }
    
    # ========================================================================
    # Inference (shared by single image and video)
    # ========================================================================
    
    def _infer_depth(
        self,
        image_rgb: np.ndarray,
        image_path: str = None,
        process_res: int = None,
        process_res_method: str = None,
        native: bool = False,
    ) -> np.ndarray:
        """
        Run inference based on loaded model type.

        native=True returns DA3's output at its working resolution instead of
        Lanczos-upsampling it to the input size. Anything that differentiates
        depth (normals) wants this: Lanczos rings at every depth edge and the
        upsample leaves interpolation steps, and the normal formula multiplies
        both by the focal length. Other models always come back at input size.
        """
        if process_res is None:
            process_res = self.da3_process_res
        if process_res_method is None:
            process_res_method = self.da3_process_res_method
        
        if self.model_type in [DepthModel.MIDAS_SMALL, DepthModel.MIDAS_LARGE]:
            input_batch = self.transform(image_rgb).to(self.device)
            with torch.no_grad():
                prediction = self.model(input_batch)
                prediction = torch.nn.functional.interpolate(
                    prediction.unsqueeze(1),
                    size=image_rgb.shape[:2],
                    mode="bicubic",
                    align_corners=False,
                ).squeeze()
            return prediction.cpu().numpy()
        
        elif self._is_da3 and self.model_type in DA3_MODEL_IDS:
            print(f"[DA3] Inference with process_res={process_res}, method={process_res_method}")
            
            if image_path:
                prediction = self.model.inference(
                    [image_path],
                    process_res=process_res,
                    process_res_method=process_res_method,
                )
            else:
                import tempfile as _tempfile
                fd, temp_path = _tempfile.mkstemp(suffix='.png')
                import os as _os
                _os.close(fd)
                try:
                    Image.fromarray(image_rgb).save(temp_path)
                    prediction = self.model.inference(
                        [temp_path],
                        process_res=process_res,
                        process_res_method=process_res_method,
                    )
                finally:
                    Path(temp_path).unlink(missing_ok=True)

            depth = np.asarray(prediction.depth[0], dtype=np.float32)
            self._release_prediction(prediction)
            del prediction

            if not native and depth.shape[:2] != image_rgb.shape[:2]:
                depth = cv2.resize(depth, (image_rgb.shape[1], image_rgb.shape[0]), interpolation=cv2.INTER_LANCZOS4)
            return depth
        
        elif self.model_type == DepthModel.DEPTH_ANYTHING_V2:
            return self.model.infer_image(image_rgb)
        
        elif self.model_type == DepthModel.ZOEDEPTH:
            pil_image = Image.fromarray(image_rgb)
            return self.model.infer_pil(pil_image)
        
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
    
    # ========================================================================
    # Raw Data Access (for EXR export, normals, etc.)
    # ========================================================================
    
    def get_raw_depth(self, image_path: Path) -> np.ndarray:
        """
        Get raw depth values (for EXR export, normal calculation, etc.)
        Returns normalized float32 depth array [0, 1]
        """
        self._ensure_initialized()
        
        image = self.load_image_bgr(image_path)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        depth = self._infer_depth(image_rgb, str(image_path))
        depth = (depth - depth.min()) / (depth.max() - depth.min() + 1e-8)
        return depth.astype(np.float32)

    def _native_to_z(
        self,
        raw: np.ndarray,
        lo: Optional[float] = None,
        hi: Optional[float] = None,
    ) -> Tuple[np.ndarray, bool]:
        """
        Raw model output -> true Z (near = small, far = large).

        Shared by get_depth_z() (per-frame, robust percentiles) and the video
        path (clip-global range, so a pan or a passing foreground object cannot
        rescale Z from frame to frame and pump the whole background).

        Args:
            raw:    native inference output, whatever orientation the model uses
            lo, hi: range to rescale against. None = robust per-frame
                    percentiles, which is what get_depth_z has always done.

        Returns:
            (z, is_metric) — see get_depth_z for what each case means.
            Never aliases `raw`: the video path derives the display map from
            the same buffer and finishes it in place, so handing back the
            input would let one overwrite the other.
        """
        if self.model_type in METRIC_MODELS and raw.min() > 0:
            return raw.astype(np.float32, copy=True), True

        if self.model_type in DISPARITY_MODELS:
            # Scale-and-shift-invariant disparity: the shift is genuinely
            # unrecoverable, so reciprocating across an assumed near/far ratio
            # is the best available reconstruction.
            d_lo = raw.min() if lo is None else lo
            d_hi = raw.max() if hi is None else hi
            disp = (raw - d_lo) / (d_hi - d_lo + 1e-8)
            raw = 1.0 / (disp * (1.0 - DISPARITY_FAR_RATIO) + DISPARITY_FAR_RATIO)
            if lo is None or hi is None:
                lo = hi = None
            else:
                # The reciprocal of a [0,1] disparity has a known range, so use
                # it rather than re-measuring: one scale for the whole clip.
                lo, hi = 1.0, 1.0 / DISPARITY_FAR_RATIO

        if lo is None or hi is None:
            lo, hi = np.percentile(raw, 0.5), np.percentile(raw, 99.5)

        z = (raw - lo) / (hi - lo + 1e-8)
        return np.clip(z, -0.1, 1.1).astype(np.float32), False

    @staticmethod
    def _z_range(z: np.ndarray) -> Tuple[float, float]:
        """Robust (0.5/99.5 pct) range of a Z buffer — same percentiles as _robust_range."""
        finite = z[np.isfinite(z)]
        return float(np.percentile(finite, 0.5)), float(np.percentile(finite, 99.5))

    def _write_depth_z_sidecar(
        self,
        raw_depth_path: Path,
        is_metric: bool,
        normalize: bool = True,
        invert: bool = False,
        z_range: Optional[Tuple[float, float]] = None,
    ) -> None:
        """
        Mark a raw depth .npy as holding true Z rather than a display map.

        The buffer used to be written in display orientation (near = white,
        with the user's invert toggle already baked in), which is the opposite
        of what an EXR Z channel means. Passes made before this existed have no
        sidecar, so EXR export can tell the two apart instead of guessing and
        silently flipping someone's geometry.

        normalize/invert are the display toggles from the pass. The buffer
        itself stays true Z regardless; EXR export reads them to add a 0..1
        'depthNorm' layer oriented like the greyscale preview. z_range is the
        robust Z range of a metric pass (clip-global for video), so that layer
        doesn't rescale frame to frame.
        """
        meta = {
            "space": "z",
            "is_metric": bool(is_metric),
            "model": self.model_type.value,
            "normalize": bool(normalize),
            "invert": bool(invert),
        }
        if z_range is not None:
            meta["z_range"] = [float(z_range[0]), float(z_range[1])]
        try:
            raw_depth_path.with_suffix(".json").write_text(json.dumps(meta, indent=2))
        except OSError as e:
            print(f"[Depth] ⚠ Could not write depth Z sidecar: {e}")

    def get_depth_z(self, image_path: Path, native: bool = False) -> Tuple[np.ndarray, bool]:
        """
        Depth oriented as true Z — near = small, far = large.

        For anything that reconstructs surface geometry (normals, point clouds,
        meshing) rather than just displaying a depth image. get_raw_depth()
        min-max normalises and hands back whatever orientation the model
        happened to use, so DA3 comes out near=0 while MiDaS/DAv2 come out
        near=1; consuming that as if it were Z silently inverts the geometry on
        half the model list.

        Relative models are rescaled to [0, 1] against ROBUST percentiles rather
        than min/max. A single blown highlight or a sliver of negative depth on
        a silhouette would otherwise set the scale for the whole frame, and the
        subject that matters is usually the one crushed by it.

        Returns:
            (depth, is_metric)
            is_metric=True  - absolute metres, usable as Z directly
            is_metric=False - relative, rescaled to [0, 1] with 0 = nearest; the
                              caller must add a near-plane offset before using
                              it as Z, because 0 means "nearest thing in frame",
                              not "at the camera"

        native=True skips the upsample to image size (DA3 only) — see
        _infer_depth.
        """
        self._ensure_initialized()

        image = self.load_image_bgr(image_path)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        raw = self._infer_depth(image_rgb, str(image_path), native=native).astype(np.float32)
        return self._native_to_z(raw)

    # ========================================================================
    # Utilities
    # ========================================================================
    

    @staticmethod
    def _guided_upsample(
        depth: np.ndarray,
        guide_bgr: np.ndarray,
        r: int = 10,
        eps: float = 1e-3,
    ) -> np.ndarray:
        """
        Guided filter: snap coarse depth edges to RGB boundaries.
        
        WARNING: This smooths depth detail. DA3 already produces sharp edges,
        so this is typically NOT needed and will degrade quality.
        Only enable via guided_filter=True kwarg when using older/coarser models
        (MiDaS, V2) that produce blocky ViT patch artifacts.

        Args:
            depth:     float32 [0,1] depth map at target resolution
            guide_bgr: uint8 BGR source image at same resolution
            r:         filter radius (10-16 works well for 1280-wide)
            eps:       regularisation - lower = sharper (1e-3 to 1e-4)

        Returns:
            float32 [0,1] depth with edge-aligned boundaries
        """
        h, w = depth.shape[:2]

        # Use luminance as guide (single channel, fast)
        guide = cv2.cvtColor(guide_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0

        # O(N) box-filter based guided filter (He et al. 2013)
        ksize = (2 * r + 1, 2 * r + 1)
        N = cv2.boxFilter(np.ones((h, w), np.float32), -1, ksize)

        mean_I  = cv2.boxFilter(guide,         -1, ksize) / N
        mean_p  = cv2.boxFilter(depth,         -1, ksize) / N
        mean_Ip = cv2.boxFilter(guide * depth, -1, ksize) / N
        mean_II = cv2.boxFilter(guide * guide, -1, ksize) / N

        cov_Ip = mean_Ip - mean_I * mean_p
        var_I  = mean_II - mean_I * mean_I

        a = cov_Ip / (var_I + eps)
        b = mean_p - a * mean_I

        mean_a = cv2.boxFilter(a, -1, ksize) / N
        mean_b = cv2.boxFilter(b, -1, ksize) / N

        return np.clip(mean_a * guide + mean_b, 0.0, 1.0)

    def unload(self):
        """Unload depth model from VRAM"""
        if self.model is not None:
            del self.model
            self.model = None
        if self.transform is not None:
            del self.transform
            self.transform = None
        super().unload()