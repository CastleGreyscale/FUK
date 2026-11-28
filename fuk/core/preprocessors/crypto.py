# core/preprocessors/crypto.py
"""
Cryptomatte / Instance Segmentation Preprocessor

Instance segmentation converted to cryptomatte-style ID mattes for compositing.

Handles both single images and video:
  - process()       -> single image segmentation via SAM2 AutomaticMaskGenerator
  - process_video() -> temporally consistent IDs, two modes:
      auto      SAM2/2.1 "everything": detect, track with SAM2VideoPredictor,
                re-detect every N frames to pick up new / re-found objects
      concepts  SAM 3 (transformers) text prompts ("person, car"): detects and
                tracks every instance of each concept on every frame, and
                names the mattes after the prompt

Both write the same outputs: crypto.mp4 (colour preview), crypto_raw.npy
(uint16 IDs, 0 = background) and crypto_raw.json (ID -> name), which EXR
export uses for the cryptomatte manifest.

Good for:
- Per-object selection in comp
- Rotoscoping automation
- Object-aware effects
- VFX isolation passes
"""

import tempfile
import shutil
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple, Callable
from enum import Enum
import cv2
import numpy as np
import torch

from .base import BasePreprocessor
from core import device as accel
import json

from core.video_utils import (
    get_video_info, extract_frames, assemble_video,
    generate_color_palette, is_video_file,
)


class SAMModel(str, Enum):
    """Available SAM model sizes"""
    TINY = "sam2_hiera_tiny"
    SMALL = "sam2_hiera_small"
    BASE = "sam2_hiera_base_plus"
    LARGE = "sam2_hiera_large"


# ============================================================================
# SAM2 Model Discovery (single source of truth)
# ============================================================================

# Checkpoint filenames — prefer 2.1, fall back to 2.0
SAM_CHECKPOINT_NAMES = {
    SAMModel.TINY:  ["sam2.1_hiera_tiny.pt", "sam2_hiera_tiny.pt"],
    SAMModel.SMALL: ["sam2.1_hiera_small.pt", "sam2_hiera_small.pt"],
    SAMModel.BASE:  ["sam2.1_hiera_base_plus.pt", "sam2_hiera_base_plus.pt"],
    SAMModel.LARGE: ["sam2.1_hiera_large.pt", "sam2_hiera_large.pt"],
}

# Hydra config names (passed to SAM2 builder, not file paths). The config must
# match the checkpoint generation: a 2.0 checkpoint under a 2.1 config loads
# with mismatched modules.
SAM_CONFIG_NAMES = {
    SAMModel.TINY:  "configs/sam2.1/sam2.1_hiera_t.yaml",
    SAMModel.SMALL: "configs/sam2.1/sam2.1_hiera_s.yaml",
    SAMModel.BASE:  "configs/sam2.1/sam2.1_hiera_b+.yaml",
    SAMModel.LARGE: "configs/sam2.1/sam2.1_hiera_l.yaml",
}
SAM2_0_CONFIG_NAMES = {
    SAMModel.TINY:  "configs/sam2/sam2_hiera_t.yaml",
    SAMModel.SMALL: "configs/sam2/sam2_hiera_s.yaml",
    SAMModel.BASE:  "configs/sam2/sam2_hiera_b+.yaml",
    SAMModel.LARGE: "configs/sam2/sam2_hiera_l.yaml",
}

# Video tracking defaults (auto mode)
VIDEO_TRACK_DEFAULTS = {
    "redetect_interval": 20,   # frames between re-detection passes (0 = frame 0 only)
    "nest_containment": 0.85,  # coarse: drop a mask this much inside a larger kept one;
                               # fine: drop a whole this much made of its kept parts
    "granularity": "fine",     # 'fine' (parts, carved into a partition) | 'coarse' (wholes)
    "claimed_fraction": 0.5,   # a re-detection this covered by tracks is not new
    "reid_iou": 0.3,           # IoU with a lost track's last mask to reuse its ID
    # Objects found by re-detection must be this much bigger than min_area, and
    # at least new_object_min_frac of the frame. Without it, re-detection on a
    # crowd shot added ~35 audience heads that flickered at their edges and
    # doubled background<->object ID flips; things that genuinely enter a shot
    # are rarely that small.
    "new_object_area_factor": 4.0,
    "new_object_min_frac": 0.0025,
    "track_cap_factor": 1.5,   # total IDs allowed = max_objects * this
    "id_hysteresis": 1.0,      # logit margin before a pixel changes owner (0 = plain argmax)
    "backfill": True,          # track newly found objects backwards to the last keyframe
}

# SAM 3 (concepts mode). Gated on Hugging Face: accept the SAM License on the
# model page and add a token in Utilities → Models (stored by huggingface_hub,
# so from_pretrained picks it up). A local copy at ~/ai/models/sam3 is used if
# present.
SAM3_MODEL_ID = "facebook/sam3"
SAM3_LOCAL_PATH = Path.home() / "ai" / "models" / "sam3"

# Standard mask generator settings (shared between image and video paths)
MASK_GENERATOR_DEFAULTS = {
    "points_per_side": 32,
    "points_per_batch": 64,
    "pred_iou_thresh": 0.8,
    "stability_score_thresh": 0.92,
    "crop_n_layers": 1,
    "min_mask_region_area": 100,
}

# Map string sizes to enum (for API convenience)
SIZE_STRING_MAP = {
    "tiny": SAMModel.TINY,
    "small": SAMModel.SMALL,
    "base": SAMModel.BASE,
    "large": SAMModel.LARGE,
    "sam2": SAMModel.LARGE,
    "sam2_large": SAMModel.LARGE,
    "sam2_base": SAMModel.BASE,
    "sam2_small": SAMModel.SMALL,
    "sam2_tiny": SAMModel.TINY,
}


def resolve_model_size(size) -> SAMModel:
    """Convert string or SAMModel to SAMModel enum"""
    if isinstance(size, SAMModel):
        return size
    return SIZE_STRING_MAP.get(str(size).lower(), SAMModel.LARGE)


def find_sam_checkpoint(
    model_size: SAMModel,
    vendor_path: Optional[Path] = None,
) -> Tuple[Optional[Path], str]:
    """
    Find SAM2 checkpoint file and config name.
    
    Searches in order:
    1. User's ~/ai/models/sam/ directory
    2. Vendor segment-anything-2/checkpoints/
    3. General model directories
    
    Returns:
        (checkpoint_path, config_name) — checkpoint_path is None if not found
    """
    checkpoint_names = SAM_CHECKPOINT_NAMES.get(model_size, [])
    config_name = SAM_CONFIG_NAMES.get(model_size, SAM_CONFIG_NAMES[SAMModel.LARGE])
    
    # Build search directories
    search_dirs = [
        Path.home() / "ai" / "models" / "sam",
    ]
    
    if vendor_path and vendor_path.exists():
        search_dirs.append(vendor_path / "checkpoints")
        search_dirs.append(vendor_path)
    else:
        # Default vendor location
        default_vendor = Path(__file__).parent.parent.parent / "vendor" / "segment-anything-2"
        if default_vendor.exists():
            search_dirs.append(default_vendor / "checkpoints")
            search_dirs.append(default_vendor)
    
    search_dirs.extend([
        Path.home() / "ai" / "models" / "sam2",
        Path.home() / "ai" / "models" / "checkpoints",
    ])
    
    for search_dir in search_dirs:
        if not search_dir.exists():
            continue
        for ckpt_name in checkpoint_names:
            path = search_dir / ckpt_name
            if path.exists():
                if "sam2.1" not in path.name:
                    config_name = SAM2_0_CONFIG_NAMES.get(model_size, config_name)
                return path, config_name
    
    print(f"✗ SAM2 checkpoint not found for {model_size.value}")
    print("  Download from: https://github.com/facebookresearch/segment-anything-2#download-checkpoints")
    print("  Searched for:", checkpoint_names)
    return None, config_name


def detect_sam_version(checkpoint_path: Path) -> str:
    """Detect SAM version from checkpoint filename"""
    return "sam2.1" if "sam2.1" in checkpoint_path.name else "sam2"


# ============================================================================
# CryptoPreprocessor — unified image + video
# ============================================================================

class CryptoPreprocessor(BasePreprocessor):
    """
    Instance segmentation using SAM2/SAM2.1, output as cryptomatte-style ID mattes.
    
    Handles both single images and video:
      - process()       -> single image, uses AutomaticMaskGenerator
      - process_video() -> temporal tracking via SAM2VideoPredictor
    
    Generates:
    - ID matte image (colored visualization)
    - Individual mask layers (optional)
    - Raw ID data for lossless EXR export (video)
    
    Requires vendor:
        git clone https://github.com/facebookresearch/segment-anything-2 vendor/segment-anything-2
    """
    
    def __init__(
        self,
        model_size: SAMModel = SAMModel.LARGE,
        config_path: Optional[Path] = None
    ):
        super().__init__(config_path)
        self.model_size = model_size
        
        # Image path models
        self.mask_generator = None
        
        # Video path models (lazy loaded only when needed)
        self.video_predictor = None
        self.sam3_model = None
        self.sam3_processor = None
        
        self._sam_version = None
        self._vendor_path = None
        
        print(f"Crypto preprocessor initialized: {model_size.value} on {self.device}")
    
    def _initialize(self):
        """Load SAM2 model for image segmentation"""
        self._ensure_vendor_path()
        self._build_mask_generator()
    
    def _ensure_vendor_path(self):
        """Add SAM2 vendor to sys.path"""
        if self._vendor_path is not None:
            return
        
        self._vendor_path = self._get_vendor_path("segment-anything-2")
        if self._vendor_path.exists():
            import sys
            if str(self._vendor_path) not in sys.path:
                sys.path.insert(0, str(self._vendor_path))
    
    def _build_mask_generator(self):
        """Build SAM2AutomaticMaskGenerator for image segmentation"""
        if self.mask_generator is not None:
            return
        
        try:
            self._ensure_vendor_path()
            
            from sam2.build_sam import build_sam2
            from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
            
            checkpoint_path, config_name = find_sam_checkpoint(
                self.model_size, self._vendor_path
            )
            
            if not checkpoint_path:
                raise FileNotFoundError("SAM2 checkpoint not found")
            
            self._sam_version = detect_sam_version(checkpoint_path)
            
            print(f"[Crypto] Loading SAM2 {self.model_size.value}...")
            print(f"[Crypto]   Version: {self._sam_version}")
            print(f"[Crypto]   Checkpoint: {checkpoint_path}")
            
            sam2_model = build_sam2(
                config_file=config_name,
                ckpt_path=str(checkpoint_path),
                device=self.device,
            )
            
            self.mask_generator = SAM2AutomaticMaskGenerator(
                model=sam2_model,
                **MASK_GENERATOR_DEFAULTS,
            )
            
            print(f"✓ SAM2 ({self._sam_version}) mask generator loaded")
            
        except ImportError as e:
            raise ImportError(
                f"SAM2 not installed. Setup:\n"
                f"  git clone https://github.com/facebookresearch/segment-anything-2 vendor/segment-anything-2\n"
                f"  cd vendor/segment-anything-2\n"
                f"  pip install -e . --break-system-packages\n"
                f"Error: {e}"
            )
    
    def _build_video_predictor(self):
        """Build SAM2VideoPredictor for temporal tracking (lazy, only for video)"""
        if self.video_predictor is not None:
            return
        
        self._ensure_vendor_path()
        
        from sam2.build_sam import build_sam2_video_predictor
        
        checkpoint_path, config_name = find_sam_checkpoint(
            self.model_size, self._vendor_path
        )
        
        if not checkpoint_path:
            raise FileNotFoundError("SAM2 checkpoint not found for video predictor")
        
        self._sam_version = detect_sam_version(checkpoint_path)
        
        print(f"[Crypto] Loading SAM2 video predictor...")
        print(f"[Crypto]   Checkpoint: {checkpoint_path}")
        
        self.video_predictor = build_sam2_video_predictor(
            config_file=config_name,
            ckpt_path=str(checkpoint_path),
            device=self.device,
        )
        
        print(f"✓ SAM2 video predictor loaded")
    
    # ========================================================================
    # Single Image Processing
    # ========================================================================
    
    def process(
        self,
        image_path: Path,
        output_path: Path,
        max_objects: int = 50,
        min_area: int = 500,
        output_mode: str = "id_matte",
        exact_output: bool = False,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Generate instance segmentation / cryptomatte for a single image.
        
        Args:
            image_path: Input image
            output_path: Where to save result
            max_objects: Maximum number of objects to segment
            min_area: Minimum mask area in pixels
            output_mode: 'id_matte', 'layers', or 'both'
            exact_output: If True, write to exact output_path (for video frames)
        """
        self._ensure_initialized()
        
        image = self.load_image_bgr(image_path)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        h, w = image.shape[:2]
        
        print(f"Segmenting image ({w}x{h}) with {self._sam_version or 'SAM2'}...")
        masks = self.mask_generator.generate(image_rgb)
        
        masks = [m for m in masks if m['area'] >= min_area]
        masks = sorted(masks, key=lambda x: x['area'], reverse=True)[:max_objects]
        
        print(f"Found {len(masks)} objects")
        
        outputs = {}
        
        if output_mode in ['id_matte', 'both']:
            colors = generate_color_palette(len(masks))
            id_matte = self._create_id_matte(masks, (h, w), colors)
            
            params = {
                'method': 'crypto',
                'mode': 'id_matte',
                'num_objects': len(masks),
                'max_objects': max_objects,
                'sam_version': self._sam_version,
            }
            final_output = self._make_unique_path(output_path, params, exact_output=exact_output)
            cv2.imwrite(str(final_output), cv2.cvtColor(id_matte, cv2.COLOR_RGB2BGR))
            outputs['id_matte'] = str(final_output)
        
        if output_mode in ['layers', 'both']:
            layers_dir = output_path.parent / f"{output_path.stem}_layers"
            layers_dir.mkdir(parents=True, exist_ok=True)
            
            layer_paths = []
            for i, mask in enumerate(masks):
                mask_image = (mask['segmentation'].astype(np.uint8) * 255)
                layer_path = layers_dir / f"object_{i:03d}.png"
                cv2.imwrite(str(layer_path), mask_image)
                layer_paths.append(str(layer_path))
            
            outputs['layers'] = layer_paths
            outputs['layers_dir'] = str(layers_dir)
        
        return {
            "output_path": outputs.get('id_matte', outputs.get('layers', [None])[0]),
            "method": "crypto",
            "num_objects": len(masks),
            "sam_version": self._sam_version,
            "outputs": outputs,
            "parameters": {
                'max_objects': max_objects,
                'min_area': min_area,
                'output_mode': output_mode,
            },
        }
    
    # ========================================================================
    # Video Processing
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
        Temporally consistent ID mattes for a clip.

        Args:
            video_path: Input video file
            output_path: Output video file or directory
            output_mode: 'mp4' or 'sequence'
            progress_callback: Optional (progress, message) callback
            **kwargs:
                mode: 'auto' (SAM2 everything, default) or 'concepts' (SAM 3)
                concepts: list or comma-separated string of text prompts (concepts mode)
                max_objects: Maximum objects found on frame 0 (auto, default 50);
                             total IDs over the clip are capped at 1.5x this
                min_area: Minimum mask area in pixels (auto, default 500)
                redetect_interval: Frames between re-detection passes (auto, default 20; 0 = off)
                backfill: Track newly found objects back to the previous keyframe (auto, default True)
                granularity: 'fine' (parts, as a partition) or 'coarse' (wholes only) (auto)
        """
        video_path = Path(video_path)
        output_path = Path(output_path)
        mode = kwargs.get("mode", "auto") or "auto"

        video_info = get_video_info(video_path)
        fps = video_info["fps"]
        width, height = video_info["width"], video_info["height"]

        print(f"\n[Crypto] ===== VIDEO CRYPTO MATTE ({mode}) =====")
        print(f"[Crypto] Input: {video_path}")
        print(f"[Crypto] Video: {video_info['frame_count']} frames @ {fps:.2f}fps, {width}x{height}")

        def report(p, msg):
            if progress_callback:
                progress_callback(p, msg)

        if output_mode == "sequence":
            output_path.mkdir(parents=True, exist_ok=True)
            raw_path = output_path / "crypto_raw.npy"
        else:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            raw_path = output_path.parent / f"{output_path.stem}_raw.npy"

        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            input_frames_dir = temp_path / "input_frames"
            output_frames_dir = temp_path / "output_frames"
            input_frames_dir.mkdir()
            output_frames_dir.mkdir()

            report(0.0, "Extracting frames...")
            frame_paths = extract_frames(video_path, input_frames_dir)
            if not frame_paths:
                raise ValueError("No frames extracted from video")
            n_frames = len(frame_paths)

            # IDs stream straight to their final .npy: at 1080p a few hundred
            # frames of uint16 is GBs, and the temp dir may be tmpfs.
            ids = np.lib.format.open_memmap(
                str(raw_path), mode="w+", dtype=np.uint16, shape=(n_frames, height, width)
            )
            try:
                if mode == "concepts":
                    labels = self._track_concepts(
                        frame_paths, ids, kwargs.get("concepts"),
                        progress=lambda p, m: report(0.05 + 0.75 * p, m),
                    )
                else:
                    labels = self._track_auto(
                        frame_paths, ids, temp_path,
                        max_objects=kwargs.get("max_objects", 50),
                        min_area=kwargs.get("min_area", 500),
                        redetect_interval=kwargs.get(
                            "redetect_interval", VIDEO_TRACK_DEFAULTS["redetect_interval"]),
                        backfill=kwargs.get("backfill", VIDEO_TRACK_DEFAULTS["backfill"]),
                        granularity=kwargs.get("granularity") or VIDEO_TRACK_DEFAULTS["granularity"],
                        progress=lambda p, m: report(0.05 + 0.75 * p, m),
                    )

                # Colour preview. A palette LUT indexed by ID keeps an object's
                # colour fixed for the whole clip.
                report(0.8, "Rendering ID mattes...")
                max_id = int(max(labels.keys(), default=0))
                lut = np.zeros((max_id + 1, 3), dtype=np.uint8)
                if max_id:
                    lut[1:] = np.array(generate_color_palette(max_id), dtype=np.uint8)
                lut_bgr = lut[:, ::-1].copy()
                for f, fp in enumerate(frame_paths):
                    cv2.imwrite(str(output_frames_dir / fp.name), lut_bgr[np.asarray(ids[f])])
                ids.flush()
            except Exception:
                del ids
                raw_path.unlink(missing_ok=True)
                raise
            del ids

            self._write_crypto_sidecar(raw_path, labels, mode)
            print(f"[Crypto] Saved raw crypto data: {raw_path} ({len(labels)} IDs)")

            report(0.9, "Assembling output...")
            result = {
                "fps": fps,
                "frame_count": n_frames,
                "num_objects": len(labels),
                "sam_version": "sam3" if mode == "concepts" else self._sam_version,
                "mode": mode,
                "labels": {str(k): v for k, v in labels.items()},
                "raw_data_path": str(raw_path),
            }
            if output_mode == "sequence":
                for fp in sorted(output_frames_dir.glob("frame_*.png")):
                    shutil.copy(fp, output_path / fp.name)
                frames_list = [f.name for f in sorted(output_path.glob("*.png"))]
                result.update({
                    "output_path": str(output_path),
                    "is_sequence": True,
                    "first_frame": frames_list[0] if frames_list else None,
                    "frames": frames_list,
                })
            else:
                assemble_video(output_frames_dir, output_path, fps)
                result.update({"output_path": str(output_path), "is_sequence": False})

        report(1.0, "Complete")
        return result

    # ------------------------------------------------------------------
    # Auto mode (SAM2 everything + tracking)
    # ------------------------------------------------------------------

    @staticmethod
    def _dedupe_nested(masks: List[Dict], containment: float) -> List[Dict]:
        """
        Keep one granularity level: drop masks that sit inside a larger kept one.

        The automatic generator returns wholes and their parts (a person and
        that person's shirt). Tracked separately, a part and its parent fight
        over the same pixels and the winner changes frame to frame — a large
        share of the ID flicker. Masks arrive largest first, so a mask is
        dropped when `containment` of it is already covered by kept masks.
        """
        kept: List[Dict] = []
        covered = None
        for m in masks:
            seg = m["segmentation"]
            if covered is not None:
                area = max(int(m["area"]), 1)
                if np.count_nonzero(seg & covered) / area >= containment:
                    continue
                covered |= seg
            else:
                covered = seg.copy()
            kept.append(m)
        return kept

    @staticmethod
    def _partition_masks(masks: List[Dict], containment: float, min_area: int) -> List[Dict]:
        """
        Finest-granularity, non-overlapping masks: parts win, wholes are carved.

        Masks are taken smallest first. A larger mask that is already
        `containment` covered by kept smaller ones is a whole made of its parts
        and is dropped; otherwise it is kept with the claimed pixels removed,
        so it covers only what its parts don't (a wall minus the graffiti on
        it). The result is a partition, so tracked objects start with no
        overlap to fight over — the same stability as keeping only wholes,
        without throwing away the face / hair / jacket split.
        """
        kept: List[Dict] = []
        covered = None
        for m in sorted(masks, key=lambda x: x["area"]):
            seg = m["segmentation"]
            if covered is None:
                covered = np.zeros_like(seg, dtype=bool)
            area = max(int(np.count_nonzero(seg)), 1)
            claimed = np.count_nonzero(seg & covered)
            if claimed / area >= containment:
                continue
            if claimed:
                seg = seg & ~covered
                remaining = int(np.count_nonzero(seg))
                if remaining < min_area:
                    continue
                m = {**m, "segmentation": seg, "area": remaining}
            covered |= seg
            kept.append(m)
        return sorted(kept, key=lambda x: x["area"], reverse=True)

    def _detect(self, frame_rgb: np.ndarray, min_area: int, limit: int, granularity: str = "fine") -> List[Dict]:
        masks = self.mask_generator.generate(frame_rgb)
        masks = [m for m in masks if m["area"] >= min_area]
        if granularity == "fine":
            masks = self._partition_masks(masks, VIDEO_TRACK_DEFAULTS["nest_containment"], min_area)
        else:
            masks = sorted(masks, key=lambda x: x["area"], reverse=True)
            masks = self._dedupe_nested(masks, VIDEO_TRACK_DEFAULTS["nest_containment"])
        return masks[:limit]

    @staticmethod
    def _logits_to_ids(
        logits: "torch.Tensor",
        obj_ids: List[int],
        prev: Optional[np.ndarray] = None,
        margin: float = 0.0,
    ) -> np.ndarray:
        """
        Per-pixel owner from object logits -> uint16 ID map (0 = background).

        One owner per pixel, decided by confidence, instead of painting masks
        in index order where whichever object came last silently won overlaps.

        With `prev` (last frame's map) and a margin, ownership is sticky: a
        pixel keeps last frame's object while that object's logit stays above
        -margin and no rival beats it by more than margin, and switching
        between background and an object also needs |logit| > margin. Plain
        argmax re-decided every shared edge from noisy logits each frame, so
        boundaries between adjacent parts jittered on perfectly still pixels.
        Where something actually moves the logits swing far past the margin
        and the switch happens immediately.
        """
        lg = (logits[:, 0] if logits.dim() == 4 else logits).float()
        best, idx = lg.max(dim=0)
        lut = torch.tensor([o + 1 for o in obj_ids], dtype=torch.int64, device=idx.device)
        win = lut[idx]
        out = torch.where(best > 0, win, torch.zeros_like(win))
        if prev is not None and margin > 0:
            prev_t = torch.from_numpy(prev.astype(np.int64)).to(idx.device)
            size = int(max(int(lut.max()), int(prev_t.max()))) + 1
            id2idx = torch.full((size,), -1, dtype=torch.int64, device=idx.device)
            id2idx[lut] = torch.arange(len(obj_ids), device=idx.device)
            pidx = id2idx[prev_t]
            has_prev_obj = pidx >= 0
            plog = torch.gather(lg, 0, pidx.clamp(min=0).unsqueeze(0)).squeeze(0)
            keep_obj = has_prev_obj & (plog > -margin) & ((best - plog) < margin)
            keep_bg = (prev_t == 0) & (best <= margin)
            out = torch.where(keep_obj, prev_t, out)
            out = torch.where(keep_bg, torch.zeros_like(out), out)
        return out.cpu().numpy().astype(np.uint16)

    def _track_auto(
        self,
        frame_paths: List[Path],
        ids: np.ndarray,
        temp_path: Path,
        max_objects: int,
        min_area: int,
        redetect_interval: int,
        backfill: bool,
        progress: Callable[[float, str], None],
        granularity: str = "fine",
    ) -> Dict[int, str]:
        self._ensure_initialized()
        self._build_video_predictor()
        pred = self.video_predictor
        n = len(frame_paths)
        cfg = VIDEO_TRACK_DEFAULTS
        track_cap = max(max_objects, int(max_objects * cfg["track_cap_factor"]))

        progress(0.0, "Detecting objects on frame 0...")
        masks0 = self._detect(self._load_rgb(frame_paths[0]), min_area, max_objects, granularity)
        print(f"[Crypto] Frame 0: {len(masks0)} objects ({granularity} granularity)")
        if not masks0 and redetect_interval <= 0:
            return {}

        # SAM2's video loader wants a folder of <index>.jpg
        jpeg_dir = temp_path / "jpeg_frames"
        jpeg_dir.mkdir()
        for i, fp in enumerate(frame_paths):
            cv2.imwrite(str(jpeg_dir / f"{i:05d}.jpg"), cv2.imread(str(fp)),
                        [cv2.IMWRITE_JPEG_QUALITY, 95])

        # Per-object memory is kept for every frame; past a few thousand
        # object-frames it no longer fits next to the model on 24GB.
        offload_state = n * track_cap > 4000
        labels: Dict[int, str] = {}
        last_seen: Dict[int, int] = {}   # obj_id -> last frame it had pixels
        backfill_jobs: List[Tuple[int, Dict[int, np.ndarray]]] = []

        device_type = "cuda" if str(self.device).startswith("cuda") else str(self.device)
        with torch.inference_mode(), torch.autocast(device_type, dtype=torch.bfloat16):
            state = pred.init_state(
                video_path=str(jpeg_dir),
                offload_video_to_cpu=True,
                offload_state_to_cpu=offload_state,
            )
            next_id = 0
            for m in masks0:
                # The mask itself, not its bbox: a box around a part (a shirt)
                # is ambiguous and SAM2 often snaps to the whole person.
                pred.add_new_mask(state, frame_idx=0, obj_id=next_id, mask=m["segmentation"])
                labels[next_id + 1] = f"object_{next_id + 1:03d}"
                next_id += 1

            keyframes = list(range(redetect_interval, n, redetect_interval)) if redetect_interval > 0 else []
            seg_start = 0
            if not masks0:
                # Nothing on frame 0: start at the first keyframe that finds something
                seg_start = None

            for end in keyframes + [n - 1]:
                if seg_start is not None and next_id > 0:
                    for fidx, obj_ids, logits in pred.propagate_in_video(
                        state, start_frame_idx=seg_start, max_frame_num_to_track=end - seg_start
                    ):
                        prev = np.asarray(ids[fidx - 1]) if fidx > 0 else None
                        frame_ids = self._logits_to_ids(logits, obj_ids, prev, cfg["id_hysteresis"])
                        ids[fidx] = frame_ids
                        for v in np.unique(frame_ids):
                            if v:
                                last_seen[int(v) - 1] = fidx
                        progress((fidx + 1) / n * 0.95, f"Tracking frame {fidx + 1}/{n} ({next_id} objects)")

                if end >= n - 1 or next_id >= track_cap:
                    if end < n - 1 and seg_start is not None:
                        # Cap reached: track the rest without re-detecting
                        for fidx, obj_ids, logits in pred.propagate_in_video(
                            state, start_frame_idx=end, max_frame_num_to_track=n - 1 - end
                        ):
                            prev = np.asarray(ids[fidx - 1]) if fidx > 0 else None
                            ids[fidx] = self._logits_to_ids(logits, obj_ids, prev, cfg["id_hysteresis"])
                            progress((fidx + 1) / n * 0.95, f"Tracking frame {fidx + 1}/{n}")
                    break

                # Re-detect on the keyframe just tracked
                k = end
                new_min_area = max(
                    min_area * cfg["new_object_area_factor"],
                    cfg["new_object_min_frac"] * ids.shape[1] * ids.shape[2],
                )
                cands = self._detect(self._load_rgb(frame_paths[k]), min_area, max_objects, granularity)
                cur = np.array(ids[k])
                added: Dict[int, np.ndarray] = {}
                reused = 0
                for c in cands:
                    seg = c["segmentation"]
                    area = max(int(np.count_nonzero(seg)), 1)
                    if np.count_nonzero(cur[seg]) / area >= cfg["claimed_fraction"]:
                        continue
                    oid = self._match_lost_track(seg, k, cur, last_seen, ids, cfg["reid_iou"])
                    if oid is None:
                        if next_id >= track_cap or area < new_min_area:
                            continue
                        oid = next_id
                        next_id += 1
                        labels[oid + 1] = f"object_{oid + 1:03d}"
                        added[oid] = seg
                    else:
                        reused += 1
                    pred.add_new_mask(state, frame_idx=k, obj_id=oid, mask=seg)
                    cur[seg & (cur == 0)] = oid + 1   # so overlapping candidates don't double-add
                if added or reused:
                    print(f"[Crypto] Keyframe {k}: +{len(added)} new, {reused} re-found")
                if added and backfill:
                    backfill_jobs.append((k, added))
                if seg_start is None and next_id > 0:
                    seg_start = k
                elif seg_start is not None:
                    # Re-run from k so the new prompts condition frame k
                    seg_start = k

            pred.reset_state(state)

            # Objects first found at keyframe k entered somewhere in the
            # preceding interval. Track them backwards, alone, into pixels no
            # existing object owns — existing tracks keep priority.
            if backfill_jobs:
                progress(0.95, f"Backfilling {sum(len(a) for _, a in backfill_jobs)} new objects...")
                for k, added in backfill_jobs:
                    pred.reset_state(state)
                    for oid, seg in added.items():
                        pred.add_new_mask(state, frame_idx=k, obj_id=oid, mask=seg)
                    for fidx, obj_ids, logits in pred.propagate_in_video(
                        state, start_frame_idx=k, max_frame_num_to_track=redetect_interval - 1, reverse=True
                    ):
                        if fidx == k:
                            continue
                        new_ids = self._logits_to_ids(logits, obj_ids)
                        frame = np.array(ids[fidx])
                        fill = (frame == 0) & (new_ids > 0)
                        if fill.any():
                            frame[fill] = new_ids[fill]
                            ids[fidx] = frame
                pred.reset_state(state)
            del state

        if accel.is_accelerated():
            accel.empty_cache()
        print(f"[Crypto] Tracked {next_id} objects")
        return labels

    @staticmethod
    def _match_lost_track(
        seg: np.ndarray,
        k: int,
        cur: np.ndarray,
        last_seen: Dict[int, int],
        ids: np.ndarray,
        min_iou: float,
    ) -> Optional[int]:
        """
        A track that has vanished (occlusion, left frame) and a fresh detection
        overlapping where it was last seen are probably the same object, so it
        gets its old ID back rather than a new one.
        """
        present = set(int(v) - 1 for v in np.unique(cur) if v)
        best, best_iou = None, min_iou
        for oid, f in last_seen.items():
            if oid in present or f >= k:
                continue
            prev = np.asarray(ids[f]) == (oid + 1)
            inter = np.count_nonzero(prev & seg)
            if not inter:
                continue
            iou = inter / np.count_nonzero(prev | seg)
            if iou > best_iou:
                best, best_iou = oid, iou
        return best

    @staticmethod
    def _load_rgb(path: Path) -> np.ndarray:
        return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)

    # ------------------------------------------------------------------
    # Concepts mode (SAM 3)
    # ------------------------------------------------------------------

    def _load_sam3(self):
        if self.sam3_model is not None:
            return
        try:
            from transformers import Sam3VideoModel, Sam3VideoProcessor
        except ImportError as e:
            raise ImportError(
                "Concepts mode needs a transformers build with SAM 3 (Sam3VideoModel)."
            ) from e
        source = str(SAM3_LOCAL_PATH) if SAM3_LOCAL_PATH.exists() else SAM3_MODEL_ID
        print(f"[Crypto] Loading SAM 3 from {source}...")
        try:
            self.sam3_model = Sam3VideoModel.from_pretrained(source, torch_dtype=torch.bfloat16).to(self.device)
            self.sam3_processor = Sam3VideoProcessor.from_pretrained(source)
        except OSError as e:
            raise RuntimeError(
                f"Could not load SAM 3 ({source}). The weights are gated: accept the "
                f"SAM License at https://huggingface.co/{SAM3_MODEL_ID}, add a token "
                f"under Utilities → Models → Hugging Face access, then download SAM 3 "
                f"from the Tools list there. Original error: {e}"
            ) from e
        self.sam3_model.eval()

    def _track_concepts(
        self,
        frame_paths: List[Path],
        ids: np.ndarray,
        concepts,
        progress: Callable[[float, str], None],
    ) -> Dict[int, str]:
        """
        SAM 3 detects every instance of each text concept on every frame and
        tracks them, so objects entering later or re-appearing after occlusion
        are handled by the model. IDs are SAM 3's object IDs + 1; each is named
        after its prompt and its order of appearance (person_1, person_2...).
        """
        if isinstance(concepts, str):
            concepts = [c.strip() for c in concepts.split(",")]
        concepts = [c for c in (concepts or []) if c]
        if not concepts:
            raise ValueError("Concepts mode needs at least one text prompt (e.g. 'person, car')")

        from PIL import Image
        self._load_sam3()
        n = len(frame_paths)
        progress(0.0, f"SAM 3: tracking {', '.join(concepts)}...")

        frames = [Image.open(fp).convert("RGB") for fp in frame_paths]
        session = self.sam3_processor.init_video_session(
            video=frames,
            inference_device=self.device,
            processing_device="cpu",
            video_storage_device="cpu",
            dtype=torch.bfloat16,
        )
        del frames
        self.sam3_processor.add_text_prompt(session, concepts)

        labels: Dict[int, str] = {}
        per_prompt_count: Dict[str, int] = {}
        done = 0
        with torch.inference_mode():
            for out in self.sam3_model.propagate_in_video_iterator(session, max_frame_num_to_track=n):
                pp = self.sam3_processor.postprocess_outputs(session, out)
                f = out.frame_idx
                obj_ids = pp["object_ids"].tolist()
                for prompt, oids in pp["prompt_to_obj_ids"].items():
                    for oid in oids:
                        if oid + 1 not in labels:
                            per_prompt_count[prompt] = per_prompt_count.get(prompt, 0) + 1
                            safe = "_".join(prompt.split())
                            labels[oid + 1] = f"{safe}_{per_prompt_count[prompt]}"
                frame = torch.zeros(ids.shape[1:], dtype=torch.int32, device=pp["masks"].device)
                if obj_ids:
                    # Overlaps are only resolved within a prompt; across prompts
                    # the higher-scoring object wins (painted last).
                    order = torch.argsort(pp["scores"]).tolist()
                    for i in order:
                        frame[pp["masks"][i]] = obj_ids[i] + 1
                ids[f] = frame.cpu().numpy().astype(np.uint16)
                done += 1
                progress(done / n, f"SAM 3 frame {done}/{n} ({len(labels)} objects)")
        del session
        if accel.is_accelerated():
            accel.empty_cache()
        return labels

    def process_concepts_image(
        self,
        image_path: Path,
        output_path: Path,
        concepts,
    ) -> Dict[str, Any]:
        """
        SAM 3 concepts on a single image (first-frame preview, image Layers).

        Writes the colour preview to output_path and <stem>_raw.npy/.json
        beside it, the same contract as the video path.
        """
        image_path = Path(image_path)
        output_path = Path(output_path)
        img = self.load_image_bgr(image_path)
        h, w = img.shape[:2]
        with tempfile.TemporaryDirectory() as td:
            frame = Path(td) / "frame_000001.png"
            cv2.imwrite(str(frame), img)
            ids = np.zeros((1, h, w), dtype=np.uint16)
            labels = self._track_concepts([frame], ids, concepts, progress=lambda p, m: None)
        max_id = int(max(labels.keys(), default=0))
        lut = np.zeros((max_id + 1, 3), dtype=np.uint8)
        if max_id:
            lut[1:] = np.array(generate_color_palette(max_id), dtype=np.uint8)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(output_path), lut[:, ::-1][ids[0]])
        raw_path = output_path.parent / f"{output_path.stem}_raw.npy"
        np.save(str(raw_path), ids[0])
        self._write_crypto_sidecar(raw_path, labels, "concepts")
        return {
            "output_path": str(output_path),
            "method": "crypto",
            "num_objects": len(labels),
            "sam_version": "sam3",
            "labels": {str(k): v for k, v in labels.items()},
        }

    @staticmethod
    def _write_crypto_sidecar(raw_path: Path, labels: Dict[int, str], mode: str) -> None:
        """ID -> name map beside crypto_raw.npy, read by EXR export for the manifest."""
        meta = {"mode": mode, "labels": {str(k): v for k, v in sorted(labels.items())}}
        try:
            raw_path.with_suffix(".json").write_text(json.dumps(meta, indent=2))
        except OSError as e:
            print(f"[Crypto] Could not write crypto sidecar: {e}")

    # ========================================================================
    # Raw Data Access
    # ========================================================================
    
    def get_masks(
        self,
        image_path: Path,
        max_objects: int = 50,
        min_area: int = 500,
    ) -> List[Dict]:
        """
        Get raw mask data (for programmatic use, EXR export, etc.)
        
        Returns list of mask dicts with 'segmentation', 'area', 'bbox', etc.
        """
        self._ensure_initialized()
        
        image = self.load_image_bgr(image_path)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        masks = self.mask_generator.generate(image_rgb)
        masks = [m for m in masks if m['area'] >= min_area]
        masks = sorted(masks, key=lambda x: x['area'], reverse=True)[:max_objects]
        
        return masks
    
    def segment_point(
        self,
        image_path: Path,
        point: Tuple[int, int],
        output_path: Path,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Segment object at a specific point (interactive mode).
        TODO: Implement point-based segmentation using SAM2Predictor
        """
        return self.process(image_path, output_path, **kwargs)
    
    def get_version(self) -> str:
        return self._sam_version or "unknown"
    
    # ========================================================================
    # ID Matte Rendering
    # ========================================================================
    
    @staticmethod
    def _create_id_matte(
        masks: List[Dict],
        shape: Tuple[int, int],
        colors: List[Tuple[int, int, int]],
    ) -> np.ndarray:
        """Create ID matte from AutomaticMaskGenerator output"""
        h, w = shape
        id_matte = np.zeros((h, w, 3), dtype=np.uint8)
        
        for i, mask in enumerate(masks):
            if i < len(colors):
                mask_bool = mask['segmentation']
                id_matte[mask_bool] = colors[i]
        
        return id_matte
    
    # ========================================================================
    # VRAM Management
    # ========================================================================
    
    def unload(self):
        """Unload SAM2 models from VRAM"""
        if self.mask_generator is not None:
            del self.mask_generator
            self.mask_generator = None
        
        if self.video_predictor is not None:
            del self.video_predictor
            self.video_predictor = None

        if self.sam3_model is not None:
            del self.sam3_model
            self.sam3_model = None
            self.sam3_processor = None
        
        super().unload()