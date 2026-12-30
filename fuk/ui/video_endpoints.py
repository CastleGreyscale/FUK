# video_endpoints.py
"""
Video Processing API Endpoints for FUK Web Server

Add these endpoints to fuk_web_server.py for video support:
- /api/preprocess/video - Apply preprocessor to video
- /api/postprocess/upscale/video - Upscale video frame by frame
- /api/layers/video/generate - Generate AOV layers for video

Import and register these routes in the main server file.
"""

from fuk import paths as _fuk_paths  # ffmpeg/ffprobe resolution (cuss/paths.py)
from fastapi import APIRouter, HTTPException, BackgroundTasks
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from pathlib import Path
from typing import Optional, Dict, Any, List
from enum import Enum
import asyncio
import json
import time

# Shared video utilities (single source of truth)
from core.video_utils import (
    get_video_info as _get_video_info,
    extract_thumbnail,
)

# Create router for video endpoints
router = APIRouter(prefix="/api", tags=["video"])

# Progress tracking for async operations
video_progress: Dict[str, Dict[str, Any]] = {}


class VideoOutputMode(str, Enum):
    MP4 = "mp4"
    SEQUENCE = "sequence"


# ============================================================================
# Request Models
# ============================================================================

class VideoPreprocessRequest(BaseModel):
    """Request to preprocess a video"""
    video_path: str
    method: str  # 'canny', 'depth', 'normals', 'openpose', 'crypto'
    output_mode: VideoOutputMode = VideoOutputMode.MP4
    
    # Canny parameters
    low_threshold: int = 100
    high_threshold: int = 200
    canny_invert: bool = False
    blur_kernel: int = 3
    
    # OpenPose parameters
    detect_body: bool = True
    detect_hand: bool = False
    detect_face: bool = False
    
    # Depth parameters
    depth_model: str = "da3_mono_large"
    depth_invert: bool = False
    depth_normalize: bool = True
    depth_range_min: float = 0.0
    depth_range_max: float = 1.0
    depth_process_res: Optional[int] = None
    depth_process_res_method: Optional[str] = None

    # Normals parameters
    normals_method: str = "lotus"  # 'lotus' or 'from_depth'
    normals_depth_model: str = "da3_mono_large"  # from_depth only
    normals_space: str = "tangent"
    normals_flip_y: bool = False
    normals_flip_x: bool = False
    normals_intensity: float = 1.0
    normals_fov_deg: float = 60.0  # from_depth only
    normals_resolution: int = 1024  # Lotus only

    # Temporal stabilisation (depth, and normals derived from it)
    depth_temporal_align: bool = True
    depth_temporal_smooth: int = 5

    # Crypto parameters
    crypto_model: str = "sam2_hiera_large"
    crypto_max_objects: int = 50
    crypto_min_area: int = 500
    crypto_mode: str = "auto"            # 'auto' (SAM2) or 'concepts' (SAM 3)
    crypto_concepts: str = ""            # comma-separated prompts for concepts mode
    crypto_redetect_interval: int = 20   # auto mode: frames between re-detection
    crypto_granularity: str = "fine"     # auto mode: 'fine' (parts) or 'coarse' (whole objects)


class VideoUpscaleRequest(BaseModel):
    """Request to upscale a video"""
    source_path: str
    scale: int = 2  # 2, 4, or 8
    model: str = "realesrgan"
    denoise: float = 0.5
    output_mode: VideoOutputMode = VideoOutputMode.MP4

    # SeedVR2 only (model="seedvr2"). Ignored by the per-frame models.
    variant: str = "seedvr2_7b_fp8"
    frame_window: int = 13       # snapped to the 4n+1 lattice by the backend
    resolution_cap: int = 1920   # upper bound on any output edge
    seed: int = 42
    memory_mode: str = "auto"    # "auto" walks the escalation ladder
    # Task id from /api/task/start. Lets the endpoint publish where it writes,
    # which is how a pod run knows which directory to bring back.
    generation_id: Optional[str] = None
    # Frames crossfaded between batches. -1 derives it from frame_window; 0
    # disables blending and makes every batch boundary a visible step.
    temporal_overlap: int = -1
    # 0..1. Blends moving pixels back toward the source to keep their motion
    # blur; SeedVR2 de-blurs, which reads as stepping on moving subjects.
    motion_protection: float = 0.7


class VideoHDRRequest(BaseModel):
    """Request to convert an SDR video or still to HDR (LTX-2.5 SDR-To-HDR IC-LoRA)"""
    source_path: str
    exr_colorspace: str = "acescg"   # acescg | srgb_linear | acescct (log codes)
    seed: int = 42
    # Seam keyframes are the trained default; upstream warns against 0 strength.
    keyframes: bool = True
    keyframe_strength: float = 0.95
    # 2N-1 internal frames, every other one kept. ~2x time, fewer temporal artifacts.
    high_quality: bool = False
    memory_mode: str = "auto"        # auto | resident | offload
    # Set by the task dispatcher so progress reaches that task's bar.
    generation_id: Optional[str] = None


class VideoLayersRequest(BaseModel):
    """Request to generate layers from a video"""
    video_path: str
    
    layers: Dict[str, bool] = {
        "depth": True,
        "normals": True,
        "crypto": False,
    }
    
    # Depth settings
    depth_model: str = "da3_mono_large"
    depth_invert: bool = False
    depth_normalize: bool = True
    depth_range_min: float = 0.0
    depth_range_max: float = 1.0
    
    # Normals settings
    normals_method: str = "lotus"  # 'lotus' or 'from_depth'
    normals_depth_model: str = "da3_mono_large"  # from_depth only
    normals_space: str = "tangent"
    normals_flip_y: bool = False
    normals_intensity: float = 1.0
    normals_fov_deg: float = 60.0  # from_depth only
    normals_resolution: int = 1024  # Lotus only

    # Temporal stabilisation (depth, and normals derived from it)
    depth_temporal_align: bool = True
    depth_temporal_smooth: int = 5

    # Crypto settings
    crypto_model: str = "sam2_hiera_large"
    crypto_max_objects: int = 50
    crypto_min_area: int = 500
    crypto_mode: str = "auto"            # 'auto' (SAM2) or 'concepts' (SAM 3)
    crypto_concepts: str = ""            # comma-separated prompts for concepts mode
    crypto_redetect_interval: int = 20   # auto mode: frames between re-detection
    crypto_granularity: str = "fine"     # auto mode: 'fine' (parts) or 'coarse' (whole objects)

    # Preview mode — process only the first frame and return images instead of video
    first_frame_only: bool = False


# ============================================================================
# Helper Functions (to be imported from main server)
# ============================================================================

def setup_video_routes(
    app,
    preprocessor_manager,
    postprocessor_manager,
    resolve_input_path,
    get_generation_output_dir,
    get_project_relative_url,
    save_generation_metadata,
    DepthModel,
    NormalsMethod,
    SAMModel,
    log,
    clear_vram,
    cleanup_failed_generation,
    active_generations=None,
):
    """
    Setup video routes with access to server resources
    
    Call this from the main server file to register video endpoints.
    """
    
    from core.video_processor import VideoProcessor, OutputMode
    from core.preprocessors.depth import DepthPreprocessor
    from core.preprocessors.crypto import CryptoPreprocessor
    
    video_processor = VideoProcessor()

    def _cancel_check(generation_id):
        """A task's cancel flag, for backends that run a subprocess: POST
        /api/cancel only marks the job record."""
        def cancelled() -> bool:
            gen = (active_generations or {}).get(generation_id or "")
            return bool(gen) and gen.get("status") == "cancelled"
        return cancelled

    def _record_gen_dir(generation_id, gen_dir) -> None:
        """Publish a task's output directory on its job record (pod runs pull it)."""
        gen = (active_generations or {}).get(generation_id or "")
        if gen is not None:
            gen["gen_dir"] = str(gen_dir)

    # ==================================================================
    # Shared model string -> enum maps (defined once, used everywhere)
    # ==================================================================
    
    DEPTH_MODEL_MAP = {
        "midas_small": DepthModel.MIDAS_SMALL,
        "midas_large": DepthModel.MIDAS_LARGE,
        "depth_anything_v2": DepthModel.DEPTH_ANYTHING_V2,
        "depth_anything_v3": DepthModel.DEPTH_ANYTHING_V3,
        "da3_mono_large": DepthModel.DA3_MONO_LARGE,
        "da3_metric_large": DepthModel.DA3_METRIC_LARGE,
        "da3_base": DepthModel.DA3_BASE,
        "da3_large": DepthModel.DA3_LARGE,
        "da3_giant": DepthModel.DA3_GIANT,
        "zoedepth": DepthModel.ZOEDEPTH,
    }
    
    SAM_MODEL_MAP = {
        "sam2_hiera_tiny": SAMModel.TINY,
        "sam2_hiera_small": SAMModel.SMALL,
        "sam2_hiera_base_plus": SAMModel.BASE,
        "sam2_hiera_large": SAMModel.LARGE,
    }
    
    # ==================================================================
    # Response Builders
    # ==================================================================
    
    def _generate_thumbnail(output_path: Path) -> Optional[Path]:
        """Generate thumbnail for MP4 output, returns thumb path or None"""
        if not output_path.exists():
            return None
        thumb_path = output_path.with_suffix('.thumb.jpg')
        if thumb_path.exists():
            return thumb_path
        try:
            result = extract_thumbnail(output_path, thumb_path)
            if result:
                log.info("VideoEndpoints", f"Generated thumbnail: {thumb_path.name}")
                return result
        except Exception as e:
            log.error("VideoEndpoints", f"Failed to generate thumbnail: {e}")
        return None
    
    def build_sequence_response(
        output_path: Path,
        result: Dict[str, Any],
        gen_dir: Path
    ) -> Dict[str, Any]:
        """
        Build response data for sequence output mode.
        
        Includes:
        - output_url: URL to the sequence directory
        - preview_url: URL to the first frame (for display)
        - frames: List of frame filenames
        """
        output_url = get_project_relative_url(output_path)
        
        # Get first frame for preview
        first_frame = result.get("first_frame")
        preview_url = None
        frames = result.get("frames", [])
        
        if first_frame:
            # Build preview URL to the first frame
            first_frame_path = output_path / first_frame
            preview_url = get_project_relative_url(first_frame_path)
        
        log.info("VideoResponse", f"Sequence output: {output_path}")
        log.info("VideoResponse", f"  Preview URL: {preview_url}")
        log.info("VideoResponse", f"  Frame count: {len(frames)}")
        
        return {
            "output_url": output_url,
            "preview_url": preview_url,
            "frames": frames,
            "is_sequence": True,
        }
    
    def build_video_response(
        output_path: Path,
        result: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Build response data for MP4 output mode."""
        output_url = get_project_relative_url(output_path)
        
        # Generate thumbnail
        thumbnail_url = None
        thumb_path = _generate_thumbnail(output_path)
        if thumb_path:
            thumbnail_url = get_project_relative_url(thumb_path)
        
        response = {
            "output_url": output_url,
            "preview_url": output_url,  # Video can be its own preview
            "is_sequence": False,
        }
        
        if thumbnail_url:
            response["thumbnail_url"] = thumbnail_url
        
        return response
    
    def _build_response(output_path: Path, result: Dict, output_mode, gen_dir: Path) -> Dict:
        """Build response based on output mode (convenience wrapper)"""
        if output_mode == OutputMode.SEQUENCE:
            return build_sequence_response(output_path, result, gen_dir)
        else:
            return build_video_response(output_path, result)

    async def _upscale_video_seedvr2(request, input_path: Path, gen_dir: Path,
                                     output_mode, video_info: Dict) -> Dict:
        """
        Whole-sequence video restoration via SeedVR2.

        Runs in a worker subprocess, so this offloads to a thread rather than
        blocking the event loop for what can be several minutes.
        """
        import subprocess as _sp

        # SeedVR2 always writes a video; a frame sequence is derived from it
        # afterwards if that's what was asked for.
        video_out = gen_dir / f"upscaled_{request.scale}x.mp4"

        log.info("VideoUpscale", f"Backend: SeedVR2 ({request.variant})")
        log.info("VideoUpscale", f"Frame window: {request.frame_window}, "
                                 f"cap: {request.resolution_cap}px, "
                                 f"memory mode: {request.memory_mode}")

        start_time = time.time()
        result = await asyncio.to_thread(
            postprocessor_manager.upscale_video,
            input_path=input_path,
            output_path=video_out,
            scale=request.scale,
            model="seedvr2",
            variant=request.variant,
            frame_window=request.frame_window,
            resolution_cap=request.resolution_cap,
            seed=request.seed,
            memory_mode=request.memory_mode,
            temporal_overlap=request.temporal_overlap,
            motion_protection=request.motion_protection,
            cancelled=_cancel_check(request.generation_id),
        )
        elapsed = time.time() - start_time

        input_size = result.get("input_size", {})
        output_size = result.get("output_size", {})

        if output_mode == OutputMode.SEQUENCE:
            seq_dir = gen_dir / f"upscaled_{request.scale}x"
            seq_dir.mkdir(parents=True, exist_ok=True)
            # PNG, not JPEG — this feeds the EXR workflow, and a lossy
            # intermediate would throw away what SeedVR2 just restored.
            _sp.run(
                [_fuk_paths.ffmpeg(), "-y", "-v", "error", "-i", str(video_out),
                 "-start_number", "0", str(seq_dir / "frame_%05d.png")],
                check=True,
            )
            output_path = seq_dir
        else:
            output_path = video_out
            _generate_thumbnail(output_path)

        log.timing("VideoUpscale", start_time,
                   f"SeedVR2 complete - {result.get('frame_count', 0)} frames "
                   f"at rung '{result.get('memory_rung')}'")

        url_data = _build_response(output_path, result, output_mode, gen_dir)

        save_generation_metadata(
            gen_dir=gen_dir,
            prompt=f"Video Restore {result.get('scale', request.scale)}x (SeedVR2)",
            model=request.variant,
            seed=request.seed,
            image_size=(output_size.get("width", 0), output_size.get("height", 0)),
            source_image=str(request.source_path),
            parameters={
                "scale": result.get("scale", request.scale),
                "model": "seedvr2",
                "variant": result.get("variant", request.variant),
                "frame_window": result.get("frame_window"),
                "temporal_overlap": result.get("temporal_overlap"),
            "motion_protection": result.get("motion_protection"),
                "motion_protection": result.get("motion_protection"),
                "motion_mask_coverage": result.get("motion_mask_coverage"),
                "memory_rung": result.get("memory_rung"),
                "resolution_cap": request.resolution_cap,
                "output_mode": request.output_mode,
                "frame_count": result.get("frame_count", 0),
                "input_size": input_size,
                "output_size": output_size,
                "peak_vram_gb": result.get("peak_vram_gb"),
            },
        )

        return {
            "success": True,
            "output_path": str(output_path),
            "output_url": url_data["output_url"],
            "preview_url": url_data.get("preview_url"),
            "is_sequence": url_data.get("is_sequence", False),
            "frames": url_data.get("frames", []),
            "scale": result.get("scale", request.scale),
            "model": "seedvr2",
            "variant": result.get("variant", request.variant),
            "memory_rung": result.get("memory_rung"),
            "frame_window": result.get("frame_window"),
            "temporal_overlap": result.get("temporal_overlap"),
            "motion_protection": result.get("motion_protection"),
            "output_mode": request.output_mode,
            "input_size": input_size,
            "output_size": output_size,
            "frame_count": result.get("frame_count", 0),
            "fps": video_info.get("fps", 0),
            "duration": video_info.get("duration", 0),
            "elapsed_seconds": elapsed,
            "peak_vram_gb": result.get("peak_vram_gb"),
            "errors": [],
        }

    # ========================================================================
    # Video Preprocess Endpoint
    # ========================================================================
    
    @app.post("/api/preprocess/video")
    async def preprocess_video(request: VideoPreprocessRequest, background_tasks: BackgroundTasks):
        """
        Apply preprocessing to a video frame-by-frame
        
        Supports: canny, depth, normals, openpose, crypto
        
        Depth and crypto use their unified preprocessors which handle
        batch inference / temporal tracking internally.
        Canny, normals, openpose go through frame-by-frame VideoProcessor.
        """
        gen_dir = None
        
        try:
            # Resolve input path
            input_path = resolve_input_path(request.video_path)
            
            if input_path is None:
                raise HTTPException(status_code=400, detail="No video path provided")
            
            if not input_path.exists():
                raise HTTPException(status_code=404, detail=f"Video not found: {request.video_path}")
            
            log.header(f"VIDEO PREPROCESS: {request.method}")
            log.info("VideoPreprocess", f"Input: {input_path}")
            log.info("VideoPreprocess", f"Method: {request.method}")
            log.info("VideoPreprocess", f"Output Mode: {request.output_mode}")
            
            # Create output directory
            gen_dir = get_generation_output_dir(f"preprocess_video_{request.method}")
            
            output_mode = OutputMode.SEQUENCE if request.output_mode == "sequence" else OutputMode.MP4
            
            if output_mode == OutputMode.MP4:
                output_path = gen_dir / f"{request.method}.mp4"
            else:
                output_path = gen_dir / request.method
                # Don't create yet - let processor handle it
            
            log.info("VideoPreprocess", f"Output path: {output_path}")
            
            # Get video info
            video_info = _get_video_info(input_path)
            
            # Build processor kwargs based on method
            processor_kwargs = {}
            
            # ---- CANNY (frame-by-frame) ----
            if request.method == "canny":
                def frame_processor(inp, out):
                    return preprocessor_manager.canny(
                        image_path=inp,
                        output_path=out,
                        low_threshold=request.low_threshold,
                        high_threshold=request.high_threshold,
                        invert=request.canny_invert,
                        blur_kernel=request.blur_kernel,
                        exact_output=True,
                    )
                processor_kwargs = {
                    "low_threshold": request.low_threshold,
                    "high_threshold": request.high_threshold,
                }
                batch_processed = False
                    
            # ---- DEPTH (unified — handles batch vs frame-by-frame internally) ----
            elif request.method == "depth":
                depth_model = DEPTH_MODEL_MAP.get(request.depth_model, DepthModel.DA3_MONO_LARGE)
                
                log.info("VideoPreprocess", f"Depth model: {depth_model.value}")
                
                # The unified DepthPreprocessor handles everything:
                #   DA3 models -> batch inference with global normalization
                #   Other models -> frame-by-frame via base class
                depth_processor = DepthPreprocessor(model_type=depth_model)
                
                start_time = time.time()
                
                result = depth_processor.process_video(
                    video_path=input_path,
                    output_path=output_path,
                    output_mode="mp4" if output_mode == OutputMode.MP4 else "sequence",
                    invert=request.depth_invert,
                    normalize=request.depth_normalize,
                    temporal_align=request.depth_temporal_align,
                    temporal_smooth=request.depth_temporal_smooth,
                )
                
                elapsed = time.time() - start_time
                log.timing("VideoPreprocess", start_time, f"Complete - {result.get('frame_count', 0)} frames")
                
                # Thumbnail for MP4
                if output_mode == OutputMode.MP4:
                    _generate_thumbnail(output_path)
                
                url_data = _build_response(output_path, result, output_mode, gen_dir)
                processor_kwargs = {"depth_model": request.depth_model}
                
                # Unload model to free VRAM
                depth_processor.unload()
                
                batch_processed = True
                
            # ---- NORMALS (Lotus per frame, or one temporally aligned depth pass) ----
            elif request.method == "normals":
                from core.preprocessors.normals import NormalsPreprocessor, resolve_normals_method
                normals_method = resolve_normals_method(request.normals_method)
                depth_model = DEPTH_MODEL_MAP.get(request.normals_depth_model, DepthModel.DA3_MONO_LARGE)
                log.info("VideoPreprocess", f"Normals ({normals_method.value}"
                         + (f", depth {depth_model.value})" if normals_method == NormalsMethod.FROM_DEPTH else ")"))

                normals_processor = NormalsPreprocessor(method=normals_method, depth_model=depth_model)
                start_time = time.time()
                result = normals_processor.process_video_normals(
                    video_path=input_path,
                    output_path=output_path,
                    output_mode="mp4" if output_mode == OutputMode.MP4 else "sequence",
                    depth_kwargs={
                        "temporal_align": request.depth_temporal_align,
                        "temporal_smooth": request.depth_temporal_smooth,
                    },
                    flip_y=request.normals_flip_y,
                    flip_x=request.normals_flip_x,
                    intensity=request.normals_intensity,
                    fov_deg=request.normals_fov_deg,
                    process_res=request.normals_resolution,
                )
                normals_processor.unload()
                elapsed = time.time() - start_time
                log.timing("VideoPreprocess", start_time, f"Complete - {result.get('frame_count', 0)} frames")

                if output_mode == OutputMode.MP4:
                    _generate_thumbnail(output_path)
                url_data = _build_response(output_path, result, output_mode, gen_dir)
                processor_kwargs = {"normals_method": normals_method.value}
                if normals_method == NormalsMethod.FROM_DEPTH:
                    processor_kwargs["depth_model"] = depth_model.value
                else:
                    processor_kwargs["process_res"] = request.normals_resolution
                batch_processed = True

            # ---- OPENPOSE (frame-by-frame) ----
            elif request.method == "openpose":
                def frame_processor(inp, out):
                    return preprocessor_manager.openpose(
                        image_path=inp,
                        output_path=out,
                        detect_body=request.detect_body,
                        detect_hand=request.detect_hand,
                        detect_face=request.detect_face,
                        exact_output=True,
                    )
                processor_kwargs = {
                    "detect_body": request.detect_body,
                    "detect_hand": request.detect_hand,
                    "detect_face": request.detect_face,
                }
                batch_processed = False
                    
            # ---- CRYPTO (unified — temporal tracking via SAM2VideoPredictor) ----
            elif request.method == "crypto":
                sam_model = SAM_MODEL_MAP.get(request.crypto_model, SAMModel.LARGE)
                
                log.info("VideoPreprocess", f"Crypto model: {sam_model.value} (video tracking)")
                
                # The unified CryptoPreprocessor handles everything:
                #   process_video() -> SAM2VideoPredictor for temporal consistency
                crypto_processor = CryptoPreprocessor(model_size=sam_model)
                
                start_time = time.time()
                
                result = crypto_processor.process_video(
                    video_path=input_path,
                    output_path=output_path,
                    output_mode="mp4" if output_mode == OutputMode.MP4 else "sequence",
                    max_objects=request.crypto_max_objects,
                    min_area=request.crypto_min_area,
                    mode=request.crypto_mode,
                    concepts=request.crypto_concepts,
                    redetect_interval=request.crypto_redetect_interval,
                    granularity=request.crypto_granularity,
                )
                
                elapsed = time.time() - start_time
                log.timing("VideoPreprocess", start_time, f"Complete (video tracking) - {result.get('frame_count', 0)} frames, {result.get('num_objects', 0)} objects")
                
                # Thumbnail for MP4
                if output_mode == OutputMode.MP4:
                    _generate_thumbnail(output_path)
                
                url_data = _build_response(output_path, result, output_mode, gen_dir)
                processor_kwargs = {
                    "crypto_model": request.crypto_model,
                    "num_objects": result.get("num_objects", 0),
                    "sam_version": result.get("sam_version", "unknown"),
                }
                
                # Unload models to free VRAM
                crypto_processor.unload()
                
                batch_processed = True
            else:
                raise HTTPException(status_code=400, detail=f"Unknown method: {request.method}")
            
            # ---- Frame-by-frame path (canny, openpose) ----
            if not batch_processed:
                start_time = time.time()
                
                result = video_processor.process_video(
                    input_video=input_path,
                    output_path=output_path,
                    frame_processor=frame_processor,
                    output_mode=output_mode,
                )
                
                elapsed = time.time() - start_time
                log.timing("VideoPreprocess", start_time, f"Complete - {result.get('frame_count', 0)} frames")
                
                # Thumbnail for MP4
                if output_mode == OutputMode.MP4:
                    _generate_thumbnail(output_path)
                
                url_data = _build_response(output_path, result, output_mode, gen_dir)
            
            # Save metadata
            save_generation_metadata(
                gen_dir=gen_dir,
                prompt=f"Video Preprocess: {request.method}",
                model=request.method,
                seed=None,
                image_size=(video_info.get("width", 0), video_info.get("height", 0)),
                source_image=str(request.video_path),
                parameters={
                    "method": request.method,
                    "output_mode": request.output_mode,
                    "frame_count": result.get("frame_count", 0),
                    "fps": result.get("fps", 0),
                    "duration": result.get("duration", 0),
                    **processor_kwargs,
                },
            )

            # Extract first frame from the PROCESSED output as a companion still for
            # image gen — so you get the controlnet result (e.g. openpose skeleton),
            # not the raw source frame.
            # MP4: extract via ffmpeg. Sequence: first frame file already exists.
            first_frame_path = gen_dir / "first_frame.png"
            try:
                if output_mode == OutputMode.SEQUENCE and output_path.is_dir():
                    # Sequence: grab the first frame file directly
                    seq_frames = sorted(output_path.glob("frame_*.png"))
                    if seq_frames:
                        import shutil as _shutil
                        _shutil.copy2(seq_frames[0], first_frame_path)
                        log.info("VideoPreprocess", f"First frame copied from sequence: {seq_frames[0].name}")
                    else:
                        log.warning("VideoPreprocess", "No sequence frames found for first_frame (non-fatal)")
                else:
                    # MP4: extract frame 0 from processed video
                    extracted = extract_thumbnail(output_path, first_frame_path)
                    if extracted:
                        log.info("VideoPreprocess", f"First frame saved: {first_frame_path.name}")
                    else:
                        log.warning("VideoPreprocess", "First frame extraction returned None (non-fatal)")
            except Exception as e:
                log.warning("VideoPreprocess", f"First frame extraction failed (non-fatal): {e}")

            # Clear preprocessor caches to free VRAM after video processing
            # Video preprocessing is memory-intensive, so unload models when done
            preprocessor_manager.clear_caches([request.method])
            clear_vram()

            return {
                "success": True,
                "output_path": str(output_path),
                "output_url": url_data["output_url"],
                "preview_url": url_data.get("preview_url"),
                "is_sequence": url_data.get("is_sequence", False),
                "frames": url_data.get("frames", []),
                "method": request.method,
                "output_mode": request.output_mode,
                "frame_count": result.get("frame_count", 0),
                "fps": result.get("fps", 0),
                "duration": result.get("duration", 0),
                "elapsed_seconds": elapsed,
                "errors": result.get("errors", []),
            }
            
        except Exception as e:
            if gen_dir:
                cleanup_failed_generation(gen_dir, reason=str(e))
            # Clear caches on error too (full: the failure may be an OOM)
            preprocessor_manager.clear_caches([request.method])
            clear_vram(full=True)
            log.exception("VideoPreprocess", e)
            raise HTTPException(status_code=500, detail=str(e))
    
    # ========================================================================
    # Video Upscale Endpoint
    # ========================================================================
    
    @app.post("/api/postprocess/upscale/video")
    async def upscale_video(request: VideoUpscaleRequest):
        """
        Upscale a video frame-by-frame using Real-ESRGAN
        """
        try:
            # Resolve input path
            input_path = resolve_input_path(request.source_path)
            
            if input_path is None:
                raise HTTPException(status_code=400, detail="No video path provided")
            
            if not input_path.exists():
                raise HTTPException(status_code=404, detail=f"Video not found: {request.source_path}")
            
            log.header("VIDEO UPSCALE")
            log.info("VideoUpscale", f"Input: {input_path}")
            log.info("VideoUpscale", f"Scale: {request.scale}x")
            log.info("VideoUpscale", f"Model: {request.model}")
            log.info("VideoUpscale", f"Output Mode: {request.output_mode}")
            
            # Create output directory
            gen_dir = get_generation_output_dir(f"upscale_video_{request.scale}x")
            _record_gen_dir(request.generation_id, gen_dir)
            
            output_mode = OutputMode.SEQUENCE if request.output_mode == "sequence" else OutputMode.MP4
            
            if output_mode == OutputMode.MP4:
                output_path = gen_dir / f"upscaled_{request.scale}x.mp4"
            else:
                output_path = gen_dir / f"upscaled_{request.scale}x"
            
            log.info("VideoUpscale", f"Output path: {output_path}")

            # Get video info
            video_info = _get_video_info(input_path)

            # SeedVR2 restores the sequence as a sequence, so it bypasses the
            # frame-extraction path entirely and gets handed the whole clip.
            if request.model == "seedvr2":
                return await _upscale_video_seedvr2(
                    request, input_path, gen_dir, output_mode, video_info
                )

            # Frame-by-frame upscaling: there is no temporal model here, so
            # expect flicker on generated footage — each frame is enhanced in
            # isolation. Use model="seedvr2" for temporally coherent results.
            def frame_processor(inp, out):
                return postprocessor_manager.upscale_image(
                    input_path=inp,
                    output_path=out,
                    scale=request.scale,
                    model=request.model,
                    denoise=request.denoise,
                )
            
            # Process video
            start_time = time.time()
            
            result = video_processor.process_video(
                input_video=input_path,
                output_path=output_path,
                frame_processor=frame_processor,
                output_mode=output_mode,
            )

            # Generate thumbnail for the upscaled video
            if output_mode == OutputMode.MP4:
                _generate_thumbnail(output_path)

            elapsed = time.time() - start_time
            log.timing("VideoUpscale", start_time, f"Complete - {result.get('frame_count', 0)} frames")
            
            # Build response based on output mode
            url_data = _build_response(output_path, result, output_mode, gen_dir)
            
            # Calculate output dimensions
            input_width = video_info.get("width", 0)
            input_height = video_info.get("height", 0)
            output_width = input_width * request.scale
            output_height = input_height * request.scale
            
            # Save metadata
            save_generation_metadata(
                gen_dir=gen_dir,
                prompt=f"Video Upscale {request.scale}x",
                model=request.model,
                seed=None,
                image_size=(output_width, output_height),
                source_image=str(request.source_path),
                parameters={
                    "scale": request.scale,
                    "model": request.model,
                    "denoise": request.denoise,
                    "output_mode": request.output_mode,
                    "frame_count": result.get("frame_count", 0),
                    "input_size": {"width": input_width, "height": input_height},
                    "output_size": {"width": output_width, "height": output_height},
                },
            )
            
            return {
                "success": True,
                "output_path": str(output_path),
                "output_url": url_data["output_url"],
                "preview_url": url_data.get("preview_url"),
                "is_sequence": url_data.get("is_sequence", False),
                "frames": url_data.get("frames", []),
                "scale": request.scale,
                "model": request.model,
                "output_mode": request.output_mode,
                "input_size": {"width": input_width, "height": input_height},
                "output_size": {"width": output_width, "height": output_height},
                "frame_count": result.get("frame_count", 0),
                "fps": result.get("fps", 0),
                "duration": result.get("duration", 0),
                "elapsed_seconds": elapsed,
                "errors": result.get("errors", []),
            }
            
        except Exception as e:
            log.exception("VideoUpscale", e)
            raise HTTPException(status_code=500, detail=str(e))
    
    # ========================================================================
    # SDR -> HDR Endpoint
    # ========================================================================

    @app.post("/api/postprocess/hdr/video")
    async def convert_video_hdr(request: VideoHDRRequest):
        """
        Convert an SDR clip or still to HDR with the LTX-2.5 SDR-To-HDR IC-LoRA.

        A clip gets an EXR sequence (the deliverable) and an HLG master beside
        it; the URL handed back for display is an SDR tonemap of the master,
        since browsers cannot show HLG. A still gets one EXR and an SDR PNG.

        Stills keep the hdr_video task, endpoint and output-folder names: the
        task dispatcher, pod bridge and history scan all key on them.
        """
        from core import ltx_hdr_backend

        try:
            input_path = resolve_input_path(request.source_path)
            if input_path is None:
                raise HTTPException(status_code=400, detail="No source path provided")
            if not input_path.exists():
                raise HTTPException(status_code=404, detail=f"Source not found: {request.source_path}")

            log.header("SDR → HDR (LTX-2.5)")
            log.info("VideoHDR", f"Input: {input_path}")
            log.info("VideoHDR", f"EXR colour space: {request.exr_colorspace}, "
                                 f"keyframes: {request.keyframes}, "
                                 f"high quality: {request.high_quality}, "
                                 f"memory mode: {request.memory_mode}")

            gen_dir = get_generation_output_dir("hdr_video")
            _record_gen_dir(request.generation_id, gen_dir)
            # Upstream names the EXR folder after this: hdr_<colourspace>_exr/
            hlg_path = gen_dir / "hdr.mp4"

            # Drive the task's progress bar. Without it the only sign of life
            # is console lines, and a conversion can run for many minutes.
            progress_callback = None
            gen = (active_generations or {}).get(request.generation_id or "")
            if gen is not None:
                from datetime import datetime

                def progress_callback(fraction: float, label: str) -> None:
                    gen.update({
                        "phase": label,
                        "progress": float(fraction),
                        "updated_at": datetime.now().isoformat(),
                    })

            start_time = time.time()
            result = await asyncio.to_thread(
                ltx_hdr_backend.convert_to_hdr,
                input_path=input_path,
                output_path=hlg_path,
                exr_colorspace=request.exr_colorspace,
                seed=request.seed,
                keyframes=request.keyframes,
                keyframe_strength=request.keyframe_strength,
                high_quality=request.high_quality,
                memory_mode=request.memory_mode,
                progress_callback=progress_callback,
                cancelled=_cancel_check(request.generation_id),
            )
            elapsed = time.time() - start_time

            is_still = bool(result.get("is_still"))
            exr_path = result.get("exr_path")
            fallback = Path(exr_path) if is_still and exr_path else hlg_path
            preview_path = Path(result["preview_path"]) if result.get("preview_path") else fallback
            _generate_thumbnail(preview_path)
            size = result.get("size", {})

            log.timing("VideoHDR", start_time,
                       f"Complete - {result.get('frame_count', 0)} frames "
                       f"({result.get('memory_rung')})")

            save_generation_metadata(
                gen_dir=gen_dir,
                prompt="SDR → HDR (LTX-2.5 IC-LoRA)",
                model="ltx_hdr",
                seed=request.seed,
                image_size=(size.get("width", 0), size.get("height", 0)),
                source_image=str(request.source_path),
                parameters={
                    "model": "ltx_hdr",
                    "exr_colorspace": request.exr_colorspace,
                    "is_still": is_still,
                    "exr_dir": result.get("exr_dir"),
                    "exr_path": exr_path,
                    "hlg_path": result.get("hlg_path"),
                    "keyframes": request.keyframes,
                    "keyframe_strength": result.get("keyframe_strength"),
                    "high_quality": request.high_quality,
                    "memory_rung": result.get("memory_rung"),
                    "frame_count": result.get("frame_count", 0),
                    "padded_frames": result.get("padded_frames"),
                    "fps": result.get("fps"),
                    "peak_vram_gb": result.get("peak_vram_gb"),
                    "stats": result.get("stats"),
                },
            )

            exr_dir = result.get("exr_dir")
            return {
                "success": True,
                "output_path": str(preview_path),
                "output_url": get_project_relative_url(preview_path),
                "preview_url": get_project_relative_url(preview_path),
                "hlg_path": result.get("hlg_path"),
                "hlg_url": get_project_relative_url(hlg_path) if result.get("hlg_path") else None,
                "exr_dir": exr_dir,
                "exr_url": get_project_relative_url(Path(exr_dir or exr_path))
                           if (exr_dir or exr_path) else None,
                "exr_path": exr_path,
                "is_still": is_still,
                "exr_frames": result.get("exr_frames", 0),
                "exr_colorspace": request.exr_colorspace,
                "method": "ltx_hdr",
                "is_hdr": True,
                "memory_rung": result.get("memory_rung"),
                "input_size": size,
                "output_size": size,
                "frame_count": result.get("frame_count", 0),
                "fps": result.get("fps"),
                "elapsed_seconds": elapsed,
                "peak_vram_gb": result.get("peak_vram_gb"),
                "hdr_stats": result.get("stats"),
            }

        except HTTPException:
            raise
        except Exception as e:
            log.exception("VideoHDR", e)
            raise HTTPException(status_code=500, detail=str(e))

    # ========================================================================
    # Video Layers Endpoint
    # ========================================================================

    @app.post("/api/layers/video/generate")
    async def generate_video_layers(request: VideoLayersRequest):
        """
        Generate multiple AOV layers from a video
        
        Always produces MP4 previews + raw .npy data for each layer.
        Raw data is used by the EXR exporter for lossless output.
        
        Depth/crypto: raw .npy saved by their preprocessors
        Normals: raw .npy accumulated from frame callbacks
        """
        try:
            # Resolve input path
            input_path = resolve_input_path(request.video_path)
            
            if input_path is None:
                raise HTTPException(status_code=400, detail="No video path provided")
            
            if not input_path.exists():
                raise HTTPException(status_code=404, detail=f"Video not found: {request.video_path}")
            
            enabled_layers = [k for k, v in request.layers.items() if v]
            enabled_layers = [k for k, v in request.layers.items() if v]
            
            log.header("VIDEO LAYERS GENERATION")
            log.info("VideoLayers", f"Input: {input_path}")
            log.info("VideoLayers", f"Layers: {enabled_layers}")
            log.info("VideoLayers", f"Output: MP4 + raw .npy (always)")
            
            # Create output directory
            gen_dir = get_generation_output_dir("video_layers")
            
            log.info("VideoLayers", f"Output dir: {gen_dir}")
            
            # Get video info
            video_info = _get_video_info(input_path)
            
            # Copy source video for history preview (symlink to save space)
            import shutil
            source_copy = gen_dir / f"source{input_path.suffix}"
            try:
                source_copy.symlink_to(input_path)
                log.info("VideoLayers", f"Linked source: {source_copy.name}")
            except (OSError, NotImplementedError):
                shutil.copy2(input_path, source_copy)
                log.info("VideoLayers", f"Copied source: {source_copy.name}")
            
            # Generate thumbnail for history pane
            if source_copy.suffix == '.mp4':
                _generate_thumbnail(source_copy)
            
            # Copy latents from source generation dir so layers folder is self-contained
            # e.g. video_002/latents/generated.latent.pt -> video_layers_005/latents/
            source_latent_dir = input_path.parent / "latents"
            if source_latent_dir.exists():
                dest_latent_dir = gen_dir / "latents"
                dest_latent_dir.mkdir(exist_ok=True)
                latent_count = 0
                for latent_file in source_latent_dir.glob("*.latent.pt"):
                    shutil.copy2(latent_file, dest_latent_dir / latent_file.name)
                    latent_count += 1
                if latent_count:
                    log.info("VideoLayers", f"Copied {latent_count} latent(s) to layers dir ({sum(f.stat().st_size for f in dest_latent_dir.iterdir()) / (1024*1024):.1f} MiB)")
            else:
                log.warning("VideoLayers", f"No latents/ found at {source_latent_dir} — EXR export will need beauty_latent path")
            
            if not enabled_layers:
                raise HTTPException(status_code=400, detail="No layers enabled")

            # ----------------------------------------------------------
            # FIRST-FRAME PREVIEW — extract frame 0 and run as a single image
            # Skips all video encoding; returns PNGs just like the image handler.
            # ----------------------------------------------------------
            if request.first_frame_only:
                log.info("VideoLayers", "first_frame_only=True — extracting frame 0 for preview")
                frame0_path = gen_dir / "preview_frame.png"
                extracted = extract_thumbnail(input_path, frame0_path)
                if not extracted or not frame0_path.exists():
                    raise HTTPException(status_code=500, detail="Could not extract first frame from video")

                results = {
                    "success": True,
                    "source": get_project_relative_url(frame0_path),
                    "layers": {},
                    "errors": {},
                }

                if request.layers.get("depth"):
                    try:
                        depth_model = DEPTH_MODEL_MAP.get(request.depth_model, DepthModel.DA3_MONO_LARGE)
                        log.info("VideoLayers", f"Preview: depth ({depth_model.value})")
                        r = preprocessor_manager.depth(
                            image_path=frame0_path,
                            output_path=gen_dir / "depth.png",
                            model=depth_model,
                            invert=request.depth_invert,
                            normalize=request.depth_normalize,
                            range_min=request.depth_range_min,
                            range_max=request.depth_range_max,
                        )
                        results["layers"]["depth"] = {
                            "url": get_project_relative_url(Path(r["output_path"])),
                            "path": r["output_path"],
                            "model": r.get("model", request.depth_model),
                        }
                    except Exception as e:
                        log.error("VideoLayers", f"Preview depth failed: {e}")
                        results["errors"]["depth"] = str(e)

                if request.layers.get("normals"):
                    try:
                        from core.preprocessors.normals import resolve_normals_method
                        normals_method = resolve_normals_method(request.normals_method)
                        depth_model = DEPTH_MODEL_MAP.get(request.normals_depth_model, DepthModel.DA3_MONO_LARGE)
                        log.info("VideoLayers", f"Preview: normals ({normals_method.value})")
                        r = preprocessor_manager.normals(
                            image_path=frame0_path,
                            output_path=gen_dir / "normals.png",
                            method=normals_method,
                            depth_model=depth_model,
                            space=request.normals_space,
                            flip_y=request.normals_flip_y,
                            intensity=request.normals_intensity,
                            fov_deg=request.normals_fov_deg,
                            process_res=request.normals_resolution,
                        )
                        results["layers"]["normals"] = {
                            "url": get_project_relative_url(Path(r["output_path"])),
                            "path": r["output_path"],
                            "method": r.get("estimation", request.normals_method),
                        }
                    except Exception as e:
                        log.error("VideoLayers", f"Preview normals failed: {e}")
                        results["errors"]["normals"] = str(e)

                if request.layers.get("crypto"):
                    try:
                        sam_model = SAM_MODEL_MAP.get(request.crypto_model, SAMModel.LARGE)
                        log.info("VideoLayers", f"Preview: cryptomatte ({request.crypto_mode})")
                        if request.crypto_mode == "concepts":
                            cp = CryptoPreprocessor(model_size=sam_model)
                            try:
                                r = cp.process_concepts_image(
                                    frame0_path, gen_dir / "crypto.png", request.crypto_concepts
                                )
                            finally:
                                cp.unload()
                        else:
                            r = preprocessor_manager.crypto(
                                image_path=frame0_path,
                                output_path=gen_dir / "crypto.png",
                                model=sam_model,
                                max_objects=request.crypto_max_objects,
                                min_area=request.crypto_min_area,
                                output_mode="id_matte",
                            )
                        results["layers"]["crypto"] = {
                            "url": get_project_relative_url(Path(r["output_path"])),
                            "path": r["output_path"],
                            "num_objects": r.get("num_objects", 0),
                        }
                    except Exception as e:
                        log.error("VideoLayers", f"Preview crypto failed: {e}")
                        results["errors"]["crypto"] = str(e)

                log.success("VideoLayers", f"First-frame preview done: {list(results['layers'].keys())}")
                return results

            start_time = time.time()

            # Collect all layer results here
            all_layer_results: Dict[str, Dict[str, Any]] = {}

            # ----------------------------------------------------------
            # Depth layer - always MP4 + raw .npy (saved by preprocessor)
            # ----------------------------------------------------------
            if request.layers.get("depth"):
                depth_model = DEPTH_MODEL_MAP.get(request.depth_model, DepthModel.DA3_MONO_LARGE)
                log.info("VideoLayers", f"Processing depth layer ({depth_model.value})...")
                
                depth_output = gen_dir / "depth.mp4"
                depth_processor = DepthPreprocessor(model_type=depth_model)
                
                depth_result = depth_processor.process_video(
                    video_path=input_path,
                    output_path=depth_output,
                    output_mode="mp4",
                    invert=request.depth_invert,
                    normalize=request.depth_normalize,
                    range_min=request.depth_range_min,
                    range_max=request.depth_range_max,
                    temporal_align=request.depth_temporal_align,
                    temporal_smooth=request.depth_temporal_smooth,
                )
                
                depth_processor.unload()
                
                all_layer_results["depth"] = {
                    "output_path": depth_result["output_path"],
                    "frame_count": depth_result.get("frame_count", 0),
                    "errors": 0,
                }
                log.info("VideoLayers", f"Depth complete: {depth_result.get('frame_count', 0)} frames")
            
            # ----------------------------------------------------------
            # Normals layer - MP4 preview + raw .npy for lossless EXR.
            # Lotus runs per frame. Depth-derived normals come from one
            # temporally aligned depth pass; when the depth layer just ran
            # with the same model, its buffer is reused and no second
            # inference happens.
            # ----------------------------------------------------------
            if request.layers.get("normals"):
                from core.preprocessors.normals import NormalsPreprocessor, resolve_normals_method
                normals_method = resolve_normals_method(request.normals_method)
                depth_model = DEPTH_MODEL_MAP.get(request.normals_depth_model, DepthModel.DA3_MONO_LARGE)
                shared_depth = None
                if normals_method == NormalsMethod.FROM_DEPTH:
                    if "depth" in all_layer_results and request.normals_depth_model == request.depth_model:
                        candidate = gen_dir / "depth_raw.npy"
                        if candidate.exists():
                            shared_depth = candidate
                    log.info("VideoLayers", f"Processing normals layer (from depth, {depth_model.value}"
                                            f"{', reusing depth layer' if shared_depth else ''})...")
                else:
                    log.info("VideoLayers", f"Processing normals layer (Lotus, {request.normals_resolution}px)...")

                normals_output = gen_dir / "normals.mp4"
                normals_processor = NormalsPreprocessor(method=normals_method, depth_model=depth_model)
                normals_result = normals_processor.process_video_normals(
                    video_path=input_path,
                    output_path=normals_output,
                    depth_raw_path=shared_depth,
                    depth_kwargs={
                        "temporal_align": request.depth_temporal_align,
                        "temporal_smooth": request.depth_temporal_smooth,
                    },
                    flip_y=request.normals_flip_y,
                    intensity=request.normals_intensity,
                    fov_deg=request.normals_fov_deg,
                    process_res=request.normals_resolution,
                )
                normals_processor.unload()

                all_layer_results["normals"] = {
                    "output_path": normals_result["output_path"],
                    "frame_count": normals_result.get("frame_count", 0),
                    "errors": 0,
                }
                log.info("VideoLayers", f"Normals complete: {normals_result.get('frame_count', 0)} frames")
            
            # ----------------------------------------------------------
            # Crypto layer - always MP4 + raw .npy (saved by preprocessor)
            # ----------------------------------------------------------
            if request.layers.get("crypto"):
                sam_model = SAM_MODEL_MAP.get(request.crypto_model, SAMModel.LARGE)
                log.info("VideoLayers", f"Processing crypto layer ({request.crypto_mode}, "
                                        f"{'SAM 3' if request.crypto_mode == 'concepts' else sam_model.value})...")
                
                crypto_output = gen_dir / "crypto.mp4"
                crypto_processor = CryptoPreprocessor(model_size=sam_model)
                
                crypto_result = crypto_processor.process_video(
                    video_path=input_path,
                    output_path=crypto_output,
                    output_mode="mp4",
                    max_objects=request.crypto_max_objects,
                    min_area=request.crypto_min_area,
                    mode=request.crypto_mode,
                    concepts=request.crypto_concepts,
                    redetect_interval=request.crypto_redetect_interval,
                    granularity=request.crypto_granularity,
                )
                
                crypto_processor.unload()
                
                all_layer_results["crypto"] = {
                    "output_path": crypto_result["output_path"],
                    "frame_count": crypto_result.get("frame_count", 0),
                    "num_objects": crypto_result.get("num_objects", 0),
                    "sam_version": crypto_result.get("sam_version", "unknown"),
                    "errors": 0,
                }
                log.info("VideoLayers", f"Crypto complete: {crypto_result.get('num_objects', 0)} objects tracked")
            
            elapsed = time.time() - start_time
            log.timing("VideoLayers", start_time, f"Complete - {len(all_layer_results)} layers")
            
            # Build response — always MP4, no sequence handling
            layers_response = {}
            for layer_name, layer_data in all_layer_results.items():
                layer_path = Path(layer_data["output_path"])
                
                layers_response[layer_name] = {
                    "url": get_project_relative_url(layer_path),
                    "preview_url": get_project_relative_url(layer_path),
                    "path": str(layer_path),
                    "frame_count": layer_data.get("frame_count", 0),
                    "is_sequence": False,
                    "errors": layer_data.get("errors", 0),
                }
                
                log.info("VideoLayers", f"  {layer_name}: {layer_path}")
            
            # Save metadata
            save_generation_metadata(
                gen_dir=gen_dir,
                prompt=f"Video Layers: {', '.join(enabled_layers)}",
                model="video_layers",
                seed=None,
                image_size=(video_info.get("width", 0), video_info.get("height", 0)),
                source_image=str(request.video_path),
                parameters={
                    "layers": enabled_layers,
                    "output_mode": "mp4",
                    "frame_count": video_info.get("frame_count", 0),
                    "fps": video_info.get("fps", 0),
                },
            )
            
            return {
                "success": True,
                "layers": layers_response,
                "beauty_source": get_project_relative_url(source_copy),
                "has_latents": (gen_dir / "latents").exists(),
                "output_mode": "mp4",
                "frame_count": video_info.get("frame_count", 0),
                "fps": video_info.get("fps", 0),
                "elapsed_seconds": elapsed,
                "errors": {},
            }
            
        except Exception as e:
            log.exception("VideoLayers", e)
            raise HTTPException(status_code=500, detail=str(e))
    
    # ========================================================================
    # Video Info Endpoint
    # ========================================================================
    
    @app.post("/api/video/info")
    async def video_info_endpoint(video_path: str):
        """Get video metadata (fps, duration, dimensions, etc.)"""
        try:
            input_path = resolve_input_path(video_path)
            
            if input_path is None:
                raise HTTPException(status_code=400, detail="No video path provided")
            
            if not input_path.exists():
                raise HTTPException(status_code=404, detail=f"Video not found: {video_path}")
            
            info = _get_video_info(input_path)
            
            return {
                "success": True,
                **info,
            }
            
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))