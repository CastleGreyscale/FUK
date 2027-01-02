#!/usr/bin/env python3
"""
FUK Web Server - FastAPI backend for the FUK generation pipeline

Provides REST API endpoints for:
- Image generation (Qwen via DiffSynth-Studio)
- Video generation (Wan via DiffSynth-Studio)
- Progress monitoring (Server-Sent Events)
- File serving
- Generation history
"""

import sys
import os
from pathlib import Path

# Force unbuffered output for real-time logging
os.environ['PYTHONUNBUFFERED'] = '1'
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(line_buffering=True)

# imageio-ffmpeg (every clip DiffSynth reads or writes) starts ffmpeg with a
# preexec_fn, which makes Python fork a full copy of this process. With CUDA
# and dozens of threads running, that fork can deadlock: the job hangs, and a
# frozen copy can outlive the server, ignoring SIGTERM while it holds the port
# and tens of GB of RAM. This is the library's own switch to launch without it;
# the only loss is that Ctrl+C in the terminal also reaches ffmpeg. Set here so
# the programs the server starts (SeedVR2, HDR, training) inherit it.
os.environ.setdefault('IMAGEIO_FFMPEG_NO_PREVENT_SIGINT', '1')

    # Determine base directory (where this script is located)
BASE_DIR = Path(__file__).parent

## Paths
UI_DIR = Path(__file__).parent          # fuk/ui/
ROOT_DIR = UI_DIR.parent                 # fuk/
VENDOR_DIR = ROOT_DIR / "vendor"         # fuk/vendor/
sys.path.insert(0, str(ROOT_DIR))   # Add fuk/ to path (bare `core.*` imports)
# Repo root too, so `fuk.paths` / `cuss` import when run as a script without an
# editable install. Appended, not inserted: an installed copy should still win.
if str(ROOT_DIR.parent) not in sys.path:
    sys.path.append(str(ROOT_DIR.parent))

# Config, UI data, outputs and cache resolve through fuk.paths (env →
# cuss.toml → legacy in-repo folder → platform default). See cuss/paths.py.
from fuk import __version__ as FUK_VERSION
from fuk.paths import CONFIG_DIR, DATA_DIR, OUTPUTS_DIR, CACHE_DIR as _CACHE_DIR, ensure_dirs
ensure_dirs()



from pathlib import Path
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.responses import StreamingResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from pathlib import Path
from typing import Optional, List, Dict, Any, Literal
from file_browser_endpoints import setup_file_browser_routes
from video_endpoints import setup_video_routes
from core.diffsynth_backend import DiffSynthBackend, PRECISIONS, LEGACY_PRESETS
from core.video_processor import VideoProcessor
from core import ltx_control, seedvr2_backend
# [LAYER STACK DISABLED] from layer_stack_endpoints import setup_layer_routes, initialize_layer_endpoints
from lora_dataset_endpoints import setup_dataset_routes
import json
import asyncio
import uuid
import subprocess
from datetime import datetime
from enum import Enum
import time
import traceback
from project_endpoints import (
    setup_project_routes,
    get_generation_output_dir,
    build_output_paths,
    get_project_relative_url,
    save_generation_metadata,
    get_cache_root,
    get_default_cache_root,
    get_project_cache_dir,
    pin_shot,
    pinned_to,
    cleanup_failed_generation
)
from llm_endpoints import setup_llm_routes, _resolve_prompt as resolve_prompt_for_generation
from storyboard_endpoints import setup_storyboard_routes
from core import device as accel


# ============================================================================
# Logging Utility
# ============================================================================

# ============================================================================
# Generation Log Capture
# ============================================================================

# Global reference to active_generations (set after dict is created)
_active_generations_ref = None
_current_generation_id = None

def set_current_generation(generation_id: str):
    """Set the current generation ID for log capture"""
    global _current_generation_id
    _current_generation_id = generation_id

def clear_current_generation():
    """Clear the current generation ID"""
    global _current_generation_id
    _current_generation_id = None

# A tqdm bar as it lands in the console after ANSI stripping, e.g.
# " 45%|████▌     | 9/20 [00:12<00:15,  1.31s/it]" or "Loading shards:  60%|██ | 3/5 [...]".
import re as _tqdm_re_mod
_tqdm_re = _tqdm_re_mod.compile(r'^\s*(?:(?P<desc>.*?):\s*)?\d+%\|[^|]*\|\s*(?P<n>\d+)/(?P<total>\d+)\b')


def _track_tqdm_progress(gen: dict, line: str):
    """Mirror the latest tqdm bar into the generation's progress fields.

    Only for generations that opt in with track_tqdm (image/video runs, whose
    runners report no step progress of their own). Shows whichever bar is
    current — the denoise loop most of the time, a loading/decode bar briefly.
    """
    m = _tqdm_re.match(line)
    if not m:
        return
    n, total = int(m.group("n")), int(m.group("total"))
    if total <= 0:
        return
    desc = (m.group("desc") or "").strip()
    gen["current_step"] = n
    gen["total_steps"] = total
    gen["progress"] = min(1.0, n / total)
    gen["phase"] = desc or "sampling"


def _append_to_generation_log(line: str, level: str = "info"):
    """Append a log line to the current generation's console_log"""
    global _active_generations_ref, _current_generation_id
    if job_slots.is_uncaptured():
        return      # the pod bridge talking, not the local job
    if _active_generations_ref is None or _current_generation_id is None:
        return
    if _current_generation_id in _active_generations_ref:
        gen = _active_generations_ref[_current_generation_id]
        if "console_log" not in gen:
            gen["console_log"] = []
        # Keep last 500 lines to avoid memory bloat
        if len(gen["console_log"]) > 500:
            gen["console_log"] = gen["console_log"][-400:]
        gen["console_log"].append({"line": line, "level": level})
        if gen.get("track_tqdm") and gen.get("status") == "running":
            _track_tqdm_progress(gen, line)
        gen["updated_at"] = datetime.now().isoformat()


class FukLogger:
    """Centralized logging with timestamps and categories.
    
    When _OutputCapture is active, print() goes through _TeeStream which
    already calls _append_to_generation_log(). So we skip the direct call
    to avoid duplicate lines in the console modal.
    """
    
    COLORS = {
        'header': '\033[95m',
        'blue': '\033[94m',
        'cyan': '\033[96m',
        'green': '\033[92m',
        'yellow': '\033[93m',
        'red': '\033[91m',
        'bold': '\033[1m',
        'end': '\033[0m'
    }
    
    @staticmethod
    def timestamp():
        return datetime.now().strftime("%H:%M:%S.%f")[:-3]
    
    @staticmethod
    def _log(line: str, level: str):
        """Append to generation log only when stdout is NOT being captured."""
        if not _capture_active:
            _append_to_generation_log(line, level)
    
    @classmethod
    def header(cls, title: str, char: str = "="):
        width = 70
        line1 = char * width
        line2 = f"  {title}"
        line3 = char * width
        print(f"\n{cls.COLORS['cyan']}{line1}")
        print(line2)
        print(f"{line3}{cls.COLORS['end']}\n")
        cls._log(line1, "header")
        cls._log(line2, "header")
        cls._log(line3, "header")
    
    @classmethod
    def section(cls, title: str):
        line = f"--- {title} ---"
        print(f"\n{cls.COLORS['blue']}{line}{cls.COLORS['end']}")
        cls._log(line, "section")
    
    @classmethod
    def info(cls, category: str, message: str):
        line = f"[{cls.timestamp()}] [{category}] {message}"
        print(f"{cls.COLORS['cyan']}[{cls.timestamp()}]{cls.COLORS['end']} [{category}] {message}")
        cls._log(line, "info")
    
    @classmethod
    def success(cls, category: str, message: str):
        line = f"[{cls.timestamp()}] OK [{category}] {message}"
        print(f"{cls.COLORS['green']}{line}{cls.COLORS['end']}")
        cls._log(line, "success")
    
    @classmethod
    def warning(cls, category: str, message: str):
        line = f"[{cls.timestamp()}] WARN [{category}] {message}"
        print(f"{cls.COLORS['yellow']}{line}{cls.COLORS['end']}")
        cls._log(line, "warning")
    
    @classmethod
    def error(cls, category: str, message: str):
        line = f"[{cls.timestamp()}] ERROR [{category}] {message}"
        print(f"{cls.COLORS['red']}{line}{cls.COLORS['end']}")
        cls._log(line, "error")
    
    @classmethod
    def params(cls, title: str, params: Dict[str, Any]):
        """Log parameters in a formatted way"""
        print(f"\n{cls.COLORS['yellow']}  {title}:{cls.COLORS['end']}")
        cls._log(f"  {title}:", "params")
        for key, value in params.items():
            # Truncate long values
            str_val = str(value)
            if len(str_val) > 80:
                str_val = str_val[:77] + "..."
            line = f"    {key}: {str_val}"
            print(line)
            cls._log(line, "params")
    
    @classmethod
    def command(cls, cmd: List[str]):
        """Log a command being executed"""
        print(f"\n{cls.COLORS['bold']}  Command:{cls.COLORS['end']}")
        cls._log("  Command:", "command")
        # Format command nicely
        formatted = " \\\n    ".join(cmd)
        print(f"    {formatted}")
        cls._log(f"    {formatted}", "command")
        print()
    
    @classmethod
    def paths(cls, title: str, paths: Dict[str, Any]):
        """Log path information"""
        print(f"\n{cls.COLORS['blue']}  {title}:{cls.COLORS['end']}")
        cls._log(f"  {title}:", "paths")
        for key, value in paths.items():
            line = f"    {key}: {value}"
            print(line)
            cls._log(line, "paths")
    
    @classmethod
    def timing(cls, category: str, start_time: float, message: str = ""):
        elapsed = time.time() - start_time
        if elapsed < 60:
            time_str = f"{elapsed:.1f}s"
        else:
            mins = int(elapsed // 60)
            secs = elapsed % 60
            time_str = f"{mins}m {secs:.1f}s"
        line = f"[{cls.timestamp()}] TIME [{category}] {message} ({time_str})"
        print(f"{cls.COLORS['green']}{line}{cls.COLORS['end']}")
        cls._log(line, "timing")
    
    @classmethod
    def exception(cls, category: str, e: Exception):
        """Log full exception with traceback"""
        lines = []
        lines.append("=" * 70)
        lines.append(f"  EXCEPTION in {category}")
        lines.append("=" * 70)
        lines.append(f"  Error: {type(e).__name__}: {e}")
        lines.append("")
        lines.append("  Traceback:")
        for tb_line in traceback.format_exc().split('\n'):
            lines.append(f"    {tb_line}")
        lines.append("=" * 70)
        
        print(f"\n{cls.COLORS['red']}")
        for line in lines:
            print(line)
            cls._log(line, "error")
        print(f"{cls.COLORS['end']}\n")

log = FukLogger()

# Add fuk/fuk/ root to path so we can import from core/
current_dir = Path(__file__).parent      # fuk/fuk/ui/
fuk_root = current_dir.parent            # fuk/fuk/
sys.path.insert(0, str(fuk_root))
sys.path.insert(0, str(current_dir))

print(f"[STARTUP] Server directory: {current_dir}")
print(f"[STARTUP] FUK root: {fuk_root}")
print(f"[STARTUP] Looking for core/ at: {fuk_root / 'core'}")

# Import from core/ directory
try:
    from core.diffsynth_backend import DiffSynthBackend
    from core.image_generation_manager import ImageGenerationManager
    from core.video_generation_manager import VideoGenerationManager
    from core.format_convert import FormatConverter
    from core.preprocessors import PreprocessorManager, DepthModel, NormalsMethod, SAMModel
    from core.preprocessors.normals import resolve_normals_method
    from core.postprocessors import PostProcessorManager
    print("[STARTUP] Loaded modules from core/")
except ImportError as e:
    print(f"\n{'='*60}")
    print("ERROR: Cannot import FUK modules from core/")
    print(f"{'='*60}")
    print(f"\nLooking in: {fuk_root / 'core'}")
    print(f"\nExpected files:")
    print("  - core/diffsynth_backend.py")
    print("  - core/image_generation_manager.py")
    print("  - core/video_generation_manager.py")
    print("  - core/format_convert.py")
    print("  - core/preprocessors.py")
    print(f"\nImport error: {e}")
    print(f"{'='*60}\n")
    sys.exit(1)

# ============================================================================
# EXR Export Helpers (Latent-Only)
# ============================================================================

def save_layer_generation_metadata(cache_dir: Path, original_gen_dir: Path):
    """
    Save metadata linking cached layers to original generation.
    
    This allows EXR export to find the latents later.
    
    Args:
        cache_dir: /cache/video_layers_004/
        original_gen_dir: /output/2025-02-13/video_001/
    """
    import json
    
    metadata = {
        "original_generation": str(original_gen_dir),
        "latents_dir": str(original_gen_dir / "latents"),
    }
    
    metadata_file = cache_dir / "generation_source.json"
    with open(metadata_file, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    log.info("Cache", f"Saved generation metadata: {metadata_file}")


def get_original_generation_from_cache(cache_dir: Path) -> Optional[Path]:
    """
    Get the original generation directory from cached layers.
    
    Returns:
        Path to original generation directory, or None if not found
    """
    import json
    
    metadata_file = cache_dir / "generation_source.json"
    
    if not metadata_file.exists():
        return None
    
    try:
        with open(metadata_file) as f:
            metadata = json.load(f)
        
        gen_path = Path(metadata.get("original_generation"))
        if gen_path.exists():
            return gen_path
    except Exception as e:
        log.warning("Cache", f"Failed to read generation metadata: {e}")
    
    return None

# ============================================================================
# Configuration
# ============================================================================



# Find first existing path for each
def find_path(paths, name):
    for p in paths:
        if p.exists():
            print(f"[STARTUP] Found {name}: {p}", flush=True)
            return p
    print(f"[STARTUP] {name} not found in:", flush=True)
    for p in paths:
        print(f"  - {p}", flush=True)
    raise FileNotFoundError(f"{name} not found")

try:
    # Verify required config paths exist
    if not CONFIG_DIR.exists():
        raise FileNotFoundError(f"Config directory not found: {CONFIG_DIR}")
    if not (CONFIG_DIR / "models.json").exists():
        raise FileNotFoundError(f"models.json not found in {CONFIG_DIR}")
    if not (CONFIG_DIR / "defaults.json").exists():
        raise FileNotFoundError(f"defaults.json not found in {CONFIG_DIR}")
    if not (VENDOR_DIR / "DiffSynth-Studio").exists():
        raise FileNotFoundError(f"DiffSynth-Studio not found in {VENDOR_DIR}")
    
    print(f"[STARTUP] Config directory: {CONFIG_DIR}", flush=True)
    print(f"[STARTUP] Vendor directory: {VENDOR_DIR}", flush=True)
    
    # Output directory (use first option, create if needed)
    OUTPUT_ROOT = OUTPUTS_DIR
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    print(f"[STARTUP] Output directory: {OUTPUT_ROOT}", flush=True)
    
except FileNotFoundError as e:
    print(f"\nError: {e}", flush=True)
    print("\nRun `fuk setup` to create the config, or point FUK_CONFIG_DIR at an", flush=True)
    print("existing one (it needs models.json and defaults.json).", flush=True)
    sys.exit(1)

# Ensure output subdirs exist
(OUTPUT_ROOT / "image").mkdir(exist_ok=True)
(OUTPUT_ROOT / "video").mkdir(exist_ok=True)
# Uploads removed - files stay in place


# Cache directory for project-aware outputs
CACHE_ROOT = _CACHE_DIR
CACHE_ROOT.mkdir(parents=True, exist_ok=True)

# ============================================================================
# Initialize Generators
# ============================================================================

# Initialize DiffSynth backend (handles both image and video generation)
generation_backend = DiffSynthBackend(config_dir=CONFIG_DIR)
print("[STARTUP] DiffSynth backend initialized (image + video)", flush=True)

# ============================================================================
# Global State
# ============================================================================

# ----------------------------------------------------------------------------
# Quiet the access log for client polling/keepalive requests.
#
# The lora-dataset builder (and progress views) poll job state every few seconds
# and hold open SSE streams to keep thumbnails flowing. Each request would
# otherwise spam the terminal with one uvicorn access line. Suppress the GET
# polls/streams for those paths; meaningful POSTs still log.
# ----------------------------------------------------------------------------
import logging
from contextlib import asynccontextmanager

# GET requests to these paths are client polling / SSE keepalive — noise, not events.
_QUIET_ACCESS_PATHS = ("/api/dataset/", "/api/progress/", "/api/status/", "/api/blender/signal", "/api/training/status")


class _PollAccessLogFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        try:
            msg = record.getMessage()
        except Exception:
            return True
        if '"GET ' in msg and any(p in msg for p in _QUIET_ACCESS_PATHS):
            return False
        return True


@asynccontextmanager
async def _lifespan(app: FastAPI):
    # Startup: runs after uvicorn has configured its loggers, so the filter sticks.
    logging.getLogger("uvicorn.access").addFilter(_PollAccessLogFilter())
    # The PhotoCraft panel starts generations from its own threads (hotkeys
    # pressed in PhotoCraft), which need this loop to run them on.
    global _MAIN_LOOP
    _MAIN_LOOP = asyncio.get_running_loop()
    import photocraft_session
    photocraft_session.start_watcher()
    yield
    photocraft_session.stop_watcher()


app = FastAPI(title="FUK Generation API", version="1.0.0", lifespan=_lifespan)


# Initialize project system
from project_endpoints import initialize_project_system
initialize_project_system(CACHE_ROOT)

setup_project_routes(app)

# CORS for development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# While LoRA training holds the GPU (gpu_lease.py), refuse requests that would
# load models onto it: either side would run out of memory, usually the
# training run, hours in.
import gpu_lease
import job_slots
from task_runner import run_tracked
from fastapi.responses import JSONResponse
import gpu_neighbours


@app.middleware("http")
async def _gpu_lease_guard(request, call_next):
    if gpu_lease.blocks(request.method, request.url.path):
        return JSONResponse(status_code=409, content={
            "detail": "LoRA training is using the GPU. Stop it in Utilities → LoRA Training, "
                      "or wait for it to finish."})
    path = request.url.path
    # Generations and tasks see to it themselves (@gpu_neighbours.local_gpu_job):
    # only they know whether they run here or on the pod.
    if gpu_lease.uses_gpu(request.method, path) and not path.startswith(("/api/generate/", "/api/task/")):
        async with gpu_neighbours.using_gpu():
            return await call_next(request)
    return await call_next(request)


@app.exception_handler(job_slots.SlotBusy)
async def _slot_busy(_request, exc):
    return JSONResponse(status_code=409, content={"detail": str(exc)})


# Serve outputs directory as static files
app.mount("/outputs", StaticFiles(directory=str(OUTPUT_ROOT)), name="outputs")

# Uploads removed - files stay in place

# Serve project cache directory
app.mount("/project-cache", StaticFiles(directory=str(CACHE_ROOT)), name="project-cache")

# Active generations tracking
active_generations: Dict[str, Dict[str, Any]] = {}

# Hook up the log capture reference
_active_generations_ref = active_generations

# Load defaults (base + split config fragments; mirrors backend _load_defaults)
with open(CONFIG_DIR / "defaults.json") as f:
    DEFAULTS = json.load(f)
for _fragment in ("defaults_loras.json", "defaults_vram.json", "defaults_spec_tool.json", "defaults_dataset.json", "defaults_training.json"):
    _fragment_path = CONFIG_DIR / _fragment
    if _fragment_path.exists():
        with open(_fragment_path) as f:
            DEFAULTS.update(json.load(f))



image_manager = ImageGenerationManager(OUTPUT_ROOT / "image")
video_manager = VideoGenerationManager(OUTPUT_ROOT / "video")
preprocessor_manager = PreprocessorManager(
output_dir=OUTPUT_ROOT / "preprocessed",
config_dir=CONFIG_DIR
)
postprocessor_manager = PostProcessorManager(OUTPUT_ROOT / "postprocessed")

# ============================================================================
# Path Resolution Helper
# ============================================================================

def resolve_input_path(path_str: str) -> Optional[Path]:
    """
    Convert URL paths or relative paths to absolute filesystem paths.
    
    Handles:
    - Already absolute paths -> return as-is
    - URL paths: api/project/files/... -> extract absolute path for external files
    - URL paths: api/project/cache/... -> project cache / relative
    - URL paths: project-cache/... -> project cache / relative (legacy)
    - Other relative paths -> project cache or OUTPUT_ROOT
    
    Falls back to checking BOTH project cache and default cache when files
    aren't found at the expected location.
    """
    if not path_str:
        return None
    
    # Get current cache root from project system
    cache_root = get_cache_root()
    default_cache = get_default_cache_root() or CACHE_ROOT
    
    print(f"[PATH] ========================================", flush=True)
    print(f"[PATH] Resolving: {path_str}", flush=True)
    print(f"[PATH] Project cache: {cache_root}", flush=True)
    print(f"[PATH] Default cache: {default_cache}", flush=True)
    
    if cache_root is None:
        print(f"[PATH] WARNING: No project cache set! Is a project loaded?", flush=True)
    
    p = Path(path_str)
    
    # Already absolute path
    if p.is_absolute():
        print(f"[PATH] -> Absolute: {p}", flush=True)
        return p
    
    # URL path for external files: api/files/... -> extract absolute path (legacy format)
    if path_str.startswith('api/files/'):
        # Strip the api/files prefix to get absolute path
        absolute_path = '/' + path_str.replace('api/files/', '', 1)
        resolved = Path(absolute_path)
        print(f"[PATH] -> From api/files URL (legacy): {resolved}", flush=True)
        return resolved
    
    # URL path for external files: api/project/files/... -> extract absolute path (new format)
    if path_str.startswith('api/project/files/'):
        # Strip the api/project/files prefix to get absolute path
        absolute_path = '/' + path_str.replace('api/project/files/', '', 1)
        resolved = Path(absolute_path)
        print(f"[PATH] -> From api/project/files URL: {resolved}", flush=True)
        return resolved
    
    # URL path from dynamic cache endpoint: api/project/cache/...
    if path_str.startswith('api/project/cache/'):
        relative = path_str.replace('api/project/cache/', '', 1)
        print(f"[PATH] Relative from URL: {relative}", flush=True)
        
        # Try project cache first if set
        if cache_root:
            resolved = cache_root / relative
            print(f"[PATH] Project cache path: {resolved}", flush=True)
            if resolved.exists():
                print(f"[PATH] File exists in project cache", flush=True)
                return resolved
            else:
                print(f"[PATH]  File NOT found in project cache, checking default...", flush=True)
        
        # Fall back to default cache
        if default_cache:
            default_resolved = default_cache / relative
            print(f"[PATH] Default cache path: {default_resolved}", flush=True)
            if default_resolved.exists():
                print(f"[PATH] File found in default cache (fallback)", flush=True)
                return default_resolved
        
        # If still not found, return project cache path (for creation) or default
        if cache_root:
            print(f"[PATH] File not found anywhere, using project cache: {resolved}", flush=True)
            return resolved
        
        resolved = default_cache / relative
        print(f"[PATH] Using default cache (no project): {resolved}", flush=True)
        return resolved
    
    # Legacy URL path: project-cache/...
    if path_str.startswith('project-cache/'):
        relative = path_str.replace('project-cache/', '', 1)
        
        # Try project cache first
        if cache_root:
            resolved = cache_root / relative
            if resolved.exists():
                print(f"[PATH] -> Found in project cache (legacy URL): {resolved}", flush=True)
                return resolved
        
        # Fall back to default
        if default_cache:
            default_resolved = default_cache / relative
            if default_resolved.exists():
                print(f"[PATH] -> Found in default cache (legacy URL fallback): {default_resolved}", flush=True)
                return default_resolved
        
        # Return project cache path for creation, or default
        if cache_root:
            print(f"[PATH] -> From project cache (legacy URL): {resolved}", flush=True)
            return resolved
        
        resolved = default_cache / relative
        print(f"[PATH] -> From default cache (legacy URL): {resolved}", flush=True)
        return resolved
    

    # Other relative path - try various locations
    resolved = OUTPUT_ROOT / path_str
    if resolved.exists():
        print(f"[PATH] -> From OUTPUT_ROOT: {resolved}", flush=True)
        return resolved
    
    if cache_root:
        cache_resolved = cache_root / path_str
        if cache_resolved.exists():
            print(f"[PATH] -> From project cache: {cache_resolved}", flush=True)
            return cache_resolved
    
    if default_cache:
        default_cache_resolved = default_cache / path_str
        if default_cache_resolved.exists():
            print(f"[PATH] -> From default cache: {default_cache_resolved}", flush=True)
            return default_cache_resolved
    
    print(f"[PATH] -> Default (OUTPUT_ROOT): {resolved}", flush=True)
    return resolved


# ============================================================================
# Request/Response Models
# ============================================================================


class ImageGenerationRequest(BaseModel):
    prompt: str
    model: str = "qwen_image"
    negative_prompt: Optional[str] = None
    width: int = 1024
    height: int = 1024
    steps: int = 20
    guidance_scale: float = 2.1
    seed: Optional[int] = None
    lora: Optional[str] = None
    lora_multiplier: float = 1.0
    loras: Optional[List[Dict[str, Any]]] = None
    control_image_path: Optional[str] = None  # For backward compatibility (single image)
    control_image_paths: Optional[List[str]] = None  # For multiple images
    output_format: str = "png"  # png, exr, both
    vram_preset: Optional[str] = None  # none, low, high (legacy: medium, quant_nf4)
    precision: Optional[str] = None  # bf16, fp8_weights, fp8_compute, fp8, nf4 (null = family default)
    denoising_strength: Optional[float] = None  # Edit strength when control images present
    exponential_shift_mu: Optional[float] = None  # Sampling timestep control (null = auto)
    embedded_guidance: Optional[float] = None  # FLUX.2 embedded guidance (null = use guidance_scale)
    eligen_source: Optional[str] = None  # Path to EliGen masks (directory, .psd, or .ora)
    eligen_alpha: Optional[float] = None  # Model LoRA strength (EliGen or control union)
    # ControlNet hint strength, for models that list `controlnet`. None = the
    # family default in defaults.json.
    control_scale: Optional[float] = None
    # In-context control over its pixel budget runs two-stage: control at the
    # LoRA's trained size, then a refine at full size. True takes the control
    # LoRA off the DiT for that refine (structure is in the pixels by then);
    # False keeps it on. None = the model's default (on).
    control_refine_drop_lora: Optional[bool] = None
    # How much of the trajectory the refine re-runs (its denoising strength).
    # Higher hands more of the image to the refine's model and LoRAs and less
    # to stage 1's control. None = the model's default (0.4).
    control_refine_denoise: Optional[float] = None
    # Hold the user's LoRAs out of stage 1 and apply them in the refine only,
    # for LoRAs not trained with control. None = the model's default (off).
    control_defer_loras: Optional[bool] = None
    # Inpainting, for models that list `inpaint`. The image is the picture being
    # repainted (it also sets the output size); the mask is white where the
    # model should repaint and black where the picture is kept.
    inpaint_image_path: Optional[str] = None
    inpaint_mask_path: Optional[str] = None
    inpaint_feather: Optional[int] = None  # px of soft edge on the mask
    inpaint_preserve: bool = True  # paste the original pixels back outside the mask
    live_preview: bool = False  # Decode a few mid-denoise previews (Blender live view)
    # Which wording of a LoRA's inject text `#markers` expand to: close, medium
    # or wide, or a shot size the Blender addon measured. None = the default text.
    framing: Optional[str] = None
    shot_file: Optional[str] = None     # see VideoGenerationRequest
    # [LAYER STACK DISABLED]
    # stack_id: Optional[str] = None       # e.g. "img_edit_001"
    # layer_name: Optional[str] = None     # Human label for the new layer
    
class ExtraFrame(BaseModel):
    """A conditioning image pinned to one frame of the output clip."""
    path: str
    frame: int

class VideoGenerationRequest(BaseModel):
    prompt: str
    task: str = "i2v-14B"
    negative_prompt: Optional[str] = None
    width: int = 832
    height: int = 480
    video_length: int = 81
    steps: int = 20
    guidance_scale: float = 5.0
    seed: Optional[int] = None
    image_path: Optional[str] = None
    end_image_path: Optional[str] = None
    # LTX-2 and MiniMax FL2VA / Control frame placement. end_image_frame moves
    # the end image off the last frame (None = last); extra_frames adds more
    # images, each pinned to its own frame index. Other families ignore both.
    end_image_frame: Optional[int] = None
    extra_frames: Optional[List[ExtraFrame]] = None
    # MiniMax-H3 Ref2VA: a picture of the subject or look. image_path and
    # end_image_path are the first and last frame there, as on every model.
    reference_image_path: Optional[str] = None
    control_path: Optional[str] = None
    # Outpainting (Wan VACE). control_path is then the clip being extended and
    # width/height the new canvas; the source is contain-fitted into it, shrunk
    # by outpaint_scale and positioned by the align values (0 = left/top,
    # 0.5 = centred, 1 = right/bottom). None = the runner's defaults.
    outpaint: bool = False
    outpaint_scale: Optional[float] = None
    outpaint_align_x: Optional[float] = None
    outpaint_align_y: Optional[float] = None
    outpaint_feather: Optional[int] = None  # px blended inside the source edge
    # LTX-2.5 shot extension. control_path is then the clip being extended; the
    # runner adds extend_seconds after its end or before its start, using
    # extend_context_seconds of it as context (ltx_extend.py). The frame count
    # and rate come from the clip, so video_length is ignored.
    extend: bool = False
    extend_seconds: Optional[float] = None
    extend_direction: Literal["after", "before"] = "after"
    extend_context_seconds: Optional[float] = None
    # Video inpainting (LTX-2.5 with the In/Outpainting IC-LoRA, or Wan VACE).
    # control_path is then the clip being repainted, at its own size, rate and
    # length; width/height/video_length are ignored. The mask is a box
    # (inpaint_rect: x0, y0, x1, y1 as 0-1 fractions of the frame) and/or a
    # mask image or video (white = repaint). See fuk/core/video_inpaint.py.
    inpaint: bool = False
    inpaint_rect: Optional[List[float]] = None
    inpaint_mask_path: Optional[str] = None
    inpaint_dilate: Optional[int] = None      # px the mask grows (source px)
    inpaint_blend: Optional[int] = None       # px of soft blend past it
    inpaint_crop: bool = True                 # send only the area round the mask
    inpaint_context: Optional[int] = None     # px of scene kept round the mask
    inpaint_start_seconds: Optional[float] = None
    inpaint_seconds: Optional[float] = None   # None = to the end of the clip
    inpaint_window_frames: Optional[int] = None
    inpaint_overlap: Optional[int] = None
    inpaint_codec: Literal["h264", "prores"] = "h264"
    inpaint_upscale: bool = True              # scale a small crop up to the model's full size
    # Wan Animate inputs (frame folders or video files). The model applies the
    # pose only when it also has the face clip. control_path still reaches the
    # pose slot through the model's parameter_map; an explicit
    # animate_pose_video wins. These were posted by the video tab but had no
    # field here, so pydantic dropped them and Animate never saw them.
    animate_pose_video: Optional[str] = None
    animate_face_video: Optional[str] = None
    animate_inpaint_video: Optional[str] = None
    animate_mask_video: Optional[str] = None
    lora: Optional[str] = None
    lora_multiplier: float = 1.0
    loras: Optional[List[Dict[str, Any]]] = None  # Multi-LoRA stack (LTX-2 camera moves, IC-LoRAs)
    export_exr: bool = False
    vram_preset: Optional[str] = None  # none, low, high (legacy: medium, quant_nf4)
    precision: Optional[str] = None  # bf16, fp8_weights, fp8_compute, fp8, nf4 (null = family default)
    # Generic noise-schedule shift. Wan spells it sigma_shift, MiniMax-H3 spells
    # it flow_shift; the runners alias it. LTX-2 has no shift knob at all — its
    # schedule is derived from sequence length — so the UI hides the control.
    sigma_shift: Optional[float] = None
    audio_flow_shift: Optional[float] = None  # MiniMax-H3 audio branch shift (default 3.0)
    # MiniMax-H3 Fun ControlNet-Union strength. None = the family default (1.0);
    # no UI control yet, API-only, the same footing as TeaCache below.
    control_scale: Optional[float] = None
    # LTX-2 two-stage sampling: denoise at half linear size, upscale the latent,
    # then refine at full size for a fixed 3 steps at CFG 1.0. None = the model
    # entry's own default (one-stage). A quality *character* change as much as a
    # speed one — the refine pass runs through the distilled LoRA — so it is a
    # per-generation choice, not a default, and the mode that ran is recorded in
    # the generation metadata.
    use_two_stage_pipeline: Optional[bool] = None
    switch_dit_boundary: Optional[float] = None  # Dual-DiT high→low noise switch point (default 0.875)
    denoising_strength: Optional[float] = None  # Edit strength when input image/video present
    sliding_window_size: Optional[int] = None  # Sliding window size for tiled inference
    sliding_window_stride: Optional[int] = None  # Sliding window stride for tiled inference
    # TeaCache — opt-in step skipping. None = off (the default); no UI control
    # yet, API-only until thresholds are validated on production shots.
    tea_cache_l1_thresh: Optional[float] = None
    tea_cache_model_id: Optional[str] = None  # Override the auto-picked coefficient set
    # Which wording of a LoRA's inject text `#markers` expand to: close, medium
    # or wide, or a shot size the Blender addon measured. None = the default text.
    framing: Optional[str] = None
    # Run this job on the connected RunPod pod instead of this machine
    # (pod_bridge). The rest of the request is sent there unchanged.
    remote: bool = False
    # The shot file this run belongs to. A batch goes on after the user opens
    # another shot, and its later items must still land in the first one.
    # None = the open shot.
    shot_file: Optional[str] = None

class GenerationResponse(BaseModel):
    generation_id: str
    status: str
    message: str
    
class UpscaleRequest(BaseModel):
    source_path: str
    scale: int = 4
    model: str = "realesrgan"
    denoise: float = 0.5

class InterpolateRequest(BaseModel):
    source_path: str
    source_fps: int = 16
    target_fps: int = 24
    model: str = "rife"
    # "mp4", "sequence" or "both". A sequence skips the H.264 generation, which
    # matters for anything continuing down the pipeline rather than being viewed.
    output_mode: str = "mp4"
    # 8 or 16, for the PNG sequence only.
    bit_depth: int = 8

class GenerationStatus(BaseModel):
    generation_id: str
    status: str  # queued, running, complete, failed
    progress: float  # 0.0 to 1.0
    phase: str
    outputs: Dict[str, str]
    error: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None
    # A /api/task/start task's answer once complete (output paths and all),
    # so another app can poll this instead of reading the progress stream.
    result: Optional[Dict[str, Any]] = None

# ============================================================================
# Progress Tracking
# ============================================================================

class ProgressCallback:
    """Callback for tracking generation progress"""
    
    def __init__(self, generation_id: str):
        self.generation_id = generation_id
        self.total_steps = 0
        
    def __call__(self, phase: str, current: int, total: int):
        """Update progress"""
        if total > 0:
            phase_progress = current / total
        else:
            phase_progress = 0.0
        
        # Store in active generations
        if self.generation_id in active_generations:
            active_generations[self.generation_id].update({
                "phase": phase,
                "progress": phase_progress,
                "current_step": current,
                "total_steps": total,
                "updated_at": datetime.now().isoformat()
            })

# ============================================================================
# VRAM Management
# ============================================================================

def _offload_cached_pipelines():
    """Push every cached pipeline's VRAM-managed weights back to CPU.

    The safety net behind PipelineRunner.release_pipeline_vram(): under the
    offload presets DiffSynth promotes layers to the GPU as it denoises and only
    demotes them at the end of pipe.__call__, so anything that raises past that
    point strands them there for the life of the cached pipeline. The runners
    handle their own aborts; this catches failures raised outside a runner
    (input prep, the EXR/metadata tail, a cancel between stages of a chained
    call), where nothing else would.

    empty_cache() cannot substitute for this — the stranded weights are live
    parameters, not allocator cache. Never raises: it runs on failing paths.

    Skipped while a generation is still running: offload() reassigns parameter
    data in place, which is not safe to do underneath a live forward pass. The
    abort paths flip status to cancelled/failed before calling clear_vram(), so
    the case this exists for is never the one skipped.
    """
    if any(gen.get("status") == "running" and gen.get("slot") != "pod"
           for gen in active_generations.values()):
        return
    for cache_key, pipe in list(generation_backend.pipelines.items()):
        try:
            if getattr(pipe, "vram_management_enabled", False):
                pipe.load_models_to_device([])
        except Exception as e:
            print(f"Could not offload cached pipeline {cache_key}: {e}")


def clear_vram(full: bool = False):
    """Release generation memory.

    light (default): gc.collect + stats only — leaves the CUDA allocator
    cache intact so the next same-model generation reuses pooled memory
    instead of re-paying cudaMalloc (expandable_segments is enabled, so
    reserved memory stays reusable and fragmentation is contained).
    full: also demote every cached pipeline's weights back to CPU, then
    empty_cache + synchronize — for failures, cancellations and pipeline
    evictions, where actually returning memory to the driver matters. Called
    from an `except` or `finally` block, it first drops the failed job's
    tensors, which the exception would otherwise keep alive until later.
    """
    try:
        import torch
        import gc

        _t0 = time.perf_counter()
        if full:
            accel.release_failed_frames()
            _offload_cached_pipelines()
        # GC first — release Python objects that hold GPU tensor refs
        gc.collect()

        if accel.is_accelerated():
            if full:
                accel.empty_cache()
                accel.synchronize()

            # Get VRAM stats
            allocated = accel.memory_allocated() / (1024**3)  # GB
            reserved = accel.memory_reserved() / (1024**3)    # GB

            mode = "full" if full else "light"
            print(f"VRAM - Allocated: {allocated:.2f}GB, Reserved: {reserved:.2f}GB")
            print(f"[timing] VRAM clear ({mode}): {time.perf_counter() - _t0:.2f}s")
        else:
            print(f"CUDA not available, skipping VRAM clear")

        _prune_stale_generations()

    except Exception as e:
        print(f"VRAM clear failed: {e}")
        
def _prune_stale_generations(max_age_minutes: int = 30):
    """Remove completed/failed generation entries older than max_age."""
    from datetime import datetime, timedelta
    cutoff = datetime.now() - timedelta(minutes=max_age_minutes)
    stale = []
    for gid, gen in active_generations.items():
        if gen.get("status") not in ("complete", "failed"):
            continue
        completed = gen.get("completed_at") or gen.get("failed_at")
        if not completed:
            continue
        try:
            ts = datetime.fromisoformat(completed)
            if ts < cutoff:
                stale.append(gid)
        except (ValueError, TypeError):
            pass
    for gid in stale:
        del active_generations[gid]
    if stale:
        print(f"Pruned {len(stale)} stale generation(s) from tracking")

# ============================================================================
# System Management Endpoints
# ============================================================================

@app.get("/api/system/perf")
async def system_perf():
    """Rolling timing benchmarks (pipeline loads, per-step denoise speed).

    Backed by perf_monitor's history of the [timing] measurements; each metric
    reports its recent median so slowdowns are visible at a glance
    (last_vs_median > 1.5 is the same threshold that triggers log warnings).
    """
    from perf_monitor import summary as perf_summary
    return {"metrics": perf_summary()}


def _evict_all_models() -> dict:
    """Evict all loaded pipelines and preprocessor caches from VRAM."""
    import gc

    pipeline_count = len(generation_backend.pipelines)
    generation_backend.pipelines.clear()
    generation_backend._active_user_loras.clear()
    generation_backend._model_lora_config.clear()
    generation_backend._model_lora_alpha.clear()

    preprocessor_manager.clear_caches(None)

    gc.collect()
    if accel.is_accelerated():
        accel.empty_cache()
        accel.synchronize()
        allocated = accel.memory_allocated() / (1024**3)
        reserved  = accel.memory_reserved()  / (1024**3)
        total     = accel.total_memory() / (1024**3)
    else:
        allocated = reserved = total = 0.0

    print(f"[SYSTEM] Evicted {pipeline_count} pipeline(s). VRAM reserved: {reserved:.2f}GB / {total:.2f}GB")
    return {
        "success": True,
        "pipelines_evicted": pipeline_count,
        "vram": {
            "allocated_gb": round(allocated, 2),
            "reserved_gb":  round(reserved,  2),
            "total_gb":     round(total,      2),
            "free_gb":      round(total - reserved, 2),
        },
    }


# SeedVR2 and the SDR -> HDR pass run in a subprocess that needs the GPU to itself.
seedvr2_backend.set_evictor(_evict_all_models)


@app.post("/api/system/evict")
async def evict_all_models():
    """Evict all loaded pipelines and preprocessor caches from VRAM."""
    return _evict_all_models()


# Exit code asking `fuk run` / `fuk dev` to start a fresh server (fuk/cli/run.py).
RESTART_EXIT_CODE = 75


@app.post("/api/system/restart")
async def restart_server():
    """Restart the server process.

    Under `fuk run` / `fuk dev` (FUK_PARENT_PID set) the server exits with
    RESTART_EXIT_CODE and the CLI starts a new one on the same port. os.execv
    only replaces the process in place on Linux: on Windows it starts a new
    process and exits the old one, so `fuk run` saw its server exit and shut
    down, the new server's watchdog then found no parent, and the UI waited
    for a server that never came back. A server started by hand (python
    fuk_web_server.py) still restarts itself with execv.
    """
    import asyncio

    async def _do_restart():
        await asyncio.sleep(0.3)
        print("[SYSTEM] Restarting server...", flush=True)
        if os.environ.get("FUK_PARENT_PID"):
            os._exit(RESTART_EXIT_CODE)
        os.execv(sys.executable, [sys.executable] + sys.argv)

    asyncio.create_task(_do_restart())
    return {"success": True, "message": "Server restarting"}


# ============================================================================
# Image Generation
# ============================================================================

def _gen_active_lora_list(request) -> List[str]:
    """Collect LoRA identifiers from a generation request for marker resolution.

    The resolver uses these to filter LoRA-token expansions to the active set
    and to flag missing triggers. Accepts both legacy single `lora` and the
    multi-LoRA `loras` list (image only).
    """
    out: List[str] = []
    single = getattr(request, "lora", None)
    if single:
        out.append(single)
    multi = getattr(request, "loras", None) or []
    for entry in multi:
        name = (entry or {}).get("name") if isinstance(entry, dict) else None
        if name:
            out.append(name)
    return out


def _resolve_request_prompt(request, mode: str) -> tuple[str, str, dict]:
    """Resolve `request.prompt` against the live vocabulary + the storyboard
    mood for `mode` ("image" | "video").

    Returns (resolved_prompt, source_prompt, provenance_dict). The provenance
    is what we hand to save_generation_metadata so the generation history
    captures both the author's draft and what the model actually saw.
    """
    source = request.prompt or ""
    res = resolve_prompt_for_generation(
        text=source,
        config_dir=CONFIG_DIR,
        model=getattr(request, "model", None) or getattr(request, "task", None),
        active_loras=_gen_active_lora_list(request),
        apply_mood=True,
        framing=getattr(request, "framing", None),
        mode=mode,
    )
    return res["resolved"], source, {
        "expanded_markers": res["expanded_markers"],
        "unknown_markers": res["unknown_markers"],
        "mood_applied": res["mood_applied"],
        "framing": res["framing"],
        "variants_used": res["variants_used"],
        "slot_warnings": [w["code"] for w in res.get("slot_warnings") or []],
    }


@gpu_neighbours.local_gpu_job
async def run_image_generation(generation_id: str, request: ImageGenerationRequest):
    """Background task for image generation"""

    # Start log capture for this generation
    set_current_generation(generation_id)
    capture = _OutputCapture()
    capture.start()

    try:
        log.header("IMAGE GENERATION")
        log.info("ImageGen", f"Generation ID: {generation_id}")

        # Resolve `#markers` + append storyboard image mood. The resolved string
        # is what the model sees; the raw draft is preserved in metadata so the
        # author can audit what each marker stood for at generation time.
        prompt, prompt_source, prompt_provenance = _resolve_request_prompt(request, "image")
        if prompt_provenance["expanded_markers"] or prompt_provenance["mood_applied"]:
            log.info("ImageGen", f"Resolved markers: {prompt_provenance['expanded_markers']}; mood: {bool(prompt_provenance['mood_applied'])}")
        if prompt_provenance["variants_used"]:
            log.info("ImageGen", f"Framing variants: {prompt_provenance['variants_used']}")
        if prompt_provenance["slot_warnings"]:
            log.warning("ImageGen", f"Prompt slots: {', '.join(prompt_provenance['slot_warnings'])}")

        log.params("Parameters", {
            "prompt": prompt[:60] + "..." if len(prompt) > 60 else prompt,
            "model": request.model,
            "size": f"{request.width}x{request.height}",
            "steps": request.steps,
            "guidance": request.guidance_scale,
            "seed": request.seed,
            "lora": f"{request.lora} ({request.lora_multiplier}x)" if request.lora else "None",
            "vram_preset": request.vram_preset or "default",
            "precision": generation_backend.resolve_precision(request.precision, "image"),
        })
        
        # Update status
        active_generations[generation_id]["status"] = "running"
        active_generations[generation_id]["phase"] = "initialization"
        active_generations[generation_id]["total_steps"] = request.steps
        active_generations[generation_id]["current_step"] = 0
        active_generations[generation_id]["track_tqdm"] = True
        
        # Create generation directory
        # [LAYER STACK DISABLED] stack_id routing removed — always use img_gen
        # if request.stack_id:
        #     stack_dir = get_project_cache_dir() / request.stack_id
        #     gen_dir = stack_dir / f"layer_{str(uuid.uuid4())[:8]}"
        #     gen_dir.mkdir(parents=True, exist_ok=True)
        gen_dir = get_generation_output_dir("img_gen")
        paths = build_output_paths(gen_dir)
        log.info("ImageGen", f"Output directory: {gen_dir}")
        
        active_generations[generation_id]["gen_dir"] = str(gen_dir)
        active_generations[generation_id]["phase"] = "generating"
        
        # Handle control images for edit mode (supports multiple)
        control_images = []
        if request.control_image_paths:
            for img_path in request.control_image_paths:
                resolved = resolve_input_path(img_path)
                if resolved and resolved.exists():
                    control_images.append(resolved)
            if control_images:
                log.info("ImageGen", f"Control images ({len(control_images)}): {[str(p) for p in control_images]}")
        elif request.control_image_path:
            # Backward compatibility for single image
            resolved = resolve_input_path(request.control_image_path)
            if resolved and resolved.exists():
                control_images.append(resolved)
                log.info("ImageGen", f"Control image: {resolved}")

        # [LAYER STACK DISABLED] auto base_preview control injection removed
        # if request.stack_id and not control_images:
        #     base_preview = get_project_cache_dir() / request.stack_id / "base_preview.png"
        #     if base_preview.exists():
        #         control_images.append(base_preview)

        # Copy control inputs into the entry so it's self-contained (mirrors the
        # video flow). Without this the history entry only references the original
        # source path, which dangles once a temp upload is cleaned up or moved.
        # The copied cache URLs are stored in metadata so a history drop can
        # repopulate the control slots from stable, in-project files.
        control_image_urls = []
        if control_images:
            import shutil
            control_dir = gen_dir / "control"
            control_dir.mkdir(exist_ok=True)
            for idx, ctrl in enumerate(control_images):
                try:
                    dest = control_dir / f"control_{idx}{ctrl.suffix or '.png'}"
                    shutil.copy(ctrl, dest)
                    control_image_urls.append(get_project_relative_url(dest))
                except Exception as _e:
                    log.warning("ImageGen", f"Failed to copy control image {ctrl}: {_e}")

        # Handle EliGen mask source (directory or .psd/.ora file)
        eligen_source_abs = None
        if request.eligen_source:
            eligen_path = Path(request.eligen_source)
            if eligen_path.is_absolute() and (eligen_path.exists()):
                eligen_source_abs = eligen_path
            else:
                resolved = resolve_input_path(request.eligen_source)
                if resolved and resolved.exists():
                    eligen_source_abs = resolved
            if eligen_source_abs:
                log.info("ImageGen", f"EliGen source: {eligen_source_abs}")

        # Handle inpaint inputs. Only models that list `inpaint` get them — the
        # other runners would read a stray input_image as something else.
        inpaint_image = inpaint_mask = None
        inpaint_image_url = inpaint_mask_url = None
        if request.inpaint_image_path:
            _entry = generation_backend.get_model_entry(
                generation_backend.resolve_model_type(request.model))
            if "inpaint" not in _entry.get("supports", []):
                log.warning("ImageGen", f"{request.model} does not inpaint — ignoring inpaint image and mask")
            else:
                resolved = resolve_input_path(request.inpaint_image_path)
                if resolved and resolved.exists():
                    inpaint_image = resolved
                else:
                    log.warning("ImageGen", f"Inpaint image not found: {request.inpaint_image_path}")
                if inpaint_image and request.inpaint_mask_path:
                    resolved = resolve_input_path(request.inpaint_mask_path)
                    if resolved and resolved.exists():
                        inpaint_mask = resolved
                    else:
                        log.warning("ImageGen", f"Inpaint mask not found: {request.inpaint_mask_path}")
        if inpaint_image:
            log.info("ImageGen", f"Inpaint image: {inpaint_image}, mask: {inpaint_mask}")
            # Same reason as the control copies above: keep the entry self-contained.
            import shutil
            control_dir = gen_dir / "control"
            control_dir.mkdir(exist_ok=True)
            try:
                dest = control_dir / f"inpaint_image{inpaint_image.suffix or '.png'}"
                shutil.copy(inpaint_image, dest)
                inpaint_image_url = get_project_relative_url(dest)
                if inpaint_mask:
                    dest = control_dir / f"inpaint_mask{inpaint_mask.suffix or '.png'}"
                    shutil.copy(inpaint_mask, dest)
                    inpaint_mask_url = get_project_relative_url(dest)
            except Exception as _e:
                log.warning("ImageGen", f"Failed to copy inpaint inputs: {_e}")
        
        # --- Resolution inheritance from input images ---
        # When any input image is present, force generation to match its
        # dimensions. Eliminates mismatches between UI settings and source
        # image size that cause ghosting, cropping, and tensor shape errors.
        # Priority: base_preview (layer edits) → inpaint image → first control image
        _resolution_source = inpaint_image
        # [LAYER STACK DISABLED] stack base_preview priority removed
        # if request.stack_id:
        #     _bp = get_project_cache_dir() / request.stack_id / "base_preview.png"
        #     if _bp.exists(): _resolution_source = _bp
        if _resolution_source is None and control_images:
            _resolution_source = control_images[0]

        # Eligen .ora/.psd as resolution source when no control image is present
        if _resolution_source is None and eligen_source_abs and eligen_source_abs.is_file():
            _ext = eligen_source_abs.suffix.lower()
            if _ext == ".ora":
                # ORA is a ZIP — PIL can't open it; read canvas dims from XML manifest
                import zipfile as _zipfile
                import xml.etree.ElementTree as _ET
                try:
                    with _zipfile.ZipFile(eligen_source_abs, "r") as _zf:
                        _root = _ET.fromstring(_zf.read("stack.xml"))
                    _ora_w = int(_root.get("w", 0))
                    _ora_h = int(_root.get("h", 0))
                    if _ora_w > 0 and _ora_h > 0:
                        _ora_w = ((_ora_w + 15) // 16) * 16
                        _ora_h = ((_ora_h + 15) // 16) * 16
                        if _ora_w != request.width or _ora_h != request.height:
                            log.info("ImageGen",
                                     f"Resolution override: {request.width}x{request.height} → "
                                     f"{_ora_w}x{_ora_h} (from {eligen_source_abs.name})")
                        request.width = _ora_w
                        request.height = _ora_h
                except Exception as _e:
                    log.info("ImageGen", f"Could not read ORA canvas dimensions: {_e}")
            else:
                # PSD and other image files — let PIL handle them below
                _resolution_source = eligen_source_abs

        # Eligen mask folder: every mask is canvas-sized, so the first one gives
        # the size (the same files the loader reads — it skips . and _ names)
        if _resolution_source is None and eligen_source_abs and eligen_source_abs.is_dir():
            _masks = sorted(
                f for f in eligen_source_abs.iterdir()
                if f.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
                and not f.name.startswith((".", "_"))
            )
            if _masks:
                _resolution_source = _masks[0]

        if _resolution_source:
            from PIL import Image as _PILImage
            try:
                with _PILImage.open(str(_resolution_source)) as _src:
                    _src_w, _src_h = _src.size
                _src_w = ((_src_w + 15) // 16) * 16
                _src_h = ((_src_h + 15) // 16) * 16
                if _src_w > 0 and _src_h > 0:
                    if _src_w != request.width or _src_h != request.height:
                        log.info("ImageGen",
                                 f"Resolution override: {request.width}x{request.height} → "
                                 f"{_src_w}x{_src_h} (from {_resolution_source.name})")
                    request.width = _src_w
                    request.height = _src_h
            except Exception as _e:
                log.info("ImageGen", f"Could not read source image dimensions: {_e}")

        log.info("ImageGen", "Starting generation...")

        # Live diffusion preview: decode a few mid-denoise frames to preview.png and
        # surface the URL in outputs so clients (Blender) can show the image forming.
        preview_cb = None
        if getattr(request, "live_preview", False):
            _preview_path = gen_dir / "preview.png"
            def preview_cb(step, total, pil):
                try:
                    pil.save(_preview_path)
                    gen = active_generations.get(generation_id)
                    if gen is not None:
                        outs = gen.setdefault("outputs", {})
                        outs["preview"] = f"{get_project_relative_url(_preview_path)}?step={step}"
                        gen["phase"] = f"diffusing {step}/{total}"
                        gen["progress"] = (step / total) if total else 0.0
                        gen["updated_at"] = datetime.now().isoformat()
                except Exception as _e:
                    log.warning("ImageGen", f"Preview save failed: {_e}")

        # Cancellation: polled each diffusion step; /api/cancel sets status=cancelled.
        def cancel_check():
            gen = active_generations.get(generation_id)
            return bool(gen) and gen.get("status") == "cancelled"

        # Generate using DiffSynth backend
        result = await asyncio.to_thread(
            generation_backend.run,
            "image",
            prompt=prompt,
            preview_callback=preview_cb,
            cancel_check=cancel_check,
            output_path=paths["generated_png"],
            model=request.model,
            width=request.width,
            height=request.height,
            seed=request.seed,
            steps=request.steps,
            guidance_scale=request.guidance_scale,
            negative_prompt=request.negative_prompt,
            lora=request.lora,
            lora_multiplier=request.lora_multiplier,
            loras=request.loras,
            control_image=control_images if control_images else None,
            vram_preset=request.vram_preset,
            precision=request.precision,
            denoising_strength=request.denoising_strength,
            exponential_shift_mu=request.exponential_shift_mu,
            embedded_guidance=request.embedded_guidance,
            eligen_source=eligen_source_abs,
            eligen_alpha=request.eligen_alpha,
            control_scale=request.control_scale,
            control_refine_drop_lora=request.control_refine_drop_lora,
            control_refine_denoise=request.control_refine_denoise,
            control_defer_loras=request.control_defer_loras,
            input_image=inpaint_image,
            mask_path=inpaint_mask,
            inpaint_feather=request.inpaint_feather,
            inpaint_preserve=request.inpaint_preserve,
        )
        
        log.success("ImageGen", "Generation complete!")
        
        outputs = {
            "png": get_project_relative_url(paths["generated_png"])
        }
        log.info("ImageGen", f"PNG saved: {paths['generated_png']}")
        
        # Convert to EXR if requested
        if request.output_format in ["exr", "both"]:
            active_generations[generation_id]["phase"] = "converting_to_exr"
            log.info("ImageGen", "Converting to EXR...")
            _t_exr = time.time()
            FormatConverter.png_to_exr_32bit(
                paths["generated_png"],
                paths["generated_exr"],
                linear=True
            )
            outputs["exr"] = get_project_relative_url(paths["generated_exr"])
            log.timing("ImageGen", _t_exr, f"EXR saved: {paths['generated_exr']}")
        
        # Save metadata. `prompt` is the resolved string (true model input);
        # `prompt_source` preserves the raw draft with `#markers` so the
        # history view can show provenance and re-resolve if globals changed.
        save_generation_metadata(
            gen_dir=gen_dir,
            prompt=prompt,
            model=request.model,
            seed=result.get("seed_used") or request.seed or 0,
            image_size=(request.width, request.height),
            infer_steps=request.steps,
            guidance_scale=request.guidance_scale,
            negative_prompt=request.negative_prompt or "",
            lora=request.lora,
            lora_multiplier=request.lora_multiplier,
            loras=request.loras or [],
            control_image=[str(p) for p in control_images] if control_images else None,
            control_image_urls=control_image_urls or None,
            denoising_strength=request.denoising_strength,
            exponential_shift_mu=request.exponential_shift_mu,
            # Diagnostic: the mu the scheduler actually used. Only recorded when
            # left on auto (null request) — on manual it equals exponential_shift_mu.
            exponential_shift_mu_used=(
                result.get("exponential_shift_mu_used")
                if request.exponential_shift_mu is None else None
            ),
            eligen_source=str(eligen_source_abs) if eligen_source_abs else None,
            eligen_alpha=request.eligen_alpha,
            control_scale=request.control_scale,
            # What the runner did, not what was asked: None when the run was a
            # single pass, False when the LoRA was kept (asked to, or fused).
            control_two_stage=result.get("params", {}).get("control_two_stage"),
            control_refine_lora_dropped=result.get("params", {}).get(
                "control_refine_lora_dropped"),
            control_refine_denoise=result.get("params", {}).get("control_refine_denoise"),
            control_loras_deferred=result.get("params", {}).get("control_loras_deferred"),
            inpaint_image=str(inpaint_image) if inpaint_image else None,
            inpaint_mask=str(inpaint_mask) if inpaint_mask else None,
            inpaint_image_url=inpaint_image_url,
            inpaint_mask_url=inpaint_mask_url,
            inpaint_feather=request.inpaint_feather if inpaint_mask else None,
            inpaint_preserve=request.inpaint_preserve if inpaint_mask else None,
            prompt_source=prompt_source,
            prompt_expanded_markers=prompt_provenance["expanded_markers"],
            prompt_unknown_markers=prompt_provenance["unknown_markers"],
            mood_applied=prompt_provenance["mood_applied"],
            prompt_framing=prompt_provenance["framing"] or None,
            prompt_variants_used=prompt_provenance["variants_used"],
            prompt_slot_warnings=prompt_provenance["slot_warnings"],
        )
        
        # Mark complete
        active_generations[generation_id].update({
            "status": "complete",
            "phase": "complete",
            "progress": 1.0,
            "outputs": outputs,
            "seed_used": result.get("seed_used") or request.seed,
            "completed_at": datetime.now().isoformat()
        })
        
        log.success("ImageGen", f"Complete! Output: {outputs['png']}")

        # [LAYER STACK DISABLED] layer registration removed
        # if request.stack_id:
        #     from layer_stack_endpoints import register_layer_from_generation
        #     stack_manifest = register_layer_from_generation(stack_id=request.stack_id, ...)
        
        # Clear VRAM
        clear_vram()
        
    except Exception as e:
        # Distinguish a user cancellation (GenerationCancelled raised from the step
        # hook, or status already flipped to cancelled) from a real failure.
        _gen = active_generations.get(generation_id, {})
        cancelled = type(e).__name__ == "GenerationCancelled" or _gen.get("status") == "cancelled"

        if cancelled:
            log.info("ImageGen", "Generation cancelled — cleaning up")
            active_generations[generation_id].update({
                "status": "cancelled",
                "phase": "cancelling",
                "cancelled_at": datetime.now().isoformat(),
            })
        else:
            log.exception("ImageGen", e)
            active_generations[generation_id].update({
                "status": "failed",
                "error": str(e),
                "failed_at": datetime.now().isoformat()
            })

        # Clean up the partial generation directory (cancelled or failed)
        gen_dir = active_generations[generation_id].get("gen_dir")
        if gen_dir:
            cleanup_failed_generation(gen_dir, reason="cancelled" if cancelled else str(e))

        # Clear VRAM (full — failure/cancel paths must recover from OOM states)
        log.info("ImageGen", "Clearing VRAM...")
        clear_vram(full=True)

        # Only now signal the abort is fully done (phase 'cancelling' -> 'cancelled'),
        # so a restart can't overlap teardown on the (non-thread-safe) pipeline.
        if cancelled:
            active_generations[generation_id]["phase"] = "cancelled"

    finally:
        # Always clear the current generation for log capture
        capture.stop()
        clear_current_generation()


async def _claim_job(slot: str, kind: str, shot_file: Optional[str] = None) -> str:
    """Claim a slot for a new job and pin it to its shot. Returns the job's id.

    Raises SlotBusy (409) when the slot is taken. The pin holds for tasks
    started from here on (they copy this context), so switching shots while
    the job runs doesn't move its output.
    """
    generation_id = str(uuid.uuid4())
    if not pin_shot(shot_file):
        raise HTTPException(status_code=400,
                            detail=f"{shot_file} isn't in the open project any more")
    await job_slots.claim(slot, generation_id, kind,
                          view=lambda: active_generations.get(generation_id) or {},
                          where=pinned_to())
    return generation_id


async def _register_image_generation(request: ImageGenerationRequest) -> str:
    generation_id = await _claim_job("local", "image", request.shot_file)
    active_generations[generation_id] = {
        "id": generation_id,
        "type": "image",
        "slot": "local",
        "status": "queued",
        "phase": "queued",
        "progress": 0.0,
        "request": request.dict(),
        "created_at": datetime.now().isoformat()
    }
    return generation_id


@app.post("/api/generate/image", response_model=GenerationResponse)
async def generate_image(request: ImageGenerationRequest):
    """Start image generation"""
    
    generation_id = await _register_image_generation(request)
    job_slots.launch(generation_id, run_image_generation(generation_id, request))
    
    return GenerationResponse(
        generation_id=generation_id,
        status="queued",
        message="Image generation started"
    )

# ============================================================================
# Video Generation
# ============================================================================

@gpu_neighbours.local_gpu_job
async def run_video_generation(generation_id: str, request: VideoGenerationRequest):
    """Background task for video generation"""
    
    start_time = time.time()
    
    # Start log capture for this generation
    set_current_generation(generation_id)
    capture = _OutputCapture()
    capture.start()
    
    try:
        log.header("VIDEO GENERATION")
        log.info("VideoGen", f"Generation ID: {generation_id}")

        # Resolve `#markers` + append storyboard video mood before any backend call.
        prompt, prompt_source, prompt_provenance = _resolve_request_prompt(request, "video")
        if prompt_provenance["expanded_markers"] or prompt_provenance["mood_applied"]:
            log.info("VideoGen", f"Resolved markers: {prompt_provenance['expanded_markers']}; mood: {bool(prompt_provenance['mood_applied'])}")
        if prompt_provenance["variants_used"]:
            log.info("VideoGen", f"Framing variants: {prompt_provenance['variants_used']}")
        if prompt_provenance["slot_warnings"]:
            log.warning("VideoGen", f"Prompt slots: {', '.join(prompt_provenance['slot_warnings'])}")


        # Force Python GC before starting so previous generation's objects are
        # collected and their GPU memory released before we measure baseline.
        import gc as _gc
        import torch as _torch
        _gc.collect()
        if accel.is_accelerated():
            accel.empty_cache()
            _alloc = accel.memory_allocated() / (1024**3)
            _reserved = accel.memory_reserved() / (1024**3)
            log.info("VideoGen", f"VRAM at start — allocated: {_alloc:.2f}GB  reserved: {_reserved:.2f}GB")

        active_generations[generation_id]["status"] = "running"
        active_generations[generation_id]["phase"] = "initialization"
        active_generations[generation_id]["track_tqdm"] = True

        # Create generation directory in project cache
        gen_dir = get_generation_output_dir("video")
        paths = build_output_paths(gen_dir)
        log.info("VideoGen", f"Output directory: {gen_dir}")
        
        active_generations[generation_id]["gen_dir"] = str(gen_dir)
        active_generations[generation_id]["phase"] = "generating"
        
        # Resolve image paths
        image_path_abs = resolve_input_path(request.image_path)
        end_image_path_abs = resolve_input_path(request.end_image_path)
        reference_image_abs = resolve_input_path(request.reference_image_path)
        control_path_abs = resolve_input_path(request.control_path)
        animate_abs = {
            name: resolve_input_path(getattr(request, name))
            for name in ("animate_pose_video", "animate_face_video",
                         "animate_inpaint_video", "animate_mask_video")
            if getattr(request, name)
        }
        extra_frames_abs = [
            {"path": resolve_input_path(f.path), "frame": f.frame}
            for f in (request.extra_frames or []) if f.path
        ]

        log.paths("Resolved paths", {
            "image_path": f"{request.image_path} -> {image_path_abs}",
            "end_image_path": f"{request.end_image_path} -> {end_image_path_abs}",
            **{f"extra_frame@{f['frame']}": str(f["path"]) for f in extra_frames_abs},
            "reference_image_path": f"{request.reference_image_path} -> {reference_image_abs}",
            "control_path": f"{request.control_path} -> {control_path_abs}",
            **{name: str(path) for name, path in animate_abs.items()},
        })
        
        # Copy control inputs for reference
        for src, name in ((image_path_abs, "start_image.png"),
                          (end_image_path_abs, "end_image.png"),
                          (reference_image_abs, "reference_image.png")):
            if src and src.exists():
                import shutil
                control_dir = gen_dir / "control"
                control_dir.mkdir(exist_ok=True)
                shutil.copy(src, control_dir / name)

        for extra in extra_frames_abs:
            if extra["path"] and extra["path"].exists():
                import shutil
                control_dir = gen_dir / "control"
                control_dir.mkdir(exist_ok=True)
                shutil.copy(extra["path"], control_dir / f"frame_{extra['frame']:04d}.png")

        inpaint_spec = None
        if request.inpaint:
            mask_abs = resolve_input_path(request.inpaint_mask_path)
            if not request.inpaint_rect and not mask_abs:
                raise ValueError("Inpaint needs a mask: paint one or choose a mask image/video")
            inpaint_spec = {
                "rect": request.inpaint_rect,
                "mask_path": str(mask_abs) if mask_abs else None,
                "dilate": request.inpaint_dilate,
                "blend": request.inpaint_blend,
                "crop": request.inpaint_crop,
                "context": request.inpaint_context,
                "start_seconds": request.inpaint_start_seconds,
                "seconds": request.inpaint_seconds,
                "window_frames": request.inpaint_window_frames,
                "overlap": request.inpaint_overlap,
                "codec": request.inpaint_codec,
                "upscale": request.inpaint_upscale,
            }
            log.info("VideoGen", f"Inpaint: {inpaint_spec}")

        # Create progress callback
        progress_cb = ProgressCallback(generation_id)
        
        log.info("VideoGen", f"Starting generation with task: {request.task}")

        # Cancellation: /api/cancel sets status=cancelled; the pipeline aborts
        # at its next denoise step (pipeline_base.cancel_between_steps).
        def cancel_check():
            gen = active_generations.get(generation_id)
            return bool(gen) and gen.get("status") == "cancelled"

        # Generate video using DiffSynth backend
        result = await asyncio.to_thread(
            generation_backend.run,
            "video",
            step_cancel_check=cancel_check,
            prompt=prompt,
            output_path=paths["generated_mp4"],
            task=request.task,
            width=request.width,
            height=request.height,
            video_length=request.video_length,
            seed=request.seed,
            steps=request.steps,
            guidance_scale=request.guidance_scale,
            negative_prompt=request.negative_prompt,
            image_path=image_path_abs,
            end_image_path=end_image_path_abs,
            end_image_frame=request.end_image_frame,
            extra_frames=extra_frames_abs or None,
            reference_image=reference_image_abs,
            control_path=control_path_abs,
            outpaint=request.outpaint,
            outpaint_scale=request.outpaint_scale,
            outpaint_align_x=request.outpaint_align_x,
            outpaint_align_y=request.outpaint_align_y,
            outpaint_feather=request.outpaint_feather,
            extend=request.extend,
            extend_seconds=request.extend_seconds,
            extend_direction=request.extend_direction,
            extend_context_seconds=request.extend_context_seconds,
            video_inpaint=inpaint_spec,
            lora=request.lora,
            lora_multiplier=request.lora_multiplier,
            loras=request.loras,
            progress_callback=progress_cb,
            vram_preset=request.vram_preset,
            precision=request.precision,
            sigma_shift=request.sigma_shift,
            audio_flow_shift=request.audio_flow_shift,
            control_scale=request.control_scale,
            use_two_stage_pipeline=request.use_two_stage_pipeline,
            switch_dit_boundary=request.switch_dit_boundary,
            denoising_strength=request.denoising_strength,
            sliding_window_size=request.sliding_window_size,
            sliding_window_stride=request.sliding_window_stride,
            tea_cache_l1_thresh=request.tea_cache_l1_thresh,
            tea_cache_model_id=request.tea_cache_model_id,
            **animate_abs,
        )

        # Extract thumbnail from generated video
        if paths["generated_mp4"].exists():
            thumb_path = paths["generated_mp4"].with_suffix('.thumb.jpg')
            video_processor = VideoProcessor()
            video_processor.extract_thumbnail(paths["generated_mp4"], thumb_path)
        
        # Build outputs with project-relative URLs
        outputs = {
            "mp4": get_project_relative_url(paths["generated_mp4"])
        }

        # Audio-video models (LTX-2, MiniMax-H3) drop a float32 WAV next to the
        # mp4 — the audio before int16 + AAC. Only present when the model has an
        # audio branch, so it is advertised only when it exists.
        wav_path = paths["generated_mp4"].with_suffix(".wav")
        if wav_path.exists():
            outputs["wav"] = get_project_relative_url(wav_path)

        # Inpainting can write a ProRes master next to the mp4.
        mov_path = paths["generated_mp4"].with_suffix(".mov")
        if request.inpaint and mov_path.exists():
            outputs["mov"] = get_project_relative_url(mov_path)

        # Export to EXR if requested
        if request.export_exr:
            active_generations[generation_id]["phase"] = "exporting_exr"

            from core.exr_exporter import EXRExporter
            latent_path = gen_dir / "latents" / "generated.latent.pt"
            exr_out_dir = gen_dir / "exr_frames"

            if latent_path.exists():
                log.info("VideoGen", f"Decoding latent → EXR (lossless): {latent_path.name}")
                exr_exporter = EXRExporter()
                exr_exporter.export_video_sequence(
                    beauty_latent=latent_path,
                    aov_layers={},
                    backend=generation_backend,
                    output_dir=exr_out_dir,
                    model_type=request.task,
                )
                exr_dir = exr_out_dir
            else:
                log.warning("VideoGen", "Latent not found — falling back to MP4 decode (lossy)")
                exr_dir = video_manager.export_to_exr_sequence(
                    gen_dir=gen_dir,
                    video_path=paths["generated_mp4"],
                    linear=True
                )

            outputs["exr_sequence"] = get_project_relative_url(exr_dir)
        
        # Size, frame count, cfg and shift are all resolved against per-model
        # defaults and snapped to the model's latent grid inside the runner, so
        # the request echo is often not what ran (a 720-high MiniMax job runs at
        # 736; an omitted cfg becomes the family default). Record what the model
        # actually used, falling back to the request only if the runner is silent.
        eff = result.get("params", {})
        eff_w, eff_h = request.width, request.height
        if isinstance(eff.get("size"), str) and "x" in eff["size"]:
            try:
                eff_w, eff_h = (int(v) for v in eff["size"].split("x", 1))
            except ValueError:
                pass
        # Wan reports the shift as sigma_shift, MiniMax-H3 as flow_shift; LTX-2
        # has no shift and reports neither.
        eff_shift = eff.get("sigma_shift", eff.get("flow_shift", request.sigma_shift))

        # Save metadata. `prompt` is the resolved string; `prompt_source` is
        # the raw draft so the history view can show provenance and audit
        # what each marker stood for at generation time.
        save_generation_metadata(
            gen_dir=gen_dir,
            prompt=prompt,
            model=request.task,
            seed=result.get("seed_used") or request.seed or 0,
            image_size=(eff_w, eff_h),
            video_length=eff.get("frames", request.video_length),
            negative_prompt=request.negative_prompt or "",
            guidance_scale=eff.get("cfg_scale", request.guidance_scale),
            infer_steps=eff.get("steps", request.steps),
            lora=request.lora,
            lora_multiplier=request.lora_multiplier,
            loras=request.loras,
            start_image=request.image_path,
            end_image=request.end_image_path,
            end_image_frame=request.end_image_frame,
            extra_frames=[f.model_dump() for f in request.extra_frames] if request.extra_frames else None,
            # Where each image actually landed — clamped to the snapped length.
            input_frame_indexes=eff.get("input_frame_indexes"),
            reference_image=request.reference_image_path,
            control_path=request.control_path,
            # Where the source landed on the canvas, from the runner: the rect
            # is snapped to the VAE grid, so it is not derivable from the request.
            outpaint=eff.get("outpaint"),
            # Direction, seconds added and final length, from the runner.
            extend=eff.get("extend"),
            # Mask, crop, windows and model size the inpaint actually ran with.
            inpaint=eff.get("inpaint"),
            sigma_shift=eff_shift,
            audio_flow_shift=eff.get("audio_flow_shift"),
            control_scale=eff.get("control_scale"),
            # Which LTX-2 schedule actually ran ("one-stage" / "two-stage" /
            # "distilled"). From the runner rather than the request, because
            # the mode can also come from the model entry's pipeline_kwargs —
            # and because a two-stage clip that reads as one-stage in history
            # is an A/B silently compared against the wrong baseline.
            sampling_mode=eff.get("mode"),
            fps=eff.get("fps"),
            switch_dit_boundary=request.switch_dit_boundary,
            denoising_strength=request.denoising_strength,
            sliding_window_size=request.sliding_window_size,
            sliding_window_stride=request.sliding_window_stride,
            # Effective speed/quality settings come from the runner's own
            # params (auto-picked coefficient set, resolved attention
            # backend, per-step timing), not the request echo.
            tea_cache_l1_thresh=result.get("params", {}).get("tea_cache_l1_thresh"),
            tea_cache_model_id=result.get("params", {}).get("tea_cache_model_id"),
            attention_backend=result.get("params", {}).get("attention_backend"),
            sec_per_step=result.get("params", {}).get("sec_per_step"),
            elapsed=result.get("elapsed"),
            prompt_source=prompt_source,
            prompt_expanded_markers=prompt_provenance["expanded_markers"],
            prompt_unknown_markers=prompt_provenance["unknown_markers"],
            mood_applied=prompt_provenance["mood_applied"],
            prompt_framing=prompt_provenance["framing"] or None,
            prompt_variants_used=prompt_provenance["variants_used"],
            prompt_slot_warnings=prompt_provenance["slot_warnings"],
        )
        
        # Mark complete
        active_generations[generation_id].update({
            "status": "complete",
            "phase": "complete",
            "progress": 1.0,
            "outputs": outputs,
            "seed_used": result.get("seed_used") or request.seed,
            "completed_at": datetime.now().isoformat()
        })
        
        log.timing("VideoGen", start_time, "Generation complete")
        log.success("VideoGen", f"Output: {outputs['mp4']}")
        
        # Clear VRAM
        clear_vram()
        
    except Exception as e:
        # A user cancellation (GenerationCancelled from the step hook, or the
        # status already flipped) is not a failure; same handling as ImageGen.
        _gen = active_generations.get(generation_id, {})
        cancelled = type(e).__name__ == "GenerationCancelled" or _gen.get("status") == "cancelled"
        if cancelled:
            log.info("VideoGen", "Generation cancelled — cleaning up")
            active_generations[generation_id].update({
                "status": "cancelled",
                "phase": "cancelling",
                "cancelled_at": datetime.now().isoformat(),
            })
        else:
            log.exception("VideoGen", e)
            active_generations[generation_id].update({
                "status": "failed",
                "error": str(e),
                "failed_at": datetime.now().isoformat()
            })

        # Clean up the partial generation directory (cancelled or failed)
        gen_dir = active_generations[generation_id].get("gen_dir")
        if gen_dir:
            cleanup_failed_generation(gen_dir, reason="cancelled" if cancelled else str(e))

        # Clear VRAM even on failure (full — must recover from OOM states)
        try:
            clear_vram(full=True)
        except:
            pass

        # Only now is the abort done ('cancelling' -> 'cancelled'): the pod
        # bridge waits for this before it reuses the GPU or deletes the folder.
        if cancelled:
            active_generations[generation_id]["phase"] = "cancelled"
    
    finally:
        # Always clear the current generation for log capture
        capture.stop()
        clear_current_generation()

def _add_control_lora(request: VideoGenerationRequest) -> None:
    """LTX with a control video and no in-context LoRA gets Union Control (ltx_control.py)."""
    try:
        entry = generation_backend.models_config[
            generation_backend.resolve_model_type(request.task)]
    except ValueError:
        return                               # unknown task: the run itself reports it
    if not ltx_control.needs_control_lora(
            entry.get("supports", []), request.control_path, request.lora, request.loras,
            extend=request.extend, inpaint=request.inpaint):
        return
    row = ltx_control.control_lora_entry(generation_backend._lora_registry)
    if row is None:
        log.warning("VideoGen", "Control video without an in-context LoRA, and "
                                f"{ltx_control.CONTROL_LORA} is not downloaded: "
                                "LTX will mostly ignore the clip")
        return
    request.loras = [*(request.loras or []), row]
    log.info("VideoGen", f"Control video: added {row['key']} at {row['multiplier']}")


@app.post("/api/generate/video", response_model=GenerationResponse)
async def generate_video(request: VideoGenerationRequest):
    """Start video generation"""

    # Before the job is recorded or sent to the pod, so both see the LoRA.
    _add_control_lora(request)

    slot = "pod" if request.remote else "local"
    generation_id = await _claim_job(slot, "video", request.shot_file)
    
    # Initialize tracking
    active_generations[generation_id] = {
        "id": generation_id,
        "type": "video",
        "slot": slot,
        "status": "queued",
        "phase": "queued",
        "progress": 0.0,
        "request": request.dict(),
        "created_at": datetime.now().isoformat()
    }
    
    # Start background generation — here, or on the pod with the same body.
    if request.remote:
        body = request.model_dump(mode="json", exclude={"remote", "shot_file"})
        work = pod_bridge.run_remote(generation_id, "/api/generate/video", body, "video")
    else:
        work = run_video_generation(generation_id, request)
    job_slots.launch(generation_id, work)
    
    return GenerationResponse(
        generation_id=generation_id,
        status="queued",
        message="Video generation started"
    )

@app.get("/api/video/info")
async def get_video_info(path: str):
    """Get video metadata (frame count, fps, dimensions) for frame count inheritance."""
    resolved = resolve_input_path(path)
    if not resolved or not resolved.exists():
        raise HTTPException(status_code=404, detail="Video file not found")
    try:
        vp = VideoProcessor()
        info = vp.get_video_info(resolved)
        return {
            "frame_count": info["frame_count"],
            "fps": round(info["fps"], 3),
            "width": info["width"],
            "height": info["height"],
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to read video info: {e}")

# ============================================================================
# Cancel Generation
# ============================================================================

@app.post("/api/cancel/{generation_id}")
async def cancel_generation(generation_id: str):
    """Cancel an active generation"""
    
    if generation_id not in active_generations:
        raise HTTPException(status_code=404, detail="Generation not found")
    
    gen = active_generations[generation_id]
    
    if gen["status"] in ["complete", "failed"]:
        return {"message": "Generation already finished"}
    
    # Flip the flag. The diffusion loop's per-step hook polls this and aborts at the
    # next step (image gens); the generation's own except/finally then marks it
    # cancelled, cleans up the partial dir, and clears VRAM. We do NOT clear VRAM
    # here — that would race the still-running step.
    gen["status"] = "cancelled"
    gen["phase"] = "cancelling"
    gen["cancelled_at"] = datetime.now().isoformat()

    print(f"\nGeneration cancel requested: {generation_id} (aborts at next step)")
    return {"message": "Cancellation requested"}

# ============================================================================
# Status & Progress
# ============================================================================

@app.get("/api/status/{generation_id}", response_model=GenerationStatus)
async def get_status(generation_id: str):
    """Get generation status"""
    
    if generation_id not in active_generations:
        raise HTTPException(status_code=404, detail="Generation not found")
    
    gen = active_generations[generation_id]
    
    return GenerationStatus(
        generation_id=generation_id,
        status=gen["status"],
        progress=gen.get("progress", 0.0),
        phase=gen.get("phase", "unknown"),
        outputs=gen.get("outputs", {}),
        error=gen.get("error"),
        metadata=gen.get("request"),
        result=gen.get("result"),
    )

@app.get("/api/status")
async def get_all_status():
    """Get all active generations"""
    return {
        "active": [
            {
                "id": gen_id,
                "type": gen["type"],
                "status": gen["status"],
                "progress": gen.get("progress", 0.0),
                "phase": gen.get("phase", "unknown"),
                "created_at": gen["created_at"]
            }
            for gen_id, gen in active_generations.items()
        ]
    }

@app.get("/api/jobs")
async def get_jobs():
    """What runs on this machine and on the pod, and what recently ended."""
    return job_slots.snapshot()

@app.get("/api/jobs/{job_id}")
async def get_ended_job(job_id: str):
    """A job that ended, with its result: what the job strip's link opens."""
    job = job_slots.ended(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return job

@app.get("/api/progress/{generation_id}")
async def stream_progress(generation_id: str):
    """Stream progress updates via Server-Sent Events"""
    
    if generation_id not in active_generations:
        raise HTTPException(status_code=404, detail="Generation not found")
    
    async def event_generator():
        """Generate SSE events with idle-based timeout instead of hard limit."""
        last_update = None
        last_status = None
        idle_count = 0
        max_idle = 600       # 5 minutes of NO updates before giving up
        poll_interval = 0.5  # seconds between checks
        
        # Send initial state immediately
        gen = active_generations.get(generation_id)
        if gen:
            yield f"data: {json.dumps(gen)}\n\n"
        
        while idle_count < max_idle:
            gen = active_generations.get(generation_id)
            
            if not gen:
                print(f"[SSE] Generation {generation_id} not found in active_generations")
                break
            
            # Check for changes
            current_update = gen.get("updated_at")
            current_status = gen.get("status")
            
            if current_update != last_update or current_status != last_status:
                try:
                    yield f"data: {json.dumps(gen)}\n\n"
                    last_update = current_update
                    last_status = current_status
                    idle_count = 0  # Reset idle counter on any change
                except Exception as e:
                    print(f"[SSE] Error sending update: {e}")
                    break
            else:
                idle_count += 1  # Only count idle when nothing changed
            
            # Stop if terminal state
            if gen["status"] in ["complete", "failed", "cancelled"]:
                print(f"[SSE] Generation {generation_id} finished with status: {gen['status']}")
                # Send final update one more time
                yield f"data: {json.dumps(gen)}\n\n"
                break
            
            await asyncio.sleep(poll_interval)
        
        if idle_count >= max_idle:
            print(f"[SSE] Idle timeout for {generation_id} after {max_idle * poll_interval}s")
        print(f"[SSE] Closing stream for {generation_id}")
    
    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",  # Disable nginx buffering
        }
    )

# ============================================================================
# File Serving
# ============================================================================

@app.get("/api/file/{generation_id}/{filename}")
async def serve_file(generation_id: str, filename: str):
    """Serve generated files"""
    
    if generation_id not in active_generations:
        raise HTTPException(status_code=404, detail="Generation not found")
    
    gen = active_generations[generation_id]
    gen_dir = Path(gen.get("gen_dir", ""))
    
    if not gen_dir.exists():
        raise HTTPException(status_code=404, detail="Generation directory not found")
    
    file_path = gen_dir / filename
    
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="File not found")
    
    return FileResponse(file_path)

# ============================================================================
# History & Gallery
# ============================================================================

@app.get("/api/history/images")
async def get_image_history(limit: int = 20):
    """Get recent image generations"""
    
    image_dir = OUTPUT_ROOT / "image"
    
    # Find all generation directories
    date_dirs = sorted(image_dir.glob("20*"), reverse=True)
    
    generations = []
    for date_dir in date_dirs:
        gen_dirs = sorted(date_dir.glob("generation_*"), reverse=True)
        
        for gen_dir in gen_dirs:
            metadata_path = gen_dir / "metadata.json"
            
            if metadata_path.exists():
                with open(metadata_path) as f:
                    metadata = json.load(f)
                
                # Find output files
                png_file = gen_dir / "generated.png"
                
                generations.append({
                    "id": gen_dir.name,
                    "date": date_dir.name,
                    "timestamp": metadata.get("timestamp"),
                    "prompt": metadata.get("prompt", {}).get("original", ""),
                    "seed": metadata.get("seed"),
                    "metadata": metadata,
                    "thumbnail": f"/api/file/{gen_dir.name}/generated.png" if png_file.exists() else None
                })
                
                if len(generations) >= limit:
                    break
        
        if len(generations) >= limit:
            break
    
    return {"generations": generations}

@app.get("/api/history/videos")
async def get_video_history(limit: int = 20):
    """Get recent video generations"""
    
    video_dir = OUTPUT_ROOT / "video"
    
    date_dirs = sorted(video_dir.glob("20*"), reverse=True)
    
    generations = []
    for date_dir in date_dirs:
        gen_dirs = sorted(date_dir.glob("*_*"), reverse=True)
        
        for gen_dir in gen_dirs:
            metadata_path = gen_dir / "metadata.json"
            
            if metadata_path.exists():
                with open(metadata_path) as f:
                    metadata = json.load(f)
                
                mp4_file = gen_dir / "generated.mp4"
                
                generations.append({
                    "id": gen_dir.name,
                    "date": date_dir.name,
                    "timestamp": metadata.get("timestamp"),
                    "prompt": metadata.get("prompt", {}).get("original", ""),
                    "seed": metadata.get("seed"),
                    "metadata": metadata,
                    "video": f"/api/file/{gen_dir.name}/generated.mp4" if mp4_file.exists() else None
                })
                
                if len(generations) >= limit:
                    break
        
        if len(generations) >= limit:
            break
    
    return {"generations": generations}

# ============================================================================
# Configuration & Info
# ============================================================================

@app.get("/api/config/defaults")
async def get_defaults():
    """Get default generation parameters"""
    return DEFAULTS

@app.get("/api/config/models")
async def get_models():
    """Get available models with full metadata for UI dropdowns"""
    with open(CONFIG_DIR / "models.json") as f:
        config = json.load(f)
    
    with open(CONFIG_DIR / "defaults.json") as f:
        defaults = json.load(f)
    with open(CONFIG_DIR / "defaults_vram.json") as f:
        defaults_vram = json.load(f)

    image_models = []
    video_models = []

    # Which pipeline families land in which dropdown. ltx2 and minimax_h3 both
    # generate video with a synchronized soundtrack, so they belong with the
    # video models; qwen_video_edit only *edits* video rather than generating
    # it, but it is still a clip in and a clip out, so it belongs here too and
    # not with the Qwen image models it shares a backbone with. threed has its
    # own UI and is deliberately absent.
    IMAGE_PIPELINES = ("qwen", "qwen21", "flux2", "krea2")
    VIDEO_PIPELINES = ("wan", "ltx2", "minimax_h3", "qwen_video_edit")

    # models.json `pipeline` -> the defaults.json section holding that family's
    # sampling defaults and `constraints`. The names match for every family
    # except Wan, whose runner declares pipeline_family = "video"
    # (wan_pipeline.py). The UI needs both: `constraints` to range and validate
    # its controls, `defaults_section` to seed them from the right block.
    DEFAULTS_SECTION = {"wan": "video", "ltx2": "ltx2", "minimax_h3": "minimax_h3"}

    for key, entry in config.items():
        if key.startswith("_") or not isinstance(entry, dict) or "pipeline" not in entry:
            continue

        # Unregistered by the Utilities → Models panel. Absent means enabled,
        # so registries written before that panel existed keep working.
        if not entry.get("enabled", True):
            continue

        model_info = {
            "key": key,
            "description": entry.get("description", key),
            "pipeline": entry["pipeline"],
            "supports": entry.get("supports", []),
            "aliases": entry.get("aliases", []),
        }

        if entry["pipeline"] in IMAGE_PIPELINES:
            image_models.append(model_info)
        elif entry["pipeline"] in VIDEO_PIPELINES:
            section = DEFAULTS_SECTION.get(entry["pipeline"], entry["pipeline"])
            # Family constraints overlaid with any per-model override, matching
            # how the runners resolve them (PipelineRunner.get_constraints).
            constraints = dict(defaults.get(section, {}).get("constraints", {}))
            constraints.update(entry.get("constraints", {}))
            model_info["defaults_section"] = section
            model_info["constraints"] = constraints
            video_models.append(model_info)

    # VRAM presets
    vram_section = defaults_vram.get("vram", {})
    vram_presets = []
    for key, preset in vram_section.get("presets", {}).items():
        # Comment keys sit alongside the presets they describe, following the
        # same leading-underscore convention as models.json. Skipping them by
        # shape as well as by name keeps one stray string from 500-ing the
        # whole endpoint and emptying every model dropdown.
        if key.startswith("_") or not isinstance(preset, dict):
            continue
        # Presets that mixed in precision now live in the Precision dropdown;
        # the backend still resolves them for saved settings.
        if key in LEGACY_PRESETS:
            continue
        vram_presets.append({
            "key": key,
            "label": preset.get("label", key),
            "description": preset.get("description", ""),
        })
    
    # Available LoRAs from scanned directories
    lora_list = []
    try:
        lora_list = generation_backend.get_available_loras()
    except Exception as e:
        log.warning("Config", f"Failed to scan LoRAs: {e}")
    
    return {
        "image_models": image_models,
        "video_models": video_models,
        "loras": lora_list,
        "vram_presets": vram_presets,
        "vram_preset_default": vram_section.get("preset", "low"),
        "precisions": [{"key": k, "label": v["label"], "description": v["description"]}
                       for k, v in PRECISIONS.items()],
        "precision_default": {f: generation_backend.resolve_precision(None, f)
                              for f in ("image", "video")},
        # Saved settings from before the split: preset -> [placement, precision]
        "legacy_vram_presets": {k: list(v) for k, v in LEGACY_PRESETS.items()},
    }

@app.get("/health")
async def health_check():
    """Health check endpoint. `app` and `fuk_version` tell another CUSS app
    (WTF, DAMMIT) what answered on this port; `version` is the old API mark."""
    return {
        "status": "healthy",
        "app": "fuk",
        "fuk_version": FUK_VERSION,
        "version": "1.3",
        "features": [
            "verbose_logging",
            "vram_clearing", 
            "time_tracking",
            "static_file_serving",
            "realtime_step_tracking",
            "persistent_state",
            "seed_favorites"
        ],
        "active_generations": len(active_generations),
        # WTF holds its own GPU work while this is true (gpu_neighbours).
        "gpu_busy": gpu_neighbours.gpu_busy(),
        "backend": "diffsynth",
        "vendor_dir": str(VENDOR_DIR),
        "output_root": str(OUTPUT_ROOT),
        # Set in the RunPod image; lets a workstation see which build a pod runs.
        "git_sha": os.environ.get("FUK_GIT_SHA"),
    }

# ============================================================================
# Saved Seeds Storage
# ============================================================================

# Seeds live in the UI data dir (fuk.paths.DATA_DIR)
SEEDS_FILE = DATA_DIR / "saved_seeds.json"

def _load_seeds() -> Dict[str, list]:
    """Load saved seeds from file"""
    if not SEEDS_FILE.exists():
        return {}
    try:
        with open(SEEDS_FILE, 'r') as f:
            return json.load(f)
    except Exception as e:
        print(f"Warning: Could not load seeds file: {e}")
        return {}

def _save_seeds(seeds: Dict[str, list]):
    """Save seeds to file"""
    SEEDS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(SEEDS_FILE, 'w') as f:
        json.dump(seeds, f, indent=2)

@app.get("/api/seeds")
async def get_all_seeds():
    """Get all saved seeds"""
    return _load_seeds()

@app.get("/api/seeds/{model}")
async def get_seeds_for_model(model: str):
    """Get saved seeds for a specific model"""
    seeds = _load_seeds()
    return seeds.get(model, [])

class SaveSeedRequest(BaseModel):
    model: str
    seed: int
    note: str = ""

@app.post("/api/seeds")
async def save_seed(request: SaveSeedRequest):
    """Save a seed for a model"""
    seeds = _load_seeds()
    
    if request.model not in seeds:
        seeds[request.model] = []
    
    model_seeds = seeds[request.model]
    
    # Check if seed already exists
    existing = next((s for s in model_seeds if s["seed"] == request.seed), None)
    if existing:
        # Update note
        existing["note"] = request.note
        existing["updatedAt"] = datetime.now().isoformat()
    else:
        # Add new seed
        model_seeds.insert(0, {
            "seed": request.seed,
            "note": request.note,
            "timestamp": datetime.now().isoformat()
        })
        # Limit to 50 per model
        seeds[request.model] = model_seeds[:50]
    
    _save_seeds(seeds)
    return {"success": True, "seeds": seeds[request.model]}

class RemoveSeedRequest(BaseModel):
    model: str
    seed: int

@app.delete("/api/seeds")
async def remove_seed(request: RemoveSeedRequest):
    """Remove a saved seed"""
    seeds = _load_seeds()

    if request.model in seeds:
        seeds[request.model] = [s for s in seeds[request.model] if s["seed"] != request.seed]
        if not seeds[request.model]:
            del seeds[request.model]
        _save_seeds(seeds)

    return {"success": True}

# ============================================================================
# Utilities — Blend Template
# ============================================================================

BLEND_GEN_SCRIPT = UI_DIR / "blend_gen_script.py"

class BlendTemplateRequest(BaseModel):
    width:       int   = 1920
    height:      int   = 1080
    frame_count: int   = 25
    fps:         float = 24.0
    save_dir:    str
    filename:    str   = "template"

@app.post("/api/utilities/blend-template")
async def generate_blend_template(request: BlendTemplateRequest):
    """
    Generate a configured .blend template file via Blender headless mode.
    Blender must be installed; path is read from defaults.json tools.blender
    (defaults to the 'blender' command on PATH).
    """
    tools       = DEFAULTS.get("tools", {})
    blender_cmd = tools.get("blender", "blender")
    template    = tools.get("blender_template", "").strip()

    if not BLEND_GEN_SCRIPT.exists():
        raise HTTPException(status_code=500, detail="blend_gen_script.py not found alongside server")

    save_dir = Path(request.save_dir)
    if not save_dir.exists():
        raise HTTPException(status_code=400, detail=f"Save directory does not exist: {save_dir}")

    safe_name = "".join(c for c in request.filename if c.isalnum() or c in "-_ ").strip() or "template"
    if not safe_name.endswith(".blend"):
        safe_name += ".blend"
    output_path = str(save_dir / safe_name)

    args_json = json.dumps({
        "output_path":  output_path,
        "width":        request.width,
        "height":       request.height,
        "frame_count":  request.frame_count,
        "fps":          request.fps,
    })

    # If a user template is configured and exists, open it; otherwise start blank
    template_args = []
    if template:
        if Path(template).exists():
            template_args = [template]
            log.info("BlendTemplate", f"Using template: {template}")
        else:
            log.warning("BlendTemplate", f"blender_template not found at '{template}', starting from blank scene")

    cmd = [blender_cmd, "--background"] + template_args + ["--python", str(BLEND_GEN_SCRIPT), "--", args_json]
    log.info("BlendTemplate", f"Running blender → {output_path}")

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    except FileNotFoundError:
        raise HTTPException(
            status_code=500,
            detail=(
                f"Blender not found at '{blender_cmd}'. "
                "Install Blender and ensure it is on PATH, or set tools.blender in config/defaults.json."
            ),
        )
    except subprocess.TimeoutExpired:
        raise HTTPException(status_code=500, detail="Blender timed out after 60 seconds")

    if result.returncode != 0:
        log.error("BlendTemplate", result.stderr or result.stdout)
        raise HTTPException(status_code=500, detail=f"Blender error: {result.stderr or result.stdout}")

    log.success("BlendTemplate", f"Saved → {output_path}")
    return {"success": True, "path": output_path}


# ============================================================================
# Post-Processing Endpoints
# ============================================================================

@app.post("/api/postprocess/upscale")
async def upscale_image(request: UpscaleRequest):
    """
    Upscale an image using Real-ESRGAN or Lanczos
    
    Supports 2x, 4x, and 8x upscaling
    """
    try:
        print(f"\n{'='*60}")
        print(f"UPSCALE REQUEST")
        print(f"{'='*60}")
        print(f"  Source: {request.source_path}")
        print(f"  Scale: {request.scale}x")
        print(f"  Model: {request.model}")
        print(f"  Denoise: {request.denoise}")
        
        # Resolve input path
        source_path = resolve_input_path(request.source_path)
        if not source_path:
            raise HTTPException(status_code=400, detail=f"Source file not found: {request.source_path}")
        
        # Generate output directory and path
        gen_dir = get_generation_output_dir(f"upscale_{request.scale}x")
        output_path = gen_dir / f"upscaled_{request.scale}x.png"
        
        # Run upscaling
        result = postprocessor_manager.upscale_image(
            input_path=source_path,
            output_path=output_path,
            scale=request.scale,
            model=request.model,
            denoise=request.denoise,
        )
        
        # Get dimensions
        from PIL import Image
        with Image.open(output_path) as img:
            output_width, output_height = img.size
        with Image.open(source_path) as img:
            input_width, input_height = img.size
        
        # Generate thumbnail for preview in history
        thumbnail_path = gen_dir / "thumbnail.jpg"
        try:
            with Image.open(output_path) as img:
                # Create thumbnail maintaining aspect ratio
                img.thumbnail((400, 400), Image.Resampling.LANCZOS)
                img.save(thumbnail_path, "JPEG", quality=85)
        except Exception as e:
            print(f"[Upscale] Failed to generate thumbnail: {e}")
        
        # Save metadata
        save_generation_metadata(
            gen_dir=gen_dir,
            prompt=f"Upscale {request.scale}x ({request.model})",
            model=request.model,
            seed=None,
            image_size=(output_width, output_height),
            source_image=str(source_path),
            parameters={
                "scale": request.scale,
                "denoise": request.denoise,
                "method": result.get("method", "unknown"),
            },
        )
        
        # Build URL using project-relative path (IMPORTANT!)
        output_url = get_project_relative_url(output_path)
        
        print(f"Upscaled: {input_width}x{input_height} -> {output_width}x{output_height}")
        print(f"  Output URL: {output_url}")
        
        return {
            "success": True,
            "output_path": str(output_path),
            "output_url": output_url,
            "input_size": {"width": input_width, "height": input_height},
            "output_size": {"width": output_width, "height": output_height},
            "scale": request.scale,
            "model": request.model,
            "method": result.get("method", "unknown"),
        }
        
    except Exception as e:
        print(f"Upscaling failed: {e}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


class SaveMaskRequest(BaseModel):
    image_data: str  # PNG as a data URL or bare base64

@app.post("/api/image/mask")
async def save_painted_mask(request: SaveMaskRequest):
    """
    Save a mask painted in the browser into the project cache.
    The rest of the UI passes paths around rather than uploading, but a painted
    mask exists nowhere on disk until this writes it.
    """
    try:
        import base64
        import io
        from PIL import Image

        encoded = request.image_data.split(",", 1)[-1]
        try:
            with Image.open(io.BytesIO(base64.b64decode(encoded))) as img:
                mask = img.convert("L")
        except Exception:
            raise HTTPException(status_code=400, detail="image_data is not a readable image")

        gen_dir = get_generation_output_dir("mask")
        output_path = gen_dir / "mask.png"
        mask.save(output_path)

        output_url = get_project_relative_url(output_path)
        print(f"[Mask] {mask.width}x{mask.height} saved: {output_url}")

        return {
            "success": True,
            "output_url": output_url,
            "size": {"width": mask.width, "height": mask.height},
        }

    except HTTPException:
        raise
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


class Align16Request(BaseModel):
    source_path: str

@app.post("/api/image/align16")
async def align_image_to_16(request: Align16Request):
    """
    Pad an image to the nearest 16-pixel-aligned dimensions (centered, black fill).
    Used to fix images whose dimensions are not multiples of 16 before AI generation.
    """
    try:
        from PIL import Image, ImageOps

        source_path = resolve_input_path(request.source_path)
        if not source_path or not source_path.exists():
            raise HTTPException(status_code=400, detail=f"Source file not found: {request.source_path}")

        with Image.open(source_path) as img:
            orig_w, orig_h = img.size
            mode = img.mode
            new_w = ((orig_w + 15) // 16) * 16
            new_h = ((orig_h + 15) // 16) * 16

            if new_w == orig_w and new_h == orig_h:
                return {
                    "success": True,
                    "already_aligned": True,
                    "output_url": request.source_path,
                    "input_size": {"width": orig_w, "height": orig_h},
                    "output_size": {"width": orig_w, "height": orig_h},
                }

            pad_left = (new_w - orig_w) // 2
            pad_top = (new_h - orig_h) // 2
            fill = (0, 0, 0, 0) if mode in ("RGBA", "LA") else (0, 0, 0)
            padded = Image.new(mode, (new_w, new_h), fill)
            padded.paste(img, (pad_left, pad_top))

        gen_dir = get_generation_output_dir("align16")
        suffix = source_path.suffix or ".png"
        output_path = gen_dir / f"aligned{suffix}"
        padded.save(output_path)

        output_url = get_project_relative_url(output_path)
        print(f"[Align16] {orig_w}x{orig_h} -> {new_w}x{new_h}, saved: {output_url}")

        return {
            "success": True,
            "already_aligned": False,
            "output_url": output_url,
            "input_size": {"width": orig_w, "height": orig_h},
            "output_size": {"width": new_w, "height": new_h},
        }

    except HTTPException:
        raise
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/postprocess/interpolate")
async def interpolate_video(request: InterpolateRequest):
    """
    Interpolate video frames to increase framerate
    
    Uses RIFE for AI-based interpolation with OpenCV blend fallback
    """
    try:
        print(f"\n{'='*60}")
        print(f"INTERPOLATION REQUEST")
        print(f"{'='*60}")
        print(f"  Source: {request.source_path}")
        print(f"  Source FPS: {request.source_fps}")
        print(f"  Target FPS: {request.target_fps}")
        print(f"  Model: {request.model}")
        
        # Resolve input path
        source_path = resolve_input_path(request.source_path)
        if not source_path:
            raise HTTPException(status_code=400, detail=f"Source file not found: {request.source_path}")
        
        # Generate output directory and path
        gen_dir = get_generation_output_dir(f"interpolate_{request.target_fps}fps")
        output_path = gen_dir / f"interpolated_{request.target_fps}fps.mp4"
        
        # Run interpolation
        result = postprocessor_manager.interpolate_video(
            input_path=source_path,
            output_path=output_path,
            source_fps=request.source_fps,
            target_fps=request.target_fps,
            model=request.model,
            output_mode=request.output_mode,
            bit_depth=request.bit_depth,
            sequence_dir=gen_dir / f"interpolated_{request.target_fps}fps",
        )

        # Extract thumbnail from interpolated video
        if output_path.exists():
            thumb_path = output_path.with_suffix('.thumb.jpg')
            video_processor = VideoProcessor()
            video_processor.extract_thumbnail(output_path, thumb_path)
        
        # Save metadata
        save_generation_metadata(
            gen_dir=gen_dir,
            prompt=f"Interpolate {request.source_fps}fps -> {request.target_fps}fps",
            model=request.model,
            seed=None,
            image_size=(0, 0),
            source_image=str(source_path),
            parameters={
                "source_fps": request.source_fps,
                "target_fps": request.target_fps,
                "multiplier": result.get("multiplier", 0),
                "method": result.get("method", "unknown"),
                "output_mode": request.output_mode,
                "bit_depth": result.get("bit_depth"),
                "source_frames": result.get("source_frames"),
                "interpolated_frames": result.get("interpolated_frames"),
                "sequence_dir": result.get("sequence_dir"),
            },
        )
        
        # Build URL using project-relative path (IMPORTANT!)
        output_url = get_project_relative_url(output_path)
        
        multiplier = result.get("multiplier", round(request.target_fps / request.source_fps))
        print(f"Interpolated: {request.source_fps}fps -> {request.target_fps}fps ({multiplier}x)")
        print(f"  Output URL: {output_url}")
        
        return {
            "success": True,
            "output_path": str(output_path),
            "output_url": output_url,
            "source_fps": request.source_fps,
            "target_fps": request.target_fps,
            "multiplier": multiplier,
            "model": request.model,
            "method": result.get("method", "unknown"),
        }
        
    except Exception as e:
        print(f"Interpolation failed: {e}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/postprocess/capabilities")
async def get_postprocess_capabilities():
    """Get available post-processing capabilities"""
    return postprocessor_manager.get_capabilities()


@app.get("/api/postprocess/models")
async def get_postprocessor_models():
    """Get available post-processor models and their info"""
    seedvr2 = seedvr2_backend.availability()

    return {
        "upscaling": {
            "seedvr2": {
                "name": "SeedVR2",
                "description": "Temporal video restoration — upscales the sequence "
                               "as a sequence, so it does not flicker like per-frame models",
                "scales": [2, 4],
                "video_only": True,
                "available": seedvr2["available"],
                "missing": seedvr2["missing"],
                "hint": seedvr2["hint"],
                "weights_dir": seedvr2["weights_dir"],
                # Anything not yet downloaded is fetched on first use.
                "downloaded": seedvr2["downloaded"],
                "variants": {
                    key: {
                        "label": spec["label"],
                        "family": spec["family"],
                        "precision": spec["precision"],
                    }
                    for key, spec in seedvr2_backend.VARIANTS.items()
                },
                "memory_modes": ["auto"] + [r["name"] for r in seedvr2_backend.LADDER],
                "parameters": {
                    "variant": {"type": "enum", "default": seedvr2_backend.DEFAULT_VARIANT},
                    # 4n+1 lattice; the backend snaps anything else.
                    "frame_window": {"type": "int", "default": 5,
                                     "options": [5, 9, 13, 17, 21]},
                    "resolution_cap": {"type": "int", "default": 1920,
                                       "options": [1280, 1920, 2560, 3840]},
                    "memory_mode": {"type": "enum", "default": "auto"},
                    "seed": {"type": "int", "default": 42},
                }
            },
            "realesrgan": {
                "name": "Real-ESRGAN",
                "description": "AI-based photo-realistic upscaling (per-frame on video)",
                "scales": [2, 4, 8],
                "parameters": {
                    "denoise": {"type": "float", "default": 0.5, "min": 0, "max": 1},
                }
            },
            "lanczos": {
                "name": "Lanczos",
                "description": "Fast traditional upscaling (fallback)",
                "scales": [2, 4, 8],
                "parameters": {}
            }
        },
        "interpolation": {
            # Was RIFE; swapped to FILM. RIFEInterpolator still exists in
            # core/postprocessors.py but nothing routes to it.
            "film": {
                "name": "FILM",
                "description": "Frame Interpolation for Large Motion (Google)",
                "source_fps": [8, 12, 16, 24],
                "target_fps": [24, 30, 60],
                "parameters": {}
            }
        }
    }

# ============================================================================
# PreProcessors
# ============================================================================

class PreprocessRequest(BaseModel):
    image_path: str
    method: str  # 'canny', 'openpose', 'depth', 'normals', 'crypto'
    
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
    depth_process_res: Optional[int] = None    # None = use DA3 config default
    depth_process_res_method: Optional[str] = None

    # Normals parameters
    normals_method: str = "lotus"  # 'lotus' or 'from_depth'
    normals_depth_model: str = "da3_mono_large"  # from_depth only
    normals_space: str = "tangent"  # 'tangent', 'world', 'object'
    normals_flip_y: bool = False
    normals_flip_x: bool = False
    normals_intensity: float = 1.0
    normals_resolution: int = 1024  # Lotus: longest edge it runs at
    
    # Crypto/SAM parameters
    crypto_model: str = "sam2_hiera_large"
    crypto_max_objects: int = 50
    crypto_min_area: int = 500
    crypto_output_mode: str = "id_matte"  # 'id_matte', 'layers', 'both'


@app.post("/api/preprocess")
async def preprocess_image(request: PreprocessRequest):
    """
    Run a preprocessing method on an image
    
    Supported methods:
    - canny: Edge detection
    - openpose: Pose keypoints
    - depth: Depth estimation
    - normals: Surface normal maps
    - crypto: Instance segmentation / cryptomatte
    """
    
    try:
        # Resolve input path (handles URL paths from cache)
        input_path = resolve_input_path(request.image_path)
        
        if input_path is None:
            raise HTTPException(status_code=400, detail="No image path provided")
        
        if not input_path.exists():
            raise HTTPException(status_code=404, detail=f"Image not found: {request.image_path} (resolved to: {input_path})")
        
        print(f"\n{'='*60}", flush=True)
        print(f"Preprocessing: {request.method}", flush=True)
        print(f"Input (requested): {request.image_path}", flush=True)
        print(f"Input (resolved): {input_path}", flush=True)
        print(f"{'='*60}\n", flush=True)
        
        # Create generation directory in project cache
        gen_dir = get_generation_output_dir(f"preprocess_{request.method}")
        
        # Copy source image for reference
        import shutil
        shutil.copy(input_path, gen_dir / "source.png")
        
        # Generate output path
        output_path = gen_dir / "processed.png"
        
        # Run preprocessing based on method
        if request.method == "canny":
            result = preprocessor_manager.canny(
                image_path=input_path,
                output_path=output_path,
                low_threshold=request.low_threshold,
                high_threshold=request.high_threshold,
                invert=request.canny_invert,
                blur_kernel=request.blur_kernel,
            )
        
        elif request.method == "openpose":
            result = preprocessor_manager.openpose(
                image_path=input_path,
                output_path=output_path,
                detect_body=request.detect_body,
                detect_hand=request.detect_hand,
                detect_face=request.detect_face,
            )
        
        elif request.method == "depth":
            depth_model_map = {
                "midas_small":        DepthModel.MIDAS_SMALL,
                "midas_large":        DepthModel.MIDAS_LARGE,
                "depth_anything_v2":  DepthModel.DEPTH_ANYTHING_V2,
                "depth_anything_v3":  DepthModel.DEPTH_ANYTHING_V3,
                "da3_mono_large":     DepthModel.DA3_MONO_LARGE,
                "da3_metric_large":   DepthModel.DA3_METRIC_LARGE,
                "da3_base":   DepthModel.DA3_BASE,
                "da3_large":          DepthModel.DA3_LARGE,
                "da3_giant":          DepthModel.DA3_GIANT,
                "zoedepth":           DepthModel.ZOEDEPTH,
            }
            depth_model = depth_model_map.get(
                request.depth_model,
                DepthModel.DA3_MONO_LARGE,
            )
            result = preprocessor_manager.depth(
                image_path=input_path,
                output_path=output_path,
                model=depth_model,
                invert=request.depth_invert,
                normalize=request.depth_normalize,
                range_min=request.depth_range_min,
                range_max=request.depth_range_max,
                **{k: v for k, v in (
                    ("process_res", request.depth_process_res),
                    ("process_res_method", request.depth_process_res_method),
                ) if v is not None},
            )
        
        elif request.method == "normals":
            # Map strings to enums
            depth_model_map = {
                "midas_small": DepthModel.MIDAS_SMALL,
                "midas_large": DepthModel.MIDAS_LARGE,
                "depth_anything_v2": DepthModel.DEPTH_ANYTHING_V2,
                "depth_anything_v3": DepthModel.DEPTH_ANYTHING_V3,
                "da3_mono_large":     DepthModel.DA3_MONO_LARGE,
                "da3_metric_large":   DepthModel.DA3_METRIC_LARGE,
                "da3_base":   DepthModel.DA3_BASE,
                "da3_large":          DepthModel.DA3_LARGE,
                "da3_giant":          DepthModel.DA3_GIANT,
                "zoedepth": DepthModel.ZOEDEPTH,
            }
            
            normals_method = resolve_normals_method(request.normals_method)
            depth_model = depth_model_map.get(
                request.normals_depth_model,
                DepthModel.DA3_MONO_LARGE
            )
            
            result = preprocessor_manager.normals(
                image_path=input_path,
                output_path=output_path,
                method=normals_method,
                depth_model=depth_model,
                space=request.normals_space,
                flip_y=request.normals_flip_y,
                flip_x=request.normals_flip_x,
                intensity=request.normals_intensity,
                process_res=request.normals_resolution,
            )
        
        elif request.method == "crypto":
            # Map string to enum
            sam_model_map = {
                "sam2_hiera_tiny": SAMModel.TINY,
                "sam2_hiera_small": SAMModel.SMALL,
                "sam2_hiera_base_plus": SAMModel.BASE,
                "sam2_hiera_large": SAMModel.LARGE,
            }
            
            sam_model = sam_model_map.get(
                request.crypto_model,
                SAMModel.LARGE
            )
            
            result = preprocessor_manager.crypto(
                image_path=input_path,
                output_path=output_path,
                model=sam_model,
                max_objects=request.crypto_max_objects,
                min_area=request.crypto_min_area,
                output_mode=request.crypto_output_mode,
            )
        
        else:
            raise HTTPException(status_code=400, detail=f"Unknown method: {request.method}")
        
        # Save metadata
        save_generation_metadata(
            gen_dir=gen_dir,
            prompt=f"Preprocessor: {request.method}",
            model=request.method,
            seed=None,
            image_size=(0, 0),
            source_image=str(request.image_path),
            parameters=result.get("parameters", {}),
        )
        
        output_path = Path(result["output_path"])

        # Thumbnail for the history pane
        try:
            from PIL import Image
            with Image.open(output_path) as img:
                img.thumbnail((400, 400), Image.Resampling.LANCZOS)
                img.convert("RGB").save(gen_dir / "thumbnail.jpg", "JPEG", quality=85)
        except Exception as e:
            print(f"[Preprocess] Failed to generate thumbnail: {e}")

        # Convert output path to project-relative URL
        result["url"] = get_project_relative_url(output_path)
        
        # Clear preprocessor cache to free VRAM
        preprocessor_manager.clear_caches([request.method])
        clear_vram(full=True)
        
        return result
        
    except Exception as e:
        print(f"Preprocessing failed: {e}")
        import traceback
        traceback.print_exc()
        # Clear on error too
        preprocessor_manager.clear_caches([request.method])
        clear_vram(full=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/preprocess/models")
async def get_preprocessor_models():
    """Get available preprocessor models and their info"""
    return {
        "canny": {
            "name": "Canny Edge Detection",
            "description": "Clean edge detection using Canny algorithm",
            "parameters": {
                "low_threshold": {"type": "int", "default": 100, "min": 0, "max": 500},
                "high_threshold": {"type": "int", "default": 200, "min": 0, "max": 500},
                "invert": {"type": "bool", "default": False},
                "blur_kernel": {"type": "int", "default": 3, "min": 0, "max": 15, "step": 2},
            }
        },
        "openpose": {
            "name": "OpenPose",
            "description": "Human pose keypoint detection",
            "parameters": {
                "detect_body": {"type": "bool", "default": True},
                "detect_hand": {"type": "bool", "default": False},
                "detect_face": {"type": "bool", "default": False},
            }
        },
        "depth": {
            "name": "Depth Estimation",
            "description": "Monocular depth estimation for Z-depth AOV",
            "models": {
                "midas_small": "MiDaS Small (Fast)",
                "midas_large": "MiDaS Large (Balanced)",
                "depth_anything_v2": "Depth Anything V2 (SOTA)",
                "depth_anything_v3": "Depth Anything V3 (Latest)",
                "zoedepth": "ZoeDepth (Metric)",
            },
            "parameters": {
                "invert": {"type": "bool", "default": False},
                "normalize": {"type": "bool", "default": True},
                "range_min": {"type": "float", "default": 0.0, "min": 0.0, "max": 1.0},
                "range_max": {"type": "float", "default": 1.0, "min": 0.0, "max": 1.0},
            }
        },
        "normals": {
            "name": "Normal Map",
            "description": "Surface normal estimation for relighting",
            "methods": {
                "lotus": "Lotus-D (default, predicted from the image)",
                "from_depth": "From Depth (derived from a DA3 depth pass)",
            },
            "depth_models": {
                "midas_small": "MiDaS Small (Fast)",
                "midas_large": "MiDaS Large (Balanced)",
                "depth_anything_v2": "Depth Anything V2 (SOTA)",
                "depth_anything_v3": "Depth Anything V3 (Latest)",
                "zoedepth": "ZoeDepth (Metric)",
            },
            "parameters": {
                "space": {
                    "type": "select",
                    "default": "tangent",
                    "options": ["tangent", "world", "object"]
                },
                "flip_y": {"type": "bool", "default": False, "description": "Flip Y for DirectX convention"},
                "flip_x": {"type": "bool", "default": False},
                "intensity": {"type": "float", "default": 1.0, "min": 0.1, "max": 5.0, "description": "Relief strength; 1.0 = as estimated"},
                "resolution": {"type": "select", "default": 1024, "options": [768, 1024, 1536],
                               "description": "Lotus only: longest edge it runs at. 1536 adds detail but can invent facial features"},
            }
        },
        "crypto": {
            "name": "Cryptomatte",
            "description": "Instance segmentation for per-object mattes (uses SAM2)",
            "models": {
                "sam2_hiera_tiny": "SAM2 Tiny (Fast, ~39MB)",
                "sam2_hiera_small": "SAM2 Small (Balanced, ~46MB)",
                "sam2_hiera_base_plus": "SAM2 Base+ (Good, ~81MB)",
                "sam2_hiera_large": "SAM2 Large (Best, ~224MB)",
            },
            "parameters": {
                "max_objects": {"type": "int", "default": 50, "min": 1, "max": 200},
                "min_area": {"type": "int", "default": 500, "min": 100, "max": 10000, "description": "Minimum mask size in pixels"},
                "output_mode": {
                    "type": "select",
                    "default": "id_matte",
                    "options": ["id_matte", "layers", "both"],
                    "descriptions": {
                        "id_matte": "Single colored ID visualization",
                        "layers": "Individual mask files per object",
                        "both": "Both outputs"
                    }
                },
            }
        },
    }


@app.post("/api/preprocess/clear-cache")
async def clear_preprocessor_cache(models: Optional[List[str]] = None):
    """
    Clear preprocessor model caches to free VRAM
    
    Args:
        models: List of model types to clear ('depth', 'normals', 'crypto', 'openpose', 'canny')
               If None or empty, clears ALL cached models.
    
    Returns:
        Dict with VRAM stats after clearing
    """
    import torch
    
    try:
        # Clear specified or all caches
        preprocessor_manager.clear_caches(models if models else None)
        
        # Get VRAM stats
        if accel.is_accelerated():
            allocated = accel.memory_allocated() / (1024**3)
            reserved = accel.memory_reserved() / (1024**3)
            total = accel.total_memory() / (1024**3)
        else:
            allocated = reserved = total = 0
        
        return {
            "success": True,
            "cleared": models if models else ["all"],
            "vram": {
                "allocated_gb": round(allocated, 2),
                "reserved_gb": round(reserved, 2),
                "total_gb": round(total, 2),
                "free_gb": round(total - reserved, 2),
            }
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ============================================================================
# Layers (Batch AOV Generation)
# ============================================================================

class LayersRequest(BaseModel):
    """Request to generate multiple AOV layers from a single image"""
    image_path: str
    
    # Which layers to generate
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
    
    # Crypto settings
    crypto_model: str = "sam2_hiera_large"
    crypto_max_objects: int = 50
    crypto_min_area: int = 500
    crypto_mode: str = "auto"      # 'auto' (SAM2) or 'concepts' (SAM 3)
    crypto_concepts: str = ""      # comma-separated prompts for concepts mode


@app.post("/api/layers/generate")
async def generate_layers(request: LayersRequest):
    """
    Generate multiple AOV layers from a single source image
    
    Returns all requested layers in one call, useful for the Layers tab.
    """
    try:
        # Resolve input path
        input_path = resolve_input_path(request.image_path)
        
        if input_path is None:
            raise HTTPException(status_code=400, detail="No image path provided")
        
        if not input_path.exists():
            raise HTTPException(status_code=404, detail=f"Image not found: {request.image_path}")
        
        log.header("LAYERS GENERATION")
        log.info("Layers", f"Source: {input_path}")
        log.info("Layers", f"Requested: {[k for k, v in request.layers.items() if v]}")
        
        # Create generation directory
        gen_dir = get_generation_output_dir("layers")
        
        # Copy source image
        import shutil
        source_copy = gen_dir / "source.png"
        shutil.copy(input_path, source_copy)
        
        results = {
            "success": True,
            "source": get_project_relative_url(source_copy),
            "layers": {},
            "errors": {},
        }
        
        # Generate depth
        if request.layers.get("depth"):
            try:
                log.info("Layers", "Generating depth...")
                
                depth_model_map = {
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
                
                depth_result = preprocessor_manager.depth(
                    image_path=input_path,
                    output_path=gen_dir / "depth.png",
                    model=depth_model_map.get(request.depth_model, DepthModel.DA3_MONO_LARGE),
                    invert=request.depth_invert,
                    normalize=request.depth_normalize,
                    range_min=request.depth_range_min,
                    range_max=request.depth_range_max,
                )
                
                results["layers"]["depth"] = {
                    "url": get_project_relative_url(Path(depth_result["output_path"])),
                    "path": depth_result["output_path"],
                    "model": depth_result.get("model", request.depth_model),
                }
                log.success("Layers", "Depth complete")
                
            except Exception as e:
                log.error("Layers", f"Depth failed: {e}")
                results["errors"]["depth"] = str(e)
        
        # Generate normals
        if request.layers.get("normals"):
            try:
                normals_method = resolve_normals_method(request.normals_method)
                log.info("Layers", f"Generating normals ({normals_method.value})...")
                
                depth_model_map = {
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
                
                normals_result = preprocessor_manager.normals(
                    image_path=input_path,
                    output_path=gen_dir / "normals.png",
                    method=normals_method,
                    depth_model=depth_model_map.get(request.normals_depth_model, DepthModel.DA3_MONO_LARGE),
                    space=request.normals_space,
                    flip_y=request.normals_flip_y,
                    intensity=request.normals_intensity,
                    fov_deg=request.normals_fov_deg,
                    process_res=request.normals_resolution,
                )
                
                results["layers"]["normals"] = {
                    "url": get_project_relative_url(Path(normals_result["output_path"])),
                    "path": normals_result["output_path"],
                    "method": normals_result.get("estimation", request.normals_method),
                }
                log.success("Layers", "Normals complete")
                
            except Exception as e:
                log.error("Layers", f"Normals failed: {e}")
                results["errors"]["normals"] = str(e)
        
        # Generate cryptomatte
        if request.layers.get("crypto"):
            try:
                log.info("Layers", "Generating cryptomatte...")
                
                sam_model_map = {
                    "sam2_hiera_tiny": SAMModel.TINY,
                    "sam2_hiera_small": SAMModel.SMALL,
                    "sam2_hiera_base_plus": SAMModel.BASE,
                    "sam2_hiera_large": SAMModel.LARGE,
                }
                
                if request.crypto_mode == "concepts":
                    from core.preprocessors.crypto import CryptoPreprocessor
                    cp = CryptoPreprocessor(model_size=sam_model_map.get(request.crypto_model, SAMModel.LARGE))
                    try:
                        crypto_result = cp.process_concepts_image(
                            input_path, gen_dir / "crypto.png", request.crypto_concepts
                        )
                    finally:
                        cp.unload()
                else:
                    crypto_result = preprocessor_manager.crypto(
                        image_path=input_path,
                        output_path=gen_dir / "crypto.png",
                        model=sam_model_map.get(request.crypto_model, SAMModel.LARGE),
                        max_objects=request.crypto_max_objects,
                        min_area=request.crypto_min_area,
                        output_mode="id_matte",
                    )
                
                results["layers"]["crypto"] = {
                    "url": get_project_relative_url(Path(crypto_result["output_path"])),
                    "path": crypto_result["output_path"],
                    "num_objects": crypto_result.get("num_objects", 0),
                }
                log.success("Layers", f"Cryptomatte complete ({crypto_result.get('num_objects', 0)} objects)")
                
            except Exception as e:
                log.error("Layers", f"Cryptomatte failed: {e}")
                results["errors"]["crypto"] = str(e)
        
        # Save metadata
        save_generation_metadata(
            gen_dir=gen_dir,
            prompt=f"Layers: {', '.join(results['layers'].keys())}",
            model="layers",
            seed=None,
            image_size=(0, 0),
            source_image=str(request.image_path),
            parameters={
                "layers": request.layers,
                "generated": list(results["layers"].keys()),
                "errors": list(results["errors"].keys()),
            },
        )
        
        log.success("Layers", f"Generated {len(results['layers'])} layers")
        
        return results
        
    except Exception as e:
        log.exception("Layers", e)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/layers/capabilities")
async def get_layers_capabilities():
    """Get available layer types and their requirements"""
    return {
        "layers": {
            "depth": {
                "name": "Depth (Z)",
                "description": "Distance from camera for DOF/fog effects",
                "available": True,
                "requirements": ["Depth Anything V2 or MiDaS"],
            },
            "normals": {
                "name": "Normals",
                "description": "Surface orientation for relighting",
                "available": True,
                "requirements": ["Depth-Anything-3 depth model"],
            },
            "crypto": {
                "name": "Cryptomatte",
                "description": "Per-object ID masks for selection",
                "available": True,
                "requirements": ["SAM2 model checkpoint"],
            },
        },
        "export_formats": ["png", "exr"],
    }

# ============================================================================
# Export Endpoints
# ============================================================================

class ExportEXRRequest(BaseModel):
    """Request to export layers to EXR"""
    layers: Dict[str, Optional[str]]  # layer_name -> image_path (can be None)
    
    # EXR settings
    bit_depth: int = 32  # 16 or 32
    compression: str = "ZIP"
    # Output colour space. 'Linear' and 'sRGB' are the original values and keep
    # working; the rest come from core.color_management.TARGETS and need OCIO.
    # Widened rather than renamed so saved project state still loads.
    color_space: str = "Linear"

    # Export mode
    multi_layer: bool = True  # Single multi-layer EXR
    single_files: bool = False  # Also export individual EXRs
    
    # True latent export (bypasses MP4/PNG lossy compression)
    use_latent: bool = False  # Auto-use latent.safetensors if available
    # Bracketed decode. Defaults for the numeric fields live in exr_exporter
    # (BRACKET_SCALES / BRACKET_SIGMAS / BRACKET_SEED / BRACKET_FUSION) — None
    # here means "use those", so the two do not drift apart again.
    bracketed_latent: bool = False       # fuse scale-perturbed latent decodes
    bracket_scales: Optional[List[float]] = None
    noise_bracketed_latent: bool = False  # fuse noise-perturbed latent decodes
    noise_bracket_sigmas: Optional[List[float]] = None
    bracket_fusion: Optional[str] = None  # mertens | debevec | average
    bracket_seed: Optional[int] = None    # noise-bracket RNG seed
    # Tiled VAE decode: fits on the GPU instead of falling back to CPU, but
    # seams can show when black levels are lifted. Off keeps the old behaviour.
    tiled_decode: bool = False

    # Output naming and location
    filename: Optional[str] = None  # Custom filename (without extension)
    export_path: Optional[str] = None  # Custom save directory (empty = use project cache)

class EXRSequenceExportRequest(BaseModel):
    """EXR sequence export request (LATENT-ONLY VERSION)"""
    
    # Original generation info (where latents live)
    generation_path: Optional[str] = None  # Path to original generation output
    beauty_latent: Optional[str] = None     # Or direct path to latent file
    
    # AOV layers (processed cache)
    aov_layers: Dict[str, Optional[str]] = {}  # {depth, normals, crypto}
    
    # Export settings
    export_path: Optional[str] = None
    filename: str = "export"
    filename_pattern: Optional[str] = None
    bit_depth: int = 32
    compression: str = "ZIP"
    # Same values and same default as the still path. This field did not exist
    # before — the sequence path always exported linear — so the default has to
    # stay 'Linear' or every existing sequence export silently changes.
    color_space: str = "Linear"
    start_frame: int = 1001
    model_type: str = "auto"
    bracketed_latent: bool = False
    bracket_scales: Optional[List[float]] = None
    noise_bracketed_latent: bool = False
    noise_bracket_sigmas: Optional[List[float]] = None
    bracket_fusion: Optional[str] = None  # mertens | debevec | average
    bracket_seed: Optional[int] = None
    tiled_decode: bool = False  # see ExportEXRRequest


@app.post("/api/export/exr")
async def export_to_exr(request: ExportEXRRequest):
    """
    Export AOV layers to EXR file(s)
    
    Creates:
    - Multi-layer EXR with all AOVs (if multi_layer=True)
    - Individual EXR files per layer (if single_files=True)
    
    If use_latent=True and latent.safetensors exists alongside the beauty layer,
    uses true latent-to-EXR path (bypasses lossy PNG/MP4 compression).
    
    If export_path is provided, saves directly to that location.
    Otherwise saves to project cache.
    """
    try:
        log.header("EXR EXPORT")
        log.info("Export", f"Layers: {list(request.layers.keys())}")
        log.info("Export", f"Bit Depth: {request.bit_depth}")
        log.info("Export", f"Compression: {request.compression}")
        log.info("Export", f"Use Latent: {request.use_latent}")
        
        # Import exporter
        from core.exr_exporter import EXRExporter
        
        # Determine output location
        custom_export = bool(request.export_path)
        
        if custom_export:
            # Use custom export path
            export_dir = Path(request.export_path)
            if not export_dir.exists():
                export_dir.mkdir(parents=True, exist_ok=True)
            gen_dir = export_dir  # For metadata
            log.info("Export", f"Custom export path: {export_dir}")
        else:
            # Use project cache
            gen_dir = get_generation_output_dir("export_exr")
            export_dir = gen_dir
            log.info("Export", f"Cache path: {gen_dir}")
        
        # Resolve layer paths
        resolved_layers = {}
        latent_path = None
        
        for layer_name, layer_path in request.layers.items():
            if layer_path is None:
                continue
            
            resolved_path = resolve_input_path(layer_path)
            if resolved_path and resolved_path.exists():
                resolved_layers[layer_name] = str(resolved_path)
                log.info("Export", f"  {layer_name}: {resolved_path.name}")
                
                # Find latent file alongside beauty layer.
                # Image pipeline saves: {image_dir}/latents/{stem}.latent.pt
                # Video pipeline saves: {image_dir}/latent.safetensors
                if layer_name == 'beauty' and request.use_latent:
                    latent_candidates = [
                        resolved_path.parent / "latents" / f"{resolved_path.stem}.latent.pt",
                        resolved_path.parent / "latent.safetensors",
                        resolved_path.parent / "latent.pt",
                    ]
                    for candidate in latent_candidates:
                        if candidate.exists():
                            latent_path = candidate
                            log.info("Export", f"  Found latent: {latent_path.name}")
                            break
            else:
                log.warning("Export", f"  {layer_name}: not found ({layer_path})")
        
        if not resolved_layers:
            raise HTTPException(status_code=400, detail="No valid layers to export")

        # A beauty that came out of SDR -> HDR (its preview PNG, or the
        # source.png a Layers run copied from it) has the pass's float EXR
        # behind it. Use that: the PNG is an 8-bit tone-map capped at 1.0.
        # Same lookup as the sequence export, so a latent still wins when the
        # beauty's own folder has one.
        beauty_source = "latent" if latent_path else "png"
        beauty_in = resolved_layers.get('beauty')
        if beauty_in and Path(beauty_in).suffix.lower() == '.exr':
            beauty_source = "exr"
        elif beauty_in and not latent_path:
            kind, found = _find_sequence_beauty(Path(beauty_in).parent)
            if kind == "exr" and Path(found).is_file():
                resolved_layers['beauty'] = str(found)
                beauty_source = "hdr_exr"
                log.info("Export", f"  beauty: SDR → HDR float EXR {found.parent.name}/{found.name} "
                                   f"(in place of {Path(beauty_in).name})")

        exporter = EXRExporter()
        results = {"success": True, "outputs": {}}

        # Only forward the bracket knobs the caller actually set — omitting one
        # lets the exporter's own BRACKET_* default apply, so the defaults are
        # defined in exactly one place. (`is not None`, not truthiness: seed 0
        # and an empty scale list are both meaningful answers.)
        bracket_kwargs = {
            k: v for k, v in (
                ("scales", request.bracket_scales),
                ("sigmas", request.noise_bracket_sigmas),
                ("fusion", request.bracket_fusion),
                ("seed", request.bracket_seed),
            ) if v is not None
        }
        
        # Determine filename
        base_filename = request.filename or "export"
        
        # Export multi-layer EXR
        if request.multi_layer:
            output_path = export_dir / f"{base_filename}.exr"
            
            # Check if we can use true latent export (beauty layer only for now)
            if not latent_path:
                log.info("Export", "No latent found — using PNG path")
            elif len(resolved_layers) > 1:
                log.info("Export", f"Multiple layers ({list(resolved_layers.keys())}) — latent only supports beauty-only export, using PNG path")
            if latent_path and 'beauty' in resolved_layers and len(resolved_layers) == 1:
                # TRUE LATENT PATH - bypasses PNG entirely
                decode_mode = "noise-bracketed" if request.noise_bracketed_latent else ("bracketed" if request.bracketed_latent else "standard")
                log.info("Export", f"TRUE LATENT path | latent={latent_path.name} | decode={decode_mode} | tiled={request.tiled_decode} | brackets={bracket_kwargs or 'defaults'}")
                try:
                    result = exporter.export_from_latent(
                        latent_path=latent_path,
                        output_path=output_path,
                        backend=generation_backend,
                        # The latent records which model made it; hardcoding
                        # qwen_image here decoded FLUX.2 and Krea-2 latents
                        # with the wrong VAE.
                        model_type="auto",
                        bit_depth=request.bit_depth,
                        compression=request.compression,
                        color_space=request.color_space,
                        bracketed=request.bracketed_latent,
                        noise_bracketed=request.noise_bracketed_latent,
                        tiled=request.tiled_decode,
                        **bracket_kwargs,
                    )
                    result["is_true_latent"] = True
                    log.success("Export", f"TRUE LATENT EXR: {output_path}")
                except Exception as e:
                    import traceback
                    log.warning("Export", f"Latent export failed, falling back to PNG: {e}\n{traceback.format_exc()}")
                    result = exporter.export_multilayer(
                        layers=resolved_layers,
                        output_path=output_path,
                        bit_depth=request.bit_depth,
                        compression=request.compression,
                        color_space=request.color_space,
                    )
                    result["is_true_latent"] = False
            else:
                # Standard PNG path (multiple layers or no latent)
                if latent_path and len(resolved_layers) > 1:
                    log.info("Export", "Multiple layers - using PNG path (latent only supports beauty)")
                
                result = exporter.export_multilayer(
                    layers=resolved_layers,
                    output_path=output_path,
                    bit_depth=request.bit_depth,
                    compression=request.compression,
                    color_space=request.color_space,
                )
                result["is_true_latent"] = False
            
            result["url"] = get_project_relative_url(output_path) if not custom_export else None
            result["saved_path"] = str(output_path)
            results["multi_layer"] = result
            log.success("Export", f"Multi-layer EXR: {output_path}")
        
        # Export single-layer EXRs
        if request.single_files:
            if custom_export:
                singles_dir = export_dir
            else:
                singles_dir = gen_dir / "single_layers"
                singles_dir.mkdir(exist_ok=True)
            
            single_results = exporter.export_single_layers(
                layers=resolved_layers,
                output_dir=singles_dir,
                bit_depth=request.bit_depth,
                compression=request.compression,
                color_space=request.color_space,
                filename_prefix=base_filename + "_" if custom_export else "",
            )
            
            # Add URLs to results
            for layer_name, layer_result in single_results.items():
                if not custom_export:
                    layer_result["url"] = get_project_relative_url(Path(layer_result["output_path"]))
                layer_result["saved_path"] = layer_result["output_path"]
            
            results["single_layers"] = single_results
            log.success("Export", f"Single-layer EXRs: {list(single_results.keys())}")
        
        # Add summary info
        results["saved_path"] = str(export_dir / f"{base_filename}.exr") if request.multi_layer else str(export_dir)
        results["custom_export"] = custom_export
        results["used_latent"] = results.get("multi_layer", {}).get("is_true_latent", False)
        results["beauty_source"] = (
            "latent" if results["used_latent"]
            else beauty_source if beauty_source in ("hdr_exr", "exr")
            else "png" if 'beauty' in resolved_layers else None)

        # What the transform actually did, including any fallback — a
        # wrong-looking EXR three weeks later needs to be traceable to the
        # config that produced it.
        color_result = results.get("multi_layer", {}).get("color") or {}
        results["color"] = color_result
        if color_result.get("warning"):
            results["warning"] = color_result["warning"]
            log.warning("Export", color_result["warning"])

        # Save metadata (only in project cache)
        if not custom_export:
            save_generation_metadata(
                gen_dir=gen_dir,
                prompt=f"EXR Export ({len(resolved_layers)} layers)",
                model="exr_export",
                seed=None,
                image_size=(0, 0),
                source_image=None,
                parameters={
                    "layers": list(resolved_layers.keys()),
                    "bit_depth": request.bit_depth,
                    "compression": request.compression,
                    "color_space": request.color_space,
                    "color": color_result,
                    "filename": base_filename,
                    "used_latent": results["used_latent"],
                    "beauty_source": results["beauty_source"],
                },
            )
        
        log.success("Export", "EXR export complete")
        
        return results
        
    except Exception as e:
        log.exception("Export", e)
        raise HTTPException(status_code=500, detail=str(e))

def _find_sequence_beauty(gen_path: Path):
    """
    Where a sequence export's beauty comes from, for a generation folder.

    Returns ("latent", file), ("exr", folder or file), or (None, [dirs checked]).

    A latent is the normal case. Footage that went through SDR -> HDR has no
    latent at all — but it has something better: the HDR pass's own float EXR
    (hdr_<space>_exr/ for video, a single hdr_<space>.exr for a still;
    scene-linear ACEScg by default). The still export uses this lookup too. A Layers run
    on that footage copies no latents (there are none), so follow it back to
    its source: the source.* link it leaves, then metadata.json's source_image.
    The HDR metadata's exr_dir isn't trusted — a pod run records the pod's
    path — so the folder is found by looking.
    """
    from core.exr_exporter import find_hdr_beauty

    def check(d: Path):
        latent_dir = d / "latents"
        if latent_dir.is_dir():
            latents = sorted(latent_dir.glob("*.latent.pt"))
            if latents:
                return ("latent", latents[0])
        hdr = find_hdr_beauty(d)
        return ("exr", hdr) if hdr is not None else None

    candidates = [gen_path]
    for src in sorted(gen_path.glob("source.*")):
        if src.name.endswith(".thumb.jpg"):
            continue
        try:
            candidates.append(src.resolve().parent)
        except OSError:
            pass
    meta_file = gen_path / "metadata.json"
    if meta_file.exists():
        try:
            src_image = json.loads(meta_file.read_text()).get("source_image")
            resolved = resolve_input_path(src_image) if src_image else None
            if resolved is not None:
                candidates.append(resolved if resolved.is_dir() else resolved.parent)
        except Exception:
            pass

    checked, seen = [], set()
    for d in candidates:
        if d in seen or not d.is_dir():
            continue
        seen.add(d)
        checked.append(str(d))
        found = check(d)
        if found:
            return found
    return (None, checked)


@app.post("/api/export/exr-sequence")
async def export_exr_sequence(request: EXRSequenceExportRequest):
    """
    Export multilayer EXR sequence.

    Beauty: a latent (decoded losslessly), or — for footage with no latent,
    such as SDR -> HDR output — that pass's own float EXR sequence. Never an
    MP4. AOVs should have raw .npy files (MP4 is the lossy fallback).
    """
    try:
        log.header("EXR SEQUENCE EXPORT")
        
        from core.exr_exporter import EXRExporter
        
        # Determine output location
        custom_export = bool(request.export_path)
        
        if custom_export:
            export_dir = Path(request.export_path)
            if not export_dir.exists():
                export_dir.mkdir(parents=True, exist_ok=True)
            log.info("SeqExport", f"Custom export path: {export_dir}")
        else:
            export_dir = get_generation_output_dir("export_exr_seq")
            log.info("SeqExport", f"Cache path: {export_dir}")
        
        # Find the beauty: a latent, or an HDR EXR sequence
        beauty_latent = None
        beauty_frames_dir = None
        
        if request.beauty_latent:
            # Direct latent path provided - resolve URL paths
            resolved = resolve_input_path(request.beauty_latent)
            beauty_latent = resolved or Path(request.beauty_latent)
            if not beauty_latent.exists():
                raise HTTPException(
                    status_code=400,
                    detail=f"Beauty latent not found: {request.beauty_latent}"
                )
        elif request.generation_path:
            # Find latent in generation directory
            # Resolve URL-style paths (api/project/cache/...) to absolute paths
            resolved_gen = resolve_input_path(request.generation_path)
            if resolved_gen is None:
                raise HTTPException(
                    status_code=400,
                    detail=f"Could not resolve generation path: {request.generation_path}"
                )
            # If resolved to a file, use its parent directory
            gen_path = resolved_gen if resolved_gen.is_dir() else resolved_gen.parent
            kind, found = _find_sequence_beauty(gen_path)
            if kind == "latent":
                beauty_latent = found
            elif kind == "exr":
                beauty_frames_dir = found
            else:
                raise HTTPException(
                    status_code=400,
                    detail=("No beauty source found: no latents/ and no HDR EXR sequence "
                            "(hdr_*_exr/) in " + ", ".join(found or [str(gen_path)])),
                )
        else:
            raise HTTPException(
                status_code=400,
                detail="Must provide either beauty_latent or generation_path"
            )
        
        if beauty_frames_dir is not None:
            log.info("SeqExport", f"Beauty: HDR EXR sequence {beauty_frames_dir} (no latent)")
            if request.bracketed_latent or request.noise_bracketed_latent:
                log.warning("SeqExport", "Bracketed decode ignored — the beauty is already HDR EXR")
        else:
            log.info("SeqExport", f"Beauty Latent: {beauty_latent}")
        
        # Resolve AOV layer paths
        resolved_aovs = {}
        
        for layer_name, layer_path in request.aov_layers.items():
            if layer_path is None:
                continue
            
            resolved_path = resolve_input_path(layer_path)
            if resolved_path and resolved_path.exists():
                resolved_aovs[layer_name] = str(resolved_path)
                
                # Check for raw .npy
                raw_path = resolved_path.parent / f"{resolved_path.stem}_raw.npy"
                if raw_path.exists():
                    log.info("SeqExport", f"  {layer_name}: {resolved_path.name} (with raw .npy)")
                else:
                    log.warning("SeqExport", f"  {layer_name}: {resolved_path.name} (NO raw .npy - using MP4!)")
            else:
                log.warning("SeqExport", f"  {layer_name}: not found ({layer_path})")
        
        # Build filename pattern
        base_filename = request.filename or "export"
        filename_pattern = request.filename_pattern or f"{base_filename}.{{frame:04d}}.exr"
        
        # Export using LATENT-ONLY API (working version)
        exporter = EXRExporter()

        # See the matching block in export_to_exr — unset knobs fall through to
        # the exporter's BRACKET_* defaults rather than being restated here.
        bracket_kwargs = {
            k: v for k, v in (
                ("scales", request.bracket_scales),
                ("sigmas", request.noise_bracket_sigmas),
                ("fusion", request.bracket_fusion),
                ("seed", request.bracket_seed),
            ) if v is not None
        }
        if request.bracketed_latent or request.noise_bracketed_latent:
            mode = "noise-bracketed" if request.noise_bracketed_latent else "bracketed"
            log.info("SeqExport", f"decode={mode} | brackets={bracket_kwargs or 'defaults'}")
        if request.tiled_decode:
            log.info("SeqExport", "tiled VAE decode")

        result = exporter.export_video_sequence(
            beauty_latent=beauty_latent,
            aov_layers=resolved_aovs,
            backend=generation_backend,
            output_dir=export_dir,
            filename_pattern=filename_pattern,
            bit_depth=request.bit_depth,
            compression=request.compression,
            color_space=request.color_space,
            start_frame=request.start_frame,
            model_type=request.model_type,
            bracketed=request.bracketed_latent,
            noise_bracketed=request.noise_bracketed_latent,
            tiled=request.tiled_decode,
            beauty_frames_dir=beauty_frames_dir,
            **bracket_kwargs,
        )

        log.success("SeqExport", f"Exported {result['frame_count']} frames "
                                 f"({'HDR EXR' if beauty_frames_dir else 'latent'} beauty)")

        color_result = result.get("color") or {}
        if color_result.get("warning"):
            log.warning("SeqExport", color_result["warning"])

        return {
            "success": True,
            "output_dir": str(export_dir),
            "frame_count": result["frame_count"],
            "start_frame": result.get("start_frame", request.start_frame),
            "end_frame": result.get("end_frame"),
            "total_size_mb": result.get("total_size_mb"),
            "filename_pattern": filename_pattern,
            "layers_included": result.get("layers_included"),
            "custom_export": custom_export,
            "used_latent": beauty_frames_dir is None,
            "beauty_source": "hdr_exr" if beauty_frames_dir is not None else "latent",
            "color": color_result,
            "warning": color_result.get("warning"),
        }
        
    except HTTPException:
        raise
    except Exception as e:
        log.error("SeqExport", f"Export failed: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/export/beauty-source")
async def get_export_beauty_source(generation_path: str):
    """
    What a sequence export would use as its beauty, without exporting.

    The Export tab asks this when its layers change, so an ACEScg HDR pass can
    default to an ACEScg target — a straight passthrough — instead of the
    saved default (usually Linear Rec.709), which would run the AP1 -> 709
    matrix on footage that is already in the working space. Same lookup and
    same header sniff as the export itself, so the two cannot disagree.
    """
    resolved = resolve_input_path(generation_path)
    if resolved is None or not resolved.exists():
        return {"kind": None, "colorspace": None}
    gen_path = resolved if resolved.is_dir() else resolved.parent
    kind, found = _find_sequence_beauty(gen_path)
    if kind == "latent":
        return {"kind": "latent", "colorspace": "scene_linear"}
    if kind != "exr":
        return {"kind": None, "colorspace": None}

    from core.exr_exporter import EXRBeautySequence
    from core.color_management import ACESCG_LINEAR
    try:
        seq = EXRBeautySequence(found)
    except Exception as e:
        log.warning("SeqExport", f"Beauty probe failed on {found}: {e}")
        return {"kind": None, "colorspace": None}
    space = ("acescct" if seq.decode_acescct
             else "acescg" if seq.source == ACESCG_LINEAR
             else "srgb_linear")
    return {
        "kind": "exr",
        "colorspace": space,
        "is_aces": space in ("acescg", "acescct"),
        "label": seq.colorspace_label,
        "frame_count": len(seq),
        "folder": found.name,
    }


@app.get("/api/export/capabilities")
async def get_export_capabilities():
    """Get available export formats and options"""
    
    # Check for OpenEXR
    try:
        import OpenEXR
        has_openexr = True
    except ImportError:
        has_openexr = False

    # Colour spaces are probed against the loaded OCIO config rather than
    # listed statically — an arbitrary facility config may not define ACEScg
    # under any name we know, and a target that cannot be delivered should
    # never appear in the dropdown.
    from core.color_management import available_targets, status as ocio_status
    color_spaces = available_targets()
    ocio = ocio_status()

    return {
        "exr": {
            "available": has_openexr,
            "bit_depths": [16, 32],
            "compressions": [
                {"value": "ZIP", "name": "ZIP (Lossless, Recommended)"},
                {"value": "PIZ", "name": "PIZ (Lossless, Wavelet)"},
                {"value": "PXR24", "name": "PXR24 (Lossy, 24-bit)"},
                {"value": "B44", "name": "B44 (Lossy, Fast)"},
                {"value": "DWAA", "name": "DWAA (Lossy, Small)"},
                {"value": "NONE", "name": "None (Uncompressed)"},
            ],
            "color_spaces": color_spaces,
            "ocio": ocio,
            "missing_dependency": None if has_openexr else "pip install OpenEXR --break-system-packages",
        },
        "png": {
            "available": True,
            "bit_depths": [8, 16],
        },
        "jpg": {
            "available": True,
            "quality_range": [50, 100],
        },
    }

# ============================================================================
# Video Endpoints
# ============================================================================

# File browser routes (native dialogs)
setup_file_browser_routes(app, log)

# Video processing routes
setup_video_routes(
    app=app,
    preprocessor_manager=preprocessor_manager,
    postprocessor_manager=postprocessor_manager,
    resolve_input_path=resolve_input_path,
    get_generation_output_dir=get_generation_output_dir,
    get_project_relative_url=get_project_relative_url,
    save_generation_metadata=save_generation_metadata,
    DepthModel=DepthModel,
    NormalsMethod=NormalsMethod,
    SAMModel=SAMModel,
    log=log,
    clear_vram=clear_vram,
    cleanup_failed_generation=cleanup_failed_generation,
    active_generations=active_generations,
)

# LLM / Ollama routes (image describe; prompt construction later)
setup_llm_routes(app, resolve_input_path=resolve_input_path, log=log, config_dir=CONFIG_DIR)

# Storyboard manifest routes (project-level shot list + live globals)
setup_storyboard_routes(app)

# ============================================================================
# Layer Stack Endpoints
# ============================================================================


# [LAYER STACK DISABLED]
# initialize_layer_endpoints(generation_backend, CACHE_ROOT)
# setup_layer_routes(app)

# ============================================================================
# LoRA Dataset Builder
# ============================================================================

setup_dataset_routes(
    app=app,
    generation_backend=generation_backend,
    datasets_root=OUTPUT_ROOT / "lora_datasets",
    defaults=DEFAULTS,
    resolve_input_path=resolve_input_path,
)

# ============================================================================
# LoRA Training (Utilities → LoRA Training)
# ============================================================================

from lora_training_endpoints import setup_training_routes


def _gpu_busy_reason() -> Optional[str]:
    """Why LoRA training must not start right now, or None."""
    running = [g for g in active_generations.values()
               if g.get("status") == "running" and g.get("slot") != "pod"]
    if running:
        return f"{len(running)} generation(s) running — wait for them to finish"
    from lora_dataset_manager import dataset_jobs
    if any(j.get("status") == "running" and not j.get("remote") for j in dataset_jobs.values()):
        return "a LoRA Dataset Builder job is running"
    return None


setup_training_routes(
    app,
    generation_backend=generation_backend,
    evict_gpu=_evict_all_models,
    gpu_busy=_gpu_busy_reason,
    output_root=OUTPUT_ROOT,
    config_dir=CONFIG_DIR,
    defaults=DEFAULTS,
    log=lambda msg: print(msg, flush=True),
)

from blender_endpoints import setup_blender_routes
setup_blender_routes(app)

from dammit_link import setup_dammit_routes
setup_dammit_routes(app, resolve_input_path=resolve_input_path, get_cache_root=get_cache_root)

from photocraft_endpoints import setup_photocraft_routes
setup_photocraft_routes(
    app,
    preprocessor_manager=preprocessor_manager,
    DepthModel=DepthModel,
    resolve_input_path=resolve_input_path,
    active_generations=active_generations,
    clear_vram=clear_vram,
    defaults=DEFAULTS,
    log=log,
)

# The PhotoCraft panel (photocraft_session.py) runs generations itself, from a
# worker thread, so a key pressed in PhotoCraft works with no browser open.
_MAIN_LOOP: Optional[asyncio.AbstractEventLoop] = None


async def _start_image_generation(payload: dict) -> str:
    request = ImageGenerationRequest(**payload)
    generation_id = await _register_image_generation(request)
    job_slots.launch(generation_id, run_image_generation(generation_id, request))
    return generation_id


def _start_image_generation_from_thread(payload: dict) -> str:
    if _MAIN_LOOP is None:
        raise RuntimeError("The server's event loop is not running yet")
    return asyncio.run_coroutine_threadsafe(_start_image_generation(payload), _MAIN_LOOP).result(
        timeout=job_slots.STOP_WAIT + 15)


from photocraft_session import setup_photocraft_session
setup_photocraft_session(
    app,
    start_generation=_start_image_generation_from_thread,
    active_generations=active_generations,
    model_supports=lambda model: generation_backend.get_model_entry(model).get("supports", []),
    gpu_blocked=lambda: gpu_lease.blocks("POST", "/api/generate/image"),
)

# ============================================================================
# Generic Task System
# ============================================================================
# Enables ANY processing operation (preprocess, upscale, interpolate, layers,
# export) to run as a tracked background task with:
#   - Real-time console output capture (stdout + stderr)
#   - SSE progress streaming via /api/progress/{generation_id}
#   - Frontend modal integration via useGeneration + GenerationModal
# ============================================================================

import sys as _sys
import re as _re

# Module-level originals — set once, never wrapped
_real_stdout = _sys.stdout
_real_stderr = _sys.stderr
_capture_active = False

# Strips ALL ANSI escape sequences (colors, cursor moves, clear line, etc.)
_ansi_re = _re.compile(r'\033\[[0-9;]*[A-Za-z]|\033\].*?\007')

# Shared dedup state across both stdout and stderr TeeStreams
# This prevents the same progress line appearing twice when DiffSynth
# writes to both streams (tqdm→stderr, print→stdout)
_last_captured_line = None


class _TeeStream:
    """Stream wrapper that writes to both the original stream and the generation log."""

    def __init__(self, original, level="info"):
        self.original = original
        self.level = level
        self._line_buffer = ""

    @staticmethod
    def _clean(text):
        """Strip ANSI escapes and control chars."""
        return _ansi_re.sub("", text).replace("\r", "").strip()

    def write(self, text):
        global _last_captured_line
        # Always write to the real terminal
        self.original.write(text)
        if not text or job_slots.is_uncaptured():
            return

        self._line_buffer += text

        # Flush complete lines
        while "\n" in self._line_buffer:
            line, self._line_buffer = self._line_buffer.split("\n", 1)
            cleaned = self._clean(line)
            if cleaned and cleaned != _last_captured_line:
                _append_to_generation_log(cleaned, self.level)
                _last_captured_line = cleaned

        # Handle \r (tqdm / progress bars) — emit only the latest segment
        if "\r" in self._line_buffer:
            parts = self._line_buffer.split("\r")
            self._line_buffer = parts[-1]
            latest = self._clean(parts[-1])
            if latest and latest != _last_captured_line:
                _append_to_generation_log(latest, "progress")
                _last_captured_line = latest

    def flush(self):
        global _last_captured_line
        if self._line_buffer.strip():
            cleaned = self._clean(self._line_buffer)
            if cleaned and cleaned != _last_captured_line:
                _append_to_generation_log(cleaned, self.level)
                _last_captured_line = cleaned
            self._line_buffer = ""
        self.original.flush()

    # Delegate everything else so libraries don't crash
    def fileno(self):
        return self.original.fileno()

    def isatty(self):
        return getattr(self.original, "isatty", lambda: False)()

    def readable(self):
        return False

    def writable(self):
        return True

    def seekable(self):
        return False


class _OutputCapture:
    """Context manager that tees stdout/stderr into the generation console_log.
    
    Uses module-level originals to prevent nesting — calling start() twice
    always wraps the REAL streams, never a previous _TeeStream.
    """

    def start(self):
        global _capture_active, _last_captured_line
        _capture_active = True
        _last_captured_line = None
        _sys.stdout = _TeeStream(_real_stdout, level="info")
        _sys.stderr = _TeeStream(_real_stderr, level="warning")

    def stop(self):
        global _capture_active, _last_captured_line
        if isinstance(_sys.stdout, _TeeStream):
            _sys.stdout.flush()
        if isinstance(_sys.stderr, _TeeStream):
            _sys.stderr.flush()
        _sys.stdout = _real_stdout
        _sys.stderr = _real_stderr
        _capture_active = False
        _last_captured_line = None


# ---------------------------------------------------------------------------
# Task request model
# ---------------------------------------------------------------------------

# Tasks that can run on a pod. Each publishes its output folder on the job
# record (gen_dir), which is what the bridge brings back.
REMOTE_TASKS = {"hdr_video", "upscale_video"}


class TaskRequest(BaseModel):
    """Generic task request — task_type + arbitrary payload dict."""
    task_type: str
    payload: dict = {}
    remote: bool = False   # run on the connected pod (only REMOTE_TASKS)


# ---------------------------------------------------------------------------
# Endpoint
# ---------------------------------------------------------------------------

@app.post("/api/task/start")
async def start_task(request: TaskRequest):
    """
    Start any processing operation as a tracked background task.
    Returns a generation_id — poll via GET /api/progress/{generation_id}.

    Supported task_types:
      preprocess, preprocess_video,
      upscale, upscale_video, hdr_video,
      interpolate,
      layers, layers_video,
      export_exr, export_exr_sequence
    """
    if request.remote and request.task_type not in REMOTE_TASKS:
        raise HTTPException(status_code=400,
                            detail=f"'{request.task_type}' can't run on the pod "
                                   f"(supported: {', '.join(sorted(REMOTE_TASKS))})")
    slot = "pod" if request.remote else "local"
    generation_id = await _claim_job(slot, request.task_type)

    active_generations[generation_id] = {
        "id": generation_id,
        "type": request.task_type,
        "slot": slot,
        "payload": request.payload,
        "status": "queued",
        "phase": "queued",
        "progress": 0.0,
        "console_log": [],
        "created_at": datetime.now().isoformat(),
        "updated_at": datetime.now().isoformat(),
    }

    if request.remote:
        body = {"task_type": request.task_type, "payload": request.payload}
        work = pod_bridge.run_remote(generation_id, "/api/task/start", body, request.task_type)
    else:
        work = _run_generic_task(generation_id, request.task_type, request.payload)
    job_slots.launch(generation_id, work)

    return GenerationResponse(
        generation_id=generation_id,
        status="queued",
        message=f"Task '{request.task_type}' started",
    )


# ---------------------------------------------------------------------------
# Background runner
# ---------------------------------------------------------------------------

@gpu_neighbours.local_gpu_job
async def _run_generic_task(generation_id: str, task_type: str, payload: dict):
    """Execute any task with full stdout/stderr capture. The record's end
    state, cancel included, is task_runner's."""
    set_current_generation(generation_id)
    capture = _OutputCapture()
    capture.start()
    try:
        await run_tracked(active_generations[generation_id],
                          lambda: _dispatch_task(task_type, payload, generation_id))
    finally:
        capture.stop()
        clear_current_generation()


# ---------------------------------------------------------------------------
# Dispatcher — routes task_type to the matching endpoint handler
# ---------------------------------------------------------------------------

async def _off_loop(handler, req) -> dict:
    """Run an endpoint handler that computes without ever awaiting in a worker
    thread. On the event loop it would freeze the whole server for the length
    of the job: a pod job's progress, the job strip, every other request."""
    return await asyncio.to_thread(lambda: asyncio.run(handler(req)))


async def _dispatch_task(task_type: str, payload: dict, generation_id: str) -> dict:
    """Call the appropriate handler and return its result dict."""

    # ---- Preprocess (image) ----
    if task_type == "preprocess":
        req = PreprocessRequest(**payload)
        return await _off_loop(preprocess_image, req)

    # ---- Preprocess (video) — lives on video_endpoints router ----
    elif task_type == "preprocess_video":
        return await _forward_to_endpoint("/api/preprocess/video", payload)

    # ---- Upscale (image) ----
    elif task_type == "upscale":
        req = UpscaleRequest(**payload)
        return await _off_loop(upscale_image, req)

    # ---- Upscale (video) ----
    elif task_type == "upscale_video":
        return await _forward_to_endpoint("/api/postprocess/upscale/video",
                                          {**payload, "generation_id": generation_id})

    # ---- SDR -> HDR (video) ----
    elif task_type == "hdr_video":
        # The id lets the endpoint drive this task's progress bar directly.
        return await _forward_to_endpoint("/api/postprocess/hdr/video",
                                          {**payload, "generation_id": generation_id})

    # ---- Frame interpolation ----
    elif task_type == "interpolate":
        req = InterpolateRequest(**payload)
        return await _off_loop(interpolate_video, req)

    # ---- Layers (image) ----
    elif task_type == "layers":
        req = LayersRequest(**payload)
        return await _off_loop(generate_layers, req)

    # ---- Layers (video) ----
    elif task_type == "layers_video":
        return await _forward_to_endpoint("/api/layers/video/generate", payload)

    # ---- EXR export ----
    elif task_type == "export_exr":
        req = ExportEXRRequest(**payload)
        return await _off_loop(export_to_exr, req)

    # ---- EXR sequence export ----
    elif task_type == "export_exr_sequence":
        req = EXRSequenceExportRequest(**payload)
        return await _off_loop(export_exr_sequence, req)

    # ---- 3D reconstruction (TRELLIS / VGGT) ----
    elif task_type == "threed_reconstruct":
        from threed_endpoints import ThreeDReconstructRequest, run_reconstruction
        req = ThreeDReconstructRequest(**payload)
        return await run_reconstruction(req, generation_id=generation_id)

    else:
        raise ValueError(f"Unknown task_type: '{task_type}'")


# ============================================================================
# 3D Reconstruction
# ============================================================================
# Registered after the task system because setup logs through `log`, which
# reads the capture globals defined in that section.

from threed_endpoints import setup_threed_routes

setup_threed_routes(
    app,
    generation_backend=generation_backend,
    resolve_input_path=resolve_input_path,
    get_generation_output_dir=get_generation_output_dir,
    get_project_relative_url=get_project_relative_url,
    active_generations=active_generations,
    clear_vram=clear_vram,
    datasets_root=OUTPUT_ROOT / "lora_datasets",
    log=log,
)

from model_manager_endpoints import setup_model_manager_routes

setup_model_manager_routes(
    app,
    config_dir=CONFIG_DIR,
    generation_backend=generation_backend,
    log=log,
)

# RunPod bridge: "Run on pod" jobs + the Pod panel (see pod_bridge.py).
import pod_bridge
from pod_endpoints import setup_pod_routes

pod_bridge.configure(
    repo_root=ROOT_DIR.parent,
    config_dir=CONFIG_DIR,
    data_dir=DATA_DIR,
    active_generations=active_generations,
    resolve_input_path=resolve_input_path,
    generation_backend=generation_backend,
    log=log,
)
setup_pod_routes(app, generation_backend=generation_backend, log=log)


async def _forward_to_endpoint(path: str, payload: dict) -> dict:
    """
    Call an endpoint that lives on a sub-router (e.g. video_endpoints)
    by using Starlette's TestClient internally.
    """
    from starlette.testclient import TestClient

    def _call():
        client = TestClient(app, raise_server_exceptions=False)
        resp = client.post(path, json=payload)
        if resp.status_code >= 400:
            detail = "Unknown error"
            try:
                detail = resp.json().get("detail", resp.text)
            except Exception:
                detail = resp.text
            raise HTTPException(status_code=resp.status_code, detail=detail)
        return resp.json()

    return await asyncio.to_thread(_call)

# ============================================================================
# Built frontend (production)
# ============================================================================
# `fuk run` serves fuk/ui/dist from this process, so users need no Node and
# only one port. Registered last on purpose: it adds a catch-all route, and
# Starlette matches routes in registration order. `fuk dev` sets
# FUK_SERVE_UI=0 and lets Vite serve the UI instead.
if os.environ.get("FUK_SERVE_UI", "1") != "0":
    from fuk.paths import DIST_DIR as _DIST_DIR
    if (_DIST_DIR / "index.html").is_file():
        from cuss.serve import mount_spa
        mount_spa(app, _DIST_DIR)
        print(f"[STARTUP] Serving UI from {_DIST_DIR}", flush=True)

# ============================================================================
# Main
# ============================================================================

def _watch_parent() -> None:
    """Exit when the `fuk run` / `fuk dev` process that started us is gone.

    It normally stops us in order; this covers the cases where it can't (it
    was SIGKILLed, its terminal closed). Without it the server lingers as an
    orphan holding the GPU and the port. psutil, not os.getppid(), so it
    behaves the same on Windows, which doesn't reparent to pid 1.
    """
    parent = os.environ.get("FUK_PARENT_PID")
    if not parent:
        return
    import threading
    import psutil

    def _loop():
        import time as _t
        while psutil.pid_exists(int(parent)):
            _t.sleep(2)
        print("[SHUTDOWN] Parent process gone — exiting.", flush=True)
        os._exit(0)

    threading.Thread(target=_loop, name="parent-watch", daemon=True).start()


if __name__ == "__main__":
    import uvicorn

    _watch_parent()
    
    print("\n" + "="*60)
    print("FUK Generation Web Server")
    print("="*60)
    print("="*60 + "\n")
    
    # Localhost only by default. FUK has no login, and the Pod endpoints can
    # start, stop and reconfigure RunPod pods on your account, so it must not be
    # reachable from the network unless asked: `./start.sh --lan` sets
    # FUK_HOST=0.0.0.0 for access from other devices.
    host = os.environ.get("FUK_HOST", "127.0.0.1")
    if host not in ("127.0.0.1", "localhost", "::1"):
        print(f"[STARTUP] WARNING: listening on {host} — anyone who can reach this machine "
              f"can use FUK, including starting pods on your RunPod account.", flush=True)
    # FUK_PORT is set by `fuk run` / `fuk dev`; cuss.toml [apps.fuk] port is
    # the persistent setting; 8000 is the historical default.
    from cuss import config as _cuss_config
    port = int(os.environ.get("FUK_PORT") or _cuss_config.get("apps.fuk.port", 8000))
    uvicorn.run(app, host=host, port=port, log_level="info")