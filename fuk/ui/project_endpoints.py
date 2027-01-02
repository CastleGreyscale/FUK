"""
Project Endpoints and Cache Management
Handles project-aware output directories and file serving

IMPORTANT: All tkinter dialogs run via subprocess to avoid blocking
the FastAPI event loop. See file_browser.py for the subprocess handler.
"""

from fastapi import APIRouter, HTTPException, Body, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, Response, StreamingResponse
from pathlib import Path, PurePosixPath
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Optional, Dict, Any, List
from pydantic import BaseModel
import copy
import json
import mimetypes
import io
from datetime import datetime, timedelta
import subprocess
import sys
import threading
import os
import re

import shot_files
from media_previews import (
    PREVIEW_CACHE_DIRNAME,
    PREVIEW_SIZES,
    PREVIEWABLE_SUFFIXES,
    get_exr_png,
    get_preview,
    source_etag,
)

# Project name: keeps the filename parseable.
_PROJECT_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")

# Only shot files (see shot_files) are project files. Anything else (storyboard
# manifest, future project-level json) must NOT be picked up by the project
# file machinery — autosave would overwrite it with shot state.
_is_shot_file = shot_files.is_shot_file

# Will be set by main server
_project_folder = None
_project_state = None  # Current loaded project state
_current_filename = None  # The shot file _project_state was loaded from / last saved to
_cache_root = None
_default_cache_root = None  # Original cache root before any project is opened

_DRIVE_RE = re.compile(r"^[A-Za-z]:[/\\]")


def url_path_to_abs(rest: str) -> Path:
    """Absolute path from the tail of an /api/project/files/ URL.

    The frontend drops the leading slash (externalFileUrl in utils/constants.js),
    so a POSIX path comes back as `home/me/x.png` and a Windows one as
    `C:/Users/me/x.png` — the drive letter is what tells them apart.
    """
    if _DRIVE_RE.match(rest):
        return Path(rest)
    return Path("/" + rest.lstrip("/"))


def _temp_root() -> Path:
    """/tmp on Linux, %TEMP% on Windows — the scratch folder imports may come from."""
    import tempfile
    return Path(tempfile.gettempdir())

from fuk.paths import CONFIG_DIR as _CONFIG_DIR, DATA_DIR as _DATA_DIR
_defaults_cache = None


def _load_defaults() -> dict:
    """Load user defaults (base + split config fragments).

    Never `from fuk_web_server import DEFAULTS` here: the server runs as
    __main__, so importing it by module name executes the whole module a
    second time — re-running initialize_project_system() and silently
    resetting _cache_root mid-session (empty history, broken previews).
    """
    global _defaults_cache
    if _defaults_cache is None:
        with open(_CONFIG_DIR / "defaults.json") as f:
            defaults = json.load(f)
        for fragment in ("defaults_loras.json", "defaults_vram.json",
                         "defaults_spec_tool.json", "defaults_dataset.json"):
            fragment_path = _CONFIG_DIR / fragment
            if fragment_path.exists():
                with open(fragment_path) as f:
                    defaults.update(json.load(f))
        _defaults_cache = defaults
    return _defaults_cache

router = APIRouter(prefix="/api/project", tags=["project"])


# ============================================================================
# Subprocess-based Dialog Helpers (avoid tkinter/asyncio conflicts)
# ============================================================================

def _get_file_browser_script() -> Path:
    """Get path to file_browser.py script"""
    this_dir = Path(__file__).parent
    
    candidates = [
        this_dir / "file_browser.py",
        this_dir.parent / "core" / "file_browser.py",
        this_dir.parent / "file_browser.py",
    ]
    
    for path in candidates:
        if path.exists():
            return path
    
    raise FileNotFoundError(
        "file_browser.py not found. Expected locations:\n" +
        "\n".join(f"  - {p}" for p in candidates)
    )

def _run_dialog_subprocess(args: List[str], timeout: int = 300) -> Dict[str, Any]:
    """
    Run file_browser.py as subprocess for dialog operations.
    This avoids tkinter/asyncio conflicts that cause the server to hang.
    
    Args:
        args: Arguments to pass to file_browser.py
        timeout: Max seconds to wait
        
    Returns:
        Parsed JSON response from script
    """
    script_path = _get_file_browser_script()
    cmd = [sys.executable, str(script_path)] + args
    
    try:
        # Run with display environment for tkinter
        env = os.environ.copy()
        if 'DISPLAY' not in env:
            env['DISPLAY'] = ':0'
        
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
        )
        
        if result.returncode != 0:
            error_msg = result.stderr or "Unknown error"
            return {"success": False, "error": error_msg, "cancelled": True}
        
        # Parse JSON output
        try:
            return json.loads(result.stdout)
        except json.JSONDecodeError as e:
            return {"success": False, "error": f"Invalid response: {e}", "cancelled": True}
            
    except subprocess.TimeoutExpired:
        return {"success": False, "error": "Dialog timed out", "cancelled": True}
    except FileNotFoundError:
        return {"success": False, "error": "file_browser.py not found", "cancelled": True}
    except Exception as e:
        return {"success": False, "error": str(e), "cancelled": True}

# ============================================================================
# Initialization
# ============================================================================

def initialize_project_system(cache_root: Path):
    """Initialize the project system with cache root"""
    global _cache_root, _default_cache_root
    _cache_root = Path(cache_root)
    _default_cache_root = Path(cache_root)  # Remember the default location
    _cache_root.mkdir(exist_ok=True, parents=True)
    print(f"[PROJECT] Initialized cache root: {_cache_root}", flush=True)

# A running job keeps the shot it was started from, whatever the user opens
# meanwhile. The pin lives in the job's context: tasks and asyncio.to_thread
# calls started from it inherit the pin, nothing else sees it.
_pinned: ContextVar[Optional[Dict[str, Any]]] = ContextVar("fuk_pinned_shot", default=None)


def pin_shot(filename: Optional[str] = None) -> bool:
    """Fix the project functions below, for this context, to `filename` (None =
    the open shot). False when the open project has no such shot."""
    state = _project_state
    if filename and filename != _current_filename:
        path = _project_folder / Path(filename).name if _project_folder else None
        if path is None or not _is_shot_file(path):
            return False
        try:
            with _shot_write_lock:      # a save rewrites the file in place
                state = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
    _pinned.set({"state": copy.deepcopy(state), "folder": _project_folder,
                 "cache_root": _cache_root,
                 "filename": Path(filename).name if filename else _current_filename})
    return True


def pinned_to() -> Dict[str, Optional[str]]:
    """The pinned shot file and its project folder, for finding the job's result."""
    pin = _pinned.get() or {}
    return {"shot": pin.get("filename"),
            "folder": str(pin["folder"]) if pin.get("folder") else None}


@contextmanager
def pinned_shot(filename: Optional[str] = None):
    """pin_shot() for the length of a with block. Yields whether it worked."""
    token = _pinned.set(_pinned.get())
    try:
        yield pin_shot(filename)
    finally:
        _pinned.reset(token)


def get_current_project_info() -> Optional[Dict[str, str]]:
    """Get current project name, shot, and version from loaded state"""
    state = get_project_state()
    if not state:
        return None
    
    project_info = state.get("project", {})
    return {
        "name": project_info.get("name", "default"),
        "shot": project_info.get("shot", "01"),
        "version": project_info.get("version", "unnamed"),
    }


def ensure_project_loaded():
    """
    Ensure a project is loaded. If not, try to:
    1. Load the most recent project file in the folder
    2. If no files exist, create a default project
    
    Returns True if a project is loaded, False otherwise.
    """
    global _project_state, _current_filename
    
    # Already have a loaded project
    if _project_state:
        return True
    
    # No project folder set
    if not _project_folder:
        print("[PROJECT] No project folder set, cannot auto-load", flush=True)
        return False
    
    # Look for project files in the folder. Only real shot files — the
    # storyboard manifest and any other project-level json must not be
    # loaded as shot state, or its content gets wiped by the next autosave.
    project_files = sorted(
        (p for p in _project_folder.glob("*.json") if _is_shot_file(p)),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    
    if project_files:
        # Load the most recent project file
        latest_file = project_files[0]
        print(f"[PROJECT] Auto-loading most recent project: {latest_file.name}", flush=True)
        
        try:
            with open(latest_file) as f:
                _project_state = json.load(f)
            _current_filename = latest_file.name
            print(f"[PROJECT] Auto-loaded: {latest_file.name}", flush=True)
            return True
        except Exception as e:
            print(f"[PROJECT] Failed to auto-load {latest_file.name}: {e}", flush=True)
            return False
    else:
        # No project files exist - let frontend prompt for a name
        print("[PROJECT] No project files found, waiting for user to create one", flush=True)
        return False


def get_project_cache_dir() -> Path:
    """
    Get project-specific cache directory
    
    Format: cache/{projectname}_{shot}_{version}/
    Example: cache/fuktest_01_251229/

    Shots from before the `shot` marker was dropped keep their existing
    cache/{projectname}_shot{shot}_{version}/ folder.
    """
    pin = _pinned.get()
    cache_root = pin["cache_root"] if pin else _cache_root
    if not cache_root:
        raise RuntimeError("Project system not initialized")

    project_info = get_current_project_info()

    if project_info:
        # Build project-specific cache dir
        parts = (project_info["name"], project_info["shot"], project_info["version"])
        cache_dir = cache_root / shot_files.shot_stem(*parts, legacy=True)
        if not cache_dir.is_dir():
            cache_dir = cache_root / shot_files.shot_stem(*parts)
    else:
        # Fallback to default if no project loaded
        cache_dir = cache_root / "default"
    
    cache_dir.mkdir(exist_ok=True, parents=True)
    return cache_dir

def get_generation_output_dir(gen_type: str = "img_gen") -> Path:
    """
    Create numbered output directory for a generation
    
    Args:
        gen_type: Type of generation (img_gen, video, preprocess, etc.)
    
    Returns:
        Path to generation directory
        
    Example:
        cache/fuktest_shot01_251229/img_gen_001/
        cache/fuktest_shot01_251229/video_001/
        cache/fuktest_shot01_251229/preprocess_001/
    """
    project_cache = get_project_cache_dir()
    
    # Find next number for this generation type
    existing = [d for d in project_cache.iterdir() 
                if d.is_dir() and d.name.startswith(f"{gen_type}_")]
    
    if existing:
        # Extract numbers and find max
        numbers = []
        for d in existing:
            try:
                num = int(d.name.split("_")[-1])
                numbers.append(num)
            except ValueError:
                continue
        next_num = max(numbers) + 1 if numbers else 1
    else:
        next_num = 1
    
    gen_dir = project_cache / f"{gen_type}_{next_num:03d}"
    gen_dir.mkdir(exist_ok=True, parents=True)
    
    return gen_dir

def build_output_paths(gen_dir: Path) -> Dict[str, Path]:
    """
    Build standard output paths for a generation directory
    
    Returns dict with common output file paths
    """
    return {
        "generated_png": gen_dir / "generated.png",
        "generated_exr": gen_dir / "generated.exr",
        "generated_mp4": gen_dir / "generated.mp4",
        "latent": gen_dir / "latent.safetensors",
        "metadata": gen_dir / "metadata.json",
        "source": gen_dir / "source.png",
        "control": gen_dir / "control",
    }

def cleanup_failed_generation(gen_dir: Path, reason: str = "generation failed") -> bool:
    """
    Clean up a failed generation directory.
    
    Removes the entire generation directory and all its contents when a generation
    fails, keeping the cache folder clean from partial/broken outputs.
    
    Args:
        gen_dir: Path to the generation directory to clean up
        reason: Reason for cleanup (for logging)
    
    Returns:
        True if cleanup succeeded, False otherwise
    """
    import shutil
    
    if not gen_dir:
        print(f"[CLEANUP] No directory provided, skipping cleanup", flush=True)
        return False
    
    gen_dir = Path(gen_dir)
    
    if not gen_dir.exists():
        print(f"[CLEANUP] Directory doesn't exist: {gen_dir}", flush=True)
        return False
    
    # Safety check - only delete directories within cache root
    if _cache_root:
        try:
            gen_dir.resolve().relative_to(_cache_root.resolve())
        except ValueError:
            print(f"[CLEANUP]  Refusing to delete - path outside cache: {gen_dir}", flush=True)
            return False
    
    try:
        # List contents before deleting for logging
        contents = list(gen_dir.iterdir()) if gen_dir.is_dir() else []
        content_names = [f.name for f in contents[:5]]
        if len(contents) > 5:
            content_names.append(f"... and {len(contents) - 5} more")
        
        shutil.rmtree(gen_dir)
        print(f"[CLEANUP]  Removed failed generation: {gen_dir.name}", flush=True)
        print(f"[CLEANUP]   Reason: {reason}", flush=True)
        if content_names:
            print(f"[CLEANUP]   Deleted: {', '.join(content_names)}", flush=True)
        return True
        
    except Exception as e:
        print(f"[CLEANUP] Failed to clean up {gen_dir}: {e}", flush=True)
        return False

def _url_path(rel: Path) -> PurePosixPath:
    """A cache-relative path for URLs and generation ids: always `/`.

    On Windows str(Path) uses backslashes, which leaked into every
    api/project/cache/... URL and history id the frontend sees. Browsers
    happen to tolerate them in URLs; code that splits on '/' does not.
    PurePosixPath still joins onto a real path (`_cache_root / rel_path`).
    """
    return PurePosixPath(rel.as_posix())


def get_project_relative_url(file_path: Path) -> str:
    """
    Convert absolute file path to URL for serving via /api/project/cache/
    
    Args:
        file_path: Absolute path to file
    
    Returns:
        Relative URL for the dynamic cache endpoint
        
    Example:
        /home/user/myproject/Projects/Fuk/cache/fuktest_shot01_251229/img_gen_001/generated.png
        -> api/project/cache/fuktest_shot01_251229/img_gen_001/generated.png
    """
    if not _cache_root:
        raise RuntimeError("Project system not initialized")
    
    try:
        # Get path relative to cache root
        rel_path = _url_path(Path(file_path).relative_to(_cache_root))
        return f"api/project/cache/{rel_path}"
    except ValueError:
        # If file is not in cache, return as-is (might be in outputs/)
        return str(file_path)

def save_generation_metadata(
    gen_dir: Path,
    prompt: str,
    model: str,
    seed: Optional[int],
    image_size: tuple,
    **kwargs
) -> Path:
    """
    Save generation metadata to JSON file
    
    Args:
        gen_dir: Generation directory
        prompt: User prompt
        model: Model used
        seed: Random seed
        image_size: (width, height)
        **kwargs: Additional metadata
    
    Returns:
        Path to metadata.json file
    """
    metadata = {
        "timestamp": datetime.now().isoformat(),
        "prompt": prompt,
        "model": model,
        "seed": seed,
        "image_size": list(image_size),
        **kwargs
    }
    
    metadata_path = gen_dir / "metadata.json"
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    return metadata_path

# ============================================================================
# FastAPI Routes for Project Management
# ============================================================================

@router.post("/browse-folder")
async def browse_folder():
    """
    Open native folder browser dialog.
    
    Uses subprocess to avoid tkinter/asyncio conflicts.
    """
    print("[PROJECT] Opening folder browser via subprocess...", flush=True)
    
    # In a worker thread: the subprocess blocks for as long as the dialog is open.
    result = await run_in_threadpool(_run_dialog_subprocess, [
        "directory",
        "--title", "Select FUK Project Folder (Projects/Fuk/)",
    ])
    
    if result.get("success") and result.get("directory"):
        folder = result["directory"]
        print(f"[PROJECT] User selected: {folder}", flush=True)
        return {"path": folder, "cancelled": False}
    else:
        error = result.get("error", "")
        if error:
            print(f"[PROJECT] Dialog error: {error}", flush=True)
        else:
            print("[PROJECT] User cancelled folder selection", flush=True)
        return {"path": None, "cancelled": True, "error": error if error else None}

@router.post("/browse-save")
async def browse_save_location(data: dict = Body(...)):
    """
    Open native directory selection dialog for choosing an export location.
    
    Args (in body):
        title: Dialog title
        initialDir: Starting directory (optional, falls back to project folder)
    
    Returns:
        path: Selected directory path or None if cancelled
        cancelled: True if user cancelled
    """
    print("[PROJECT] Opening export directory dialog...", flush=True)
    
    import asyncio
    from concurrent.futures import ThreadPoolExecutor
    
    def run_dir_dialog():
        import tkinter as tk
        from tkinter import filedialog
        
        try:
            root = tk.Tk()
            root.withdraw()
            root.attributes('-topmost', True)
            
            # Get initial directory — prefer caller's hint, then project folder
            initial_dir = data.get('initialDir')
            if not initial_dir and _project_folder:
                initial_dir = str(_project_folder)
            
            selected = filedialog.askdirectory(
                title=data.get('title', 'Select Export Directory'),
                initialdir=initial_dir,
            )
            
            root.destroy()
            
            if selected:
                return {"path": selected, "cancelled": False}
            else:
                return {"path": None, "cancelled": True}
                
        except Exception as e:
            return {"error": str(e), "cancelled": True}
    
    loop = asyncio.get_event_loop()
    with ThreadPoolExecutor() as pool:
        result = await loop.run_in_executor(pool, run_dir_dialog)
    
    if result.get("path"):
        print(f"[PROJECT] Export directory selected: {result['path']}", flush=True)
    elif result.get("error"):
        print(f"[PROJECT] Directory dialog error: {result['error']}", flush=True)
    else:
        print("[PROJECT] User cancelled directory dialog", flush=True)
    
    return result


@router.post("/create-folder")
async def create_folder(data: dict = Body(...)):
    """
    Create a new folder at the given path.
    
    Args (in body):
        parent: Parent directory path
        name: New folder name
    
    Returns:
        path: Full path of the created folder
        error: Error message if failed
    """
    parent = data.get('parent', '')
    name = data.get('name', '').strip()
    
    if not name:
        raise HTTPException(status_code=400, detail="Folder name cannot be empty")
    
    # Sanitize name — strip path separators to prevent traversal
    safe_name = name.replace('/', '').replace('\\', '').replace('..', '')
    if not safe_name:
        raise HTTPException(status_code=400, detail="Invalid folder name")
    
    # Determine parent directory
    if parent and Path(parent).exists():
        parent_path = Path(parent)
    elif _project_folder:
        parent_path = Path(_project_folder)
    else:
        raise HTTPException(status_code=400, detail="No parent directory specified")
    
    new_folder = parent_path / safe_name
    
    try:
        new_folder.mkdir(parents=False, exist_ok=True)
        print(f"[PROJECT] Created folder: {new_folder}", flush=True)
        return {"path": str(new_folder), "name": safe_name}
    except PermissionError:
        raise HTTPException(status_code=403, detail=f"Permission denied: {new_folder}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/set-folder")
async def set_folder(data: dict = Body(...)):
    """Set the active project folder and update cache location"""
    global _project_folder, _cache_root
    
    folder_path = data.get("path")
    if not folder_path:
        raise HTTPException(status_code=400, detail="No path provided")
    
    folder = Path(folder_path)
    if not folder.exists():
        raise HTTPException(status_code=404, detail="Folder does not exist")
    
    _project_folder = folder
    
    # Update cache root to be inside the project folder
    _cache_root = folder / "cache"
    _cache_root.mkdir(exist_ok=True, parents=True)
    # Share it in cuss.toml so DAMMIT's Match lists this project's renders.
    from dammit_link import publish_project_cache
    publish_project_cache(_cache_root)

    print(f"[PROJECT] Set project folder: {folder}", flush=True)
    print(f"[PROJECT] Cache root updated to: {_cache_root}", flush=True)
    
    # AUTO-LOAD OR CREATE PROJECT
    ensure_project_loaded()
    
    return {
        "folder": str(folder), 
        "success": True, 
        "cacheRoot": str(_cache_root),
        "projectLoaded": _project_state is not None,
        "projectInfo": get_current_project_info()
    }

@router.post("/adopt")
async def adopt_project(data: dict = Body(...)):
    """Take on another FUK's open project as-is: folder plus in-memory shot state.

    Used by pod runs (pod_bridge). The workstation's project is what counts, so
    the pod mirrors it exactly rather than auto-loading whichever shot file on
    its side is newest. Nothing is written except the cache folder.
    """
    global _project_folder, _project_state, _cache_root

    folder = Path(data.get("folder") or "")
    if not data.get("folder") or not folder.is_dir():
        raise HTTPException(status_code=404, detail=f"Project folder not on this machine: {folder}")

    _project_folder = folder
    _cache_root = folder / "cache"
    _cache_root.mkdir(exist_ok=True, parents=True)
    if data.get("state") is not None:
        _project_state = data["state"]

    return {
        "folder": str(folder),
        "cacheRoot": str(_cache_root),
        "projectCache": str(get_project_cache_dir()),
        "projectInfo": get_current_project_info(),
    }

@router.get("/current")
async def get_current():
    """Get current project folder"""
    return {
        "isSet": _project_folder is not None,
        "folder": str(_project_folder) if _project_folder else None,
        "projectInfo": get_current_project_info()
    }

@router.get("/list")
async def list_files():
    """List project shot files in the current folder.

    Only shot files (`{project}_{id}_{version}.json`) are returned —
    project-level files like `{project}_storyboard.json` are intentionally
    excluded so the frontend never tries to load them as shot state.
    """
    if not _project_folder:
        return {"files": [], "folder": None}

    files = []
    for f in _project_folder.glob("*.json"):
        if not _is_shot_file(f):
            continue
        files.append({
            "name": f.name,
            "path": str(f),
            "modifiedAt": datetime.fromtimestamp(f.stat().st_mtime).isoformat()
        })

    return {
        "files": sorted(files, key=lambda x: x["modifiedAt"], reverse=True),
        "folder": str(_project_folder)
    }

@router.get("/load/{filename}")
async def load_file(filename: str):
    """Load a project file"""
    if not _project_folder:
        raise HTTPException(status_code=400, detail="No project folder set")
    
    file_path = _project_folder / filename
    
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="File not found")
    
    try:
        with open(file_path, 'r') as f:
            data = json.load(f)
        
        # Update global project state
        global _project_state, _current_filename
        _project_state = data
        _current_filename = filename
        
        # Get the new project-specific cache directory
        project_cache = get_project_cache_dir()
        
        print(f"[PROJECT] Loaded: {filename}", flush=True)
        print(f"[PROJECT] Cache directory: {project_cache}", flush=True)
        
        # Return comprehensive info for UI to refresh
        return {
            "success": True,
            "data": data,
            "projectInfo": get_current_project_info(),
            "cacheRoot": str(_cache_root) if _cache_root else None,
            "projectCache": str(project_cache),
            "filename": filename,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to load file: {str(e)}")

@router.post("/save/{filename}")
async def save_file(filename: str, state: dict = Body(...), known_edits: Optional[int] = None):
    """Save project state to file.

    `known_edits` is the browser's count of server-side edits to this file
    (patch_shot_file) that it has merged; if the server made one since, the
    save is refused with 409 so the browser merges it in and saves again,
    instead of writing it away. Without it the save is unconditional.
    """
    if not _project_folder:
        raise HTTPException(status_code=400, detail="No project folder set")
    
    file_path = _project_folder / filename
    
    try:
        with _shot_write_lock:
            edits = _external_edits.get(filename, 0)
            if known_edits is not None and edits > known_edits:
                raise _ExternalEditConflict(edits)
            with open(file_path, 'w') as f:
                json.dump(state, f, indent=2)

        # Update global project state
        global _project_state, _current_filename
        _project_state = state
        _current_filename = filename

        print(f"[PROJECT] Saved: {filename}", flush=True)
        
        return {"success": True, "path": str(file_path)}
    except _ExternalEditConflict as e:
        raise HTTPException(status_code=409, detail={
            "message": "The shot file was changed on the server; merge and save again",
            "external_edits": e.edits,
        })
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to save file: {str(e)}")


class _ExternalEditConflict(Exception):
    def __init__(self, edits: int):
        super().__init__(edits)
        self.edits = edits


@router.post("/new")
async def create_new(data: dict = Body(...)):
    """Create a new project file"""
    if not _project_folder:
        raise HTTPException(status_code=400, detail="No project folder set")

    project_name = (data.get("projectName") or "untitled").strip()
    shot_number = (data.get("shotNumber") or "01").strip()

    if not _PROJECT_NAME_RE.match(project_name):
        raise HTTPException(
            status_code=400,
            detail="Project name: 1-64 chars, alphanumeric/underscore/hyphen, must start alphanumeric.",
        )
    problem = shot_files.new_shot_id_problem(shot_number)
    if problem:
        raise HTTPException(status_code=400, detail=problem)

    # Generate version (YYMMDD format)
    now = datetime.now()
    base_version = now.strftime("%y%m%d")

    def taken(v: str) -> bool:
        # An old-style file for the same shot and version counts too: both
        # would parse to the same shot/version and share a cache folder.
        return any(
            (_project_folder / f"{shot_files.shot_stem(project_name, shot_number, v, legacy)}.json").exists()
            for legacy in (False, True)
        )

    # Same day: add a letter suffix (a, b, c, etc.)
    version = base_version
    suffix = 'a'
    while taken(version):
        version = base_version + suffix
        suffix = chr(ord(suffix) + 1)

    filename = shot_files.shot_filename(project_name, shot_number, version)
    file_path = _project_folder / filename

    DEFAULTS = _load_defaults()

    # Create project state populated with defaults from defaults.json
    # Use sections directly so field names match defaults.json exactly
    state = {
        "meta": {
            "version": "1.0",
            "createdAt": datetime.now().isoformat(),
            "updatedAt": datetime.now().isoformat(),
            "fukVersion": "1.0.0",
        },
        "project": {
            "name": project_name,
            "shot": shot_number,
            "version": version,
        },
        "tabs": {
            "image": dict(DEFAULTS.get("image", {})),
            "video": dict(DEFAULTS.get("video", {})),
            "preprocess": DEFAULTS.get("preprocess", {}),
            "postprocess": DEFAULTS.get("postprocess", {}),
            "export": DEFAULTS.get("export", {}),
        },
        "assets": {},
        "lastState": {},
        "notes": "",
    }
    
    try:
        with open(file_path, 'w') as f:
            json.dump(state, f, indent=2)
        
        # Update global project state
        global _project_state, _current_filename
        _project_state = state
        _current_filename = filename

        print(f"[PROJECT] Created new project: {filename}", flush=True)
        
        return {"success": True, "filename": filename, "path": str(file_path)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to create file: {str(e)}")

@router.get("/config")
async def get_config():
    """Get project configuration"""
    return {
        "versionFormat": "date",  # or "sequential"
        "cacheFolder": str(_cache_root) if _cache_root else None,
    }

@router.get("/defaults")
async def get_defaults():
    """Get user defaults from defaults.json"""
    return _load_defaults()

@router.get("/cache-info")
async def get_cache_info():
    """Get cache folder information"""
    if not _cache_root:
        return {"exists": False}
    
    try:
        project_cache = get_project_cache_dir()
    except RuntimeError:
        return {"exists": False}
    
    # Count generations by type
    counts = {}
    for item in project_cache.iterdir():
        if item.is_dir():
            gen_type = item.name.rsplit("_", 1)[0]
            counts[gen_type] = counts.get(gen_type, 0) + 1
    
    return {
        "exists": True,
        "path": str(project_cache),
        "projectInfo": get_current_project_info(),
        "generations": counts,
    }

@router.get("/generations")
async def list_generations(
    img_limit: int = Query(default=5, description="Max number of img_gen to load"),
    video_limit: int = Query(default=5, description="Max number of videos to load"),
    pinned: str = Query(default="", description="Comma-separated list of pinned IDs to always include")
):
    """
    List generations in the project cache with type-based limits.
    
    Args:
        img_limit: Max img_gen items to load (default 5)
        video_limit: Max video items to load (default 5)
        pinned: Comma-separated pinned item IDs to always include regardless of limits
    
    Returns generation metadata organized by type with has_more flags.
    """
    print(f"[HISTORY] Fetching generations (img_limit={img_limit}, video_limit={video_limit})", flush=True)
    
    if not _cache_root:
        print("[HISTORY] No cache root set", flush=True)
        return {
            "generations": [], 
            "error": "No project loaded", 
            "hasMore": {"image": False, "video": False}
        }
    
    try:
        project_cache = get_project_cache_dir()
    except RuntimeError:
        return {
            "generations": [], 
            "error": "Project system not initialized", 
            "hasMore": {"image": False, "video": False}
        }
    
    if not project_cache.exists():
        return {"generations": [], "hasMore": {"image": False, "video": False}}
    
    # Parse pinned IDs
    pinned_ids = set(p.strip() for p in pinned.split(",") if p.strip())
    
    # Track counts by type
    type_counts = {"image": 0, "video": 0}
    has_more = {"image": False, "video": False}
    generations = []

    # Scan generation directories
    # Scan generation directories (most recent first)
    for gen_dir in sorted(project_cache.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if not gen_dir.is_dir():
            continue
        
        # Skip non-generation directories
        if not any(gen_dir.name.startswith(prefix) for prefix in ["img_gen_", "video_", "video_layers_", "preprocess_", "layers_", "interpolate_", "upscale_", "hdr_video_", "import_"]):
            continue
        
        # Get path relative to cache root for URL building
        try:
            rel_path = _url_path(gen_dir.relative_to(_cache_root))
        except ValueError:
            rel_path = _url_path(Path(gen_dir.name))
        
        # Check if pinned (check both full path and just dir name for backwards compat)
        is_pinned = str(rel_path) in pinned_ids or gen_dir.name in pinned_ids
        
        # Get modification time for display
        mtime = datetime.fromtimestamp(gen_dir.stat().st_mtime)        # Load metadata if exists

        metadata_path = gen_dir / "metadata.json"
        metadata = {}
        if metadata_path.exists():
            try:
                with open(metadata_path) as f:
                    metadata = json.load(f)
            except:
                pass
        
        # Find preview image/video
        preview = None
        gen_type = "unknown"
        source_path = None  # For imports
        is_sequence = False
        frame_count = None
        
        # Handle imports specially - they reference external files
        if gen_dir.name.startswith("import_") and metadata.get("source_path"):
            source_path = metadata["source_path"]
            is_sequence = metadata.get("is_sequence", False)
            frame_count = metadata.get("frame_count")
            
            if is_sequence:
                # For sequences, use first_frame_path for preview
                first_frame = metadata.get("first_frame_path", source_path)
                preview = f"api/project/files{first_frame}"
                gen_type = "sequence"
            else:
                # Regular file - use source path directly
                preview = f"api/project/files{source_path}"
                gen_type = metadata.get("media_type", "import")
        # Standard generation outputs
        elif (gen_dir / "generated.png").exists():
            preview = f"api/project/cache/{rel_path}/generated.png"
            gen_type = "image"
        elif (gen_dir / "generated.mp4").exists():
            preview = f"api/project/cache/{rel_path}/generated.mp4"
            gen_type = "video"
        # Preprocessor outputs (processed_*.png)
        elif (gen_dir / "preprocessed.png").exists():
            preview = f"api/project/cache/{rel_path}/preprocessed.png"
            gen_type = "preprocess"
        # SDR -> HDR: the SDR tonemap is what plays (browsers can't show HLG);
        # the EXR sequence and HLG master ride along for the export panel.
        # A still left hdr_<colourspace>.exr and hdr_preview.png instead.
        # Located from the folder, not metadata.json — pod runs recorded
        # pod-side paths there.
        elif gen_dir.name.startswith("hdr_video_"):
            playable = next((gen_dir / n for n in ("hdr_preview.mp4", "hdr.mp4", "hdr_preview.png")
                             if (gen_dir / n).exists()), None)
            if playable is None:
                continue        # reserved folder of a failed/cancelled run
            preview = f"api/project/cache/{rel_path}/{playable.name}"
            gen_type = "hdr"
            is_still = playable.suffix == ".png"
            metadata["subtype"] = "image" if is_still else "video"
            exr_dir = next((d for d in sorted(gen_dir.glob("hdr_*_exr")) if d.is_dir()), None)
            exr_file = next(iter(sorted(gen_dir.glob("hdr_*.exr"))), None) if is_still else None
            hlg = gen_dir / "hdr.mp4"
            params = metadata.get("parameters", {})
            metadata["hdr"] = {
                "is_still": is_still,
                "exr_path": str(exr_file) if exr_file else None,
                "exr_dir": str(exr_dir) if exr_dir else None,
                "exr_url": (f"api/project/cache/{rel_path}/{exr_dir.name}" if exr_dir
                            else f"api/project/cache/{rel_path}/{exr_file.name}" if exr_file
                            else None),
                "exr_frames": (len(list(exr_dir.glob("*.exr"))) if exr_dir
                               else 1 if exr_file else 0),
                "exr_colorspace": params.get("exr_colorspace"),
                "hlg_path": str(hlg) if hlg.exists() else None,
                "hlg_url": f"api/project/cache/{rel_path}/hdr.mp4" if hlg.exists() else None,
                "fps": params.get("fps"),
            }
            frame_count = None if is_still else params.get("frame_count")
        # Layers outputs (depth, normals, crypto) - both image and video
        elif gen_dir.name.startswith("layers_") or gen_dir.name.startswith("video_layers_"):
            is_video_layers = gen_dir.name.startswith("video_layers_")
            
            # Check for layer files (depth, normals, crypto)
            # Handle both simple names (depth.png) and hashed names (depth_abc123_456.png)
            layer_files = []
            available_layers = {}  # Track all available layers
            
            for layer_name in ["depth", "normals", "crypto"]:
                # Priority: video > EXR > PNG
                # Check for exact match first, then pattern match
                found = False
                
                # Video
                if (gen_dir / f"{layer_name}.mp4").exists():
                    layer_files.append((f"{layer_name}.mp4", layer_name))
                    available_layers[layer_name] = f"api/project/cache/{rel_path}/{layer_name}.mp4"
                    found = True
                elif list(gen_dir.glob(f"{layer_name}_*.mp4")):
                    matches = list(gen_dir.glob(f"{layer_name}_*.mp4"))
                    layer_files.append((matches[0].name, layer_name))
                    available_layers[layer_name] = f"api/project/cache/{rel_path}/{matches[0].name}"
                    found = True
                
                # EXR
                if not found:
                    if (gen_dir / f"{layer_name}.exr").exists():
                        layer_files.append((f"{layer_name}.exr", layer_name))
                        available_layers[layer_name] = f"api/project/cache/{rel_path}/{layer_name}.exr"
                        found = True
                    elif list(gen_dir.glob(f"{layer_name}_*.exr")):
                        matches = list(gen_dir.glob(f"{layer_name}_*.exr"))
                        layer_files.append((matches[0].name, layer_name))
                        available_layers[layer_name] = f"api/project/cache/{rel_path}/{matches[0].name}"
                        found = True
                
                # PNG
                if not found:
                    if (gen_dir / f"{layer_name}.png").exists():
                        layer_files.append((f"{layer_name}.png", layer_name))
                        available_layers[layer_name] = f"api/project/cache/{rel_path}/{layer_name}.png"
                    elif list(gen_dir.glob(f"{layer_name}_*.png")):
                        matches = list(gen_dir.glob(f"{layer_name}_*.png"))
                        layer_files.append((matches[0].name, layer_name))
                        available_layers[layer_name] = f"api/project/cache/{rel_path}/{matches[0].name}"
            
            # Determine preview and type
            # For video layers, check for source.mp4 first, then source.png
            # For image layers, check source.png
            preview_found = False
            
            if is_video_layers and (gen_dir / "source.mp4").exists():
                preview = f"api/project/cache/{rel_path}/source.mp4"
                available_layers["beauty"] = preview  # Include source as beauty
                gen_type = "layers"
                metadata["available_layers"] = available_layers
                metadata["layer_count"] = len(available_layers)
                metadata["is_video"] = True
                metadata["subtype"] = "video"
                preview_found = True
            elif (gen_dir / "source.png").exists():
                preview = f"api/project/cache/{rel_path}/source.png"
                available_layers["beauty"] = preview  # Include source as beauty
                gen_type = "layers"
                # Store available layers in metadata for UI
                metadata["available_layers"] = available_layers
                metadata["layer_count"] = len(available_layers)
                metadata["is_video"] = is_video_layers
                preview_found = True
            
            # For video layers without source file, try to get source from metadata
            if not preview_found and is_video_layers and metadata.get("source_image"):
                source_path = metadata["source_image"]
                # Convert to API path if it's an absolute path
                if source_path.startswith("/"):
                    available_layers["beauty"] = f"api/project/files{source_path}"
                elif source_path.startswith("api/"):
                    available_layers["beauty"] = source_path
                else:
                    # Try to resolve as relative to cache
                    available_layers["beauty"] = f"api/project/cache/{source_path}"
            
            if not preview_found and layer_files:
                # Fallback to first layer as preview if source missing
                preview_file, layer_type = layer_files[0]
                preview = f"api/project/cache/{rel_path}/{preview_file}"
                gen_type = "layers"
                metadata["available_layers"] = available_layers
                metadata["layer_count"] = len(available_layers)
                metadata["is_video"] = is_video_layers
                if is_video_layers:
                    metadata["subtype"] = "video"
                preview_found = True
            
            if not preview_found:
                # No layers found at all, skip this directory
                continue
        else:
            # Look for pattern-based outputs
            # Video preprocessing: {method}.mp4 in preprocess_video_* folders
            if gen_dir.name.startswith("preprocess_video_"):
                # Look for method-named video files (canny.mp4, depth.mp4, etc.)
                video_files = list(gen_dir.glob("*.mp4"))
                if video_files:
                    # Skip source.mp4 if it exists, prefer processed output
                    for vid in video_files:
                        if vid.name != "source.mp4":
                            preview = f"api/project/cache/{rel_path}/{vid.name}"
                            gen_type = "preprocess"
                            # Mark as video preprocessing for frontend
                            metadata["subtype"] = "video"
                            break
                    # If only source.mp4 exists, use it
                    if not preview and video_files:
                        preview = f"api/project/cache/{rel_path}/{video_files[0].name}"
                        gen_type = "preprocess"
                        metadata["subtype"] = "video"
            # Image preprocessors: processed.png or processed_*.png
            elif (gen_dir / "processed.png").exists():
                preview = f"api/project/cache/{rel_path}/processed.png"
                gen_type = "preprocess"
            elif list(gen_dir.glob("processed_*.png")):
                processed_files = list(gen_dir.glob("processed_*.png"))
                preview_file = processed_files[0].name
                preview = f"api/project/cache/{rel_path}/{preview_file}"
                gen_type = "preprocess"
            # Interpolation: interpolated_*.mp4
            elif list(gen_dir.glob("interpolated_*.mp4")):
                interp_files = list(gen_dir.glob("interpolated_*.mp4"))
                preview_file = interp_files[0].name
                preview = f"api/project/cache/{rel_path}/{preview_file}"
                gen_type = "video"
            # Upscaling: upscaled_*.png or upscaled_*.mp4
            elif list(gen_dir.glob("upscaled_*.png")):
                upscaled_files = list(gen_dir.glob("upscaled_*.png"))
                preview_file = upscaled_files[0].name
                preview = f"api/project/cache/{rel_path}/{preview_file}"
                gen_type = "image"
            elif list(gen_dir.glob("upscaled_*.mp4")):
                upscaled_files = list(gen_dir.glob("upscaled_*.mp4"))
                preview_file = upscaled_files[0].name
                preview = f"api/project/cache/{rel_path}/{preview_file}"
                gen_type = "upscale"
                metadata["subtype"] = "video"
            # Fallback: find any image or video
            else:
                image_exts = ['.png', '.jpg', '.jpeg', '.webp', '.exr']
                video_exts = ['.mp4', '.mov', '.webm', '.avi']
                
                # Try to find any image
                for ext in image_exts:
                    image_files = list(gen_dir.glob(f"*{ext}"))
                    if image_files:
                        # Skip source.png and .thumb.jpg files, prefer other images
                        for img in image_files:
                            if img.name != "source.png" and not img.name.endswith('.thumb.jpg'):
                                preview = f"api/project/cache/{rel_path}/{img.name}"
                                gen_type = "image"
                                break
                        if preview:
                            break
                
                # If no image, try video
                if not preview:
                    for ext in video_exts:
                        video_files = list(gen_dir.glob(f"*{ext}"))
                        if video_files:
                            preview = f"api/project/cache/{rel_path}/{video_files[0].name}"
                            gen_type = "video"
                            break
        # Check for video thumbnail (extract filename from preview URL)
        thumbnail_url = None
        if preview and (gen_type == "video" or 
                       (gen_type == "preprocess" and metadata.get("subtype") == "video") or
                       (gen_type == "upscale" and metadata.get("subtype") == "video") or
                       gen_type == "hdr" or
                       (gen_type == "layers" and metadata.get("subtype") == "video")):
            # Extract filename from preview URL (e.g., "api/project/cache/xxx/upscaled_4x.mp4" -> "upscaled_4x.mp4")
            preview_filename = preview.split("/")[-1] if "/" in preview else preview
            thumb_candidates = [
                gen_dir / preview_filename.replace('.mp4', '.thumb.jpg'),
                gen_dir / "thumbnail.jpg",
            ]
            for thumb in thumb_candidates:
                if thumb.exists():
                    thumbnail_url = f"api/project/cache/{rel_path}/{thumb.name}"
                    break

        # Build generation object
        gen_obj = {
            "id": str(rel_path),  # Use full relative path as ID
            "name": metadata.get("display_name"),  # For imports
            "type": gen_type,
            "subtype": metadata.get("subtype"),  # For video preprocessing detection
            "preview": preview,
            "path": preview,  # Alias for drag-drop compatibility
            "sourcePath": source_path,  # Original path for imports
            "date": mtime.strftime("%Y-%m-%d"),
            "timestamp": mtime.strftime("%H:%M:%S"),
            "prompt": metadata.get("prompt", ""),
            # Raw user prompt with #markers intact — preferred when sending the
            # prompt back to a storyboard panel since those fields are #marker-aware.
            "promptSource": metadata.get("prompt_source", ""),
            "seed": metadata.get("seed"),
            "model": metadata.get("model", ""),
            "pinned": is_pinned,
            "thumbnailUrl": thumbnail_url,
            "isSequence": is_sequence,  # For sequence detection in frontend
            "frameCount": frame_count,  # Number of frames for sequences
        }
        if gen_type == "video":
            # AV models (LTX-2.5, MiniMax-H3) leave their audio as a sidecar:
            # those clips can go to DAMMIT. Its mix comes back beside the clip.
            gen_obj["hasAudio"] = (gen_dir / "generated.wav").exists()
            mix = next((gen_dir / n for n in ("generated_dammit.mp4", "generated_dammit.mov")
                        if (gen_dir / n).exists()), None)
            if mix is not None:
                gen_obj["dammitMix"] = f"api/project/cache/{rel_path}/{mix.name}"
        
        #Include metadata for special types that need extra data
        # Layers need available_layers for drag-to-export functionality
        if gen_type == "layers" and metadata.get("available_layers"):
            gen_obj["metadata"] = {
                "available_layers": metadata["available_layers"],
                "layer_count": metadata.get("layer_count", len(metadata["available_layers"])),
                "is_video": metadata.get("is_video", False),
            }
        elif gen_type == "hdr":
            gen_obj["metadata"] = {"is_video": True, **metadata["hdr"]}

        # Apply type-based limits (only for image and video, unlimited for preprocessors/layers)
        should_include = True
        
        if gen_type == "image" and not is_pinned:
            if type_counts["image"] >= img_limit:
                has_more["image"] = True
                should_include = False
            else:
                type_counts["image"] += 1
        elif gen_type == "video" and not is_pinned:
            if type_counts["video"] >= video_limit:
                has_more["video"] = True
                should_include = False
            else:
                type_counts["video"] += 1
        # All other types (preprocess, layers, etc.) are unlimited
        
        if should_include:
            generations.append(gen_obj)
            
            # If this is a video preprocess entry, also emit a sibling image entry
            # for the first frame so it can be dragged into image generation directly.
            if gen_type == "preprocess" and metadata.get("subtype") == "video":
                first_frame_file = gen_dir / "first_frame.png"
                if first_frame_file.exists():
                    first_frame_preview = f"api/project/cache/{rel_path}/first_frame.png"
                    generations.append({
                        "id": f"{str(rel_path)}/first_frame",
                        "name": None,
                        "type": "preprocess",
                        "subtype": "first_frame",
                        "preview": first_frame_preview,
                        "path": first_frame_preview,
                        "sourcePath": None,
                        "date": mtime.strftime("%Y-%m-%d"),
                        "timestamp": mtime.strftime("%H:%M:%S"),
                        "prompt": metadata.get("prompt", ""),
                        "promptSource": metadata.get("prompt_source", ""),
                        "seed": None,
                        "model": metadata.get("model", ""),
                        "pinned": False,
                        "thumbnailUrl": None,
                        "isSequence": False,
                        "frameCount": None,
                    })
    
    print(f"[HISTORY] Loaded {len(generations)} generations (img: {type_counts['image']}/{img_limit}, video: {type_counts['video']}/{video_limit})", flush=True)
    return {"generations": generations, "hasMore": has_more}

@router.get("/generations/layers")
async def list_layer_generations(
    days: int = Query(default=7, description="Number of days to load"),
    pinned: str = Query(default="", description="Comma-separated list of pinned IDs")
):
    """
    List layer generations (depth, normals, crypto) in the project cache.
    Returns entries for the Layers history panel.
    """
    print(f"[HISTORY] Fetching layer generations (days={days})", flush=True)
    
    if not _cache_root:
        return []
    
    try:
        project_cache = get_project_cache_dir()
    except RuntimeError:
        return []
    
    if not project_cache.exists():
        return []
    
    pinned_ids = set(p.strip() for p in pinned.split(",") if p.strip())
    
    if days > 0:
        cutoff = datetime.now() - timedelta(days=days)
    else:
        cutoff = None
    
    entries = []
    
    # Look for layer outputs in preprocess directories
    layer_types = {
        "depth.mp4": ("depth", "Depth Video"),
        "depth.png": ("depth", "Depth"),
        "depth.exr": ("depth", "Depth EXR"),
        "normals.mp4": ("normals", "Normals Video"),
        "normals.png": ("normals", "Normals"),
        "normals.exr": ("normals", "Normals EXR"),
        "crypto.mp4": ("crypto", "Cryptomatte Video"),
        "crypto.png": ("crypto", "Cryptomatte"),
        "crypto.exr": ("crypto", "Cryptomatte EXR"),
    }
    
    for gen_dir in sorted(project_cache.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if not gen_dir.is_dir():
            continue
        
        if not gen_dir.name.startswith("preprocess_") and not gen_dir.name.startswith("layers_"):
            continue
        
        # Get path relative to cache root for URL building
        try:
            rel_path = _url_path(gen_dir.relative_to(_cache_root))
        except ValueError:
            rel_path = _url_path(Path(gen_dir.name))
        
        # Check for layer files
        for filename, (layer_type, label) in layer_types.items():
            layer_path = gen_dir / filename
            if not layer_path.exists():
                continue
            
            stat = layer_path.stat()
            mtime = datetime.fromtimestamp(stat.st_mtime)
            
            # Date filter - use full relative path for IDs
            layer_id = f"{rel_path}/{layer_type}"
            is_pinned = layer_id in pinned_ids or f"{gen_dir.name}/{layer_type}" in pinned_ids
            if cutoff and mtime < cutoff and not is_pinned:
                continue
            
            # Load metadata
            metadata_path = gen_dir / "metadata.json"
            metadata = {}
            if metadata_path.exists():
                try:
                    with open(metadata_path) as f:
                        metadata = json.load(f)
                except:
                    pass
            
            api_path = f"api/project/cache/{rel_path}/{filename}"
            
            entries.append({
                "id": layer_id,
                "name": f"{rel_path}/{label}",
                "type": "layers",
                "subtype": layer_type,
                "path": api_path,
                "preview": api_path,
                "date": mtime.strftime("%Y-%m-%d"),
                "timestamp": mtime.strftime("%H:%M:%S"),
                "size": stat.st_size,
                "prompt": metadata.get("prompt", ""),
                "seed": metadata.get("seed"),
                "model": metadata.get("model", ""),
                "pinned": is_pinned,
                "parentDir": str(rel_path),
            })
    
    return entries

# Replace the register_import function in project_endpoints.py (lines 1173-1260)
# with this version that handles image sequences

@router.post("/import")
async def register_import(data: dict = Body(...)):
    """
    Register an imported asset in history.
    
    Creates an import_### directory with metadata pointing to the original file.
    No copying or symlinking - just a reference. This means:
    - Zero disk duplication
    - Re-renders (e.g., Blender depth passes) automatically update
    - Files served directly from original location
    
    Supports image sequences with printf patterns like %04d.
    
    Args (in body):
        path: Source file path (absolute) - for sequences, this is the printf pattern
        name: Display name (optional)
        auto_pin: Whether to auto-pin (default: True)
        first_frame: First frame number (for sequences, optional)
        last_frame: Last frame number (for sequences, optional)
        frame_count: Number of frames (for sequences, optional)
        frame_pattern: Original pattern with #### (for sequences, optional)
    
    Returns:
        Import info including the new history ID
    """
    import re
    import glob as glob_module
    
    source_path = data.get("path")
    display_name = data.get("name")
    auto_pin = data.get("auto_pin", True)
    
    # Sequence metadata (passed from MediaUploader for sequences)
    first_frame = data.get("first_frame")
    last_frame = data.get("last_frame")
    frame_count = data.get("frame_count")
    frame_pattern = data.get("frame_pattern")
    
    if not source_path:
        raise HTTPException(status_code=400, detail="No path provided")
    
    source = Path(source_path)
    
    # Check if this is a sequence path (contains printf pattern like %04d)
    is_sequence = '%' in source_path and 'd' in source_path
    
    if is_sequence:
        # For sequences, verify at least one frame exists
        # Convert printf pattern to glob: /path/to/file_%04d.png -> /path/to/file_*.png
        glob_pattern = re.sub(r'%\d*d', '*', source_path)
        matching_files = sorted(glob_module.glob(glob_pattern))
        
        if not matching_files:
            raise HTTPException(status_code=404, detail=f"No frames found matching pattern: {source_path}")
        
        # Extract first frame path for thumbnail/preview
        first_frame_path = Path(matching_files[0])
        
        # Try to determine frame range if not provided
        if first_frame is None or last_frame is None or frame_count is None:
            # Extract frame numbers from filenames
            frame_numbers = []
            
            for f in matching_files:
                # Try to extract number from filename
                name = Path(f).stem
                # Find the number at the end or after underscore/dot
                num_match = re.search(r'(\d+)$', name)
                if num_match:
                    frame_numbers.append(int(num_match.group(1)))
            
            if frame_numbers:
                first_frame = min(frame_numbers)
                last_frame = max(frame_numbers)
                frame_count = len(frame_numbers)
        
        media_type = "sequence"
        
    else:
        # Regular file - must exist
        if not source.exists():
            raise HTTPException(status_code=404, detail=f"File not found: {source_path}")
        first_frame_path = source
        
        # Determine media type from extension
        ext = source.suffix.lower()
        if ext in ['.mp4', '.mov', '.webm', '.avi', '.mkv']:
            media_type = "video"
        elif ext in ['.png', '.jpg', '.jpeg', '.webp', '.bmp', '.tiff', '.tif']:
            media_type = "image"
        elif ext in ['.exr', '.dpx']:
            media_type = "exr"
        else:
            media_type = "unknown"
    
    # Get project cache directory
    try:
        project_cache = get_project_cache_dir()
    except RuntimeError:
        raise HTTPException(status_code=400, detail="Project system not initialized")
    
    # Create import directory (just for metadata)
    import_dir = get_generation_output_dir("import")
    
    # Determine display name
    if not display_name:
        if is_sequence and frame_pattern:
            display_name = f"{frame_pattern} [{first_frame}-{last_frame}]" if first_frame and last_frame else frame_pattern
        elif is_sequence:
            # Convert printf to hash notation for display
            base_name = Path(source_path).name
            hash_name = re.sub(r'%(\d*)d', lambda m: '#' * (int(m.group(1)) if m.group(1) else 4), base_name)
            display_name = f"{hash_name} [{first_frame}-{last_frame}]" if first_frame and last_frame else hash_name
        else:
            display_name = source.name
    
    # Save metadata with reference to original path (no copying!)
    metadata = {
        "timestamp": datetime.now().isoformat(),
        "source_path": str(source_path),
        "display_name": display_name,
        "media_type": media_type,
        "link_type": "reference",  # Just a pointer, no duplication
        "imported": True,
        "is_sequence": is_sequence,
    }
    
    # Add sequence-specific metadata
    if is_sequence:
        metadata["first_frame"] = first_frame
        metadata["last_frame"] = last_frame
        metadata["frame_count"] = frame_count
        metadata["frame_pattern"] = frame_pattern
        metadata["first_frame_path"] = str(first_frame_path)
    
    metadata_path = import_dir / "metadata.json"
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    # Build the import ID (relative path from cache root)
    try:
        rel_path = _url_path(import_dir.relative_to(_cache_root))
        import_id = str(rel_path)
    except ValueError:
        import_id = import_dir.name
    
    # Build API path for serving
    # For sequences, use the first frame for preview
    if is_sequence:
        api_path = f"api/project/files{first_frame_path}"
    else:
        api_path = f"api/project/files{source}"
    
    print(f"[IMPORT] Registered: {display_name} -> {import_id} (reference only, no copy)", flush=True)
    if is_sequence:
        print(f"[IMPORT]   Sequence: frames {first_frame}-{last_frame} ({frame_count} frames)", flush=True)
    
    return {
        "success": True,
        "id": import_id,
        "path": api_path,
        "name": display_name,
        "media_type": media_type,
        "auto_pin": auto_pin,
        "is_sequence": is_sequence,
        "first_frame": first_frame,
        "last_frame": last_frame,
        "frame_count": frame_count,
    }
@router.get("/generations/{gen_id:path}/metadata")
async def get_generation_metadata(gen_id: str):
    """
    Return the raw metadata.json for a generation.
    Used by the frontend to reload settings from a history item.
    gen_id is a cache-relative path, e.g. fuktest_shot01_251229/img_gen_003
    """
    if not _cache_root:
        raise HTTPException(status_code=400, detail="No project loaded")

    # Strip /first_frame suffix added by history scanner for companion stills
    if gen_id.endswith("/first_frame"):
        gen_id = gen_id[: -len("/first_frame")]

    gen_dir = _cache_root / gen_id

    # Security check
    try:
        gen_dir.resolve().relative_to(_cache_root.resolve())
    except ValueError:
        raise HTTPException(status_code=403, detail="Invalid generation ID")

    metadata_path = gen_dir / "metadata.json"
    if not metadata_path.exists():
        raise HTTPException(status_code=404, detail="No metadata for this generation")

    try:
        with open(metadata_path) as f:
            return json.load(f)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to read metadata: {e}")


def _resolve_media_url_to_path(url: str) -> Optional[Path]:
    """
    Map a frontend media URL back to a real file on disk.

    Handles the two schemes the history panel emits:
      - api/project/cache/<rel>   → cache root (project, then default)
      - api/project/files/<abs>   → absolute path (imports / external refs)

    Returns a validated Path within an allowed root, or None.
    """
    if not url:
        return None
    u = url.lstrip("/")
    for prefix in ("api/project/cache/", "project/cache/"):
        if u.startswith(prefix):
            rel = u[len(prefix):]
            for root in (_cache_root, _default_cache_root):
                if not root:
                    continue
                candidate = (root / rel)
                try:
                    candidate.resolve().relative_to(root.resolve())
                except ValueError:
                    continue
                if candidate.exists() and candidate.is_file():
                    return candidate
            return None
    for prefix in ("api/project/files/", "project/files/"):
        if u.startswith(prefix):
            abs_path = url_path_to_abs(u[len(prefix):])
            allowed = [Path.home(), _temp_root()]
            if _project_folder:
                allowed.append(Path(_project_folder))
            resolved = abs_path.resolve()
            for root in allowed:
                try:
                    resolved.relative_to(root.resolve())
                except ValueError:
                    continue
                if abs_path.exists() and abs_path.is_file():
                    return abs_path
            return None
    return None


@router.post("/generations/export")
async def export_generation(data: dict = Body(...)):
    """
    Copy a generation's output file (png/mp4/…) to a location the user chose in
    the in-app file browser (save mode). Lets finished generations be pulled
    out of the project cache for sharing/approval without hunting through
    cache folders.

    Body:
        source:    the generation's preview/path URL
                   (e.g. "api/project/cache/<rel>/generated.png")
        dest:      absolute destination file path
        overwrite: replace an existing file (the browser asks the user first)
    """
    from file_browser_endpoints import browse_roots, _within_roots

    if not _cache_root:
        raise HTTPException(status_code=400, detail="No project loaded")

    source = (data.get("source") or "").strip()
    if not source:
        raise HTTPException(status_code=400, detail="No source file specified")
    dest = (data.get("dest") or "").strip()
    if not dest:
        raise HTTPException(status_code=400, detail="No destination specified")

    src_path = _resolve_media_url_to_path(source)
    if src_path is None:
        raise HTTPException(status_code=404, detail="Source file not found")

    dest_path = Path(dest)
    if not dest_path.is_absolute():
        raise HTTPException(status_code=400, detail="Destination must be an absolute path")
    # The same folders the file browser can list
    if not _within_roots(dest_path.parent, browse_roots()):
        raise HTTPException(status_code=403, detail=f"Outside the folders FUK can browse: {dest_path.parent}")
    if dest_path.is_dir():
        raise HTTPException(status_code=400, detail=f"{dest_path.name} is a folder")
    if dest_path.exists() and not data.get("overwrite"):
        raise HTTPException(status_code=409, detail=f"{dest_path.name} already exists")
    if dest_path.exists() and dest_path.resolve() == src_path.resolve():
        raise HTTPException(status_code=400, detail="That is the generation's own file")

    def _copy():
        import shutil
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_path, dest_path)

    try:
        await run_in_threadpool(_copy)   # mp4s can be large
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to save: {e}")

    print(f"[HISTORY] Exported {src_path} -> {dest_path}", flush=True)
    return {"success": True, "path": str(dest_path), "directory": str(dest_path.parent)}


@router.delete("/generations/{gen_id:path}")
async def delete_generation(gen_id: str):
    """Delete a generation directory or specific layer file"""
    if not _cache_root:
        raise HTTPException(status_code=400, detail="No project loaded")
    
    # gen_id is now relative to _cache_root, e.g.:
    # - "fuktest_shot08_260110/video_002" 
    # - "fuktest_shot08_260110/preprocess_001/depth" (layer-specific)
    
    # For layer-specific IDs, remove the layer type suffix to get the directory
    # Layer IDs end with /depth, /normals, /crypto
    layer_suffixes = ['/depth', '/normals', '/crypto']
    dir_id = gen_id
    for suffix in layer_suffixes:
        if gen_id.endswith(suffix):
            dir_id = gen_id[:-len(suffix)]
            break
    
    # Build path relative to cache root
    gen_dir = _cache_root / dir_id
    
    # Security check - must be within cache root
    try:
        gen_dir.resolve().relative_to(_cache_root.resolve())
    except ValueError:
        raise HTTPException(status_code=403, detail="Invalid generation ID")
    
    if not gen_dir.exists():
        raise HTTPException(status_code=404, detail="Generation not found")
    
    if not gen_dir.is_dir():
        raise HTTPException(status_code=400, detail="Not a generation directory")
    
    # Delete the directory
    import shutil
    try:
        shutil.rmtree(gen_dir)
        print(f"[HISTORY] Deleted generation: {dir_id}", flush=True)
        return {"success": True, "deleted": dir_id}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to delete: {str(e)}")


# ============================================================================
# Vote Storage
#
# Votes are stored in data/votes/up/ and data/votes/down/ at the FUK root,
# one JSON file per voted generation, named {project}__{sanitized_id}.json.
#
# Each file captures the full metadata.json payload plus a vote envelope so
# the data is self-contained for later analysis (seeds, prompts, LoRA weights,
# guidance scales, etc.) without needing to re-open the originating project.
#
# votes/up/   — positive votes
# votes/down/ — negative votes
#
# A clear (vote=0) deletes the file from whichever folder it's in.
# Re-voting moves the file between folders atomically via rename.
# ============================================================================

_VOTES_ROOT = _DATA_DIR / "votes"


def _vote_dirs() -> tuple:
    """Return (up_dir, down_dir), creating them on first use."""
    up = _VOTES_ROOT / "up"
    down = _VOTES_ROOT / "down"
    up.mkdir(parents=True, exist_ok=True)
    down.mkdir(parents=True, exist_ok=True)
    return up, down


def _vote_filename(generation_id: str) -> str:
    """
    Stable filename for a generation vote file.
    generation_id is a relative cache path like:
        fuktest_shot01_251229/img_gen_003
    We sanitise path separators to __ so it's a flat filename.
    """
    sanitized = generation_id.replace("/", "__").replace("\\", "__")
    return f"{sanitized}.json"


def _find_existing_vote(filename: str):
    """
    Return (path, vote_value) if a vote file already exists in up/ or down/,
    else (None, 0).
    """
    up_dir, down_dir = _vote_dirs()
    up_path = up_dir / filename
    down_path = down_dir / filename
    if up_path.exists():
        return up_path, 1
    if down_path.exists():
        return down_path, -1
    return None, 0


def _load_metadata_for_generation(generation_id: str) -> Dict[str, Any]:
    """
    Resolve the metadata.json for a generation ID.
    generation_id is a cache-relative path, e.g. shot01_251229/img_gen_003.
    Falls back to empty dict if not found (non-fatal).
    """
    if not _cache_root:
        return {}
    metadata_path = _cache_root / generation_id / "metadata.json"
    if not metadata_path.exists():
        return {}
    try:
        with open(metadata_path) as f:
            return json.load(f)
    except Exception:
        return {}


def _get_all_votes() -> Dict[str, int]:
    """Scan up/ and down/ folders and return {generation_id: 1|-1}."""
    up_dir, down_dir = _vote_dirs()
    result = {}

    for vote_file in up_dir.glob("*.json"):
        # Reverse the filename sanitisation to recover the generation ID
        gen_id = vote_file.stem.replace("__", "/")
        result[gen_id] = 1

    for vote_file in down_dir.glob("*.json"):
        gen_id = vote_file.stem.replace("__", "/")
        result[gen_id] = -1

    return result


class SaveVoteRequest(BaseModel):
    id: str        # generation ID (cache-relative path)
    vote: int      # 1 = up, -1 = down, 0 = clear


@router.get("/votes")
async def get_votes():
    """Return all current votes as {generation_id: 1|-1}."""
    return _get_all_votes()


@router.post("/votes")
async def save_vote(request: SaveVoteRequest):
    """
    Save, move, or clear a vote for a generation.

    On vote=1 or vote=-1: writes a JSON file containing the full metadata
    payload for that generation into the appropriate up/ or down/ folder.
    If a file already exists in the opposite folder it is removed first.

    On vote=0: deletes whichever file exists (clear/undo).
    """
    up_dir, down_dir = _vote_dirs()
    filename = _vote_filename(request.id)

    existing_path, existing_value = _find_existing_vote(filename)

    if request.vote == 0:
        # Clear — just delete if present
        if existing_path and existing_path.exists():
            existing_path.unlink()
        return {"success": True, "id": request.id, "vote": 0}

    # Determine target directory
    target_dir = up_dir if request.vote == 1 else down_dir
    target_path = target_dir / filename

    # Remove from opposite folder if it was there
    if existing_path and existing_path != target_path:
        existing_path.unlink(missing_ok=True)

    # Skip writing if already in the right place
    if not target_path.exists():
        # Harvest full metadata for this generation
        gen_metadata = _load_metadata_for_generation(request.id)

        vote_record = {
            "vote": request.vote,
            "voted_at": datetime.now().isoformat(),
            "generation_id": request.id,
            "project_cache": str(_cache_root) if _cache_root else None,
            # Full generation context for later analysis
            "metadata": gen_metadata,
        }

        with open(target_path, "w") as f:
            json.dump(vote_record, f, indent=2)

    return {"success": True, "id": request.id, "vote": request.vote}


def setup_project_routes(app):
    """Setup project routes on FastAPI app"""
    app.include_router(router)

# ============================================================================
# Dynamic File Serving (replaces static mount for project cache)
# ============================================================================

@router.get("/cache/{file_path:path}")
async def serve_cache_file(
    file_path: str,
    request: Request,
    size: Optional[str] = Query(default=None, description="thumb | preview: serve a cached downscale"),
):
    """
    Dynamically serve files from the project cache directory.
    This allows the cache location to change when projects are opened.

    Falls back to default cache if file not found in project cache.

    URL: /api/project/cache/{relative_path}
    Example: /api/project/cache/fuktest_shot01_251229/img_gen_001/generated.png
    """
    if not _cache_root and not _default_cache_root:
        raise HTTPException(status_code=503, detail="Cache not initialized. Please restart the server.")
    
    # Try current cache root first
    full_path = None
    tried_paths = []
    
    if _cache_root:
        candidate = _cache_root / file_path
        tried_paths.append(str(candidate))
        if candidate.exists() and candidate.is_file():
            full_path = candidate
    
    # Fall back to default cache if not found
    if not full_path and _default_cache_root and _default_cache_root != _cache_root:
        candidate = _default_cache_root / file_path
        tried_paths.append(str(candidate))
        if candidate.exists() and candidate.is_file():
            full_path = candidate
    
    if not full_path:
        raise HTTPException(
            status_code=404, 
            detail=f"File not found: {file_path}. Tried: {', '.join(tried_paths)}"
        )
    
    # Security: ensure path is within one of the cache roots
    try:
        if _cache_root:
            full_path.resolve().relative_to(_cache_root.resolve())
    except ValueError:
        try:
            if _default_cache_root:
                full_path.resolve().relative_to(_default_cache_root.resolve())
        except ValueError:
            raise HTTPException(status_code=403, detail="Access denied")

    # Downscaled previews, and EXRs converted so browsers can display them
    image_response = await _image_response(full_path, size, request)
    if image_response is not None:
        return image_response

    # Determine content type
    content_type, _ = mimetypes.guess_type(str(full_path))
    if content_type is None:
        content_type = "application/octet-stream"

    # For video files, support HTTP range requests so browsers can seek/play
    if content_type and content_type.startswith("video/"):
        file_size = full_path.stat().st_size
        range_header = request.headers.get("range")
        
        if range_header:
            try:
                range_val = range_header.replace("bytes=", "")
                start_str, end_str = range_val.split("-")
                start = int(start_str) if start_str else 0
                end = int(end_str) if end_str else file_size - 1
            except Exception:
                start, end = 0, file_size - 1
            
            end = min(end, file_size - 1)
            chunk_size = end - start + 1
            
            def iter_range():
                with open(full_path, "rb") as f:
                    f.seek(start)
                    remaining = chunk_size
                    while remaining > 0:
                        data = f.read(min(65536, remaining))
                        if not data:
                            break
                        remaining -= len(data)
                        yield data
            
            return StreamingResponse(
                iter_range(),
                status_code=206,
                media_type=content_type,
                headers={
                    "Content-Range": f"bytes {start}-{end}/{file_size}",
                    "Accept-Ranges": "bytes",
                    "Content-Length": str(chunk_size),
                },
            )
        else:
            def iter_file():
                with open(full_path, "rb") as f:
                    while chunk := f.read(65536):
                        yield chunk
            
            return StreamingResponse(
                iter_file(),
                media_type=content_type,
                headers={
                    "Accept-Ranges": "bytes",
                    "Content-Length": str(file_size),
                },
            )
    
    # Serve inline so the file renders in <img>/<video> tags. Passing filename=
    # makes Starlette emit `Content-Disposition: attachment`, which tells the
    # browser to download rather than display.
    return FileResponse(
        path=full_path,
        media_type=content_type,
        filename=full_path.name,
        content_disposition_type="inline",
    )

@router.get("/debug")
async def debug_project_state():
    """Debug endpoint to check project system state"""
    return {
        "project_folder": str(_project_folder) if _project_folder else None,
        "cache_root": str(_cache_root) if _cache_root else None,
        "default_cache_root": str(_default_cache_root) if _default_cache_root else None,
        "cache_exists": _cache_root.exists() if _cache_root else False,
        "project_state_keys": list(_project_state.keys()) if _project_state else [],
    }

def get_cache_root() -> Optional[Path]:
    """Get current cache root (for external use)"""
    return _cache_root

def get_default_cache_root() -> Optional[Path]:
    """Get the default cache root (original location before any project was opened)"""
    return _default_cache_root

def get_project_folder() -> Optional[Path]:
    """Get the active project folder (for external use, e.g. storyboard manifest)."""
    pin = _pinned.get()
    return pin["folder"] if pin else _project_folder

def get_project_state() -> Optional[Dict[str, Any]]:
    """Get the currently loaded project (shot) state."""
    pin = _pinned.get()
    return pin["state"] if pin else _project_state


def get_current_filename() -> Optional[str]:
    """The shot file the loaded state came from (None before one is loaded)."""
    return _current_filename


# ============================================================================
# Shot edits from outside the web UI
# ============================================================================
#
# The web UI holds the open shot in memory and autosaves all of it, so a shot
# written by anything else (the PhotoCraft panel) would be overwritten by its
# next autosave. patch_shot_file() writes under a lock and counts the edit per
# file; the web UI polls /api/project/external-edits and reloads a shot whose
# count moved. Its own saves don't count, so it never reloads its own writes.

_shot_write_lock = threading.RLock()
_external_edits: Dict[str, int] = {}


def patch_shot_file(filename: str, fn) -> Dict[str, Any]:
    """Read-modify-write one shot file: `fn(state)` edits the dict in place.

    Keeps the in-memory state current when it is the loaded shot, and counts an
    external edit so an open web UI reloads it. Returns the new state.
    """
    global _project_state
    if not _project_folder:
        raise RuntimeError("No project folder set")
    path = Path(_project_folder) / filename
    if not _is_shot_file(path) or path.parent != Path(_project_folder):
        raise ValueError(f"Not a shot file: {filename}")
    with _shot_write_lock:
        state = json.loads(path.read_text())
        fn(state)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(state, indent=2))
        os.replace(tmp, path)
        if filename == _current_filename:
            _project_state = state
        _external_edits[filename] = _external_edits.get(filename, 0) + 1
    return state


@router.get("/external-edits")
async def external_edits():
    """Per shot file, how many times something other than the web UI wrote it."""
    return {"versions": dict(_external_edits)}

# ============================================================================
# Image Preview Serving
# ============================================================================

def _preview_cache_dir() -> Path:
    """Previews live with the project cache, so they go when the project does."""
    if _cache_root:
        return Path(_cache_root) / PREVIEW_CACHE_DIRNAME
    return Path.home() / ".cache" / "fuk" / "previews"


async def _image_response(full_path: Path, size: Optional[str], request: Request):
    """
    Serve a downscaled preview (`size` = thumb|preview) or a browser-ready
    copy of an EXR. Returns None when the original file should be served as-is.

    Conversion runs in a worker thread: it used to run inline, which stalled
    the whole server (progress streams included) while an EXR was converted.
    """
    suffix = full_path.suffix.lower()
    if size not in PREVIEW_SIZES or suffix not in PREVIEWABLE_SUFFIXES:
        size = None
    if size is None and suffix != ".exr":
        return None

    cache_dir = _preview_cache_dir()
    try:
        if size is None:
            out = await run_in_threadpool(get_exr_png, full_path, cache_dir)
            return FileResponse(out, media_type="image/png")

        # Outputs can be overwritten in place (reruns), so the browser
        # revalidates every time; an unchanged source answers 304.
        etag = source_etag(full_path, size)
        cache_headers = {"ETag": etag, "Cache-Control": "no-cache"}
        if request.headers.get("if-none-match") == etag:
            return Response(status_code=304, headers=cache_headers)
        out = await run_in_threadpool(get_preview, full_path, size, cache_dir)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Could not build preview: {e}")
    if out is None:
        return None
    return FileResponse(out, media_type="image/webp", headers=cache_headers)


# ============================================================================
# External File Serving (for imports and files outside cache)
# ============================================================================

@router.get("/files/{file_path:path}")
async def serve_external_file(
    file_path: str,
    request: Request,
    size: Optional[str] = Query(default=None, description="thumb | preview: serve a cached downscale"),
):
    """
    Serve files from absolute paths (for imports and external references).
    
    URL: /api/project/files/{absolute_path_without_leading_slash}
    Example: /api/project/files/home/brad/Projects/projects/fukTests/assets/images/test.png
    
    Security: Only serves files from allowed directories (project assets, common media paths)
    """
    # Reconstruct absolute path
    full_path = url_path_to_abs(file_path)
    
    if not full_path.exists():
        raise HTTPException(status_code=404, detail=f"File not found: {full_path}")
    
    if not full_path.is_file():
        raise HTTPException(status_code=400, detail=f"Not a file: {full_path}")
    
    # Security: Check if file is in an allowed location
    allowed_roots = [
        Path.home(),  # User's home directory
        _temp_root(),  # Temp files
    ]
    
    # Add project folder if loaded
    if _project_folder:
        allowed_roots.append(Path(_project_folder))
    
    # Check if path is under an allowed root
    is_allowed = False
    resolved_path = full_path.resolve()
    
    for allowed_root in allowed_roots:
        try:
            resolved_path.relative_to(allowed_root.resolve())
            is_allowed = True
            break
        except ValueError:
            continue
    
    if not is_allowed:
        raise HTTPException(status_code=403, detail="Access denied - path not in allowed locations")

    # Downscaled previews, and EXRs converted so browsers can display them
    image_response = await _image_response(full_path, size, request)
    if image_response is not None:
        return image_response

    # Determine content type
    content_type, _ = mimetypes.guess_type(str(full_path))
    if content_type is None:
        content_type = "application/octet-stream"

    # Serve inline so the file renders in <img>/<video> tags. Passing filename=
    # makes Starlette emit `Content-Disposition: attachment`, which tells the
    # browser to download rather than display.
    return FileResponse(
        path=full_path,
        media_type=content_type,
        filename=full_path.name,
        content_disposition_type="inline",
    )