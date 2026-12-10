"""
TRELLIS single-image reconstruction (Tier 1): host side, for both TRELLIS
(v1) and TRELLIS.2.

Runs in FUK's main venv but executes nothing itself: it writes a job file,
launches the variant's worker under that variant's isolated interpreter, and
streams the subprocess's output into FUK's console panel.

The isolation is deliberate. Both variants need torch 2.6/cu126 plus CUDA
extensions (v1: spconv, nvdiffrast, diff_gaussian_rasterization; v2: CuMesh,
FlexGEMM, o-voxel, nvdiffrast); the main venv runs torch 2.9/cu130 for Qwen
and Wan. Installing one into the other breaks generation, so they stay apart
and talk over a subprocess boundary.

Set up an environment with:
    bash fuk/core/threed/install_trellis_env.sh     (TRELLIS, ~18 GB)
    bash fuk/core/threed/install_trellis2_env.sh    (TRELLIS.2)

Sources: https://github.com/microsoft/TRELLIS     (Microsoft, MIT)
         https://github.com/microsoft/TRELLIS.2   (Microsoft, MIT)
"""

from __future__ import annotations

import json
import os
import sys
import subprocess
import threading
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .mesh_export import _log
from .trellis_worker import RESULT_MARKER

_THREED_DIR = Path(__file__).resolve().parent
_VENDOR_DIR = _THREED_DIR.parent.parent / "vendor"


@dataclass(frozen=True)
class Variant:
    """One TRELLIS generation: where its source, env and worker live."""
    key: str                  # models.json "backend" value
    label: str                # shown in logs and errors
    src: Path                 # vendored source tree
    package: str              # top-level package inside src
    env_root: Path
    worker: Path
    install_script: str       # repo-relative, for hints
    python_override: str      # env var that points at a different interpreter
    default_weights: str
    size: str                 # rough env size, for hints
    setup_flag: str           # setup.sh opt-in variable
    timeout: int
    # (needle in worker output, progress fraction, label). Progress is coarse:
    # each recognised milestone bumps the bar.
    milestones: Tuple[Tuple[str, float, str], ...]

    @property
    def env_python(self) -> Path:
        return self.env_root / "env" / "bin" / "python"

    # Written by the install script only after every import the mesh path
    # needs has been verified inside the isolated env. An interpreter existing
    # proves nothing: a half-finished build leaves one behind.
    @property
    def ready_marker(self) -> Path:
        return self.env_root / "READY"

    @property
    def install_hint(self) -> str:
        return f"Run: bash {self.install_script}"


VARIANTS: Dict[str, Variant] = {
    "trellis": Variant(
        key="trellis",
        label="TRELLIS",
        src=_VENDOR_DIR / "TRELLIS",
        package="trellis",
        env_root=_VENDOR_DIR / "TRELLIS_ENV",
        worker=_THREED_DIR / "trellis_worker.py",
        install_script="fuk/core/threed/install_trellis_env.sh",
        python_override="FUK_TRELLIS_PYTHON",
        default_weights="microsoft/TRELLIS-image-large",
        size="~18 GB",
        setup_flag="FUK_INSTALL_TRELLIS_ENV",
        timeout=1800,
        # Mesh postprocessing is the long tail: to_glb simplifies, fills holes
        # with a 1000-view render pass and bakes a texture, which on a large
        # SLAT mesh runs for minutes. Its tqdm output is relayed so the
        # console keeps moving; without that this stage looks like a hang.
        milestones=(
            ("pipeline loaded", 0.30, "Weights loaded"),
            ("running SLAT", 0.40, "Generating structured latents"),
            ("generation complete", 0.60, "Decoding geometry"),
            ("raw mesh:", 0.65, "Mesh decoded"),
            ("postprocessing mesh", 0.70, "Postprocessing mesh (this is the slow part)"),
            ("Simplifying", 0.75, "Simplifying mesh"),
            ("Filling holes", 0.80, "Filling holes"),
            ("Parametrizing", 0.86, "Unwrapping UVs"),
            ("Baking texture", 0.90, "Baking texture"),
            ("wrote mesh", 0.96, "Writing outputs"),
        ),
    ),
    "trellis2": Variant(
        key="trellis2",
        label="TRELLIS.2",
        src=_VENDOR_DIR / "TRELLIS2",
        package="trellis2",
        env_root=_VENDOR_DIR / "TRELLIS2_ENV",
        worker=_THREED_DIR / "trellis2_worker.py",
        install_script="fuk/core/threed/install_trellis2_env.sh",
        python_override="FUK_TRELLIS2_PYTHON",
        default_weights="microsoft/TRELLIS.2-4B",
        size="~20 GB",
        setup_flag="FUK_INSTALL_TRELLIS2_ENV",
        # The 1536 cascade plus a 4K bake runs well past v1's worst case.
        timeout=2700,
        # The needles after "postprocessing mesh" are o_voxel.to_glb's own
        # verbose prints.
        milestones=(
            ("pipeline loaded", 0.25, "Weights loaded"),
            ("input:", 0.28, "Preparing input"),
            ("sampling", 0.32, "Sampling sparse structure, shape and texture"),
            ("generation complete", 0.60, "Decoding geometry"),
            ("raw mesh:", 0.64, "Mesh decoded"),
            ("postprocessing mesh", 0.66, "Postprocessing mesh"),
            ("Cleaning mesh", 0.70, "Cleaning mesh"),
            ("After remeshing", 0.76, "Remeshed"),
            ("Parameterizing", 0.80, "Unwrapping UVs"),
            ("Sampling attributes", 0.88, "Baking PBR textures"),
            ("Finalizing mesh", 0.93, "Finalising mesh"),
            ("wrote mesh", 0.96, "Writing outputs"),
        ),
    ),
}

# Back-compat for callers that predate TRELLIS.2.
INSTALL_HINT = VARIANTS["trellis"].install_hint


def variant(key: Optional[str] = None) -> Variant:
    """The variant for a models.json "backend" value (default: v1)."""
    key = key or "trellis"
    if key not in VARIANTS:
        raise ValueError(f"Unknown TRELLIS backend '{key}'. Known: {', '.join(VARIANTS)}")
    return VARIANTS[key]


def env_python(backend: Optional[str] = None) -> Optional[Path]:
    """Interpreter for a variant's isolated environment, or None if not installed."""
    v = variant(backend)
    override = os.environ.get(v.python_override)
    if override and Path(override).exists():
        return Path(override)
    return v.env_python if v.env_python.exists() else None


def availability(backend: Optional[str] = None) -> Dict[str, Any]:
    """Report whether a variant can run, and what's missing if it can't."""
    v = variant(backend)
    src_rel = f"vendor/{v.src.name}"
    env_rel = f"vendor/{v.env_root.name}/env"
    missing = []
    if not (v.src / v.package / "pipelines").exists():
        missing.append(f"{v.label} source ({src_rel})")
    if env_python(v.key) is None:
        missing.append(f"isolated environment ({env_rel})")
    elif not v.ready_marker.exists() and not os.environ.get(v.python_override):
        missing.append("CUDA extensions (environment built but incomplete)")
    return {
        "available": not missing,
        "missing": missing,
        "hint": _install_hint(v) if missing else None,
    }


def _install_hint(v: Variant) -> str:
    # Release installs don't ship the TRELLIS trees (Linux-only, optional, and
    # each env is ~20 GB), so the script alone can't help there.
    if sys.platform == "win32":
        return "Linux only. Multi-view 3D (VGGT) works on Windows."
    if not (v.src / v.package / "pipelines").exists():
        return (f"Optional, Linux only ({v.size}). Needs a git checkout: "
                f"{v.setup_flag}=1 ./setup.sh")
    return v.install_hint


def resolve_weights(entry: dict, backend: Optional[str] = None) -> str:
    configured = entry.get("path")
    if configured:
        expanded = Path(configured).expanduser()
        if expanded.exists():
            return str(expanded)
    return entry.get("model_id", variant(backend).default_weights)


_TIMEOUT_ADVICE = {
    "trellis": ("Mesh postprocessing is the usual cause: a dense SLAT mesh can spend "
                "minutes filling holes. Turn off 'Fill holes' or raise 'Simplify', "
                "then try again."),
    "trellis2": ("The 1536 cascade and a 4096px bake are the slow settings. Drop "
                 "the resolution to 1024, the texture to 2048 or the face target, "
                 "then try again."),
}


def reconstruct(
    image: str,
    output_dir: Path,
    entry: dict,
    export_formats: List[str],
    backend: Optional[str] = None,
    progress_callback=None,
    timeout: Optional[int] = None,
    **params: Any,
) -> Dict[str, Any]:
    """Reconstruct a mesh from a single image via a variant's isolated env.

    `params` go into the job file untouched (seed, steps, cfg_strength, …);
    each worker reads the keys it understands, so the two variants can take
    different settings without this function knowing about either.
    """
    v = variant(backend)
    timeout = timeout or v.timeout
    status = availability(v.key)
    if not status["available"]:
        raise RuntimeError(
            f"{v.label} is not installed: " + ", ".join(status["missing"])
            + f"\n  {status['hint'] or v.install_hint}"
        )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    job = {
        "image": str(image),
        "output_dir": str(output_dir),
        "weights": resolve_weights(entry, v.key),
        "trellis_src": str(v.src),
        "export_formats": export_formats,
        **params,
    }

    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
        json.dump(job, fh)
        job_path = Path(fh.name)

    python = env_python(v.key)
    _log(f"Launching {v.label} worker under {python}")
    if progress_callback:
        progress_callback(0.10, f"Starting {v.label} (isolated environment)")

    result: Optional[Dict[str, Any]] = None
    tail: List[str] = []
    timed_out = False

    process = None
    try:
        process = subprocess.Popen(
            [str(python), str(v.worker), str(job_path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            # The worker must not inherit the main venv's paths, or it will
            # import torch 2.9 from site-packages and fail on the extensions.
            env={
                **{key: val for key, val in os.environ.items()
                   if key not in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV")},
                "PYTHONUNBUFFERED": "1",
            },
        )

        # A wall-clock watchdog, because `process.wait(timeout=…)` after the
        # read loop can never fire: if the worker wedges, its stdout never
        # reaches EOF and the loop below blocks forever. Killing the child is
        # what unblocks the read.
        def _kill_on_timeout():
            nonlocal timed_out
            timed_out = True
            _log(f"{v.label} worker exceeded {timeout}s — terminating", "error")
            try:
                process.kill()
            except Exception:
                pass

        watchdog = threading.Timer(timeout, _kill_on_timeout)
        watchdog.daemon = True
        watchdog.start()

        try:
            for line in process.stdout:
                line = line.rstrip()
                if not line:
                    continue
                if line.startswith(RESULT_MARKER):
                    result = json.loads(line[len(RESULT_MARKER):].strip())
                    continue
                # Relayed so it lands in the GenerationModal console like any
                # other FUK task.
                print(line, flush=True)
                tail.append(line)
                del tail[:-40]
                if progress_callback:
                    for needle, value, label in v.milestones:
                        if needle in line:
                            progress_callback(value, label)
                            break

            code = process.wait()
        finally:
            watchdog.cancel()
    finally:
        job_path.unlink(missing_ok=True)
        if process and process.poll() is None:
            process.kill()

    if timed_out:
        raise RuntimeError(
            f"{v.label} timed out after {timeout}s.\n{_TIMEOUT_ADVICE[v.key]}\n"
            + "\n".join(tail[-10:])
        )
    if code != 0:
        detail = "\n".join(tail[-15:])
        raise RuntimeError(f"{v.label} worker exited with code {code}\n{detail}")
    if result is None:
        raise RuntimeError(f"{v.label} worker produced no result")

    result.setdefault("input_count", 1)
    result.setdefault("point_count", 0)
    return result
