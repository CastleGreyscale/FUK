"""
Exclusive GPU lease for long-running jobs that run outside the generation path.

LoRA training peaks at ~90% of a 24GB card for hours, in a subprocess the
generation backend knows nothing about. Anything else that loads weights while
it runs (a generation, a preprocessor, Ollama) out-of-memories one side or the
other — usually the training run, hours in. So while a lease is held, the
server's middleware refuses GPU-heavy requests with 409 (see
fuk_web_server._gpu_lease_guard).

Its own small module, imported by bare name from both the server and the
training manager, so there is exactly one copy of the state (importing it from
fuk_web_server would re-execute the server; see the webserver re-import trap).
"""

import re
import threading
from collections.abc import Callable
from typing import Optional

_lock = threading.Lock()
_holder: Optional[str] = None

# POST routes that load models onto the GPU. Matched against the request path.
# Not /api/generate/video, /api/task/start or the dataset routes: those can run
# on the pod, which training here doesn't touch. When they run locally they
# claim the local slot, and job_slots refuses that while the lease is held.
GPU_ROUTES = [re.compile(p) for p in (
    r"^/api/generate/image$",
    r"^/api/preprocess(/video)?$",
    r"^/api/postprocess/(upscale|interpolate|hdr)",
    r"^/api/layers/(video/)?generate$",
    r"^/api/export/exr",
    r"^/api/image/mask$",
    r"^/api/threed/reconstruct$",
    r"^/api/photocraft/depth-to-layer$",
    # Ollama runs on the same GPU. Expand is let through when its text model
    # runs on the CPU (see exempt below and llm_endpoints.text_llm).
    r"^/api/llm/describe$",
    r"^/api/prompt/expand$",
)]


def acquire(holder: str) -> bool:
    """Take the lease. False if someone else holds it."""
    global _holder
    with _lock:
        if _holder is not None and _holder != holder:
            return False
        _holder = holder
    for fn in _on_acquire:
        fn()
    return True


def release(holder: str) -> None:
    global _holder
    with _lock:
        if _holder == holder:
            _holder = None


def holder() -> Optional[str]:
    return _holder


_on_acquire: list[Callable[[], None]] = []


def on_acquire(fn: Callable[[], None]) -> None:
    """Call fn() whenever the lease is taken. It must be quick and not raise."""
    _on_acquire.append(fn)


# Predicates `fn(path) -> bool` naming GPU_ROUTES that currently need no GPU,
# such as Expand while its text model runs on the CPU (llm_endpoints).
_exemptions: list[Callable[[str], bool]] = []


def exempt(fn: Callable[[str], bool]) -> None:
    """Let a GPU route through while the lease is held, whenever fn(path) is
    true. Checked per request, so fn may read live settings."""
    _exemptions.append(fn)


def uses_gpu(method: str, path: str) -> bool:
    """Whether this request loads models onto the GPU."""
    if method != "POST":
        return False
    if not any(p.search(path) for p in GPU_ROUTES):
        return False
    return not any(fn(path) for fn in _exemptions)


def blocks(method: str, path: str) -> bool:
    """Whether this request must be refused while the lease is held."""
    return _holder is not None and uses_gpu(method, path)
