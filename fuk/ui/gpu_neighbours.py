"""The other programs on FUK's GPU (CUSS).

WTF's AI backend (search and transcripts), DAMMIT (sound search and
generation) and Ollama keep their models loaded between uses, several GB that a
pipeline here may need. So before FUK uses this machine's GPU it asks each to
let go of them (they load again when next needed), and /health's `gpu_busy`
tells WTF to hold its own GPU work until FUK is done. The contract is cuss's
docs/postprocess-api.md.

    @local_gpu_job   on the coroutine that runs a job here
    using_gpu()      the same around a block (the direct GPU routes)
    make_room()      only ask for the GPU (LoRA training, which has its lease)

Nothing here ever fails a job: the others not running is the normal case.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import json
import os
import socket
import threading
import time
import tomllib
import urllib.parse
import urllib.request
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any

import gpu_lease

DEFAULT_WTF = "http://127.0.0.1:8485"
DEFAULT_OLLAMA = "http://localhost:11434"
LOCAL = ("127.0.0.1", "localhost", "::1", "0.0.0.0")
# How long they may finish what they're doing (a batch of frames takes a second
# or so). A long job isn't waited for: its models go when it ends.
WAIT = 10.0

_lock = threading.Lock()
_running = 0


def _local(url: str, port: int | None = None) -> str | None:
    """`url` if it's on this machine, whose GPU is ours; else None."""
    url = url.strip().rstrip("/")
    try:
        parts = urllib.parse.urlsplit(url if "://" in url else f"http://{url}")
        port = parts.port or port
    except ValueError:
        return None
    if parts.scheme != "http" or parts.hostname not in LOCAL or not port:
        return None
    # 0.0.0.0 is what a server listens on, not where to reach it.
    host = "127.0.0.1" if parts.hostname == "0.0.0.0" else parts.hostname
    return f"http://[{host}]:{port}" if ":" in host else f"http://{host}:{port}"


def wtf_url() -> str | None:
    """wtf-ai's address, from WTF's own config.toml (`[ai] service`; "" = none)."""
    url = DEFAULT_WTF
    try:
        from cuss.paths import AppPaths

        with open(AppPaths("wtf").config_dir / "config.toml", "rb") as f:
            url = str(tomllib.load(f).get("ai", {}).get("service", url))
    except (OSError, ValueError, AttributeError, ImportError):
        pass    # WTF not set up, or its config is broken: try the usual place
    return _local(url)


def dammit_url() -> str | None:
    import dammit_link

    try:
        return _local(dammit_link.dammit_url())
    except Exception:
        return None


def ollama_url() -> str | None:
    return _local(os.environ.get("OLLAMA_HOST") or DEFAULT_OLLAMA, 11434)


def _listening(url: str) -> bool:
    """Not running is the usual case: find out fast."""
    parts = urllib.parse.urlsplit(url)
    try:
        socket.create_connection((parts.hostname, parts.port), timeout=0.3).close()
        return True
    except OSError:
        return False


def _ask(url: str, body: dict | None = None, timeout: float = 5.0) -> dict:
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, headers={"content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def _unload_app(url: str, wait: float) -> str:
    """WTF or DAMMIT: `POST /unload`."""
    if _ask(f"{url}/unload", {"wait": wait}, wait + 5).get("done"):
        return "its models are off the GPU"
    return "still working; its models leave the GPU when it's done"


def _unload_ollama(url: str, wait: float) -> str | None:
    """Every model Ollama has on the GPU, whoever loaded it. One in RAM (FUK's
    Expand on the CPU) stays. Ollama lets a running answer finish first."""

    def on_gpu() -> list[str]:
        return [m["name"] for m in _ask(f"{url}/api/ps").get("models") or [] if m.get("size_vram")]

    names = on_gpu()
    if not names:
        return None
    until = time.monotonic() + wait
    for name in names:
        # No prompt: this only sets how long it stays. Ollama frees the memory
        # just after it answers, so look until it's gone.
        _ask(f"{url}/api/generate", {"model": name, "keep_alive": 0}, wait + 5)
    while on_gpu():
        if time.monotonic() >= until:
            return "still working; its model leaves the GPU when it's done"
        time.sleep(0.2)
    return f"{', '.join(names)} off the GPU"


def make_room(wait: float = WAIT) -> None:
    """Have the others free the GPU. Blocks for up to about `wait` seconds."""

    def one(name: str, url: str, unload: Callable[[str, float], str | None]) -> None:
        began = time.perf_counter()
        try:
            said = unload(url, wait)
        except Exception as e:
            said = f"couldn't be asked to free the GPU: {e}"
        if said:
            print(f"[GPU] {name}: {said} ({time.perf_counter() - began:.1f}s)", flush=True)

    # At once, so that one still working doesn't hold up the rest.
    asks = [
        threading.Thread(target=one, args=(name, url, unload), daemon=True)
        for name, url, unload in (
            ("WTF", wtf_url(), _unload_app),
            ("DAMMIT", dammit_url(), _unload_app),
            ("Ollama", ollama_url(), _unload_ollama),
        )
        if url and _listening(url)
    ]
    for t in asks:
        t.start()
    for t in asks:
        t.join(wait + 10)


def gpu_busy() -> bool:
    """Is FUK using this machine's GPU? Jobs on a pod don't count."""
    if _running or gpu_lease.holder() is not None:
        return True
    from lora_dataset_manager import dataset_jobs

    return any(j.get("status") == "running" and not j.get("remote")
               for j in list(dataset_jobs.values()))


@contextlib.asynccontextmanager
async def using_gpu() -> AsyncIterator[None]:
    global _running
    # Busy first: WTF's own jobs hold off before its models are let go of, so
    # they can't load them straight back.
    with _lock:
        _running += 1
    try:
        await asyncio.to_thread(make_room)
        yield
    finally:
        with _lock:
            _running -= 1


def local_gpu_job(fn: Callable[..., Awaitable[Any]]) -> Callable[..., Awaitable[Any]]:
    @functools.wraps(fn)
    async def run(*args: Any, **kwargs: Any) -> Any:
        async with using_gpu():
            return await fn(*args, **kwargs)

    return run


def _training_starts() -> None:
    # Its own thread: training spends longer than this starting up.
    threading.Thread(target=make_room, name="gpu-make-room", daemon=True).start()


gpu_lease.on_acquire(_training_starts)
