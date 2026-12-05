"""Serve a built single-page frontend from the app's own FastAPI server.

In development the UI runs on Vite (hot reload, proxying /api to the backend).
Users get one process on one port instead: the backend serves `ui/dist`, so
there is no Node at runtime and nothing to keep two ports in step.
"""

from __future__ import annotations

import socket
from pathlib import Path

# Prefixes that belong to the backend. An unknown path under one of these is a
# real 404, not a client-side route — answering with index.html would hand a
# fetch() an HTML page and an unhelpful JSON parse error.
DEFAULT_BACKEND_PREFIXES = ("api/", "outputs/", "uploads/", "project-cache/", "health")


def mount_spa(app, dist_dir: Path, backend_prefixes=DEFAULT_BACKEND_PREFIXES) -> None:
    """Register the frontend. Call it *after* every API route: Starlette
    matches in registration order and this adds a catch-all."""
    from fastapi import HTTPException
    from fastapi.responses import FileResponse
    from fastapi.staticfiles import StaticFiles

    dist_dir = Path(dist_dir).resolve()
    index = dist_dir / "index.html"
    assets = dist_dir / "assets"
    if assets.is_dir():
        app.mount("/assets", StaticFiles(directory=str(assets)), name="spa-assets")

    @app.get("/", include_in_schema=False)
    async def _spa_index():
        return FileResponse(index, headers={"Cache-Control": "no-cache"})

    @app.get("/{path:path}", include_in_schema=False)
    async def _spa_fallback(path: str):
        if path.startswith(tuple(backend_prefixes)):
            raise HTTPException(status_code=404)
        candidate = (dist_dir / path).resolve()
        # Top-level static files (favicon, manifest) — never outside dist.
        if candidate.is_file() and candidate.is_relative_to(dist_dir):
            return FileResponse(candidate)
        # index.html is tiny and must not be cached: it names the hashed
        # asset files, so a stale copy after an update loads old JS.
        return FileResponse(index, headers={"Cache-Control": "no-cache"})


def port_free(port: int, host: str = "127.0.0.1") -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind((host, port))
        except OSError:
            return False
    return True


def next_free_port(start: int, host: str = "127.0.0.1", tries: int = 50) -> int | None:
    for port in range(start, start + tries):
        if port_free(port, host):
            return port
    return None
