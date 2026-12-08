"""FUK → DAMMIT handoff (CUSS).

    publish_project_cache   record an opened project's render folder in the
                            shared cuss.toml, so DAMMIT's Match lists renders
                            made inside FUK projects (they live in each
                            project's own cache, not FUK's project-less one)
    POST /api/dammit/send   "Send to DAMMIT" on a history clip: returns the
                            DAMMIT URL that opens it in the Match tab
    GET  /api/dammit/status whether DAMMIT is running, and where

The mix comes back as `generated_dammit.*` beside the clip (DAMMIT's write-
back); list_generations reports it as `dammitMix`.
"""

from __future__ import annotations

import urllib.parse
import urllib.request
from pathlib import Path

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

MAX_PROJECTS = 12
DEFAULT_DAMMIT_PORT = 8001


def publish_project_cache(cache_root) -> None:
    """Put this project's render folder first in cuss.toml's
    [apps.fuk] project_cache_dirs. Never fails the caller: opening a project
    matters more than telling DAMMIT about it."""
    try:
        from cuss import config

        path = str(Path(cache_root).resolve())
        known = config.get("apps.fuk.project_cache_dirs") or []
        rest = [d for d in known if isinstance(d, str) and d != path]
        if known[:1] != [path]:
            config.set("apps.fuk.project_cache_dirs", [path] + rest[:MAX_PROJECTS - 1])
    except Exception as e:
        print(f"[DAMMIT] Couldn't share the project folder in cuss.toml: {e}", flush=True)


def dammit_url() -> str:
    from cuss import config

    port = int(config.get("apps.dammit.port", DEFAULT_DAMMIT_PORT))
    return f"http://127.0.0.1:{port}"


def dammit_running(url: str) -> bool:
    try:
        with urllib.request.urlopen(f"{url}/health", timeout=1.5) as r:
            return r.status == 200
    except Exception:
        return False


class SendRequest(BaseModel):
    path: str


def setup_dammit_routes(app, *, resolve_input_path, get_cache_root) -> None:
    router = APIRouter(prefix="/api/dammit", tags=["dammit"])

    @router.get("/status")
    def status():
        url = dammit_url()
        return {"running": dammit_running(url), "url": url}

    @router.post("/send")
    def send(req: SendRequest):
        p = resolve_input_path(req.path)
        if p is None or not Path(p).exists():
            raise HTTPException(404, f"Clip not found: {req.path}")
        cache = get_cache_root()
        if cache:
            # Projects opened before this existed were never shared.
            publish_project_cache(cache)
        url = dammit_url()
        if not dammit_running(url):
            raise HTTPException(409, "DAMMIT isn't running. Start it (`dammit run`, or DAMMIT "
                                     "in the app menu), then send again.")
        return {"url": f"{url}/?send={urllib.parse.quote(str(Path(p).resolve()))}"}

    app.include_router(router)
