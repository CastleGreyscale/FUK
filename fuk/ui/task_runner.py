"""A tracked task's record, from start to its end state.

Its own small module so it can be tested without importing the server (which
needs FUK's config and vendored DiffSynth).

A cancel (POST /api/cancel) marks the record "cancelled". That stands whatever
the handler then does: returns, or fails because its subprocess was killed.
Another app polling /api/status (WTF's Tasks) sees "cancelled", not "failed".
"""

from __future__ import annotations

import traceback
from collections.abc import Awaitable, Callable
from datetime import datetime
from typing import Any


async def run_tracked(gen: dict, work: Callable[[], Awaitable[dict]]) -> None:
    """Run `work` for the task record `gen`, and leave it complete (with its
    result), failed (with the error), or cancelled."""

    def cancelled() -> bool:
        return gen.get("status") == "cancelled"

    def end(**fields: Any) -> None:
        now = datetime.now().isoformat()
        if cancelled():
            gen.update({"phase": "cancelled", "updated_at": now})
        else:
            gen.update({**fields, "updated_at": now})

    if cancelled():
        end()  # cancelled while queued
        return
    gen.update({"status": "running", "phase": "processing",
                "updated_at": datetime.now().isoformat()})
    try:
        result = await work()
    except Exception as exc:
        # FastAPI's HTTPException carries its message as `detail`.
        detail = getattr(exc, "detail", None)
        if detail is None and not cancelled():
            traceback.print_exc()
        end(status="failed", error=detail if detail is not None else str(exc))
        return
    end(status="complete", phase="complete", progress=1.0, result=result,
        completed_at=datetime.now().isoformat())
