#!/usr/bin/env python3
"""Download weights on behalf of the FUK server, in a process it can kill.

Started by fuk/ui/model_downloads.py, one per download job. Reads one JSON
request per line on stdin and answers each with one JSON line on stdout:

    {"op": "component", "label": ..., "model_id": ..., "pattern": ...}
    {"op": "lora", "entry": {...}, "base": "/path/to/loras"}
    → {"path": "/where/it/went"}   or   {"path": null, "error": "..."}

Its own process because a download can hang for good: when the disk fills up,
the Hugging Face threads stop inside the write, still holding the locks on
their files. Threads can't be killed, so in the server that meant a restart.
"""

import json
import os
import queue
import sys
import threading
from pathlib import Path

# The downloaders print progress. That goes to stderr (the server's log);
# stdout carries the answers and nothing else.
_answers = sys.stdout
sys.stdout = sys.stderr


def _read_requests(requests: "queue.Queue") -> None:
    for line in sys.stdin:
        requests.put(line)
    # The server closed the pipe or died: don't carry on downloading alone.
    os._exit(0)


def _handle(request: dict):
    # Imported on first use: it pulls in torch, which takes a few seconds.
    import download_models as dl

    if request["op"] == "lora":
        return dl.fetch_addon_lora(request["entry"], request["base"], prefer="huggingface")
    # Weights linked in from another tool's folder go dead when that folder is
    # cleaned out; a download through the dead link fails. Only literal paths
    # can be links — a glob pattern names no file.
    if not any(ch in request["pattern"] for ch in "*?["):
        dl.clear_dangling_link(Path(os.environ["DIFFSYNTH_MODEL_BASE_PATH"])
                               / request["model_id"] / request["pattern"])
    return dl.download_model_component(
        request["model_id"], request["pattern"],
        component_name=request.get("label"), prefer="huggingface")


def main() -> None:
    requests: "queue.Queue" = queue.Queue()
    threading.Thread(target=_read_requests, args=(requests,), daemon=True).start()
    while True:
        try:
            path = _handle(json.loads(requests.get()))
            # DiffSynth gives a list when a pattern matched several files.
            if isinstance(path, (list, tuple)):
                path = path[0] if path else None
            answer = {"path": str(path) if path else None}
        except Exception as e:  # noqa: BLE001 — reported to the server
            answer = {"path": None, "error": f"{type(e).__name__}: {e}"}
        _answers.write(json.dumps(answer) + "\n")
        _answers.flush()


if __name__ == "__main__":
    main()
