"""
RunPod API — start, stop and watch pods from the Pod panel.

Thin layer over RunPod's v2 REST API (https://api.runpod.io/v2):

    POST   /v2/templates     create the FUK template once (ports, keys, env, CUDA floor)
    POST   /v2/pods          start a pod from it, trying each preferred GPU in turn
    GET    /v2/pods/{id}     wait for RUNNING + a direct SSH address, read the rate
    DELETE /v2/pods/{id}     terminate

Once a pod is up it is handed to pod_bridge.connect(), and from then on it is the
same as a pod connected by hand.

Settings live in ~/.config/fukpod/runpod.json (chmod 600), never under fuk/config:
config sync copies that folder to the pod, and the API key must not travel.

Stop is the dangerous call — terminating discards everything on a pod without a
network volume — so it refuses while a job is running or a pod job's results
haven't been brought back, unless forced.
"""

from __future__ import annotations

import json
import os
import threading
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import httpx

import pod_bridge

API = "https://api.runpod.io/v2"
SETTINGS_FILE = pod_bridge.STATE / "runpod.json"

DEFAULTS: Dict[str, Any] = {
    "api_key": "",
    "image": "ghcr.io/castlegreyscale/fuk-runpod:latest",
    "registry_name": "ghcr",            # Container Registry Auth entry on RunPod
    "template_id": "",
    # RunPod GPU type ids, tried in order until one has capacity.
    "gpu_types": ["NVIDIA H100 80GB HBM3", "NVIDIA H100 NVL", "NVIDIA H200"],
    "data_center_ids": [],              # e.g. ["US-GA-2"]; empty lets RunPod choose
    "network_volume_id": "",            # optional; mounted at /workspace
    # Container disk when there's no volume: image ~21GB + LTX ~95GB + the
    # SDR→HDR transformer 42GB. 150 left no room for a retry; the extra costs
    # a fraction of a cent an hour.
    "disk_gb": 200,
    "prefetch": "ltx2 ltx2:loras tool:ltx_hdr",
    "personal_public_key": "",          # optional, for `fukpod` with your own key
    "idle_minutes": 20,                 # local auto-stop; 0 disables
    "pod_idle_minutes": 90,             # the pod's own safety net; 0 disables
    # Written the moment RunPod creates a pod, so Stop works even if Start
    # failed before connecting — a pod FUK has lost track of still bills.
    "last_pod_id": "",
}

# The image's torch is built for CUDA 13.2, so the host driver must support it.
_CUDA_VERSIONS = [f"13.{n}" for n in range(2, 10)]


class RunPodError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# Settings + HTTP
# ---------------------------------------------------------------------------

def load_settings() -> Dict[str, Any]:
    data = dict(DEFAULTS)
    try:
        data.update(json.loads(SETTINGS_FILE.read_text()))
    except (OSError, ValueError):
        pass
    return data


def save_settings(changes: Dict[str, Any]) -> Dict[str, Any]:
    data = load_settings()
    data.update({k: v for k, v in changes.items() if k in DEFAULTS})
    pod_bridge.STATE.mkdir(parents=True, exist_ok=True, mode=0o700)
    tmp = SETTINGS_FILE.with_suffix(".tmp")
    tmp.unlink(missing_ok=True)
    # Created 0600 from the start: writing first and chmod-ing after would leave
    # the API key world-readable for a moment.
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(data, f, indent=2)
    tmp.replace(SETTINGS_FILE)
    return data


def public_settings() -> Dict[str, Any]:
    """Settings for the UI: the key is reduced to whether one is set."""
    data = load_settings()
    key = data.pop("api_key", "")
    data["api_key_set"] = bool(key)
    data["api_key_hint"] = f"…{key[-4:]}" if len(key) > 8 else ""
    return data


def _api(method: str, path: str, **kw) -> httpx.Response:
    key = load_settings().get("api_key")
    if not key:
        raise RunPodError("No RunPod API key set (Pod panel → RunPod settings).")
    try:
        r = httpx.request(method, API + path, headers={"Authorization": f"Bearer {key}"},
                          timeout=30, **kw)
    except httpx.HTTPError as exc:
        raise RunPodError(f"RunPod API unreachable: {exc}") from exc
    if r.status_code in (401, 403):
        raise RunPodError(f"RunPod refused the API key ({r.status_code}): it needs read and "
                          f"write access to pods and templates.")
    return r


def _problem(r: httpx.Response) -> str:
    try:
        body = r.json()
        return body.get("detail") or body.get("title") or body.get("error") or r.text[:300]
    except ValueError:
        return r.text[:300]


# ---------------------------------------------------------------------------
# Template
# ---------------------------------------------------------------------------

def _items(payload: Any, *keys: str) -> List[dict]:
    """The list inside a list response, whichever wrapper key RunPod used.

    /v2/registries answers {"registries": [...]}; other list endpoints use
    "data" or "items", or a bare list.
    """
    if isinstance(payload, list):
        return [x for x in payload if isinstance(x, dict)]
    if isinstance(payload, dict):
        for key in (*keys, "data", "items"):
            if isinstance(payload.get(key), list):
                return [x for x in payload[key] if isinstance(x, dict)]
    return []


def _registry_id(name: str) -> Optional[str]:
    r = _api("GET", "/registries")
    if r.status_code != 200:
        return None
    for reg in _items(r.json(), "registries"):
        if reg.get("name") == name:
            return reg.get("id")
    return None


def create_template() -> Dict[str, Any]:
    """Create the FUK pod template with everything we once had to set by hand."""
    s = load_settings()
    env = {
        "SSH_PUBLIC_KEY": pod_bridge.ensure_key(),
        "HF_TOKEN": "{{ RUNPOD_SECRET_hf_token }}",
        "FUK_POD_IDLE_MIN": str(s["pod_idle_minutes"]),
    }
    if s.get("prefetch"):
        env["FUK_PREFETCH"] = s["prefetch"]
    if s.get("personal_public_key"):
        env["PUBLIC_KEY"] = s["personal_public_key"]

    body: Dict[str, Any] = {
        "name": f"fuk-{datetime.now():%Y%m%d-%H%M}",
        "image": s["image"],
        "ports": ["22/tcp"],             # SSH only: FUK's UI is never published
        "env": env,
        "disk": int(s["disk_gb"]),
        "startSsh": True,
        "startJupyter": False,
        "allowedCudaVersions": _CUDA_VERSIONS,
    }
    reg = _registry_id(s["registry_name"])
    if reg:
        body["registry"] = reg
    r = _api("POST", "/templates", json=body)
    if r.status_code not in (200, 201):
        raise RunPodError(f"Template creation failed: {_problem(r)}")
    tpl = r.json()
    save_settings({"template_id": tpl["id"]})
    note = "" if reg else (f" No registry credential named '{s['registry_name']}' was found; "
                           f"add it under RunPod → Credentials if the image is private.")
    return {"template_id": tpl["id"], "registry_found": bool(reg), "note": note.strip()}


# ---------------------------------------------------------------------------
# Start / Stop (run in a background thread; the UI polls progress())
# ---------------------------------------------------------------------------

_progress: Dict[str, Any] = {"stage": "idle", "detail": "", "error": None, "started": None}
_lock = threading.Lock()


def progress() -> Dict[str, Any]:
    return dict(_progress)


def _stage(stage: str, detail: str = "", error: Optional[str] = None) -> None:
    _progress.update(stage=stage, detail=detail, error=error)
    pod_bridge._log(f"{stage}: {detail or error or ''}".rstrip(": "))


def start_async() -> None:
    if not _lock.acquire(blocking=False):
        raise RunPodError("A start or stop is already in progress.")

    def run():
        try:
            _progress.update(started=time.time())
            _start()
        except Exception as exc:          # noqa: BLE001 — surfaced in the panel
            _stage("failed", error=str(exc))
        finally:
            _lock.release()

    threading.Thread(target=run, name="runpod-start", daemon=True).start()


def _start() -> None:
    s = load_settings()
    if not s.get("template_id"):
        raise RunPodError("Create the FUK template first (Pod panel → RunPod settings).")
    running = _our_pod_id()
    if running and _pod_info(running):
        raise RunPodError("A pod started from here is still running — stop it first.")
    # Forget whatever pod was connected before (it's gone, or Start would have
    # refused). Otherwise the status poll keeps dialling its dead address and
    # flashes "connection refused" while the new pod is still coming up.
    stale = pod_bridge.read_pod()
    if stale:
        pod_bridge.close_master(stale)
        pod_bridge.POD_FILE.unlink(missing_ok=True)

    pod = None
    tried = []
    for gpu in s["gpu_types"]:
        _stage("deploying", f"asking for {gpu}")
        body: Dict[str, Any] = {"name": "fuk", "templateId": s["template_id"],
                                "gpu": {"id": gpu, "count": 1}, "cloud": "SECURE"}
        if s.get("data_center_ids"):
            body["dataCenterIds"] = s["data_center_ids"]
        if s.get("network_volume_id"):
            body["mounts"] = {"network": [{"volumeId": s["network_volume_id"], "path": "/workspace"}]}
        r = _api("POST", "/pods", json=body)
        if r.status_code in (200, 201):
            pod = r.json()
            break
        tried.append(f"{gpu}: {_problem(r)}")
    if pod is None:
        raise RunPodError("No GPU available right now. " + " | ".join(tried))

    pod_id = pod["id"]
    save_settings({"last_pod_id": pod_id})
    _stage("starting", f"pod {pod_id} on {pod.get('gpu', {}).get('id', '?')} — pulling the image "
                       f"(a few minutes on a fresh host)")
    t0 = time.time()
    deadline = t0 + 30 * 60
    while time.time() < deadline:
        time.sleep(10)
        info = _pod_info(pod_id)
        if info is None:
            raise RunPodError(f"Pod {pod_id} disappeared while starting.")
        # RunPod reports RUNNING as soon as a machine is assigned; the address
        # appears once the image is pulled and the container is up.
        direct = _direct_ssh(info)
        if info.get("status") == "RUNNING" and direct:
            break
        _progress["detail"] = (f"pod {pod_id} — pulling the image and starting the container "
                               f"({int(time.time() - t0) // 60} min so far; a fresh host takes a few)")
        if info.get("status") in ("ERROR", "EXITED", "TERMINATED"):
            raise RunPodError(f"Pod {pod_id} ended up {info.get('status')} while starting.")
    else:
        raise RunPodError(f"Pod {pod_id} didn't come up within 30 minutes; it is still billing — "
                          f"stop it from the panel or RunPod's site.")

    _stage("connecting", f"{direct['host']}:{direct['port']} — waiting for FUK to answer")
    for attempt in range(30):             # sshd and FUK start a little after RUNNING
        try:
            pod_bridge.connect(direct["host"], str(direct["port"]), pod_id)
            break
        except pod_bridge.PodError as exc:
            if attempt == 29:
                raise
            _progress["detail"] = f"{direct['host']}:{direct['port']} — {exc}"
            time.sleep(10)
    _stage("ready", f"{info.get('gpu', {}).get('id', '')} at ${info.get('cost', 0):.2f}/hr")
    _touch_activity()


def _direct_ssh(info: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """{host, port} for direct SSH, from ssh.direct or the runtime port map."""
    direct = (info.get("ssh") or {}).get("direct")
    if direct and direct.get("host") and direct.get("port"):
        return {"host": direct["host"], "port": direct["port"]}
    for p in ((info.get("runtime") or {}).get("ports") or []):
        if p.get("private") == 22 and p.get("public") and p.get("ip"):
            return {"host": p["ip"], "port": p["public"]}
    return None


def _pod_info(pod_id: str) -> Optional[Dict[str, Any]]:
    r = _api("GET", f"/pods/{pod_id}")
    if r.status_code == 404:
        return None
    if r.status_code != 200:
        raise RunPodError(f"Couldn't read pod {pod_id}: {_problem(r)}")
    info = r.json()
    return None if info.get("status") == "TERMINATED" else info


def unpulled_jobs() -> List[str]:
    """Local jobs still running on, or not yet brought back from, the pod."""
    gens = pod_bridge._ctx.get("active_generations") or {}
    return [gid for gid, g in gens.items()
            if (g.get("slot") == "pod" or str(g.get("phase", "")).startswith("pod:"))
            and g.get("status") in ("queued", "running")
            ] + list(pod_bridge.remote_jobs)    # dataset builds and training


def _our_pod_id() -> Optional[str]:
    """The RunPod id of the pod started from here, if any."""
    pod = pod_bridge.read_pod() or {}
    return pod.get("POD_ID") or load_settings().get("last_pod_id") or None


def stop(force: bool = False) -> Dict[str, Any]:
    pod = pod_bridge.read_pod()
    pod_id = _our_pod_id()
    if not pod_id:
        raise RunPodError("This pod wasn't started from the Pod panel, so FUK doesn't know its "
                          "RunPod id. Terminate it on RunPod's site.")
    if not force:
        waiting = unpulled_jobs()
        if waiting:
            raise RunPodError(f"{len(waiting)} pod job(s) are still running or coming back. "
                              f"Wait for them, or force the stop and lose their results.")
        # Downloads don't hold a stop: weights can always be fetched again, and
        # a throttled one (ModelScope) can crawl for an hour. A job waiting on
        # a download is already caught by unpulled_jobs() above.
        try:
            busy = [b for b in pod_bridge.pod_busy() if b != "downloads"]
        except Exception:                 # noqa: BLE001 — an unreachable pod isn't busy
            busy = []
        if busy:
            raise RunPodError(f"The pod is busy with {' and '.join(busy)} (started in its own UI?). "
                              f"Force to stop anyway.")

    with _lock:
        info = _pod_info(pod_id)
        cost = _session_cost(info) if info else None
        r = _api("DELETE", f"/pods/{pod_id}")
        if r.status_code not in (200, 202, 204, 404):
            raise RunPodError(f"Terminate failed: {_problem(r)}")
        if pod:
            pod_bridge.close_master(pod)
            pod_bridge.POD_FILE.unlink(missing_ok=True)
        save_settings({"last_pod_id": ""})
        _stage("idle", f"terminated pod {pod_id}"
                       + (f" — session cost about ${cost:.2f}" if cost is not None else ""))
    return {"terminated": pod_id, "session_cost": cost}


# ---------------------------------------------------------------------------
# Cost + idle
# ---------------------------------------------------------------------------

def _session_cost(info: Dict[str, Any]) -> Optional[float]:
    started = info.get("startedAt") or info.get("createdAt")
    if not started or info.get("cost") is None:
        return None
    t0 = datetime.fromisoformat(started.replace("Z", "+00:00"))
    hours = (datetime.now(timezone.utc) - t0).total_seconds() / 3600
    return round(hours * float(info["cost"]), 2)


def billing() -> Optional[Dict[str, Any]]:
    """Rate, elapsed time and cost so far for the pod started from here."""
    pod_id = _our_pod_id()
    if not pod_id or not load_settings().get("api_key"):
        return None
    try:
        info = _pod_info(pod_id)
    except RunPodError:
        return None
    if not info:
        return None
    return {"pod_id": pod_id, "status": info.get("status"),
            "gpu": (info.get("gpu") or {}).get("id"), "rate": info.get("cost"),
            "started_at": info.get("startedAt"), "cost_so_far": _session_cost(info),
            "idle_seconds": int(time.time() - _last_activity),
            "idle_limit_seconds": int(load_settings()["idle_minutes"]) * 60}


_last_activity = time.time()


def _touch_activity() -> None:
    global _last_activity
    _last_activity = time.time()


def _idle_watch() -> None:
    """Stop an API-started pod after `idle_minutes` with no pod jobs or downloads."""
    while True:
        time.sleep(60)
        try:
            limit = int(load_settings().get("idle_minutes") or 0) * 60
            if not limit or not _our_pod_id() or _progress.get("stage") in ("deploying", "starting", "connecting"):
                _touch_activity()
                continue
            # Not downloads: a crawling one would keep an idle pod billing forever.
            if unpulled_jobs() or [b for b in pod_bridge.pod_busy() if b != "downloads"]:
                _touch_activity()
                continue
            if time.time() - _last_activity >= limit:
                pod_bridge._log(f"pod idle for {limit // 60} min — stopping it")
                stop()
        except Exception as exc:          # noqa: BLE001 — the watcher must survive
            pod_bridge._log(f"idle watch: {exc}", "warning")


def start_idle_watch() -> None:
    threading.Thread(target=_idle_watch, name="runpod-idle", daemon=True).start()
