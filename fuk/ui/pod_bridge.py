"""
Pod bridge — run selected jobs on a RunPod pod from the local FUK.

The pod runs the same FUK image (deploy/runpod/) and mirrors this machine's
$HOME on its disk, so a job can be moved there almost unchanged:

    1. push whatever the request points at to the *same path* on the pod
    2. hand the pod the open project (folder + shot state)
    3. POST the unchanged request body to the same endpoint on the pod's FUK
    4. relay the pod's progress stream into the local job record
    5. pull the output directory back into the local project cache

The frontend never knows: it watches the local job record exactly as it does
for a local run.

Transport is SSH only, the same rules as `fukpod`. One ControlMaster connection
per pod carries every ssh/rsync call plus a local forward to the pod's API
(127.0.0.1:18000 → pod:8000). The pod's UI port is never exposed.

State lives in ~/.config/fukpod/, shared with the `fukpod` CLI:
    pod          POD_IP / POD_PORT (/ POD_ID when started through the API)
    known_hosts  pod host keys (reset on every connect; pods reuse ip:port)
    id_ed25519   a passphrase-less key used only for pods. The server runs ssh
                 non-interactively and cannot rely on an ssh-agent being
                 loaded. Put its .pub in the pod template (PUBLIC_KEY or
                 SSH_PUBLIC_KEY).

Never `from fuk_web_server import ...` in here (it re-executes the server).
Everything server-side arrives through configure().
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import shlex
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional

import httpx

STATE = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "fukpod"
POD_FILE = STATE / "pod"
KNOWN_HOSTS = STATE / "known_hosts"
KEY_FILE = STATE / "id_ed25519"
# ControlMaster sockets: unix socket paths are capped at 108 bytes, so they go
# in the short per-user runtime dir rather than under a possibly deep $HOME.
SOCKETS = Path(os.environ.get("XDG_RUNTIME_DIR") or f"/tmp/fukpod-{os.getuid()}") / "fukpod"

W = "/workspace/fuk"                       # pod workspace (deploy/runpod/entrypoint.sh)
POD_HERE = "/opt/fuk/deploy/runpod"
API_PORT = 18000                           # local end of the forward to the pod's :8000

# Same excludes as `fukpod push-config`: backups never travel, and the
# machine-specific histories describe this box, not the pod.
CONFIG_EXCLUDES = ["*.backup", "*.pre-*", "*.tmp"]
DATA_EXCLUDES = ["perf_history.json", "nand_refresh.json"]

# Request values worth trying as input paths. Prompts and enum strings are
# skipped without asking resolve_input_path, which logs every call loudly.
_PATH_PREFIXES = ("/", "~", "api/project/", "project/", "project-cache/")


class PodError(RuntimeError):
    """A pod operation failed in a way the user should read."""


# ---------------------------------------------------------------------------
# Server wiring
# ---------------------------------------------------------------------------

_ctx: Dict[str, Any] = {}


def configure(*, repo_root: Path, config_dir: Path, data_dir: Path,
              active_generations: dict, resolve_input_path: Callable,
              generation_backend, log) -> None:
    """Called once by the server. Everything the bridge needs from it."""
    _ctx.update(repo_root=Path(repo_root), config_dir=Path(config_dir),
                data_dir=Path(data_dir), active_generations=active_generations,
                resolve_input_path=resolve_input_path,
                generation_backend=generation_backend, log=log)


def _log(msg: str, level: str = "info") -> None:
    log = _ctx.get("log")
    if log is not None:
        getattr(log, "warning" if level == "warning" else "info")("Pod", msg)
    else:
        print(f"[Pod] {msg}", flush=True)


def _models_root() -> Path:
    with open(_ctx["config_dir"] / "defaults.json") as f:
        return Path(json.load(f)["models_root"]).expanduser()


# ---------------------------------------------------------------------------
# State + SSH
# ---------------------------------------------------------------------------

def read_pod() -> Optional[Dict[str, str]]:
    """The pod `fukpod connect` or Start last pointed at, or None."""
    if not POD_FILE.exists():
        return None
    out = {}
    for line in POD_FILE.read_text().splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            parts = shlex.split(v)
            out[k.strip()] = parts[0] if parts else ""
    return out if out.get("POD_IP") and out.get("POD_PORT") else None


def _write_pod(ip: str, port: str, pod_id: Optional[str] = None) -> None:
    STATE.mkdir(parents=True, exist_ok=True)
    lines = [f"POD_IP={shlex.quote(ip)}", f"POD_PORT={shlex.quote(str(port))}"]
    if pod_id:
        lines.append(f"POD_ID={shlex.quote(pod_id)}")
    POD_FILE.write_text("\n".join(lines) + "\n")


def ensure_key() -> str:
    """Create the pod-only key on first use; return its public half."""
    STATE.mkdir(parents=True, exist_ok=True)
    if not KEY_FILE.exists():
        subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", "fuk-pod",
                        "-f", str(KEY_FILE)], check=True)
        _log(f"created pod key {KEY_FILE} — add {KEY_FILE}.pub to the pod template")
    return Path(str(KEY_FILE) + ".pub").read_text().strip()


def _ssh_opts(pod: Dict[str, str]) -> List[str]:
    SOCKETS.mkdir(parents=True, exist_ok=True, mode=0o700)
    opts = [
        "-p", str(pod["POD_PORT"]),
        "-o", f"UserKnownHostsFile={KNOWN_HOSTS}",
        "-o", "StrictHostKeyChecking=accept-new",
        "-o", "BatchMode=yes",              # never hang on a passphrase prompt
        "-o", "ConnectTimeout=15",
        "-o", "ServerAliveInterval=30",
        "-o", "ControlMaster=auto",
        "-o", f"ControlPath={SOCKETS}/cm-%C",
        # Kept until the pod goes away; ServerAlive closes it ~90s after that.
        "-o", "ControlPersist=yes",
    ]
    if KEY_FILE.exists():
        # Agent keys stay usable too, so a template with only your personal
        # key still works while the agent is loaded.
        opts += ["-i", str(KEY_FILE)]
    return opts


def _pod() -> Dict[str, str]:
    pod = read_pod()
    if not pod:
        raise PodError("No pod connected. Start one from the Pod panel, or `fukpod connect <ip> <port>`.")
    return pod


def ssh(cmd: str, timeout: float = 120, check: bool = True) -> subprocess.CompletedProcess:
    pod = _pod()
    try:
        res = subprocess.run(["ssh", *_ssh_opts(pod), f"root@{pod['POD_IP']}", cmd],
                             capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        raise PodError(f"the pod didn't answer within {timeout:.0f}s (is it still running?)")
    if check and res.returncode != 0:
        err = (res.stderr or res.stdout).strip().splitlines()
        raise PodError(f"pod command failed ({res.returncode}): {err[-1] if err else cmd}")
    return res


def _rsync(args: List[str], timeout: Optional[float] = None) -> None:
    pod = _pod()
    rsh = "ssh " + " ".join(shlex.quote(o) for o in _ssh_opts(pod))
    full = ["rsync", "-a", "-e", rsh]
    for a in args:
        full.append(f"root@{pod['POD_IP']}:{a[1:]}" if a.startswith(":") else a)
    try:
        res = subprocess.run(full, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        raise PodError(f"file transfer to/from the pod timed out after {timeout:.0f}s")
    if res.returncode != 0:
        err = (res.stderr or res.stdout).strip().splitlines()
        raise PodError(f"rsync failed: {err[-1] if err else res.returncode}")


def _api_url(path: str) -> str:
    return f"http://127.0.0.1:{API_PORT}{path}"


def _tunnel_ok() -> bool:
    try:
        return httpx.get(_api_url("/health"), timeout=3).status_code == 200
    except httpx.HTTPError:
        return False


def ensure_tunnel() -> None:
    """Make sure the ControlMaster and the API forward are up. Idempotent."""
    if _tunnel_ok():
        return
    pod = _pod()
    ssh("true", timeout=30)                                   # opens the master
    subprocess.run(["ssh", *_ssh_opts(pod), "-O", "forward",
                    "-L", f"127.0.0.1:{API_PORT}:127.0.0.1:8000", f"root@{pod['POD_IP']}"],
                   capture_output=True, text=True, timeout=15)
    for _ in range(10):
        if _tunnel_ok():
            return
        time.sleep(1)
    raise PodError("Connected over SSH, but the pod's FUK isn't answering (still starting? `fukpod logs`).")


def close_master(pod: Optional[Dict[str, str]] = None) -> None:
    pod = pod or read_pod()
    if pod:
        subprocess.run(["ssh", *_ssh_opts(pod), "-O", "exit", f"root@{pod['POD_IP']}"],
                       capture_output=True, text=True, timeout=10)


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

def to_pod_path(local: Path) -> str:
    """Where a local file lives on the pod. Not resolved: symlinked LoRAs keep their own path."""
    p = Path(os.path.abspath(Path(local).expanduser()))
    models = Path(os.path.abspath(_models_root()))
    if p == models or models in p.parents:
        return f"{W}/models/{p.relative_to(models)}".rstrip("/")
    home = Path.home()
    if home in p.parents:
        return str(p)                       # the pod mirrors $HOME
    raise PodError(f"{p} is outside your home folder, so the pod can't see it. "
                   f"Move it under {home} (e.g. into the project).")


def push(paths: Iterable[Path], ignore_existing: bool = False) -> None:
    items = [(Path(p), to_pod_path(Path(p))) for p in paths]
    if not items:
        return
    parents = sorted({str(Path(r).parent) for _, r in items})
    ssh("mkdir -p " + " ".join(shlex.quote(d) for d in parents))
    extra = ["--ignore-existing"] if ignore_existing else []
    for local, remote in items:
        if local.is_dir():
            _rsync(["-L", *extra, f"{local}/", f":{remote}/"])
        else:
            _rsync(["-L", *extra, str(local), f":{remote}"])


def pull(local_dir: Path) -> None:
    local_dir = Path(local_dir)
    local_dir.mkdir(parents=True, exist_ok=True)
    _rsync([f":{to_pod_path(local_dir)}/", f"{local_dir}/"])


# ---------------------------------------------------------------------------
# Connect + config sync
# ---------------------------------------------------------------------------

def _files_hash(root: Path, excludes: List[str]) -> str:
    h = hashlib.sha256()
    root = root.resolve()
    for p in sorted(root.rglob("*")):
        if not p.is_file() or any(p.match(e) for e in excludes) or p.name.startswith(".fuk_sync"):
            continue
        h.update(str(p.relative_to(root)).encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def _local_sync_hash() -> str:
    return hashlib.sha256(
        (_files_hash(_ctx["config_dir"], CONFIG_EXCLUDES)
         + _files_hash(_ctx["data_dir"], DATA_EXCLUDES)
         + str(Path.home())).encode()).hexdigest()


def pod_busy() -> List[str]:
    """What a pod restart would kill right now."""
    busy = []
    try:
        jobs = httpx.get(_api_url("/api/models/manage/jobs"), timeout=5).json().get("jobs", [])
        if any(j.get("status") == "running" for j in jobs):
            busy.append("downloads")
        active = httpx.get(_api_url("/api/status"), timeout=5).json().get("active", [])
        if any(g.get("status") in ("queued", "running") for g in active):
            busy.append("a job")
    except (httpx.HTTPError, ValueError):
        pass
    return busy


def sync_config(force: bool = False) -> str:
    """`fukpod push-config`, skipped when the pod already has these exact configs.

    Returns "unchanged", "synced" or raises. Restarts the pod's FUK when it
    syncs, so it refuses while downloads or jobs are running.
    """
    want = _local_sync_hash()
    have = ssh(f"cat {W}/config/.fuk_sync_hash 2>/dev/null", check=False).stdout.strip()
    if have == want and not force:
        return "unchanged"
    busy = pod_busy()
    if busy:
        raise PodError(f"Your configs changed, but the pod is busy with {' and '.join(busy)}; "
                       f"syncing restarts FUK there. Try again when it's idle.")

    cfg, data = _ctx["config_dir"], _ctx["data_dir"]
    _rsync(["-L", *sum((["--exclude", e] for e in CONFIG_EXCLUDES), []), f"{cfg}/", f":{W}/config/"])
    home_paths = json.dumps({"models_root": str(_models_root()),
                             "repo_root": str(_ctx["repo_root"]),
                             "home": str(Path.home())})
    ssh(f"printf '%s\\n' {shlex.quote(home_paths)} > {W}/config/.home_paths.json")
    _rsync(["-L", *sum((["--exclude", e] for e in DATA_EXCLUDES), []), f"{data}/", f":{W}/data/"])
    ssh(f"python3 {POD_HERE}/pod_paths.py {W} && {POD_HERE}/services.sh restart", timeout=120)

    for _ in range(90):                     # the backend takes ~20-40s to come back
        time.sleep(2)
        if _tunnel_ok():
            break
    else:
        raise PodError("Pushed configs, but the pod's FUK didn't come back up (`fukpod logs`).")

    ssh(f"printf '%s\\n' {want} > {W}/config/.fuk_sync_hash")
    # The template's FUK_PREFETCH, now against the real configs (see fukpod).
    ssh(f". {W}/.pod_env 2>/dev/null; if [ -n \"${{FUK_PREFETCH:-}}\" ]; then "
        f"setsid {POD_HERE}/prefetch.sh $FUK_PREFETCH >> {W}/logs/prefetch.log 2>&1 < /dev/null & fi",
        check=False)
    return "synced"


def connect(ip: str, port: str, pod_id: Optional[str] = None) -> Dict[str, Any]:
    """Point at a pod, open the connection, sync configs. Safe to repeat."""
    old = read_pod()
    same = bool(old) and (old["POD_IP"], old["POD_PORT"]) == (ip, str(port))
    if old and not same:
        close_master(old)                   # frees the local API port for the new pod
    ensure_key()
    # Reconnecting to the same pod keeps the RunPod id that Start recorded.
    _write_pod(ip, str(port), pod_id or (old.get("POD_ID") if same else None))
    KNOWN_HOSTS.touch()
    subprocess.run(["ssh-keygen", "-R", f"[{ip}]:{port}", "-f", str(KNOWN_HOSTS)],
                   capture_output=True)
    ensure_tunnel()
    synced = sync_config()
    _log(f"connected to {ip}:{port} (configs {synced})")
    return status()


_last_reopen = 0.0


def status() -> Dict[str, Any]:
    global _last_reopen
    pod = read_pod()
    out: Dict[str, Any] = {"configured": bool(pod), "connected": False,
                           "pod": pod, "key_pub": None}
    if Path(str(KEY_FILE) + ".pub").exists():
        out["key_pub"] = Path(str(KEY_FILE) + ".pub").read_text().strip()
    if pod and not _tunnel_ok() and time.time() - _last_reopen > 60:
        # The SSH master can drop (network blip, laptop sleep); reopen it here
        # so the panel and "Run on pod" recover on their own. At most once a
        # minute, so a pod that's really gone doesn't stall every poll.
        _last_reopen = time.time()
        try:
            ensure_tunnel()
        except (PodError, subprocess.TimeoutExpired) as exc:
            out["error"] = str(exc)
    if not pod or not _tunnel_ok():
        return out
    out["connected"] = True
    try:
        out["health"] = httpx.get(_api_url("/health"), timeout=5).json()
    except (httpx.HTTPError, ValueError):
        out["health"] = None
    res = ssh("nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu "
              "--format=csv,noheader,nounits", check=False, timeout=15)
    if res.returncode == 0 and res.stdout.strip():
        name, used, total, util = [x.strip() for x in res.stdout.strip().split(",")][:4]
        out["gpu"] = {"name": name, "mem_used_mb": int(used), "mem_total_mb": int(total),
                      "util": int(util)}
    out["busy"] = pod_busy()
    return out


# ---------------------------------------------------------------------------
# Remote jobs
# ---------------------------------------------------------------------------

class _Job:
    """Mirrors one pod job into its local record."""

    def __init__(self, gen_id: str):
        self.gen_id = gen_id
        self.gen = _ctx["active_generations"][gen_id]
        self.lines: List[dict] = []         # bridge lines, shown above the pod's log
        self.pod_log: List[dict] = []
        self.reserved: Optional[Path] = None   # output folder claimed locally

    def say(self, line: str, level: str = "info", phase: Optional[str] = None) -> None:
        _log(line, level)
        self.lines.append({"line": f"[pod] {line}", "level": level})
        self._publish(phase=phase)

    def _publish(self, **fields) -> None:
        fields = {k: v for k, v in fields.items() if v is not None}
        self.gen.update(fields)
        self.gen["console_log"] = (self.lines + self.pod_log)[-500:]
        self.gen["updated_at"] = datetime.now().isoformat()

    def cancelled(self) -> bool:
        return self.gen.get("status") == "cancelled"


async def _to_thread(fn, *a, **kw):
    return await asyncio.to_thread(fn, *a, **kw)


async def _wait_download(client: httpx.AsyncClient, job: _Job, label: str, job_id: str) -> None:
    while True:
        await asyncio.sleep(10)
        if job.cancelled():
            raise PodError("cancelled (the download carries on on the pod; it's reused next time)")
        r = (await client.get(f"/api/models/manage/jobs/{job_id}")).json()
        job.say(f"downloading {label}: {r.get('completed')}/{r.get('total')} "
                f"{r.get('current') or ''}".rstrip(), phase="pod: downloading models")
        if r.get("status") != "running":
            if r.get("status") != "completed":
                raise PodError(f"download of {label} ended '{r.get('status')}': "
                               f"{r.get('error') or r.get('failed')}")
            return


async def _ensure_models(client: httpx.AsyncClient, job: _Job, body: dict, task_type: str) -> None:
    """Start and wait for any weights the pod lacks for this job."""
    manage = (await client.get("/api/models/manage", timeout=60)).json()

    if task_type == "video":
        want = str(body.get("task") or "")
        row = next((m for m in manage.get("models", [])
                    if want and (m["key"] == want or want in (m.get("aliases") or []))), None)
        if row and not row.get("downloaded"):
            job.say(f"{row['key']} isn't on the pod yet — downloading "
                    f"(~{row.get('size_gb_estimate') or '?'} GB)", phase="pod: downloading models")
            r = (await client.post(f"/api/models/manage/{row['key']}/download", json={})).json()
            await _wait_download(client, job, row["key"], r["job_id"])
    elif task_type == "hdr_video":
        tool = next((t for t in manage.get("tools", []) if t.get("key") == "ltx_hdr"), None)
        if tool and not tool.get("available"):
            job.say("SDR→HDR weights aren't on the pod yet — downloading", phase="pod: downloading models")
            r = (await client.post("/api/models/manage/tools/ltx_hdr/download", json={}))
            if r.status_code == 200:
                await _wait_download(client, job, "SDR→HDR", r.json()["job_id"])
    # SeedVR2 fetches its own weights on first use, SHA-checked.

    await _ensure_loras(client, job, body, manage)


async def _ensure_loras(client: httpx.AsyncClient, job: _Job, body: dict, manage: dict) -> None:
    """Get every LoRA the request names onto the pod: download add-ons, push the rest."""
    backend = _ctx["generation_backend"]
    names = [body.get("lora")] + [(e.get("name") or e.get("key") or e.get("path"))
                                  for e in (body.get("loras") or []) if not e.get("bypass")]
    addons = {a["install_path"]: (m["key"], a) for m in manage.get("models", [])
              for a in (m.get("addons") or []) if a.get("install_path")}
    added = False
    for name in filter(None, names):
        local = backend._resolve_lora_path(name)
        if not local:
            continue                         # the local run would skip it too
        remote = to_pod_path(Path(local))
        if remote in addons and not addons[remote][1]["present"]:
            model_key, addon = addons[remote]
            job.say(f"downloading LoRA {addon['name']} on the pod", phase="pod: downloading models")
            r = (await client.post(f"/api/models/manage/{model_key}/loras/download",
                                   json={"paths": [addon["path"]]})).json()
            await _wait_download(client, job, addon["name"], r["job_id"])
            added = True
        elif remote not in addons:
            exists = await _to_thread(ssh, f"test -e {shlex.quote(remote)}", 30, False)
            if exists.returncode != 0:
                job.say(f"sending LoRA {Path(local).name}", phase="pod: sending inputs")
                await _to_thread(push, [Path(local)], True)
                added = True
    if added:
        await client.post("/api/pod/rescan-loras")


def _input_paths(body: Any) -> List[Path]:
    """Every existing local file or folder the request body points at."""
    resolve = _ctx["resolve_input_path"]
    found: List[Path] = []

    def walk(v):
        if isinstance(v, dict):
            for x in v.values():
                walk(x)
        elif isinstance(v, list):
            for x in v:
                walk(x)
        elif isinstance(v, str) and v.startswith(_PATH_PREFIXES) and "\n" not in v and len(v) < 2048:
            try:
                p = resolve(v)
            except Exception:
                p = None
            if p is not None and Path(p).exists():
                found.append(Path(p))

    walk(body)
    return sorted(set(found))


async def run_remote(gen_id: str, api_path: str, body: dict, task_type: str) -> None:
    """Run one job on the pod and land its outputs locally.

    gen_id is the local job record, already created by the endpoint. api_path
    is the pod endpoint ("/api/generate/video" or "/api/task/start"), body the
    request exactly as it would be sent locally, task_type "video" or the
    /api/task/start task type (decides which weights to check).
    """
    import project_endpoints as projects    # plain-module import, same shape as the server

    job = _Job(gen_id)
    job._publish(status="running", phase="pod: connecting", progress=0.0)
    pod_id = None
    local_dir: Optional[Path] = None
    try:
        await _to_thread(ensure_tunnel)
        synced = await _to_thread(sync_config)
        if synced == "synced":
            job.say("pushed your updated configs to the pod")

        folder = projects.get_project_folder()
        if not folder:
            raise PodError("Open a project first: pod results land in the project's cache.")
        cache_dir = projects.get_project_cache_dir()

        async with httpx.AsyncClient(base_url=_api_url(""), timeout=30) as client:
            # Project: shot files + storyboard (it carries the mood), then the
            # live shot state, so the pod resolves prompts and caches the same way.
            job._publish(phase="pod: syncing project")
            await _to_thread(ssh, f"mkdir -p {shlex.quote(to_pod_path(folder))}")
            await _to_thread(_rsync, ["--include=*.json", "--exclude=*", f"{folder}/",
                                      f":{to_pod_path(folder)}/"])
            r = await client.post("/api/project/adopt",
                                  json={"folder": str(folder), "state": projects.get_project_state()})
            if r.status_code != 200:
                raise PodError(f"pod couldn't open the project: {r.text[:300]}")

            await _ensure_models(client, job, body, task_type)

            inputs = _input_paths(body)
            if inputs:
                job.say(f"sending {len(inputs)} input(s)", phase="pod: sending inputs")
                await _to_thread(push, inputs)
                # Tell the pod's watchdog these folders came from here, so it
                # doesn't count them as pod results nobody has collected.
                marks = sorted({to_pod_path(p if p.is_dir() else p.parent) for p in inputs})
                await _to_thread(ssh, "touch " + " ".join(shlex.quote(f"{m}/.from_local") for m in marks),
                                 30, False)

            # Reserve output numbering: the pod's allocator scans the shot
            # cache, so give it every directory name this machine already uses.
            await _to_thread(ssh, f"mkdir -p {shlex.quote(to_pod_path(cache_dir))}")
            await _to_thread(_rsync, ["--include=/*/", "--exclude=*", f"{cache_dir}/",
                                      f":{to_pod_path(cache_dir)}/"])

            r = await client.post(api_path, json=body)
            if r.status_code != 200:
                raise PodError(f"pod refused the job: {r.text[:300]}")
            pod_id = r.json()["generation_id"]
            job.say(f"running on the pod (job {pod_id[:8]})", phase="pod: queued")

            final = await _follow(client, job, pod_id)

        if final.get("gen_dir"):
            local_dir = Path(final["gen_dir"])
        if final.get("status") != "complete":
            raise PodError(final.get("error") or f"pod job ended '{final.get('status')}'")

        if local_dir is not None:
            job._publish(phase="pod: bringing results back")
            await _to_thread(pull, local_dir)
            await _to_thread(ssh, f"touch {shlex.quote(to_pod_path(local_dir))}/.pulled", 30, False)
            job.say(f"results in {local_dir}")

        done = {k: final[k] for k in ("outputs", "result", "seed_used", "gen_dir") if k in final}
        job._publish(**done, status="complete", phase="complete", progress=1.0,
                     completed_at=datetime.now().isoformat())

    except Exception as exc:               # noqa: BLE001 — every failure must reach the UI
        if job.cancelled():
            job._publish(phase="cancelled")
            if pod_id:
                # The pod may finish the job anyway; mark its output discarded
                # so the pod's watchdog doesn't wait for it to be collected.
                asyncio.create_task(_discard_when_done(pod_id))
        else:
            job.say(str(exc), "error")
            job._publish(status="failed", error=str(exc), failed_at=datetime.now().isoformat())
        # A reserved but unused output folder would shift local numbering.
        local_dir = local_dir or job.reserved
        if local_dir is not None and local_dir.is_dir() and not any(local_dir.iterdir()):
            local_dir.rmdir()


async def _discard_when_done(pod_id: str) -> None:
    async with httpx.AsyncClient(base_url=_api_url(""), timeout=30) as client:
        for _ in range(720):                # give up after 2 hours
            await asyncio.sleep(10)
            try:
                s = (await client.get(f"/api/status/{pod_id}")).json()
            except (httpx.HTTPError, ValueError):
                continue
            if s.get("status") in ("complete", "failed", "cancelled"):
                break
    # /api/status has no gen_dir; the job record on the pod does, via /api/progress.
    try:
        async with httpx.AsyncClient(base_url=_api_url(""), timeout=30) as client:
            async with client.stream("GET", f"/api/progress/{pod_id}") as resp:
                async for line in resp.aiter_lines():
                    if line.startswith("data: "):
                        gen_dir = json.loads(line[6:]).get("gen_dir")
                        if gen_dir:
                            await _to_thread(ssh, f"touch {shlex.quote(to_pod_path(Path(gen_dir)))}/.pulled",
                                             30, False)
                        break
    except (httpx.HTTPError, PodError, ValueError):
        pass


def _with_dir(gen: dict, reserved: Optional[Path]) -> dict:
    # /api/status doesn't carry gen_dir; the stream may have shown it earlier.
    if reserved is not None and not gen.get("gen_dir"):
        gen["gen_dir"] = str(reserved)
    return gen


async def _follow(client: httpx.AsyncClient, job: _Job, pod_id: str) -> dict:
    """Relay the pod's progress until the job ends. Survives connection drops."""
    gen: dict = {}
    reserved: Optional[Path] = None
    failures = 0
    while True:
        if job.cancelled():
            try:
                await client.post(f"/api/cancel/{pod_id}")
            except httpx.HTTPError:
                pass
            raise PodError("cancelled")
        try:
            async with client.stream("GET", f"/api/progress/{pod_id}", timeout=None) as resp:
                if resp.status_code == 404:
                    raise PodError("the pod no longer knows this job (did its FUK restart?)")
                async for line in resp.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    gen = json.loads(line[6:])
                    failures = 0
                    if gen.get("gen_dir") and reserved is None:
                        reserved = Path(gen["gen_dir"])
                        reserved.mkdir(parents=True, exist_ok=True)   # claim the number locally
                        job.reserved = reserved
                    job.pod_log = gen.get("console_log") or []
                    status = gen.get("status")
                    job._publish(
                        phase=f"pod: {gen.get('phase', '')}".rstrip(": "),
                        progress=gen.get("progress"),
                        current_step=gen.get("current_step"),
                        total_steps=gen.get("total_steps"),
                    )
                    if status in ("complete", "failed", "cancelled"):
                        return _with_dir(gen, reserved)
                    if job.cancelled():
                        break
        except (httpx.HTTPError, OSError) as exc:
            failures += 1
            if failures == 1:
                job.say(f"lost the pod connection ({exc.__class__.__name__}); the job keeps "
                        f"running there — reconnecting", "warning")
            if failures > 60:
                raise PodError("couldn't reach the pod for 10 minutes; the job may still finish "
                               "there — `fukpod ssh` to check")
            await asyncio.sleep(10)
            try:
                await _to_thread(ensure_tunnel)
            except PodError:
                pass
            continue
        # Stream closed without a terminal state (idle timeout): poll once, then re-stream.
        try:
            s = (await client.get(f"/api/status/{pod_id}")).json()
            if s.get("status") in ("complete", "failed", "cancelled"):
                gen.update(s)
                return _with_dir(gen, reserved)
        except (httpx.HTTPError, ValueError):
            pass
