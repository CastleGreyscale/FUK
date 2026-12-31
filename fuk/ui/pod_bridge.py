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
import copy
import hashlib
import json
import os
import shlex
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional

import httpx

import job_slots

STATE = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "fukpod"
POD_FILE = STATE / "pod"
KNOWN_HOSTS = STATE / "known_hosts"
KEY_FILE = STATE / "id_ed25519"
# ControlMaster sockets: unix socket paths are capped at 108 bytes, so they go
# in the short per-user runtime dir rather than under a possibly deep $HOME.
# os.getuid() doesn't exist on Windows, and this module is imported at server
# start, so calling it unguarded crashed FUK there before any pod was involved.
SOCKETS = Path(os.environ.get("XDG_RUNTIME_DIR")
               or (f"/tmp/fukpod-{os.getuid()}" if hasattr(os, "getuid")
                   else str(Path(os.environ.get("TEMP", Path.home())) / "fukpod"))) / "fukpod"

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
    with job_slots.uncaptured():        # a local job may be running beside this one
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


def _rsync_cmd(args: List[str]) -> List[str]:
    """rsync over the pod's SSH; arguments starting with ':' are pod paths."""
    pod = _pod()
    rsh = "ssh " + " ".join(shlex.quote(o) for o in _ssh_opts(pod))
    # --no-owner/--no-group: a RunPod network volume is NFS, where the pod's
    # root may not chown, and every failed chown turns the copy into exit 23.
    full = ["rsync", "-a", "--no-owner", "--no-group", "-e", rsh]
    for a in args:
        full.append(f"root@{pod['POD_IP']}:{a[1:]}" if a.startswith(":") else a)
    return full


def _rsync(args: List[str], timeout: Optional[float] = None) -> None:
    full = _rsync_cmd(args)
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


def _still_running(gen: dict) -> bool:
    """A pod job record whose worker hasn't finished yet.

    /api/cancel flips status to "cancelled" at once, while the worker only
    stops at its next check (older pod images never stop a video run at all).
    Until the worker ends it the phase stays "cancelling", and the job still
    holds the GPU and still writes into its output folder.
    """
    return (gen.get("status") in ("queued", "running")
            or (gen.get("status") == "cancelled" and gen.get("phase") == "cancelling"))


def pod_busy() -> List[str]:
    """What a pod restart would kill right now."""
    busy = []
    try:
        jobs = httpx.get(_api_url("/api/models/manage/jobs"), timeout=5).json().get("jobs", [])
        if any(j.get("status") == "running" for j in jobs):
            busy.append("downloads")
        active = httpx.get(_api_url("/api/status"), timeout=5).json().get("active", [])
        if any(_still_running(g) for g in active):
            busy.append("a job")
        # Neither shows in /api/status: dataset builds call the backend
        # directly, and training is its own subprocess.
        if httpx.get(_api_url("/api/training/status"), timeout=5).json().get("running"):
            busy.append("LoRA training")
        builds = httpx.get(_api_url("/api/dataset/list"), timeout=5).json()
        if any(b.get("status") in ("queued", "running") for b in builds):
            busy.append("a dataset build")
    except (httpx.HTTPError, ValueError, AttributeError):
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
    # The template's FUK_PREFETCH, now against the real configs. Run from here
    # rather than the pod's prefetch.sh so ModelScope-only parts are uploaded
    # instead of crawling down from ModelScope (see _fetch_model).
    start_prefetch()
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
    if synced == "unchanged":
        # sync_config starts the prefetch only when it pushes. With a network
        # volume the configs are often already there, but weights may not be
        # (a new model in the list, a fresh volume). Files already present are
        # skipped, so on a pod that has everything this is a few seconds of checks.
        start_prefetch()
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
    out["prefetch"] = dict(prefetch_state)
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
                               f"{r.get('error') or _failed_parts(r)}")
            return


# ---------------------------------------------------------------------------
# Weights the pod lacks: ModelScope-only parts go up from here
#
# The pod's downloader tries Hugging Face, then ModelScope. ModelScope throttles
# RunPod's addresses (a 6.3GB file crawled at ~1MB/s on the first real pod), so
# parts that exist *only* there are uploaded from this machine's models folder
# instead (~10MB/s on a home line). Everything on Hugging Face still downloads
# on the pod, which is far faster than any upload. As of Nov 2026 that's two
# repos: DiffSynth-Studio/LTX-2.5-Repackage (LTX text post-modules + tokenizer)
# and DiffSynth-Studio/Wan-Series-Converted-Safetensors (Wan T5 + VAE).
# ---------------------------------------------------------------------------

_on_hf: Dict[str, bool] = {}


def _on_huggingface(model_id: str) -> bool:
    """Whether Hugging Face serves this repo. Cached per process.

    Signed out, HF answers a repo that doesn't exist with 401 "Invalid username
    or password" (it won't confirm private names), while a gated repo still
    returns its metadata with 200. So 200 means "the pod can fetch it from HF".
    """
    if model_id not in _on_hf:
        try:
            r = httpx.get(f"https://huggingface.co/api/models/{model_id}", timeout=15)
        except httpx.HTTPError:
            return True                       # unknown: leave it to the pod's own download
        _on_hf[model_id] = r.status_code == 200
    return _on_hf[model_id]


def _local_matches(model_id: str, pattern: str) -> List[Path]:
    """This machine's files for one component, matched the way the Models panel does."""
    import glob
    root = _models_root() / model_id
    if not root.exists():
        return []
    pat = "*" if pattern in (None, "", "./") else (pattern + "*" if pattern.endswith("/") else pattern)
    found = [root / m for m in glob.glob(pat, root_dir=str(root))]
    # A directory pattern ("tokenizer/") matches its files; upload the folder whole.
    if pattern and pattern.endswith("/"):
        return [root / pattern.rstrip("/")] if found else []
    return found


async def _upload(job: _Job, local: Path) -> None:
    """Send one file or folder to the pod, visible to FUK only once complete.

    Goes to a hidden temp name beside the target (FUK counts a component present
    as soon as anything matches its pattern, and globs skip dotfiles), then is
    renamed into place. An interrupted upload resumes from the temp copy.
    """
    remote = to_pod_path(local)
    if not remote.startswith(f"{W}/models/"):
        raise PodError(f"refusing to upload weights outside the pod's models folder: {remote}")
    # The prefetch (its own thread) and a job may both want the same file.
    lock = _upload_locks.setdefault(remote, threading.Lock())
    # Polled rather than a blocking acquire in a worker thread: a cancelled job
    # must not leave a thread behind that grabs the lock later and never lets go.
    while not lock.acquire(blocking=False):
        if job.cancelled():
            raise PodError("cancelled")
        await asyncio.sleep(2)
    try:
        exists = await _to_thread(ssh, f"test -e {shlex.quote(remote)}", 30, False)
        if exists.returncode == 0:
            return                            # the other one got there first
        await _upload_locked(job, local, remote)
    finally:
        lock.release()


_upload_locks: Dict[str, threading.Lock] = {}


async def _upload_locked(job: "_Job", local: Path, remote: str) -> None:
    parent, name = str(Path(remote).parent), Path(remote).name
    tmp = f"{parent}/.{name}.uploading"
    total = (sum(f.stat().st_size for f in local.rglob("*") if f.is_file())
             if local.is_dir() else local.stat().st_size)
    await _to_thread(ssh, f"mkdir -p {shlex.quote(parent)}")

    src, dst = (f"{local}/", f":{tmp}/") if local.is_dir() else (str(local), f":{tmp}")
    # A process, not a thread, so a cancel can actually stop the transfer.
    # --inplace writes straight to tmp (measurable, and resumable after a cancel).
    proc = subprocess.Popen(_rsync_cmd(["-L", "--inplace", src, dst]),
                            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    job.say(f"uploading {name} ({total / 1e9:.1f} GB) from this machine — ModelScope is too "
            f"slow from RunPod", phase="pod: uploading weights")
    t0, last = time.time(), 0
    while proc.poll() is None:
        for _ in range(10):
            await asyncio.sleep(1)
            if proc.poll() is not None or job.cancelled():
                break
        if proc.poll() is not None or job.cancelled():
            break
        res = await _to_thread(ssh, f"du -sb {shlex.quote(tmp)} 2>/dev/null | cut -f1", 30, False)
        sent = int(res.stdout.strip() or 0)
        rate = (sent - last) / 10 / 1e6
        last = sent
        job._publish(phase=f"pod: uploading {name} {100 * sent // max(total, 1)}% "
                           f"({rate:.0f} MB/s)",
                     progress=min(sent / max(total, 1), 1.0))
    if job.cancelled() and proc.poll() is None:
        proc.terminate()
        proc.wait(timeout=10)
        raise PodError("cancelled (the partial upload is kept and resumes next time)")
    if proc.returncode != 0:
        err = (proc.stderr.read() if proc.stderr else "").strip().splitlines()
        raise PodError(f"upload of {name} failed: {err[-1] if err else proc.returncode}")
    q_tmp, q_remote = shlex.quote(tmp), shlex.quote(remote)
    await _to_thread(ssh, f"rm -rf {q_remote} && mv {q_tmp} {q_remote}")
    job.say(f"uploaded {name} in {(time.time() - t0) / 60:.1f} min")


async def _fetch_model(client: httpx.AsyncClient, job: "_Job", row: dict,
                       wait: bool = True) -> Optional[str]:
    """Get a model's missing components onto the pod: upload ModelScope-only parts, download the rest.

    wait=False (the prefetch) starts the pod-side downloads and returns their job id.
    """
    missing = [c for c in row.get("components", []) if not c.get("present")]
    uploaded = set()
    for c in missing:
        if _on_huggingface(c["model_id"]):
            continue
        local = await _to_thread(_local_matches, c["model_id"], c["pattern"])
        if not local:
            continue                          # not here either: the pod's own download is all there is
        for path in local:
            await _upload(job, path)
        uploaded.add(c["pattern"])

    rest = [c["pattern"] for c in missing if c["pattern"] not in uploaded]
    if rest:
        job.say(f"{row['key']}: downloading {len(rest)} part(s) on the pod "
                f"(~{row.get('size_gb_estimate') or '?'} GB for the whole model)",
                phase="pod: downloading models")
        r = await client.post(f"/api/models/manage/{row['key']}/download", json={"patterns": rest})
        if r.status_code != 200:
            raise PodError(f"the pod wouldn't download {row['key']}: {_detail(r)}")
        job_id = r.json()["job_id"]
        if not wait:
            return job_id
        await _wait_download(client, job, row["key"], job_id)
    return None


def _detail(r: httpx.Response) -> str:
    try:
        return str(r.json().get("detail") or r.text[:300])
    except (ValueError, AttributeError):
        return r.text[:300]


# ---------------------------------------------------------------------------
# Prefetch after connect (FUK_PREFETCH, e.g. "ltx2 ltx2:loras tool:ltx_hdr")
# ---------------------------------------------------------------------------

prefetch_state: Dict[str, Any] = {"running": False, "detail": "", "error": None}


class _PrefetchJob:
    """Stands in for a job record: the prefetch reports to prefetch_state."""

    def say(self, line: str, level: str = "info", phase: Optional[str] = None) -> None:
        _log(f"prefetch: {line}", level)
        prefetch_state["detail"] = line

    def _publish(self, **fields) -> None:
        if fields.get("phase"):
            prefetch_state["detail"] = fields["phase"].replace("pod: ", "")

    def cancelled(self) -> bool:
        return False


def start_prefetch() -> None:
    """Start the pod template's FUK_PREFETCH in the background, if set and not already running."""
    if prefetch_state["running"]:
        return
    items = ssh(f". {W}/.pod_env 2>/dev/null; echo ${{FUK_PREFETCH:-}}", 30, False).stdout.split()
    if not items:
        return
    prefetch_state.update(running=True, detail="starting", error=None)
    global _prefetch_run
    _prefetch_run += 1
    this_run = _prefetch_run

    def run():
        started: Dict[str, str] = {}
        try:
            asyncio.run(_prefetch(items, started))
            prefetch_state["detail"] = "uploads done; any Hugging Face downloads continue on the pod"
        except Exception as exc:          # noqa: BLE001 — shown in the panel
            prefetch_state["error"] = str(exc)
            _log(f"prefetch failed: {exc}", "warning")
        finally:
            prefetch_state["running"] = False
        # Not counted as running: a config sync restarts the pod's FUK, which
        # ends these downloads, and then has to be able to start a new prefetch.
        _follow_prefetch(started, lambda: _prefetch_run != this_run)

    threading.Thread(target=run, name="pod-prefetch", daemon=True).start()


_prefetch_run = 0


def _follow_prefetch(started: Dict[str, str], superseded) -> None:
    """Watch the downloads a prefetch started ({item: job id}) and show what failed.

    Nothing waits for them, so a failure (a full volume, say) used to show only
    in the pod's own Models panel. Ends when they do, when a newer prefetch
    takes over, or when the pod stops answering.
    """
    problems, silent = [], 0
    while started and silent < 20 and not superseded():
        time.sleep(15)
        for item, job_id in list(started.items()):
            try:
                r = httpx.get(_api_url(f"/api/models/manage/jobs/{job_id}"), timeout=10)
                job = r.json() if r.status_code == 200 else {}
            except (httpx.HTTPError, ValueError):
                silent += 1
                continue
            silent = 0
            if job.get("status") == "running":
                continue
            del started[item]                 # finished, or the pod's FUK restarted
            if job.get("status") in ("failed", "partial"):
                problems.append(f"{item}: {job.get('error') or _failed_parts(job)}")
                _log(f"prefetch: {problems[-1]}", "warning")
                if not superseded():
                    prefetch_state["error"] = " · ".join(problems)


def _failed_parts(job: dict) -> str:
    parts = [str(f.get("label") or f.get("pattern")) for f in job.get("failed") or []]
    return f"couldn't download {', '.join(parts)}"


async def _prefetch(items: List[str], started: Dict[str, str]) -> None:
    """Start each item's downloads, filling `started` with {item: job id}."""
    job = _PrefetchJob()
    async with httpx.AsyncClient(base_url=_api_url(""), timeout=60) as client:
        manage = (await client.get("/api/models/manage")).json()
        models = {m["key"]: m for m in manage.get("models", [])}
        for item in items:
            if item.startswith("tool:"):
                # Tools' weights are all on Hugging Face: the pod downloads them.
                r = await client.post(f"/api/models/manage/tools/{item[5:]}/download", json={})
            elif item.endswith(":loras"):
                r = await client.post(f"/api/models/manage/{item[:-6]}/loras/download", json={})
            else:
                if item in models and not models[item].get("downloaded"):
                    job_id = await _fetch_model(client, job, models[item], wait=False)
                    if job_id:
                        started[item] = job_id
                continue
            if r.status_code == 200:          # 400: already there
                started[item] = r.json()["job_id"]


async def _ensure_models(client: httpx.AsyncClient, job: _Job, body: dict, task_type: str) -> None:
    """Start and wait for any weights the pod lacks for this job."""
    manage = (await client.get("/api/models/manage", timeout=60)).json()

    if task_type == "video":
        await _ensure_model_key(client, job, str(body.get("task") or ""), manage)
    elif task_type == "hdr_video":
        tool = next((t for t in manage.get("tools", []) if t.get("key") == "ltx_hdr"), None)
        if tool and not tool.get("available"):
            job.say("SDR→HDR weights aren't on the pod yet — downloading", phase="pod: downloading models")
            r = (await client.post("/api/models/manage/tools/ltx_hdr/download", json={}))
            if r.status_code == 200:
                await _wait_download(client, job, "SDR→HDR", r.json()["job_id"])
    # SeedVR2 fetches its own weights on first use, SHA-checked.

    await _ensure_loras(client, job, body, manage)


async def _ensure_model_key(client: httpx.AsyncClient, job, want: str, manage: dict) -> None:
    """Fetch one models.json entry (by key or alias) if the pod lacks any of it."""
    row = next((m for m in manage.get("models", [])
                if want and (m["key"] == want or want in (m.get("aliases") or []))), None)
    if row and not row.get("downloaded"):
        await _fetch_model(client, job, row)


async def _ensure_components(client: httpx.AsyncClient, job, needed: List[tuple]) -> None:
    """Get (model_id, pattern) weight parts onto the pod, whichever models.json entry lists them.

    Training names its weights by repo and pattern rather than by FUK model key.
    The parts are fetched through the entry that lists them (Hugging Face on the
    pod, ModelScope-only parts uploaded from here). A part no entry lists is
    uploaded from this machine's models folder if it is here.
    """
    manage = (await client.get("/api/models/manage", timeout=60)).json()
    wanted = {tuple(w) for w in needed}
    # The entry covering most of the run wins (qwen_image over a model that
    # merely shares its VAE), the plainest on a tie (qwen_image over EliGen,
    # which adds a LoRA), so the parts are fetched and shown under one name.
    models = sorted(manage.get("models", []), key=lambda m: (
        -sum((c.get("model_id"), c.get("pattern")) in wanted for c in m.get("components", [])),
        len(m.get("components", []))))
    rows: Dict[str, dict] = {}
    listed = set()
    for want in needed:
        for m in models:
            comp = next((c for c in m.get("components", [])
                         if (c.get("model_id"), c.get("pattern")) == tuple(want)), None)
            if comp is None:
                continue
            listed.add(tuple(want))
            if not comp.get("present"):
                row = rows.setdefault(m["key"], {**m, "components": []})
                row["components"].append(comp)
            break
    for row in rows.values():
        await _fetch_model(client, job, row)
    for model_id, pattern in needed:
        if (model_id, pattern) in listed:
            continue
        for path in await _to_thread(_local_matches, model_id, pattern):
            await _upload(job, path)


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


def _has_network_volume() -> bool:
    """Whether pods are started on a network volume (Pod panel → Network volume id).

    Taken from FUK's own setting, so a pod attached by hand counts as having no
    volume, and its results are kept, which is the safe way round.
    """
    try:
        import runpod_api                     # imported here: it imports this module
        return bool(runpod_api.load_settings().get("network_volume_id"))
    except Exception:                         # noqa: BLE001 — unknown means "keep"
        return False


def _collected(remote_dir: str) -> None:
    """A pod result is safely on this machine (or was discarded): settle the pod's copy.

    Without a network volume the copy disappears with the pod; mark it .pulled so
    the pod's watchdog knows it may terminate. On a network volume it would
    outlive every pod and slowly fill the volume, so delete it.
    """
    q = shlex.quote(remote_dir)
    # Results sit at the mirrored home path (the pod links it onto the volume).
    # Only ever a generation folder inside a project cache, never anything wider.
    in_cache = remote_dir.startswith(f"{Path.home()}/") and "/cache/" in remote_dir.rstrip("/")
    if _has_network_volume() and in_cache:
        ssh(f"rm -rf {q}", 60, False)
    else:
        ssh(f"touch {q}/.pulled", 30, False)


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
        # Before connecting, which can take a while: the user may move on to
        # another shot as soon as the job is sent.
        folder = projects.get_project_folder()
        if not folder:
            raise PodError("Open a project first: pod results land in the project's cache.")
        cache_dir = projects.get_project_cache_dir()
        shot_state = copy.deepcopy(projects.get_project_state())

        await _to_thread(ensure_tunnel)
        synced = await _to_thread(sync_config)
        if synced == "synced":
            job.say("pushed your updated configs to the pod")

        async with httpx.AsyncClient(base_url=_api_url(""), timeout=30) as client:
            # Project: shot files + storyboard (it carries the mood), then the
            # live shot state, so the pod resolves prompts and caches the same way.
            job._publish(phase="pod: syncing project")
            await _to_thread(ssh, f"mkdir -p {shlex.quote(to_pod_path(folder))}")
            await _to_thread(_rsync, ["--include=*.json", "--exclude=*", f"{folder}/",
                                      f":{to_pod_path(folder)}/"])
            r = await client.post("/api/project/adopt",
                                  json={"folder": str(folder), "state": shot_state})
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

            # One job on the pod at a time: concurrent runs share the cached
            # pipeline, and two MiniMax-H3 runs under CPU offload took the
            # pod's FUK down with no traceback. The lock covers the POST, so
            # a second local job then sees this one in the pod's list.
            async with _submit_lock:
                await _wait_for_free_pod(client, job)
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
            await _to_thread(_collected, to_pod_path(local_dir))
            job.say(f"results in {local_dir}")

            from blender_endpoints import bump_version
            bump_version()                  # History refetches, whichever tab is open

        done = {k: final[k] for k in ("outputs", "result", "seed_used", "gen_dir") if k in final}
        job._publish(**done, status="complete", phase="complete", progress=1.0,
                     completed_at=datetime.now().isoformat())

    except Exception as exc:               # noqa: BLE001 — every failure must reach the UI
        if job.cancelled():
            job._publish(phase="cancelled")
            if pod_id:
                # The pod may finish the job anyway; mark its output discarded
                # so the pod's watchdog doesn't wait for it to be collected.
                asyncio.create_task(_discard_when_done(pod_id, job.reserved))
        else:
            job.say(str(exc), "error")
            job._publish(status="failed", error=str(exc), failed_at=datetime.now().isoformat())
        # A reserved but unused output folder would shift local numbering.
        local_dir = local_dir or job.reserved
        if local_dir is not None and local_dir.is_dir() and not any(local_dir.iterdir()):
            local_dir.rmdir()


_submit_lock = asyncio.Lock()


async def _wait_for_free_pod(client: httpx.AsyncClient, job: _Job) -> None:
    """Hold the job back while the pod is still running another one."""
    said = False
    failures = 0
    while True:
        if job.cancelled():
            raise PodError("cancelled")
        try:
            active = (await client.get("/api/status")).json().get("active", [])
            failures = 0
        except (httpx.HTTPError, ValueError) as exc:
            failures += 1
            if failures > 60:
                raise PodError("couldn't reach the pod for 10 minutes while waiting to start "
                               f"({exc.__class__.__name__})")
            active = None
        if active is not None and not any(_still_running(g) for g in active):
            return
        if not said and active:
            job.say("the pod is still busy with another job; this one starts when it ends",
                    phase="pod: waiting for the pod")
            said = True
        await asyncio.sleep(10)


async def _discard_when_done(pod_id: str, known_dir: Optional[Path] = None) -> None:
    # Wait for the pod's worker to really end. The status reads "cancelled"
    # from the moment the cancel lands, and deleting the folder then pulled it
    # out from under a run that was still going (it failed writing the video).
    async with httpx.AsyncClient(base_url=_api_url(""), timeout=30) as client:
        for _ in range(720):                # give up after 2 hours
            await asyncio.sleep(10)
            try:
                r = await client.get(f"/api/status/{pod_id}")
                if r.status_code == 404:    # the pod's FUK restarted: nothing is running
                    break
                s = r.json()
            except (httpx.HTTPError, ValueError):
                continue
            if not _still_running(s):
                break
    # /api/status has no gen_dir; the job record on the pod does, via /api/progress.
    # The folder the follower saw is the fallback, for a pod that has forgotten the job.
    gen_dir = str(known_dir) if known_dir else None
    try:
        async with httpx.AsyncClient(base_url=_api_url(""), timeout=30) as client:
            async with client.stream("GET", f"/api/progress/{pod_id}") as resp:
                async for line in resp.aiter_lines():
                    if line.startswith("data: "):
                        gen_dir = json.loads(line[6:]).get("gen_dir") or gen_dir
                        break
    except (httpx.HTTPError, ValueError):
        pass
    if gen_dir:
        try:
            await _to_thread(_collected, to_pod_path(Path(gen_dir)))
        except PodError:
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


# ---------------------------------------------------------------------------
# Local work waiting on the pod, besides active_generations
#
# Dataset builds and training keep their own job records, so the Stop button
# and the idle auto-stop (runpod_api.unpulled_jobs) look here as well.
# ---------------------------------------------------------------------------

remote_jobs: Dict[str, str] = {}             # key -> what it is, for messages


async def _reconnect_after(job, failures: int, exc: Exception) -> None:
    """Shared by the followers: say so once, give up after 10 minutes, retry."""
    if failures == 1:
        job.say(f"lost the pod connection ({exc.__class__.__name__}); the work keeps "
                f"running there — reconnecting", "warning")
    if failures > 60:
        raise PodError("couldn't reach the pod for 10 minutes; the work may still finish "
                       "there — `fukpod ssh` to check")
    await asyncio.sleep(10)
    try:
        await _to_thread(ensure_tunnel)
    except PodError:
        pass


def _detail(r: httpx.Response) -> str:
    try:
        return str(r.json().get("detail") or r.text)[:500]
    except ValueError:
        return r.text[:500]


# ---------------------------------------------------------------------------
# LoRA Dataset Builder on the pod
#
# The job is created here as usual (sources copied, variations and seeds fixed,
# manifest written), so the pod runs exactly this set. Its folder goes up to the
# same path on the pod, the pod adopts it from the manifest, and each image
# comes back as soon as it's done. Approving and exporting stay local.
# ---------------------------------------------------------------------------

class _DatasetSink:
    """Stands in for _Job: weight fetches report to the dataset job's pod_phase."""

    def __init__(self, job: dict):
        self.job = job

    def say(self, line: str, level: str = "info", phase: Optional[str] = None) -> None:
        _log(f"dataset {self.job['job_id']}: {line}", level)
        self.job["pod_phase"] = line

    def _publish(self, **fields) -> None:
        if fields.get("phase"):
            self.job["pod_phase"] = fields["phase"].replace("pod: ", "")

    def cancelled(self) -> bool:
        return bool(self.job.get("cancelled"))


async def run_dataset_remote(job_id: str, variation_id: Optional[str] = None) -> None:
    """Generate a dataset job on the pod (or, with variation_id, rerun one image there)."""
    from lora_dataset_manager import dataset_jobs, _save_manifest

    job = dataset_jobs[job_id]
    sink = _DatasetSink(job)
    key = f"dataset:{job_id}:{variation_id or '*'}"
    remote_jobs[key] = f"dataset {job['subject_name']}"
    local_dir = Path(job["job_dir"])
    try:
        remote_dir = to_pod_path(local_dir)
        sink.say("connecting to the pod")
        await _to_thread(ensure_tunnel)
        if await _to_thread(sync_config) == "synced":
            sink.say("pushed your updated configs to the pod")

        async with httpx.AsyncClient(base_url=_api_url(""), timeout=60) as client:
            manage = (await client.get("/api/models/manage")).json()
            await _ensure_model_key(client, sink, str(job["params"].get("model") or ""), manage)
            await _ensure_loras(client, sink, {"lora": job["params"].get("lora")}, manage)
            if sink.cancelled():
                raise PodError("cancelled")

            sink.say("sending sources")
            await _to_thread(ssh, f"mkdir -p {shlex.quote(remote_dir)}")
            await _to_thread(_rsync, ["--exclude=/generated/", "--exclude=/approved/",
                                      f"{local_dir}/", f":{remote_dir}/"])
            r = await client.post("/api/dataset/adopt", json={
                "job_id": job_id, "job_dir": remote_dir, "variation_id": variation_id})
            if r.status_code != 200:
                raise PodError(f"pod refused the dataset job: {_detail(r)}")
            sink.say("generating on the pod")
            await _follow_dataset(client, job, sink, variation_id)

    except Exception as exc:               # noqa: BLE001 — every failure must reach the UI
        sink.say(str(exc), "warning")
        if variation_id:
            v = next((v for v in job["variations"] if v["id"] == variation_id), None)
            if v is not None and v["status"] not in ("completed", "failed"):
                v.update(status="failed", error=str(exc))
        elif job["status"] not in ("complete", "failed", "cancelled"):
            job["status"] = "cancelled" if job.get("cancelled") else "failed"
            job["error"] = str(exc)
    finally:
        remote_jobs.pop(key, None)
        _save_manifest(job)


async def _follow_dataset(client: httpx.AsyncClient, job: dict, sink: _DatasetSink,
                          variation_id: Optional[str]) -> None:
    """Mirror the pod's job into the local one, pulling each image as it lands."""
    from lora_dataset_manager import _save_manifest

    local_dir = Path(job["job_dir"])
    mine = {v["id"]: v for v in job["variations"]}
    cancel_sent = False
    failures = 0
    while True:
        await asyncio.sleep(2)
        if job.get("cancelled") and not cancel_sent and not variation_id:
            try:
                await client.post(f"/api/dataset/{job['job_id']}/cancel")
                cancel_sent = True
            except httpx.HTTPError:
                pass
        try:
            r = await client.get(f"/api/dataset/{job['job_id']}")
            if r.status_code == 404:
                raise PodError("the pod no longer knows this dataset job (did its FUK restart?)")
            pod = r.json()
            failures = 0
        except (httpx.HTTPError, OSError, ValueError) as exc:
            failures += 1
            await _reconnect_after(sink, failures, exc)
            continue

        changed, pulled = False, []
        for pv in pod.get("variations", []):
            lv = mine.get(pv["id"])
            if lv is None or (variation_id and pv["id"] != variation_id):
                continue
            if pv["status"] == lv["status"]:
                continue
            if pv["status"] == "completed":
                # The image first, then the status: the UI shows a variation's
                # image as soon as it reads "completed".
                var_dir = local_dir / "generated" / pv["id"]
                await _to_thread(pull, var_dir)
                pulled.append(shlex.quote(f"{to_pod_path(var_dir)}/.pulled"))
            # Approval is decided here, never taken from the pod.
            lv.update(status=pv["status"], error=pv.get("error"), seed=pv.get("seed", lv.get("seed")))
            changed = True
        if pulled:
            # Tells the pod's watchdog these images are safe here.
            await _to_thread(ssh, "touch " + " ".join(pulled), 30, False)

        if not variation_id:
            job["progress"] = pod.get("progress", job["progress"])
            job["current_idx"] = pod.get("current_idx", job["current_idx"])
            if pod.get("status") and pod["status"] != job["status"]:
                job["status"] = pod["status"]
                changed = True
        if changed:
            _save_manifest(job)

        if variation_id:
            if mine[variation_id]["status"] in ("completed", "failed"):
                return
        elif job["status"] in ("complete", "failed", "cancelled"):
            job["pod_phase"] = None
            return


# ---------------------------------------------------------------------------
# LoRA training on the pod
#
# The local TrainingManager keeps the job slot; this mirrors the pod's run into
# it. The project goes up to the same path on the pod (minus run state and the
# precompute cache), the pod fetches whatever weights it lacks, and checkpoints
# come back as they're written. Captioning stays local: it needs Ollama.
# ---------------------------------------------------------------------------

TRAIN_EXCLUDES = ["/.fuk_training/", "/cache_directory/"]
TRAIN_PULL_EVERY = 120                      # seconds between checkpoint pulls mid-run


class _TrainSink:
    """Stands in for _Job: reports into the training manager's Job."""

    def __init__(self, job):
        self.job = job

    def say(self, line: str, level: str = "info", phase: Optional[str] = None) -> None:
        _log(f"training {self.job.project.name}: {line}", level)
        self.job.add_log(f"[pod] {line}")
        self.job.detail = line

    def _publish(self, **fields) -> None:
        if fields.get("phase"):
            self.job.detail = fields["phase"].replace("pod: ", "")

    def cancelled(self) -> bool:
        return bool(self.job.stop_requested)


def train_remote(job, *, local_output: Path, weights: List[tuple], resume: bool = False) -> tuple:
    """Train job.project on the pod; blocks until the run ends. Returns (status, detail).

    job is lora_training_manager.Job. resume=True only follows a run already
    started (after this server restarted mid-run). Raises PodError on failure.
    """
    return asyncio.run(_train_remote(job, Path(local_output), weights, resume))


async def _train_remote(job, local_output: Path, weights: List[tuple], resume: bool) -> tuple:
    for _ in range(60):                     # a reattach starts before the server's configure()
        if _ctx:
            break
        await asyncio.sleep(1)
    sink = _TrainSink(job)
    project = Path(job.project)
    key = f"train:{project}"
    remote_jobs[key] = f"LoRA training {project.name}"
    try:
        pod_project = to_pod_path(project)
        await _to_thread(ensure_tunnel)
        async with httpx.AsyncClient(base_url=_api_url(""), timeout=60) as client:
            if not resume:
                if await _to_thread(sync_config) == "synced":
                    sink.say("pushed your updated configs to the pod")
                st = (await client.get("/api/training/status")).json()
                if st.get("running"):
                    other = st.get("job") or {}
                    raise PodError(f"the pod is already running a {other.get('kind')} job "
                                   f"for {other.get('project_name')}")
                sink.say("sending the project")
                await _to_thread(_push_project, project, pod_project)
                if sink.cancelled():
                    return "stopped", "Stopped before training started"
                await _ensure_components(client, sink, weights)
                if sink.cancelled():
                    return "stopped", "Stopped before training started"

            r = await client.get("/api/training/preflight", params={"project": pod_project})
            if r.status_code != 200:
                raise PodError(f"the pod can't read the project: {_detail(r)}")
            pre = r.json()
            pod_output = pre["output"]

            if not resume:
                if pre.get("errors"):
                    raise PodError("the pod can't train this yet:\n" + "\n".join(pre["errors"]))
                # A fresh run's checkpoints are uncollected until pulled again.
                await _to_thread(ssh, f"rm -f {shlex.quote(pod_output)}/.pulled", 30, False)
                r = await client.post("/api/training/train", json={"project": pod_project})
                if r.status_code != 200:
                    raise PodError(f"the pod refused to train: {_detail(r)}")
                sink.say("training on the pod")
            return await _follow_training(client, job, sink, project, pod_project,
                                          pod_output, local_output)
    finally:
        remote_jobs.pop(key, None)


def _push_project(project: Path, pod_project: str) -> None:
    """The project to its mirrored path; project.toml re-pointed at the pod's models folder."""
    ssh(f"mkdir -p {shlex.quote(pod_project)}")
    # --delete: an image removed here must not be trained on there. Excluded
    # paths (the pod's own run state and cache) are left alone by it.
    _rsync(["-L", "--delete", *[f"--exclude={e}" for e in TRAIN_EXCLUDES],
            f"{project}/", f":{pod_project}/"])
    # project.toml names weights by absolute path (lora_checkpoint for control
    # training). Under this machine's models_root those live in the pod's.
    toml = (project / "project.toml").read_text(encoding="utf-8")
    local_models = os.path.abspath(_models_root()).rstrip("/") + "/"
    if local_models in toml:
        STATE.mkdir(parents=True, exist_ok=True)
        tmp = STATE / f"project-{hashlib.sha1(str(project).encode()).hexdigest()[:12]}.toml"
        tmp.write_text(toml.replace(local_models, f"{W}/models/"), encoding="utf-8")
        try:
            _rsync([str(tmp), f":{pod_project}/project.toml"])
        finally:
            tmp.unlink(missing_ok=True)


def _pull_training(project: Path, pod_project: str, pod_output: str, local_output: Path,
                   final: bool) -> None:
    """Checkpoints and loss.csv back to the local LoRA folder.

    Mid-run a checkpoint still being written can arrive short; the next pull
    replaces it (rsync compares size and time), and the final one always runs.
    """
    local_output.mkdir(parents=True, exist_ok=True)
    try:
        _rsync(["--exclude=.pulled", f":{pod_output}/", f"{local_output}/"])
    except PodError:
        if final:
            raise
        return                              # nothing written yet, or a blip: next time
    if final:
        run_dir = project / ".fuk_training"
        run_dir.mkdir(parents=True, exist_ok=True)
        try:
            _rsync([f":{pod_project}/.fuk_training/train.log", str(run_dir / "train.log")])
        except PodError:
            pass
        # Tells the pod's watchdog the checkpoints are safe here.
        ssh(f"touch {shlex.quote(pod_output)}/.pulled", 30, False)


async def _follow_training(client: httpx.AsyncClient, job, sink: _TrainSink, project: Path,
                           pod_project: str, pod_output: str, local_output: Path) -> tuple:
    log_from = 0
    pod_job_id = None
    stop_sent = False
    failures = 0
    last_pull = time.time()
    while True:
        if job.stop_requested and not stop_sent:
            try:
                await client.post("/api/training/stop")
                stop_sent = True
                sink.say("asked the pod to stop (it saves what it can first)")
            except httpx.HTTPError:
                pass
        try:
            st = (await client.get("/api/training/status", params={"log_from": log_from})).json()
            failures = 0
        except (httpx.HTTPError, OSError, ValueError) as exc:
            failures += 1
            await _reconnect_after(sink, failures, exc)
            continue

        pj = st.get("job")
        if not pj or pj.get("project") != pod_project or pj.get("kind") != "train":
            # The pod's FUK restarted after the run ended, so it has no job
            # record for it: the run's own file says how it went.
            r = await client.get("/api/training/project", params={"project": pod_project})
            last = (r.json().get("last_run") if r.status_code == 200 else None) or {}
            status = last.get("status") if last.get("status") not in (None, "running") else "interrupted"
            await _to_thread(_pull_training, project, pod_project, pod_output, local_output, True)
            return status, f"Finished on the pod while out of touch ({status})"
        if pj["id"] != pod_job_id:
            if pod_job_id is not None and log_from:
                log_from = 0                # a new record (the pod's FUK reattached): reread
                pod_job_id = pj["id"]
                continue
            pod_job_id = pj["id"]

        for line in pj.get("log") or []:
            job.add_log(line)
        log_from = pj.get("log_next", log_from)
        job.progress = pj.get("progress") or job.progress
        job.detail = pj.get("detail") or job.detail
        job.bar = pj.get("bar") or ""
        if pj.get("summary"):
            job.summary = pj["summary"]
        with job.lock:
            job.loss = list(pj.get("loss") or [])

        if pj.get("status") != "running":
            sink.say("bringing the checkpoints back")
            await _to_thread(_pull_training, project, pod_project, pod_output, local_output, True)
            return pj["status"], pj.get("detail") or pj["status"]
        if time.time() - last_pull > TRAIN_PULL_EVERY:
            await _to_thread(_pull_training, project, pod_project, pod_output, local_output, False)
            last_pull = time.time()
        await asyncio.sleep(3)
