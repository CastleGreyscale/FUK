"""Model downloads that fit the disk, can be stopped, and don't run twice.

The child process is real; what it runs is a stand-in for download_models, so
no test touches the network or needs torch.
"""

import asyncio
import json
import os
import sys
import threading
import time
from pathlib import Path

import httpx
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "fuk" / "ui"))
sys.path.insert(0, str(ROOT / "fuk"))

import model_downloads as md
import model_manager_endpoints as mm
import pod_bridge

GB = 10**9

FAKE_DOWNLOADER = '''
import os, time
from pathlib import Path

def clear_dangling_link(path):
    pass

def download_model_component(model_id, pattern, component_name=None, prefer=None):
    print("chatter that must not be taken for an answer")
    root = Path(os.environ["DIFFSYNTH_MODEL_BASE_PATH"]) / model_id
    with open(root.parent / "calls", "a") as f:
        f.write(pattern + "\\n")
    if pattern == "missing":
        return None
    if pattern == "crash":
        os._exit(3)
    if pattern == "raise":
        raise ValueError("no such thing")
    partial = root / ".cache/huggingface/download/x.abc.incomplete"
    partial.parent.mkdir(parents=True, exist_ok=True)
    partial.write_bytes(b"x" * 5000)
    if pattern == "hang":
        (root / "y.safetensors.incomplete").write_bytes(b"from ModelScope")
        time.sleep(600)
    if pattern == "slow":
        time.sleep(1)
    partial.replace(root / pattern)       # rename() refuses an existing file on Windows
    return [str(root / pattern)]

def fetch_addon_lora(entry, base, prefer=None):
    return Path(base) / entry["path"]
'''


class Log:
    def __init__(self):
        self.lines = []

    def info(self, _who, line):
        self.lines.append(line)

    warning = info


@pytest.fixture
def models(tmp_path, monkeypatch):
    """An empty models folder on a disk with plenty of room, and no hub."""
    stub = tmp_path / "stub"
    stub.mkdir()
    (stub / "download_models.py").write_text(FAKE_DOWNLOADER)
    # The worker's own folder (where the real one lives) comes first on its
    # path, so run a copy of it from elsewhere.
    worker = tmp_path / "worker" / "download_worker.py"
    worker.parent.mkdir()
    worker.write_text((ROOT / "fuk/utils/download_worker.py").read_text())
    monkeypatch.setattr(md, "_WORKER", worker)
    monkeypatch.setattr(sys, "path", [str(stub), *sys.path])
    monkeypatch.setattr(md, "free_bytes", lambda p: 500 * GB)
    monkeypatch.setattr(mm, "_pattern_matches", lambda m, p: None)
    monkeypatch.setattr(mm, "_jobs", {})
    monkeypatch.setattr(mm, "_job_targets", {})
    monkeypatch.setattr(md, "_claims", {})
    monkeypatch.setattr(md, "_claim_roots", {})
    monkeypatch.delenv("RUNPOD_POD_ID", raising=False)
    root = tmp_path / "models"
    (root / "org" / "repo").mkdir(parents=True)
    return root


def _partial(repo: Path, name: str, age: float, size: int = 1000) -> Path:
    p = repo / ".cache/huggingface/download/diffusion_models" / f"{name}.incomplete"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"x" * size)
    then = time.time() - age
    os.utime(p, (then, then))
    return p


def _run(root, *patterns, key="ltx2", log=None):
    targets = [("part", "org/repo", p) for p in patterns]
    job_id, joined = mm._new_job(key, targets)
    assert not joined
    mm._run_download_job(job_id, key, targets, root, log or Log())
    return mm._jobs[job_id]


# ---------------------------------------------------------------------------
# Leftovers
# ---------------------------------------------------------------------------

def test_dead_partial_files_go_and_live_ones_stay(models, monkeypatch):
    repo = models / "org" / "repo"
    monkeypatch.setattr(md, "_STARTED", time.time() - 600)
    dead = _partial(repo, "dead", age=3600)
    ours = _partial(repo, "started-by-this-server", age=300)
    finished = repo / "model.safetensors"
    finished.write_bytes(b"done")
    os.utime(finished, (0, 0))
    assert md.sweep_leftovers(repo) > 0
    assert not dead.exists() and ours.exists() and finished.exists()


def test_a_partial_file_modelscope_can_resume_is_kept(models, monkeypatch):
    repo = models / "org" / "repo"
    monkeypatch.setattr(md, "_STARTED", time.time())
    p = repo / "dit.safetensors.incomplete"
    p.write_bytes(b"x")
    os.utime(p, (0, 0))
    md.sweep_leftovers(repo)
    assert p.exists()


def test_a_download_in_another_process_is_left_alone(models, monkeypatch):
    monkeypatch.setattr(md, "_STARTED", time.time())
    busy = _partial(models / "org" / "repo", "cli", age=60)
    md.sweep_leftovers(models / "org" / "repo")
    assert busy.exists()


def test_a_pod_sweeps_every_repo(models, monkeypatch):
    monkeypatch.setenv("RUNPOD_POD_ID", "p")
    monkeypatch.setattr(md, "_STARTED", time.time())
    a = _partial(models / "org" / "repo", "a", age=60)
    b = _partial(models / "other" / "repo", "b", age=60)
    md.sweep_all_leftovers(models, Log())
    assert not a.exists() and not b.exists()


# ---------------------------------------------------------------------------
# Space
# ---------------------------------------------------------------------------

def test_a_download_that_cannot_fit_never_starts(models, monkeypatch):
    monkeypatch.setattr(md, "free_bytes", lambda p: 22 * GB)
    monkeypatch.setattr(mm, "_pattern_matches", lambda m, p: {p: 86 * GB})
    job = _run(models, "big")
    assert job["status"] == "failed"
    assert "ltx2 needs 86.0 GB more" in job["error"] and "22.0 GB is free" in job["error"]
    assert not (models / "org" / "calls").exists()
    assert md._claims == {}                       # the room is given back


def test_files_already_here_need_no_room(models, monkeypatch):
    here = models / "org" / "repo" / "here"
    here.write_bytes(b"x" * 1000)
    monkeypatch.setattr(md, "free_bytes", lambda p: 0)
    md.check_space("j", "ltx2", {here: 1000}, [])


def test_room_is_shared_with_running_downloads_and_shared_files_count_once(models, monkeypatch):
    monkeypatch.setattr(md, "free_bytes", lambda p: 100 * GB)
    repo = models / "org" / "repo"
    md.check_space("a", "ltx2", {repo / "dit": 60 * GB, repo / "vae": 10 * GB}, [repo])
    with pytest.raises(md.DiskFull, match="other downloads"):
        md.check_space("b", "h3", {repo / "h3": 40 * GB}, [repo])
    md.check_space("c", "hdr", {repo / "vae": 10 * GB, repo / "lora": 20 * GB}, [repo])
    md.release_space("a")
    md.release_space("c")
    md.check_space("b", "h3", {repo / "h3": 40 * GB}, [repo])


def test_what_a_running_download_has_written_is_not_counted_twice(models, monkeypatch):
    repo = models / "org" / "repo"
    monkeypatch.setattr(md, "HEADROOM", 0)
    monkeypatch.setattr(md, "_STARTED", time.time() - 60)
    size = 4 << 20
    md.check_space("a", "ltx2", {repo / "dit": size}, [repo])
    _partial(repo, "dit", age=0, size=size)       # all of it written, not renamed yet
    monkeypatch.setattr(md, "free_bytes", lambda p: size)
    md.check_space("b", "h3", {repo / "h3": size}, [repo])


# ---------------------------------------------------------------------------
# The child process
# ---------------------------------------------------------------------------

def test_a_job_reports_what_worked_and_what_did_not(models):
    log = Log()
    job = _run(models, "one", "missing", "raise", "crash", "two", log=log)
    assert (job["status"], job["completed"]) == ("partial", 2)       # "two" ran after the crash
    assert [f["pattern"] for f in job["failed"]] == ["missing", "raise", "crash"]
    assert any("no such thing" in line for line in log.lines)
    assert any("ended early" in line for line in log.lines)


def test_a_filling_disk_stops_a_hung_download_and_clears_it_up(models, monkeypatch):
    partial = models / "org/repo/.cache/huggingface/download/x.abc.incomplete"
    monkeypatch.setattr(md, "free_bytes", lambda p: 0 if partial.exists() else 500 * GB)
    t0 = time.time()
    job = _run(models, "hang")
    assert job["status"] == "failed" and "almost full" in job["error"]
    assert not list(models.rglob("*.incomplete"))
    assert time.time() - t0 < 60
    # Nothing is left holding the repo: the next download goes straight through.
    monkeypatch.setattr(md, "free_bytes", lambda p: 500 * GB)
    assert _run(models, "one")["status"] == "completed"


def test_the_child_goes_when_its_pipe_closes(models):
    d = md.Downloader(models)
    d._start()
    proc = d._proc
    proc.stdin.close()
    assert proc.wait(timeout=30) == 0


# ---------------------------------------------------------------------------
# One download at a time
# ---------------------------------------------------------------------------

def test_asking_again_joins_the_running_download(models):
    a, b, c = (("part", "org/repo", p) for p in "abc")
    first, _ = mm._new_job("ltx2", [a, b])
    assert mm._new_job("ltx2", [a]) == (first, True)
    assert mm._new_job("ltx2", [a, c])[1] is False         # wants more than it fetches
    assert mm._new_job("ltx2:loras", [a])[1] is False
    mm._update_job(first, status="completed")
    assert mm._new_job("ltx2", [b])[1] is False


def test_two_jobs_take_turns_in_one_repo(models):
    seen = []
    real = mm._update_job

    def spy(job_id, **fields):
        if "waiting for another download" in str(fields.get("current")):
            seen.append(job_id)
        real(job_id, **fields)

    mm._update_job = spy
    try:
        threads = [threading.Thread(target=_run, args=(models, "slow"), kwargs={"key": k})
                   for k in ("ltx2", "tool:ltx_hdr")]
        for t in threads:
            t.start()
        for t in threads:
            t.join(60)
    finally:
        mm._update_job = real
    assert len(seen) == 1
    assert [j["status"] for j in mm._jobs.values()] == ["completed"] * 2


def test_the_download_routes(models, tmp_path, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    config = tmp_path / "config"
    config.mkdir()
    (config / "defaults.json").write_text(json.dumps({"models_root": str(models)}))
    (config / "models.json").write_text(json.dumps({"ltx2": {
        "pipeline": "ltx2", "model_id": "org/repo", "components": [{"pattern": "slow"}]}}))
    (config / "defaults_loras.json").write_text(json.dumps({
        "defined_loras_path": str(models / "loras"),
        "loras": [{"path": "ltx2/hdr", "repo": "org/hdr", "name": "HDR", "model": ["ltx2"]}]}))
    app = FastAPI()
    mm.setup_model_manager_routes(app, config_dir=config, generation_backend=None, log=Log())
    client = TestClient(app)

    def finish(job_id):
        for _ in range(300):
            job = client.get(f"/api/models/manage/jobs/{job_id}").json()
            if job["status"] != "running":
                return job
            time.sleep(0.1)
        raise AssertionError(job)

    first = client.post("/api/models/manage/ltx2/download", json={}).json()
    again = client.post("/api/models/manage/ltx2/download", json={}).json()
    assert again["joined"] and again["job_id"] == first["job_id"]
    loras = client.post("/api/models/manage/ltx2/loras/download", json={}).json()
    assert finish(first["job_id"])["status"] == "completed"
    done = finish(loras["job_id"])
    assert (done["model"], done["status"], done["completed"]) == ("ltx2:loras", "completed", 1)


# ---------------------------------------------------------------------------
# The workstation's side
# ---------------------------------------------------------------------------

def test_prefetch_shows_a_download_the_pod_refused(monkeypatch):
    monkeypatch.setattr(pod_bridge.time, "sleep", lambda s: None)
    jobs = {"1": {"status": "failed", "error": "Not enough disk space"},
            "2": {"status": "completed"},
            "3": {"status": "partial", "failed": [{"label": "Component 2"}]}}
    monkeypatch.setattr(pod_bridge.httpx, "get", lambda url, **k: httpx.Response(
        200, json=jobs[url.rsplit("/", 1)[1]]))
    monkeypatch.setitem(pod_bridge.prefetch_state, "error", None)
    pod_bridge._follow_prefetch({"ltx2": "1", "h3": "2", "wan": "3"}, lambda: False)
    err = pod_bridge.prefetch_state["error"]
    assert "ltx2: Not enough disk space" in err and "wan: couldn't download Component 2" in err
    assert "h3" not in err


def test_a_vanished_pod_ends_the_watch(monkeypatch):
    monkeypatch.setattr(pod_bridge.time, "sleep", lambda s: None)

    def gone(*_a, **_k):
        raise httpx.ConnectError("gone")

    monkeypatch.setattr(pod_bridge.httpx, "get", gone)
    monkeypatch.setitem(pod_bridge.prefetch_state, "error", None)
    pod_bridge._follow_prefetch({"ltx2": "1"}, lambda: False)
    assert pod_bridge.prefetch_state["error"] is None


def test_prefetch_collects_the_jobs_it_started(monkeypatch):
    def pod(request):
        if request.url.path == "/api/models/manage":
            return httpx.Response(200, json={"models": [
                {"key": "ltx2", "downloaded": False, "components": [
                    {"model_id": "a/b", "pattern": "p", "present": False}]},
                {"key": "h3", "downloaded": True, "components": []}]})
        if "tools" in request.url.path:
            return httpx.Response(400, json={"detail": "already downloaded"})
        return httpx.Response(200, json={"job_id": request.url.path.split("/")[-2]})

    real = httpx.AsyncClient
    monkeypatch.setattr(pod_bridge.httpx, "AsyncClient",
                        lambda **k: real(transport=httpx.MockTransport(pod), base_url="http://pod"))
    monkeypatch.setattr(pod_bridge, "_api_url", lambda p: "http://pod" + p)
    monkeypatch.setattr(pod_bridge, "_on_huggingface", lambda m: True)
    started = {}
    asyncio.run(pod_bridge._prefetch(["ltx2", "h3", "ltx2:loras", "tool:ltx_hdr"], started))
    assert started == {"ltx2": "ltx2", "ltx2:loras": "loras"}
