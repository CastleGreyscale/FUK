"""LoRA dataset builds and training on the RunPod pod (pod_bridge), without a pod.

The pod's HTTP API is an httpx.MockTransport; ssh/rsync are recorded, not run.
"""

import asyncio
import json
import sys
from pathlib import Path

import httpx
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "fuk" / "ui"))
sys.path.insert(0, str(ROOT / "fuk"))

import lora_dataset_manager as ldm
import pod_bridge
from core.lora_training import projects as proj_mod
from core.lora_training.config import load_config
from core.lora_training.diffsynth_train import CONTROL_UNION_CHECKPOINT, DiffSynthTrainer

PNG = bytes.fromhex(
    "89504e470d0a1a0a0000000d4948445200000001000000010806000000"
    "1f15c4890000000d49444154789c6360000002000154a24f5d0000000049454e44ae426082")


@pytest.fixture
def fast(monkeypatch):
    """No real waiting, ssh or rsync. Returns the list of recorded calls."""
    calls = []
    real_sleep = asyncio.sleep
    monkeypatch.setattr(pod_bridge.asyncio, "sleep", lambda s: real_sleep(0))
    monkeypatch.setattr(pod_bridge, "ssh", lambda cmd, *a, **k: calls.append(("ssh", cmd)))
    monkeypatch.setattr(pod_bridge, "_rsync", lambda args, *a, **k: calls.append(("rsync", args)))
    monkeypatch.setattr(pod_bridge, "ensure_tunnel", lambda: None)
    return calls


def _client(handler):
    return httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://pod")


# ---------------------------------------------------------------------------
# Training: which weights a run needs
# ---------------------------------------------------------------------------

def _project(tmp_path, control: bool) -> Path:
    src = tmp_path / "src"
    src.mkdir()
    (src / "a.png").write_bytes(PNG)
    models = tmp_path / "models"
    settings = {"name": "proj", "model_id": "Qwen/Qwen-Image", "control_training": control}
    proj_mod.create_project(tmp_path / "projects", settings, str(src), models, log=lambda *_: None)
    return tmp_path / "projects" / "proj"


def test_weight_parts_cover_what_train_py_loads(tmp_path):
    cfg = load_config(_project(tmp_path, control=False) / "project.toml",
                      models_root=tmp_path / "models")
    parts = DiffSynthTrainer().weight_parts(cfg)
    assert ("Qwen/Qwen-Image", "transformer/diffusion_pytorch_model*.safetensors") in parts
    assert ("Qwen/Qwen-Image", "tokenizer/") in parts
    assert ("Qwen/Qwen-Image-Edit", "processor/") in parts


def test_weight_parts_include_the_control_union_checkpoint(tmp_path):
    cfg = load_config(_project(tmp_path, control=True) / "project.toml",
                      models_root=tmp_path / "models")
    repo, _, pattern = CONTROL_UNION_CHECKPOINT.rpartition("/")
    assert (repo, pattern) in DiffSynthTrainer().weight_parts(cfg)


@pytest.mark.skipif(sys.platform == "win32", reason="the pod bridge runs on rsync: POSIX only")
def test_push_project_repoints_the_checkpoint_at_the_pods_models(tmp_path, fast, monkeypatch):
    project = _project(tmp_path, control=True)
    models = tmp_path / "models"
    monkeypatch.setattr(pod_bridge, "_models_root", lambda: models)
    monkeypatch.setattr(pod_bridge, "STATE", tmp_path / "state")
    sent = {}

    def rsync(args, *a, **k):
        fast.append(("rsync", args))
        if args[-1].endswith("/project.toml"):
            sent["toml"] = Path(args[0]).read_text()

    monkeypatch.setattr(pod_bridge, "_rsync", rsync)
    pod_bridge._push_project(project, "/pod/proj")

    first = fast[1][1]
    assert "--delete" in first and "--exclude=/.fuk_training/" in first
    assert f"{pod_bridge.W}/models/{CONTROL_UNION_CHECKPOINT}" in sent["toml"]
    assert str(models) not in sent["toml"]
    assert str(models) in (project / "project.toml").read_text()      # local copy untouched


def test_remote_preflight_ignores_weights_missing_here(tmp_path):
    import lora_training_manager as ltm

    class Llm:
        LLM_MODEL = "x"

    m = ltm.TrainingManager(projects_root=tmp_path / "projects", models_root=tmp_path / "models",
                            loras_root=tmp_path / "loras", captions_data_dir=tmp_path / "c",
                            evict_gpu=lambda: None, gpu_busy=lambda: None,
                            rescan_loras=lambda: None, llm=Llm(), log=lambda *_: None)
    project = _project(tmp_path, control=True)
    local = m.preflight(project)["errors"]
    remote = m.preflight(project, remote=True)["errors"]
    assert any(e.startswith("Model weights not found") for e in local)
    assert any(e.startswith("lora_checkpoint not found") for e in local)
    assert not any(e.startswith(("Model weights", "lora_checkpoint not found")) for e in remote)


# ---------------------------------------------------------------------------
# Training: following the pod's run
# ---------------------------------------------------------------------------

class _Job:
    def __init__(self, project):
        import threading
        self.project = project
        self.log, self.loss, self.progress, self.detail, self.bar = [], [], {}, "", ""
        self.summary = {}
        self.stop_requested = False
        self.lock = threading.Lock()

    def add_log(self, line):
        self.log.append(line)


def test_follow_training_mirrors_the_run_and_pulls_at_the_end(tmp_path, fast):
    statuses = iter([
        {"running": True, "job": {"id": "a", "kind": "train", "project": "/pod/proj",
                                  "status": "running", "log": ["one"], "log_next": 1,
                                  "progress": {"done": 1, "total": 4}, "detail": "epoch 1",
                                  "loss": [{"step": 1, "loss": 0.5}], "bar": ""}},
        {"running": False, "job": {"id": "a", "kind": "train", "project": "/pod/proj",
                                   "status": "done", "log": ["two"], "log_next": 2,
                                   "progress": {"done": 4, "total": 4}, "detail": "Complete",
                                   "loss": [{"step": 1, "loss": 0.5}, {"step": 4, "loss": 0.2}]}},
    ])
    seen = []

    def handler(req):
        seen.append(dict(req.url.params))
        return httpx.Response(200, json=next(statuses))

    job = _Job(tmp_path / "proj")

    async def go():
        async with _client(handler) as client:
            return await pod_bridge._follow_training(
                client, job, pod_bridge._TrainSink(job), tmp_path / "proj", "/pod/proj",
                "/pod/loras/proj", tmp_path / "loras" / "proj")

    assert asyncio.run(go()) == ("done", "Complete")
    assert seen[1]["log_from"] == "1"                       # only new lines are asked for
    assert job.log[:2] == ["one", "two"] and len(job.loss) == 2
    pulls = [c[1] for c in fast if c[0] == "rsync"]
    assert [":/pod/loras/proj/", f"{tmp_path / 'loras' / 'proj'}/"] == pulls[0][-2:]
    assert any(c == ("ssh", "touch /pod/loras/proj/.pulled") for c in fast)


def test_follow_training_forwards_stop(tmp_path, fast):
    posted = []

    def handler(req):
        if req.method == "POST":
            posted.append(req.url.path)
            return httpx.Response(200, json={"stopping": True})
        status = "stopped" if posted else "running"
        return httpx.Response(200, json={"job": {"id": "a", "kind": "train", "project": "/p",
                                                 "status": status, "log": [], "log_next": 0,
                                                 "detail": "Stopped by user"}})

    job = _Job(tmp_path / "proj")
    job.stop_requested = True

    async def go():
        async with _client(handler) as client:
            return await pod_bridge._follow_training(client, job, pod_bridge._TrainSink(job),
                                                     tmp_path, "/p", "/o", tmp_path / "o")

    assert asyncio.run(go())[0] == "stopped"
    assert posted == ["/api/training/stop"]


# ---------------------------------------------------------------------------
# Dataset builder
# ---------------------------------------------------------------------------

def _dataset_job(tmp_path) -> dict:
    src = tmp_path / "in.png"
    src.write_bytes(PNG)
    cfg = {"character": {"base": "a person", "poses": {"front": "from the front",
                                                       "side": "from the side"}}}
    job_id = ldm.create_dataset_job(tmp_path / "datasets", "Bob", "character", [str(src)],
                                    ["poses"], {"seed": 7}, prompt_config=cfg)
    return ldm.dataset_jobs[job_id]


def test_adopt_rebuilds_the_planned_job(tmp_path):
    job = _dataset_job(tmp_path)
    ldm.dataset_jobs.pop(job["job_id"])
    adopted = ldm.adopt_dataset_job("pod-id", Path(job["job_dir"]))
    assert adopted["variations"] == job["variations"]        # same prompts and seeds
    assert [Path(p).exists() for p in adopted["source_paths"]] == [True]
    assert adopted["status"] == "queued" and ldm.dataset_jobs["pod-id"] is adopted


def test_follow_dataset_pulls_before_marking_complete(tmp_path, fast, monkeypatch):
    job = _dataset_job(tmp_path)
    job["status"] = "running"
    job["variations"][0]["approved"] = True                   # decided here; the pod can't undo it
    ids = [v["id"] for v in job["variations"]]
    pulled = []

    def pull(local):
        # At pull time the local record must not yet say completed.
        assert next(v for v in job["variations"] if v["id"] == local.name)["status"] != "completed"
        pulled.append(local.name)

    monkeypatch.setattr(pod_bridge, "pull", pull)
    monkeypatch.setattr(pod_bridge, "to_pod_path", lambda p: f"/pod{p}")
    states = iter([
        {"status": "running", "progress": 0.5, "current_idx": 1, "variations": [
            {"id": ids[0], "status": "completed", "seed": 1, "approved": None},
            {"id": ids[1], "status": "running", "seed": 2}]},
        {"status": "complete", "progress": 1.0, "current_idx": 1, "variations": [
            {"id": ids[0], "status": "completed", "seed": 1},
            {"id": ids[1], "status": "completed", "seed": 2}]},
    ])

    async def go():
        async with _client(lambda req: httpx.Response(200, json=next(states))) as client:
            await pod_bridge._follow_dataset(client, job, pod_bridge._DatasetSink(job), None)

    asyncio.run(go())
    assert pulled == ids
    assert job["status"] == "complete"
    assert [v["status"] for v in job["variations"]] == ["completed", "completed"]
    assert job["variations"][0]["approved"] is True
    manifest = json.loads((Path(job["job_dir"]) / "dataset_manifest.json").read_text())
    assert [v["status"] for v in manifest["variations"]] == ["completed", "completed"]


def test_dataset_endpoints_route_remote_work_to_the_bridge(tmp_path, monkeypatch):
    import lora_dataset_endpoints as lde
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    started = []

    async def fake_remote(job_id, variation_id=None):
        started.append((job_id, variation_id))

    async def fake_local(*a, **k):
        started.append(("local",) + a[:1])

    monkeypatch.setattr(pod_bridge, "run_dataset_remote", fake_remote)
    monkeypatch.setattr(lde, "run_dataset_job", fake_local)
    monkeypatch.setattr(lde, "rerun_single_variation", fake_local)
    app = FastAPI()
    cfg = {"lora_dataset": {"variation_prompts": {
        "character": {"base": "", "poses": {"front": "front"}}}}}
    lde.setup_dataset_routes(app, generation_backend=None, datasets_root=tmp_path / "ds",
                             defaults=cfg, resolve_input_path=lambda p: Path(p))
    client = TestClient(app)
    src = tmp_path / "in.png"
    src.write_bytes(PNG)
    body = {"subject_name": "x", "subject_type": "character", "source_paths": [str(src)],
            "selected_packs": ["poses"], "remote": True}

    job_id = client.post("/api/dataset/create", json=body).json()["job_id"]
    assert started == [(job_id, None)] and ldm.dataset_jobs[job_id]["remote"]
    vid = ldm.dataset_jobs[job_id]["variations"][0]["id"]

    ldm.dataset_jobs[job_id]["variations"][0]["status"] = "completed"
    assert client.post(f"/api/dataset/{job_id}/rerun/{vid}?remote=true").status_code == 200
    assert started[-1] == (job_id, vid)
    assert ldm.dataset_jobs[job_id]["variations"][0]["status"] == "running"

    # Pod side: adopt the pushed folder, then rerun one image of it.
    job_dir = ldm.dataset_jobs[job_id]["job_dir"]
    r = client.post("/api/dataset/adopt", json={"job_id": "p1", "job_dir": job_dir})
    assert r.status_code == 200 and ldm.dataset_jobs["p1"]["status"] == "queued"
    assert client.post("/api/dataset/adopt", json={"job_id": "p1", "job_dir": job_dir}).status_code == 409
    r = client.post("/api/dataset/adopt", json={"job_id": "p2", "job_dir": job_dir, "variation_id": vid})
    assert r.status_code == 200
    assert ldm.dataset_jobs["p2"]["status"] == "complete"            # not "busy" forever
    assert ldm.dataset_jobs["p2"]["variations"][0]["status"] == "running"
