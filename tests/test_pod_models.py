"""The Models tab's Pod view: downloads and deletes on the pod, without a pod."""

import asyncio
import json
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

ROOT = Path(__file__).resolve().parents[1]
for _p in ("fuk/ui", "fuk/core", "fuk"):
    sys.path.insert(0, str(ROOT / _p))

import job_slots
import pod_bridge
import pod_models

PART = {"model_id": "org/repo", "pattern": "a.safetensors"}


@pytest.fixture
def pod(monkeypatch):
    """A connected pod whose API answers from `routes` ({(method, path): reply})."""
    routes, sent = {}, []

    def handler(req):
        path = req.url.path.removeprefix(pod_models.MANAGE)
        body = json.loads(req.content) if req.content else None
        sent.append((req.method, path, body))
        reply = routes.get((req.method, path), (404, {"detail": "nope"}))
        return httpx.Response(reply[0], json=reply[1])

    monkeypatch.setattr(pod_models, "_client", lambda timeout=60: httpx.AsyncClient(
        transport=httpx.MockTransport(handler), base_url="http://pod"))
    monkeypatch.setattr(pod_bridge, "read_pod", lambda: {"POD_IP": "1.2.3.4", "POD_PORT": "22"})
    monkeypatch.setattr(pod_bridge, "pod_busy", list)
    monkeypatch.setattr(pod_bridge, "prefetch_state", {"running": False, "detail": "", "error": None})
    monkeypatch.setattr(job_slots, "holder", lambda slot: None)
    monkeypatch.setattr(pod_models, "_records", {})
    routes["GET", "/jobs"] = (200, {"jobs": []})
    routes["POST", "/ltx2/delete"] = (200, {"success": True, "freed_bytes": 5})
    return routes, sent


def _deletes(sent):
    return [s for s in sent if s[1].endswith("/delete")]


def _ssh_says(monkeypatch, out):
    monkeypatch.setattr(pod_bridge, "ssh", lambda *a, **k: subprocess.CompletedProcess(a, 0, out, ""))


def test_listing_adds_the_room_left_and_the_prefetch_list(pod, monkeypatch):
    pod[0]["GET", ""] = (200, {"models": [], "tools": []})
    _ssh_says(monkeypatch, "space  150000000000  9000000000\nprefetch ltx2 ltx2:loras\n")
    got = asyncio.run(pod_models.listing())
    assert (got["total_bytes"], got["free_bytes"]) == (150 * 10**9, 9 * 10**9)
    assert got["prefetch"] == ["ltx2", "ltx2:loras"]


@pytest.mark.parametrize("out", ["space \nprefetch \n", "", "space 900000000000000 800000000000000\nprefetch\n"])
def test_unknown_or_cluster_wide_space_is_left_out(pod, monkeypatch, out):
    pod[0]["GET", ""] = (200, {"models": []})
    _ssh_says(monkeypatch, out)
    got = asyncio.run(pod_models.listing())
    assert "free_bytes" not in got and got["prefetch"] == []


def test_plan_is_allowed_while_busy_but_deleting_is_not(pod, monkeypatch):
    monkeypatch.setattr(pod_bridge, "pod_busy", lambda: ["a job"])
    asyncio.run(pod_models.delete("ltx2", confirm=False))
    with pytest.raises(pod_bridge.PodError, match="busy with a job"):
        asyncio.run(pod_models.delete("ltx2", confirm=True))
    assert [b for _, _, b in _deletes(pod[1])] == [{"confirm": False}]


def test_delete_refused_while_a_job_is_still_preparing(pod, monkeypatch):
    # The pod is idle, but a job here is sending it inputs and weights.
    monkeypatch.setattr(job_slots, "holder", lambda slot: "gen" if slot == "pod" else None)
    with pytest.raises(pod_bridge.PodError, match="busy"):
        asyncio.run(pod_models.delete("ltx2", confirm=True))
    assert not _deletes(pod[1])


def test_delete_refused_while_that_model_downloads(pod, monkeypatch):
    monkeypatch.setattr(pod_bridge, "pod_busy", lambda: ["downloads"])
    pod[0]["GET", "/jobs"] = (200, {"jobs": [{"model": "ltx2", "status": "running"}]})
    with pytest.raises(pod_bridge.PodError, match="still downloading"):
        asyncio.run(pod_models.delete("ltx2", confirm=True))


def test_delete_allowed_while_another_model_downloads(pod, monkeypatch):
    monkeypatch.setattr(pod_bridge, "pod_busy", lambda: ["downloads"])
    pod[0]["GET", "/jobs"] = (200, {"jobs": [{"model": "wan", "status": "running"}]})
    assert asyncio.run(pod_models.delete("ltx2", confirm=True))["success"]
    assert _deletes(pod[1])[-1][2] == {"confirm": True}


class _NowThread(threading.Thread):
    """Finishes the download before start() returns."""

    def start(self):
        super().start()
        self.join(10)


def _download(pod, monkeypatch, row):
    pod[0]["GET", ""] = (200, {"models": [row]})
    # Only in this module: patching threading.Thread itself would reach asyncio's pool.
    monkeypatch.setattr(pod_models, "threading", SimpleNamespace(Thread=_NowThread))
    return asyncio.run(pod_models.download(row["key"]))["job_id"]


def test_download_follows_the_pods_job(pod, monkeypatch):
    monkeypatch.setattr(pod_bridge, "_on_huggingface", lambda _m: True)
    pod[0]["POST", "/wan/download"] = (200, {"job_id": "abc"})
    pod[0]["GET", "/jobs/abc"] = (200, {"id": "abc", "model": "wan", "status": "running", "total": 1})
    job_id = _download(pod, monkeypatch, {"key": "wan", "components": [{**PART, "present": False}]})
    got = asyncio.run(pod_models.job(job_id))
    assert got["id"] == job_id and got["status"] == "running"
    assert ("POST", "/wan/download", {"patterns": ["a.safetensors"]}) in pod[1]


def test_modelscope_only_parts_are_uploaded_from_here(pod, monkeypatch, tmp_path):
    uploaded = []

    async def upload(_job, path):
        uploaded.append(path)

    monkeypatch.setattr(pod_bridge, "_on_huggingface", lambda _m: False)
    monkeypatch.setattr(pod_bridge, "_local_matches", lambda *_a: [tmp_path / "a.safetensors"])
    monkeypatch.setattr(pod_bridge, "_upload", upload)
    job_id = _download(pod, monkeypatch, {"key": "wan", "components": [{**PART, "present": False}]})
    assert uploaded == [tmp_path / "a.safetensors"]
    assert asyncio.run(pod_models.job(job_id))["status"] == "completed"
    assert not [s for s in pod[1] if s[0] == "POST"]


def test_a_refused_download_says_why(pod, monkeypatch):
    monkeypatch.setattr(pod_bridge, "_on_huggingface", lambda _m: True)
    pod[0]["POST", "/wan/download"] = (400, {"detail": "no room"})
    job_id = _download(pod, monkeypatch, {"key": "wan", "components": [{**PART, "present": False}]})
    got = asyncio.run(pod_models.job(job_id))
    assert got["status"] == "failed" and "no room" in got["error"]


def test_a_download_the_pod_forgot_ends(pod):
    got = asyncio.run(pod_models.job("gone"))
    assert got["status"] == "failed" and "restarted" in got["error"]


def test_no_pod_connected(pod, monkeypatch):
    monkeypatch.setattr(pod_bridge, "read_pod", lambda: None)
    with pytest.raises(pod_bridge.PodError, match="No pod connected"):
        asyncio.run(pod_models.listing())
