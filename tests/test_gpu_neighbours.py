"""FUK asks WTF, DAMMIT and Ollama to leave the GPU before using it, and says
when it's using it. No GPU: stubs stand in for them."""

from __future__ import annotations

import asyncio
import contextlib
import json
import sys
import threading
import time
from functools import partial
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "fuk"))
sys.path.insert(0, str(REPO / "fuk" / "ui"))

import gpu_lease
import gpu_neighbours


def alone(monkeypatch, **urls):
    """Only these are there: never the real ones on this machine."""
    for name in ("wtf_url", "dammit_url", "ollama_url"):
        monkeypatch.setattr(gpu_neighbours, name, partial(urls.get, name))


@pytest.fixture
def wtf(monkeypatch):
    """A stub wtf-ai: what it was asked, and whether FUK was busy by then."""
    asked = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["content-length"])))
            asked.append((self.path, body, bool(gpu_neighbours._running)))
            out = b'{"done": true, "loaded": []}'
            self.send_response(200)
            self.send_header("content-length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, *_args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    alone(monkeypatch, wtf_url=f"http://127.0.0.1:{server.server_port}")
    yield asked
    server.shutdown()
    server.server_close()


def test_a_local_job_makes_room_first_and_is_busy_throughout(wtf):
    seen = []

    @gpu_neighbours.local_gpu_job
    async def job(x, y=0):
        seen.append((len(wtf), gpu_neighbours.gpu_busy()))
        return x + y

    assert asyncio.run(job(1, y=2)) == 3
    # Asked once, before the job ran, and already busy by then.
    assert wtf == [("/unload", {"wait": gpu_neighbours.WAIT}, True)]
    assert seen == [(1, True)]
    assert not gpu_neighbours.gpu_busy()


def test_a_failed_job_isnt_busy_for_ever(wtf):
    @gpu_neighbours.local_gpu_job
    async def job():
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        asyncio.run(job())
    assert not gpu_neighbours.gpu_busy()


def test_not_running_costs_nothing(monkeypatch):
    server = HTTPServer(("127.0.0.1", 0), BaseHTTPRequestHandler)
    port = server.server_port
    server.server_close()
    alone(monkeypatch, wtf_url=f"http://127.0.0.1:{port}")
    began = time.monotonic()
    gpu_neighbours.make_room()
    assert time.monotonic() - began < 2


def test_training_makes_room_and_counts_as_busy(wtf):
    assert gpu_lease.acquire("test")
    try:
        assert gpu_neighbours.gpu_busy()
        until = time.monotonic() + 5
        while not wtf and time.monotonic() < until:
            time.sleep(0.02)
        assert [a[0] for a in wtf] == ["/unload"]
    finally:
        gpu_lease.release("test")
    assert not gpu_neighbours.gpu_busy()


@pytest.mark.parametrize(("config", "want"), [
    (None, gpu_neighbours.DEFAULT_WTF),
    ("[ai]\nstart = true\n", gpu_neighbours.DEFAULT_WTF),
    ('[ai]\nservice = "http://localhost:9000/"\n', "http://localhost:9000"),
    ('[ai]\nservice = ""\n', None),
    ('[ai]\nservice = "http://192.168.1.5:8485"\n', None),
    ("not toml [", gpu_neighbours.DEFAULT_WTF),
])
def test_wtfs_address_comes_from_its_config(tmp_path, monkeypatch, config, want):
    monkeypatch.setenv("WTF_CONFIG_DIR", str(tmp_path))
    if config is not None:
        (tmp_path / "config.toml").write_text(config, encoding="utf-8")
    assert gpu_neighbours.wtf_url() == want


def test_gpu_routes_with_and_without_a_lease():
    assert gpu_lease.uses_gpu("POST", "/api/preprocess")
    assert not gpu_lease.uses_gpu("GET", "/api/preprocess")
    assert not gpu_lease.uses_gpu("POST", "/api/seeds")
    assert not gpu_lease.blocks("POST", "/api/preprocess")


def test_ollama_frees_only_whats_on_the_gpu(monkeypatch):
    models = {"vision": 8_000, "text-on-cpu": 0}
    asked = []

    def ask(url, body=None, timeout=5.0):
        if url.endswith("/api/ps"):
            return {"models": [{"name": n, "size_vram": v} for n, v in models.items()]}
        asked.append((url, body))
        del models[body["model"]]
        return {"done": True}

    monkeypatch.setattr(gpu_neighbours, "_ask", ask)
    assert gpu_neighbours._unload_ollama("http://o", 1) == "vision off the GPU"
    assert asked == [("http://o/api/generate", {"model": "vision", "keep_alive": 0})]
    # Nothing on the GPU: nothing to ask or say.
    assert gpu_neighbours._unload_ollama("http://o", 1) is None and len(asked) == 1


def test_one_failing_doesnt_stop_the_others(monkeypatch, wtf, capsys):
    url = gpu_neighbours.wtf_url()
    alone(monkeypatch, wtf_url=url, dammit_url=url, ollama_url=url)
    monkeypatch.setattr(gpu_neighbours, "_unload_ollama", lambda *_: 1 / 0)
    gpu_neighbours.make_room()
    out = capsys.readouterr().out
    assert len(wtf) == 2    # WTF and DAMMIT speak the same /unload
    assert "[GPU] Ollama: couldn't be asked" in out and "[GPU] DAMMIT: its models are off" in out


@pytest.mark.parametrize(("host", "want"), [
    (None, "http://localhost:11434"),
    ("127.0.0.1:11500", "http://127.0.0.1:11500"),
    ("0.0.0.0", "http://127.0.0.1:11434"),
    ("http://192.168.1.5:11434", None),
])
def test_ollamas_address(monkeypatch, host, want):
    if host is None:
        monkeypatch.delenv("OLLAMA_HOST", raising=False)
    else:
        monkeypatch.setenv("OLLAMA_HOST", host)
    assert gpu_neighbours.ollama_url() == want


def test_local_dataset_jobs_make_room(wtf, monkeypatch):
    # Their routes can also start pod jobs, so they aren't in GPU_ROUTES.
    import lora_dataset_manager as datasets

    monkeypatch.setattr(datasets, "dataset_jobs", {})
    for job in (datasets.run_dataset_job("gone", None),
                datasets.rerun_single_variation("gone", "v", None)):
        with contextlib.suppress(Exception):
            asyncio.run(job)
    assert [a[0] for a in wtf] == ["/unload", "/unload"]
