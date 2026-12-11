"""Text-only LLM work on its own model, optionally on the CPU."""

import json
import sys
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "fuk" / "ui"))

import gpu_lease
import llm_endpoints as le


def write_cfg(path, llm=None):
    data = {"ui": {}}
    if llm is not None:
        data["llm"] = llm
    (path / "defaults.json").write_text(json.dumps(data))


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    monkeypatch.delenv("FUK_LLM_TEXT_MODEL", raising=False)
    monkeypatch.delenv("FUK_LLM_TEXT_DEVICE", raising=False)
    monkeypatch.setattr(gpu_lease, "_exemptions", [])
    yield
    gpu_lease.release("test")


def test_missing_section_is_the_old_behaviour(tmp_path):
    write_cfg(tmp_path)
    t = le.text_llm(tmp_path)
    assert (t.model, t.device, t.options, t.keep_alive) == (le.LLM_MODEL, "gpu", {}, 0)
    assert le.text_llm(None).model == le.LLM_MODEL
    assert le.text_llm(tmp_path / "missing").device == "gpu"


def test_cpu_section(tmp_path):
    write_cfg(tmp_path, {"text_model": "qwen3:30b-a3b", "text_device": "cpu",
                         "text_keep_alive": "10m"})
    t = le.text_llm(tmp_path)
    assert t.model == "qwen3:30b-a3b" and t.device == "cpu"
    assert t.options == {"num_gpu": 0}
    assert t.keep_alive == "10m"
    assert t.timeout == le.CPU_REQUEST_TIMEOUT


def test_null_model_falls_back_and_env_overrides(tmp_path, monkeypatch):
    write_cfg(tmp_path, {"text_model": None, "text_device": "gpu"})
    assert le.text_llm(tmp_path).model == le.LLM_MODEL
    monkeypatch.setenv("FUK_LLM_TEXT_MODEL", "other:7b")
    monkeypatch.setenv("FUK_LLM_TEXT_DEVICE", "CPU")
    t = le.text_llm(tmp_path)
    assert (t.model, t.device, t.keep_alive) == ("other:7b", "cpu", "30m")


class _Log:
    def info(self, *a, **k): pass
    def warning(self, *a, **k): pass
    def error(self, *a, **k): pass


def make_app(cfg_dir):
    app = FastAPI()
    le.setup_llm_routes(app, resolve_input_path=Path, log=_Log(), config_dir=cfg_dir)
    return app


def test_lease_lets_expand_through_only_on_the_cpu(tmp_path):
    write_cfg(tmp_path, {"text_model": "m", "text_device": "cpu"})
    make_app(tmp_path)
    assert gpu_lease.acquire("test")
    assert not gpu_lease.blocks("POST", "/api/prompt/expand")
    assert gpu_lease.blocks("POST", "/api/llm/describe")
    assert gpu_lease.blocks("POST", "/api/generate/image")
    # Read live: switching the device back closes it again.
    write_cfg(tmp_path, {"text_model": "m", "text_device": "gpu"})
    assert gpu_lease.blocks("POST", "/api/prompt/expand")
    gpu_lease.release("test")
    assert not gpu_lease.blocks("POST", "/api/prompt/expand")


def test_expand_calls_the_text_model(tmp_path, monkeypatch):
    write_cfg(tmp_path, {"text_model": "qwen3:30b-a3b", "text_device": "cpu"})
    monkeypatch.setattr(le, "_load_tags", list)
    monkeypatch.setattr(le, "_storyboard_context", lambda: ([], {"image": "", "video": ""}))
    monkeypatch.setattr(le, "_lora_tokens", lambda *a, **k: [])
    calls = []

    def fake_chat(messages, **kw):
        calls.append(kw)
        return '{"positive": "A woman lit by a lamp.", "negative": "blur"}'

    monkeypatch.setattr(le, "ollama_chat", fake_chat)
    r = TestClient(make_app(tmp_path)).post("/api/prompt/expand", json={"text": "a woman"})
    assert r.status_code == 200, r.text
    assert r.json()["positive"] == "A woman lit by a lamp."
    assert r.json()["model"] == "qwen3:30b-a3b"
    kw = calls[0]
    assert kw["model"] == "qwen3:30b-a3b"
    assert kw["options"] == {"temperature": 0.7, "num_predict": le.EXPAND_MAX_TOKENS,
                             "num_gpu": 0}
    assert kw["keep_alive"] == "30m" and kw["think"] is False


def test_expand_maps_ollama_errors(tmp_path, monkeypatch):
    write_cfg(tmp_path)
    monkeypatch.setattr(le, "_load_tags", list)
    monkeypatch.setattr(le, "_storyboard_context", lambda: ([], {"image": "", "video": ""}))
    monkeypatch.setattr(le, "_lora_tokens", lambda *a, **k: [])

    def missing(*a, **k):
        raise le.OllamaError(404, "Model m not pulled. Run: ollama pull m")

    monkeypatch.setattr(le, "ollama_chat", missing)
    r = TestClient(make_app(tmp_path)).post("/api/prompt/expand", json={"text": "a woman"})
    assert r.status_code == 404 and "ollama pull m" in r.json()["detail"]
