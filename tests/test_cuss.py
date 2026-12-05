"""Installer / CUSS layer tests. No GPU, no network, no real user folders:
every test points CUSS_* and FUK_* at a temp dir (see the `iso` fixture)."""

from __future__ import annotations

import json
import tomllib

import pytest

from cuss import config, doctor, paths


@pytest.fixture
def iso(tmp_path, monkeypatch):
    """Isolated CUSS roots; no FUK_* overrides unless a test sets them."""
    monkeypatch.setenv("CUSS_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.setenv("CUSS_DATA_DIR", str(tmp_path / "data"))
    for kind in paths.KINDS:
        monkeypatch.delenv(f"FUK_{kind.upper()}_DIR", raising=False)
        monkeypatch.delenv(f"DEMO_{kind.upper()}_DIR", raising=False)
    return tmp_path


# ── cuss.toml ────────────────────────────────────────────────────────────────

def test_toml_roundtrip_with_windows_paths(iso):
    data = {
        "models_dir": r"C:\Users\me\models",
        "tools": {"ffmpeg": "/usr/bin/ffmpeg"},
        "apps": {"fuk": {"port": 8000, "lan": False, "tags": ["a", 'b "q"']}},
    }
    config.save(data)
    assert tomllib.loads(config.config_file().read_text()) == data
    assert config.load() == data


def test_dotted_get_set_and_unset(iso):
    assert config.get("apps.fuk.port", 1234) == 1234
    config.set("apps.fuk.port", 8001)
    config.set("models_dir", "/m")
    assert config.get("apps.fuk.port") == 8001
    config.set("apps.fuk.port", None)
    assert config.get("apps.fuk.port") is None
    assert config.get("models_dir") == "/m"


def test_set_through_a_value_is_rejected(iso):
    config.set("models_dir", "/m")
    with pytest.raises(TypeError):
        config.set("models_dir.sub", 1)


# ── Path resolution ──────────────────────────────────────────────────────────

def test_resolution_order(iso, monkeypatch):
    legacy = iso / "repo" / "outputs"
    app = paths.AppPaths("demo", legacy={"outputs": legacy})

    # 4. default
    path, src = app.resolve_with_source("outputs")
    assert (path, src) == (iso / "data" / "demo" / "outputs", "default")

    # an empty legacy folder doesn't count
    legacy.mkdir(parents=True)
    assert app.resolve_with_source("outputs")[1] == "default"

    # 3. legacy with content
    (legacy / "x.png").write_bytes(b"")
    assert app.resolve_with_source("outputs") == (legacy, "legacy")

    # 2. cuss.toml beats legacy
    config.set("apps.demo.outputs_dir", str(iso / "configured"))
    assert app.resolve_with_source("outputs") == (iso / "configured", "cuss.toml")

    # 1. env beats everything
    monkeypatch.setenv("DEMO_OUTPUTS_DIR", str(iso / "env"))
    assert app.resolve_with_source("outputs") == (iso / "env", "env")


def test_legacy_config_needs_a_config_file(iso):
    legacy = iso / "repo" / "config"
    (legacy / "tools").mkdir(parents=True)
    app = paths.AppPaths("demo", legacy={"config": legacy})
    assert app.resolve_with_source("config")[1] == "default"  # dir with stray subdir only
    (legacy / "models.json").write_text("{}")
    assert app.resolve_with_source("config") == (legacy, "legacy")


def test_find_tool_prefers_env_then_bin_dir(iso, monkeypatch):
    exe = ".exe" if paths.sys.platform == "win32" else ""
    local = paths.bin_dir() / f"cusstool{exe}"
    local.parent.mkdir(parents=True)
    local.write_bytes(b"")
    assert paths.find_tool("cusstool") == str(local)
    monkeypatch.setenv("CUSS_CUSSTOOL", "/opt/x/cusstool")
    assert paths.find_tool("cusstool") == "/opt/x/cusstool"


# ── SPA serving ──────────────────────────────────────────────────────────────

def test_mount_spa_routes(tmp_path):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from cuss.serve import mount_spa

    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<html>app</html>")
    (dist / "assets" / "app.js").write_text("js")
    (dist / "favicon.svg").write_text("svg")
    (tmp_path / "secret.txt").write_text("nope")

    app = FastAPI()

    @app.get("/api/ping")
    def ping():
        return {"ok": True}

    mount_spa(app, dist)
    c = TestClient(app)
    assert c.get("/api/ping").json() == {"ok": True}
    assert c.get("/").text == "<html>app</html>"
    assert c.get("/shots/12").text == "<html>app</html>"     # client-side route
    assert c.get("/assets/app.js").text == "js"
    assert c.get("/favicon.svg").text == "svg"
    assert c.get("/api/missing").status_code == 404           # real 404, not HTML
    assert "nope" not in c.get("/../secret.txt").text         # never outside dist


# ── Doctor ───────────────────────────────────────────────────────────────────

def test_doctor_report_json_and_exit_code(capsys):
    def ok():
        return doctor.Result("a", "A", doctor.PASS, "fine")

    def bad():
        return [doctor.Result("b", "B", doctor.FAIL, "broken", fix="do x")]

    def crashes():
        raise RuntimeError("boom")

    results = doctor.run([ok, bad, crashes])
    assert [r.status for r in results] == [doctor.PASS, doctor.FAIL, doctor.FAIL]
    assert doctor.report(results, as_json=True, app="t") == 1
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "fail" and out["app"] == "t"
    assert out["results"][1] == {"id": "b", "layer": "B", "status": "fail",
                                 "summary": "broken", "fix": "do x"}
    assert doctor.report([results[0]], as_json=True) == 0


def test_doctor_dir_writable(tmp_path):
    assert doctor.check_dir_writable(tmp_path, "x", "X").status == doctor.PASS
    missing = tmp_path / "nope"
    assert doctor.check_dir_writable(missing, "x", "X").status == doctor.FAIL
    assert doctor.check_dir_writable(missing, "x", "X", create=True).status == doctor.PASS


# ── FUK setup pieces ─────────────────────────────────────────────────────────

def test_templates_are_valid_json():
    from fuk import paths as fuk_paths

    templates = sorted(fuk_paths.TEMPLATES_DIR.rglob("*.json"))
    assert len(templates) >= 8
    for t in templates:
        json.loads(t.read_text(encoding="utf-8"))


def test_write_configs_substitutes_models_dir(iso, monkeypatch):
    from fuk import paths as fuk_paths
    from fuk.cli import setup

    cfg = iso / "fukcfg"
    monkeypatch.setattr(fuk_paths, "CONFIG_DIR", cfg)
    models = iso / r"we\ird models"  # a backslash must survive JSON escaping
    steps = []
    setup.write_configs(models, lambda *a: steps.append(a))

    defaults = json.loads((cfg / "defaults.json").read_text())
    assert defaults["models_root"] == str(models)
    assert "/path/to/your/models" not in (cfg / "models.json").read_text()
    json.loads((cfg / "models.json").read_text())
    assert (cfg / "models.json.template").is_file()
    assert config.get("models_dir") == str(models)

    # Re-run never overwrites a live file.
    (cfg / "defaults_vram.json").write_text('{"mine": true}')
    setup.write_configs(models, lambda *a: None)
    assert json.loads((cfg / "defaults_vram.json").read_text()) == {"mine": True}


def test_set_models_dir_edits_only_that_line(iso, monkeypatch):
    from fuk import paths as fuk_paths
    from fuk.cli import setup

    cfg = iso / "c"
    cfg.mkdir()
    monkeypatch.setattr(fuk_paths, "CONFIG_DIR", cfg)
    original = '{\n  "models_root": "/old",\n  "keep":   [1,2,   3]\n}\n'
    (cfg / "defaults.json").write_text(original)
    setup.set_models_dir(iso / "new")
    text = (cfg / "defaults.json").read_text()
    assert '"keep":   [1,2,   3]' in text  # formatting untouched
    assert json.loads(text)["models_root"] == str(iso / "new")


def test_vendor_manifest_shape():
    from fuk.cli.vendor import load_manifest

    manifest = load_manifest()
    assert {"DiffSynth-Studio", "Depth-Anything-3", "segment-anything-2"} <= set(manifest)
    for name, spec in manifest.items():
        assert len(spec["sha"]) == 40, name
        assert spec["url"].startswith("https://"), name


def test_install_ps1_is_ascii():
    """Windows PowerShell 5.1 reads a BOM-less .ps1 as cp1252: one em dash in
    a string decodes to a closing quote and the installer fails to parse."""
    from pathlib import Path

    data = (Path(__file__).resolve().parent.parent / "install" / "install.ps1").read_bytes()
    bad = [(i, b) for i, b in enumerate(data) if b > 127]
    assert not bad, f"non-ASCII bytes in install.ps1 at offsets {bad[:5]}"


def test_shipped_templates_are_clean():
    """Templates ship to every user: no personal paths, and every model starts
    disabled (users enable what they download). install/sync_templates.py
    regenerates them from a live config under these rules."""
    import re

    from fuk import paths as fuk_paths

    personal = re.compile(r"(/home/|/Users/|~/|\bbrad\b)", re.IGNORECASE)
    for t in fuk_paths.TEMPLATES_DIR.rglob("*.json"):
        text = t.read_text(encoding="utf-8")
        assert not personal.search(text), (t.name, personal.search(text).group(0))
    models = json.loads((fuk_paths.TEMPLATES_DIR / "models.json").read_text(encoding="utf-8"))
    enabled = [k for k, v in models.items()
               if isinstance(v, dict) and "pipeline" in v and v.get("enabled") is not False]
    assert not enabled, enabled


def test_set_enabled_flips_live_registry(iso, monkeypatch):
    from fuk import paths as fuk_paths
    from fuk.cli import models as models_cli

    cfg = iso / "c"
    cfg.mkdir()
    monkeypatch.setattr(fuk_paths, "CONFIG_DIR", cfg)
    (cfg / "models.json").write_text(json.dumps({
        "_comment": "x — y",
        "a": {"pipeline": "qwen", "model_id": "A", "enabled": False},
        "b": {"pipeline": "wan", "model_id": "B"},
    }), encoding="utf-8")
    assert models_cli.set_enabled(["a", "b", "nope"], True) == ["a"]
    data = json.loads((cfg / "models.json").read_text(encoding="utf-8"))
    assert data["a"]["enabled"] is True and data["_comment"] == "x — y"


def test_h264_args_maps_x264_terms(monkeypatch):
    """libx264 isn't in the LGPL ffmpeg fresh installs download; the helper
    must translate crf/preset/pix_fmt for whatever encoder is there."""
    from cuss import media

    def with_encoders(names, nvenc_ok=True):
        monkeypatch.setattr(media, "_encoders", lambda ff: frozenset(names))
        monkeypatch.setattr(media, "_nvenc_works", lambda ff: nvenc_ok)

    with_encoders({"libx264", "h264_nvenc"})
    assert media.h264_args(14, "slow", "yuv444p", ffmpeg="ff") == [
        "-c:v", "libx264", "-preset", "slow", "-crf", "14", "-pix_fmt", "yuv444p"]

    with_encoders({"h264_nvenc", "libopenh264"})
    args = media.h264_args(14, "slow", "yuv444p", ffmpeg="ff")
    assert args[:2] == ["-c:v", "h264_nvenc"] and "p6" in args and "high444p" in args
    assert args[-2:] == ["-pix_fmt", "yuv444p"]

    with_encoders({"h264_nvenc", "libopenh264"}, nvenc_ok=False)  # listed but driver says no
    assert media.h264_args(14, pix_fmt="yuv444p", ffmpeg="ff") == [
        "-c:v", "libopenh264", "-b:v", "40M", "-pix_fmt", "yuv420p"]

    with_encoders(set())
    assert media.h264_args(ffmpeg="ff")[:2] == ["-c:v", "mpeg4"]


def test_weight_problems_detects_truncation_and_missing_shards(tmp_path):
    """A download cut short must not read as complete: DiffSynth then fails at
    load with "Cannot detect the model type … Model hash"."""
    import numpy as np
    from safetensors.numpy import save_file

    from cuss.weights import missing_shards, safetensors_problem, weight_problems

    def shard(i, total=3):
        p = tmp_path / f"diffusion_pytorch_model-{i:05d}-of-{total:05d}.safetensors"
        save_file({f"w{i}": np.zeros((64, 64), dtype=np.float32)}, str(p))
        return p

    files = [shard(1), shard(2), shard(3)]
    assert weight_problems(files) == []

    # truncated: header intact, tensor data cut off
    data = files[1].read_bytes()
    files[1].write_bytes(data[: len(data) - 1000])
    assert "truncated" in safetensors_problem(files[1])

    # missing shard
    files[2].unlink()
    assert missing_shards([files[0], files[1]]) == [
        "diffusion_pytorch_model-00003-of-00003.safetensors"]
    problems = weight_problems([files[0], files[1]])
    assert any("missing" in p for p in problems) and any("truncated" in p for p in problems)

    # junk file
    junk = tmp_path / "junk.safetensors"
    junk.write_bytes(b"\x01")
    assert safetensors_problem(junk) is not None


def test_lockfile_hashes_are_all_or_nothing():
    """The PyTorch index publishes hashes for some wheels and not others. uv
    then checked the Windows torchvision wheel against the *Linux* wheels'
    hashes and failed ("Hash mismatch"). Every wheel of a package version
    needs a hash, or none may have one."""
    import tomllib
    from pathlib import Path

    lock = tomllib.loads((Path(__file__).resolve().parent.parent / "uv.lock").read_text())
    partial = [f"{p['name']} {p.get('version')}" for p in lock["package"]
               if p.get("wheels") and 0 < sum("hash" in w for w in p["wheels"]) < len(p["wheels"])]
    assert not partial, f"fill in the missing wheel hashes: {partial}"


def test_three_way_merge_rules():
    from cuss.configmerge import three_way

    base = {"steps": 20, "cfg": 5, "old": 1, "gone_by_user": 1, "nested": {"a": 1, "b": 2}}
    new = {"steps": 30, "cfg": 7, "added": "x", "gone_by_user": 1,
           "nested": {"a": 1, "b": 3, "c": 4}}
    live = {"steps": 20,            # untouched → follows new default
            "cfg": 6,               # customised → kept
            "old": 1,               # removed upstream, untouched → removed
            "mine": True,           # user's own key → kept
            "nested": {"a": 9, "b": 2}}  # a customised, b untouched
    merged, changes = three_way(live, new, base)
    assert merged == {"steps": 30, "cfg": 6, "mine": True, "added": "x",
                      "nested": {"a": 9, "b": 3, "c": 4}}
    kinds = {(c.kind, ".".join(c.path)) for c in changes}
    assert ("updated", "steps") in kinds and ("removed", "old") in kinds
    assert ("added", "added") in kinds and ("added", "nested.c") in kinds
    assert not any(p == "gone_by_user" for _, p in kinds)  # user deleted it; stays gone

    # No base: only additions, never overwrites.
    merged, changes = three_way({"steps": 20}, {"steps": 30, "x": 1}, None)
    assert merged == {"steps": 20, "x": 1} and [c.kind for c in changes] == ["added"]

    # User-owned keys are never touched; fill applies to additions.
    merged, _ = three_way({"m": {"enabled": True, "path": "/mine"}},
                          {"m": {"enabled": False, "path": "/P/x"}, "n": {"path": "/P/y"}},
                          {"m": {"enabled": True, "path": "/P/x"}},
                          user_owned=lambda p: p[-1] in ("enabled", "path") and len(p) > 1
                          and p[0] == "m",
                          fill=lambda v: v.replace("/P", "/models") if isinstance(v, str)
                          else {k: x.replace("/P", "/models") for k, x in v.items()})
    assert merged["m"] == {"enabled": True, "path": "/mine"}
    assert merged["n"] == {"path": "/models/y"}


def test_setup_upgrades_existing_config(iso, monkeypatch, tmp_path):
    """Install with today's templates, customise, then 'upgrade' to templates
    with a new model, a changed default and a removed key."""
    import shutil

    from fuk import paths as fuk_paths
    from fuk.cli import setup

    cfg, tpl = iso / "cfg", tmp_path / "templates"
    shutil.copytree(fuk_paths.TEMPLATES_DIR, tpl)
    monkeypatch.setattr(fuk_paths, "CONFIG_DIR", cfg)
    monkeypatch.setattr(fuk_paths, "TEMPLATES_DIR", tpl)
    models_dir = iso / "models"
    setup.write_configs(models_dir, lambda *a: None)

    # The user enables a model and changes a generation default.
    m = json.loads((cfg / "models.json").read_text(encoding="utf-8"))
    m["qwen_image"]["enabled"] = True
    (cfg / "models.json").write_text(json.dumps(m), encoding="utf-8")
    d = json.loads((cfg / "defaults.json").read_text(encoding="utf-8"))
    d["image"]["guidance_scale"] = 9.5
    (cfg / "defaults.json").write_text(json.dumps(d), encoding="utf-8")

    # Next version: a new model, a changed default, a new video setting.
    m_t = json.loads((tpl / "models.json").read_text(encoding="utf-8"))
    m_t["brand_new"] = {"pipeline": "qwen", "model_id": "X/Y", "enabled": False,
                        "path": "/path/to/your/models/X/Y"}
    m_t["qwen_image"]["enabled"] = False
    (tpl / "models.json").write_text(json.dumps(m_t), encoding="utf-8")
    d_t = json.loads((tpl / "defaults.json").read_text(encoding="utf-8"))
    d_t["image"]["guidance_scale"] = 3.0
    d_t["video"]["steps"] = 99
    (tpl / "defaults.json").write_text(json.dumps(d_t), encoding="utf-8")

    setup.write_configs(models_dir, lambda *a: None)

    m2 = json.loads((cfg / "models.json").read_text(encoding="utf-8"))
    d2 = json.loads((cfg / "defaults.json").read_text(encoding="utf-8"))
    assert m2["qwen_image"]["enabled"] is True              # user's choice kept
    assert m2["brand_new"]["path"] == f"{models_dir}/X/Y"    # placeholder filled
    assert d2["image"]["guidance_scale"] == 9.5             # customised, kept
    assert d2["video"]["steps"] == 99                       # untouched, updated
    assert list(cfg.glob("defaults.json.bak-*"))            # backup written
    pending = setup.update_configs(models_dir, dry_run=True)
    assert not any(pending.values())                        # now current
