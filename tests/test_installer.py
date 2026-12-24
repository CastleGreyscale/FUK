"""Installer tests. No GPU, no network, no real user folders: every test points
CUSS_* and FUK_* at a temp dir (see the `iso` fixture).

The generic CUSS tests (paths, cuss.toml, doctor, serve, config merge, media,
weights) live with cuss itself: github.com/CastleGreyscale/cuss."""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import pytest
from cuss import config, paths

REPO = Path(__file__).resolve().parent.parent


@pytest.fixture
def iso(tmp_path, monkeypatch):
    """Isolated CUSS roots; no FUK_* overrides unless a test sets them."""
    monkeypatch.setenv("CUSS_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.setenv("CUSS_DATA_DIR", str(tmp_path / "data"))
    for kind in paths.KINDS:
        monkeypatch.delenv(f"FUK_{kind.upper()}_DIR", raising=False)
    return tmp_path


# ── Vendor bootstrap: cuss is one of the vendored trees ─────────────────────

def test_vendor_command_is_stdlib_only():
    """`fuk vendor sync` fetches cuss, so it must run before cuss exists."""
    stdlib = set(sys.stdlib_module_names) | {"__future__"}
    tree = ast.parse((REPO / "fuk" / "cli" / "vendor.py").read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert imported <= stdlib, imported - stdlib


def test_vendor_dispatch_happens_before_cuss_import():
    src = (REPO / "fuk" / "cli" / "__init__.py").read_text(encoding="utf-8")
    assert src.index('if argv[:1] == ["vendor"]') < src.index("parser = build_parser()")
    assert "import cuss" not in src and "from cuss" not in src
    assert "import cuss" not in (REPO / "fuk" / "__init__.py").read_text(encoding="utf-8")


def test_cuss_comes_from_the_vendored_repo():
    import tomllib

    import cuss

    manifest = tomllib.loads((REPO / "fuk" / "vendor_manifest.toml").read_text(encoding="utf-8"))
    assert manifest["cuss"]["url"].endswith("CastleGreyscale/cuss.git")
    py = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
    assert py["tool"]["uv"]["sources"]["cuss"]["path"] == "fuk/vendor/cuss"
    assert not (REPO / "cuss").exists(), "the in-repo copy is gone; cuss is vendored"
    assert Path(cuss.__file__).resolve().is_relative_to((REPO / "fuk" / "vendor" / "cuss").resolve())


def test_uninstalled_cuss_falls_back_to_vendored_even_with_stale_folder(tmp_path):
    """A pip venv built before the cuss-repo switch doesn't have cuss
    installed, and pulling the switch leaves the old cuss/ folder with its
    __pycache__ behind, which imports as an empty namespace package. `import
    fuk` must still make the vendored cuss the one that loads (Brad's checkout
    hit "No module named 'cuss'" from the CLI, which imports cuss before
    fuk.paths)."""
    import subprocess

    stale = tmp_path / "cuss" / "__pycache__"
    stale.mkdir(parents=True)
    (stale / "paths.cpython-312.pyc").write_bytes(b"")
    # -S: no site-packages, so cuss isn't installed, as in that pip venv.
    code = ("import sys; sys.path[:0] = [sys.argv[1], sys.argv[2]]; "
            "import fuk, cuss; print(cuss.__file__)")
    r = subprocess.run([sys.executable, "-S", "-c", code, str(tmp_path), str(REPO)],
                       capture_output=True, text=True, check=False)
    assert r.returncode == 0, r.stderr
    vendored = (REPO / "fuk" / "vendor" / "cuss").resolve()
    assert Path(r.stdout.strip()).resolve().is_relative_to(vendored), r.stdout


# ── Setup and shipped files ──────────────────────────────────────────────────

def test_templates_are_valid_json():
    from fuk import paths as fuk_paths

    templates = sorted(fuk_paths.TEMPLATES_DIR.rglob("*.json"))
    assert len(templates) >= 8
    for t in templates:
        json.loads(t.read_text(encoding="utf-8"))


def test_every_config_fragment_the_server_reads_ships_a_template():
    """A fragment with no template is silently absent on every new install
    (defaults_training.json was, so LoRA Training had no presets)."""
    from fuk import paths as fuk_paths

    tree = ast.parse((REPO / "fuk" / "ui" / "fuk_web_server.py").read_text(encoding="utf-8"))
    fragments = {n.value for loop in ast.walk(tree) if isinstance(loop, ast.For)
                 and isinstance(loop.iter, ast.Tuple) and getattr(loop.target, "id", "") == "_fragment"
                 for n in loop.iter.elts if isinstance(n, ast.Constant)}
    assert "defaults_training.json" in fragments
    missing = sorted(f for f in fragments if not (fuk_paths.TEMPLATES_DIR / f).is_file())
    assert not missing, f"no template in fuk/config_templates/ for {missing}"


def test_fresh_install_gets_the_training_presets(iso, monkeypatch):
    from fuk import paths as fuk_paths
    from fuk.cli import setup

    cfg = iso / "fukcfg"
    monkeypatch.setattr(fuk_paths, "CONFIG_DIR", cfg)
    setup.write_configs(iso / "models", lambda *a: None)
    training = json.loads((cfg / "defaults_training.json").read_text(encoding="utf-8"))["lora_training"]
    assert set(training["presets"]) == {"style", "character", "object", "environment"}
    assert training["projects_root"] is None
    assert training["new_project"]["model_id"] == "Qwen/Qwen-Image"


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


def test_windows_launcher_template():
    """install.ps1 fills install/launcher.cmd in from the release; both it and
    check_python.ps1 run under cp1252 Windows tools, and the app has to run on
    the last line so the launcher's exit code is the app's."""
    for name in ("launcher.cmd", "check_python.ps1"):
        data = (REPO / "install" / name).read_bytes()
        assert all(b < 128 for b in data), f"non-ASCII bytes in install/{name}"
    lines = (REPO / "install" / "launcher.cmd").read_text().strip().splitlines()
    assert lines[-1] == '"@DEST@\\.venv\\Scripts\\python.exe" -m @MODULE@.cli %*'
    assert "check_python.ps1" in lines[-2] and "exit /b 1" in lines[-2]
    assert "'install\\launcher.cmd'" in (REPO / "install" / "install.ps1").read_text()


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


def test_opened_projects_are_shared_with_dammit(iso):
    """Opening a project puts its render folder first in cuss.toml, so
    DAMMIT's Match lists renders made inside it: newest first, no repeats,
    at most 12 (fuk/ui/dammit_link.py)."""
    sys.path.insert(0, str(REPO / "fuk" / "ui"))
    try:
        from dammit_link import MAX_PROJECTS, publish_project_cache
    finally:
        sys.path.pop(0)

    a, b = iso / "a" / "cache", iso / "b" / "cache"
    publish_project_cache(a)
    publish_project_cache(b)
    publish_project_cache(a)
    assert config.get("apps.fuk.project_cache_dirs") == [str(a.resolve()), str(b.resolve())]
    for i in range(MAX_PROJECTS + 3):
        publish_project_cache(iso / f"p{i}" / "cache")
    assert len(config.get("apps.fuk.project_cache_dirs")) == MAX_PROJECTS


def test_update_reads_a_record_with_a_bom(tmp_path, monkeypatch):
    """install.ps1 up to 0.1.7 wrote .cuss-install.json with Windows
    PowerShell 5.1's `Set-Content -Encoding UTF8`, which starts it with a BOM;
    `fuk update` must still read those installs' records."""
    import argparse
    import json as _json

    from fuk.cli import update

    marker = tmp_path / ".cuss-install.json"
    marker.write_bytes(b"\xef\xbb\xbf" + _json.dumps({
        "app": "fuk", "version": "0.0.1", "install_root": str(tmp_path),
        "cuda_extra": "cu132", "installer_url": "https://example.invalid/install.sh",
    }).encode())
    monkeypatch.setattr(update, "MARKER", marker)
    calls = []
    monkeypatch.setattr(update.sys, "platform", "linux")
    monkeypatch.setattr(update.subprocess, "call", lambda cmd, env: calls.append(env) or 0)
    assert update.cmd_update(argparse.Namespace(target=None)) == 0
    assert calls and calls[0]["CUSS_INSTALL_ROOT"] == str(tmp_path)
    assert calls[0]["FUK_CUDA"] == "cu132"
