"""Union Control is added to LTX jobs that have a control video and no IC-LoRA."""

import ast
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "fuk"))

from core import ltx_control as lc

LTX = ["input_images", "in_context_videos", "video_inpaint"]
REGISTRY = {lc.CONTROL_LORA: {"key": lc.CONTROL_LORA, "name": "IC_Union_Control",
                              "default_strength": 0.9}}


@pytest.mark.parametrize("entry,expected", [
    ({"key": "ltx2/IC_Clean_Plate"}, True),
    ({"key": "ltx2/ltx-2.5-22b-ic-lora-clean-plate-1.0"}, True),
    ({"name": "IC_Layout_To_Render"}, True),
    ("IC_Union_Control", True),
    ({"key": "ltx2/Cinemagraph"}, False),
    ({"key": "ltx2/ltx-2.5-22b-lora-cinemagraph-0.9"}, False),
    ({"key": "magic_topic"}, False),
    ({"key": ""}, False),                    # a row still set to "None"
    (None, False),
])
def test_is_in_context(entry, expected):
    assert lc.is_in_context(entry) is expected


@pytest.mark.parametrize("kwargs,expected", [
    ({}, True),
    ({"loras": [{"key": "ltx2/Cinemagraph"}, {"key": ""}]}, True),
    ({"loras": [{"key": "ltx2/IC_Day_To_Night"}]}, False),
    ({"loras": [{"key": lc.CONTROL_LORA, "multiplier": 0.6}]}, False),
    ({"loras": [{"key": lc.CONTROL_LORA, "bypass": True}]}, False),   # the off switch
    ({"lora": "IC_Deblur"}, False),
    ({"extend": True}, False),
    ({"inpaint": True}, False),
    ({"control_path": None}, False),
    ({"supports": ["vace_video"]}, False),   # Wan reads its control video itself
])
def test_needs_control_lora(kwargs, expected):
    args = {"supports": LTX, "control_path": "clip.mp4", **kwargs}
    assert lc.needs_control_lora(**args) is expected


def test_entry_uses_the_registry_strength_and_has_no_name():
    row = lc.control_lora_entry(REGISTRY)
    assert row == {"key": lc.CONTROL_LORA, "multiplier": 0.9, "auto": True}
    assert lc.control_lora_entry({lc.CONTROL_LORA: {}})["multiplier"] == 1.0
    assert lc.control_lora_entry({}) is None


def _server_function(registry):
    """_add_control_lora on its own: importing fuk_web_server starts the backend."""
    source = (ROOT / "fuk" / "ui" / "fuk_web_server.py").read_text(encoding="utf-8")
    fn = next(n for n in ast.parse(source).body
              if isinstance(n, ast.FunctionDef) and n.name == "_add_control_lora")

    def resolve(task):
        if task not in ("ltx2", "wan"):
            raise ValueError(task)
        return task

    warnings = []
    env = {"ltx_control": lc, "VideoGenerationRequest": object,
           "log": SimpleNamespace(info=lambda *a: None, warning=lambda *a: warnings.append(a)),
           "generation_backend": SimpleNamespace(
               models_config={"ltx2": {"supports": LTX}, "wan": {"supports": ["vace_video"]}},
               resolve_model_type=resolve, _lora_registry=registry)}
    exec(compile(ast.Module([fn], []), "fuk_web_server.py", "exec"), env)  # noqa: S102 - our own source
    return env["_add_control_lora"], warnings


def _request(**kw):
    return SimpleNamespace(**{"task": "ltx2", "control_path": "clip.mp4", "lora": None,
                              "loras": None, "extend": False, "inpaint": False, **kw})


def test_server_adds_the_lora_once_and_keeps_the_others():
    add, _ = _server_function(REGISTRY)
    style = {"key": "ltx2/Cinemagraph", "multiplier": 0.7}
    req = _request(loras=[style])
    add(req)
    add(req)     # the pod runs the same endpoint on the body it was sent
    assert req.loras == [style, lc.control_lora_entry(REGISTRY)]


@pytest.mark.parametrize("task", ["wan", "nonsense"])
def test_server_leaves_other_models_alone(task):
    add, _ = _server_function(REGISTRY)
    req = _request(task=task)
    add(req)
    assert req.loras is None


def test_server_warns_when_the_lora_is_missing():
    add, warnings = _server_function({})
    req = _request()
    add(req)
    assert req.loras is None and len(warnings) == 1


def test_added_before_the_job_is_recorded_or_sent_to_the_pod():
    source = (ROOT / "fuk" / "ui" / "fuk_web_server.py").read_text(encoding="utf-8")
    body = source[source.index("async def generate_video("):]
    assert body.index("_add_control_lora(request)") < body.index("request.dict()")
    assert body.index("_add_control_lora(request)") < body.index("request.model_dump(")


def test_shipped_config_has_the_lora_and_the_tab_mirrors_the_rule():
    config = json.loads((ROOT / "fuk/config_templates/defaults_loras.json").read_text(encoding="utf-8"))
    assert any(f"{m}/{e['name']}" == lc.CONTROL_LORA for e in config["loras"] for m in e["model"][:1])
    tab = (ROOT / "fuk/ui/src/tabs/VideoTab.jsx").read_text(encoding="utf-8")
    assert f"const CONTROL_LORA = '{lc.CONTROL_LORA}';" in tab
    assert "/" + lc._IN_CONTEXT.pattern.replace("/", "\\/") + "/i.test(" in tab


# ── two-stage ─────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("lora,loras,expected", [
    (None, [{"key": lc.CONTROL_LORA, "multiplier": 1.0, "auto": True}], True),
    (None, [{"key": "ltx2/Cinemagraph"}, {"key": lc.CONTROL_LORA}], True),
    (None, [{"key": "ltx2/ltx-2.3-22b-ic-lora-union-control-ref0.5"}], True),
    ("IC_Union_Control", None, True),
    (None, [{"key": lc.CONTROL_LORA, "bypass": True}], False),
    (None, [{"key": "ltx2/IC_Clean_Plate"}, {"key": ""}], False),
    (None, None, False),
])
def test_uses_union_control(lora, loras, expected):
    assert lc.uses_union_control(lora, loras) is expected


UNION = [{"key": lc.CONTROL_LORA, "multiplier": 1.0}]


@pytest.mark.parametrize("kwargs,two_stage", [
    ({"loras": UNION}, True),
    ({"loras": UNION, "use_two_stage_pipeline": False}, False),   # the off switch
    ({"loras": UNION, "control_path": None}, False),
    ({"loras": UNION, "extend": True}, False),
    ({"loras": [{"key": "ltx2/IC_Clean_Plate"}]}, False),
    ({"loras": None}, False),
])
def test_runner_picks_two_stage_for_union_control(kwargs, two_stage, monkeypatch, tmp_path):
    """Two-stage snaps the size to /64 rather than /32: stop there and look."""
    sys.path.insert(0, str(ROOT / "fuk" / "core"))
    import ltx2_pipeline

    class Snapped(Exception):
        pass

    def snap(_w, _h, _n, _entry, spatial):
        raise Snapped(spatial)

    clip = tmp_path / "clip.mp4"
    clip.touch()
    monkeypatch.setattr(ltx2_pipeline.ltx_extend, "source_fps", lambda _p: 24)
    runner = ltx2_pipeline.LTX2PipelineRunner(SimpleNamespace())
    monkeypatch.setattr(runner, "resolve_model_type", lambda t: t)
    monkeypatch.setattr(runner, "get_model_entry", lambda _t: {"supports": LTX})
    monkeypatch.setattr(runner, "get_family_defaults", dict)
    monkeypatch.setattr(runner, "get_constraints", lambda _e=None: {})
    monkeypatch.setattr(runner, "snap_to_grid", snap)
    with pytest.raises(Snapped) as stop:
        runner.generate(**{"prompt": "x", "output_path": tmp_path / "o.mp4",
                           "control_path": str(clip), **kwargs})
    assert stop.value.args[0] == (64 if two_stage else 32)


def test_tab_mirrors_the_two_stage_rule():
    tab = (ROOT / "fuk/ui/src/tabs/VideoTab.jsx").read_text(encoding="utf-8")
    assert f"const UNION_CONTROL = /{lc._UNION_CONTROL.pattern}/i;" in tab
