"""MiniMax-H3 Ref2VA with a first and last frame next to its references (DiffSynth
patch 0007). No GPU, no weights. The model run itself is checked by hand.

The sequence tests call DiffSynth's own builder, so they fail if an upstream bump
moves the keyframe positions or the patch is missing from fuk/vendor."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "fuk"))
sys.path.insert(0, str(REPO / "fuk" / "core"))
# Ahead of the venv's editable install, which can point at another checkout.
sys.path.insert(0, str(REPO / "fuk" / "vendor" / "DiffSynth-Studio"))

h3 = pytest.importorskip("diffsynth.pipelines.minimax_h3_audio_video")

from minimax_h3_pipeline import MiniMaxH3PipelineRunner

TEXT, LT, LH, LW, AT = 300, 37, 22, 40, 129
ROWS = (LH // 2) * (LW // 2)


def image(pin=None, lh=LH, lw=LW):
    return {"kind": "image", "latent_t": 1, "latent_h": lh, "latent_w": lw, "ref_audio_t": 0, "pin": pin}


def clip(audio=0):
    return {"kind": "video_audio" if audio else "video", "latent_t": LT, "latent_h": LH,
            "latent_w": LW, "ref_audio_t": audio}


def build(blocks):
    packed = h3.MiniMaxH3Unit_PackedSequenceBuilder()._build_packed_ref2va(TEXT, LT, LH, LW, AT, blocks)
    return packed, packed["img_position_ids"][0]


def target(packed):
    return packed["img_pos"][-LT * ROWS:]


@pytest.mark.parametrize("others", [[], [clip()], [clip(audio=129)], [image(lh=64, lw=64), clip()]])
def test_pinned_frames_sit_where_fl2va_puts_its_keyframes(others):
    packed, g = build([image(0), image(-1), *others])
    origin = g[target(packed)[0], 0]
    first, last = g[TEXT:TEXT + ROWS], g[TEXT + ROWS:TEXT + 2 * ROWS]

    fl2va = h3.MiniMaxH3Unit_PackedSequenceBuilder()._build_packed_fl2va(
        SimpleNamespace(dit=None), TEXT, LT, LH, LW, AT, [0, -1])["img_position_ids"][0]
    for got, want in ((first, fl2va[TEXT:TEXT + ROWS]), (last, fl2va[TEXT + ROWS:TEXT + 2 * ROWS])):
        assert torch.allclose(got[:, 0] - origin, want[:, 0] - TEXT)
        assert torch.equal(got[:, 1:], want[:, 1:])


@pytest.mark.parametrize("others", [[], [clip()], [clip(audio=129)], [image(lh=64, lw=64), clip()]])
def test_pinned_frames_do_not_shift_anything_else(others):
    """They take no time slot: the rest of the sequence is what it is without them."""
    with_pins, g = build([image(0), image(-1), *others])
    without, g0 = build(others)
    used, used0 = int(with_pins["cu_seqlens"][1]), int(without["cu_seqlens"][1])
    assert used == used0 + 2 * ROWS
    assert torch.equal(g[TEXT + 2 * ROWS:used], g0[TEXT:used0])


def test_an_ordinary_image_reference_still_takes_a_slot():
    _, g = build([image(), clip()])
    assert g[TEXT, 0] == TEXT
    assert g[TEXT + ROWS, 0] == TEXT + 1


def test_pin_is_refused_where_it_means_nothing():
    unit = h3.MiniMaxH3Unit_ReferenceEncoder()
    for ref in ({"type": "image", "image": None, "pin": 5}, {"type": "video", "video": [], "pin": 0}):
        with pytest.raises(ValueError, match="pin"):
            unit._build_block(None, ref, 124, 2048, 768, 1, target_size=(640, 352))


# --- the runner ------------------------------------------------------------

class Pipe:
    audio_vae = SimpleNamespace(sample_rate=32000)

    def __call__(self, **kwargs):
        self.kwargs = kwargs
        return [], None


@pytest.fixture
def run(tmp_path, monkeypatch):
    """Run generate() on a stand-in model and return what the pipeline was called with."""
    paths = {}
    for name, size in (("start", (1672, 941)), ("end", (1672, 941)), ("subject", (500, 800))):
        paths[name] = tmp_path / f"{name}.png"
        Image.new("RGB", size).save(paths[name])

    def go(supports, **kwargs):
        pipe = Pipe()
        runner = MiniMaxH3PipelineRunner.__new__(MiniMaxH3PipelineRunner)
        entry = {"supports": supports, "fps": 24}
        for name, value in {
            "resolve_model_type": lambda task: task,
            "get_model_entry": lambda task: entry,
            "get_family_defaults": lambda: {"constraints": {
                "spatial_multiple": 32, "frame_factor": 17, "frame_remainder": 5}},
            "get_pipeline": lambda *a, **k: pipe,
            "log_generation_header": lambda *a, **k: None,
            "setup_latent_capture": lambda *a, **k: (None, None),
            "save_audio_sidecar": lambda *a, **k: None,
        }.items():
            monkeypatch.setattr(runner, name, value, raising=False)
        from diffsynth.utils.data import audio_video
        monkeypatch.setattr(audio_video, "write_video_audio", lambda **k: None)
        monkeypatch.setattr(audio_video, "read_video_audio",
                            lambda *a, **k: ([Image.new("RGB", (k["width"], k["height"]))], None, 32000))
        runner.generate(prompt="p", output_path=tmp_path / "out.mp4", task="h3",
                        width=640, height=352, video_length=124, seed=1, steps=1,
                        **{k: paths.get(v, v) for k, v in kwargs.items()})
        return pipe.kwargs
    return go


def test_ref2va_gets_the_frames_first_then_the_references(run):
    got = run(["references"], image_path="start", end_image_path="end",
              reference_image="subject", control_path="clip.mp4")
    refs = got["references"]
    assert [(r["type"], r.get("pin")) for r in refs] == [
        ("image", 0), ("image", -1), ("image", None), ("video", None)]
    assert refs[0]["image"].size == (640, 352)
    assert refs[2]["image"].size == (500, 800)        # the subject keeps its own shape
    assert got["ref_video_short_edge"] == 352
    assert "keyframes" not in got
    assert MiniMaxH3PipelineRunner._prompt_labels(refs) == [
        "<Picture 1> = first frame", "<Picture 2> = last frame",
        "<Picture 3> = reference image", "<Video 1> = reference video"]


@pytest.mark.parametrize(("slot", "pin"), [("image_path", 0), ("end_image_path", -1)])
def test_ref2va_takes_either_frame_alone(run, slot, pin):
    refs = run(["references"], **{slot: "start"})["references"]
    assert [r["pin"] for r in refs] == [pin]


def test_ref2va_without_frames_is_unchanged(run):
    got = run(["references"], reference_image="subject", control_path="clip.mp4")
    assert [(r["type"], "pin" in r) for r in got["references"]] == [("image", False), ("video", False)]
    assert "ref_video_short_edge" not in got


def test_fl2va_still_uses_keyframes(run):
    got = run(["keyframes"], image_path="start", end_image_path="end", reference_image="subject")
    assert got["keyframe_indices"] == [0, -1]
    assert "references" not in got


def test_missing_patch_is_an_error_not_a_silent_no_op(run, monkeypatch):
    monkeypatch.setattr(h3.MiniMaxH3Unit_ReferenceEncoder, "supports_pinned_images", False)
    with pytest.raises(RuntimeError, match="0007"):
        run(["references"], image_path="start")
