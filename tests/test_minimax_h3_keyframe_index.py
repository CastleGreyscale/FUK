"""MiniMax-H3 FL2VA with images on any frame (DiffSynth patch 0008), placed by the same
code as LTX-2's keyframes. No GPU, no weights. The model run itself is checked by hand.

The position tests call DiffSynth's own builder, so they fail if an upstream bump moves
the keyframe positions or the patch is missing from fuk/vendor."""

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

TEXT, LT, LH, LW, AT = 300, 37, 22, 40, 129      # 37 latents = 124 frames
ROWS = (LH // 2) * (LW // 2)
FRAMES = 124


def positions(indices):
    """(time of each keyframe, time of each latent of the clip)"""
    packed = h3.MiniMaxH3Unit_PackedSequenceBuilder()._build_packed_fl2va(
        SimpleNamespace(dit=None), TEXT, LT, LH, LW, AT, indices)
    t = packed["img_position_ids"][0][packed["img_pos"], 0]
    n = len(indices) * ROWS
    return t[:n:ROWS], t[n::ROWS]


def test_a_frame_number_lands_on_the_latent_that_holds_it():
    """Latents hold 1, 4, 4, 4, 4 frames and start over; each starts at its first frame."""
    starts = [0]
    for k in range(LT - 1):
        starts.append(starts[-1] + (1, 4, 4, 4, 4)[k % 5])
    keys, latents = positions(starts)
    assert torch.allclose(keys, latents)


def test_the_last_frame_by_number_is_the_last_frame():
    keys, _ = positions([0, FRAMES - 1, -1])
    assert keys[0] == TEXT
    assert torch.isclose(keys[1], keys[2])


def test_a_frame_past_the_end_is_refused():
    with pytest.raises(ValueError, match="past the last frame"):
        positions([FRAMES])


# --- the runner ------------------------------------------------------------

class Pipe:
    def __call__(self, **kwargs):
        self.kwargs = kwargs
        return [], None


@pytest.fixture
def run(tmp_path, monkeypatch):
    """Run generate() on a stand-in model: what the pipeline was called with, and the result.

    Each picture is a flat colour, so a mixed-up order shows."""
    shade = {"start": 10, "end": 20, "a": 30, "b": 40}
    paths = {}
    for name, v in shade.items():
        paths[name] = tmp_path / f"{name}.png"
        Image.new("RGB", (64, 32), (v, v, v)).save(paths[name])

    def go(**kwargs):
        pipe, loaded = Pipe(), []
        runner = MiniMaxH3PipelineRunner.__new__(MiniMaxH3PipelineRunner)
        for name, value in {
            "resolve_model_type": lambda task: task,
            "get_model_entry": lambda task: {"supports": ["keyframes"], "fps": 24},
            "get_family_defaults": lambda: {"constraints": {
                "spatial_multiple": 32, "frame_factor": 17, "frame_remainder": 5}},
            "get_pipeline": lambda *a, **k: loaded.append(1) or pipe,
            "log_generation_header": lambda *a, **k: None,
            "setup_latent_capture": lambda *a, **k: (None, None),
            "save_audio_sidecar": lambda *a, **k: None,
        }.items():
            monkeypatch.setattr(runner, name, value, raising=False)
        from diffsynth.utils.data import audio_video
        monkeypatch.setattr(audio_video, "write_video_audio", lambda **k: None)
        if "extra_frames" in kwargs:
            kwargs["extra_frames"] = [{"path": paths[n], "frame": f} for n, f in kwargs["extra_frames"]]
        go.loaded = loaded
        result = runner.generate(
            prompt="p", output_path=tmp_path / "out.mp4", task="h3", width=640, height=352,
            video_length=kwargs.pop("video_length", FRAMES), seed=1, steps=1,
            **{k: paths.get(v, v) if isinstance(v, str) else v for k, v in kwargs.items()})
        names = {v: k for k, v in shade.items()}
        got = [(names[img.getpixel((0, 0))[0]], i) for img, i in zip(
            pipe.kwargs.get("keyframes", []), pipe.kwargs.get("keyframe_indices", []))]
        return got, result["params"]["input_frame_indexes"]
    return go


def test_images_go_in_by_frame_in_the_order_they_play(run):
    got, placed = run(image_path="start", end_image_path="end", extra_frames=[("a", 90), ("b", 30)])
    assert got == [("start", 0), ("b", 30), ("a", 90), ("end", -1)]
    assert placed == [0, 30, 90, FRAMES - 1]


def test_the_end_image_can_sit_earlier(run):
    got, _ = run(image_path="start", end_image_path="end", end_image_frame=62)
    assert got == [("start", 0), ("end", 62)]


def test_keyframes_work_without_a_start_or_end_image(run):
    assert run(extra_frames=[("a", 40)])[0] == [("a", 40)]


def test_start_and_end_alone_are_what_they_were(run):
    assert run(image_path="start", end_image_path="end")[0] == [("start", 0), ("end", -1)]


def test_a_keyframe_past_the_end_goes_on_the_last_frame(run):
    assert run(image_path="start", extra_frames=[("a", 500)])[0] == [("start", 0), ("a", -1)]


def test_two_images_on_one_frame_is_refused_before_the_model_loads(run):
    with pytest.raises(ValueError, match="both on frame 123"):
        run(end_image_path="end", extra_frames=[("a", FRAMES - 1)])
    assert run.loaded == []


def test_missing_patch_is_an_error_that_names_it(run, monkeypatch):
    monkeypatch.setattr(h3.MiniMaxH3Unit_KeyframeEncoder, "supports_any_keyframe_index", False)
    run(image_path="start", end_image_path="end")           # needs no patch
    with pytest.raises(RuntimeError, match="0008"):
        run(image_path="start", extra_frames=[("a", 40)])
