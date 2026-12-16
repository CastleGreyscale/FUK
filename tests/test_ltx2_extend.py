"""LTX-2.5 shot extension: the frame layout, the retake region and the splice.
No GPU, no weights. The model run itself is checked by hand.

The region test builds the latent positions with DiffSynth's own code, the same
way LTX2AudioVideoUnit_VideoRetakeEmbedder does, so it catches a region that
would pull a context latent into the retake (or leave a new one out)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "fuk"))
sys.path.insert(0, str(REPO / "fuk" / "core"))

from core import ltx_extend as ext

CASES = [
    # source_frames, fps, extend_seconds, context_seconds
    (121, 24, 3.0, 3.0),
    (121, 24, 0.1, 3.0),
    (240, 25, 5.0, 2.0),
    (30, 30, 2.0, 3.0),     # context longer than the source
    (9, 24, 1.0, 3.0),      # the shortest source allowed
    (1000, 24, 20.0, 1.0),
]


@pytest.mark.parametrize("direction", ext.DIRECTIONS)
@pytest.mark.parametrize(("src", "fps", "secs", "ctx"), CASES)
def test_plan_lands_on_the_latent_grid(direction, src, fps, secs, ctx):
    plan = ext.plan_extension(src, fps, secs, direction, ctx)
    assert plan.total_frames % 8 == 1
    if direction == "after":
        assert plan.context_frames % 8 == 1 and plan.new_frames % 8 == 0
    else:
        assert plan.new_frames % 8 == 1 and plan.context_frames % 8 == 0
    assert plan.new_frames >= secs * fps - 1e-9      # never shorter than asked
    assert 0 < plan.context_frames <= src
    assert plan.output_frames == src + plan.new_frames


@pytest.mark.parametrize(("args", "match"), [
    ((121, 24, 0.0, "after"), "more than 0"),
    ((121, 24, 2.0, "sideways"), "direction"),
    ((8, 24, 2.0, "after"), "too short"),
    ((121, 0, 2.0, "after"), "frame rate"),
])
def test_plan_rejects_bad_requests(args, match):
    with pytest.raises(ValueError, match=match):
        ext.plan_extension(*args)


def _regenerated_frames(plan: ext.ExtendPlan) -> set:
    """Pixel frames the retake mask regenerates, computed as DiffSynth does."""
    common = pytest.importorskip("diffsynth.models.ltx2_common")
    vae = pytest.importorskip("diffsynth.models.ltx2_video_vae")
    shape = common.VideoLatentShape.from_pixel_shape(
        shape=common.VideoPixelShape(batch=1, frames=plan.total_frames, width=64, height=64,
                                     fps=plan.fps),
        latent_channels=128)
    coords = vae.VideoLatentPatchifier(patch_size=1).get_patch_grid_bounds(
        output_shape=shape, device="cpu")
    pos = common.get_pixel_coords(coords, common.VIDEO_SCALE_FACTORS, True).float()
    pos[:, 0, ...] = pos[:, 0, ...] / plan.fps
    t_start, t_end = pos[0, 0].unbind(dim=-1)
    start, end = plan.region
    hit = ((t_end >= start) & (t_start <= end)).view(shape.frames, -1)
    assert bool((hit.all(1) | ~hit.any(1)).all()), "mask must be per latent frame"
    frames = set()
    for j in torch.nonzero(hit[:, 0]).flatten().tolist():
        frames |= {0} if j == 0 else set(range(8 * j - 7, 8 * j + 1))
    return frames


@pytest.mark.parametrize("direction", ext.DIRECTIONS)
@pytest.mark.parametrize(("src", "fps", "secs", "ctx"), CASES)
def test_region_regenerates_exactly_the_new_frames(direction, src, fps, secs, ctx):
    plan = ext.plan_extension(src, fps, secs, direction, ctx)
    if direction == "after":
        expected = set(range(plan.context_frames, plan.total_frames))
    else:
        expected = set(range(plan.new_frames))
    assert _regenerated_frames(plan) == expected


@pytest.mark.parametrize("direction", ext.DIRECTIONS)
def test_canvas_and_splice(direction):
    src = [f"s{i}" for i in range(100)]
    plan = ext.plan_extension(len(src), 24, 2.0, direction, 1.0)
    ctx = src[plan.context_start:plan.context_start + plan.context_frames]
    canvas = ext.build_canvas(ctx, plan)
    assert len(canvas) == plan.total_frames
    if direction == "after":
        assert canvas[:plan.context_frames] == ctx
    else:
        assert canvas[plan.new_frames:] == ctx

    generated = [f"g{i}" for i in range(plan.total_frames)]
    out = ext.splice_frames(src, generated, plan)
    assert len(out) == plan.output_frames
    if direction == "after":
        assert out[:plan.context_start] == src[:plan.context_start]
        assert out[plan.context_start:] == generated
    else:
        assert out[:plan.total_frames] == generated
        assert out[plan.total_frames:] == src[plan.context_frames:]


@pytest.mark.parametrize("direction", ext.DIRECTIONS)
def test_audio_canvas_and_splice(direction):
    rate, fps = 48000, 24
    plan = ext.plan_extension(120, fps, 2.0, direction, 1.0)
    src_len = round(plan.source_frames / fps * rate)
    source = torch.arange(src_len, dtype=torch.float32).repeat(2, 1) / src_len  # a ramp

    canvas = ext.canvas_audio(source, plan, rate)
    total = round(plan.total_frames / fps * rate)
    ctx_len = round(plan.context_frames / fps * rate)
    assert canvas.shape == (2, total)
    if direction == "after":
        assert torch.equal(canvas[:, :ctx_len], source[:, -ctx_len:])
        assert not canvas[:, ctx_len:].any()
    else:
        assert torch.equal(canvas[:, -ctx_len:], source[:, :ctx_len])
        assert not canvas[:, :-ctx_len].any()
    assert ext.canvas_audio(None, plan, rate).shape == (2, total)

    generated = torch.full((1, 2, total), -1.0)                 # the vocoder's [B, C, S]
    out = ext.splice_audio(source, generated, plan, rate)
    assert out.shape == (2, round(plan.output_frames / fps * rate))
    fade = round(ext.CROSSFADE_SECONDS * rate)
    if direction == "after":
        head = src_len - ctx_len
        assert torch.equal(out[:, :head], source[:, :head])
        assert (out[:, head + fade:] == -1).all()
    else:
        assert (out[:, :total - fade] == -1).all()
        assert torch.equal(out[:, total:], source[:, ctx_len:])


def test_read_audio(tmp_path):
    av = pytest.importorskip("av")
    np = pytest.importorskip("numpy")
    path = tmp_path / "tone.wav"
    rate = 44100
    tone = (0.25 * np.sin(np.linspace(0, 2 * np.pi * 440, rate))).astype(np.float32)
    with av.open(str(path), "w") as out:
        stream = out.add_stream("pcm_f32le", rate=rate, layout="mono")
        frame = av.AudioFrame.from_ndarray(tone[None, :], format="flt", layout="mono")
        frame.sample_rate = rate
        for packet in stream.encode(frame):
            out.mux(packet)
        for packet in stream.encode(None):
            out.mux(packet)

    audio = ext.read_audio(path, 48000)
    assert audio.shape[0] == 2
    assert abs(audio.shape[1] - 48000) < 100                    # 1s, resampled
    assert 0.2 < float(audio.abs().max()) < 0.3
