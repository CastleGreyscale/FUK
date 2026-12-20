"""Video inpainting: the plan, the composite, the I/O round trip and what each
runner hands its pipeline. No GPU, no weights — the pipelines are stubs that
paint the hole a flat colour. The model run itself is checked by hand."""

from __future__ import annotations

import shutil
import subprocess
import sys
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "fuk"))
sys.path.insert(0, str(REPO / "fuk" / "core"))

from core import video_inpaint as vi

needs_ffmpeg = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg/ffprobe not on PATH")

LTX_LIMITS = vi.ModelLimits(grid=64, frame_factor=8, frame_remainder=1,
                            max_pixels=1792 * 1024, min_pixels=1024 * 576,
                            token_budget=1792 * 1024 * 121, min_window=17,
                            max_window=241, overlap=9)


# ----------------------------------------------------------------------------
# Planning
# ----------------------------------------------------------------------------

@pytest.mark.parametrize("total", [1, 9, 40, 49, 50, 143, 1000])
@pytest.mark.parametrize(("window", "overlap", "factor"), [(49, 9, 8), (81, 5, 4), (17, 0, 8)])
def test_windows_cover_every_frame_on_the_lattice(total, window, overlap, factor):
    wins = vi.plan_windows(total, window, overlap, factor, 1, min_length=17)
    for w in wins:
        assert w.length % factor == 1 % factor
        assert 0 < w.real <= w.length
    assert wins[0].start == 0 and wins[0].carry == 0
    for a, b in pairwise(wins):
        assert b.start == a.start + a.length - b.carry   # overlap is exact
        assert b.carry == overlap
    last = wins[-1]
    assert last.start + last.real == total               # nothing lost, nothing extra
    if total <= window:
        assert len(wins) == 1 and wins[0].length >= 17


def test_crop_box_keeps_context_and_caps_the_aspect():
    # A subtitle band: 720x80 at the bottom of a 1080p frame.
    box = vi.crop_box((600, 900, 1320, 980), 1920, 1080, context=128)
    x0, y0, x1, y1 = box
    assert x0 <= 600 - 128 and x1 >= 1320 + 128
    assert (x1 - x0) / (y1 - y0) <= vi.MAX_CROP_ASPECT + 0.01
    assert 0 <= x0 and 0 <= y0 and x1 <= 1920 and y1 <= 1080  # slid inside, not cut
    assert y0 <= 900 - 128 or y1 == 1080


def test_crop_box_never_exceeds_the_frame():
    assert vi.crop_box((0, 0, 1920, 1080), 1920, 1080, context=500) == (0, 0, 1920, 1080)


@pytest.mark.parametrize(("w", "h"), [(1920, 640), (1920, 1080), (400, 200), (3840, 2160)])
def test_generation_size_respects_grid_and_budget(w, h):
    gw, gh = vi.generation_size(w, h, 64, 1792 * 1024, 1024 * 576)
    assert gw % 64 == 0 and gh % 64 == 0
    assert gw * gh <= 1792 * 1024
    assert abs(gw / gh - w / h) / (w / h) < 0.12          # aspect kept, near enough
    if w * h < 1024 * 576:
        assert gw * gh >= 0.8 * 1024 * 576                # small crops scaled up


def test_rect_to_pixels_orders_and_clamps():
    assert vi.rect_to_pixels([0.9, 0.95, 0.1, 0.75], 1920, 1080) == (192, 810, 1728, 1026)
    assert vi.rect_to_pixels([-1, -1, 2, 2], 100, 50) == (0, 0, 100, 50)
    with pytest.raises(ValueError, match="empty"):
        vi.rect_to_pixels([0.5, 0.5, 0.5, 0.6], 100, 100)


def test_settings_from_request():
    s = vi.settings_from({"rect": [0, 0.8, 1, 1], "dilate": None, "seconds": 0,
                          "codec": "PRORES", "crop": False})
    assert s.rect == (0.0, 0.8, 1.0, 1.0) and s.dilate == vi.DEFAULT_DILATE
    assert s.seconds is None and s.codec == "prores" and s.crop is False
    with pytest.raises(ValueError, match="codec"):
        vi.settings_from({"codec": "gif"})
    assert s.upscale is True
    assert vi.settings_from({"upscale": False}).upscale is False


@needs_ffmpeg
def test_upscale_fills_the_model_budget(tmp_path):
    src = _make_clip(tmp_path / "src.mp4", seconds=1, audio=False)
    rect = _band_rect()
    full, _ = vi.make_plan(src, vi.Settings(rect=rect), LTX_LIMITS)
    native, _ = vi.make_plan(src, vi.Settings(rect=rect, upscale=False), LTX_LIMITS)
    whole, _ = vi.make_plan(src, vi.Settings(rect=rect, crop=False), LTX_LIMITS)
    def area(p):
        return p.size[0] * p.size[1]

    # Same crop either way; with upscale it runs near the budget, without it
    # at no more than the budget's floor.
    assert full.box == native.box
    assert 0.9 * LTX_LIMITS.max_pixels < area(full) <= LTX_LIMITS.max_pixels
    assert area(native) < 1.2 * LTX_LIMITS.min_pixels
    # Upscale has no say over an uncropped frame.
    assert area(whole) <= LTX_LIMITS.max_pixels


# ----------------------------------------------------------------------------
# Compositing
# ----------------------------------------------------------------------------

def test_composite_leaves_everything_outside_the_blend_untouched():
    rng = np.random.default_rng(0)
    src = rng.integers(0, 255, (360, 640, 3), dtype=np.uint8)
    mask = np.zeros((360, 640), np.uint8)
    mask[280:320, 160:480] = 255
    box = (100, 200, 540, 360)
    gen = np.full((160, 440, 3), (255, 0, 0), np.uint8)
    out = vi.composite(src, gen, mask, box, blend_px=16)
    # Beyond the mask plus ~1.5 x blend (and anywhere outside the crop) the
    # source is exact.
    far = np.ones((360, 640), bool)
    far[280 - 26:320 + 26, 160 - 26:480 + 26] = False
    assert np.array_equal(out[far], src[far])
    # Inside the mask it is the generated colour.
    inner = out[290:310, 200:440].reshape(-1, 3).mean(axis=0)
    assert inner[0] > 240 and inner[1] < 20 and inner[2] < 20


def test_composite_with_an_empty_mask_is_the_source():
    src = np.zeros((64, 64, 3), np.uint8)
    out = vi.composite(src, np.full((64, 64, 3), 255, np.uint8),
                       np.zeros((64, 64), np.uint8), (0, 0, 64, 64), 8)
    assert out is src


def test_fill_hole_paints_only_the_hole():
    frame = Image.new("RGB", (8, 4), (10, 20, 30))
    mask = np.zeros((4, 8), np.uint8)
    mask[1:3, 2:5] = 255
    arr = np.asarray(vi.fill_hole(frame, mask, vi.LTX_GREEN))
    assert (arr[mask > 0] == vi.LTX_GREEN).all()
    assert (arr[mask == 0] == (10, 20, 30)).all()


# ----------------------------------------------------------------------------
# End to end with a stand-in model
# ----------------------------------------------------------------------------

BAND = (600, 900, 1320, 980)  # x0, y0, x1, y1 of the fake subtitle


def _make_clip(path: Path, seconds: float = 3, rate: str = "24000/1001",
               audio: bool = True) -> Path:
    x0, y0, x1, y1 = BAND
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "lavfi",
           "-i", f"testsrc2=size=1920x1080:rate={rate}:duration={seconds}"]
    if audio:
        cmd += ["-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}"]
    box = f"drawbox=x={x0}:y={y0}:w={x1 - x0}:h={y1 - y0}:color=white:t=fill,format=yuv420p"
    cmd += ["-vf", box, "-c:v", "libx264", "-crf", "16", "-colorspace", "bt709", "-color_primaries", "bt709",
            "-color_trc", "bt709", "-color_range", "tv"]
    if audio:
        cmd += ["-c:a", "aac", "-shortest"]
    subprocess.run(cmd + [str(path)], check=True)
    return path


def _band_rect():
    x0, y0, x1, y1 = BAND
    return (x0 / 1920, y0 / 1080, x1 / 1920, y1 / 1080)


def _red_model(calls):
    def fake(w: vi.ModelWindow):
        calls.append(w)
        out = []
        for f, m in zip(w.frames, w.masks):
            a = np.asarray(f).copy()
            a[m > 0] = (255, 0, 0)
            out.append(Image.fromarray(a))
        return out
    return fake


@needs_ffmpeg
def test_run_end_to_end(tmp_path):
    src = _make_clip(tmp_path / "src.mp4")
    out = tmp_path / "out.mp4"
    settings = vi.Settings(rect=_band_rect(), window_frames=25, overlap=9, codec="prores")
    plan, masks = vi.make_plan(src, settings, LTX_LIMITS)
    assert len(plan.windows) > 1
    calls = []
    stats = vi.run(src, out, settings, plan, masks, _red_model(calls), log=lambda m: None)

    info_in, info_out = vi.probe(src), vi.probe(out)
    assert info_out.frames == info_in.frames == stats["frames"]
    assert (info_out.width, info_out.height, info_out.fps_text) == (1920, 1080, "24000/1001")
    assert info_out.audio_codec == "aac" and info_out.matrix == "bt709"
    mov = vi.probe(vi.prores_path(out))
    assert mov.frames == info_in.frames and mov.audio_codec is not None

    # Each window after the first got the previous output as unmasked context.
    for w in calls[1:]:
        assert w.carry == 9
        assert not any(m.any() for m in w.masks[:w.carry])
        assert np.asarray(w.frames[0])[..., 0].max() == 255  # carried red patch

    a, b = vi.FrameReader(src, info_in), vi.FrameReader(out, info_out)
    far = np.ones((1080, 1920), bool)
    far[840:1040, 540:1380] = False
    try:
        while (fa := a.read()) is not None and (fb := b.read()) is not None:
            # Outside the mask: the source, give or take the re-encode (no colour shift).
            assert np.abs(fa[far].astype(int) - fb[far].astype(int)).mean() < 2.0
            inside = fb[910:970, 640:1280].reshape(-1, 3).mean(axis=0)
            assert inside[0] > 230 and inside[1] < 30
    finally:
        a.close()
        b.close()


@needs_ffmpeg
def test_run_a_range_without_audio(tmp_path):
    src = _make_clip(tmp_path / "src.mp4", seconds=4, rate="25", audio=False)
    out = tmp_path / "out.mp4"
    settings = vi.Settings(rect=_band_rect(), start_seconds=1.0, seconds=1.0)
    plan, masks = vi.make_plan(src, settings, LTX_LIMITS)
    assert (plan.start, plan.count) == (25, 25)
    vi.run(src, out, settings, plan, masks, _red_model([]), log=lambda m: None)
    info = vi.probe(out)
    assert info.frames == 25 and info.audio_codec is None


@needs_ffmpeg
def test_mask_video_and_skipped_windows(tmp_path):
    src = _make_clip(tmp_path / "src.mp4", seconds=4, rate="24", audio=False)
    # Mask only the second half of the clip.
    mask = tmp_path / "mask.mp4"
    x0, y0, x1, y1 = BAND
    late_box = (f"drawbox=x={x0}:y={y0}:w={x1 - x0}:h={y1 - y0}:color=white:t=fill:"
                f"enable='gte(t,2)',format=yuv420p")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi",
                    "-i", "color=black:size=1920x1080:rate=24:duration=4",
                    "-vf", late_box, "-c:v", "libx264", "-qp", "0", str(mask)], check=True)
    settings = vi.Settings(mask_path=mask, window_frames=25, overlap=5)
    plan, masks = vi.make_plan(src, settings, LTX_LIMITS)
    calls = []
    stats = vi.run(src, tmp_path / "out.mp4", settings, plan, masks, _red_model(calls),
                   log=lambda m: None)
    assert stats["skipped"] >= 1 and stats["generated"] >= 1
    assert stats["skipped"] + stats["generated"] == len(plan.windows)


@needs_ffmpeg
def test_short_mask_video_is_an_error(tmp_path):
    src = _make_clip(tmp_path / "src.mp4", seconds=3, rate="24", audio=False)
    mask = tmp_path / "mask.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi",
                    "-i", "color=white:size=320x180:rate=24:duration=1",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", str(mask)], check=True)
    settings = vi.Settings(mask_path=mask)
    with pytest.raises(ValueError, match="mask video ends"):
        vi.make_plan(src, settings, LTX_LIMITS)


def test_mask_image_and_empty_mask(tmp_path):
    info = vi.SourceInfo(width=64, height=32, fps=24.0, fps_text="24/1", frames=10,
                         pix_fmt="yuv420p", audio_codec=None, matrix="bt709", range="tv")
    png = tmp_path / "m.png"
    img = Image.new("L", (128, 64), 0)
    img.paste(255, (32, 16, 64, 48))
    img.save(png)
    src = vi.MaskSource(info, path=png, dilate_px=0)
    assert vi.mask_bbox(next(src.frames(0, 1))) == (16, 8, 32, 24)
    with pytest.raises(ValueError, match="needs a mask"):
        vi.MaskSource(info)


# ----------------------------------------------------------------------------
# What the runners hand their pipelines
# ----------------------------------------------------------------------------

class _Backend:
    def __init__(self, lora_path):
        self.defaults_config = {}
        self.models_config = {}
        self.lora_path = lora_path
        self.invalidated = 0

    def _resolve_lora_specs(self, lora, mult, loras):
        return [(self.lora_path, 1.0) for l in (loras or []) if l.get("name") == "IC_In_Outpainting"]

    def _resolve_lora_path(self, name):
        return self.lora_path if name == "IC_In_Outpainting" else None

    def invalidate_lora_stack(self, pipe, key, reason=""):
        self.invalidated += 1

    @staticmethod
    def pipeline_cache_key(*args, **kwargs):
        return "stub"


class _LtxPipe:
    def __init__(self):
        self.calls = []

    @staticmethod
    def check_resize_height_width(h, w, verbose=0):
        return (h + 31) // 32 * 32, (w + 31) // 32 * 32

    def __call__(self, **kw):
        self.calls.append(kw)
        frames = []
        for ref in kw["in_context_videos"][0]:
            # Recolour before resizing: resampling a keyed edge can land a
            # few pixels back on the exact key colour.
            a = np.asarray(ref).copy()
            green = (a == vi.LTX_GREEN).all(axis=-1)
            a[green] = (255, 0, 0)
            frames.append(Image.fromarray(a).resize((kw["width"], kw["height"])))
        return frames, None


@needs_ffmpeg
def test_ltx_runner_window_calls(tmp_path, monkeypatch):
    import ltx2_pipeline

    src = _make_clip(tmp_path / "src.mp4", seconds=3, rate="24")
    backend = _Backend(str(tmp_path / "ltx-2.3-22b-ic-lora-in-outpainting-0.9.safetensors"))
    runner = ltx2_pipeline.LTX2PipelineRunner(backend)
    pipe = _LtxPipe()
    applied = []
    monkeypatch.setattr(runner, "get_pipeline", lambda *a, **k: pipe)
    monkeypatch.setattr(runner, "apply_loras", lambda p, key, lora, m, loras: applied.append(loras))
    monkeypatch.setattr(runner, "_preload_stage2_lora_to_cpu", lambda p: None)
    monkeypatch.setattr(runner, "_reference_downscale_factor", lambda *a: 1)
    monkeypatch.setattr(runner, "log_generation_header", lambda *a, **k: None)
    monkeypatch.setattr(runner, "get_constraints",
                        lambda e=None: {"frame_factor": 8, "frame_remainder": 1})
    import time as _t
    result = runner._generate_inpaint(
        spec={"rect": list(_band_rect()), "window_frames": 41, "overlap": 9},
        source=src, prompt="", output_path=tmp_path / "out.mp4", model_type="ltx2",
        entry={}, supports={"negative_prompt"}, pipe_defaults={}, seed=1, num_steps=8,
        cfg=1.0, negative_prompt="", two_stage=True, distilled=False, lora=None,
        lora_multiplier=1.0, loras=None, progress_callback=None, vram_preset=None,
        start_time=_t.time())

    assert len(pipe.calls) == result["params"]["inpaint"]["generated"] >= 2
    first, second = pipe.calls[0], pipe.calls[1]
    for kw in pipe.calls:
        assert kw["width"] % 64 == 0 and kw["height"] % 64 == 0
        assert kw["num_frames"] % 8 == 1
        assert kw["use_two_stage_pipeline"] and kw["clear_lora_before_state_two"]
        assert "text" in kw["negative_prompt"]            # inpaint default negative
        ref = kw["in_context_videos"][0]
        assert len(ref) == kw["num_frames"]
        assert ref[0].size == (kw["width"] // 2, kw["height"] // 2)   # stage-1 size
    # The LoRA is added for every window and the stage-2 residue cleared after each.
    assert all(any(l["name"] == "IC_In_Outpainting" for l in ls) for ls in applied)
    assert backend.invalidated == len(pipe.calls)
    # First window: no pinned frame, green hole. Later windows: frame 0 pinned,
    # carried frames free of green.
    assert "input_images" not in first
    assert any((np.asarray(r) == vi.LTX_GREEN).all(axis=-1).any() for r in first["in_context_videos"][0])
    assert second["input_images_indexes"] == [0]
    # (The stub echoes the reference, so a few soft edge pixels of the
    # previous hole can land back on the key colour; a filled hole is
    # thousands of them.)
    def keyed(r):
        return int((np.asarray(r) == vi.LTX_GREEN).all(axis=-1).sum())
    hole = max(keyed(r) for r in first["in_context_videos"][0])
    for r in second["in_context_videos"][0][:9]:
        assert keyed(r) < hole * 0.01
    assert result["has_audio"] and vi.probe(tmp_path / "out.mp4").frames == vi.probe(src).frames


class _WanPipe:
    def __init__(self):
        self.calls = []

    def __call__(self, **kw):
        self.calls.append(kw)
        out = []
        for v, m in zip(kw["vace_video"], kw["vace_video_mask"]):
            a = np.asarray(v).copy()
            a[np.asarray(m)[..., 0] > 0] = (255, 0, 0)
            out.append(Image.fromarray(a))
        return out


@needs_ffmpeg
def test_vace_runner_greys_the_hole(tmp_path, monkeypatch):
    import wan_pipeline

    src = _make_clip(tmp_path / "src.mp4", seconds=2, rate="24")
    runner = wan_pipeline.WanPipelineRunner(_Backend(None))
    pipe = _WanPipe()
    monkeypatch.setattr(runner, "get_pipeline", lambda *a, **k: pipe)
    monkeypatch.setattr(runner, "apply_loras", lambda *a, **k: None)
    monkeypatch.setattr(runner, "log_generation_header", lambda *a, **k: None)
    monkeypatch.setattr(runner, "get_constraints", lambda e=None: {})
    import time as _t
    runner._generate_inpaint(
        spec={"rect": list(_band_rect())}, source=src, prompt="", output_path=tmp_path / "o.mp4",
        model_type="wan_vace_a14b", entry={}, supports={"tiled", "negative_prompt"},
        pipe_defaults={}, seed=1, num_steps=4, cfg=5.0, negative_prompt="", sigma_shift=5.0,
        switch_dit_boundary=0.875, tea_cache_thresh=None, tea_cache_model_id=None, lora=None,
        lora_multiplier=1.0, loras=None, progress_callback=None, vram_preset=None,
        start_time=_t.time())
    kw = pipe.calls[0]
    assert kw["width"] % 16 == 0 and kw["height"] % 16 == 0 and kw["num_frames"] % 4 == 1
    assert kw["width"] * kw["height"] <= 1280 * 720
    video, mask = np.asarray(kw["vace_video"][0]), np.asarray(kw["vace_video_mask"][0])[..., 0]
    assert mask.any() and (video[mask > 0] == vi.VACE_GREY).all()   # no subtitle in reactive
    assert kw["tiled"] is True
    assert vi.probe(tmp_path / "o.mp4").frames == vi.probe(src).frames
