"""SDR -> HDR still input: the host-side still -> clip step. No GPU, no weights.

The model run itself is checked by hand (see the _STILL_HOLD_FRAMES note in
ltx_hdr_backend); this covers what the host does before handing off: EXIF
orientation, alpha, odd sizes, and the frame count the runner relies on."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "fuk"))

from core import ltx_hdr_backend as hdr

from fuk import paths as fuk_paths


def _have_ffmpeg() -> bool:
    try:
        return all(shutil.which(tool()) for tool in (fuk_paths.ffmpeg, fuk_paths.ffprobe))
    except Exception:
        return False


# CI runners have no ffmpeg; the check needs the real tools to read the clip back.
needs_ffmpeg = pytest.mark.skipif(not _have_ffmpeg(), reason="needs ffmpeg and ffprobe")


def _probe(clip: Path):
    out = subprocess.run(
        [fuk_paths.ffprobe(), "-v", "error", "-select_streams", "v:0", "-count_frames",
         "-show_entries", "stream=width,height,nb_read_frames,pix_fmt", "-of", "csv=p=0",
         str(clip)],
        check=True, capture_output=True, text=True)
    width, height, pix_fmt, frames = out.stdout.strip().split(",")
    return int(width), int(height), pix_fmt, int(frames)


def _first_frame(clip: Path, width: int, height: int) -> np.ndarray:
    raw = subprocess.run(
        [fuk_paths.ffmpeg(), "-v", "error", "-i", str(clip), "-frames:v", "1",
         "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        check=True, capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(height, width, 3)


@needs_ffmpeg
@pytest.mark.parametrize("frames", [1, 9])
def test_odd_rgba_still_is_lossless(tmp_path, frames):
    rng = np.random.default_rng(0)
    rgb = rng.integers(0, 256, (37, 51, 3), dtype=np.uint8)
    alpha = np.full((37, 51, 1), 90, np.uint8)
    src = tmp_path / "odd.png"
    Image.fromarray(np.concatenate([rgb, alpha], -1)).save(src)

    clip, width, height = hdr._still_to_clip(src, frames, tmp_path, lambda _: None)

    assert (width, height) == (51, 37)
    assert _probe(clip) == (51, 37, "bgr0", frames)
    # Alpha dropped, not composited: the colour channels come through untouched.
    assert np.array_equal(_first_frame(clip, width, height), rgb)


def test_exif_orientation_is_applied(tmp_path):
    img = Image.new("RGB", (40, 20), (255, 0, 0))
    exif = img.getexif()
    exif[0x0112] = 6                      # rotate 90° CW to display
    src = tmp_path / "rotated.jpg"
    img.save(src, exif=exif)

    _, width, height = hdr._still_to_clip(src, 1, tmp_path, lambda _: None)

    assert (width, height) == (20, 40)


def test_float_sources_are_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(hdr, "availability", lambda: {"available": True})
    src = tmp_path / "plate.exr"
    src.write_bytes(b"not really an exr")
    with pytest.raises(ValueError, match="already a float/HDR format"):
        hdr.convert_to_hdr(src, tmp_path / "hdr.mp4")
