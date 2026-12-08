"""A still that went through SDR -> HDR exports its float EXR as beauty, not the
8-bit preview. No GPU, no weights.

Before this, only the sequence export knew about the HDR pass's output, and it
only looked for a hdr_<space>_exr/ folder. A still leaves a single
hdr_<space>.exr, so a still export took hdr_preview.png (capped at 1.0)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

OpenEXR = pytest.importorskip("OpenEXR")
Imath = pytest.importorskip("Imath")

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "fuk"))

# The server's import shape (core.X), not the bare one: see the module
# identity note in fuk/core.
from core.exr_exporter import EXRExporter, EXRBeautySequence, find_hdr_beauty  # noqa: E402

FLOAT = Imath.PixelType(Imath.PixelType.FLOAT)
HALF = Imath.PixelType(Imath.PixelType.HALF)


def _write_hdr_still(path: Path, rgb: np.ndarray, colorspace: str = "ACEScg"):
    """What the SDR -> HDR still path writes: half RGB with a colorSpace attribute."""
    h, w = rgb.shape[:2]
    header = OpenEXR.Header(w, h)
    header["channels"] = {c: Imath.Channel(HALF) for c in "RGB"}
    header["colorSpace"] = colorspace.encode()
    out = OpenEXR.OutputFile(str(path), header)
    out.writePixels({c: rgb[..., i].astype(np.float16).tobytes() for i, c in enumerate("RGB")})
    out.close()


def _read(path: Path, name: str) -> np.ndarray:
    f = OpenEXR.InputFile(str(path))
    dw = f.header()["dataWindow"]
    w, h = dw.max.x - dw.min.x + 1, dw.max.y - dw.min.y + 1
    return np.frombuffer(f.channel(name, FLOAT), np.float32).reshape(h, w)


def _hdr_frame(h=12, w=20):
    rng = np.random.default_rng(0)
    rgb = rng.uniform(0.0, 0.8, (h, w, 3)).astype(np.float32)
    rgb[2:5, 3:7] = 7.5  # a practical, well above white
    return rgb


def test_find_hdr_beauty_still_and_sequence(tmp_path):
    still = tmp_path / "hdr_video_001"
    still.mkdir()
    (still / "hdr_preview.png").touch()
    _write_hdr_still(still / "hdr_acescg.exr", _hdr_frame())
    assert find_hdr_beauty(still) == still / "hdr_acescg.exr"

    video = tmp_path / "hdr_video_002"
    seq = video / "hdr_acescg_exr"
    seq.mkdir(parents=True)
    _write_hdr_still(seq / "frame.0001.exr", _hdr_frame())
    # The sequence folder is preferred when both are present.
    _write_hdr_still(video / "hdr_acescg.exr", _hdr_frame())
    assert find_hdr_beauty(video) == seq

    empty = tmp_path / "img_gen_001"
    empty.mkdir()
    assert find_hdr_beauty(empty) is None


def test_beauty_sequence_takes_a_single_file(tmp_path):
    path = tmp_path / "hdr_acescg.exr"
    rgb = _hdr_frame()
    _write_hdr_still(path, rgb, colorspace="")  # no header: the file name decides
    seq = EXRBeautySequence(path)
    assert len(seq) == 1
    assert seq.colorspace_label == "ACEScg"
    np.testing.assert_allclose(seq[0], rgb.astype(np.float16).astype(np.float32))


def test_multilayer_keeps_hdr_range_from_exr_beauty(tmp_path):
    rgb = _hdr_frame()
    beauty = tmp_path / "hdr_acescg.exr"
    _write_hdr_still(beauty, rgb)
    normals = tmp_path / "normals.png"
    Image.fromarray(np.full((6, 10, 3), 128, np.uint8)).save(normals)  # half size: gets resized

    out = tmp_path / "export.exr"
    result = EXRExporter().export_multilayer(
        layers={"beauty": str(beauty), "normals": str(normals)},
        output_path=out, color_space="ACEScg")

    assert result["width"] == 20 and result["height"] == 12
    r = _read(out, "R")
    # ACEScg in, ACEScg out: a passthrough, so the highlight survives untouched.
    assert r.max() == pytest.approx(7.5, rel=1e-3)
    np.testing.assert_allclose(r, rgb[..., 0].astype(np.float16).astype(np.float32), rtol=1e-6)
    hdr = OpenEXR.InputFile(str(out)).header()
    assert b"ACEScg" in hdr["fuk/sourceColorSpace"]
    assert _read(out, "N.X").shape == (12, 20)


def test_multilayer_png_beauty_unchanged(tmp_path):
    """The 8-bit path still decodes sRGB and tops out at 1.0."""
    png = tmp_path / "beauty.png"
    Image.fromarray(np.full((4, 4, 3), 255, np.uint8)).save(png)
    out = tmp_path / "export.exr"
    EXRExporter().export_multilayer(layers={"beauty": str(png)}, output_path=out)
    assert _read(out, "R").max() == pytest.approx(1.0)
    assert b"sRGB" in OpenEXR.InputFile(str(out)).header()["fuk/sourceColorSpace"]
