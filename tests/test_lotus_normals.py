"""Lotus-D normals: FUK's side of it. No GPU, no weights.

The model itself is stubbed. What's checked is what FUK adds around it: which
method a request or old project resolves to, the processing size, the axis
flip into FUK's frame, weight detection, and the still and video plumbing
(intensity, flips, raw buffer, MP4/sequence output). The real model was
checked by hand on the passesdemo3 frame (see lotus_normals.py).
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest
from PIL import Image

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "fuk"))

from core.preprocessors import lotus_normals
from core.preprocessors.normals import (
    DEFAULT_NORMALS_METHOD,
    NormalsMethod,
    NormalsPreprocessor,
    resolve_normals_method,
)

from fuk import paths as fuk_paths


def _have_ffmpeg() -> bool:
    try:
        return all(shutil.which(tool()) for tool in (fuk_paths.ffmpeg, fuk_paths.ffprobe))
    except Exception:
        return False


needs_ffmpeg = pytest.mark.skipif(not _have_ffmpeg(), reason="needs ffmpeg and ffprobe")


# --------------------------------------------------------------------------
# Method resolution
# --------------------------------------------------------------------------

@pytest.mark.parametrize("name, expected", [
    (None, "lotus"),
    ("", "lotus"),
    ("lotus", "lotus"),
    ("from_depth", "from_depth"),
    # The config template's value from before there was a choice: not a choice.
    ("depth_gradient", "lotus"),
    # Retired methods get the default.
    ("dsine", "lotus"),
])
def test_resolve_normals_method(name, expected):
    assert resolve_normals_method(name).value == expected


def test_default_is_lotus():
    assert DEFAULT_NORMALS_METHOD == NormalsMethod.LOTUS
    assert NormalsPreprocessor().method == NormalsMethod.LOTUS


# --------------------------------------------------------------------------
# Sizing and frame conversion
# --------------------------------------------------------------------------

@pytest.mark.parametrize("hw, res, expected", [
    ((1152, 2048), 1024, (576, 1024)),
    ((1152, 2048), 768, (432, 768)),
    ((2048, 1152), 1024, (1024, 576)),   # portrait: longest edge is height
    ((540, 960), 1536, (864, 1536)),     # small inputs are run larger, as upstream does
])
def test_processing_size(hw, res, expected):
    ph, pw = lotus_normals.processing_size(*hw, res)
    assert (ph, pw) == expected
    assert ph % 8 == 0 and pw % 8 == 0


def test_to_fuk_frame_flips_x_and_y_only():
    # Lotus: X left, Y up. FUK: X right, Y down. Z toward camera in both.
    n = np.array([[[0.6, 0.0, 0.8], [0.0, 0.6, 0.8]]], np.float32)
    out = lotus_normals.to_fuk_frame(n)
    np.testing.assert_allclose(out, [[[-0.6, 0.0, 0.8], [0.0, -0.6, 0.8]]])
    assert np.isclose(n[0, 0, 0], 0.6), "input must not be modified"


# --------------------------------------------------------------------------
# Weights
# --------------------------------------------------------------------------

def _fake_weights(root: Path, skip: str | None = None) -> None:
    base = root / lotus_normals.REPO
    for pattern, files in lotus_normals.REQUIRED_FILES.items():
        for f in files:
            if skip and f"{pattern}{f}" == skip:
                continue
            p = base / pattern / f
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("x")


def test_missing_weights_and_availability(tmp_path, monkeypatch):
    monkeypatch.setattr(lotus_normals, "models_root", lambda: tmp_path)

    missing = lotus_normals.missing_weights()
    assert [m["pattern"] for m in missing] == [p for _l, p in lotus_normals.COMPONENTS]
    assert all(m["model_id"] == lotus_normals.REPO for m in missing)
    assert lotus_normals.availability()["available"] is False

    _fake_weights(tmp_path, skip="unet/diffusion_pytorch_model.safetensors")
    assert [m["pattern"] for m in lotus_normals.missing_weights()] == ["unet/"]

    _fake_weights(tmp_path)
    assert lotus_normals.missing_weights() == []
    assert lotus_normals.availability()["available"] is True


# --------------------------------------------------------------------------
# Preprocessor plumbing with a stub model
# --------------------------------------------------------------------------

class _StubLotus:
    """Stands in for LotusNormals: a fixed tilt to the right, already in FUK's frame."""

    calls: ClassVar[list] = []

    def __init__(self, device=None):
        self.device = device

    def load(self):
        pass

    def predict(self, image_rgb, process_res=lotus_normals.DEFAULT_PROCESS_RES):
        _StubLotus.calls.append((image_rgb.shape, process_res))
        h, w = image_rgb.shape[:2]
        n = np.zeros((h, w, 3), np.float32)
        n[..., 0] = 0.6
        n[..., 2] = 0.8
        return n

    def unload(self):
        pass


@pytest.fixture
def stub_lotus(monkeypatch):
    _StubLotus.calls = []
    monkeypatch.setattr(lotus_normals, "LotusNormals", _StubLotus)
    return _StubLotus


def test_still_uses_lotus_with_resolution_and_flips(tmp_path, stub_lotus):
    src = tmp_path / "src.png"
    Image.fromarray(np.full((48, 80, 3), 128, np.uint8)).save(src)

    p = NormalsPreprocessor(method=NormalsMethod.LOTUS)
    r = p.process(src, tmp_path / "n.png", process_res=768, flip_x=True)

    assert stub_lotus.calls == [((48, 80, 3), 768)]
    assert r["estimation"] == "lotus"
    assert r["parameters"]["process_res"] == 768
    assert r["parameters"]["model"] == lotus_normals.REPO
    assert "fov_deg" not in r["parameters"], "depth-only settings don't belong in a Lotus record"
    raw = r["raw_normals"]
    np.testing.assert_allclose(raw[0, 0], [-0.6, 0.0, 0.8], atol=1e-6)  # flip_x applied
    written = np.asarray(Image.open(r["output_path"]).convert("RGB"))
    assert written.shape == (48, 80, 3)
    assert abs(int(written[0, 0, 0]) - 51) <= 1  # (-0.6 + 1) * 127.5


def test_intensity_exaggerates_then_renormalises(tmp_path, stub_lotus):
    src = tmp_path / "src.png"
    Image.fromarray(np.full((16, 16, 3), 128, np.uint8)).save(src)
    r = NormalsPreprocessor(method=NormalsMethod.LOTUS).process(src, tmp_path / "n.png", intensity=2.0)
    v = r["raw_normals"][0, 0]
    assert np.isclose(np.linalg.norm(v), 1.0, atol=1e-5)
    assert v[0] > 0.6 and v[2] < 0.8  # tilted further than the model said


@needs_ffmpeg
@pytest.mark.parametrize("mode", ["mp4", "sequence"])
def test_video_lotus_writes_raw_buffer(tmp_path, stub_lotus, mode):
    clip = tmp_path / "clip.mp4"
    subprocess.run(
        [fuk_paths.ffmpeg(), "-v", "error", "-y", "-f", "lavfi", "-i",
         "testsrc=size=64x48:rate=24", "-frames:v", "5", "-pix_fmt", "yuv420p", str(clip)],
        check=True,
    )
    p = NormalsPreprocessor(method=NormalsMethod.LOTUS)
    out = tmp_path / ("normals.mp4" if mode == "mp4" else "seq")
    r = p.process_video_normals(clip, out, output_mode=mode, process_res=768,
                                depth_kwargs={"temporal_smooth": 3})

    assert r["frame_count"] == 5
    assert all(call[1] == 768 for call in stub_lotus.calls) and len(stub_lotus.calls) == 5
    raw = np.load(r["raw_data_path"])
    assert raw.shape == (5, 48, 64, 3)
    np.testing.assert_allclose(raw[2, 10, 10], [0.6, 0.0, 0.8], atol=1e-5)  # smoothing keeps a constant field
    if mode == "sequence":
        assert len(r["frames"]) == 5
        assert Path(r["raw_data_path"]).name == "normals_raw.npy"
    else:
        assert Path(r["output_path"]).exists()
        assert Path(r["raw_data_path"]).name == "normals_raw.npy"
