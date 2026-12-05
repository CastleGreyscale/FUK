"""Encoder choice for whatever ffmpeg this machine has.

CUSS installs download an LGPL ffmpeg when none is present (a GPL build can't
ship inside MIT/Apache apps). LGPL builds have no libx264, so code that
hard-codes `-c:v libx264` works on a dev box with a distro ffmpeg and fails on
a fresh install ("Unknown encoder 'libx264'"). Ask here instead:

    cmd = [ffmpeg, "-y", "-i", src, *h264_args(crf=18, preset="slow"), out]

Order: libx264 (when the ffmpeg has it, output is unchanged from before) →
h264_nvenc (every CUSS machine has an NVIDIA GPU; verified with a one-frame
test encode, since being listed doesn't mean the driver supports it) →
libopenh264 (Cisco, BSD; 4:2:0 only) → mpeg4 (always present).
"""

from __future__ import annotations

import functools
import subprocess

from cuss import paths

# x264 preset → NVENC preset (p1 fastest … p7 best).
_NVENC_PRESET = {
    "ultrafast": "p1", "superfast": "p2", "veryfast": "p2", "faster": "p3",
    "fast": "p4", "medium": "p5", "slow": "p6", "slower": "p7", "veryslow": "p7",
}


@functools.cache
def _encoders(ffmpeg: str) -> frozenset[str]:
    try:
        out = subprocess.run([ffmpeg, "-hide_banner", "-encoders"], capture_output=True,
                             text=True, timeout=30, check=False).stdout
    except (OSError, subprocess.SubprocessError):
        return frozenset()
    names = set()
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 2 and len(parts[0]) == 6 and parts[0][0] == "V":
            names.add(parts[1])
    return frozenset(names)


@functools.cache
def _nvenc_works(ffmpeg: str) -> bool:
    try:
        r = subprocess.run(
            [ffmpeg, "-hide_banner", "-v", "error", "-f", "lavfi",
             "-i", "color=c=black:s=256x256:d=0.1", "-c:v", "h264_nvenc", "-f", "null", "-"],
            capture_output=True, timeout=60, check=False)
    except (OSError, subprocess.SubprocessError):
        return False
    return r.returncode == 0


def h264_encoder(ffmpeg: str | None = None) -> str:
    """Name of the H.264 (or fallback) encoder h264_args will use."""
    ffmpeg = ffmpeg or paths.ffmpeg()
    available = _encoders(ffmpeg)
    if "libx264" in available:
        return "libx264"
    if "h264_nvenc" in available and _nvenc_works(ffmpeg):
        return "h264_nvenc"
    if "libopenh264" in available:
        return "libopenh264"
    return "mpeg4"


def h264_args(crf: int = 18, preset: str = "medium", pix_fmt: str = "yuv420p",
              ffmpeg: str | None = None) -> list[str]:
    """Encoder arguments (codec, quality, pixel format) in x264 terms.

    `crf` and `preset` mean what they mean for x264 and are translated for the
    other encoders. `pix_fmt` yuv444p is kept where the encoder supports it
    (x264, NVENC) and drops to yuv420p where it doesn't.
    """
    encoder = h264_encoder(ffmpeg)
    if encoder == "libx264":
        return ["-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-pix_fmt", pix_fmt]
    if encoder == "h264_nvenc":
        args = ["-c:v", "h264_nvenc", "-preset", _NVENC_PRESET.get(preset, "p5"),
                "-tune", "hq", "-rc", "vbr", "-cq", str(crf), "-b:v", "0"]
        if pix_fmt == "yuv444p":
            args += ["-profile:v", "high444p"]
        return args + ["-pix_fmt", pix_fmt]
    if encoder == "libopenh264":
        # No CRF; a bitrate that keeps crf≈14–18 material clean at 1080p.
        rate = "40M" if crf <= 14 else "20M" if crf <= 18 else "10M"
        return ["-c:v", "libopenh264", "-b:v", rate, "-pix_fmt", "yuv420p"]
    return ["-c:v", "mpeg4", "-q:v", "2", "-pix_fmt", "yuv420p"]
