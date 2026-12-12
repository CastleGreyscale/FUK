#!/usr/bin/env python3
"""
Bake one frame of a FUK multilayer EXR into the landing page's demo format.

The landing page's AOV wipe viewer and exposure slider read real per-pixel
values (float beauty above 1.0, Z, normals, Cryptomatte IDs), so they need
the data and not just pictures. Browsers can't read EXR, so this writes a
small gzipped binary that web/js/landing.js decodes:

    venv/bin/python deploy/web/bake_demo.py frame.1001.exr web/demo/aov.bin

Input: an EXR written by FUK's multilayer export (Layers panel, or the
postprocess export with an HDR EXR sequence as beauty). It reads R G B [A],
Z or depth.Z, N.X/N.Y/N.Z and CryptoObject00 + manifest, using whichever
are present. A beauty-only EXR (e.g. straight from SDR->HDR) bakes fine
for the exposure demo.

--sdr takes the 8-bit original of the same frame (the PNG or a frame pulled
from the MP4 that went into SDR->HDR). The exposure demo then compares the
real 8-bit file against the float one. Without it the page clamps and
quantises the float beauty itself, which is what an 8-bit file would keep.

--match-sdr (with --sdr) scales the float so its midtones match the 8-bit
original's. SDR->HDR output sits at its own exposure (often about a stop
above the source); scene-linear exposure is arbitrary, so matching it means
the wipe differs only where the 8-bit file ran out of range, not everywhere.
The gain is recorded in the json as "sdrMatchGain".

Output layout (the whole file gzipped):
    b"FUKD" | u32 version | u32 json_len | json | pad to 4 | buffers...
json["buffers"] lists name, type, offset (from the start of the buffer
area), shape. Types:
    f16p  float16, byte-planed (all low bytes, then all high bytes);
          planing roughly halves the gzipped size of float data
    i8    int8 (normals, value/127)
    u8    uint8 (object index into json["objects"], alpha 0..255, or
          the sRGB-encoded 8-bit original)
"""

from __future__ import annotations

import argparse
import gzip
import json
import struct
import sys
from pathlib import Path

import numpy as np

try:
    import OpenEXR
    import Imath
except ImportError:  # pragma: no cover
    sys.exit("Needs the OpenEXR bindings: run with FUK's venv (venv/bin/python).")

try:
    import cv2
except ImportError:  # pragma: no cover
    sys.exit("Needs OpenCV: run with FUK's venv (venv/bin/python).")

VERSION = 1

# Linear AP1 -> linear Rec.709 (D60 -> D65, Bradford). Same matrix as
# fuk/core/color_management.py AP1_TO_REC709; copied because importing
# fuk.core drags in the whole preprocessor stack.
AP1_TO_REC709 = np.array([
    [1.70505, -0.62179, -0.08326],
    [-0.13026, 1.14080, -0.01055],
    [-0.02400, -0.12897, 1.15297],
], dtype=np.float32)

FLOAT = Imath.PixelType(Imath.PixelType.FLOAT)


def _attr(header, key):
    v = header.get(key)
    if isinstance(v, bytes):
        return v.decode("utf-8", "replace")
    return v


def read_exr(path: Path):
    f = OpenEXR.InputFile(str(path))
    header = f.header()
    dw = header["dataWindow"]
    w, h = dw.max.x - dw.min.x + 1, dw.max.y - dw.min.y + 1
    names = set(header["channels"].keys())

    def ch(name):
        return np.frombuffer(f.channel(name, FLOAT), dtype=np.float32).reshape(h, w).copy()

    def raw_u32(name):
        # Cryptomatte IDs are hash bit patterns: read FLOAT, view as uint32.
        return np.frombuffer(f.channel(name, FLOAT), dtype=np.uint32).reshape(h, w).copy()

    out = {"w": w, "h": h, "header": header}
    if {"R", "G", "B"} <= names:
        out["rgb"] = np.stack([ch("R"), ch("G"), ch("B")], axis=-1)
    if "A" in names:
        out["alpha"] = ch("A")
    for zname in ("depth.Z", "Z"):
        if zname in names:
            out["z"] = ch(zname)
            break
    if {"N.X", "N.Y", "N.Z"} <= names:
        out["normal"] = np.stack([ch("N.X"), ch("N.Y"), ch("N.Z")], axis=-1)
    if "CryptoObject00.R" in names:
        out["crypto"] = raw_u32("CryptoObject00.R")
        manifest = {}
        for k, v in header.items():
            if k.startswith("cryptomatte/") and k.endswith("/manifest"):
                manifest = json.loads(_attr(header, k))
                break
        out["manifest"] = manifest
    f.close()
    return out


def to_rec709_linear(rgb: np.ndarray, color_space: str | None) -> np.ndarray:
    cs = (color_space or "Linear").strip()
    key = cs.lower()
    if key in ("linear", "linear rec.709", "scene_linear", ""):
        return rgb
    if key == "acescg":
        return np.ascontiguousarray(rgb @ AP1_TO_REC709.T, dtype=np.float32)
    if key == "srgb":
        # Display-referred file: undo the sRGB curve so the page can expose it.
        a = np.clip(rgb, 0, None)
        return np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4).astype(np.float32)
    sys.exit(f"Colour space '{cs}' isn't handled here: export as Linear Rec.709 or ACEScg.")


def crop_16x9(arr: np.ndarray, w: int, h: int, aspect: float):
    """Centre-crop to the stage's aspect so nothing is stretched."""
    if abs(w / h - aspect) < 1e-3:
        return arr
    if w / h > aspect:
        cw = round(h * aspect)
        x0 = (w - cw) // 2
        return arr[:, x0:x0 + cw]
    ch = round(w / aspect)
    y0 = (h - ch) // 2
    return arr[y0:y0 + ch]


def resize(arr: np.ndarray, size, nearest=False):
    interp = cv2.INTER_NEAREST if nearest else cv2.INTER_AREA
    if arr.ndim == 3 and arr.shape[2] > 4:
        raise ValueError("too many channels")
    return cv2.resize(arr, size, interpolation=interp)


def f16_planed(a: np.ndarray) -> bytes:
    a16 = np.nan_to_num(a, nan=0.0, posinf=65504.0, neginf=-65504.0)
    a16 = np.clip(a16, -65504.0, 65504.0).astype("<f2").ravel()
    b = a16.view(np.uint8).reshape(-1, 2)
    return b[:, 0].tobytes() + b[:, 1].tobytes()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("exr", type=Path, help="one frame of a FUK multilayer EXR")
    ap.add_argument("out", type=Path, help="output .bin (gzipped), e.g. web/demo/aov.bin")
    ap.add_argument("--width", type=int, default=800, help="baked width (default 800)")
    ap.add_argument("--aspect", type=float, default=16 / 9, help="crop aspect (default 16:9, the page's stage)")
    ap.add_argument("--color-space", help="override the file's fuk/colorSpace (Linear, ACEScg, sRGB)")
    ap.add_argument("--sdr", type=Path, help="8-bit original of the same frame (PNG/JPG) for the exposure demo")
    ap.add_argument("--match-sdr", action="store_true",
                    help="scale the float so its midtones match the --sdr original")
    ap.add_argument("--label", help="file name shown in the demo bar (default: the EXR's name)")
    args = ap.parse_args()

    src = read_exr(args.exr)
    header, w, h = src["header"], src["w"], src["h"]
    if "rgb" not in src:
        sys.exit("No R/G/B channels: the beauty is required.")

    W = args.width
    H = round(W / args.aspect)
    size = (W, H)
    color_space = args.color_space or _attr(header, "fuk/colorSpace") or "Linear"

    meta = {
        "version": VERSION,
        "width": W, "height": H,
        "label": args.label or args.exr.name,
        "source": {"file": args.exr.name, "width": w, "height": h, "colorSpace": color_space},
        "buffers": [],
    }
    blobs = []

    def add(name, typ, data: bytes, shape):
        offset = sum(len(b) for b in blobs)
        meta["buffers"].append({"name": name, "type": typ, "offset": offset, "shape": list(shape)})
        blobs.append(data)

    if args.match_sdr and not args.sdr:
        sys.exit("--match-sdr needs --sdr")

    rgb = to_rec709_linear(src["rgb"], color_space)
    rgb = resize(crop_16x9(rgb, w, h, args.aspect), size)

    sdr = None
    if args.sdr:
        img = cv2.imread(str(args.sdr), cv2.IMREAD_COLOR)
        if img is None:
            sys.exit(f"Can't read {args.sdr}")
        if img.dtype != np.uint8:
            sys.exit(f"{args.sdr} isn't 8-bit")
        sh, sw = img.shape[:2]
        if abs(sw / sh - w / h) > 0.01:
            sys.exit(f"{args.sdr} is {sw}x{sh}, a different shape from the EXR's {w}x{h}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        sdr = np.ascontiguousarray(resize(crop_16x9(img, sw, sh, args.aspect), size))
        meta["sdrSource"] = args.sdr.name

    if args.match_sdr:
        # Median float/8-bit luminance ratio over the 8-bit's midtones: above
        # the noise floor, below the highlight shoulder where they should differ.
        s = sdr.astype(np.float32) / 255
        s_lin = np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)
        luma = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
        ls, lf = s_lin @ luma, rgb @ luma
        mids = (ls > 0.05) & (ls < 0.5) & (lf > 0)
        if mids.sum() < 1000:
            sys.exit("Too few midtone pixels to match the float to the 8-bit original.")
        gain = float(np.median(ls[mids] / lf[mids]))
        rgb = rgb * np.float32(gain)
        meta["sdrMatchGain"] = gain
        print(f"matched to the 8-bit original: float x{gain:.3f} ({np.log2(gain):+.2f} stops)")

    peak = float(np.max(rgb))
    meta["peak"] = peak
    meta["clippedFraction"] = float(np.mean(np.any(rgb > 1.0, axis=-1)))
    add("beauty", "f16p", f16_planed(rgb), (H, W, 3))
    if sdr is not None:
        add("sdr", "u8", sdr.tobytes(), (H, W, 3))

    if "alpha" in src:
        a = resize(crop_16x9(src["alpha"], w, h, args.aspect), size)
        if float(a.min()) < 0.999:  # a solid alpha is not worth a button
            add("alpha", "u8", (np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8).tobytes(), (H, W))

    if "z" in src:
        z = resize(crop_16x9(src["z"], w, h, args.aspect), size)
        finite = z[np.isfinite(z)]
        meta["z"] = {
            "units": _attr(header, "fuk/depthZ") or "unknown",
            # 2nd/98th percentiles, so a few stray pixels don't flatten the view
            "near": float(np.percentile(finite, 2)) if finite.size else 0.0,
            "far": float(np.percentile(finite, 98)) if finite.size else 1.0,
        }
        add("z", "f16p", f16_planed(z), (H, W))

    if "normal" in src:
        n = resize(crop_16x9(src["normal"], w, h, args.aspect), size)
        n = n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6)
        add("normal", "i8", np.round(np.clip(n, -1, 1) * 127).astype(np.int8).tobytes(), (H, W, 3))

    if "crypto" in src:
        ids = resize(crop_16x9(src["crypto"].view(np.float32), w, h, args.aspect), size, nearest=True)
        ids = ids.view(np.uint32)
        by_hash = {int(v, 16): k for k, v in src["manifest"].items()}
        objects = ["background"]
        index = np.zeros(ids.shape, dtype=np.uint8)
        for hv in np.unique(ids):
            if hv == 0:
                continue
            if len(objects) >= 256:
                sys.exit("More than 255 objects: the demo stores IDs as uint8.")
            objects.append(by_hash.get(int(hv), f"{int(hv):08x}"))
            index[ids == hv] = len(objects) - 1
        meta["objects"] = objects
        add("crypto", "u8", index.tobytes(), (H, W))

    js = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    pad = (-(12 + len(js))) % 4
    payload = b"FUKD" + struct.pack("<II", VERSION, len(js)) + js + b" " * pad + b"".join(blobs)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(gzip.compress(payload, compresslevel=9, mtime=0))

    kinds = ", ".join(b["name"] for b in meta["buffers"])
    print(f"{args.out}: {W}x{H} [{kinds}] {args.out.stat().st_size / 1024:.0f} KiB gzipped "
          f"({len(payload) / 1024:.0f} KiB raw); peak {peak:.2f}, "
          f"{100 * meta['clippedFraction']:.1f}% of pixels above 1.0, colour {color_space}")


if __name__ == "__main__":
    main()
