"""
PhotoCraft bridge — control-channel client and pure image helpers.

PhotoCraft (ArtCraft's Rust image editor) has no in-app plugin API and never
calls out, so FUK drives it: the desktop app is started with
`--control <port> --control-token-file <f>` and answers JSON lines on
127.0.0.1. Every connection authenticates first:

    {"id":"auth","method":"auth","params":{"token":"<64 hex>"}}

then each request is {"id","method","params"} → {"id","ok","result"|"error"}.
The protocol is pull-only (no events) and the app gives up on a reply after
60 s.

What the DESKTOP server allows (probed on 0.16; the headless `photocraft-cli
serve` has a richer doc.* API that the desktop app does not):
  - file I/O only through `app.open {path}` / `app.save {path}`, with paths
    RELATIVE to the automation roots — so everything goes through one fixed
    exchange folder (see Exchange). `app.save` re-targets the document it
    saves, so it is only ever called on a scratch duplicate.
  - `engine.execute` for path-free commands. Anything that touches a path or an
    ambient profile (file.saveACopy, layer.exportAs, image.mode.*) is refused.
  - requests run on the UI frame loop: while the window is not drawing
    (occluded under a vsync present mode, display asleep) they queue and time
    out. The launcher uses `--present-mode mailbox` for that reason.

So pulling a document is: image.duplicate → hide utility layers in the copy →
(load the original's selection into it: duplicates lose it since 0.24) →
app.save the copy as .ora → close it, then read the ORA here (it carries the
composite plus every layer with its offset). Placing a file is: app.open it as
its own document → layer.copyToDocument into the target → close it.

For the PhotoCraft panel (photocraft_session.py), probed on 0.24.6: FUK actions
in PhotoCraft each take a `fuk:<verb>` history snapshot, which is not a history
state, so a hotkey leaves no undo step; the server polls for and deletes them
(triggers, consume_triggers). Action keys are prefs (install_actions). The
diffusion preview is a `_fuk_preview` layer that history can take back
(PreviewLayer).

This module has no FastAPI or project imports (and no module-level mutable
state) so tests can import it without starting the server; the routes live in
photocraft_endpoints.py.
"""

from __future__ import annotations

import json
import re
import shutil
import socket
import time
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, List, Optional

import cv2
import numpy as np


class PhotoCraftError(Exception):
    """A bridge failure. `kind` is one of unreachable, auth, protocol, remote, timeout."""

    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind


class PhotoCraftClient:
    """One authenticated connection to a running PhotoCraft.

    Use as a context manager, one connection per bridge operation, so a
    PhotoCraft restart never leaves a stale socket behind:

        with PhotoCraftClient(port, token_file) as pc:
            doc = pc.call("doc.inspect")
    """

    def __init__(self, port: int, token_file: str | Path, host: str = "127.0.0.1",
                 timeout: float = 65.0, connect_timeout: float = 2.0):
        self.host = host
        self.port = int(port)
        self.token_file = Path(token_file)
        # Just over PhotoCraft's own 60 s reply limit, so its timeout error
        # (which says whether the command ran) reaches us before ours fires.
        self.timeout = timeout
        self.connect_timeout = connect_timeout
        self._sock: Optional[socket.socket] = None
        self._reader = None
        self._next_id = 1

    def __enter__(self) -> "PhotoCraftClient":
        self.connect()
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def connect(self) -> None:
        try:
            token = self.token_file.read_text().strip()
        except OSError as e:
            raise PhotoCraftError(
                "unreachable",
                f"No control token at {self.token_file} ({e.strerror}). "
                f"Start PhotoCraft with the FUK launcher.")
        try:
            sock = socket.create_connection((self.host, self.port), timeout=self.connect_timeout)
        except OSError as e:
            raise PhotoCraftError(
                "unreachable",
                f"PhotoCraft is not listening on {self.host}:{self.port} ({e}). "
                f"Start it with the FUK launcher; a plain `flatpak run` has no "
                f"network share, so its control port is invisible to FUK.")
        sock.settimeout(self.timeout)
        self._sock = sock
        self._reader = sock.makefile("rb")
        reply = self._roundtrip({"id": "auth", "method": "auth", "params": {"token": token}})
        if not reply.get("ok"):
            self.close()
            raise PhotoCraftError("auth", f"PhotoCraft refused the token: {reply.get('error')}")

    def close(self) -> None:
        for closer in (self._reader, self._sock):
            try:
                if closer is not None:
                    closer.close()
            except OSError:
                pass
        self._reader = None
        self._sock = None

    def _roundtrip(self, frame: dict) -> dict:
        if self._sock is None:
            raise PhotoCraftError("protocol", "not connected")
        try:
            self._sock.sendall((json.dumps(frame) + "\n").encode("utf-8"))
            line = self._reader.readline()
        except socket.timeout:
            raise PhotoCraftError(
                "timeout", f"No reply to {frame.get('method')} within {self.timeout:.0f}s")
        except OSError as e:
            raise PhotoCraftError("unreachable", f"Connection to PhotoCraft lost: {e}")
        if not line:
            raise PhotoCraftError("unreachable", "PhotoCraft closed the connection")
        try:
            reply = json.loads(line)
        except json.JSONDecodeError:
            raise PhotoCraftError("protocol", f"Bad reply line: {line[:200]!r}")
        if reply.get("id") != frame["id"]:
            raise PhotoCraftError(
                "protocol", f"Reply id {reply.get('id')!r} does not match request {frame['id']!r}")
        return reply

    def call(self, method: str, **params) -> Any:
        """Run one protocol method and return its result, raising on ok:false."""
        frame = {"id": self._next_id, "method": method, "params": params}
        self._next_id += 1
        reply = self._roundtrip(frame)
        if not reply.get("ok"):
            error = str(reply.get("error"))
            # PhotoCraft's own 60 s deadline: the request sat queued because the
            # window was not drawing frames.
            if error.startswith("timeout"):
                raise PhotoCraftError(
                    "timeout",
                    f"{method}: PhotoCraft did not run the request — its window is "
                    f"probably hidden or the display asleep. Bring it into view and "
                    f"retry. ({error})")
            raise PhotoCraftError("remote", f"{method}: {error}")
        return reply.get("result")

    def execute(self, command: str, wait: bool = True, **params) -> Any:
        """Run an engine command by id (never opens a dialog)."""
        return self.call("engine.execute", command=command, params=params, wait=wait)


@dataclass
class Exchange:
    """The one folder PhotoCraft and FUK share.

    PhotoCraft's automation roots are set to `root/exchange`, and it only
    accepts paths relative to them, so FUK writes inputs to `in/` and asks
    PhotoCraft to write into `out/<op>/`. The root sits under the user's
    Pictures folder by default, which the Flatpak sandbox already sees at the
    same absolute path.
    """

    root: Path

    @property
    def base(self) -> Path:
        return self.root / "exchange"

    @property
    def token_file(self) -> Path:
        return self.root / "control.token"

    @property
    def inbox(self) -> Path:
        return self.base / "in"

    def ensure(self) -> None:
        (self.base / "in").mkdir(parents=True, exist_ok=True)
        (self.base / "out").mkdir(parents=True, exist_ok=True)

    def new_out(self, label: str) -> Path:
        """A fresh out/<op>/ folder for PhotoCraft to write one operation into."""
        self.ensure()
        op = self.base / "out" / f"{time.strftime('%Y%m%d_%H%M%S')}_{label}_{time.time_ns() % 1_000_000:06d}"
        op.mkdir(parents=True)
        return op

    def rel(self, path: Path) -> str:
        """The root-relative path PhotoCraft needs (absolute paths are refused)."""
        return Path(path).resolve().relative_to(self.base.resolve()).as_posix()

    def prune(self, keep: int = 20) -> None:
        """Drop all but the newest `keep` op folders and inbox files.

        Pulled files are copied into the FUK project, so nothing here is the
        only copy of anything.
        """
        for folder in (self.base / "out", self.base / "in"):
            if not folder.is_dir():
                continue
            entries = sorted(folder.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True)
            for old in entries[keep:]:
                if old.is_dir():
                    shutil.rmtree(old, ignore_errors=True)
                else:
                    old.unlink(missing_ok=True)


# ============================================================================
# Image helpers (arrays are RGB(A) channel order, uint8 or uint16)
# ============================================================================

# Layers FUK reads but never wants in the composite: @<prompt> EliGen entities
# and _-prefixed utility layers (_mask, the selection layer below).
ENTITY_PREFIX = "@"
UTILITY_PREFIXES = ("@", "_")
MASK_LAYER = "_mask"
SELECTION_LAYER = "_fuk_selection"
# `_ref`, `_ref2`, `_ref container`: a reference picture for an edit model.
_REF_NAME = re.compile(r"_ref(\d*)(?![a-z0-9])", re.IGNORECASE)
_MASK_NAME = re.compile(r"_mask(\d*)(?![a-z0-9])", re.IGNORECASE)


def is_utility(name: str) -> bool:
    return name.startswith(UTILITY_PREFIXES)


def _label(text: str) -> str:
    """What pairs layers: the words after `_mask` / `_ref`, whatever joins them."""
    return " ".join(re.split(r"[\s_\-:]+", text.lower())).strip()


def edit_layers(names: list[str]) -> dict[str, dict]:
    """Group `_mask` and `_ref` layers into edits. Indexes into `names` (top-first).

    `_mask door` makes an edit "door" that gets `_ref door` and `_ref2 door`;
    `_mask2` makes "2", which also gets a bare `_ref2`. "" is the main edit: the
    selection or plain `_mask`, with every reference no other edit claims.
    References are ordered by their number (none = first), then top to bottom;
    the document is image 1, so an edit's first reference is image 2.
    """
    edits: dict[str, dict] = {"": {"mask": None, "refs": []}}
    for i, name in enumerate(names):
        if m := _MASK_NAME.match(name):
            edit = edits.setdefault(_label(m.group(1) + " " + name[m.end():]), {"mask": None, "refs": []})
            if edit["mask"] is None:
                edit["mask"] = i
    found = []
    for i, name in enumerate(names):
        if m := _REF_NAME.match(name):
            number, label = m.group(1), _label(name[m.end():])
            if not label and number in edits:
                label = number
            found.append((int(number or 0), i, label if label in edits else ""))
    for _, i, label in sorted(found):
        edits[label]["refs"].append(i)
    return edits


# A placed generation: `FUK img_gen_012 s1234`, then the edit's name if it had one.
_RESULT_NAME = re.compile(r"FUK (img_gen_\d+) s(\d+)(?!\d)")


def parse_result(name: str) -> dict | None:
    """The History entry and seed a result layer's name points to."""
    m = _RESULT_NAME.match(name)
    return {"layer": name, "entry": m.group(1), "seed": int(m.group(2))} if m else None


def name_references(prompt: str, names: list[str]) -> str:
    """The prompt with `_ref` layer names turned into what the model calls them.

    `names` are the layers sent as image 2, 3, ...; the model never sees a layer
    name. `_ref` alone also finds `_ref container`, and `_ref2` finds `_ref2 door`.
    """
    numbers: dict[str, int] = {}
    for i, name in enumerate(names):
        numbers.setdefault(name.lower(), i + 2)
    for i, name in enumerate(names):
        if m := _REF_NAME.match(name):
            numbers.setdefault(m.group(0).lower(), i + 2)
    if not numbers:
        return prompt
    known = "|".join(re.escape(n) for n in sorted(numbers, key=len, reverse=True))
    return re.sub(rf"(?<!\w)(?:{known})(?!\w)", lambda m: f"image {numbers[m.group(0).lower()]}",
                  prompt, flags=re.IGNORECASE)


def reference_image(rgba: np.ndarray) -> np.ndarray | None:
    """A reference layer's own pixels, cropped to what is painted, on white.

    Not pasted onto the canvas: the model gets the layer at its full size, even
    where it hangs off the document. None when nothing is painted.
    """
    rgba = to_8bit(rgba)
    ys, xs = np.nonzero(rgba[..., 3])
    if not len(ys):
        return None
    return flatten_rgb(rgba[ys.min():ys.max() + 1, xs.min():xs.max() + 1])


def _to_rgba(arr: np.ndarray) -> np.ndarray:
    if arr.ndim == 2:
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2RGBA)
    if arr.shape[2] == 3:
        return cv2.cvtColor(arr, cv2.COLOR_BGR2RGBA)
    return cv2.cvtColor(arr, cv2.COLOR_BGRA2RGBA)


def decode_image(buf: bytes) -> np.ndarray:
    """PNG/TIFF bytes → RGBA at the file's own bit depth."""
    arr = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_UNCHANGED)
    if arr is None:
        raise ValueError("could not decode image")
    return _to_rgba(arr)


def read_image(path: str | Path) -> np.ndarray:
    return decode_image(Path(path).read_bytes())


def write_png(path: str | Path, arr: np.ndarray) -> Path:
    """Write gray / RGB / RGBA (uint8 or uint16) as PNG."""
    path = Path(path)
    if arr.ndim == 3 and arr.shape[2] == 4:
        out = cv2.cvtColor(arr, cv2.COLOR_RGBA2BGRA)
    elif arr.ndim == 3:
        out = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    else:
        out = arr
    if not cv2.imwrite(str(path), out):
        raise OSError(f"could not write {path}")
    return path


def fit_max_side(img: np.ndarray, max_side: int, interp=cv2.INTER_AREA) -> np.ndarray:
    """Downscale so the longer side is at most `max_side` (0 = leave alone)."""
    h, w = img.shape[:2]
    if not max_side or max(w, h) <= max_side:
        return img
    scale = max_side / max(w, h)
    return cv2.resize(img, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=interp)


def to_8bit(arr: np.ndarray) -> np.ndarray:
    if arr.dtype == np.uint8:
        return arr
    if arr.dtype == np.uint16:
        return np.round(arr / 257.0).astype(np.uint8)
    return np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)


def flatten_rgb(rgba: np.ndarray, background: int = 255) -> np.ndarray:
    """RGBA → 8-bit RGB, compositing any transparency over a flat background."""
    rgba = to_8bit(rgba)
    if rgba.shape[2] == 3:
        return rgba
    alpha = rgba[..., 3:4].astype(np.float32) / 255.0
    if alpha.min() >= 1.0:
        return rgba[..., :3].copy()
    rgb = rgba[..., :3].astype(np.float32) * alpha + background * (1.0 - alpha)
    return np.clip(np.round(rgb), 0, 255).astype(np.uint8)


def to_canvas(pixels: np.ndarray, x: int, y: int, width: int, height: int) -> np.ndarray:
    """Paste a layer trimmed to its bounds back at (x, y) on a transparent canvas."""
    canvas = np.zeros((height, width, pixels.shape[2]), dtype=pixels.dtype)
    h, w = pixels.shape[:2]
    x0, y0 = max(x, 0), max(y, 0)
    x1, y1 = min(x + w, width), min(y + h, height)
    if x1 > x0 and y1 > y0:
        canvas[y0:y1, x0:x1] = pixels[y0 - y:y1 - y, x0 - x:x1 - x]
    return canvas


def mask_from_layer(rgba: np.ndarray) -> np.ndarray:
    """A canvas-sized layer → 8-bit mask, white = the painted region.

    Paint on a transparent layer is read from its alpha (whatever colour was
    used); a fully opaque layer is read by luminance (white on black).
    Soft edges are kept so FUK's own feathering still has something to work on.
    """
    rgba8 = to_8bit(rgba)
    alpha = rgba8[..., 3]
    if alpha.min() < 255:
        return alpha.copy()
    return cv2.cvtColor(rgba8[..., :3], cv2.COLOR_RGB2GRAY)


def inpaint_alpha(mask: np.ndarray, size: tuple[int, int], feather: int) -> np.ndarray:
    """An 8-bit inpaint mask at `size` (w, h) with its soft edge, as FUK's
    paste-back shapes it (PipelineRunner.composite_inpaint)."""
    mask = to_8bit(mask)
    if mask.ndim == 3:
        mask = cv2.cvtColor(mask[..., :3], cv2.COLOR_RGB2GRAY)
    if (mask.shape[1], mask.shape[0]) != tuple(size):
        mask = cv2.resize(mask, size, interpolation=cv2.INTER_LINEAR)
    return cv2.GaussianBlur(mask, (0, 0), feather / 2) if feather > 0 else mask


def grow_mask(mask: np.ndarray, reach: int) -> np.ndarray:
    """An 8-bit mask spread `reach` pixels past its paint."""
    if reach <= 0:
        return mask
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (reach * 2 + 1,) * 2)
    return cv2.dilate(mask, kernel)


# How far a pixel must move, in 8-bit levels, to count as repainted: below the
# first it is the VAE's drift, above the second it is certainly a change.
CHANGE_LEVELS = (12.0, 36.0)


def adaptive_alpha(mask: np.ndarray, base: np.ndarray, over: np.ndarray, feather: int,
                   reach: int) -> np.ndarray:
    """An inpaint's soft mask, let out by up to `reach` pixels where `over`
    really differs from `base`.

    Paint rarely follows an outline. Just past it, a changed pixel is the edit
    going on (new sky up to the roof) and an unchanged one is what the paint was
    meant to avoid (the roof), so the edge settles on the picture's own.
    """
    h, w = over.shape[:2]
    alpha = inpaint_alpha(mask, (w, h), feather)
    if reach <= 0:
        return alpha
    if base.shape[:2] != (h, w):
        base = cv2.resize(base, (w, h), interpolation=cv2.INTER_CUBIC)
    # Smoothed first, so grain and a pixel of drift along edges don't count.
    a, b = (cv2.GaussianBlur(i[..., :3], (0, 0), 1.5).astype(np.float32) for i in (base, over))
    low, high = CHANGE_LEVELS
    change = np.clip((np.abs(a - b).max(axis=2) - low) / (high - low), 0.0, 1.0)
    change = cv2.morphologyEx(change, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    change = cv2.GaussianBlur(cv2.morphologyEx(change, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)), (0, 0), 1.0)
    # Fades out over the last third, so an edit that runs on doesn't stop dead.
    fade = max(1, reach // 3)
    room = cv2.GaussianBlur(grow_mask(inpaint_alpha(mask, (w, h), 0), reach - fade), (0, 0), fade / 2)
    return np.maximum(alpha, np.round(room * change).astype(np.uint8))


def blend(base: np.ndarray, over: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """8-bit RGB `over` on `base` under an 8-bit alpha. `base` is resized to fit."""
    h, w = over.shape[:2]
    if base.shape[:2] != (h, w):
        base = cv2.resize(base, (w, h), interpolation=cv2.INTER_CUBIC)
    a = alpha[..., None].astype(np.float32) / 255.0
    return np.round(over[..., :3] * a + base[..., :3] * (1.0 - a)).astype(np.uint8)


_UNSAFE_NAME = re.compile(r"[/\\\x00-\x1f]")


def entity_filename(order: int, prompt: str, max_bytes: int = 180) -> tuple[str, bool]:
    """`NN_<prompt>.png` for core/eligen_loader.py's directory mode.

    The loader parses the order from the numeric prefix and the prompt from the
    rest of the stem. Returns (filename, truncated).
    """
    safe = " ".join(_UNSAFE_NAME.sub(" ", prompt).split())
    raw = safe.encode("utf-8")
    truncated = len(raw) > max_bytes
    if truncated:
        safe = raw[:max_bytes].decode("utf-8", "ignore").rstrip()
    return f"{order:02d}_{safe}.png", truncated


ENTITY_COLOURS = [(230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200), (245, 130, 48),
                  (145, 30, 180), (70, 240, 240), (240, 50, 230), (210, 245, 60), (250, 190, 212)]


def write_eligen_masks(ora: OraDoc, out_dir: str | Path, size: tuple[int, int],
                       plate: np.ndarray | None = None,
                       prefix: str = ENTITY_PREFIX) -> tuple[list, list, np.ndarray | None]:
    """Write each `@<prompt>` layer as `NN_<prompt>.png` in `out_dir`, sized `size` (w, h).

    The layer nearest the top becomes entity 01; empty layers are skipped.
    Returns (entities, warnings, preview), where preview is `plate` (RGB at
    `size`) darkened with each entity tinted in, or None without a plate.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    w, h = size
    preview = plate.astype(np.float32) * 0.45 if plate is not None else None
    entities, warnings = [], []
    for layer in ora.entities(prefix):
        prompt = layer.name[len(prefix):].strip()
        mask = mask_from_layer(layer.canvas(ora.width, ora.height))
        if mask.shape[:2] != (h, w):
            mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_AREA)
        coverage = float((mask >= 128).mean())
        if coverage == 0.0:
            warnings.append(f"Skipped {layer.name!r}: nothing painted")
            continue
        order = len(entities) + 1
        filename, truncated = entity_filename(order, prompt)
        if truncated:
            warnings.append(f"Prompt of {layer.name!r} was too long for a filename and was shortened")
        write_png(out_dir / filename, mask)
        if preview is not None:
            colour = np.array(ENTITY_COLOURS[(order - 1) % len(ENTITY_COLOURS)], np.float32)
            sel = mask >= 128
            preview[sel] = preview[sel] * 0.4 + colour * 0.6
        entities.append({"order": order, "prompt": prompt, "layer": layer.name, "file": filename,
                         "coverage": round(coverage, 4)})
    if preview is not None:
        preview = np.clip(preview, 0, 255).astype(np.uint8)
    return entities, warnings, preview


def layer_name(text: str, limit: int = 120) -> str:
    return " ".join(_UNSAFE_NAME.sub(" ", text).split())[:limit] or "FUK"


def fit_back(img: np.ndarray, width: int, height: int, slack: int = 16,
             tolerance: float = 0.01) -> tuple[np.ndarray, bool]:
    """Resize a result back to the document size when only scale and rounding differ.

    FUK rounds output sizes up to multiples of 16 and the bridge may have
    downscaled the pull, so a result that is the document scaled by some s with
    each side then off by under `slack` px (or within `tolerance` of its aspect
    ratio) is resized back so it lands pixel-aligned. Returns (image, resized).
    Anything else is left alone.
    """
    h, w = img.shape[:2]
    if (w, h) == (width, height):
        return img, False
    rounding_only = (abs(h - w * height / width) < slack or abs(w - h * width / height) < slack)
    same_aspect = abs((w / h) - (width / height)) <= tolerance * (width / height)
    if not (rounding_only or same_aspect):
        return img, False
    return cv2.resize(img, (width, height), interpolation=cv2.INTER_LANCZOS4), True


# ---------------------------------------------------------------- depth

def depth_from_raw(z: np.ndarray, sidecar: dict) -> np.ndarray:
    """FUK's raw depth buffer → float32 in [0, 1] with near = 1 (white).

    The raw .npy is true Z (near = small); its sidecar says so. Normalising it
    here (plain min-max, no percentiles) makes the map deterministic and its
    orientation independent of how a model's display PNG was written.
    """
    if sidecar.get("space") != "z":
        raise ValueError(f"raw depth is not Z-space (sidecar: {sidecar})")
    z = np.asarray(z, dtype=np.float64)
    if z.ndim == 3:
        z = z[..., 0]
    finite = np.isfinite(z)
    if not finite.any():
        raise ValueError("raw depth has no finite values")
    zmin, zmax = float(z[finite].min()), float(z[finite].max())
    d = (zmax - z) / max(zmax - zmin, 1e-8)
    d[~finite] = 0.0
    return np.clip(d, 0.0, 1.0).astype(np.float32)


def write_depth_png16(path: str | Path, d: np.ndarray) -> Path:
    return write_png(path, np.round(d * 65535.0).astype(np.uint16))


def write_depth_png8_rgb(path: str | Path, d: np.ndarray) -> Path:
    g = np.round(d * 255.0).astype(np.uint8)
    return write_png(path, np.dstack([g, g, g]))


def write_depth_exr(path: str | Path, d: np.ndarray) -> Path:
    """Single-channel 32-bit float EXR (channel Y), near = 1."""
    import OpenEXR

    header = {"compression": OpenEXR.ZIP_COMPRESSION, "type": OpenEXR.scanlineimage}
    with OpenEXR.File(header, {"Y": np.ascontiguousarray(d, dtype=np.float32)}) as exr:
        exr.write(str(path))
    return Path(path)


# ---------------------------------------------------------------- ORA

@dataclass
class OraLayer:
    name: str
    visible: bool
    x: int
    y: int
    opacity: float
    pixels: np.ndarray          # RGBA, trimmed to the layer's bounds
    group: str = ""             # "/"-joined parent group names; "" = top level

    def canvas(self, width: int, height: int) -> np.ndarray:
        return to_canvas(self.pixels, self.x, self.y, width, height)


@dataclass
class OraDoc:
    width: int
    height: int
    composite: np.ndarray       # RGBA, the visible-layer merge PhotoCraft wrote
    layers: List[OraLayer] = field(default_factory=list)   # top-first

    def find(self, name: str) -> Optional[OraLayer]:
        return next((l for l in self.layers if l.name == name), None)

    def entities(self, prefix: str = ENTITY_PREFIX) -> List[OraLayer]:
        return [l for l in self.layers if l.name.startswith(prefix) and l.name[len(prefix):].strip()]


def read_ora(path: str | Path) -> OraDoc:
    """Read an OpenRaster file as PhotoCraft writes it (stack.xml lists layers top-first)."""
    with zipfile.ZipFile(path) as z:
        root = ET.fromstring(z.read("stack.xml"))
        width, height = int(root.get("w", 0)), int(root.get("h", 0))
        layers: List[OraLayer] = []

        def walk(stack, ox: int, oy: int, group: str, parent_visible: bool) -> None:
            for el in stack:
                x = ox + int(float(el.get("x", 0)))
                y = oy + int(float(el.get("y", 0)))
                visible = parent_visible and el.get("visibility", "visible") != "hidden"
                name = el.get("name", "")
                if el.tag == "stack":
                    walk(el, x, y, f"{group}/{name}" if group else name, visible)
                elif el.tag == "layer" and el.get("src"):
                    layers.append(OraLayer(
                        name=name, visible=visible, x=x, y=y,
                        opacity=float(el.get("opacity", 1.0)),
                        pixels=decode_image(z.read(el.get("src"))), group=group))

        top = root.find("stack")
        if top is not None:
            walk(top, 0, 0, "", True)
        if "mergedimage.png" not in z.namelist():
            raise ValueError(f"{path} has no mergedimage.png")
        composite = decode_image(z.read("mergedimage.png"))
    return OraDoc(width=width, height=height, composite=composite, layers=layers)


# ============================================================================
# Document operations (one PhotoCraftClient connection each)
# ============================================================================

@dataclass
class Export:
    ora: OraDoc
    ora_path: Path
    doc: dict                   # index, name, path, width, height, depth, has_selection
    selection_layer: Optional[str] = None


def _documents(pc: PhotoCraftClient) -> tuple[list, Optional[int]]:
    s = pc.execute("session.inspect") or {}
    return s.get("documents") or [], s.get("active")


def resolve_document(pc: PhotoCraftClient, doc_index: Optional[int] = None) -> dict:
    docs, active = _documents(pc)
    if not docs:
        raise PhotoCraftError("remote", "No document is open in PhotoCraft")
    target = active if doc_index is None else doc_index
    doc = next((d for d in docs if d.get("index") == target), None)
    if doc is None:
        raise PhotoCraftError("remote", f"PhotoCraft has no document {target}")
    return doc


def export_document(pc: PhotoCraftClient, ex: Exchange, doc_index: Optional[int] = None,
                    selection_mask: bool = False) -> Export:
    """Snapshot a document as ORA without touching it.

    Works on an image.duplicate copy (app.save re-targets whatever it saves):
    utility layers are hidden in the copy so the merged composite is clean,
    and with `selection_mask` the active selection, loaded into the copy from
    the original, is filled white on a new `_fuk_selection` layer so it
    travels as pixels.
    """
    doc = dict(resolve_document(pc, doc_index))
    target = doc["index"]
    pc.execute("document.activate", document=target)
    info = pc.execute("document.inspect", document=target) or {}
    doc["depth"] = int(info.get("depth") or 8)
    doc["has_selection"] = bool(info.get("hasSelection"))

    dup = (pc.execute("image.duplicate", name="fuk_export") or {}).get("document")
    if dup is None or dup == target:
        raise PhotoCraftError("protocol", "image.duplicate did not create a copy")
    sel_layer = None
    out = ex.new_out("pull")
    try:
        rows = (pc.execute("layer.list", document=dup, flat=True) or {}).get("layers") or []
        noisy = [r["id"] for r in rows if r.get("visible") and is_utility(r.get("name", ""))]
        if noisy:
            pc.execute("layer.setProps", layers=noisy, visible=False)
        if selection_mask and doc["has_selection"]:
            # A duplicate doesn't carry the selection (0.24.6); load the
            # original's into it, which leaves the original untouched.
            try:
                pc.execute("select.loadSelection", channel="selection", document=target)
            except PhotoCraftError:
                pass
            if not (pc.execute("document.inspect", document=dup) or {}).get("hasSelection"):
                raise PhotoCraftError("remote", "Couldn't copy the selection out of PhotoCraft; "
                                                "save it to a _mask layer instead")
            pc.execute("layer.new.layer", name=SELECTION_LAYER)
            pc.execute("edit.fill", contents="white")
            pc.execute("layer.setProps", visible=False)
            sel_layer = SELECTION_LAYER
        pc.call("app.save", path=ex.rel(out / "document.ora"))
    finally:
        for cmd, params in (("file.close", {"document": dup}), ("document.activate", {"document": target})):
            try:
                pc.execute(cmd, **params)
            except PhotoCraftError:
                pass
    ora_path = out / "document.ora"
    return Export(ora=read_ora(ora_path), ora_path=ora_path, doc=doc, selection_layer=sel_layer)


def _place_above(pc: PhotoCraftClient, target: int, above: Optional[str]) -> dict | None:
    """The row a new layer should go on top of; None = the active layer will do."""
    listed = pc.execute("layer.list", document=target, flat=True) or {}
    rows = listed.get("layers") or []
    if above:
        row = next((r for r in rows if r.get("name") == above), None)
        if row is not None:
            return row
    active = next((r for r in rows if r.get("id") == listed.get("activeLayer")), None)
    if active is None or not is_utility(active.get("name", "")):
        return None
    return next((r for r in rows if r.get("visible") and not r.get("depth")
                 and not is_utility(r.get("name", ""))), None)


def place_array(pc: PhotoCraftClient, ex: Exchange, image: np.ndarray, name: str,
                doc_index: Optional[int] = None, fit: bool = True, layer_mask: bool = False,
                above: Optional[str] = None, hide_below: bool = False) -> dict:
    """Add an image to a document as a new layer named `name`.

    The image is staged in the exchange inbox, opened as its own document,
    copied into the target with layer.copyToDocument (which keeps its
    position: canvas-sized images land at 0,0) and the staging document closed.
    With `layer_mask` the image's alpha becomes the layer's mask, which keeps
    the pixels under it. That happens in the staging document, so the target
    gets one undo step and keeps its selection.

    The layer lands above the active one, or above the layer named `above`
    (`hide_below` then hides that one). When the active layer is a utility
    layer, it goes above the picture instead: a `_ref` at the bottom of the
    stack would leave the result hidden under everything.
    """
    doc = resolve_document(pc, doc_index)
    target = doc["index"]
    resized = False
    if fit:
        image, resized = fit_back(image, int(doc["width"]), int(doc["height"]))
    name = layer_name(name)
    base = _place_above(pc, target, above)
    if base is not None:
        pc.execute("document.activate", document=target)
        pc.execute("layer.select", layer=base["id"])
    ex.ensure()
    staged = write_png(ex.inbox / f"{time.strftime('%Y%m%d_%H%M%S')}_{time.time_ns() % 1_000_000:06d}.png", image)

    pc.call("app.open", path=ex.rel(staged))
    _, src = _documents(pc)
    if src is None or src == target:
        raise PhotoCraftError("protocol", "app.open did not open the staged image as a new document")
    try:
        rows = (pc.execute("layer.list", document=src) or {}).get("layers") or []
        if not rows:
            raise PhotoCraftError("protocol", "the staged document has no layers")
        if layer_mask:
            try:
                pc.execute("layer.layerMask.fromTransparency", layer=rows[0]["id"])
            except PhotoCraftError as e:
                if e.kind != "remote":
                    raise           # refused: the layer still lands, cut out by its transparency
        copied = pc.execute("layer.copyToDocument", document=target, source=src,
                            layers=[rows[0]["id"]], name=name) or {}
    finally:
        for cmd, params in (("file.close", {"document": src}), ("document.activate", {"document": target})):
            try:
                pc.execute(cmd, **params)
            except PhotoCraftError:
                pass
    layer_ids = copied.get("layers") or [None]
    if base is not None and base.get("kind") == "Group" and layer_ids[0] is not None:
        pc.execute("layer.moveTo", layer=layer_ids[0], target=base["id"], position="above")
    if hide_below and base is not None and base.get("name") == above:
        pc.execute("layer.setProps", layers=[base["id"]], visible=False)
    h, w = image.shape[:2]
    return {"document": target, "doc_name": doc.get("name"), "layer": layer_ids[0], "name": name,
            "resized": resized, "size": [w, h], "doc_size": [doc["width"], doc["height"]]}


def find_mask_layer(export: Export, mask_from: str = "auto",
                    mask_layer: str = MASK_LAYER) -> OraLayer | None:
    """The layer an inpaint mask comes from: the selection (as `export_document`
    filled it in), else the `mask_layer` layer. `mask_from` is auto | selection |
    layer | none. None when there is nothing to use."""
    ora = export.ora
    if mask_from in ("auto", "selection") and export.selection_layer:
        found = ora.find(export.selection_layer)
        if found is not None:
            return found
    if mask_from in ("auto", "layer"):
        return ora.find(mask_layer)
    return None


def find_document(pc: PhotoCraftClient, ident: dict) -> int:
    """The current index of a document seen earlier (`ident` = a session row).

    Indexes shift when a document to its left is closed, so a long operation
    finds its document again by path (saved files) or name before each step.
    """
    docs, _ = _documents(pc)
    path, name = ident.get("path"), ident.get("name")
    for d in docs:
        if path and d.get("path") == path:
            return d["index"]
    named = [d for d in docs if d.get("name") == name]
    if len(named) == 1:
        return named[0]["index"]
    if any(d.get("index") == ident.get("index") for d in named):
        return ident["index"]
    raise PhotoCraftError("remote", f"The document {name!r} is no longer open in PhotoCraft")


# ============================================================================
# Panel: hotkeys, notices, the diffusion preview layer
# ============================================================================
#
# PhotoCraft can't call out, but an action can leave a mark FUK can see. Each
# FUK action is one `history.newSnapshot {"name": "fuk:<verb>"}` step: a
# snapshot is not a history state (no undo step, the document revision doesn't
# move), and it shows in `document.inspect`. FUK's watcher polls for those,
# deletes them and acts. The actions' function keys live in PhotoCraft's
# preferences as `shortcuts["actions.play:<action>"]` (what an .atn's keys
# become on load); `edit.keyboardShortcuts` refuses action ids, `prefs.set` on
# the section takes them. Probed on PhotoCraft 0.24.6.

TRIGGER_PREFIX = "fuk:"
ACTION_SET = "FUK"
ACTIONS = {"generate": "FUK Generate", "preview": "FUK Quick Preview", "cancel": "FUK Cancel"}
DEFAULT_KEYS = {"generate": "F9", "preview": "Shift+F9", "cancel": "F10"}
SHORTCUT_PREFIX = "actions.play:"
PREVIEW_LAYER = "_fuk_preview"


def triggers(info: dict) -> list[tuple[int, str]]:
    """(snapshot id, verb) for every `fuk:<verb>` snapshot in a document.inspect reply."""
    out = []
    for snap in info.get("snapshots") or []:
        name = str(snap.get("name") or "")
        if name.startswith(TRIGGER_PREFIX) and snap.get("id") is not None:
            out.append((int(snap["id"]), name[len(TRIGGER_PREFIX):]))
    return out


def consume_triggers(pc: PhotoCraftClient, info: dict) -> list[str]:
    """Delete the trigger snapshots in `info` (the active document's) and return their verbs."""
    verbs = []
    for sid, verb in triggers(info):
        try:
            pc.execute("history.deleteSnapshot", snapshot=sid)
        except PhotoCraftError:
            continue
        verbs.append(verb)
    return verbs


def notice(pc: PhotoCraftClient, title: str, lines: list | None = None, tone: str = "neutral") -> None:
    """A notice card in PhotoCraft (tone: neutral, accent, info, good, warn, bad). Best effort."""
    try:
        pc.call("ui.notice.post", title=title, lines=[str(x) for x in (lines or [])], tone=tone)
    except PhotoCraftError:
        pass


def _shortcut_owners(pc: PhotoCraftClient) -> dict[str, list[str]]:
    """Key → the PhotoCraft commands bound to it (defaults and overrides)."""
    listing = pc.execute("edit.keyboardShortcuts", list=True) or {}
    owners: dict[str, list[str]] = {}
    for row in listing.get("commands") or []:
        keys = [row.get("shortcut")] + list(row.get("alternates") or row.get("alternateShortcuts") or [])
        for key in keys:
            if key:
                owners.setdefault(key, []).append(row.get("id"))
    return owners


def actions_status(pc: PhotoCraftClient) -> dict:
    """Which FUK actions are installed with the right step, and their keys."""
    lib = pc.execute("actions.list") or {}
    names = {a.get("name") for a in lib.get("actions") or []}
    shortcuts = pc.execute("prefs.get", path="shortcuts") or {}
    out = {}
    for verb, name in ACTIONS.items():
        ok = False
        if name in names:
            steps = (pc.execute("actions.get", action=name) or {}).get("steps") or []
            ok = any(s[0] == "history.newSnapshot" and (s[1] or {}).get("name") == TRIGGER_PREFIX + verb
                     for s in steps if isinstance(s, list) and len(s) == 2)
        out[verb] = {"action": name, "installed": ok, "key": shortcuts.get(SHORTCUT_PREFIX + name)}
    return {"actions": out, "installed": all(v["installed"] for v in out.values())}


def install_actions(pc: PhotoCraftClient, keys: dict | None = None) -> dict:
    """Create (or recreate) the FUK action set and give its actions function keys.

    A key already bound to a PhotoCraft command is left off, and reported, so a
    default like F7 (Layers) is never taken over. A key another action holds
    moves to ours, as loading an .atn does.
    """
    keys = {**DEFAULT_KEYS, **(keys or {})}
    lib = pc.execute("actions.list") or {}
    if lib.get("recording"):
        raise PhotoCraftError("remote", "PhotoCraft is recording an action; stop it first")
    existing = {a.get("name") for a in lib.get("actions") or []}
    for name in ACTIONS.values():
        if name in existing:
            pc.execute("actions.delete", action=name)
    if ACTION_SET not in (lib.get("sets") or []):
        pc.execute("actions.newSet", name=ACTION_SET)
    for verb, name in ACTIONS.items():
        pc.execute("actions.record", name=name, set=ACTION_SET)
        pc.execute("actions.stop")
        pc.execute("actions.insert", action=name, id="history.newSnapshot",
                   params={"name": TRIGGER_PREFIX + verb, "replaceExisting": True})

    owners = _shortcut_owners(pc)
    conflicts = {verb: owners[key] for verb, key in keys.items() if key and owners.get(key)}
    wanted = {SHORTCUT_PREFIX + ACTIONS[verb]: key for verb, key in keys.items()
              if key and verb in ACTIONS and verb not in conflicts}
    current = pc.execute("prefs.get", path="shortcuts") or {}
    taken = set(wanted.values())
    for sid, key in current.items():
        if sid.startswith(SHORTCUT_PREFIX) and key in taken and sid not in wanted:
            pc.execute("prefs.reset", path=f"shortcuts.{sid}")
    if wanted:
        pc.execute("prefs.set", path="shortcuts", value=wanted)
    status = actions_status(pc)
    status["conflicts"] = conflicts
    return status


class PreviewLayer:
    """The `_fuk_preview` layer that shows a generation forming, and leaves no trace.

    Each frame is placed as a new layer and the previous one deleted (two
    history states). `clear()` then takes the document back to the history state
    before the first frame when nothing else happened since, so the final layer
    is the only step the run leaves; placing it discards the preview states,
    which were only left redoable. If the user edited meanwhile, or the history
    dropped old states, it just deletes the layer.
    """

    def __init__(self, ex: Exchange, ident: dict):
        self.ex = ex
        self.ident = ident
        self.layer: int | None = None
        self.base_state: int | None = None   # history index before the first frame
        self.revision: int | None = None     # document revision after our last step
        self.steps = 0                          # history states we added
        self.frames = 0

    def update(self, pc: PhotoCraftClient, image: np.ndarray) -> None:
        index = find_document(pc, self.ident)
        if self.base_state is None:
            info = pc.execute("document.inspect", document=index) or {}
            self.base_state = len(info.get("history") or [None]) - 1
        placed = place_array(pc, self.ex, image, PREVIEW_LAYER, index)
        self.steps += 1
        if self.layer is not None:
            try:
                pc.execute("layer.delete", layer=self.layer)
                self.steps += 1
            except PhotoCraftError:
                pass   # the user deleted it already
        self.layer = placed["layer"]
        self.frames += 1
        self.revision = (pc.execute("document.inspect", document=index) or {}).get("revision")

    def clear(self, pc: PhotoCraftClient) -> str:
        """Remove the preview layer: 'rewound', 'deleted' or 'none'."""
        if self.layer is None:
            return "none"
        layer, self.layer = self.layer, None
        index = find_document(pc, self.ident)
        info = pc.execute("document.inspect", document=index) or {}
        history = info.get("history") or []
        untouched = (info.get("revision") == self.revision
                     and len(history) - 1 == self.base_state + self.steps)
        pc.execute("document.activate", document=index)
        if untouched:
            pc.execute("history.selectState", state=self.base_state)
            return "rewound"
        try:
            pc.execute("layer.delete", layer=layer)
        except PhotoCraftError:
            return "none"
        return "deleted"
