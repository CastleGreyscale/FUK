"""
Video inpainting for FUK: repaint a masked region of a clip, any length.

The model-specific part is small — LTX-2.5 paints the hole green for its
In/Outpainting IC-LoRA, Wan VACE greys it and hands over the mask — so
everything around it lives here and both runners share it:

  - the mask: a box, an image or a mask video (white = repaint), or any mix;
  - the crop: only the part of the frame around the mask goes to the model,
    at native resolution where the budget allows (a subtitle band does not
    need a 1080p canvas, and gets more pixels per letter without one);
  - windows: a long clip is cut into overlapping model-sized windows. Each
    window after the first is handed the previous one's finished frames as
    context, and the overlap is crossfaded, so there is no seam to jump;
  - the composite: the model's frames are scaled back to the crop and
    Laplacian-blended into the source through the mask, so every pixel
    outside it is the source's own;
  - the output: frames stream through ffmpeg in and out with the source's
    colour matrix on both sides, and the source's own audio is muxed back
    untouched (the model's soundtrack, where it has one, is discarded).

Nothing here imports torch or DiffSynth, so the whole plan is testable without
a GPU; the runner supplies one callable that turns a window of cropped frames
and masks into generated frames (see `run`).
"""

from __future__ import annotations

import json
import math
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

# LTX's In/Outpainting IC-LoRA was trained on this exact key (#66FF00, SDR,
# even for HDR plates — see Lightricks' LTXVInpaintPreprocess).
LTX_GREEN = (102, 255, 0)
# What VACE's `inactive` branch reduces a masked pixel to anyway.
VACE_GREY = (127, 127, 127)

# A crop wider than this (or taller, inverted) is grown on its short side.
# A subtitle band is often 6:1 or more; the models were not trained on
# shapes like that and do better with some scene above the text.
MAX_CROP_ASPECT = 3.0

DEFAULT_DILATE = 12        # px at source size: grow the mask past the edge of the thing
DEFAULT_BLEND = 16         # px at source size: extra margin the blend may use
DEFAULT_CONTEXT = 128      # px at source size: scene kept around the mask in the crop
BLEND_LEVELS = 5

Rect = Tuple[int, int, int, int]  # x0, y0, x1, y1 — x1/y1 exclusive


# ----------------------------------------------------------------------------
# Source
# ----------------------------------------------------------------------------

@dataclass(frozen=True)
class SourceInfo:
    width: int
    height: int
    fps: float
    fps_text: str            # exact rate as ffmpeg spells it, e.g. 24000/1001
    frames: int
    pix_fmt: str
    audio_codec: Optional[str]
    # Colour: the matrix/range used to turn YUV into RGB and back again.
    matrix: str              # for ffmpeg's scale filter: bt709, bt601, bt2020, ...
    range: str               # tv or pc
    tags: Dict[str, str] = field(default_factory=dict)  # -colorspace etc., as probed


# ffprobe's names → what the scale filter's in/out_color_matrix accepts.
_MATRIX_NAMES = {
    "bt709": "bt709", "bt470bg": "bt601", "smpte170m": "bt601", "bt601": "bt601",
    "fcc": "fcc", "smpte240m": "smpte240m", "bt2020nc": "bt2020", "bt2020c": "bt2020",
    "bt2020": "bt2020",
}


def _ffmpeg() -> str:
    try:
        from video_utils import find_ffmpeg
        path = find_ffmpeg()
        if path:
            return str(path)
    except Exception:
        pass
    return "ffmpeg"


def _ffprobe() -> str:
    try:
        from video_utils import find_ffprobe
        path = find_ffprobe()
        if path:
            return str(path)
    except Exception:
        pass
    return "ffprobe"


def color_matrix(probed: Optional[str], height: int) -> str:
    """The matrix to decode and re-encode with. Untagged footage follows the
    usual convention: HD and up is BT.709, SD is BT.601."""
    name = _MATRIX_NAMES.get((probed or "").lower())
    if name:
        return name
    return "bt709" if height >= 720 else "bt601"


def probe(path: Path) -> SourceInfo:
    """Size, exact frame rate, frame count, colour and audio of a clip."""
    cmd = [_ffprobe(), "-v", "error", "-count_packets", "-show_streams",
           "-of", "json", str(path)]
    out = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if out.returncode != 0:
        raise ValueError(f"Could not read {path}: {out.stderr.strip() or 'ffprobe failed'}")
    streams = json.loads(out.stdout or "{}").get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    if video is None:
        raise ValueError(f"{path} has no video stream")
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)

    rate = video.get("avg_frame_rate") or video.get("r_frame_rate") or "24/1"
    if rate in ("0/0", "0/1"):
        rate = video.get("r_frame_rate") or "24/1"
    num, _, den = rate.partition("/")
    fps = float(num) / float(den or 1)
    frames = int(video.get("nb_read_packets") or video.get("nb_frames") or 0)
    if frames <= 0:
        frames = round(float(video.get("duration") or 0) * fps)
    width, height = int(video["width"]), int(video["height"])
    rng = "pc" if video.get("color_range") in ("pc", "jpeg") else "tv"
    tags = {k: video[k] for k in ("color_space", "color_primaries", "color_transfer")
            if video.get(k) and video[k] != "unknown"}
    return SourceInfo(
        width=width, height=height, fps=fps, fps_text=rate, frames=frames,
        pix_fmt=video.get("pix_fmt", "yuv420p"),
        audio_codec=audio.get("codec_name") if audio else None,
        matrix=color_matrix(video.get("color_space"), height),
        range=rng, tags=tags)


class FrameReader:
    """Decode a clip as RGB frames through ffmpeg, sequentially.

    ffmpeg does the YUV→RGB conversion with the source's own matrix and range
    (stated explicitly: untagged or mis-tagged files otherwise get BT.601),
    and FrameWriter converts back with the same pair, so untouched pixels come
    out the colour they went in.
    """

    def __init__(self, path: Path, info: SourceInfo, start: int = 0,
                 count: Optional[int] = None, gray: bool = False,
                 size: Optional[Tuple[int, int]] = None):
        self.w, self.h = size or (info.width, info.height)
        self.channels = 1 if gray else 3
        vf = [f"scale={self.w}:{self.h}:flags=neighbor" if gray and size else None,
              f"scale=in_color_matrix={info.matrix}:in_range={info.range}"
              if not gray else None]
        cmd = [_ffmpeg(), "-v", "error", "-nostdin"]
        if start:
            # Input seeking is frame-accurate when decoding (ffmpeg >= 2.1).
            cmd += ["-ss", f"{start / info.fps:.6f}"]
        cmd += ["-i", str(path), "-map", "0:v:0", "-an", "-sn"]
        if count is not None:
            cmd += ["-frames:v", str(int(count))]
        filters = [f for f in vf if f]
        if filters:
            cmd += ["-vf", ",".join(filters)]
        cmd += ["-fps_mode", "passthrough", "-f", "rawvideo",
                "-pix_fmt", "gray" if gray else "rgb24", "-"]
        self._proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self._frame_bytes = self.w * self.h * self.channels

    def read(self) -> Optional[np.ndarray]:
        buf = self._proc.stdout.read(self._frame_bytes)
        if len(buf) < self._frame_bytes:
            return None
        arr = np.frombuffer(buf, dtype=np.uint8)
        return arr.reshape(self.h, self.w) if self.channels == 1 else arr.reshape(self.h, self.w, 3)

    def close(self):
        if self._proc.poll() is None:
            self._proc.kill()
        self._proc.wait()
        for pipe in (self._proc.stdout, self._proc.stderr):
            if pipe:
                pipe.close()


# Audio codecs an .mp4 carries as-is; anything else is re-encoded to AAC.
_MP4_AUDIO = {"aac", "mp3", "ac3", "eac3", "alac", "opus", "flac"}


class FrameWriter:
    """Encode RGB frames through ffmpeg, with the source's audio muxed back.

    `codec` is "h264" (an .mp4, high quality, 8-bit 4:2:0) or "prores"
    (ProRes 422 HQ in a .mov, 10-bit 4:2:2, for handing on to a grade or
    comp). The audio is the source's own stream, trimmed to the same range,
    and copied where the container allows it.
    """

    def __init__(self, path: Path, info: SourceInfo, source: Path, start: int,
                 count: int, codec: str = "h264", crf: int = 12):
        self.path = Path(path)
        self.w, self.h = info.width, info.height
        whole = start == 0 and count >= info.frames
        cmd = [_ffmpeg(), "-v", "error", "-y", "-nostdin",
               "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{self.w}x{self.h}",
               "-r", info.fps_text, "-i", "-"]
        if info.audio_codec:
            if start:
                cmd += ["-ss", f"{start / info.fps:.6f}"]
            cmd += ["-t", f"{count / info.fps:.6f}", "-i", str(source),
                    "-map", "0:v:0", "-map", "1:a:0"]
        vf = f"scale=out_color_matrix={info.matrix}:out_range={info.range}"
        if codec == "prores":
            cmd += ["-vf", vf + ",format=yuv422p10le", "-c:v", "prores_ks",
                    "-profile:v", "3", "-vendor", "apl0"]
            audio = ["-c:a", "copy"] if whole else ["-c:a", "pcm_s24le"]
        else:
            pix = "yuv420p10le" if "10" in info.pix_fmt else "yuv420p"
            cmd += ["-vf", vf + f",format={pix}", "-c:v", "libx264", "-crf", str(int(crf)),
                    "-preset", "slow", "-movflags", "+faststart"]
            audio = (["-c:a", "copy"] if whole and info.audio_codec in _MP4_AUDIO
                     else ["-c:a", "aac", "-b:a", "320k"])
        if info.audio_codec:
            cmd += audio
        tag_flags = {"color_space": "-colorspace", "color_primaries": "-color_primaries",
                     "color_transfer": "-color_trc"}
        for key, flag in tag_flags.items():
            if key in info.tags:
                cmd += [flag, info.tags[key]]
        cmd += ["-color_range", info.range, str(self.path)]
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        self.written = 0

    def write(self, frame: np.ndarray):
        if frame.shape != (self.h, self.w, 3):
            raise ValueError(f"frame is {frame.shape}, writer expects {(self.h, self.w, 3)}")
        self._proc.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())
        self.written += 1

    def close(self):
        self._proc.stdin.close()
        err = self._proc.stderr.read().decode(errors="replace")
        self._proc.stderr.close()
        if self._proc.wait() != 0:
            raise RuntimeError(f"ffmpeg failed writing {self.path}: {err.strip()}")

    def abort(self):
        if self._proc.poll() is None:
            self._proc.kill()
        self._proc.wait()


# ----------------------------------------------------------------------------
# Masks
# ----------------------------------------------------------------------------

def _is_video(path: Path) -> bool:
    try:
        from video_utils import is_video_file
        return bool(is_video_file(path))
    except Exception:
        return Path(path).suffix.lower() in {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}


def rect_to_pixels(rect: Sequence[float], width: int, height: int) -> Rect:
    """A normalised box (x0, y0, x1, y1 in 0-1) in source pixels, clamped and ordered."""
    if len(rect) != 4:
        raise ValueError(f"inpaint_rect needs four numbers (x0, y0, x1, y1), got {rect!r}")
    x0, y0, x1, y1 = (float(v) for v in rect)
    x0, x1 = sorted((min(max(x0, 0.0), 1.0), min(max(x1, 0.0), 1.0)))
    y0, y1 = sorted((min(max(y0, 0.0), 1.0), min(max(y1, 0.0), 1.0)))
    px = (int(math.floor(x0 * width)), int(math.floor(y0 * height)),
          int(math.ceil(x1 * width)), int(math.ceil(y1 * height)))
    if px[2] - px[0] < 1 or px[3] - px[1] < 1:
        raise ValueError("inpaint_rect is empty")
    return px


def dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    """Grow a 0/255 mask by `radius` px (square kernel, like a max-pool)."""
    if radius <= 0 or not mask.any():
        return mask
    import cv2
    kernel = np.ones((2 * radius + 1, 2 * radius + 1), np.uint8)
    return cv2.dilate(mask, kernel)


class MaskSource:
    """The repaint mask for each frame, at source size, 0 or 255.

    Built from any of: a box (`rect`, normalised), a still image (the same
    mask every frame), a mask video (frame for frame). They are unioned.
    White (>= 128) repaints. `dilate` grows the result.
    """

    def __init__(self, info: SourceInfo, rect: Optional[Sequence[float]] = None,
                 path: Optional[Path] = None, dilate_px: int = DEFAULT_DILATE):
        self.info = info
        self.dilate_px = int(max(0, dilate_px))
        static = np.zeros((info.height, info.width), np.uint8)
        if rect is not None:
            x0, y0, x1, y1 = rect_to_pixels(rect, info.width, info.height)
            static[y0:y1, x0:x1] = 255
        self.video_path: Optional[Path] = None
        if path:
            path = Path(path)
            if not path.exists():
                raise ValueError(f"Mask not found: {path}")
            if _is_video(path):
                self.video_path = path
            else:
                img = Image.open(path)
                if img.mode in ("RGBA", "LA") and img.getextrema()[-1][0] < 255:
                    # A cut-out PNG: the painted (opaque) part is the mask.
                    img = img.getchannel("A")
                img = img.convert("L").resize((info.width, info.height), Image.NEAREST)
                static = np.maximum(static, np.where(np.asarray(img) >= 128, 255, 0).astype(np.uint8))
        if rect is None and path is None:
            raise ValueError("Inpainting needs a mask: a box, a mask image or a mask video")
        self._static = static
        self._static_dilated = dilate(static, self.dilate_px)

    @property
    def is_static(self) -> bool:
        return self.video_path is None

    def frames(self, start: int, count: int) -> Iterator[np.ndarray]:
        """The dilated mask of each frame in [start, start + count)."""
        if self.is_static:
            for _ in range(count):
                yield self._static_dilated
            return
        reader = FrameReader(self.video_path, probe(self.video_path), start=start,
                             count=count, gray=True, size=(self.info.width, self.info.height))
        try:
            for i in range(count):
                m = reader.read()
                if m is None:
                    raise ValueError(
                        f"The mask video ends at frame {start + i}, before the source "
                        f"({self.info.frames} frames); they must be the same length")
                m = np.where(m >= 128, 255, 0).astype(np.uint8)
                if self._static.any():
                    m = np.maximum(m, self._static)
                yield dilate(m, self.dilate_px)
        finally:
            reader.close()

    def bbox(self, start: int, count: int) -> Optional[Rect]:
        """The box around every frame's mask in the range, or None if all empty."""
        if self.is_static:
            return mask_bbox(self._static_dilated)
        box = None
        for m in self.frames(start, count):
            box = union_box(box, mask_bbox(m))
        return box


def mask_bbox(mask: np.ndarray) -> Optional[Rect]:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def union_box(a: Optional[Rect], b: Optional[Rect]) -> Optional[Rect]:
    if a is None:
        return b
    if b is None:
        return a
    return min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])


# ----------------------------------------------------------------------------
# Planning
# ----------------------------------------------------------------------------

def crop_box(bbox: Rect, width: int, height: int, context: int,
             max_aspect: float = MAX_CROP_ASPECT) -> Rect:
    """The part of the frame the model sees: the mask's box plus `context`
    px of scene on every side, grown on its short side to at most
    `max_aspect`, and kept inside the frame (shifted, not shrunk, at edges)."""
    x0, y0, x1, y1 = bbox
    x0, y0 = x0 - context, y0 - context
    x1, y1 = x1 + context, y1 + context

    def fit(lo, hi, size, limit):
        """Grow [lo, hi) to `size` around its centre, then slide it into [0, limit)."""
        size = min(int(math.ceil(size)), limit)
        centre = (lo + hi) / 2
        lo = int(round(centre - size / 2))
        lo = min(max(lo, 0), limit - size)
        return lo, lo + size

    w, h = x1 - x0, y1 - y0
    w, h = max(w, math.ceil(h / max_aspect)), max(h, math.ceil(w / max_aspect))
    x0, x1 = fit(x0, x1, max(w, 1), width)
    y0, y1 = fit(y0, y1, max(h, 1), height)
    return x0, y0, x1, y1


def generation_size(crop_w: int, crop_h: int, grid: int, max_pixels: int,
                    min_pixels: int) -> Tuple[int, int]:
    """The size the model runs at: the crop's aspect, scaled into
    [min_pixels, max_pixels] (no scaling when it is already inside), on the
    model's grid. The few-pixel aspect change from snapping is undone when
    the result is scaled back to the crop."""
    area = crop_w * crop_h
    scale = 1.0
    if area > max_pixels:
        scale = math.sqrt(max_pixels / area)
    elif area < min_pixels:
        scale = math.sqrt(min_pixels / area)
    w = max(grid, int(round(crop_w * scale / grid)) * grid)
    h = max(grid, int(round(crop_h * scale / grid)) * grid)
    # Rounding can tip a budget-limited size over the budget.
    while w * h > max_pixels and (w > grid or h > grid):
        if w >= h and w > grid:
            w -= grid
        elif h > grid:
            h -= grid
    return w, h


@dataclass(frozen=True)
class Window:
    start: int       # first frame, as an index into the processed range
    length: int      # frames the model generates (on the model's lattice)
    carry: int       # leading frames that overlap the previous window
    real: int        # frames that exist in the source (the rest is padding)


def lattice_up(n: int, factor: int, remainder: int) -> int:
    """Smallest factor*k + remainder that is >= n."""
    k = max(0, math.ceil((n - remainder) / factor))
    return factor * k + remainder


def plan_windows(total: int, window: int, overlap: int,
                 factor: int, remainder: int, min_length: int = 1) -> List[Window]:
    """Cover `total` frames with lattice-length windows overlapping by `overlap`.

    Every window is `window` frames (already on the lattice) except a clip
    shorter than one window, which gets the shortest lattice length that holds
    it. The last window is padded past the end of the clip rather than
    shortened, so it keeps the same overlap; `real` says how much of it is
    footage.
    """
    if total <= 0:
        raise ValueError("Nothing to inpaint: the range has no frames")
    window = lattice_up(window, factor, remainder)
    if total <= window:
        length = lattice_up(max(total, min_length), factor, remainder)
        return [Window(0, length, 0, total)]
    overlap = int(min(max(overlap, 0), window - 1))
    stride = window - overlap
    windows, start = [], 0
    while True:
        carry = overlap if windows else 0
        real = min(window, total - start)
        windows.append(Window(start, window, carry, real))
        if start + window >= total:
            return windows
        start += stride


# ----------------------------------------------------------------------------
# Compositing
# ----------------------------------------------------------------------------

def laplacian_blend(base: np.ndarray, top: np.ndarray, alpha: np.ndarray,
                    hole: Optional[np.ndarray] = None,
                    levels: int = BLEND_LEVELS) -> np.ndarray:
    """Blend `top` over `base` where `alpha` (0-1 float, HxW) is high, band by
    band, so a brightness difference between the two dissolves over a wide
    area while edges stay sharp.

    `hole` (bool HxW) is where `top` must win outright at every band. A plain
    Gaussian pyramid of a thin mask — a subtitle band is a few dozen pixels
    tall — fades to well under 1 at the coarse levels, which lets the base's
    low frequencies (the subtitles' brightness) back in as a ghost. The hole
    is carried down each level by max-pooling instead, so it stays fully
    covered at every scale.
    """
    import cv2
    h, w = base.shape[:2]
    levels = max(1, min(levels, int(math.log2(max(2, min(h, w)))) - 2))
    a = base.astype(np.float32)
    b = top.astype(np.float32)
    m = alpha.astype(np.float32)
    hard = None if hole is None else hole.astype(np.uint8)
    kernel = np.ones((3, 3), np.uint8)

    ga, gb, gm = [a], [b], [m]
    for _ in range(levels):
        ga.append(cv2.pyrDown(ga[-1]))
        gb.append(cv2.pyrDown(gb[-1]))
        down = cv2.pyrDown(gm[-1])
        if hard is not None:
            size = (down.shape[1], down.shape[0])
            hard = cv2.resize(cv2.dilate(hard, kernel), size, interpolation=cv2.INTER_NEAREST)
            down = np.maximum(down, hard.astype(np.float32))
        gm.append(down)
    gm = [g[..., None] for g in gm]

    out = ga[-1] * (1 - gm[-1]) + gb[-1] * gm[-1]
    for i in range(levels - 1, -1, -1):
        size = (ga[i].shape[1], ga[i].shape[0])
        la = ga[i] - cv2.pyrUp(ga[i + 1], dstsize=size)
        lb = gb[i] - cv2.pyrUp(gb[i + 1], dstsize=size)
        out = cv2.pyrUp(out, dstsize=size) + la * (1 - gm[i]) + lb * gm[i]
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


def composite(source: np.ndarray, generated_crop: np.ndarray, mask: np.ndarray,
              box: Rect, blend_px: int) -> np.ndarray:
    """The source frame with the generated crop blended in through the mask.

    The blend region is the (already dilated) mask grown by `blend_px` and
    softened. The Laplacian blend's coarse bands reach well past that — that
    is how it hides a brightness step — so its result is itself faded back
    to the source over a second `blend_px`: beyond the mask plus about
    1.5 × blend_px the frame is the source's own pixels, exactly.
    """
    x0, y0, x1, y1 = box
    m = mask[y0:y1, x0:x1]
    if not m.any():
        return source
    import cv2
    alpha = dilate(m, max(0, blend_px // 2)).astype(np.float32) / 255.0
    limit = dilate(m, max(0, blend_px)).astype(np.float32) / 255.0
    if blend_px > 0:
        k = 2 * max(1, blend_px // 2) + 1
        alpha = np.maximum(alpha, cv2.GaussianBlur(alpha, (k, k), 0))
        limit = np.maximum(limit, cv2.GaussianBlur(limit, (k, k), 0))
    src = source[y0:y1, x0:x1]
    blended = laplacian_blend(src, generated_crop, alpha, hole=m > 0).astype(np.float32)
    lim = limit[..., None]
    out = source.copy()
    out[y0:y1, x0:x1] = np.clip(src * (1 - lim) + blended * lim + 0.5, 0, 255).astype(np.uint8)
    return out


def to_model(frame: np.ndarray, box: Rect, size: Tuple[int, int]) -> Image.Image:
    x0, y0, x1, y1 = box
    img = Image.fromarray(frame[y0:y1, x0:x1])
    return img if img.size == size else img.resize(size, Image.LANCZOS)


def mask_to_model(mask: np.ndarray, box: Rect, size: Tuple[int, int]) -> np.ndarray:
    """Mask cropped and scaled to the model size; any coverage counts as hole."""
    x0, y0, x1, y1 = box
    img = Image.fromarray(mask[y0:y1, x0:x1])
    if img.size != size:
        img = img.resize(size, Image.BILINEAR)
    return np.where(np.asarray(img) > 0, 255, 0).astype(np.uint8)


def fill_hole(frame: Image.Image, mask: np.ndarray, color: Tuple[int, int, int]) -> Image.Image:
    """The frame with its hole painted a flat colour (LTX green, VACE grey)."""
    arr = np.asarray(frame.convert("RGB")).copy()
    arr[mask > 0] = color
    return Image.fromarray(arr)


# ----------------------------------------------------------------------------
# The job
# ----------------------------------------------------------------------------

@dataclass
class ModelWindow:
    """One window as the model sees it, all at the generation size.

    `frames` are the source crops; `masks` the hole (255 = repaint) per
    frame; the first `carry` frames are finished output from the previous
    window (their masks are cleared: they are context, not holes).
    """
    frames: List[Image.Image]
    masks: List[np.ndarray]
    carry: int
    index: int
    count: int


@dataclass(frozen=True)
class Settings:
    rect: Optional[Tuple[float, float, float, float]] = None
    mask_path: Optional[Path] = None
    dilate: int = DEFAULT_DILATE
    blend: int = DEFAULT_BLEND
    crop: bool = True
    context: int = DEFAULT_CONTEXT
    start_seconds: float = 0.0
    seconds: Optional[float] = None       # None = to the end
    window_frames: Optional[int] = None   # None = from the model's budget
    overlap: Optional[int] = None
    codec: str = "h264"
    # Scale a small crop up to the model's full pixel budget rather than its
    # minimum. Slower, but a thin hole gets real detail: LTX two-stage runs its
    # first pass at half size, where a 512-high crop leaves the hole ~100px.
    upscale: bool = True


@dataclass(frozen=True)
class ModelLimits:
    """What the runner's model wants: grids, budgets and default windowing."""
    grid: int
    frame_factor: int
    frame_remainder: int
    max_pixels: int
    min_pixels: int
    # Frames × pixels one window may hold, and the window length bounds.
    token_budget: int
    min_window: int
    max_window: int
    overlap: int


@dataclass
class Plan:
    info: SourceInfo
    start: int
    count: int
    box: Rect
    size: Tuple[int, int]
    windows: List[Window]

    def describe(self) -> List[str]:
        x0, y0, x1, y1 = self.box
        info = self.info
        return [
            f"source {info.width}x{info.height} @{info.fps:.3f}fps, frames "
            f"{self.start}-{self.start + self.count - 1} of {info.frames}",
            f"crop {x1 - x0}x{y1 - y0} at ({x0},{y0}) → model {self.size[0]}x{self.size[1]}",
            f"{len(self.windows)} window(s) of {self.windows[0].length} frames, "
            f"overlap {self.windows[1].carry if len(self.windows) > 1 else 0}",
        ]


def make_plan(source: Path, settings: Settings, limits: ModelLimits,
              masks: Optional[MaskSource] = None) -> Tuple[Plan, MaskSource]:
    info = probe(source)
    if info.frames <= 0:
        raise ValueError(f"{source} has no frames")
    start = max(0, int(round((settings.start_seconds or 0) * info.fps)))
    if start >= info.frames:
        raise ValueError(f"Start ({settings.start_seconds}s) is past the end of the clip")
    count = info.frames - start
    if settings.seconds:
        count = min(count, max(1, int(round(settings.seconds * info.fps))))

    masks = masks or MaskSource(info, settings.rect, settings.mask_path, settings.dilate)
    bbox = masks.bbox(start, count)
    if bbox is None:
        raise ValueError("The mask is empty over the chosen range: nothing to inpaint")

    box = (crop_box(bbox, info.width, info.height, settings.context)
           if settings.crop else (0, 0, info.width, info.height))
    floor = limits.max_pixels if settings.upscale and settings.crop else limits.min_pixels
    size = generation_size(box[2] - box[0], box[3] - box[1], limits.grid,
                           limits.max_pixels, floor)

    window = settings.window_frames
    if not window:
        window = limits.token_budget // (size[0] * size[1])
    window = min(max(int(window), limits.min_window), limits.max_window)
    window = lattice_up(window, limits.frame_factor, limits.frame_remainder)
    if window > limits.max_window:
        window -= limits.frame_factor
    overlap = limits.overlap if settings.overlap is None else int(settings.overlap)
    windows = plan_windows(count, window, overlap, limits.frame_factor, limits.frame_remainder,
                           min_length=limits.min_window)
    return Plan(info, start, count, box, size, windows), masks


WindowFn = Callable[[ModelWindow], List[Image.Image]]


class _Tee:
    """Several writers fed the same frames."""

    def __init__(self, writers: List[FrameWriter]):
        self.writers = writers

    @property
    def written(self) -> int:
        return self.writers[0].written

    def write(self, frame: np.ndarray):
        for w in self.writers:
            w.write(frame)

    def close(self):
        for w in self.writers:
            w.close()

    def abort(self):
        for w in self.writers:
            w.abort()


def run(source: Path, output_path: Path, settings: Settings, plan: Plan,
        masks: MaskSource, generate_window: WindowFn,
        log: Callable[[str], None] = print,
        progress: Optional[Callable[[int, int], None]] = None) -> Dict[str, object]:
    """Inpaint the planned range and write it, with the source's audio, to output_path.

    Frames stream: at most one window of source frames (plus the overlap)
    is in memory at a time. Each window's generated frames are composited at
    full resolution; the last `overlap` composited frames are held back and
    crossfaded with the next window's first frames before they are written.
    """
    info = plan.info
    reader = FrameReader(source, info, start=plan.start, count=plan.count)
    mask_iter = masks.frames(plan.start, plan.count)
    # The mp4 is always written (it is what the app previews and keeps in
    # history); a ProRes master is written alongside it from the same frames.
    writer = _Tee([FrameWriter(output_path, info, source, plan.start, plan.count, codec="h264")]
                  + ([FrameWriter(prores_path(output_path), info, source, plan.start,
                                  plan.count, codec="prores")]
                     if settings.codec == "prores" else []))

    src_buf: List[np.ndarray] = []     # source frames from the current window's start
    mask_buf: List[np.ndarray] = []
    held: List[np.ndarray] = []        # composited frames awaiting the crossfade
    pos = 0                            # index (in the range) of src_buf[0]
    generated = skipped = 0
    try:
        for wi, win in enumerate(plan.windows):
            # Drop what the previous window used up, read what this one needs.
            drop = win.start - pos
            del src_buf[:drop], mask_buf[:drop]
            pos = win.start
            while len(src_buf) < win.real:
                frame = reader.read()
                if frame is None:
                    raise ValueError(f"The source ended early, at frame {plan.start + pos + len(src_buf)}")
                src_buf.append(frame)
                mask_buf.append(next(mask_iter))

            frames = src_buf[:win.real]
            fmasks = mask_buf[:win.real]
            new_part = fmasks[win.carry:]
            if not any(m.any() for m in new_part):
                out = list(frames)
                skipped += 1
                log(f"  Window {wi + 1}/{len(plan.windows)}: no mask — source kept")
            else:
                model_frames = [to_model(f, plan.box, plan.size) for f in frames]
                model_masks = [mask_to_model(m, plan.box, plan.size) for m in fmasks]
                # The overlap is context: the previous window's finished frames,
                # nothing to repaint.
                for i in range(min(win.carry, len(held))):
                    model_frames[i] = to_model(held[i], plan.box, plan.size)
                    model_masks[i] = np.zeros_like(model_masks[i])
                # Pad a short last window with its final frame.
                while len(model_frames) < win.length:
                    model_frames.append(model_frames[-1])
                    model_masks.append(model_masks[-1])
                log(f"  Window {wi + 1}/{len(plan.windows)}: frames "
                    f"{plan.start + win.start}-{plan.start + win.start + win.real - 1}"
                    f"{f' ({win.carry} carried)' if win.carry else ''}")
                result = generate_window(ModelWindow(
                    model_frames, model_masks, win.carry, wi, len(plan.windows)))
                if len(result) < win.real:
                    raise RuntimeError(f"model returned {len(result)} frames for a {win.real}-frame window")
                x0, y0, x1, y1 = plan.box
                out = []
                for i in range(win.real):
                    crop = result[i].convert("RGB")
                    if crop.size != (x1 - x0, y1 - y0):
                        crop = crop.resize((x1 - x0, y1 - y0), Image.LANCZOS)
                    out.append(composite(frames[i], np.asarray(crop), fmasks[i],
                                         plan.box, settings.blend))
                generated += 1

            # Crossfade the overlap with what the previous window left held.
            n = min(win.carry, len(held))
            for i in range(n):
                t = (i + 1) / (n + 1)
                mixed = (held[i].astype(np.float32) * (1 - t) + out[i].astype(np.float32) * t)
                writer.write(np.clip(mixed + 0.5, 0, 255).astype(np.uint8))
            out = out[n:]
            nxt = plan.windows[wi + 1] if wi + 1 < len(plan.windows) else None
            keep = nxt.carry if nxt else 0
            for frame in out[:len(out) - keep]:
                writer.write(frame)
            held = out[len(out) - keep:] if keep else []
            if progress:
                progress(wi + 1, len(plan.windows))
        for frame in held:
            writer.write(frame)
        writer.close()
    except BaseException:
        writer.abort()
        raise
    finally:
        reader.close()
        mask_iter.close()

    if writer.written != plan.count:
        raise RuntimeError(f"wrote {writer.written} frames, expected {plan.count}")
    return {"windows": len(plan.windows), "generated": generated, "skipped": skipped,
            "frames": plan.count,
            "prores": str(prores_path(output_path)) if settings.codec == "prores" else None}


def settings_from(spec: Dict[str, object]) -> Settings:
    """Settings from a request's `video_inpaint` dict (None values = defaults)."""
    def num(key, default, cast=float):
        value = spec.get(key)
        return default if value is None else cast(value)

    rect = spec.get("rect")
    codec = str(spec.get("codec") or "h264").lower()
    if codec not in ("h264", "prores"):
        raise ValueError(f"inpaint codec must be h264 or prores, got {codec!r}")
    return Settings(
        rect=tuple(float(v) for v in rect) if rect else None,
        mask_path=Path(spec["mask_path"]) if spec.get("mask_path") else None,
        dilate=num("dilate", DEFAULT_DILATE, int),
        blend=num("blend", DEFAULT_BLEND, int),
        crop=bool(spec.get("crop", True)),
        context=num("context", DEFAULT_CONTEXT, int),
        start_seconds=num("start_seconds", 0.0),
        seconds=num("seconds", None) or None,
        window_frames=num("window_frames", None, int) or None,
        overlap=num("overlap", None, int),
        codec=codec,
        upscale=bool(spec.get("upscale", True)),
    )


def prores_path(output_path: Path) -> Path:
    """Where the ProRes master goes when one is asked for: beside the mp4."""
    return Path(output_path).with_suffix(".mov")
