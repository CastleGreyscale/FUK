# core/preprocessors/normals.py
"""
Surface Normal Map Preprocessor

Two methods:
- lotus (default): Lotus-D predicts normals from the image directly, in one
  deterministic pass (see lotus_normals.py).
- from_depth: normals derived from Depth-Anything-3 depth by unprojecting it
  through an assumed pinhole camera. Kept for comparison and for shots where
  normals must agree exactly with the depth pass.

Single images go through process(). Video goes through process_video_normals(),
which dispatches on the method. Depth-derived video works from the depth
layer's temporally aligned clip buffer rather than re-estimating depth frame by
frame — per-frame estimation gave every frame its own Z scale, and the
focal-length factor in the normal formula turned that into flicker. Lotus runs
per frame; both then go through the same motion-aware temporal filter.

Good for:
- Relighting in comp
- Material/surface detail
- 3D reconstruction
- ControlNet normal conditioning
"""

import json
import math
import shutil
import tempfile
from pathlib import Path
from typing import Dict, Any, Optional, Literal, Callable, Tuple
from enum import Enum
from collections import deque

import cv2
import numpy as np

from .base import BasePreprocessor
from .depth import DepthPreprocessor, DepthModel
from . import lotus_normals
from core.video_utils import get_video_info, assemble_video, extract_frames


class NormalsMethod(str, Enum):
    """Available normal estimation methods"""
    LOTUS = "lotus"              # Lotus-D, predicted from the image (default)
    FROM_DEPTH = "from_depth"    # Derive from depth map


DEFAULT_NORMALS_METHOD = NormalsMethod.LOTUS


def resolve_normals_method(name: Optional[str]) -> NormalsMethod:
    """
    Method name from a request, project or config -> NormalsMethod.

    Unset means the default (Lotus). So does 'depth_gradient': it was the
    config template's value from before there was a choice, so a config that
    still has it never chose depth-derived normals. Only an explicit
    'from_depth' selects them. Anything else is a retired method (DSINE and
    friends) and gets the default, with a note in the log.
    """
    if name in (None, "", "depth_gradient"):
        return DEFAULT_NORMALS_METHOD
    if name == NormalsMethod.FROM_DEPTH.value:
        return NormalsMethod.FROM_DEPTH
    if name == NormalsMethod.LOTUS.value:
        return NormalsMethod.LOTUS
    print(f"[Normals] Method '{name}' is no longer available; using {DEFAULT_NORMALS_METHOD.value}")
    return DEFAULT_NORMALS_METHOD


class NormalsPreprocessor(BasePreprocessor):
    """Surface normal map estimation: Lotus-D, or derived from DA3 depth."""

    def __init__(
        self,
        method: NormalsMethod = DEFAULT_NORMALS_METHOD,
        depth_model: DepthModel = DepthModel.DA3_MONO_LARGE,
        config_path: Optional[Path] = None
    ):
        super().__init__(config_path)
        self.method = resolve_normals_method(getattr(method, "value", method))
        self.depth_model = depth_model
        self._depth_processor: Optional[DepthPreprocessor] = None
        self._lotus: Optional[lotus_normals.LotusNormals] = None
        detail = "Lotus-D" if self.method == NormalsMethod.LOTUS else f"from_depth ({depth_model.value})"
        print(f"Normals preprocessor initialized: {detail} on {self.device}")

    def _initialize(self):
        if self.method == NormalsMethod.LOTUS:
            self._lotus = lotus_normals.LotusNormals(device=str(self.device))
            self._lotus.load()
        else:
            self._depth_processor = DepthPreprocessor(
                model_type=self.depth_model,
                config_path=self.config_path
            )

    # ========================================================================
    # Single image
    # ========================================================================

    def process(
        self,
        image_path: Path,
        output_path: Path,
        space: Literal["tangent", "world", "object"] = "tangent",
        flip_y: bool = False,
        flip_x: bool = False,
        intensity: float = 1.0,
        exact_output: bool = False,
        fov_deg: float = 60.0,
        near_ratio: float = 0.10,
        edge_aware: bool = True,
        denoise: float = 0.05,
        edge_gamma: float = 0.05,
        process_res: int = lotus_normals.DEFAULT_PROCESS_RES,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Estimate surface normals for one image.

        Args:
            image_path: Input image
            output_path: Where to save result
            space: Normal space ('tangent', 'world', 'object') — recorded only
            flip_y: Flip Y component (for different engine conventions)
            flip_x: Flip X component
            intensity: Relief strength. 1.0 is as estimated; higher exaggerates.
            exact_output: If True, write to exact output_path (for video frames)
            process_res: Lotus only. Longest edge to run the model at.
            fov_deg: from_depth only. Assumed camera field-of-view in degrees
                     (default 60); sets the focal length that converts pixel
                     gradients to slope.
            near_ratio: from_depth only. Near distance / scene depth span;
                        smaller = deeper scene = stronger relief.
            edge_aware: from_depth only. Suppress silhouette bevels.
            denoise: from_depth only. Bilateral range sigma as a fraction of
                     the depth span (default 0.05). 0 disables.
            edge_gamma: from_depth only. Relative depth jump treated as an
                        occlusion boundary.

        Returns:
            Dict with output_path, metadata, and raw_normals (float32 [-1, 1])
        """
        normals = self.get_raw_normals(
            image_path,
            intensity=intensity, fov_deg=fov_deg, near_ratio=near_ratio,
            edge_aware=edge_aware, denoise=denoise, edge_gamma=edge_gamma,
            process_res=process_res,
        )
        normals = self._apply_flips(normals, flip_x, flip_y)

        params = {
            'method': 'normals',
            'estimation': self.method.value,
            'space': space,
            'flip_y': flip_y,
            'flip_x': flip_x,
            'intensity': intensity,
        }
        if self.method == NormalsMethod.LOTUS:
            params.update({'model': lotus_normals.REPO, 'process_res': int(process_res)})
        else:
            params.update({
                'depth_model': self.depth_model.value,
                'fov_deg': fov_deg,
                'near_ratio': near_ratio,
                'edge_aware': edge_aware,
                'denoise': denoise,
                'edge_gamma': edge_gamma,
            })
        final_output = self._make_unique_path(output_path, params, exact_output=exact_output)
        cv2.imwrite(str(final_output), self.encode_bgr(normals))

        return {
            "output_path": str(final_output),
            "method": "normals",
            "estimation": self.method.value,
            "parameters": params,
            "raw_normals": normals,  # float32 [-1, 1] for lossless EXR export
        }

    def get_raw_normals(
        self,
        image_path: Path,
        intensity: float = 1.0,
        fov_deg: float = 60.0,
        near_ratio: float = 0.10,
        edge_aware: bool = True,
        denoise: float = 0.05,
        edge_gamma: float = 0.05,
        process_res: int = lotus_normals.DEFAULT_PROCESS_RES,
        **_ignored,
    ) -> np.ndarray:
        """Raw normals at image resolution, float32 [-1, 1] (no flips applied)."""
        self._ensure_initialized()
        image = self.load_image_bgr(image_path)
        if self.method == NormalsMethod.LOTUS:
            normals = self._lotus.predict(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), process_res)
            return self._apply_intensity(normals, intensity)
        depth, is_metric = self._depth_processor.get_depth_z(image_path, native=True)
        normals = self.normals_from_z(
            self._depth_at_working_res(depth, image.shape[:2]), is_metric,
            intensity=intensity, fov_deg=fov_deg, near_ratio=near_ratio,
            edge_aware=edge_aware, denoise=denoise, edge_gamma=edge_gamma,
        )
        return self._upsample_normals(normals, image.shape[:2])

    # ========================================================================
    # Video
    # ========================================================================

    def process_video_normals(
        self,
        video_path: Path,
        output_path: Path,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Normals for a whole clip with this preprocessor's method.

        Lotus runs per frame (process_video_lotus); from_depth works from one
        temporally aligned depth pass (process_video_from_depth). Both take the
        same keyword arguments and each ignores the other's; both return the
        same result shape and write the raw buffer where EXR export looks.
        """
        if self.method == NormalsMethod.LOTUS:
            return self.process_video_lotus(video_path, output_path, **kwargs)
        return self.process_video_from_depth(video_path, output_path, **kwargs)

    def process_video_lotus(
        self,
        video_path: Path,
        output_path: Path,
        output_mode: str = "mp4",
        flip_y: bool = False,
        flip_x: bool = False,
        intensity: float = 1.0,
        process_res: int = lotus_normals.DEFAULT_PROCESS_RES,
        depth_kwargs: Optional[Dict[str, Any]] = None,
        temporal_smooth: Optional[int] = None,
        progress_callback: Optional[Callable[[float, str], None]] = None,
        **_ignored,
    ) -> Dict[str, Any]:
        """
        Lotus normals for a whole clip, one deterministic pass per frame.

        Args:
            temporal_smooth: Motion-aware temporal filter window (None = the
                          Layers tab's shared setting in depth_kwargs, 0/1 =
                          off). Lotus is deterministic per frame, but separate
                          frames still differ slightly; the filter averages
                          still pixels only, so motion doesn't ghost.
            Other args: as process_video_from_depth() / process().
        """
        video_path = Path(video_path)
        output_path, raw_path, _work_dir = self._video_output_paths(output_path, output_mode)
        info = get_video_info(video_path)
        out_w, out_h = info["width"], info["height"]
        if temporal_smooth is None:
            temporal_smooth = int((depth_kwargs or {}).get("temporal_smooth", 0) or 0)

        def report(p, msg):
            if progress_callback:
                progress_callback(p, msg)

        self._ensure_initialized()
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            report(0.0, "Extracting frames for normals...")
            frame_paths = extract_frames(video_path, td / "src")
            if not frame_paths:
                raise RuntimeError(f"No frames could be read from {video_path}")
            print(f"[Normals] Lotus normals for {len(frame_paths)} frames at {process_res}px "
                  f"(output {out_w}x{out_h})")

            def frame_normals(i: int) -> np.ndarray:
                bgr = cv2.imread(str(frame_paths[i]), cv2.IMREAD_COLOR)
                if bgr is None:
                    raise RuntimeError(f"Could not read frame {frame_paths[i]}")
                if bgr.shape[:2] != (out_h, out_w):
                    bgr = cv2.resize(bgr, (out_w, out_h), interpolation=cv2.INTER_AREA)
                n = self._lotus.predict(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), process_res)
                n = self._apply_intensity(n, intensity)
                return self._apply_flips(n, flip_x, flip_y)

            try:
                self._write_video_normals(
                    video_path, output_path, raw_path, output_mode, info["fps"],
                    len(frame_paths), (out_h, out_w), frame_normals, temporal_smooth,
                    report, (0.05, 0.95), td,
                )
            except Exception:
                raw_path.unlink(missing_ok=True)
                raise

        report(1.0, "Complete")
        return self._video_result(output_path, output_mode, len(frame_paths), info["fps"], raw_path)

    def process_video_from_depth(
        self,
        video_path: Path,
        output_path: Path,
        depth_raw_path: Optional[Path] = None,
        depth_kwargs: Optional[Dict[str, Any]] = None,
        output_mode: str = "mp4",
        flip_y: bool = False,
        flip_x: bool = False,
        intensity: float = 1.0,
        fov_deg: float = 60.0,
        near_ratio: float = 0.10,
        edge_aware: bool = True,
        denoise: float = 0.05,
        edge_gamma: float = 0.05,
        temporal_smooth: Optional[int] = None,
        progress_callback: Optional[Callable[[float, str], None]] = None,
        **_ignored,
    ) -> Dict[str, Any]:
        """
        Normals for a whole clip, derived from one temporally aligned depth pass.

        Args:
            video_path: Source clip (sets output size and fps)
            output_path: Normals MP4 (or a directory, for output_mode
                         'sequence'). The float buffer goes beside the MP4 as
                         <stem>_raw.npy (normals.mp4 -> normals_raw.npy), or
                         inside the sequence dir as normals_raw.npy — the
                         names EXR export looks for.
            output_mode: 'mp4' or 'sequence' 
            depth_raw_path: A depth_raw.npy from DepthPreprocessor.process_video
                            on this clip (true Z + .json sidecar). Reusing the
                            depth layer's buffer skips a second inference pass;
                            only pass one made with self.depth_model. None =
                            run depth here with depth_kwargs.
            depth_kwargs: Passed to DepthPreprocessor.process_video when depth
                          is computed here (temporal_align, temporal_smooth...).
            temporal_smooth: Motion-aware temporal filter window applied to the
                          finished normals (None = depth_kwargs' temporal_smooth,
                          0/1 = off). Filtering normals directly works far
                          better than relying on smoothed depth: most normal
                          flicker is the depth model's fine per-frame noise,
                          which the gradient amplifies after any depth filter.
            Other args: as process().
        """
        video_path = Path(video_path)
        output_path, raw_path, work_dir = self._video_output_paths(output_path, output_mode)

        info = get_video_info(video_path)
        fps = info["fps"]
        out_w, out_h = info["width"], info["height"]
        if temporal_smooth is None:
            temporal_smooth = int((depth_kwargs or {}).get("temporal_smooth", 0) or 0)

        def report(p, msg):
            if progress_callback:
                progress_callback(p, msg)

        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            own_depth_dir = None
            if depth_raw_path is None or not Path(depth_raw_path).exists():
                # Depth lives beside the output, not in td — a clip's float
                # buffer can be GBs and td may be tmpfs.
                own_depth_dir = Path(tempfile.mkdtemp(prefix=".normals_depth_", dir=work_dir))
                self._ensure_initialized()
                report(0.0, "Estimating depth for normals...")
                r = self._depth_processor.process_video(
                    video_path=video_path,
                    output_path=own_depth_dir / "depth.mp4",
                    output_mode="mp4",
                    progress_callback=(lambda p, m: report(p * 0.6, m)) if progress_callback else None,
                    **(depth_kwargs or {}),
                )
                depth_raw_path = Path(r["raw_data_path"])
                # Normals only need the depth buffer; free VRAM before the
                # (CPU-bound) normal pass.
                self._depth_processor.unload()
                self._depth_processor = None
                self._initialized = False

            try:
                depth_raw_path = Path(depth_raw_path)
                is_metric = False
                try:
                    meta = json.loads(depth_raw_path.with_suffix(".json").read_text())
                    is_metric = bool(meta.get("is_metric", False))
                except (OSError, ValueError):
                    pass

                z_all = np.load(str(depth_raw_path), mmap_mode="r")
                n_frames = z_all.shape[0]
                print(f"[Normals] Deriving normals for {n_frames} frames from {depth_raw_path.name} "
                      f"(depth {z_all.shape[2]}x{z_all.shape[1]} -> output {out_w}x{out_h})")

                def frame_normals(i: int) -> np.ndarray:
                    n = self.normals_from_z(
                        self._depth_at_working_res(np.asarray(z_all[i], dtype=np.float32), (out_h, out_w)),
                        is_metric,
                        intensity=intensity, fov_deg=fov_deg, near_ratio=near_ratio,
                        edge_aware=edge_aware, denoise=denoise, edge_gamma=edge_gamma,
                    )
                    n = self._upsample_normals(n, (out_h, out_w))
                    return self._apply_flips(n, flip_x, flip_y)

                self._write_video_normals(
                    video_path, output_path, raw_path, output_mode, fps,
                    n_frames, (out_h, out_w), frame_normals, temporal_smooth,
                    report, (0.6, 0.95), td,
                )
            except Exception:
                raw_path.unlink(missing_ok=True)
                raise
            finally:
                if own_depth_dir is not None:
                    shutil.rmtree(own_depth_dir, ignore_errors=True)

        report(1.0, "Complete")
        return self._video_result(output_path, output_mode, n_frames, fps, raw_path)

    @staticmethod
    def _video_output_paths(output_path: Path, output_mode: str) -> Tuple[Path, Path, Path]:
        """(output_path, raw_path, work_dir) for an MP4 or a frame sequence."""
        output_path = Path(output_path)
        if output_mode == "sequence":
            output_path.mkdir(parents=True, exist_ok=True)
            return output_path, output_path / "normals_raw.npy", output_path
        output_path = output_path.with_suffix(".mp4")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        return output_path, output_path.parent / f"{output_path.stem}_raw.npy", output_path.parent

    def _write_video_normals(
        self,
        video_path: Path,
        output_path: Path,
        raw_path: Path,
        output_mode: str,
        fps: float,
        n_frames: int,
        out_hw: Tuple[int, int],
        frame_normals: Callable[[int], np.ndarray],
        temporal_smooth: int,
        report: Callable[[float, str], None],
        progress_span: Tuple[float, float],
        td: Path,
    ) -> None:
        """
        Shared tail of both video methods: fill the raw float buffer frame by
        frame, temporally filter it, and write the PNGs and MP4/sequence.

        Frames are written to PNG straight away when there is no smoothing;
        with smoothing, the filter writes each one as it finishes it.
        """
        out_h, out_w = out_hw
        p0, p1 = progress_span
        smoothing = temporal_smooth > 1 and n_frames > 1
        # Leave room on the progress bar for the filter pass when it runs.
        p_end = p0 + (p1 - p0) * (0.6 if smoothing else 1.0)

        raw = np.lib.format.open_memmap(
            str(raw_path), mode="w+", dtype=np.float32, shape=(n_frames, out_h, out_w, 3)
        )
        frames_dir = td / "frames"
        frames_dir.mkdir()
        for i in range(n_frames):
            n = frame_normals(i)
            raw[i] = n
            if not smoothing:
                cv2.imwrite(str(frames_dir / f"frame_{i + 1:06d}.png"), self.encode_bgr(n))
            if (i + 1) % 10 == 0 or i + 1 == n_frames:
                report(p0 + (p_end - p0) * (i + 1) / n_frames, f"Normals frame {i + 1}/{n_frames}")

        if smoothing:
            report(p_end, "Temporal smoothing normals...")
            self._temporal_filter_normals(
                raw, video_path, temporal_smooth,
                on_frame=lambda i, n: cv2.imwrite(
                    str(frames_dir / f"frame_{i + 1:06d}.png"), self.encode_bgr(n)),
            )
        raw.flush()
        del raw

        if output_mode == "sequence":
            for fp in sorted(frames_dir.glob("frame_*.png")):
                shutil.move(str(fp), str(output_path / fp.name))
        else:
            assemble_video(frames_dir, output_path, fps)

    @staticmethod
    def _video_result(output_path: Path, output_mode: str, n_frames: int,
                      fps: float, raw_path: Path) -> Dict[str, Any]:
        result = {
            "output_path": str(output_path),
            "is_sequence": output_mode == "sequence",
            "frame_count": n_frames,
            "fps": fps,
            "raw_data_path": str(raw_path),
        }
        if output_mode == "sequence":
            frames = sorted(f.name for f in output_path.glob("frame_*.png"))
            result.update({"frames": frames, "first_frame": frames[0] if frames else None})
        return result

    # ========================================================================
    # Normal math
    # ========================================================================

    @staticmethod
    def encode_bgr(normals: np.ndarray) -> np.ndarray:
        """[-1, 1] float normals -> 8-bit BGR normal map (R=X, G=Y, B=Z)."""
        rgb = np.clip((normals + 1.0) * 127.5 + 0.5, 0, 255).astype(np.uint8)
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    @staticmethod
    def _apply_intensity(normals: np.ndarray, intensity: float) -> np.ndarray:
        """Scale X/Y and renormalise: >1 exaggerates relief, <1 flattens it."""
        if intensity == 1.0:
            return normals
        normals[:, :, :2] *= intensity
        normals /= np.sqrt((normals ** 2).sum(axis=2, keepdims=True)) + 1e-8
        return normals

    @staticmethod
    def _apply_flips(normals: np.ndarray, flip_x: bool, flip_y: bool) -> np.ndarray:
        if flip_x:
            normals[:, :, 0] = -normals[:, :, 0]
        if flip_y:
            normals[:, :, 1] = -normals[:, :, 1]
        return normals

    @staticmethod
    def _depth_at_working_res(depth: np.ndarray, out_hw: Tuple[int, int]) -> np.ndarray:
        """
        Depth at the resolution normals should be differentiated at: the
        model's native output, but never finer than the output.

        When the model ran below output size (a 2048px plate, DA3 at ~1280),
        differentiating native depth and upsampling the normals avoids the
        Lanczos ringing an upsampled depth would feed the f-scaled gradient.
        When it ran *above* output size (DA3 upscales small clips to its
        process_res), area-downsampling the depth first averages its noise
        away; differentiating at native res and shrinking afterwards measured
        noisier (1.82 vs 1.57 deg spatial on a 960px clip).
        """
        h, w = out_hw
        if depth.shape[0] > h and depth.shape[1] > w:
            return cv2.resize(depth, (w, h), interpolation=cv2.INTER_AREA)
        return depth

    @staticmethod
    def _temporal_filter_normals(
        raw: np.ndarray,
        video_path: Path,
        window: int,
        sigma: float = 6.0,
        weight_blur: float = 4.0,
        on_frame: Optional[Callable[[int, np.ndarray], None]] = None,
    ) -> None:
        """
        Motion-aware temporal smoothing of a normals buffer, in place.

        Same scheme as the depth filter: each pixel is a weighted spherical
        mean over the window, neighbours weighted by exp(-(dgrey/sigma)^2)
        where dgrey is the blurred source-frame difference — still pixels
        average, moving ones keep their own normal (no ghosting). On a static
        theatre shot this took frame-to-frame normal change on still pixels
        from 4.9 to 2.3 deg (window 5) and lowered spatial noise too.

        Reads the source clip in step with the buffer; a rolling deque holds
        the original normals + grey for the frames inside the window.
        """
        n, h, w, _ = raw.shape
        half = window // 2
        cap = cv2.VideoCapture(str(video_path))
        last_grey = None

        def next_grey():
            nonlocal last_grey
            ok, frame = cap.read()
            if ok:
                g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                if g.shape != (h, w):
                    g = cv2.resize(g, (w, h), interpolation=cv2.INTER_AREA)
                last_grey = cv2.GaussianBlur(g.astype(np.float32), (0, 0), 1.5)
            return last_grey

        inv_s2 = 1.0 / (sigma * sigma)
        buf: deque = deque()   # (index, normals, grey)
        try:
            for i in range(n):
                lo, hi = max(0, i - half), min(n - 1, i + half)
                while not buf or buf[-1][0] < hi:
                    j = buf[-1][0] + 1 if buf else 0
                    buf.append((j, np.array(raw[j], dtype=np.float32), next_grey()))
                while buf and buf[0][0] < lo:
                    buf.popleft()

                centre = next(item for item in buf if item[0] == i)
                acc = centre[1].copy()
                if len(buf) > 1 and centre[2] is not None:
                    # Renormalising at the end makes the total weight irrelevant
                    for j, n_j, g_j in buf:
                        if j == i or g_j is None:
                            continue
                        diff = cv2.GaussianBlur(np.abs(g_j - centre[2]), (0, 0), weight_blur)
                        wt = np.exp(-np.square(diff) * inv_s2)
                        acc += wt[..., None] * n_j
                    acc /= np.sqrt((acc ** 2).sum(axis=2, keepdims=True)) + 1e-8
                raw[i] = acc
                if on_frame is not None:
                    on_frame(i, acc)
        finally:
            cap.release()

    @staticmethod
    def _upsample_normals(normals: np.ndarray, size_hw: Tuple[int, int]) -> np.ndarray:
        """
        Resize normals to output size: bilinear per channel, then renormalise.

        Bilinear rather than Lanczos — Lanczos overshoots, and on unit vectors
        overshoot means directions that point nowhere near either neighbour.
        Renormalising afterwards is the spherical mean of the neighbours.
        """
        h, w = size_hw
        if normals.shape[:2] == (h, w):
            return normals
        interp = cv2.INTER_LINEAR if h >= normals.shape[0] else cv2.INTER_AREA
        out = cv2.resize(normals, (w, h), interpolation=interp)
        out /= np.sqrt((out ** 2).sum(axis=2, keepdims=True)) + 1e-8
        return out.astype(np.float32, copy=False)

    @staticmethod
    def _denoise_depth(z: np.ndarray, sigma: float, radius: int = 2) -> np.ndarray:
        """
        Bilateral filter on depth, to strip ringing without rounding silhouettes.

        The normal formula multiplies depth gradients by the focal length, so at
        1280px/60deg a slope of just 1/f = 0.0009 per pixel already tilts the
        normal 45 degrees. Depth models are nowhere near that clean at an object
        boundary: measured on a DA3 frame, depth deviates from its local median
        by 0.00012 on open surfaces but 0.0079 within a few pixels of a
        silhouette — sixty times noisier, and nine times past the point of
        saturating the normal. That ringing, not the depth step itself, is what
        renders as the speckled outline traced around every subject. It flips
        sign pixel to pixel as the sub-pixel edge position wanders along the
        contour, so it reads as dithered noise rather than as shading.

        Ringing and real geometry are far enough apart in amplitude that
        separating them is easy: the ringing sits near 0.008 while the depth
        step across the silhouette is ~0.5, so a range sigma anywhere in the
        middle keeps the cliff intact and flattens the wobble around it. The
        step comes out sharper than before, not softer, because the overshoot
        that used to straddle it is gone.

        Args:
            z:      depth, near = small
            sigma:  range sigma as a fraction of the scene's depth span.
                    Percentile span, not min/max — for a metric model one sky
                    pixel at 1000m would otherwise set the scale for everything.
            radius: spatial sigma in pixels; matches the gradient stencil so the
                    filter cleans exactly the support the gradient will read.
        """
        span = float(np.percentile(z, 99) - np.percentile(z, 1))
        if span <= 0 or sigma <= 0:
            return z
        return cv2.bilateralFilter(
            np.ascontiguousarray(z, dtype=np.float32), -1, sigma * span, float(radius)
        )

    @staticmethod
    def _one_sided_gradients(z: np.ndarray, radius: int = 2):
        """
        Per-pixel dZ/du and dZ/dv, taking whichever one-sided difference has the
        smaller magnitude.

        At an object silhouette one side of the pixel spans the depth jump while
        the other stays on the surface, so picking the smaller keeps the normal
        on the surface instead of smearing a rim along the boundary.

        The differences span `radius` pixels rather than one. A one-pixel stencil
        is the noisiest available, and the focal-length factor in the normal
        formula amplifies that noise into visible streaking on flat surfaces;
        radius=2 gives 5px support while staying one-sided, so it smooths
        without rounding off silhouettes.
        """
        r = max(1, int(radius))

        def axis(z, ax):
            fwd = np.empty_like(z)
            bwd = np.empty_like(z)
            if ax == 1:
                fwd[:, :-r] = (z[:, r:] - z[:, :-r]) / r
                fwd[:, -r:] = fwd[:, -r - 1:-r]
                bwd[:, r:] = fwd[:, :-r]
                bwd[:, :r] = fwd[:, r:r + 1]
            else:
                fwd[:-r, :] = (z[r:, :] - z[:-r, :]) / r
                fwd[-r:, :] = fwd[-r - 1:-r, :]
                bwd[r:, :] = fwd[:-r, :]
                bwd[:r, :] = fwd[r:r + 1, :]
            return np.where(np.abs(fwd) < np.abs(bwd), fwd, bwd)

        return axis(z, 1), axis(z, 0)

    @staticmethod
    def normals_from_z(
        depth: np.ndarray,
        is_metric: bool,
        intensity: float = 1.0,
        fov_deg: float = 60.0,
        near_ratio: float = 0.10,
        edge_aware: bool = True,
        radius: int = 2,
        denoise: float = 0.05,
        edge_gamma: float = 0.05,
    ) -> np.ndarray:
        """
        Compute normals by unprojecting depth into camera space.

        Depth gradients live in pixel units; surface slope lives in world units,
        and the focal length is what converts between them. Unprojecting
        P = Z * K^-1 [u, v, 1] and taking cross(dP/du, dP/dv) reduces to a
        closed form, so no explicit point cloud is needed:

            n  ~  ( f * dZ/du,  f * dZ/dv,  (u-cx)*dZ/du + (v-cy)*dZ/dv + Z )

        The f factor is the whole ballgame: at 1280px and 60 deg FOV it is
        ~1109, so dropping it (as a plain height-map Sobel does) shrinks the
        X/Y components by three orders of magnitude, n collapses to (0, 0, 1),
        and the result is flat lavender with detail only on silhouette edges
        where depth jumps far enough in one pixel to survive.

        The third term is the perspective correction: away from the principal
        point, a surface at constant depth is still slanted relative to the view
        ray. It vanishes at the image centre.

        Output frame is X right, Y down, Z toward camera (DirectX-style green);
        pass flip_y for OpenGL-style.

        Works at whatever resolution `depth` arrives in — callers pass DA3's
        native output and upsample the finished normals (_upsample_normals),
        rather than differentiating a Lanczos-upsampled depth whose ringing
        and interpolation steps the f factor would amplify into speckle.

        Args:
            depth: Z, near = small. Relative models: [0, 1] with 0 = nearest
                   surface in frame (get_depth_z / the video depth buffer).
            is_metric: depth is metres, usable as Z directly
            intensity: Strength multiplier on X/Y, applied after normalisation.
                       1.0 is physically correct; higher exaggerates relief.
            fov_deg: Assumed camera field-of-view in degrees, sets focal length
            near_ratio: Near-plane distance divided by scene depth span, added
                        to relative depth so the nearest surface isn't at Z=0.
                        Used by every non-metric model, DA3 mono included —
                        smaller = deeper scene = stronger relief.
            edge_aware: Use min-magnitude one-sided differences instead of Sobel,
                        which stops silhouettes smearing into false bevels.
            radius: Gradient stencil radius in pixels (edge_aware only). Larger
                    suppresses depth-model noise at the cost of fine detail.
            denoise: Bilateral range sigma as a fraction of the scene depth
                     span, applied before differentiating. Removes the depth
                     ringing that draws speckled outlines around subjects.
                     0 disables it; above ~0.1 genuine shallow relief starts
                     flattening into the silhouette.

        Returns:
            Normal map as float32 array in [-1, 1] range, shape (H, W, 3)
        """
        depth = np.asarray(depth, dtype=np.float32)
        h, w = depth.shape[:2]

        if denoise > 0:
            depth = NormalsPreprocessor._denoise_depth(depth, sigma=denoise, radius=radius)

        f = (max(h, w) / 2.0) / math.tan(math.radians(fov_deg / 2.0))
        cx, cy = w / 2.0 - 0.5, h / 2.0 - 0.5

        if edge_aware:
            z_u, z_v = NormalsPreprocessor._one_sided_gradients(depth, radius=radius)
        else:
            # Sobel is an 8x-scaled central difference; divide it back out so
            # these are true per-pixel derivatives and f means what it should.
            z_u = cv2.Sobel(depth, cv2.CV_32F, 1, 0, ksize=3) / 8.0
            z_v = cv2.Sobel(depth, cv2.CV_32F, 0, 1, ksize=3) / 8.0

        # Width of the corrupted band either side of an occlusion boundary.
        # Measured on a 960x576 DA3 frame, depth ringing runs 9-12x the slope
        # that fully saturates a normal at 0-2px from the silhouette, 3.9x at
        # 3px, and reaches the open-surface noise floor by 5px. Tied to the
        # gradient stencil so it scales together if radius is raised for
        # larger frames.
        edge_band = max(3, int(round(2.5 * radius)))

        # Relative depth arrives as [0, 1] where 0 is the NEAREST surface in
        # frame, not the camera. Used as Z that puts the closest subject at
        # zero distance, which is where the formula degenerates: the +Z term
        # that keeps a normal pointing at the camera vanishes, the perspective
        # term takes over unopposed, and the foreground shatters into saturated
        # noise while the background — far from zero — still looks right.
        #
        # near_ratio restores the near plane. Formally it is z0/s for
        # Z = z0 + s*d, which divides out of the formula leaving one free
        # parameter; in practice it reads as a relief control, since a model's
        # relative depth is not linear enough in true depth for a physically
        # derived value to be worth computing.
        z = depth if is_metric else depth + near_ratio

        # Reach the gradient stencil past the ringing where a boundary was
        # detected. The min-magnitude rule already prefers whichever side stays
        # on the surface; the only problem is that within the band BOTH sides
        # are corrupted, so the choice is between two wrong answers. A stencil
        # that lands outside the band gets a clean surface slope instead, and
        # picking per-pixel keeps the tight stencil — and its fine detail —
        # everywhere else.
        band = None
        if edge_gamma > 0 and edge_aware:
            band = (np.abs(z_u) > edge_gamma * np.abs(z)) | \
                   (np.abs(z_v) > edge_gamma * np.abs(z))
            band = cv2.dilate(
                band.astype(np.uint8),
                np.ones((2 * edge_band + 1, 2 * edge_band + 1), np.uint8),
            ) > 0
            if band.any():
                z_u_far, z_v_far = NormalsPreprocessor._one_sided_gradients(
                    depth, radius=radius + 2 * edge_band
                )
                z_u = np.where(band, z_u_far, z_u)
                z_v = np.where(band, z_v_far, z_v)

        u = np.arange(w, dtype=np.float32)[None, :] - cx
        v = np.arange(h, dtype=np.float32)[:, None] - cy

        normals = np.empty((h, w, 3), dtype=np.float32)
        normals[:, :, 0] = f * z_u
        normals[:, :, 1] = f * z_v
        normals[:, :, 2] = u * z_u + v * z_v + z

        normals /= np.sqrt((normals ** 2).sum(axis=2, keepdims=True)) + 1e-8

        if band is not None and band.any():
            # What remains inside the band is sign-flipping pixel to pixel as
            # the sub-pixel edge position wanders along the contour, which reads
            # as a dithered chain of beads rather than as shading. Averaging the
            # normals along the contour turns it back into a coherent rounded
            # edge, which is what a silhouette should look like anyway.
            #
            # Averaging DIRECTIONS, though — blurring each channel independently
            # and renormalising is the spherical mean, which stays on the unit
            # sphere. A per-channel median does not: it takes x, y and z from
            # three different pixels and can return a direction present nowhere
            # in the window. It is also capped at a 5x5 kernel for float32,
            # which cannot reach past a band this wide.
            smoothed = cv2.GaussianBlur(normals, (0, 0), edge_band / 2.0)
            smoothed /= np.sqrt((smoothed ** 2).sum(axis=2, keepdims=True)) + 1e-8
            normals = np.where(band[:, :, None], smoothed, normals)

        if intensity != 1.0:
            normals[:, :, :2] *= intensity
            normals /= np.sqrt((normals ** 2).sum(axis=2, keepdims=True)) + 1e-8

        return normals

    def unload(self):
        """Unload the depth model or Lotus from VRAM."""
        if self._depth_processor is not None:
            self._depth_processor.unload()
            self._depth_processor = None
        if self._lotus is not None:
            self._lotus.unload()
            self._lotus = None
        super().unload()
