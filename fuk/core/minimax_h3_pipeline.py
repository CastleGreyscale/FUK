"""
MiniMax-H3 Pipeline Runner for FUK

MiniMax-H3 is a joint audio-video model: one denoise produces the picture and a
synchronized soundtrack, so output is muxed with write_video_audio rather than
the plain save_video the Wan runner uses. Its audio runs at 32kHz, where LTX-2
uses 24kHz — hence audio_sample_rate being a per-model registry field.

Two DiT checkpoints, registered as separate FUK models because they take
different conditioning and ship their own processors:

  minimax_h3_fl2va   first and/or last frame -> video + audio
                     (`keyframes`, each with its frame in `keyframe_indices`).
                     FUK's DiffSynth patch 0008 lets them sit on any frame, so
                     `end_image_frame` and `extra_frames` work as on LTX-2.
  minimax_h3_ref2va  reference media -> video + audio
                     (`references`, a list of image / video / audio / video_audio
                     dicts that the prompt refers to as <Picture 1>, <Video 1>,
                     <Audio 1> and so on). A first and/or last frame can go in
                     with them: FUK's DiffSynth patch 0007 pins an image
                     reference to an end of the clip, so an effect can be taken
                     from a reference video and applied to a new pair of frames.

  minimax_h3_control FL2VA plus the PAI Fun ControlNet-Union weights: a control
                     video (`control_video`, at `control_scale`) in canny /
                     depth / hed / mlsd / pose form drives the structure, and
                     keyframes still apply on top.

Both share the text encoder and the two VAEs, so adding the second model costs
only its DiT.

FUK registers the pre-quantized NF4 pruned weights by default. That is the path
Phase 3 pointed at: DiffSynth resolves these checkpoints by hash and applies the
authors' own `quant_config` — bitsandbytes NF4 with load_prequantized and a
calibrated exclusion list — so the quality is nothing like the online
quantization measured in defaults_vram.json. FUK's own quant_* VRAM presets do
not touch these files, and must not: the pattern heuristic in
_should_quantize deliberately does not match them.

The ControlNet entry is the exception to the pruning: it registers the unpruned
NF4 DiT, because the pruned checkpoints tabulate the time embedding down to 8
dimensions while the ControlNet's blocks carry the full 2688-dim adaLN
projections. Pairing the two is a shape error, not a quality trade.
"""

from __future__ import annotations

import time
import torch
from pathlib import Path
from typing import Optional, Dict, Any, List

from pipeline_base import PipelineRunner, _log
from perf_monitor import record_timing


class MiniMaxH3PipelineRunner(PipelineRunner):
    """Runner for MiniMax-H3 joint audio-video generation."""

    pipeline_family = "minimax_h3"

    def generate(
        self,
        prompt: str,
        output_path: Path,
        task: str = "minimax_h3_fl2va",
        # Size
        width: int = None,
        height: int = None,
        video_length: int = None,
        # Generation params
        seed: Optional[int] = None,
        steps: Optional[int] = None,
        cfg_scale: Optional[float] = None,
        guidance_scale: Optional[float] = None,
        negative_prompt: Optional[str] = None,
        flow_shift: Optional[float] = None,
        audio_flow_shift: Optional[float] = None,
        sigma_shift: Optional[float] = None,
        # FL2VA: keyframes
        image_path: Optional[Path] = None,
        end_image_path: Optional[Path] = None,
        end_image_frame: Optional[int] = None,
        extra_frames: Optional[List[Dict[str, Any]]] = None,
        # Ref2VA: reference media. image_path / end_image_path are the first and
        # last frame here too; the subject image is reference_image.
        reference_image: Optional[Any] = None,
        reference_video: Optional[Path] = None,
        reference_audio: Optional[Path] = None,
        # ControlNet-Union: control video
        control_scale: Optional[float] = None,
        # Progress
        progress_callback=None,
        # VRAM
        vram_preset: Optional[str] = None,
        # Misc
        save_latent: bool = True,
        infer_steps: Optional[int] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """Generate a joint video + audio clip using MiniMax-H3."""
        start_time = time.time()
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        model_type = self.resolve_model_type(task)
        entry = self.get_model_entry(model_type)
        supports = set(entry.get("supports", []))
        pipe_defaults = dict(entry.get("pipeline_kwargs", {}))

        # --- Resolve parameters against defaults ---
        defaults = self.get_family_defaults()
        width = width or defaults.get("width") or 832
        height = height or defaults.get("height") or 480
        num_frames = video_length or defaults.get("video_length") or 124
        num_steps = steps or infer_steps or defaults.get("steps", 50)
        # `is not None` rather than `or`: cfg_scale=1.0 is meaningful here (it is
        # the upstream default and means CFG off), and 0 must not fall through.
        effective_cfg = (cfg_scale if cfg_scale is not None
                         else guidance_scale if guidance_scale is not None
                         else defaults.get("cfg_scale", 1.0))
        # The video tab posts one generic shift field named sigma_shift, the name
        # Wan uses. Same remap mathematically, different upstream spelling.
        shift = (flow_shift if flow_shift is not None
                 else sigma_shift if sigma_shift is not None
                 else defaults.get("flow_shift", 12.0))
        a_shift = (audio_flow_shift if audio_flow_shift is not None
                   else defaults.get("audio_flow_shift", 3.0))
        # The pipeline treats " " and "" differently — its own default is a single
        # space, and an empty string disables the negative branch entirely.
        negative_prompt = (negative_prompt if negative_prompt is not None
                           else defaults.get("negative_prompt", " ")) or " "
        c_scale = (control_scale if control_scale is not None
                   else defaults.get("control_scale", 1.0))

        width, height, num_frames = self.snap_to_grid(width, height, num_frames, entry)
        audio_sample_rate = entry.get("audio_sample_rate", 32000)
        fps = entry.get("fps", 24)

        log_params = {
            "prompt": prompt,
            "negative_prompt": negative_prompt.strip() or "(blank)",
            "size": f"{width}x{height}x{num_frames} @{fps}fps",
            "steps": num_steps,
            "cfg_scale": effective_cfg,
            "flow_shift": f"{shift} (audio {a_shift})",
            "seed": seed,
            "first_frame": str(image_path) if image_path else None,
            "last_frame": str(end_image_path) if end_image_path else None,
            "end_image_frame": end_image_frame,
            "extra_frames": [f"{f.get('path')} @ frame {f.get('frame')}"
                             for f in (extra_frames or [])] or None,
            "reference_image": str(reference_image) if reference_image else None,
            "reference_video": str(reference_video) if reference_video else None,
            "reference_audio": str(reference_audio) if reference_audio else None,
        }
        if "control_video" in supports:
            control_src = kwargs.get("control_path")
            log_params["control_video"] = str(control_src) if control_src else None
            log_params["control_scale"] = c_scale if control_src else None
        self.log_generation_header("MINIMAX-H3 GENERATION", model_type, entry, log_params)

        # Before the model loads: two images on one frame is refused here.
        keyframes, indices = [], []
        if "keyframes" in supports:
            keyframes, indices = self._build_keyframes(
                image_path, end_image_path, width, height, num_frames,
                end_image_frame, extra_frames)

        pipe = self.get_pipeline(model_type, vram_preset=vram_preset)

        pipe_kwargs = dict(
            prompt=prompt,
            negative_prompt=negative_prompt,
            seed=seed,
            num_inference_steps=num_steps,
            height=height,
            width=width,
            num_frames=num_frames,
            cfg_scale=effective_cfg,
            flow_shift=shift,
            audio_flow_shift=a_shift,
        )

        if keyframes:
            pipe_kwargs["keyframes"] = keyframes
            pipe_kwargs["keyframe_indices"] = indices

        if "references" in supports:
            pinned = self._build_pinned_frames(
                image_path, end_image_path, width, height, num_frames)
            # control_path is the tab's video slot; for Ref2VA it is a reference
            # clip rather than a control signal.
            ref_vid = reference_video or kwargs.get("control_path")
            references = pinned + self._build_references(
                reference_image, ref_vid, reference_audio,
                width, height, num_frames, fps, pipe)
            if references:
                pipe_kwargs["references"] = references
                _log(self.log_prefix,
                     "  In the prompt: " + ", ".join(self._prompt_labels(references)))
            if pinned:
                # The clip is read at the output size, so the pipeline's own 768
                # short edge would only enlarge it: same detail, more tokens.
                pipe_kwargs["ref_video_short_edge"] = min(768, width, height)

        if "control_video" in supports:
            # The tab's video slot is the control signal here, the same field
            # Ref2VA reads as a reference clip. Without it the ControlNet is
            # loaded but idle, which still generates — just pointlessly.
            frames = self._build_control_video(
                kwargs.get("control_path"), width, height, num_frames)
            if frames:
                pipe_kwargs["control_video"] = frames
                pipe_kwargs["control_scale"] = c_scale

        pipe_kwargs.update(pipe_defaults)

        latent_path, cleanup_hook = self.setup_latent_capture(pipe, output_path, save_latent, model_type)

        if progress_callback:
            progress_callback("generating", 0, num_steps)

        try:
            _t_pipe = time.perf_counter()
            with torch.inference_mode():
                video, audio = pipe(**pipe_kwargs)
            _pipe_s = time.perf_counter() - _t_pipe
            _log(self.log_prefix, f"[timing] pipe() denoise+decode: {_pipe_s:.1f}s")
            record_timing(f"denoise_per_step:{model_type}:{width}x{height}x{num_frames}",
                          _pipe_s / max(1, num_steps))

            if progress_callback:
                progress_callback("saving", 0, 1)

            from diffsynth.utils.data.audio_video import write_video_audio
            write_video_audio(
                video=video,
                audio=audio,
                output_path=str(output_path),
                fps=fps,
                audio_sample_rate=audio_sample_rate,
            )
            # The mux is lossy twice over (int16 then AAC), so keep the VAE's
            # float32 audio alongside it.
            wav_path = self.save_audio_sidecar(audio, output_path, audio_sample_rate)

            elapsed = time.time() - start_time
            _log(self.log_prefix,
                 f"Video{' + audio' if audio is not None else ''} saved: "
                 f"{output_path} ({elapsed:.1f}s)", "success")

            if progress_callback:
                progress_callback("complete", 1, 1)

            return self.success_result(
                output_path=output_path,
                latent_path=latent_path,
                seed=seed,
                elapsed=elapsed,
                params={
                    "prompt": prompt, "seed": seed, "steps": num_steps,
                    "size": f"{width}x{height}", "frames": num_frames, "fps": fps,
                    "cfg_scale": effective_cfg, "flow_shift": shift,
                    "audio_flow_shift": a_shift,
                    "input_frame_indexes": [
                        num_frames - 1 if i == -1 else i for i in indices] or None,
                    **({"control_scale": c_scale}
                       if "control_video" in pipe_kwargs else {}),
                },
                has_audio=audio is not None,
                audio_wav=wav_path,
            )
        except Exception as e:
            _log(self.log_prefix, f"Generation failed: {e}", "error")
            # pipe.__call__ never reached its own load_models_to_device([]) —
            # without this the promoted weights stay on the GPU for good.
            self.release_pipeline_vram(pipe)
            raise
        finally:
            if cleanup_hook:
                cleanup_hook()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _build_keyframes(self, image_path, end_image_path, width, height, num_frames,
                         end_image_frame=None, extra_frames=None):
        """FL2VA conditioning: pictures on frames of the clip, in the order they play.

        Any of them may be omitted: a first frame alone is ordinary image-to-video,
        a last frame alone drives toward a target, and more images are passed on
        the way. The last frame goes in as -1, DiffSynth's own name for it.
        """
        images, frames = self._build_input_images(
            image_path, end_image_path, width, height, num_frames,
            end_image_frame=end_image_frame, extra_frames=extra_frames)
        placed = sorted(zip(frames, images), key=lambda p: p[0])
        images = [img for _, img in placed]
        indices = [-1 if f == num_frames - 1 else f for f, _ in placed]
        if any(i not in (0, -1) for i in indices):
            from diffsynth.pipelines.minimax_h3_audio_video import (
                MiniMaxH3Unit_KeyframeEncoder as encoder)
            if not getattr(encoder, "supports_any_keyframe_index", False):
                raise RuntimeError(
                    "A MiniMax-H3 image on a frame between the first and last needs FUK's "
                    "DiffSynth patch 0008-minimax-h3-keyframe-index, which this install's "
                    "fuk/vendor/DiffSynth-Studio doesn't have.")
        return images, indices

    def _build_pinned_frames(self, image_path, end_image_path, width, height, num_frames):
        """Ref2VA first and/or last frame: image references pinned to the clip's ends."""
        frames, indices = self._build_keyframes(
            image_path, end_image_path, width, height, num_frames)
        if frames:
            from diffsynth.pipelines.minimax_h3_audio_video import (
                MiniMaxH3Unit_ReferenceEncoder as encoder)
            if not getattr(encoder, "supports_pinned_images", False):
                raise RuntimeError(
                    "A start or end frame on MiniMax-H3 Ref2VA needs FUK's DiffSynth patch "
                    "0007-minimax-h3-pinned-reference-frames, which this install's "
                    "fuk/vendor/DiffSynth-Studio doesn't have.")
        return [{"type": "image", "image": img, "pin": i} for img, i in zip(frames, indices)]

    @staticmethod
    def _prompt_labels(references):
        """What the prompt calls each reference, numbered as DiffSynth numbers them."""
        labels, count = [], {"Picture": 0, "Video": 0, "Audio": 0}

        def add(tag, what):
            count[tag] += 1
            labels.append(f"<{tag} {count[tag]}> = {what}")

        for r in references:
            if r["type"] == "image":
                add("Picture", {0: "first frame", -1: "last frame"}.get(r.get("pin"), "reference image"))
            if r["type"] == "video_audio":
                add("Audio", "the reference video's sound")
            if r["type"] in ("video", "video_audio"):
                add("Video", "reference video")
            if r["type"] == "audio":
                add("Audio", "reference audio")
        return labels

    def _build_control_video(self, source, width, height, num_frames):
        """ControlNet-Union conditioning: the control clip as PIL frames.

        The pipeline resizes and pads with the last frame (or truncates) to
        num_frames itself, so handing it what the file has is enough. What it
        does not do is resample time: the frames are read as they come, so a
        30fps source plays back fast against the model's fixed 24.
        """
        if not source:
            return None

        from diffsynth.utils.data import VideoData

        p = Path(str(source))
        try:
            if p.is_dir():
                # A folder of frames must go through `image_folder` — the
                # positional arg would try to open the directory as a video.
                vd = VideoData(image_folder=str(p), height=height, width=width)
            elif p.exists():
                vd = VideoData(str(p), height=height, width=width)
            else:
                _log(self.log_prefix, f"Control video not found: {source}", "warning")
                return None
        except Exception as e:
            _log(self.log_prefix, f"Could not read control video {source}: {e}", "warning")
            return None

        frames = [vd[i] for i in range(min(len(vd), num_frames))]
        if not frames:
            _log(self.log_prefix, f"Control video {source} held no frames", "warning")
            return None
        if len(frames) < num_frames:
            _log(self.log_prefix,
                 f"  Control video is {len(frames)} frames, short of {num_frames} — "
                 f"the last frame will be held for the remainder", "warning")
        _log(self.log_prefix,
             f"  Control video → {len(frames)} frames at {width}x{height}")
        return frames

    def _build_references(self, reference_image, reference_video, reference_audio,
                          width, height, num_frames, fps, pipe):
        """Ref2VA conditioning.

        Order matters: the prompt refers to these by position as <Picture 1>,
        <Video 1>, <Audio 1>, so they are appended image -> video -> audio and
        that order must match how the prompt was written. Pinned first and last
        frames go ahead of them and take the first <Picture N> numbers.
        """
        references = []

        if reference_image:
            paths = reference_image if isinstance(reference_image, list) else [reference_image]
            for p in paths:
                img = self.load_image(p)
                if img is not None:
                    references.append({"type": "image", "image": img})

        if reference_video:
            # A reference video and its own soundtrack are one time-aligned unit,
            # so they go in as a single video_audio entry when the file has sound.
            try:
                from diffsynth.utils.data.audio_video import read_video_audio
                frames, track, rate = read_video_audio(
                    str(reference_video), height=height, width=width,
                    num_frames=num_frames, fps=fps,
                    audio_sample_rate=pipe.audio_vae.sample_rate,
                )
                if track is not None:
                    references.append({"type": "video_audio", "video": frames,
                                       "audio": track, "sample_rate": rate})
                else:
                    references.append({"type": "video", "video": frames})
            except Exception as e:
                _log(self.log_prefix,
                     f"Could not read reference video {reference_video}: {e}", "warning")

        if reference_audio:
            try:
                from diffsynth.utils.data.audio import read_audio
                voice, rate = read_audio(
                    str(reference_audio), duration=num_frames / fps,
                    resample=True, resample_rate=pipe.audio_vae.sample_rate,
                )
                references.append({"type": "audio", "audio": voice, "sample_rate": rate})
            except ImportError as e:
                # read_audio only has a torchcodec backend, and torchcodec is not
                # a FUK dependency. Say so rather than dropping the reference and
                # producing a clip that quietly ignores the requested voice.
                raise RuntimeError(
                    f"Audio references need torchcodec, which is not installed ({e}). "
                    f"Install it with: pip install torchcodec"
                ) from e

        if references:
            _log(self.log_prefix,
                 f"  References → {[r['type'] for r in references]}")
        return references
