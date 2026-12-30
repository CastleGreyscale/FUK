"""
LTX-2.5 Pipeline Runner for FUK

LTX-2.5 is a 22B audio-video model: one denoise produces both the picture and a
matching soundtrack, which is why output always goes through
write_video_audio_ltx2 rather than the plain save_video the Wan runner uses.

The module, the pipeline family and the registry key all still say "ltx2". That
is the family name DiffSynth uses for the whole line — its LTX2AudioVideoPipeline
drives 2, 2.3 and 2.5 alike and picks the version off the DiT it was handed
(`pipe.is_ltx25`) — and it is the task string already written into every saved
generation. Only the weights moved from LTX-2 to 2.5; see the _ltx2_comment in
models.json for what that cost and which dependency it needs.

FUK drives it image-to-video. Text-to-video works in the underlying pipeline —
omit `image_path` and it denoises from noise — but it is not registered as a
FUK model, because in a VFX pipeline the first frame is nearly always something
you already have.

A last frame can be given as well (`end_image_path`), and the two are not held
equally. The first frame replaces the opening latent and is masked out of the
denoise, so it comes back as supplied; the last is appended as a reference
token stamped with the final frame's timestamp, which steers the clip toward it
without pinning the pixels. `input_images_strength` reaches only the first.

The last frame does not have to sit at the end: `end_image_frame` moves it to
any frame index, and `extra_frames` adds more images at indexes of their own.
Every image away from frame 0 is the same kind of soft reference token, so a
clip can be steered through several poses rather than just toward one.

Function variants are LoRAs on one shared 42GB base rather than separate
checkpoints. LTX-2's 19B adapters do not load here, but the 22B LTX-2.3 ones
do (same DiT layout, checked layer by layer) — Lightricks lists the 2.3 Union
Control as the pose/depth/canny control for 2.5.

An in-context LoRA additionally takes a driving video via `control_path`,
passed to the pipeline as `in_context_videos`. The scale it is encoded at is
read from the LoRA's metadata unless the call names one. The server adds Union
Control to a request that has the video but no in-context LoRA (ltx_control.py).

Shot extension (`extend=True`) takes `control_path` as the clip to extend
instead, and adds `extend_seconds` after its end or before its start. It needs
no LoRA: it is DiffSynth's retake on a canvas of source context plus new
frames, then spliced back onto the source — see ltx_extend.py. First/last/extra
frames and in-context video are off while extending.

Inpainting (`video_inpaint={...}`) repaints a masked region of
`control_path`, any length, with Lightricks' In/Outpainting IC-LoRA: the
hole is painted #66FF00 in the in-context reference and the LoRA fills it.
The mask, crop, windowing, blend and output are video_inpaint.py's; this
runner only turns one window into frames (_generate_inpaint).

Three sampling modes, selected per model entry or per call:
  - one-stage (default): plain denoise at the requested size.
  - distilled: few-step, needs the distilled DiT weights.
  - two-stage: denoise small, then spatially upscale and refine. The default
    for inpainting and for Union Control. Needs the stage2 distilled LoRA,
    declared as "stage2_lora" on the model entry — with its "strength", which
    2.5 wants at 1.0 rather than DiffSynth's 0.8.
"""

from __future__ import annotations

import time
import torch
from core import device as accel
from pathlib import Path
from typing import Optional, Dict, Any, List

from PIL import Image

from pipeline_base import PipelineRunner, _log
import ltx_control
import ltx_extend
import video_inpaint

from perf_monitor import record_timing


class LTX2PipelineRunner(PipelineRunner):
    """Runner for LTX-2 audio-video generation."""

    pipeline_family = "ltx2"

    def generate(
        self,
        prompt: str,
        output_path: Path,
        task: str = "ltx2",
        # Size
        width: int = None,
        height: int = None,
        video_length: int = None,
        frame_rate: int = None,
        # Generation params
        seed: Optional[int] = None,
        steps: Optional[int] = None,
        cfg_scale: Optional[float] = None,
        guidance_scale: Optional[float] = None,
        denoising_strength: Optional[float] = None,
        negative_prompt: Optional[str] = None,
        # Image-to-video: the first frame, and optionally the last. The "last"
        # one lands on end_image_frame when given, and extra_frames adds more
        # ({"path", "frame"} each) — all frame indexes into the output clip.
        image_path: Optional[Path] = None,
        end_image_path: Optional[Path] = None,
        end_image_frame: Optional[int] = None,
        extra_frames: Optional[List[Dict[str, Any]]] = None,
        input_images_strength: float = 1.0,
        # In-context control video, for the IC-LoRAs
        control_path: Optional[Path] = None,
        # None = read it from the IC-LoRA(s), as upstream does (see below).
        in_context_downsample_factor: Optional[int] = None,
        # Shot extension: control_path is then the clip to extend (ltx_extend.py)
        extend: bool = False,
        extend_seconds: Optional[float] = None,
        extend_direction: str = "after",
        extend_context_seconds: Optional[float] = None,
        # Inpainting: control_path is then the clip to repaint (video_inpaint.py)
        video_inpaint: Optional[Dict[str, Any]] = None,
        # Sampling mode
        use_two_stage_pipeline: Optional[bool] = None,
        use_distilled_pipeline: Optional[bool] = None,
        # LoRA
        lora: Optional[str] = None,
        lora_multiplier: float = 1.0,
        loras: Optional[List[Dict[str, Any]]] = None,
        # Progress
        progress_callback=None,
        # VRAM
        vram_preset: Optional[str] = None,
        # Misc
        save_latent: bool = True,
        infer_steps: Optional[int] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """Generate an audio-video clip using LTX-2."""
        start_time = time.time()
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        model_type = self.resolve_model_type(task)
        entry = self.get_model_entry(model_type)
        supports = set(entry.get("supports", []))
        pipe_defaults = dict(entry.get("pipeline_kwargs", {}))

        # --- Resolve parameters against defaults ---
        defaults = self.get_family_defaults()
        width = width or defaults.get("width") or 1536
        height = height or defaults.get("height") or 1024
        num_frames = video_length or defaults.get("video_length") or 121
        fps = frame_rate or defaults.get("frame_rate") or 24
        num_steps = steps or infer_steps or defaults.get("steps", 30)
        effective_cfg = (cfg_scale if cfg_scale is not None
                         else guidance_scale if guidance_scale is not None
                         else defaults.get("cfg_scale", 3.0))
        negative_prompt = negative_prompt or defaults.get("negative_prompt", "")
        denoise = (denoising_strength if denoising_strength is not None
                   else defaults.get("denoising_strength", 1.0))

        # Sampling mode: explicit arg wins, else the model entry's default.
        # Resolved before snapping because two-stage needs a coarser grid.
        two_stage = (use_two_stage_pipeline if use_two_stage_pipeline is not None
                     else pipe_defaults.pop("use_two_stage_pipeline", False))
        distilled = (use_distilled_pipeline if use_distilled_pipeline is not None
                     else pipe_defaults.pop("use_distilled_pipeline", False))
        if two_stage and distilled:
            # Two-stage already uses the distilled LoRA for its refine pass; also
            # asking for the distilled stage-1 schedule is contradictory.
            _log(self.log_prefix,
                 "both two-stage and distilled requested — using two-stage", "warning")
            distilled = False

        if video_inpaint is not None:
            # Lightricks run this LoRA two-stage; only an explicit False opts out.
            if use_two_stage_pipeline is None:
                two_stage, distilled = True, False
            return self._generate_inpaint(
                spec=video_inpaint, source=control_path, prompt=prompt,
                output_path=output_path, model_type=model_type, entry=entry,
                supports=supports, pipe_defaults=pipe_defaults, seed=seed,
                num_steps=num_steps, cfg=effective_cfg,
                negative_prompt=negative_prompt, two_stage=two_stage,
                distilled=distilled, lora=lora, lora_multiplier=lora_multiplier,
                loras=loras, progress_callback=progress_callback,
                vram_preset=vram_preset, start_time=start_time)

        # Union Control leaves blocky patches in one stage (ltx_control.py).
        if (use_two_stage_pipeline is None and not two_stage and control_path and not extend
                and ltx_control.uses_union_control(lora, loras)):
            _log(self.log_prefix, "  Union Control: running two-stage")
            two_stage, distilled = True, False

        # LTX-2's VAE is 8x spatial / 8x temporal with a 32-pixel patch grid, and
        # num_frames must land on 8n+1. Snapping here rather than letting the
        # pipeline do it keeps the control video and first frame loaded at the
        # same dimensions the DiT will actually use.
        #
        # Two-stage halves the size before running its own /32 check, so the
        # request has to be /64 or stage 1 gets rounded up underneath us and the
        # final clip comes back a different size than was logged.
        constraints = self.get_constraints(entry)
        spatial = (constraints.get("spatial_multiple_two_stage", 64) if two_stage
                   else constraints.get("spatial_multiple", 32))

        # Extension lays out its own frame count and runs at the source's
        # frame rate, so the join lines up in time. Planned before anything
        # loads: a bad source or length fails here, not after the model load.
        extend_plan = None
        if extend:
            if not control_path or not Path(control_path).exists():
                raise ValueError("Extend needs a source clip (control_path)")
            # The muxer takes an integer rate (DiffSynth's write_video_audio
            # does int(fps)), so NTSC sources run at the nearest whole rate:
            # 23.976 as 24. Their own audio then drifts ~0.1% against the
            # frames — about 10ms over a 10s source.
            real_fps = ltx_extend.source_fps(control_path)
            fps = max(1, round(real_fps))
            if abs(real_fps - fps) > 1e-3:
                _log(self.log_prefix,
                     f"  Extend: source is {real_fps:.3f}fps, generating at {fps}fps", "warning")
            width, height = self.snap_to_grid(width, height, None, entry, spatial=spatial)
            source_frames = ltx_extend.read_source_frames(control_path, width, height)
            extend_plan = ltx_extend.plan_extension(
                len(source_frames), fps, extend_seconds, extend_direction,
                extend_context_seconds or ltx_extend.DEFAULT_CONTEXT_SECONDS)
            num_frames = extend_plan.total_frames
            if image_path or end_image_path or extra_frames:
                _log(self.log_prefix,
                     "  Extending: start/end/extra frames are ignored", "warning")
            image_path = end_image_path = None
            extra_frames = None

        width, height, num_frames = self.snap_to_grid(
            width, height, num_frames, entry, spatial=spatial)
        if extend_plan and num_frames != extend_plan.total_frames:
            raise ValueError(
                f"extend canvas of {extend_plan.total_frames} frames was re-snapped to "
                f"{num_frames}; the join would no longer sit on a latent boundary")

        log_params = {
            "prompt": prompt,
            "negative_prompt": negative_prompt if negative_prompt else "(none)",
            "size": f"{width}x{height}x{num_frames} @{fps}fps",
            "steps": num_steps,
            "cfg_scale": effective_cfg,
            "denoising_strength": denoise,
            "seed": seed,
            "mode": "two-stage" if two_stage else "distilled" if distilled else "one-stage",
            "first_frame": str(image_path) if image_path else None,
            "last_frame": (f"{end_image_path} @ frame "
                           f"{end_image_frame if end_image_frame is not None else 'last'}"
                           if end_image_path else None),
            "extra_frames": [f"{f.get('path')} @ frame {f.get('frame')}"
                             for f in (extra_frames or [])] or None,
            "in_context_video": str(control_path) if control_path and not extend_plan else None,
            "extend": (f"{control_path}: " + "; ".join(ltx_extend.describe(extend_plan))
                       if extend_plan else None),
            "lora": f"{lora} (α={lora_multiplier})" if lora else None,
            "loras": [f"{l.get('name') or l.get('key') or '?'} "
                      f"(α={l.get('alpha', l.get('multiplier', 1.0))}"
                      f"{', bypassed' if l.get('bypass') else ''})" for l in (loras or [])],
        }
        self.log_generation_header("LTX-2 GENERATION", model_type, entry, log_params)

        # First, last and any extra frames (image-to-video). Built before the
        # pipeline so a frame clash fails without paying for the model load.
        frames, indexes = self._build_input_images(
            image_path, end_image_path, width, height, num_frames,
            end_image_frame=end_image_frame, extra_frames=extra_frames)

        # Pipeline + LoRA
        pipe = self.get_pipeline(model_type, vram_preset=vram_preset)
        cache_key = self._cache_key(model_type, vram_preset)
        self.apply_loras(pipe, cache_key, lora, lora_multiplier, loras)
        if two_stage:
            self._preload_stage2_lora_to_cpu(pipe)

        pipe_kwargs = dict(
            prompt=prompt,
            seed=seed,
            num_inference_steps=num_steps,
            height=height,
            width=width,
            num_frames=num_frames,
            frame_rate=fps,
            cfg_scale=effective_cfg,
            denoising_strength=denoise,
        )
        if "negative_prompt" in supports and negative_prompt:
            pipe_kwargs["negative_prompt"] = negative_prompt

        if frames:
            pipe_kwargs["input_images"] = frames
            pipe_kwargs["input_images_indexes"] = indexes
            pipe_kwargs["input_images_strength"] = input_images_strength

        # In-context control video, for the IC-LoRAs. The reference is encoded at
        # the stage-1 size divided by in_context_downsample_factor — see
        # _load_control_video for why that has to be matched exactly.
        if control_path and not extend_plan:
            if in_context_downsample_factor is None:
                in_context_downsample_factor = self._reference_downscale_factor(
                    lora, lora_multiplier, loras)
            ctx = self._load_control_video(
                pipe, control_path, width, height, num_frames,
                in_context_downsample_factor, two_stage)
            if ctx is not None:
                pipe_kwargs["in_context_videos"] = [ctx]
                pipe_kwargs["in_context_downsample_factor"] = in_context_downsample_factor

        # Shot extension: the canvas and its soundtrack as a retake, with only
        # the new seconds regenerated. The audio rate is the vocoder's, the
        # same one the result is written at.
        out_rate = int(
            getattr(getattr(pipe, "audio_vocoder", None), "output_sampling_rate", None)
            or entry.get("audio_sample_rate", 48000))
        source_audio = None
        if extend_plan:
            start = extend_plan.context_start
            context = source_frames[start:start + extend_plan.context_frames]
            pipe_kwargs["retake_video"] = ltx_extend.build_canvas(context, extend_plan)
            pipe_kwargs["retake_video_regions"] = [extend_plan.region]
            try:
                source_audio = ltx_extend.read_audio(control_path, out_rate)
            except Exception as e:
                _log(self.log_prefix, f"  Could not read the source's audio ({e}); "
                     f"continuing from silence", "warning")
            pipe_kwargs["retake_audio"] = ltx_extend.canvas_audio(
                source_audio, extend_plan, out_rate)
            pipe_kwargs["audio_sample_rate"] = out_rate
            pipe_kwargs["retake_audio_regions"] = [extend_plan.region]
            _log(self.log_prefix,
                 f"  Extend: source audio {'found' if source_audio is not None else 'none — silence'}")

        if two_stage:
            pipe_kwargs["use_two_stage_pipeline"] = True
            # Stage 2 re-uses the DiT with the distilled LoRA merged in. A user
            # LoRA left loaded would be applied on top of that and compound, so
            # drop it before the refine pass whenever one is active.
            pipe_kwargs["clear_lora_before_state_two"] = bool(lora or loras)
        if distilled:
            pipe_kwargs["use_distilled_pipeline"] = True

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

            # LTX-2 emits picture and sound from one denoise, so they are muxed
            # together here rather than written as separate files.
            from diffsynth.utils.data.media_io_ltx2 import write_video_audio_ltx2
            # Ask the vocoder rather than the registry: LTX-2 vocoded at 24kHz,
            # LTX-2.5 runs a bandwidth-extension vocoder that hands back 48kHz,
            # and the rate is a property of whichever audio VAE is loaded — not
            # of the FUK entry. Declaring the wrong one does not resample, it
            # just mislabels: 48kHz samples written as 24kHz play at half speed
            # and twice the length, so the muxed clip runs long and the picture
            # appears to freeze once the video track ends. Upstream's examples
            # read the same attribute. The registry value is only a fallback.
            audio_sample_rate = out_rate
            if extend_plan:
                video = ltx_extend.splice_frames(source_frames, video, extend_plan)
                if audio is not None:
                    audio = ltx_extend.splice_audio(
                        source_audio, audio, extend_plan, audio_sample_rate)
                _log(self.log_prefix,
                     f"  Extend: spliced {extend_plan.output_frames} frames "
                     f"({extend_plan.output_frames / fps:.2f}s)")
            write_video_audio_ltx2(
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
                    "cfg_scale": effective_cfg, "denoising_strength": denoise,
                    "mode": log_params["mode"],
                    # The frame each conditioning image actually landed on,
                    # after clamping to the snapped clip length.
                    "input_frame_indexes": indexes or None,
                    "extend": ({"direction": extend_plan.direction,
                                "seconds_added": round(extend_plan.new_frames / fps, 3),
                                "context_frames": extend_plan.context_frames,
                                "output_frames": extend_plan.output_frames}
                               if extend_plan else None),
                },
                has_audio=audio is not None,
                audio_wav=wav_path,
            )
        except Exception as e:
            _log(self.log_prefix, f"Video generation failed: {e}", "error")
            # pipe.__call__ never reached its own load_models_to_device([]) —
            # without this the promoted weights stay on the GPU for good.
            self.release_pipeline_vram(pipe)
            raise
        finally:
            if cleanup_hook:
                cleanup_hook()
            if two_stage:
                # Stage 2 loads the distilled refine LoRA onto the DiT itself
                # (LTX2AudioVideoUnit_Stage2Params) and never unloads it —
                # upstream discards the pipeline after one script, FUK caches
                # it. Left alone it would still be merged for the next run,
                # so the A/B this control exists for would compare two-stage
                # against a contaminated one-stage. In `finally` because an
                # abort partway through stage 2 leaves the same residue.
                self.backend.invalidate_lora_stack(
                    pipe, cache_key, reason="LTX-2 stage-2 refine LoRA")

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _preload_stage2_lora_to_cpu(self, pipe):
        """Park the stage-2 refine LoRA in RAM so the transition cannot OOM.

        At the stage-1 → stage-2 handover DiffSynth calls

            pipe.load_lora(pipe.dit, pipe.stage2_lora_config, ...,
                           state_dict=pipe.stage2_lora_config.state_dict)

        and `ModelConfig.state_dict` defaults to None — nothing upstream ever
        fills it. So load_lora takes its `state_dict is None` branch and does
        `load_state_dict(path, device=self.device)` with device "cuda": the
        whole 8.9GB LoRA lands on the GPU in one allocation.

        That allocation arrives at the worst possible moment. Thirty steps of
        stage 1 have already promoted weights up to `vram_limit` (~17GB of the
        24GB card under the "low" preset) and promotion is sticky until
        load_models_to_device() — which only runs at the very end of __call__.
        17GB resident + 8.9GB of LoRA does not fit, and the run dies at the
        transition with everything stage 1 computed still in flight.

        Filling `state_dict` ourselves takes the other branch. convert_state_dict
        only re-keys tensors — it moves nothing between devices — and
        LoRAHotLoadMixin.lora_forward does `lora_A.T.to(device=x.device)` per
        call, so CPU-resident LoRA weights are streamed to the GPU a layer at a
        time instead of landing as one 8.9GB block. Stage 2 is 3 steps, so the
        repeated transfer costs seconds; the alternative is not running at all.

        Loaded once per cached pipeline and left in RAM (8.9GB of 251GB), on
        first two-stage use rather than at load, so one-stage runs never pay it.
        """
        cfg = getattr(pipe, "stage2_lora_config", None)
        if cfg is None or getattr(cfg, "state_dict", None) is not None:
            return

        from diffsynth.core import load_state_dict

        _t0 = time.perf_counter()
        cfg.download_if_necessary()
        cfg.state_dict = load_state_dict(
            cfg.path, torch_dtype=pipe.torch_dtype, device="cpu")
        _log(self.log_prefix,
             f"  Stage-2 LoRA parked in RAM ({time.perf_counter() - _t0:.1f}s) — "
             f"keeps the stage-1→2 handover off the GPU")

    def _build_input_images(self, image_path, end_image_path, width, height, num_frames,
                            end_image_frame=None, extra_frames=None):
        """Frame conditioning: first frame at index 0, the rest where asked.

        Any of them may be omitted — a first frame alone is ordinary
        image-to-video, a last frame alone drives toward a target, and more
        images pin poses in between. The end image defaults to num_frames - 1:
        spelled out because the pipeline does not take negative indexes, and
        it has to be the snapped frame count.

        Requested indexes are clamped into the snapped clip, since the frame
        count can move under them (8n+1 snapping, or the length being cut
        after the keyframes were placed). Two images on one frame is an error
        rather than a silent drop — the pipeline would refuse it anyway, but
        only after the model had loaded.
        """
        last = num_frames - 1
        wanted = [(image_path, 0, "start image")]
        if end_image_path:
            wanted.append((end_image_path,
                           last if end_image_frame is None else end_image_frame,
                           "end image"))
        for i, extra in enumerate(extra_frames or []):
            if extra.get("path"):
                wanted.append((extra["path"], extra.get("frame", 0), f"keyframe {i + 1}"))

        frames, indexes, owners = [], [], {}
        for path, index, label in wanted:
            if not path:
                continue
            index = int(index)
            clamped = min(max(index, 0), last)
            if clamped != index:
                _log(self.log_prefix,
                     f"  {label}: frame {index} is outside 0-{last}, using {clamped}",
                     "warning")
            if clamped in owners:
                raise ValueError(
                    f"{label} and {owners[clamped]} are both on frame {clamped} "
                    f"— each conditioning image needs its own frame")
            img = self.load_image(path, width=width, height=height)
            if img is not None:
                frames.append(img)
                indexes.append(clamped)
                owners[clamped] = label
        if frames:
            _log(self.log_prefix,
                 f"  Input images → frame indexes {indexes} at {width}x{height}")
        return frames, indexes

    def _reference_downscale_factor(self, lora, lora_multiplier, loras):
        """How far the in-context clip is shrunk against the output, per the LoRAs.

        Each IC-LoRA was trained with its reference at one scale and says which
        in its safetensors metadata (`reference_downscale_factor`; the `ref0.5`
        in a filename is the same fact). Union Control wants 2, Clean Plate and
        the other 2.5 adapters 1, and a LoRA that says nothing is 1. Same rule
        as upstream ltx_pipelines.ic_lora: two active LoRAs that disagree is an
        error, since the clip can only be encoded at one size.
        """
        import json
        import struct
        factor = 1
        for path, _alpha in self.backend._resolve_lora_specs(lora, lora_multiplier, loras):
            try:
                with open(path, "rb") as f:
                    n = struct.unpack("<Q", f.read(8))[0]
                    meta = json.loads(f.read(n)).get("__metadata__") or {}
                scale = int(float(meta.get("reference_downscale_factor", 1)))
            except (OSError, ValueError, struct.error):
                continue
            if scale != 1:
                if factor not in (1, scale):
                    raise ValueError(
                        f"IC-LoRAs disagree on reference_downscale_factor: {factor} vs "
                        f"{scale} ({Path(path).name}); run them separately")
                factor = scale
        _log(self.log_prefix, f"  In-context reference scale 1/{factor} (from LoRA metadata)")
        return factor

    def _load_control_video(self, pipe, path, width, height, num_frames,
                            downsample_factor, two_stage):
        """Load an in-context driving video for the IC-LoRAs.

        Loaded at exactly the size the pipeline's InContextVideoEmbedder will
        want: the stage-1 resolution divided by the downsample factor, rounded
        up to its /32 grid. Anything else gets resized again in there with a
        plain stretch, on top of VideoData's aspect-preserving crop.

        The upstream IC-LoRA examples load at `size // factor // 2`, but every
        one of them runs two-stage, where the pipeline halves the size before
        that unit sees it. Copying the extra /2 into one-stage loaded the clip
        at a quarter size and had the pipeline scale it back up 2x, which
        softened thin structure like pose skeletons for no saving — the latent
        ends up the same size either way.
        """
        from diffsynth.utils.data import VideoData
        w, h = self._control_size(pipe, width, height, downsample_factor, two_stage)
        try:
            data = VideoData(str(path), height=h, width=w).raw_data()
        except Exception as e:
            _log(self.log_prefix, f"Could not load in-context video {path}: {e}", "warning")
            return None
        if len(data) > num_frames:
            data = data[:num_frames]
        _log(self.log_prefix,
             f"  In-context video → {len(data)} frames at {w}x{h} (downsample={downsample_factor})")
        return data

    @staticmethod
    def _control_size(pipe, width, height, downsample_factor, two_stage):
        """(w, h) the in-context reference is encoded at: the stage-1 size over
        the LoRA's downsample factor, on the pipeline's /32 grid."""
        stage1_h, stage1_w = (height // 2, width // 2) if two_stage else (height, width)
        h, w = pipe.check_resize_height_width(
            max(32, stage1_h // downsample_factor),
            max(32, stage1_w // downsample_factor), verbose=0)
        return w, h

    # ------------------------------------------------------------------
    # Inpainting
    # ------------------------------------------------------------------

    # The LoRA the green key belongs to. A 2.3 adapter: it loads on the 2.5 DiT
    # (same layout) and Lightricks' own 2.5 inpaint workflow uses it.
    INPAINT_LORA = "IC_In_Outpainting"
    INPAINT_LORA_FILE = "ltx-2.3-22b-ic-lora-in-outpainting"
    # Lightricks' workflow: ~1024 on the short side of a 16:9 frame, 121 frames.
    INPAINT_LIMITS = dict(max_pixels=1792 * 1024, min_pixels=1024 * 576,
                          token_budget=1792 * 1024 * 121, min_window=17,
                          max_window=241, overlap=9)
    INPAINT_NEGATIVE = ("text, subtitles, captions, letters, words, watermark, logo, "
                        "green, green screen, chroma key, blurry, distorted, ghosting")

    def _inpaint_loras(self, lora, lora_multiplier, loras):
        """The request's LoRAs with the In/Outpainting IC-LoRA added if missing."""
        specs = self.backend._resolve_lora_specs(lora, lora_multiplier, loras)
        if any(self.INPAINT_LORA_FILE in Path(p).name for p, _ in specs):
            return loras
        if not self.backend._resolve_lora_path(self.INPAINT_LORA):
            raise ValueError(
                f"Inpainting with LTX needs the {self.INPAINT_LORA} LoRA "
                f"({self.INPAINT_LORA_FILE}-0.9.safetensors from the gated HuggingFace repo "
                f"Lightricks/LTX-2.3-22b-IC-LoRA-In-Outpainting) in the LoRA folder, and an "
                f"entry for it in defaults_loras.json")
        return list(loras or []) + [{"name": self.INPAINT_LORA, "alpha": 1.0}]

    def _generate_inpaint(self, spec, source, prompt, output_path, model_type, entry,
                          supports, pipe_defaults, seed, num_steps, cfg, negative_prompt,
                          two_stage, distilled, lora, lora_multiplier, loras,
                          progress_callback, vram_preset, start_time):
        """Repaint the masked region of `source`, window by window."""
        if not source or not Path(source).exists():
            raise ValueError("Inpainting needs the source clip (control_path)")
        source = Path(source)
        settings = video_inpaint.settings_from(spec)
        constraints = self.get_constraints(entry)
        grid = (constraints.get("spatial_multiple_two_stage", 64) if two_stage
                else constraints.get("spatial_multiple", 32))
        limits = video_inpaint.ModelLimits(
            grid=grid, frame_factor=int(constraints.get("frame_factor", 8)),
            frame_remainder=int(constraints.get("frame_remainder", 1)),
            **self.INPAINT_LIMITS)
        plan, masks = video_inpaint.make_plan(source, settings, limits)
        width, height = plan.size
        fps = max(1, round(plan.info.fps))
        # The fill must not bring text back, whatever else the negative says.
        negative_prompt = ", ".join(filter(None, [self.INPAINT_NEGATIVE,
                                                  (negative_prompt or "").strip()]))
        loras = self._inpaint_loras(lora, lora_multiplier, loras)

        self.log_generation_header("LTX-2 INPAINT", model_type, entry, {
            "prompt": prompt or "(none — fill to match the scene)",
            "negative_prompt": negative_prompt,
            "source": str(source),
            "mask": " + ".join(filter(None, [
                f"box {settings.rect}" if settings.rect else None,
                str(settings.mask_path) if settings.mask_path else None])),
            "plan": plan.describe(),
            "dilate/blend/context": f"{settings.dilate}/{settings.blend}/{settings.context}px",
            "steps": num_steps, "cfg_scale": cfg, "seed": seed,
            "mode": "two-stage" if two_stage else "distilled" if distilled else "one-stage",
            "loras": [f"{l.get('name', '?')} (α={l.get('alpha', 1.0)})" for l in loras],
            "codec": settings.codec,
        })

        pipe = self.get_pipeline(model_type, vram_preset=vram_preset)
        cache_key = self._cache_key(model_type, vram_preset)
        if two_stage:
            self._preload_stage2_lora_to_cpu(pipe)
        factor = self._reference_downscale_factor(lora, lora_multiplier, loras)
        ref_size = self._control_size(pipe, width, height, factor, two_stage)
        timings = []

        def window(w: video_inpaint.ModelWindow):
            if progress_callback:
                progress_callback(f"inpainting window {w.index + 1}/{w.count}", w.index, w.count)
            # The green key goes only where the hole is; carried frames are
            # finished output and go in as they are, so the LoRA copies them.
            reference = [video_inpaint.fill_hole(f, m, video_inpaint.LTX_GREEN)
                         for f, m in zip(w.frames, w.masks)]
            reference = [r.resize(ref_size, Image.LANCZOS) if r.size != ref_size else r
                         for r in reference]
            kwargs = dict(prompt=prompt or "", seed=seed, num_inference_steps=num_steps,
                          height=height, width=width, num_frames=len(w.frames),
                          frame_rate=fps, cfg_scale=cfg, denoising_strength=1.0,
                          in_context_videos=[reference],
                          in_context_downsample_factor=factor)
            if "negative_prompt" in supports and negative_prompt:
                kwargs["negative_prompt"] = negative_prompt
            if w.carry:
                # Pin the first frame to the previous window's output as well.
                kwargs.update(input_images=[w.frames[0]], input_images_indexes=[0],
                              input_images_strength=1.0)
            if two_stage:
                kwargs.update(use_two_stage_pipeline=True, clear_lora_before_state_two=True)
            if distilled:
                kwargs["use_distilled_pipeline"] = True
            kwargs.update(pipe_defaults)

            self.apply_loras(pipe, cache_key, lora, lora_multiplier, loras)
            t0 = time.perf_counter()
            try:
                with torch.inference_mode():
                    video, _audio = pipe(**kwargs)
            finally:
                if two_stage:
                    self.backend.invalidate_lora_stack(
                        pipe, cache_key, reason="LTX-2 stage-2 refine LoRA")
            timings.append(time.perf_counter() - t0)
            _log(self.log_prefix, f"  [timing] window {w.index + 1}: {timings[-1]:.1f}s")
            return video

        try:
            stats = video_inpaint.run(
                source, output_path, settings, plan, masks, window,
                log=lambda m: _log(self.log_prefix, m))
        except Exception as e:
            _log(self.log_prefix, f"Inpaint failed: {e}", "error")
            self.release_pipeline_vram(pipe)
            raise
        if timings:
            record_timing(f"inpaint_window:{model_type}:{width}x{height}x{plan.windows[0].length}",
                          sum(timings) / len(timings))

        elapsed = time.time() - start_time
        _log(self.log_prefix, f"Inpainted video saved: {output_path} ({elapsed:.1f}s)", "success")
        if progress_callback:
            progress_callback("complete", 1, 1)
        x0, y0, x1, y1 = plan.box
        return self.success_result(
            output_path=output_path, latent_path=None, seed=seed, elapsed=elapsed,
            params={
                "prompt": prompt, "seed": seed, "steps": num_steps,
                "size": f"{plan.info.width}x{plan.info.height}", "frames": plan.count,
                "fps": round(plan.info.fps, 3), "cfg_scale": cfg,
                "mode": "two-stage" if two_stage else "distilled" if distilled else "one-stage",
                "inpaint": {
                    "source": str(source), "rect": list(settings.rect) if settings.rect else None,
                    "mask": str(settings.mask_path) if settings.mask_path else None,
                    "start_frame": plan.start, "crop": [x0, y0, x1, y1],
                    "model_size": list(plan.size), "window": plan.windows[0].length,
                    "dilate": settings.dilate, "blend": settings.blend,
                    "context": settings.context, **stats,
                },
            },
            has_audio=plan.info.audio_codec is not None,
        )
