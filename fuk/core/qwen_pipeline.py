"""
Qwen Pipeline Runner for FUK

Handles all Qwen-family image generation:
  - qwen_image (base t2i)
  - qwen_image_2512 (improved quality)
  - qwen_edit (multi-image editing)
  - qwen_control_union (in-context structural control)
  - qwen_eligen (entity-level composition via masks + prompts)

Each variant is driven by models.json — adding a new Qwen model
typically requires zero code changes here. Only override when a
variant needs genuinely different generation logic.
"""

from __future__ import annotations

import math
import time
import torch
from pathlib import Path
from typing import Optional, Dict, Any, List, Union

from pipeline_base import PipelineRunner, _log, _lora_label, GenerationCancelled  # noqa: F401
from perf_monitor import record_timing


# --- Patch DiffSynth's input-image embedder for "Detail Bias" -------------
# When input_image is None (pure t2i, qwen-edit, qwen-control all hit this
# branch since they route inputs through edit_image / context_image), the
# vendor code returns raw noise regardless of denoising_strength. The
# scheduler, meanwhile, builds a truncated sigma schedule starting at
# sigmas[0] < 1. Scaling the noise by sigmas[0] makes the starting latent
# consistent with the schedule — equivalent to ComfyUI's KSampler behavior
# on an empty latent. At denoising_strength=1.0 this is a no-op (sigmas[0]=1.0).
from diffsynth.pipelines.qwen_image import QwenImageUnit_InputImageEmbedder as _QwenInputEmbedder

_qwen_input_embedder_original = _QwenInputEmbedder.process

def _qwen_input_embedder_patched(self, pipe, input_image, noise, tiled, tile_size, tile_stride):
    if input_image is None:
        sigma_start = pipe.scheduler.sigmas[0]
        return {"latents": noise * sigma_start, "input_latents": None}
    return _qwen_input_embedder_original(self, pipe, input_image, noise, tiled, tile_size, tile_stride)

_QwenInputEmbedder.process = _qwen_input_embedder_patched


# Floor for the refine pass. Scaling steps by denoising_strength keeps step SIZE
# consistent between the two passes, but a small strength must not round down to
# a pass too short to resolve anything.
MIN_REFINE_STEPS = 4


# GenerationCancelled and the per-step preview/cancel hook moved to
# pipeline_base so Krea-2 could share one implementation. Re-exported above so
# existing `from qwen_pipeline import GenerationCancelled` keeps working.


class QwenPipelineRunner(PipelineRunner):
    """
    Runner for all Qwen image generation pipelines.
    """

    pipeline_family = "image"

    def generate(
        self,
        prompt: str,
        output_path: Path,
        model: str = "qwen_image",
        # Size
        width: int = None,
        height: int = None,
        # Generation params
        seed: Optional[int] = None,
        steps: Optional[int] = None,
        guidance_scale: Optional[float] = None,
        cfg_scale: Optional[float] = None,
        denoising_strength: Optional[float] = None,
        negative_prompt: Optional[str] = None,
        # LoRA
        lora: Optional[str] = None,
        lora_multiplier: float = 1.0,
        loras: Optional[List[Dict[str, Any]]] = None,
        # Control / edit inputs
        control_image: Optional[Union[Path, List[Path]]] = None,
        context_image: Optional[Any] = None,
        # EliGen — entity masks (directory of PNGs or .psd file)
        eligen_source: Optional[Union[str, Path]] = None,
        eligen_alpha: Optional[float] = None,  # Override model LoRA strength
        # Inpainting. input_image is the picture being repainted and supplies
        # the latents the mask blends against; on an edit model it sits
        # alongside edit_image, which stays reference material.
        input_image: Optional[Path] = None,
        mask_path: Optional[Path] = None,
        inpaint_blur_size: Optional[int] = None,
        inpaint_blur_sigma: Optional[float] = None,
        # Soft mask edge in pixels. Drives the latent blur when the two blur
        # values above are not given, and the feather of the pixel composite.
        inpaint_feather: Optional[int] = None,
        # Paste the original pixels back outside the mask after decoding.
        inpaint_preserve: bool = True,
        # VRAM
        vram_preset: Optional[str] = None,
        # Live diffusion preview: callback(step:int, total:int, pil_image) called a
        # few times mid-denoise. Opt-in; None => zero overhead / unchanged path.
        preview_callback: Optional[Any] = None,
        # cancel_check() -> bool, polled each step; True aborts (GenerationCancelled).
        cancel_check: Optional[Any] = None,
        # Misc
        save_latent: bool = True,
        infer_steps: Optional[int] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """Generate an image using a Qwen pipeline."""
        start_time = time.time()
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        model_type = self.resolve_model_type(model)
        entry = self.get_model_entry(model_type)
        supports = set(entry.get("supports", []))
        pipe_defaults = dict(entry.get("pipeline_kwargs", {}))

        # --- Resolve parameters against defaults ---
        defaults = self.get_family_defaults()
        width = width or defaults.get("width", 1024)
        height = height or defaults.get("height", 1024)
        num_steps = steps or infer_steps or defaults.get("steps", 28)
        effective_cfg = cfg_scale or guidance_scale or defaults.get("cfg_scale", 5.0)
        negative_prompt = negative_prompt or defaults.get("negative_prompt", "")
        denoise = (denoising_strength if denoising_strength is not None
                   else defaults.get("denoising_strength", 0.85))

        # --- Inherit dimensions from source image (all non-t2i modes) ---
        # For edit with multiple inputs, first image is the master.
        # Keeps latent dimensions consistent with the source — avoids
        # VAE rounding mismatches in layer stacks and downstream compositing.
        # When inpainting, the picture being repainted wins: its latents have to
        # line up with the noise, where an edit image is only reference material.
        inpainting = "inpaint" in supports and bool(input_image)
        source_path = self._resolve_source_image(
            input_image if inpainting else control_image, context_image, eligen_source)
        if source_path:
            from PIL import Image as _PILImage
            try:
                with _PILImage.open(str(source_path)) as src:
                    src_w, src_h = src.size
                # Round to nearest 16-multiple — Qwen's ShapeChecker uses ceiling-16
                # rounding internally. Pre-rounding here ensures the edit image
                # (resized by resolve_image_list) matches the noise tensor dimensions
                # exactly. Using 8-rounding here + 16-rounding inside the pipeline
                # causes a 1-token mismatch that produces ghosting / crop artifacts.
                src_w = ((src_w + 15) // 16) * 16
                src_h = ((src_h + 15) // 16) * 16
                if src_w > 0 and src_h > 0:
                    width, height = src_w, src_h
                    _log(self.log_prefix, f"Inherited dimensions from source: {width}x{height}")
            except Exception as e:
                _log(self.log_prefix, f"Could not read source image dimensions: {e}", "warning")

        # --- In-context control: two-stage when the target exceeds the trained budget ---
        # The context image is resized to the GENERATION size before it is encoded
        # (qwen_image.py QwenImageUnit_ContextImageEmbedder), so its own resolution
        # is irrelevant — the token sequence is (h//16)*(w//16) doubled by the
        # concatenated context, driven by the output size alone. Feeding a small
        # control map and generating large does not help; it is simply upsampled.
        #
        # The Control-Union LoRA was trained at --max_pixels 1048576. At 1920x1088
        # the sequence is 2x that, and the model stops treating the context tokens
        # as an abstraction and starts painting the skeleton into the output.
        #
        # So: denoise at the trained budget WITH control, then upscale and refine at
        # the requested size WITHOUT it. By the refine pass the pose is already in
        # the pixels, so the control has nothing left to contribute and the second
        # pass never pays the doubled sequence.
        budget = int(self.get_constraints(entry).get("max_pixels") or 0)
        control_is_in_context = (
            entry.get("parameter_map", {}).get("control_input") == "context_image"
            and bool(control_image or context_image)
        )
        two_stage = bool(
            budget and control_is_in_context and (width * height) > budget
            and kwargs.get("control_two_stage", defaults.get("control_two_stage", True))
        )
        stage1_w = stage1_h = None
        _refine_arg = kwargs.get("control_refine_denoise")
        refine_denoise = float(_refine_arg if _refine_arg is not None
                               else defaults.get("control_refine_denoise", 0.4))
        # 0 would refine nothing and 1 would throw stage 1 away entirely.
        refine_denoise = min(0.95, max(0.05, refine_denoise))
        # Drop the control LoRA for the refine pass (see suspend_model_lora).
        # An explicit None means "not set", not False.
        _drop_arg = kwargs.get("control_refine_drop_lora")
        refine_drop_lora = bool(_drop_arg if _drop_arg is not None
                                else defaults.get("control_refine_drop_lora", True))
        # Hold the user's LoRAs out of stage 1 and bring them in for the refine
        # only (see below). Off by default: a LoRA trained WITH control (the
        # crazyAL route) belongs in stage 1, it is what lands the pose.
        _defer_arg = kwargs.get("control_defer_loras")
        defer_loras_wanted = bool(_defer_arg if _defer_arg is not None
                                  else defaults.get("control_defer_loras", False))
        if two_stage:
            stage1_w, stage1_h = self._fit_pixel_budget(width, height, budget)
            _log(self.log_prefix,
                 f"In-context control over budget ({width}x{height} = "
                 f"{width * height / 1e6:.2f}MP > {budget / 1e6:.2f}MP) — two-stage: "
                 f"control at {stage1_w}x{stage1_h}, refine at {width}x{height} "
                 f"(denoise {refine_denoise})")

        # --- Logging ---
        log_params = {
            "prompt": prompt,
            "negative_prompt": negative_prompt if negative_prompt else "(none)",
            "size": f"{width}x{height}",
            "steps": num_steps,
            "cfg_scale": effective_cfg,
            "denoising_strength": denoise,
            "seed": seed,
            "exponential_shift_mu": kwargs.get("exponential_shift_mu"),
            "lora": f"{lora} (α={lora_multiplier})" if lora else None,
            # Mirror _resolve_lora_specs' own key precedence — the web UI sends
            # {key, multiplier}, so reading only name/alpha logged every LoRA as
            # "? (α=1.0)" regardless of what was actually applied.
            "loras": [_lora_label(l) for l in (loras or [])],
        }
        if eligen_source:
            log_params["eligen_source"] = str(eligen_source)
        if eligen_alpha is not None:
            log_params["eligen_alpha"] = eligen_alpha
        self.log_generation_header("IMAGE GENERATION", model_type, entry, log_params)

        # --- Pipeline + LoRA ---
        pipe = self.get_pipeline(model_type, vram_preset=vram_preset)
        cache_key = self._cache_key(model_type, vram_preset)

        # Override model LoRA alpha if requested (e.g. EliGen / control strength slider)
        if eligen_alpha is not None:
            self.backend.override_model_lora_alpha(pipe, cache_key, eligen_alpha)

        # On a two-stage run the user's LoRAs can be held back for the refine.
        #
        # In-context control IS a LoRA on the DiT, and user LoRAs add their deltas
        # to the same weights (W' = W + sum(alpha_i * B_i A_i)), so they compete
        # directly: a style or character LoRA at 0.7 can drown the control out and
        # the pose stops landing, with nothing in the logs to say why. A LoRA
        # trained with control doesn't fight it, which is why this is opt-in;
        # anything else (a style LoRA, a character trained without control) does.
        #
        # Deferring removes the conflict instead of balancing it: stage 1 runs
        # control alone and settles pose and composition; the refine runs the
        # LoRAs over the result, by which point the pose is in the pixels. With
        # the control LoRA also dropped for the refine, the two never meet.
        user_lora_specs = self.backend._resolve_lora_specs(lora, lora_multiplier, loras)
        defer_loras = bool(two_stage and defer_loras_wanted and user_lora_specs)
        if defer_loras:
            _log(self.log_prefix,
                 f"Two-stage: holding {len(user_lora_specs)} user LoRA(s) back for the "
                 f"refine pass — " + ", ".join(Path(p).stem for p, _ in user_lora_specs))
            self.apply_loras(pipe, cache_key, None, lora_multiplier, None)
        else:
            if defer_loras_wanted and user_lora_specs and not two_stage:
                _log(self.log_prefix, "Defer LoRAs is on but this run is single-pass "
                                      "(at or under the control budget) — LoRAs apply "
                                      "throughout", "warning")
            self.apply_loras(pipe, cache_key, lora, lora_multiplier, loras)

        # --- Build pipe() kwargs ---
        pipe_kwargs = dict(
            prompt=prompt,
            seed=seed,
            num_inference_steps=num_steps,
            height=height,
            width=width,
            cfg_scale=effective_cfg,
            denoising_strength=denoise,
        )

        # Qwen-specific: exponential shift mu (timestep control)
        exponential_shift_mu = kwargs.get("exponential_shift_mu")
        if exponential_shift_mu is not None:
            pipe_kwargs["exponential_shift_mu"] = exponential_shift_mu

        # Negative prompt (if model supports it)
        if "negative_prompt" in supports and negative_prompt:
            pipe_kwargs["negative_prompt"] = negative_prompt

        # --- Map semantic inputs → model-specific params ---
        semantic_inputs = {}
        if control_image:
            semantic_inputs["edit_targets"] = control_image
            if isinstance(control_image, list):
                semantic_inputs["control_input"] = control_image[0] if control_image else None
            else:
                semantic_inputs["control_input"] = control_image
        if context_image:
            semantic_inputs["control_input"] = context_image

        mapped_inputs = self.map_inputs(model_type, semantic_inputs, width, height)
        pipe_kwargs.update(mapped_inputs)

        # --- EliGen entity masks ---
        if eligen_source and "eligen" in supports:
            eligen_kwargs = self._load_eligen_entities(eligen_source, width, height)
            pipe_kwargs.update(eligen_kwargs)

        # --- Inpainting. Qwen resizes the mask to its 8 px latent grid. ---
        inpaint_base = inpaint_mask = None
        if inpainting:
            inpaint_kwargs, inpaint_base, inpaint_mask = self.build_inpaint_inputs(
                input_image, mask_path, width, height, latent_scale=8,
                feather=inpaint_feather,
                blur_size=inpaint_blur_size, blur_sigma=inpaint_blur_sigma)
            pipe_kwargs.update(inpaint_kwargs)

        # Merge pipeline_kwargs from models.json
        pipe_kwargs.update(pipe_defaults)

        # --- Diagnostic: recover the effective exponential-shift mu ---
        # When exponential_shift_mu is left unset (auto), the Qwen scheduler derives
        # mu from the latent sequence length ((h//16)*(w//16)) via the same formula
        # used below. Recover the exact value the scheduler will use so it can be
        # surfaced in the generation metadata for diagnosing its effect on the image.
        effective_shift_mu = None
        try:
            _mu_arg = pipe_kwargs.get("exponential_shift_mu")
            if _mu_arg is not None:
                effective_shift_mu = float(_mu_arg)
            else:
                _seq_len = (height // 16) * (width // 16)
                effective_shift_mu = float(pipe.scheduler._calculate_shift_qwen_image(_seq_len))
            _log(self.log_prefix,
                 f"Exponential shift μ (effective): {effective_shift_mu:.4f} "
                 f"[{'manual' if _mu_arg is not None else 'auto'}]")
        except Exception as _mu_err:
            _log(self.log_prefix, f"Could not compute effective shift μ: {_mu_err}", "warning")

        # --- VAE decode guard ---
        # Installed first so it sits innermost: both the preview decodes and the
        # final one fall back to tiling rather than OOMing after a full denoise.
        decode_guard_cleanup = self.install_vae_decode_guard(pipe)

        # --- Generate ---
        # Log what's actually going to the pipe
        if "negative_prompt" in pipe_kwargs:
            neg = pipe_kwargs["negative_prompt"]
            _log(self.log_prefix, f"  ✓ negative_prompt in pipe_kwargs ({len(neg)} chars): {neg[:60]}...", "success")
        else:
            _log(self.log_prefix, "  ✗ negative_prompt NOT in pipe_kwargs", "warning")

        # The preview hook and latent capture belong to the pass that produces the
        # final image. On a two-stage run that is the refine pass, so they are
        # installed below, after stage 1 — latent capture grabs the FIRST decode it
        # sees, and installing it up front would hand back stage 1's latent.
        preview_cleanup = None
        latent_path, cleanup_hook = None, None
        model_lora_suspended = False

        def _install_final_hooks(total_steps):
            nonlocal preview_cleanup, latent_path, cleanup_hook
            if preview_callback is not None or cancel_check is not None:
                # Grab the un-hooked VAE decode BEFORE latent capture wraps it, so
                # preview decodes don't trip the "capture first decode" logic.
                preview_cleanup = self._install_preview_hook(
                    pipe, preview_callback, cancel_check, total_steps,
                    original_vae_decode=pipe.vae.decode,
                )
            latent_path, cleanup_hook = self.setup_latent_capture(
                pipe, output_path, save_latent, model_type)

        try:
            # --- Stage 1: in-context control, at the LoRA's trained pixel budget ---
            if two_stage:
                s1_kwargs = dict(pipe_kwargs)
                s1_kwargs.update(width=stage1_w, height=stage1_h)
                s1_preview = None
                if preview_callback is not None or cancel_check is not None:
                    s1_preview = self._install_preview_hook(
                        pipe, preview_callback, cancel_check, num_steps,
                        original_vae_decode=pipe.vae.decode,
                    )
                try:
                    _t_s1 = time.perf_counter()
                    with torch.inference_mode():
                        stage1_image = pipe(**s1_kwargs)
                    _log(self.log_prefix,
                         f"[timing] stage 1 (control @ {stage1_w}x{stage1_h}): "
                         f"{time.perf_counter() - _t_s1:.1f}s")
                finally:
                    if s1_preview:
                        s1_preview()

                # Hand stage 1 to the refine pass at the requested size and drop the
                # control: the structure is in the pixels now, so keeping it would
                # only re-impose the doubled sequence this split exists to avoid.
                from PIL import Image as _PILImage
                for key in mapped_inputs:
                    pipe_kwargs.pop(key, None)
                pipe_kwargs["input_image"] = stage1_image.resize(
                    (width, height), _PILImage.Resampling.LANCZOS)
                pipe_kwargs["denoising_strength"] = refine_denoise

                # Dropping the context image is only half of "dump the control":
                # the control LoRA's deltas are still on the DiT and would shape
                # every refine step. Take it off too, so the refine is the base
                # model plus the user's LoRAs. Restored in the finally below.
                if refine_drop_lora:
                    model_lora_suspended = self.backend.suspend_model_lora(
                        pipe, cache_key,
                        user_specs=user_lora_specs if defer_loras else None)
                if defer_loras and not model_lora_suspended:
                    # Control LoRA stays (asked to, or it's fused): stack the
                    # deferred LoRAs onto it the usual way.
                    self.apply_loras(pipe, cache_key, lora, lora_multiplier, loras)

                # Scale the refine pass's step count by how much of the trajectory
                # it actually runs. denoising_strength only moves the STARTING
                # sigma — set_timesteps_qwen_image still emits num_inference_steps
                # sigmas regardless — so a 0.4 refine asked for 20 steps was doing a
                # full 20 over a short range, i.e. 40 steps total for a 20-step
                # request. Scaling keeps the step SIZE consistent between passes.
                s2_steps = max(MIN_REFINE_STEPS, int(round(num_steps * refine_denoise)))
                pipe_kwargs["num_inference_steps"] = s2_steps
                _log(self.log_prefix,
                     f"Refine pass: {s2_steps} steps (={num_steps} x {refine_denoise}), "
                     f"{num_steps + s2_steps} total for this generation")

                denoise = refine_denoise

            _install_final_hooks(pipe_kwargs.get("num_inference_steps", num_steps))
            _t_pipe = time.perf_counter()
            with torch.inference_mode():
                image = pipe(**pipe_kwargs)
            _pipe_s = time.perf_counter() - _t_pipe
            _log(self.log_prefix, f"[timing] pipe() denoise+decode: {_pipe_s:.1f}s")
            record_timing(f"denoise_per_step:{model_type}:{width}x{height}",
                          _pipe_s / max(1, num_steps))
            if inpaint_mask is not None and inpaint_preserve:
                image = self.composite_inpaint(
                    inpaint_base, image, inpaint_mask, feather=inpaint_feather or 0)
            image.save(output_path)

            elapsed = time.time() - start_time
            _log(self.log_prefix, f"Image saved: {output_path} ({elapsed:.1f}s)", "success")

            return self.success_result(
                output_path=output_path,
                latent_path=latent_path,
                seed=seed,
                elapsed=elapsed,
                params={
                    "prompt": prompt, "seed": seed,
                    "steps": num_steps, "size": f"{width}x{height}",
                    "cfg_scale": effective_cfg,
                    "denoising_strength": denoise,
                    **({"control_two_stage": f"{stage1_w}x{stage1_h} -> {width}x{height}",
                        "control_refine_denoise": refine_denoise,
                        "control_refine_lora_dropped": model_lora_suspended,
                        "control_loras_deferred": defer_loras}
                       if two_stage else {}),
                },
                exponential_shift_mu_used=effective_shift_mu,
            )
        except GenerationCancelled:
            _log(self.log_prefix, "Generation cancelled at step boundary", "warning")
            # pipe.__call__ never reached its own load_models_to_device([]) —
            # without this the promoted weights stay on the GPU for good.
            self.release_pipeline_vram(pipe)
            raise
        except Exception as e:
            _log(self.log_prefix, f"Image generation failed: {e}", "error")
            self.release_pipeline_vram(pipe)
            raise
        finally:
            # Before anything else unwinds: the cached pipeline must leave this
            # call with the LoRA stack its bookkeeping describes, cancelled or not.
            if model_lora_suspended:
                self.backend.resume_model_lora(pipe, cache_key)
            if preview_cleanup:
                preview_cleanup()
            if cleanup_hook:
                cleanup_hook()
            # Last, because it was installed first — latent capture restores
            # vae.decode to the guard, and only then can the guard unwind to
            # the class method.
            if decode_guard_cleanup:
                decode_guard_cleanup()

    # ------------------------------------------------------------------
    # Source image resolution
    # ------------------------------------------------------------------

    @staticmethod
    def _fit_pixel_budget(width: int, height: int, budget: int, div: int = 16):
        """Largest width x height within `budget` pixels that keeps the aspect ratio
        and lands on the latent grid.

        Rounds DOWN to the grid on purpose: snap_to_grid rounds up, so rounding up
        here would put the result back over the budget it exists to enforce.
        """
        scale = math.sqrt(budget / float(width * height))
        w = max(div, int(width * scale) // div * div)
        h = max(div, int(height * scale) // div * div)
        return w, h

    @staticmethod
    def _resolve_source_image(
        control_image: Optional[Union[Path, List[Path]]],
        context_image: Optional[Any],
        eligen_source: Optional[Union[str, Path]],
    ) -> Optional[Path]:
        """
        Return the master source image path for dimension inheritance.

        Priority: control_image (first if list) → context_image → None.
        eligen_source may be a directory or .ora/.psd file; resolution
        inheritance for eligen is handled upstream in the web server.
        Returns None for pure t2i (no source images at all).
        """
        if control_image:
            if isinstance(control_image, list):
                candidate = control_image[0] if control_image else None
            else:
                candidate = control_image
            if candidate:
                p = Path(str(candidate))
                if p.exists() and p.is_file():
                    return p

        if context_image:
            p = Path(str(context_image))
            if p.exists() and p.is_file():
                return p

        return None

    # ------------------------------------------------------------------
    # EliGen support
    # ------------------------------------------------------------------

    def _load_eligen_entities(
        self,
        source: Union[str, Path],
        width: int,
        height: int,
    ) -> dict:
        """
        Load EliGen entity masks from a directory or PSD file.
        
        Returns pipe kwargs: eligen_entity_prompts + eligen_entity_masks
        """
        from eligen_loader import EliGenLoader

        source = Path(source)
        if not source.exists():
            _log(self.log_prefix, f"EliGen source not found: {source}", "warning")
            return {}

        loader = EliGenLoader()
        entities = loader.load(source, width=width, height=height)

        if not entities:
            _log(self.log_prefix, "No EliGen entities found", "warning")
            return {}

        prompts = [prompt for prompt, _ in entities]
        masks = [mask for _, mask in entities]

        _log(self.log_prefix,
             f"EliGen: {len(entities)} entities — {', '.join(prompts)}", "success")

        return {
            "eligen_entity_prompts": prompts,
            "eligen_entity_masks": masks,
        }