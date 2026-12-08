"""
LTX-2.5 SDR -> HDR — subprocess driver.

Not imported by FUK. ltx_hdr_backend launches this file with the vendored
LTX-2 packages on PYTHONPATH, the same way seedvr2_backend launches the
SeedVR2 CLI.

Why a driver of our own rather than `python -m ltx_pipelines.hdr_ic_lora`
    Upstream's main() is about thirty lines around HDRICLoraPipeline, and it
    gets several things wrong for FUK:

    1. It requires an 8k+1 frame count and refuses anything else. FUK pads the
       source up to the next 8k+1 by holding the last frame, so the decoded
       clip has to be trimmed back before anything is written. Trimming the
       tensor here means the EXRs and the HLG master are both written at the
       source length; trimming afterwards would mean deleting EXR files and
       re-encoding the master.
    2. It writes at round(fps). The HDR encode path takes a float, so a
       23.976 source keeps its rate here instead of coming back at 24.
    3. It encodes the whole clip as one chunk with the pipeline still alive,
       which OOMs on 24GB at 121 frames of 1080p (see the encode call).
    4. A decode OOM throws away the denoise. Upstream sizes its decode tiles
       once, from free VRAM before denoising starts, and its estimate counts
       activations at 2 bytes while the HDR path decodes in float32. On a 24GB
       card a 121-frame 1080p clip denoised for eight minutes and then died on
       the first decode tile. _retry_decode_on_oom re-plans the tiling at half
       the budget and decodes the same latent again.

    5. A still (--still-exr) is written as one EXR and a tonemapped PNG, not
       an EXR folder plus an HLG movie. Upstream's HLG encoder also refuses
       odd dimensions, which stills often have, and the EXR writer does not.

    Everything else — the pipeline, the ACEScct transforms, seam keyframes,
    keyframe-aware decode, the EXR + HLG writers — is upstream's, unchanged.

Stats
    Before encoding, _measure compares the HDR output with the SDR source,
    pixel for pixel (same size, same frame order), and the numbers ride back in
    FUK_RESULT as "stats" for the Postprocess panel. All of it is luminance (Y,
    Rec.709 weights) of scene-linear Rec.709, whatever the EXR colour space.

Output protocol
    Upstream's own logging goes to stdout as-is (the host parses it for
    progress). The last line is `FUK_RESULT {json}`; the host treats a run
    without it as failed.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
from pathlib import Path

import torch

log = logging.getLogger("fuk.ltx_hdr")

# Each retry halves the budget handed to upstream's tiling planner. Three
# retries reach an eighth of the original — below that the planner finds no
# legal tile and raises, which ends the loop anyway.
_DECODE_RETRIES = 3

# Frames per encode chunk. EXR numbering runs on across chunks upstream.
_ENCODE_CHUNK_FRAMES = 16


# Fine log2-luminance histogram the percentiles are read from: 0.01-stop bins.
_FINE_LO, _FINE_HI, _FINE_STEP = -16.0, 8.0, 0.01
# The histogram the UI draws: half-stop bins, ends folded in.
_SHOW_LO, _SHOW_HI, _SHOW_STEP = -10.0, 6.0, 0.5
# log2(out/source) histogram the midtone gain is read from.
_RATIO_LO, _RATIO_HI = -8.0, 8.0
# Source pixels used for the gain: sRGB code values well clear of black and of
# clipping, where the model has no range to invent.
_MID_LO, _MID_HI = 0.10, 0.80
_LUMA = (0.2126, 0.7152, 0.0722)


def _hist(values: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    bins = round((hi - lo) / _FINE_STEP)
    return torch.histc(values.clamp(lo, hi - _FINE_STEP / 2).float(), bins=bins, min=lo, max=hi).double()


def _percentile_stops(hist: torch.Tensor, lo: float, q: float) -> float:
    cum = hist.cumsum(0)
    idx = int(torch.searchsorted(cum, cum[-1] * q).clamp(max=len(hist) - 1))
    return lo + (idx + 0.5) * _FINE_STEP


def _show_bins(fine: torch.Tensor) -> list:
    """Fold a fine histogram into the UI's half-stop bins, out-of-range into the ends."""
    per = round(_SHOW_STEP / _FINE_STEP)
    start = round((_SHOW_LO - _FINE_LO) / _FINE_STEP)
    stop = round((_SHOW_HI - _FINE_LO) / _FINE_STEP)
    show = fine[start:stop].reshape(-1, per).sum(1)
    show[0] += fine[:start].sum()
    show[-1] += fine[stop:].sum()
    return show.tolist()


def _measure(acescct_hdr: torch.Tensor, source_path: str) -> dict:
    """
    Summarise what the conversion did, for display. Never raises: a failed
    measurement costs the numbers, not the run.

    peak / p50 / p99 / p999   output luminance, linear (1.0 = diffuse white)
    above_white               share of output pixels brighter than 1.0
    source_clipped            share of source pixels with any channel at 254+
    clipped_median            median output luminance where the source clipped:
                              how far up the model rebuilt those highlights
    midtone_gain              median out/source luminance where the source sat
                              in code values 0.1-0.8: the model's own exposure
                              shift, separate from any highlight recovery
    histogram                 share of pixels per half stop, split by whether
                              the source pixel was clipped
    """
    try:
        from ltx_pipelines.utils.media_io.color_config import decode_hdr_video
        from ltx_pipelines.utils.media_io.decode import decode_video_by_frame

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        luma = torch.tensor(_LUMA, device=device)
        fine = torch.zeros(round((_FINE_HI - _FINE_LO) / _FINE_STEP), dtype=torch.float64, device=device)
        fine_clipped = torch.zeros_like(fine)
        ratio = torch.zeros(round((_RATIO_HI - _RATIO_LO) / _FINE_STEP), dtype=torch.float64,
                            device=device)
        peak, total, above, clipped = 0.0, 0, 0, 0
        compared = True

        sources = decode_video_by_frame(source_path, device=device, frame_cap=acescct_hdr.shape[0])
        for out in acescct_hdr:
            y = (decode_hdr_video(out.unsqueeze(0).to(device))[0].clamp_min(0) @ luma)
            stops = torch.log2(y.clamp_min(2.0 ** _FINE_LO))
            fine += _hist(stops, _FINE_LO, _FINE_HI)
            peak = max(peak, float(y.max()))
            above += int((y > 1.0).sum())
            total += y.numel()

            src = next(sources, None) if compared else None
            if src is None or src.shape[1:3] != y.shape:
                compared = False
                continue
            src = src[0]
            is_clipped = src.max(-1).values >= 254
            clipped += int(is_clipped.sum())
            fine_clipped += _hist(stops[is_clipped], _FINE_LO, _FINE_HI)

            code = src.float() / 255.0
            src_y = torch.where(code <= 0.04045, code / 12.92,
                                ((code + 0.055) / 1.055) ** 2.4) @ luma
            mid = (code.max(-1).values >= _MID_LO) & (code.max(-1).values <= _MID_HI)
            if mid.any():
                ratio += _hist(torch.log2(y[mid].clamp_min(1e-6) / src_y[mid].clamp_min(1e-6)),
                               _RATIO_LO, _RATIO_HI)

        def lin(stop: float) -> float:
            return round(2.0 ** stop, 4)

        stats = {
            "frames": int(acescct_hdr.shape[0]),
            "peak": round(peak, 3),
            "p50": lin(_percentile_stops(fine, _FINE_LO, 0.50)),
            "p99": lin(_percentile_stops(fine, _FINE_LO, 0.99)),
            "p999": lin(_percentile_stops(fine, _FINE_LO, 0.999)),
            "above_white": round(above / max(total, 1), 5),
            "source_clipped": None,
            "clipped_median": None,
            "midtone_gain": None,
            "histogram": {
                "lo": _SHOW_LO, "step": _SHOW_STEP,
                "all": [round(v / max(total, 1), 6) for v in _show_bins(fine)],
                "clipped": None,
            },
        }
        if compared:
            stats["source_clipped"] = round(clipped / max(total, 1), 5)
            if clipped:
                stats["clipped_median"] = lin(_percentile_stops(fine_clipped, _FINE_LO, 0.5))
            if ratio.sum() > 0:
                stats["midtone_gain"] = round(2.0 ** _percentile_stops(ratio, _RATIO_LO, 0.5), 3)
            stats["histogram"]["clipped"] = [round(v / max(total, 1), 6)
                                             for v in _show_bins(fine_clipped)]
        else:
            log.warning("Source frames did not line up with the output; "
                        "stats cover the output only")
        return stats
    except Exception as exc:  # noqa: BLE001 — display only
        log.warning("Could not measure the conversion: %s", exc)
        return None


def _hable(x):
    """Hable's filmic curve, as ffmpeg's tonemap filter implements it."""
    a, b, c, d, e, f = 0.15, 0.50, 0.10, 0.20, 0.02, 0.30
    return (x * (x * a + b * c) + d * e) / (x * (x * a + b) + d * f) - e / f


def _write_still(acescct_frame: torch.Tensor, exr_path: str, preview_path: str,
                 exr_colorspace: str) -> None:
    """
    Write one decoded frame as an EXR plus an SDR PNG preview.

    The EXR goes through the same branches as upstream's _encode_hdr_video_outputs
    so a still's EXR matches a video frame's. The preview tonemaps linear
    Rec.709 with Hable on max(R,G,B), hue preserved and no desaturation, like
    the ffmpeg chain used for video previews. Its white point is the frame's
    own bright end (99.95th percentile, at least 1.0) so recovered highlights
    roll off to white rather than clipping or sitting grey.
    """
    import numpy as np
    from PIL import Image
    from ltx_core.color.primaries import Primaries
    from ltx_pipelines.utils.media_io.color_config import EXRColorSpace, decode_hdr_video
    from ltx_pipelines.utils.media_io.exr import exr_colorspace_tag, save_exr_tensor

    color_space = EXRColorSpace[exr_colorspace.upper()]
    chunk = acescct_frame.unsqueeze(0)
    linear709 = decode_hdr_video(chunk)
    if color_space.is_log_working:
        exr = chunk.float()
    elif color_space.source_primaries is Primaries.REC709:
        exr = linear709
    else:
        exr = decode_hdr_video(chunk, out_primaries=color_space.source_primaries)
    save_exr_tensor(exr[0].cpu(), exr_path, True, color_space.source_primaries,
                    exr_colorspace_tag(color_space))

    rgb = np.maximum(linear709[0].cpu().numpy().astype(np.float32), 0.0)
    sig = rgb.max(axis=-1, keepdims=True)
    white = max(1.0, float(np.percentile(sig, 99.95)))
    mapped = np.minimum(_hable(sig) / _hable(white), 1.0)
    rgb = np.clip(rgb * (mapped / np.maximum(sig, 1e-6)), 0.0, 1.0)
    srgb = np.where(rgb <= 0.0031308, rgb * 12.92, 1.055 * np.power(rgb, 1 / 2.4) - 0.055)
    Image.fromarray((srgb * 255.0 + 0.5).astype(np.uint8)).save(preview_path)


def _retry_decode_on_oom(pipeline) -> None:
    """
    Wrap HDRICLoraPipeline._decode_video so a decode OOM retries with smaller
    tiles instead of discarding the denoised latent.

    Patches a private method of the pinned upstream checkout; if a bump changes
    its signature this fails loudly on the first decode rather than silently.
    """
    from ltx_core.devices import cuda_activation_budget_bytes
    from ltx_pipelines.utils.helpers import tiling_config_for_vae

    original = pipeline._decode_video

    def decode(video_state, tiling_config, generator, **kwargs):
        _, _, _, lat_h, lat_w = video_state.latent.shape
        budget = None
        for attempt in range(_DECODE_RETRIES + 1):
            try:
                return original(video_state, tiling_config, generator, **kwargs)
            except torch.OutOfMemoryError:
                if attempt == _DECODE_RETRIES:
                    raise
            # Outside the handler: while the exception is live its traceback
            # pins the failed decode's activations, and empty_cache frees nothing.
            gc.collect()
            torch.cuda.empty_cache()
            budget = (budget or cuda_activation_budget_bytes(pipeline.device)) // 2
            try:
                tiling_config = tiling_config_for_vae(
                    pipeline.video_decoder.checkpoint_path,
                    height=lat_h * 32,
                    width=lat_w * 32,
                    num_frames=kwargs["gen_frames"],
                    diffvae_optimization=pipeline.video_decoder.diffvae_optimization,
                    device=pipeline.device,
                    free_bytes=budget,
                    keyframes=bool(kwargs.get("generated_kf")),
                )
            except ValueError:
                # No legal tile fits this budget — surface it as the OOM it is.
                raise torch.OutOfMemoryError(
                    f"VAE decode does not fit: no tile layout within {budget / 1024**3:.1f}GB"
                ) from None
            log.warning("Decode OOM — retrying with tiling planned for %.1fGB (attempt %d/%d)",
                        budget / 1024**3, attempt + 2, _DECODE_RETRIES + 1)

    pipeline._decode_video = decode


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--input", required=True, help="SDR video (display-referred sRGB/Rec.709)")
    parser.add_argument("--keep-frames", type=int, required=True,
                        help="Source frame count before 8k+1 padding; output is trimmed to this")
    parser.add_argument("--output-path", required=True, help="HLG master .mp4; EXRs go beside it")
    parser.add_argument("--transformer-path", required=True)
    parser.add_argument("--video-vae-path", required=True)
    parser.add_argument("--hdr-lora", required=True)
    parser.add_argument("--text-embeddings", required=True)
    parser.add_argument("--exr-colorspace", default="acescg")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--offload", default="none", choices=["none", "cpu", "disk"])
    parser.add_argument("--no-quantization", action="store_true")
    parser.add_argument("--keyframe-strength", type=float, default=0.95)
    parser.add_argument("--no-keyframes", action="store_true")
    parser.add_argument("--high-quality", action="store_true")
    parser.add_argument("--still-exr", help="Write the first frame here as one EXR; no HLG movie")
    parser.add_argument("--still-preview", help="With --still-exr: the tonemapped SDR PNG")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)

    from ltx_core.model.video_vae import AUTO_TILING
    from ltx_pipelines.hdr_ic_lora import _DEFAULT_QUANTIZATION, HDRICLoraPipeline
    from ltx_pipelines.utils.media_io import EXRColorSpace, VideoInput, encode_video
    from ltx_pipelines.utils.model_paths import ModelPaths
    from ltx_pipelines.utils.types import OffloadMode

    with torch.inference_mode():
        pipeline = HDRICLoraPipeline(
            model_paths=ModelPaths.from_split(
                transformer_path=args.transformer_path,
                video_vae_path=args.video_vae_path,
            ),
            hdr_lora=args.hdr_lora,
            text_embeddings_path=args.text_embeddings,
            offload_mode=OffloadMode(args.offload),
            quantization=None if args.no_quantization else _DEFAULT_QUANTIZATION,
        )
        _retry_decode_on_oom(pipeline)

        acescct_hdr, fps = pipeline(
            video=VideoInput(path=Path(args.input), gamma_encoded=True),
            seed=args.seed,
            tiling_config=AUTO_TILING,
            high_quality_hdr=args.high_quality,
            keyframe_strength=None if args.no_keyframes else args.keyframe_strength,
        )
        generated = int(acescct_hdr.shape[0])
        acescct_hdr = acescct_hdr[: args.keep_frames]

        # Free everything the pipeline still holds before encoding, and hand
        # the encoder chunks rather than the whole clip: per chunk it makes a
        # linear Rec.709 copy for HLG and another in the EXR primaries, so one
        # 121-frame 1080p chunk wants three ~3GB float32 volumes at once. That
        # OOMed on 24GB after a successful decode.
        del pipeline
        gc.collect()
        torch.cuda.empty_cache()

        log.info("Measuring the conversion")
        stats = _measure(acescct_hdr, args.input)

        exr_dir = None
        if args.still_exr:
            log.info("Writing still EXR + SDR preview")
            _write_still(acescct_hdr[0], args.still_exr, args.still_preview, args.exr_colorspace)
        else:
            exr_dir = encode_video(
                video=iter(acescct_hdr.split(_ENCODE_CHUNK_FRAMES)),
                fps=fps,
                audio=None,
                output_path=args.output_path,
                video_chunks_number=1,
                color_space=EXRColorSpace[args.exr_colorspace.upper()],
            )

    peak = torch.cuda.max_memory_reserved() / 1024**3 if torch.cuda.is_available() else None
    print("FUK_RESULT " + json.dumps({
        "exr_dir": str(exr_dir) if exr_dir else None,
        "exr_path": args.still_exr,
        "preview_path": args.still_preview,
        "stats": stats,
        "fps": float(fps),
        "frames": int(acescct_hdr.shape[0]),
        "generated_frames": generated,
        "height": int(acescct_hdr.shape[1]),
        "width": int(acescct_hdr.shape[2]),
        "peak_vram_gb": round(peak, 2) if peak is not None else None,
    }), flush=True)


if __name__ == "__main__":
    main()
