"""
LTX-2.5 shot extension: add seconds after the end of a clip, or before its start.

There is no extension model. Lightricks' own Extend runs on their hosted
LTX-2.3 Pro, and neither ltx-pipelines nor DiffSynth ships an "extend" mode.
What DiffSynth does ship is retake: VAE-encode an existing clip, mark a time
range for regeneration, and denoise with everything outside that range held at
the source latents at every step (stage 2 of two-stage re-encodes and holds it
again at full size). Extension is retake on a longer canvas:

    after:   [ context: tail of the source ][ new: generated ]
    before:  [ new: generated ][ context: head of the source ]

The context is only the few seconds next to the join, not the whole source, so
the cost of an extension does not grow with the length of the clip. The
generated canvas is then spliced back onto the rest of the source.

Where the join sits matters. LTX latent j covers pixel frames 8j-7 .. 8j (frame
0 is a latent of its own), and the retake mask selects latents by *overlapping*
the region, so a latent straddling the join would be regenerated and drag a
few source frames with it. The frame counts are therefore chosen so the join
falls exactly on a latent boundary:

    after:   context 8k+1 frames, new 8m     (canvas 8(k+m)+1)
    before:  new 8j+1 frames,     context 8k (canvas 8(j+k)+1)

and the region edge is placed half a frame inside the new part.

Audio rides along the same way: the source's soundtrack (or silence when it
has none) is cut to the context window, padded with silence across the new
part, and retaken over the same seconds.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

DIRECTIONS = ("after", "before")
DEFAULT_CONTEXT_SECONDS = 3.0
# Short enough to be inaudible as a fade, long enough to hide a sample-level step.
CROSSFADE_SECONDS = 0.02


@dataclass(frozen=True)
class ExtendPlan:
    """Frame layout of one extension. Every count is in pixel frames."""
    direction: str
    fps: float
    source_frames: int
    context_frames: int
    new_frames: int

    @property
    def total_frames(self) -> int:
        """Length of the generated canvas (always 8n+1)."""
        return self.context_frames + self.new_frames

    @property
    def context_start(self) -> int:
        """Index in the source of the first context frame."""
        return (self.source_frames - self.context_frames
                if self.direction == "after" else 0)

    @property
    def output_frames(self) -> int:
        """Length of the finished clip: the whole source plus the new frames."""
        return self.source_frames + self.new_frames

    @property
    def region(self) -> Tuple[float, float]:
        """The retake region, in seconds on the canvas.

        Half a frame inside the new part on the join side, and a frame past
        the canvas on the open side, so float rounding can neither pull a
        context latent in nor leave a new one out.
        """
        if self.direction == "after":
            return ((self.context_frames + 0.5) / self.fps,
                    (self.total_frames + 1) / self.fps)
        return (-1.0 / self.fps, (self.new_frames - 0.5) / self.fps)

    @property
    def join_seconds(self) -> float:
        """Where the generated canvas starts or ends in the finished clip."""
        if self.direction == "after":
            return self.context_start / self.fps
        return self.total_frames / self.fps


def plan_extension(source_frames: int, fps: float, extend_seconds: float,
                   direction: str = "after",
                   context_seconds: float = DEFAULT_CONTEXT_SECONDS) -> ExtendPlan:
    """Lay out an extension on LTX's latent grid.

    The new part is rounded up (the clip grows by at least what was asked) and
    the context down to what the source holds, so a short source still works
    with whatever it has.
    """
    if direction not in DIRECTIONS:
        raise ValueError(f"extend direction must be one of {DIRECTIONS}, got {direction!r}")
    if not fps or fps <= 0:
        raise ValueError("could not read the source clip's frame rate")
    if extend_seconds is None or extend_seconds <= 0:
        raise ValueError("extend_seconds must be more than 0")
    if source_frames < 9:
        raise ValueError(f"the source clip is too short to extend ({source_frames} frames; "
                         f"need at least 9)")

    wanted_new = max(1, math.ceil(extend_seconds * fps))
    wanted_ctx = max(1, round((context_seconds or DEFAULT_CONTEXT_SECONDS) * fps))
    wanted_ctx = min(wanted_ctx, source_frames)

    if direction == "after":
        new = 8 * math.ceil(wanted_new / 8)                          # 8m
        k = max(1, (min(wanted_ctx, source_frames) - 1) // 8)
        context = 8 * k + 1                                          # 8k+1
    else:
        new = 8 * math.ceil(max(0, wanted_new - 1) / 8) + 1          # 8j+1
        k = max(1, min(wanted_ctx, source_frames) // 8)
        context = 8 * k                                              # 8k
    if context > source_frames:
        raise ValueError(f"the source clip is too short to extend ({source_frames} frames)")
    return ExtendPlan(direction=direction, fps=float(fps), source_frames=int(source_frames),
                      context_frames=context, new_frames=new)


def build_canvas(context: list, plan: ExtendPlan) -> list:
    """Context frames placed on the canvas, the new part padded by repeating the
    frame at the join. The padding is all inside the retake region, so its
    content is replaced; repeating the edge just keeps the VAE input tame."""
    if len(context) != plan.context_frames:
        raise ValueError(f"expected {plan.context_frames} context frames, got {len(context)}")
    if plan.direction == "after":
        return list(context) + [context[-1]] * plan.new_frames
    return [context[0]] * plan.new_frames + list(context)


def splice_frames(source: list, generated: list, plan: ExtendPlan) -> list:
    """The finished clip: the untouched part of the source plus the whole canvas.

    The canvas's context frames are used rather than the source's own, so the
    join between old and new footage sits inside one denoise and one decode;
    the cut back to the source falls at the far end of the context, where the
    canvas holds the source's own (re-encoded) frames.
    """
    if len(generated) != plan.total_frames:
        raise ValueError(f"expected {plan.total_frames} generated frames, got {len(generated)}")
    if plan.direction == "after":
        return list(source[:plan.context_start]) + list(generated)
    return list(generated) + list(source[plan.context_frames:])


# ----------------------------------------------------------------------------
# Media
# ----------------------------------------------------------------------------

def read_source_frames(path: Path, width: int, height: int) -> list:
    """Every frame of the source, at the generation size (aspect-preserving
    crop, as the rest of the LTX runner loads video)."""
    from diffsynth.utils.data import VideoData
    return VideoData(str(path), height=height, width=width).raw_data()


def read_audio(path: Path, sample_rate: int):
    """The source's soundtrack as a float32 [2, samples] tensor at `sample_rate`,
    or None when it has no audio stream."""
    import av
    import numpy as np
    import torch

    chunks = []
    with av.open(str(path)) as container:
        if not container.streams.audio:
            return None
        stream = container.streams.audio[0]
        # Only surround is downmixed by the resampler. Its mono -> stereo upmix
        # drops 3dB, so mono is kept as mono here and duplicated below at full
        # level, as DiffSynth's convert_to_stereo does.
        layout = "stereo" if stream.codec_context.channels > 2 else None
        resampler = av.AudioResampler(format="fltp", layout=layout, rate=int(sample_rate))
        for frame in container.decode(stream):
            for out in resampler.resample(frame):
                chunks.append(out.to_ndarray())
        for out in resampler.resample(None):
            chunks.append(out.to_ndarray())
    if not chunks:
        return None
    audio = torch.from_numpy(np.concatenate(chunks, axis=1).astype(np.float32))
    return audio.repeat(2, 1) if audio.shape[0] == 1 else audio


def fit_audio(audio, samples: int):
    """Trim or zero-pad [C, S] audio to exactly `samples`."""
    import torch
    if audio.shape[-1] >= samples:
        return audio[..., :samples]
    pad = torch.zeros(*audio.shape[:-1], samples - audio.shape[-1], dtype=audio.dtype)
    return torch.cat([audio, pad], dim=-1)


def canvas_audio(source_audio, plan: ExtendPlan, sample_rate: int):
    """The retake audio: the context window's sound, silence across the new
    part, exactly the canvas's length. Silence throughout for a silent source,
    so the model still has a fixed context to continue from."""
    import torch
    rate = int(sample_rate)
    total = round(plan.total_frames / plan.fps * rate)
    ctx_len = round(plan.context_frames / plan.fps * rate)
    if source_audio is None:
        return torch.zeros(2, total)
    src = fit_audio(source_audio, round(plan.source_frames / plan.fps * rate))
    if plan.direction == "after":
        ctx = src[..., src.shape[-1] - ctx_len:]
        return fit_audio(ctx, total)
    ctx = src[..., :ctx_len]
    pad = torch.zeros(ctx.shape[0], total - ctx.shape[-1], dtype=ctx.dtype)
    return torch.cat([pad, ctx], dim=-1)


def splice_audio(source_audio, generated_audio, plan: ExtendPlan, sample_rate: int):
    """The finished soundtrack, matched to splice_frames.

    The generated audio is used across the whole canvas, as the frames are;
    the source's own sound takes over at the far end of the context, with a
    short crossfade so the two VAE round-trips cannot meet as a click.
    """
    import torch
    rate = int(sample_rate)
    gen = generated_audio.detach().to(torch.float32).cpu()
    if gen.ndim == 3:
        gen = gen[0]
    gen = fit_audio(gen, round(plan.total_frames / plan.fps * rate))
    channels = gen.shape[0]
    src_len = round(plan.source_frames / plan.fps * rate)
    if source_audio is None:
        src = torch.zeros(channels, src_len)
    else:
        src = fit_audio(source_audio.to(torch.float32), src_len)
        if src.shape[0] != channels:
            src = src.mean(0, keepdim=True).expand(channels, -1).clone()

    keep = round(plan.context_frames / plan.fps * rate)
    fade = min(round(CROSSFADE_SECONDS * rate), keep)
    if plan.direction == "after":
        head_len = src_len - keep
        head, tail = src[..., :head_len], src[..., head_len:head_len + fade]
        out = torch.cat([head, gen], dim=-1)
        if fade:
            ramp = torch.linspace(0.0, 1.0, fade)
            out[..., head_len:head_len + fade] = tail * (1 - ramp) + gen[..., :fade] * ramp
        return out
    rest = src[..., keep:]
    out = torch.cat([gen, rest], dim=-1)
    if fade:
        g_end = gen.shape[-1]
        ramp = torch.linspace(0.0, 1.0, fade)
        out[..., g_end - fade:g_end] = (gen[..., g_end - fade:] * (1 - ramp)
                                         + src[..., keep - fade:keep] * ramp)
    return out


def source_fps(path: Path) -> float:
    """The source's frame rate, from ffprobe (OpenCV fallback)."""
    from video_utils import get_video_info
    return float(get_video_info(Path(path))["fps"])


def describe(plan: ExtendPlan) -> List[str]:
    """Log lines for the generation header."""
    def s(frames: int) -> str:
        return f"{frames / plan.fps:.2f}s"
    return [
        f"direction {plan.direction}, source {plan.source_frames} frames ({s(plan.source_frames)}) "
        f"@{plan.fps:g}fps",
        f"canvas {plan.total_frames} frames = context {plan.context_frames} ({s(plan.context_frames)}) "
        f"+ new {plan.new_frames} ({s(plan.new_frames)})",
        f"retake region {plan.region[0]:.3f}s – {plan.region[1]:.3f}s; "
        f"output {plan.output_frames} frames ({s(plan.output_frames)})",
    ]
