"""
LTX-2's feed-forward in slices, so long 1080p clips fit on a 24GB card.

The feed-forward widens every token from 4096 to 16384 numbers. Done for the
whole clip at once that is 1.6GB per tensor at 1920x1088x161 with a half-size
control video, and with a LoRA attached three of them are alive together: it is
the peak of the whole denoise step. Each token goes through on its own, so
slices give the same answer and only one slice is ever widened.

Only above CHUNK_ABOVE tokens. In bf16 slicing changes at most rounding, but
FP8 compute scales each call by its own largest value (fp8_compute.py), so a
sliced run differs slightly from an unsliced one with the same seed. The limit
sits just above 1920x1088x161 without a control video (42,840 tokens): sizes
that already ran keep giving the picture they gave before.

Importing this module applies it, like qwen_vae_patch. It is imported from
diffsynth_backend.
"""

from __future__ import annotations

import torch

from diffsynth.core.vram.layers import AutoWrappedLinear
from diffsynth.models.ltx2_dit import FeedForward

CHUNK_ABOVE = 43_000    # tokens
CHUNK = 8192            # tokens per slice: 268MB widened, in bf16

_forward_original = FeedForward.forward


def _loaded(layer):
    """The layer as a plain function of x, with its weights fetched once.

    Under the offload presets AutoWrappedLinear.forward copies weights to the
    GPU on every call unless they are resident. Calling it per slice would copy
    them once per slice, so this is that forward split in two: the part that
    gets the weights, then the part that uses them. Any other layer type (a bare
    Linear, DiffSynth's prefetching variant) is called whole for each slice.
    """
    if type(layer).forward is not AutoWrappedLinear.forward:
        return layer
    if layer.state == 1 and (layer.vram_limit is None or layer.check_free_vram()):
        layer.preparing()
    weight, bias = layer.computation()

    def run(x):
        out = layer.linear_forward(x, weight, bias)
        if len(layer.lora_A_weights) > 0:
            out = layer.lora_forward(x, out)
        return out
    return run


def _forward_sliced(self, x: torch.Tensor) -> torch.Tensor:
    # Training keeps every slice for the backward pass, so there is nothing to save.
    if x.dim() != 3 or x.shape[1] <= CHUNK_ABOVE or torch.is_grad_enabled():
        return _forward_original(self, x)
    project_in, _identity, project_out = self.net
    widen, narrow = _loaded(project_in.proj), _loaded(project_out)
    out = None
    for start in range(0, x.shape[1], CHUNK):
        part = widen(x[:, start:start + CHUNK])
        part = narrow(torch.nn.functional.gelu(part, approximate="tanh"))
        if out is None:
            out = part.new_empty(x.shape[0], x.shape[1], part.shape[-1])
        out[:, start:start + CHUNK] = part
        del part
    return out


FeedForward.forward = _forward_sliced
