"""LTX-2's sliced feed-forward: same answer as the whole one, weights fetched once.

No GPU: small layers on the CPU, with the slice sizes turned down to match.
"""

from __future__ import annotations

import inspect
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "fuk"))
sys.path.insert(0, str(ROOT / "fuk" / "core"))

import ltx_memory
from core import fp8_compute
from diffsynth.core.vram.layers import AutoWrappedLinear
from diffsynth.models.ltx2_dit import FeedForward

TOKENS = 70        # not a multiple of the slice: the last one is short


@pytest.fixture(autouse=True)
def _small_slices(monkeypatch):
    monkeypatch.setattr(ltx_memory, "CHUNK_ABOVE", 20)
    monkeypatch.setattr(ltx_memory, "CHUNK", 16)


def _ff():
    torch.manual_seed(0)
    return FeedForward(16, 16, bias=False)


def _wrap(linear, name):
    cfg = {f"{state}_{what}": value for state in ("offload", "onload", "preparing", "computation")
           for what, value in (("dtype", torch.float32), ("device", "cpu"))}
    layer = AutoWrappedLinear(linear, **cfg, vram_limit=None, name=name)
    layer.onload()
    return layer


def _wrapped_ff(lora=False):
    ff = _ff()
    ff.net[0].proj, ff.net[2] = _wrap(ff.net[0].proj, "proj"), _wrap(ff.net[2], "out")
    if lora:
        for layer in (ff.net[0].proj, ff.net[2]):
            layer.lora_A_weights.append(torch.randn(4, layer.in_features))
            layer.lora_B_weights.append(torch.randn(layer.out_features, 4))
    return ff


@pytest.mark.parametrize("make", [_ff, _wrapped_ff, lambda: _wrapped_ff(lora=True)],
                         ids=["bare", "offloaded", "offloaded with LoRA"])
def test_slices_match_the_whole(make):
    ff, x = make(), torch.randn(2, TOKENS, 16)
    with torch.no_grad():
        whole = ltx_memory._forward_original(ff, x)
        # Rounding only: slices can take a different matmul path.
        assert (ff(x) - whole).abs().max() < 1e-6 * whole.abs().max()


def test_lora_is_not_lost():
    x = torch.randn(1, TOKENS, 16)
    with torch.no_grad():
        assert not torch.allclose(_wrapped_ff(lora=True)(x), _wrapped_ff()(x), atol=1e-2)


def _widths(ff, x):
    """Token count of every call into the first linear."""
    seen, layer = [], ff.net[0].proj
    original = layer.linear_forward
    layer.linear_forward = lambda x, w, b: (seen.append(x.shape[1]), original(x, w, b))[1]
    ff(x)
    return seen


def test_only_long_clips_are_sliced():
    with torch.no_grad():
        assert _widths(_wrapped_ff(), torch.randn(1, 20, 16)) == [20]
        assert _widths(_wrapped_ff(), torch.randn(1, TOKENS, 16)) == [16, 16, 16, 16, 6]


def test_training_is_not_sliced():
    assert _widths(_wrapped_ff(), torch.randn(1, TOKENS, 16)) == [TOKENS]


def test_weights_are_fetched_once_not_per_slice():
    ff = _wrapped_ff()
    calls = []
    for layer in (ff.net[0].proj, ff.net[2]):
        original = layer.computation
        layer.computation = lambda original=original: (calls.append(1), original())[1]
    with torch.no_grad():
        ff(torch.randn(1, TOKENS, 16))
    assert len(calls) == 2


def test_other_layer_types_are_called_whole():
    class Prefetching(AutoWrappedLinear):
        def forward(self, x):
            return super().forward(x) + 1

    layer = _wrap(torch.nn.Linear(16, 16, bias=False), "proj")
    layer.__class__ = Prefetching
    assert ltx_memory._loaded(layer) is layer


def test_fp8_hook_is_used(monkeypatch):
    m = torch.nn.Module()
    m.blocks = torch.nn.ModuleList([torch.nn.Module()])
    m.blocks[0].ff = ff = _wrapped_ff()
    calls = []
    monkeypatch.setattr(fp8_compute, "fp8_linear", lambda x, w, b=None: (
        calls.append(x.shape[1]), torch.nn.functional.linear(x, w, b))[1])
    assert fp8_compute.attach(m) == 2
    with torch.no_grad():
        ff(torch.randn(1, TOKENS, 16))
    assert calls == [n for n in (16, 16, 16, 16, 6) for _ in range(2)]


def test_vendor_forwards_are_the_ones_copied():
    """_loaded and _forward_sliced restate these; a DiffSynth bump that changes them must be re-read."""
    body = [line.strip() for line in inspect.getsource(AutoWrappedLinear.forward).splitlines()[1:]]
    assert body == [
        "if self.state == 1 and (self.vram_limit is None or self.check_free_vram()):",
        "self.preparing()",
        "weight, bias = self.computation()",
        "out = self.linear_forward(x, weight, bias)",
        "if len(self.lora_A_weights) > 0:",
        "out = self.lora_forward(x, out)",
        "return out",
    ]
    ff = _ff()
    assert [type(m).__name__ for m in ff.net] == ["GELUApprox", "Identity", "Linear"]
    x = torch.randn(1, 4, 16)
    assert torch.equal(ff.net[0](x), torch.nn.functional.gelu(ff.net[0].proj(x), approximate="tanh"))


def test_applied_by_the_backend_and_above_sizes_that_already_ran():
    backend = (ROOT / "fuk" / "core" / "diffsynth_backend.py").read_text(encoding="utf-8")
    assert "\nimport ltx_memory" in backend
    assert FeedForward.forward is ltx_memory._forward_sliced


def test_limit_leaves_a_plain_1080p_clip_alone():
    source = (ROOT / "fuk" / "core" / "ltx_memory.py").read_text(encoding="utf-8")
    limit = int(source.split("CHUNK_ABOVE = ")[1].split()[0].replace("_", ""))
    tokens = lambda w, h, frames: (w // 32) * (h // 32) * ((frames - 1) // 8 + 1)
    plain = tokens(1920, 1088, 161)
    assert plain <= limit < plain + tokens(960, 544, 161)   # with Union Control's half-size clip
