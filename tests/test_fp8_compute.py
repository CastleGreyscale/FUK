"""FP8 compute: which linears attach() switches, and that detach() undoes it.

No GPU: the FP8 matmul itself is not run, only the choice of layers. The case
that matters is MiniMax-H3, whose NF4 checkpoints put a bitsandbytes Linear4bit
inside DiffSynth's quantized offload wrapper. The wrapper's forward is what
onloads the layer, so hooking it sent a CPU-resident packed weight into
_scaled_mm. The wrapper here copies DiffSynth's attribute pass-through, which
is what made the wrapper look like a 4-bit layer and its inner flag look like
its own.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "fuk"))

from core import fp8_compute


class QuantizedWrapper(torch.nn.Linear):
    """Stands in for DiffSynth's AutoWrappedQuantizedModule."""

    def __init__(self, module):
        torch.nn.Module.__init__(self)
        self.module = module

    def forward(self, x):
        return self.module(x)

    def __getattr__(self, name):
        if name in self.__dict__ or name == "module":
            return super().__getattr__(name)
        return getattr(self.module, name)


class WrappedLinear(torch.nn.Linear):
    """Stands in for DiffSynth's AutoWrappedLinear: forward onloads, then calls linear_forward."""

    def linear_forward(self, x, weight, bias):
        return torch.nn.functional.linear(x, weight, bias)


class CustomLinear(torch.nn.Linear):
    def forward(self, x):
        return super().forward(x) * 2


class Block(torch.nn.Module):
    def __init__(self, **linears):
        super().__init__()
        for name, layer in linears.items():
            setattr(self, name, layer)


def model_of(**linears):
    m = torch.nn.Module()
    m.blocks = torch.nn.ModuleList([Block(**linears)])
    m.proj_out = torch.nn.Linear(16, 16)  # outside the blocks: stays bf16
    m.blocks[0].norm_proj = torch.nn.Linear(16, 16)  # excluded by name
    return m


def switched(model):
    return sorted(n for n, m in model.named_modules() if m.__dict__.get("_fuk_fp8"))


def test_plain_and_wrapped_linears_are_switched():
    model = model_of(plain=torch.nn.Linear(16, 16), wrapped=WrappedLinear(16, 16))
    assert fp8_compute.attach(model) == 2
    assert switched(model) == ["blocks.0.plain", "blocks.0.wrapped"]
    assert "forward" in model.blocks[0].plain.__dict__
    assert "linear_forward" in model.blocks[0].wrapped.__dict__
    fp8_compute.detach(model)
    assert switched(model) == []
    assert "forward" not in model.blocks[0].plain.__dict__


def test_linear_subclass_with_its_own_forward_is_left_alone():
    model = model_of(custom=CustomLinear(16, 16))
    assert fp8_compute.attach(model) == 0


def test_wrapper_around_a_plain_linear_hooks_only_the_inner_layer():
    model = model_of(q=QuantizedWrapper(torch.nn.Linear(16, 16)))
    assert fp8_compute.attach(model) == 1
    assert switched(model) == ["blocks.0.q.module"]
    assert "forward" not in model.blocks[0].q.__dict__
    assert fp8_compute.attach(model) == 0  # idempotent
    fp8_compute.detach(model)
    assert switched(model) == []


def test_nf4_layer_inside_quantized_wrapper():
    bnb = pytest.importorskip("bitsandbytes")
    inner = bnb.nn.Linear4bit(16, 16, bias=False, compute_dtype=torch.bfloat16, quant_type="nf4")
    model = model_of(qkv=QuantizedWrapper(inner))
    assert fp8_compute.attach(model) == 1
    assert switched(model) == ["blocks.0.qkv.module"]
    assert model.blocks[0].qkv.__dict__.get("forward") is None
    assert inner.forward.__func__ is fp8_compute._nf4_forward
    fp8_compute.detach(model)  # used to raise: the wrapper "had" the inner flag
    assert switched(model) == []
    assert "forward" not in inner.__dict__


def test_non_float_plain_weight_is_left_alone():
    lin = torch.nn.Linear(16, 16)
    lin.weight = torch.nn.Parameter(torch.zeros(16, 16, dtype=torch.uint8), requires_grad=False)
    assert fp8_compute.attach(model_of(packed=lin)) == 0
