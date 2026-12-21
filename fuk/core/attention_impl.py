"""Which attention kernel DiffSynth runs, and FUK's default for it.

Since DiffSynth 2.2 every pipeline (Wan included) routes attention through
`diffsynth.core.attention.attention`, which picks one implementation at import
time — `DIFFSYNTH_ATTENTION_IMPLEMENTATION` if set, otherwise the first of
customized FA, FA4, FA3, FA2, xformers that is installed, else `torch` (SDPA).
`attention_forward()` reads that module global on every call, so changing it
takes effect on the next denoise.

Upstream dropped SageAttention from that automatic list in 2.2.0 (#1802),
which would silently move FUK — which ships sageattention and no flash-attn —
from sage onto plain SDPA for every model. `apply_attention_default()` keeps
sage as FUK's default where the automatic choice would otherwise be SDPA, except
for the DiTs that never ran sage (NO_SAGE_MODULES).
An explicit `DIFFSYNTH_ATTENTION_IMPLEMENTATION` (`fuk run --no-sage` sets
`torch`, `--attention IMPL` anything else) always wins.

Only the inference process calls this. LoRA training runs DiffSynth in its own
subprocess and keeps upstream's choice: SageAttention has no backward pass.
"""

from __future__ import annotations

import os

ENV_VAR = "DIFFSYNTH_ATTENTION_IMPLEMENTATION"

# DiffSynth registry name -> the label FUK logs (and the speed bench compares).
LABELS = {
    "customized_fa_kernel": "custom-fa",
    "flash_attention_4": "flash-attn-4",
    "flash_attention_3": "flash-attn-3",
    "flash_attention_2": "flash-attn-2",
    "sage_attention": "sage-attn",
    "xformers": "xformers",
    "torch": "sdpa",
}


def _log(message: str, level: str = "info") -> None:
    try:
        from pipeline_base import _log as base_log
        base_log("attention", message, level)
    except Exception:  # noqa: BLE001 - logging must never break generation
        print(f"[attention] {message}", flush=True)


def _module():
    from diffsynth.core.attention import attention as _attn
    return _attn


def available() -> list[str]:
    """Registry names of the kernels that imported successfully."""
    return list(_module().list_attention_implementations())


def current() -> str:
    """Registry name of the kernel the next attention call will use."""
    return _module().ATTENTION_IMPLEMENTATION


# Upstream's automatic order (attention.initialize_attention_priority), with
# sage put back between the flash kernels / xformers and SDPA.
AUTO_ORDER = ("customized_fa_kernel", "flash_attention_4", "flash_attention_3",
              "flash_attention_2", "xformers", "sage_attention")

_warned: set[str] = set()


def auto_choice() -> str:
    names = available()
    return next((n for n in AUTO_ORDER if n in names), "torch")


def set_implementation(name: str) -> str:
    """Point every DiffSynth pipeline at `name`; returns the name in force.

    A name that isn't registered (not installed, or its import failed) is
    refused with a warning and the automatic choice is used instead —
    DiffSynth would otherwise raise on every attention call.
    """
    mod = _module()
    key = name.strip().lower()
    if key not in available():
        key = auto_choice()
        if name not in _warned:
            _warned.add(name)
            _log(f"'{name}' is not available here (have: {', '.join(available()) or 'none'}); "
                 f"using {key}", "warning")
    mod.ATTENTION_IMPLEMENTATION = key
    return key


# DiTs that never ran SageAttention before 2.2: at the 2.1.9 pin Qwen-Image's
# DiT called FA3-or-SDPA itself and Krea 2's called SDPA itself; both now go
# through the shared dispatcher. Qwen-Image on sage renders solid black
# (measured on Edit-2511 at the 2.2.5 bump: black with sage, correct with SDPA),
# so these keep SDPA whenever sage is the process-wide choice. Covers every
# pipeline built on QwenImageDiT: qwen, Edit, Control-Union, EliGen, Video Edit.
NO_SAGE_MODULES = ("diffsynth.models.qwen_image_dit", "diffsynth.models.krea2_dit")


def _keep_off_sage() -> None:
    import importlib
    for name in NO_SAGE_MODULES:
        try:
            mod = importlib.import_module(name)
        except Exception as e:  # noqa: BLE001 - a model that will not import is not ours to fix here
            _log(f"{name} did not import, so it is not kept off sage: {e}", "warning")
            continue
        original = mod.attention_forward
        if getattr(original, "_fuk_no_sage", False):
            continue

        def no_sage_forward(*args, _original=original, **kwargs):
            # compatibility_mode is upstream's own "plain SDPA" route (it also
            # honours attn_mask), the same kernel these DiTs used at 2.1.9.
            if _module().ATTENTION_IMPLEMENTATION == "sage_attention":
                kwargs["compatibility_mode"] = True
            return _original(*args, **kwargs)

        no_sage_forward._fuk_no_sage = True
        mod.attention_forward = no_sage_forward


def apply_attention_default() -> str:
    """Apply FUK's attention choice; returns the registry name in force.

    Cheap after the first call (diffsynth is already imported), so call it
    before every pipeline build and generation rather than once at startup.
    An explicit DIFFSYNTH_ATTENTION_IMPLEMENTATION wins; otherwise upstream's
    automatic order with sage ahead of SDPA. Either way the NO_SAGE_MODULES
    DiTs run SDPA instead of sage.
    """
    try:
        _keep_off_sage()
        requested = os.environ.get(ENV_VAR, "").strip().lower()
        return set_implementation(requested or auto_choice())
    except Exception as e:  # noqa: BLE001 - never break generation over a perf knob
        _log(f"Could not apply the attention default: {e}", "warning")
        return "unknown"


# FUK pipeline names (models.json "pipeline") whose DiT is in NO_SAGE_MODULES.
NO_SAGE_PIPELINES = {"qwen", "qwen_video_edit", "krea2"}


def attention_backend(pipeline: str | None = None) -> str:
    """FUK's label for the kernel the next denoise will use (for logs)."""
    try:
        name = current()
        if name == "sage_attention" and pipeline in NO_SAGE_PIPELINES:
            name = "torch"
        return LABELS.get(name, name)
    except Exception as e:  # noqa: BLE001 - diagnostics must never break generation
        return f"unknown ({e})"
