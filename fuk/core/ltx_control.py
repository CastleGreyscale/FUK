"""
Adds LTX-2.5's Union Control LoRA to a job that has a control video.

An in-context video only steers LTX through an in-context LoRA (IC-LoRA). With
none loaded the base model has never seen a reference clip in that position, so
the clip does next to nothing, while still doubling the sequence length: with no
LoRA to name a reference scale it goes in at full size, and a 1920x1088x161 job
runs out of memory on a 24GB card. Union Control reads a depth, canny or pose
clip and takes it at half size, a quarter of the tokens.

Applied to the request before the job starts, not inside the runner: a pod job is
sent every LoRA its request names, and the generation's metadata records it.

Left alone when the request lists any IC-LoRA, bypassed ones included. Another
one (Layout-To-Render, Day-To-Night...) gives the clip a different job, a listed
Union Control carries the strength the user chose, and a bypassed row is how to
turn this off. Extend and Inpaint use control_path as the clip to work on, not as
a reference, so they are skipped too.

A job with Union Control also runs two-stage unless the request says otherwise
(ltx2_pipeline.py). In one stage at 1920x1088 it left a few 32-pixel cells of
garbage per clip, at the same cells in FP8 and bf16; two-stage, which is how
Lightricks run it, had none on the same seed.

VideoTab.jsx mirrors both rules (autoControlLora, unionControlOn) to show what
will happen.
"""

import re
from typing import Any, Dict, List, Optional

CONTROL_LORA = "ltx2/IC_Union_Control"

# FUK's curated names (ltx2/IC_Clean_Plate) and Lightricks' file names
# (ltx2/ltx-2.5-22b-ic-lora-clean-plate-1.0).
_IN_CONTEXT = re.compile(r"(^|/)IC_|ic-lora", re.IGNORECASE)
_UNION_CONTROL = re.compile(r"union[-_]control", re.IGNORECASE)


def _identifiers(entry: Any) -> List[str]:
    if isinstance(entry, dict):
        return [str(entry[k]) for k in ("key", "name", "path") if entry.get(k)]
    return [str(entry)] if entry else []


def is_in_context(entry: Any) -> bool:
    """True if a LoRA row (or bare name) is an in-context LoRA."""
    return any(_IN_CONTEXT.search(i) for i in _identifiers(entry))


def uses_union_control(lora: Optional[str] = None,
                       loras: Optional[List[Dict[str, Any]]] = None) -> bool:
    """True if Union Control is among the LoRAs that will be loaded."""
    return any(_UNION_CONTROL.search(i)
               for e in [lora, *(loras or [])]
               if not (isinstance(e, dict) and e.get("bypass"))
               for i in _identifiers(e))


def needs_control_lora(supports: List[str], control_path: Optional[str],
                       lora: Optional[str] = None,
                       loras: Optional[List[Dict[str, Any]]] = None,
                       extend: bool = False, inpaint: bool = False) -> bool:
    if "in_context_videos" not in (supports or []) or not control_path:
        return False
    if extend or inpaint:
        return False
    return not any(is_in_context(e) for e in [lora, *(loras or [])])


def control_lora_entry(registry: Dict[str, dict]) -> Optional[Dict[str, Any]]:
    """The row to add, in the shape the Video tab posts, or None if the file is missing.

    No "name": the prompt checks would report a named LoRA that has no trigger
    word as a missing trigger. "auto" lets the tab drop the row again when these
    settings are loaded back from history.
    """
    known = registry.get(CONTROL_LORA)
    if known is None:
        return None
    strength = known.get("default_strength")
    return {"key": CONTROL_LORA, "multiplier": 1.0 if strength is None else strength,
            "auto": True}
