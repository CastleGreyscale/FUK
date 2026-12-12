"""Regenerate fuk/config_templates/ from a live, tested config.

    venv/bin/python install/sync_templates.py [--from fuk/config] [--check]

The templates are what every new install starts from, and they drift: the
live config gets tuned and extended (new models, per-family constraints) while
the templates don't. Before v0.1 the templates were three months stale — they
still defined LTX-2 19B and had none of the constraint blocks that hide
Wan-only controls for MiniMax and LTX. Run this before a release.

Rules (everything else is copied from the live config as-is):
  * personal paths → /path/to/your/... placeholders (`fuk setup` fills in the
    user's models folder)
  * defaults_loras.json `loras` (your own LoRA list) → the template's example
  * every model in models.json ships disabled — users enable what they download
  * a default model key that doesn't exist in models.json is reported and
    replaced with the template's previous value
  * a final scan refuses to write anything that still looks personal
  * a live config file with no template is reported, and fails --check: a new
    file has to be added to fuk/config_templates/ by hand once, after which
    it's kept in step like the rest

--check exits 1 if the templates differ from what would be written (for CI or
a pre-release check) and writes nothing.
"""

from __future__ import annotations

import argparse
import copy
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
TEMPLATES = REPO / "fuk" / "config_templates"
MODELS_PLACEHOLDER = "/path/to/your/models"

# Values that belong to one user and never ship, by file → dotted key.
PATH_KEYS = {
    "defaults.json": {
        "models_root": MODELS_PLACEHOLDER,
        "tools.blender_template": "/path/to/your/template.blend",
    },
    "defaults_loras.json": {
        "defined_loras_path": f"{MODELS_PLACEHOLDER}/loras",
        "scanned_loras_path": f"{MODELS_PLACEHOLDER}/loras",
    },
}
KEEP_TEMPLATE_VALUE = {
    "defaults_loras.json": ["loras"],
    # The live comment names one machine's training folders.
    "defaults_training.json": ["_lora_training_comment"],
}
DEFAULT_MODEL_KEYS = ["image.model", "video.model"]

PERSONAL = re.compile(r"(/home/|/Users/|~/|[A-Za-z]:\\\\|\bbrad\b)", re.IGNORECASE)


def _get(d: dict, dotted: str):
    for part in dotted.split("."):
        if not isinstance(d, dict) or part not in d:
            return None
        d = d[part]
    return d


def _set(d: dict, dotted: str, value) -> None:
    parts = dotted.split(".")
    for part in parts[:-1]:
        d = d.setdefault(part, {})
    d[parts[-1]] = value


def _models_path(value: str) -> str:
    """'~/ai/models/threed/VGGT-1B' → '/path/to/your/models/threed/VGGT-1B'."""
    m = re.search(r"models[/\\](.*)$", value)
    return f"{MODELS_PLACEHOLDER}/{m.group(1)}" if m else MODELS_PLACEHOLDER


def build(live_dir: Path) -> tuple[dict[str, str], list[str]]:
    """Return ({relative path: new template text}, notes)."""
    notes: list[str] = []
    out: dict[str, str] = {}
    live_models = json.loads((live_dir / "models.json").read_text(encoding="utf-8"))

    for template in sorted(TEMPLATES.rglob("*.json")):
        rel = template.relative_to(TEMPLATES).as_posix()
        live_file = live_dir / rel
        if not live_file.is_file():
            notes.append(f"{rel}: no live file — template kept as-is")
            out[rel] = template.read_text(encoding="utf-8")
            continue
        old = json.loads(template.read_text(encoding="utf-8"))
        data = copy.deepcopy(json.loads(live_file.read_text(encoding="utf-8")))

        for key, placeholder in PATH_KEYS.get(rel, {}).items():
            if _get(data, key) is not None:
                _set(data, key, placeholder)
        for key in KEEP_TEMPLATE_VALUE.get(rel, []):
            if _get(old, key) is not None:
                _set(data, key, _get(old, key))

        if rel == "models.json":
            for entry in data.values():
                if not isinstance(entry, dict):
                    continue
                if "pipeline" in entry:
                    entry["enabled"] = False
                if isinstance(entry.get("path"), str) and PERSONAL.search(entry["path"]):
                    entry["path"] = _models_path(entry["path"])

        if rel == "defaults.json":
            for key in DEFAULT_MODEL_KEYS:
                value = _get(data, key)
                if value and value not in live_models:
                    fallback = _get(old, key)
                    notes.append(f"defaults.json {key}={value!r} is not in models.json; "
                                 f"using {fallback!r}")
                    _set(data, key, fallback)

        text = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
        leaks = sorted({m.group(0) for m in PERSONAL.finditer(text)})
        if leaks:
            raise SystemExit(f"{rel}: still looks personal ({leaks}) — add a rule above")
        out[rel] = text
    return out, notes


def untemplated(live_dir: Path) -> list[str]:
    """Live config files that no template ships, so new installs never get them."""
    return sorted(rel for rel in (f.relative_to(live_dir).as_posix() for f in live_dir.rglob("*.json"))
                  if not (TEMPLATES / rel).exists())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--from", dest="live", type=Path, default=REPO / "fuk" / "config")
    ap.add_argument("--check", action="store_true", help="report drift, write nothing")
    args = ap.parse_args()

    new, notes = build(args.live)
    changed = [rel for rel, text in new.items()
               if (TEMPLATES / rel).read_text(encoding="utf-8") != text]
    missing = untemplated(args.live)
    for n in notes:
        print(f"note: {n}")
    for rel in missing:
        print(f"missing: {rel} has no template — copy it into fuk/config_templates/ "
              f"(new installs don't get it)")
    if args.check:
        print("templates up to date" if not changed else f"out of date: {', '.join(changed)}")
        return 1 if changed or missing else 0
    for rel in changed:
        (TEMPLATES / rel).write_text(new[rel], encoding="utf-8")
        print(f"updated {rel}")
    if not changed:
        print("templates already up to date")
    return 0


if __name__ == "__main__":
    sys.exit(main())
