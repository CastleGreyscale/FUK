"""
Generate control images (pose / depth / canny / ...) for a training dataset.

Run as a subprocess so detector weights never load into the web server:

    python -m core.lora_training.annotate --config <project.toml> --models-root <dir>

Ported from ~/ai/training/annotate_dataset. It deliberately uses DiffSynth's
own `Annotator` rather than calling controlnet_aux directly: the control model
was trained against Annotator's output, and Annotator makes choices that
matter (openpose with body + hand + face, resized back to source dimensions).

Output is one PNG per dataset image in the project's control_dir, matched by
basename, plus _annotator_manifest.json recording which detector each image
ended up using.
"""

import argparse
import json
import sys
from pathlib import Path

from .config import load_config
from .diffsynth_train import BLANK_COVERAGE, DiffSynthTrainer, control_coverage

ANNOTATOR_MODELS_SUBDIR = "Annotators"

# Detector -> weight files it needs under models_root/Annotators. canny is
# pure OpenCV. `licence` is surfaced in the UI; the commercial-use bar applies
# to weights, not just code (see THIRD_PARTY_LICENSES.md).
ANNOTATORS = {
    "openpose": {"label": "OpenPose (non-commercial)", "files": ["body_pose_model.pth", "hand_pose_model.pth", "facenet.pth"],
                 "licence": "CMU OpenPose weights — non-commercial research licence"},
    "depth": {"label": "Depth (MiDaS)", "files": ["dpt_hybrid-midas-501f0c75.pt"], "licence": "MIT"},
    "canny": {"label": "Canny", "files": [], "licence": "OpenCV (Apache-2.0)"},
    "softedge": {"label": "Soft edge (HED)", "files": ["ControlNetHED.pth"], "licence": "check before paid use"},
    "lineart": {"label": "Line art", "files": ["sk_model.pth", "sk_model2.pth"], "licence": "check before paid use"},
    "lineart_anime": {"label": "Line art (anime)", "files": ["netG.pth"], "licence": "check before paid use"},
    "normal": {"label": "Normal (BAE)", "files": ["scannet.pt"], "licence": "MIT"},
}


def available_annotators(models_root) -> dict:
    """{id: {label, licence, available}} for the UI."""
    base = Path(models_root) / ANNOTATOR_MODELS_SUBDIR
    return {
        key: {"label": spec["label"], "licence": spec["licence"],
              "available": all((base / f).exists() for f in spec["files"])}
        for key, spec in ANNOTATORS.items()
    }


def _coverage(image) -> float:
    import numpy as np
    array = np.asarray(image.convert("RGB"))
    return float((array.sum(axis=2) > 20).mean())


def annotate(config, annotator_id, fallback_id=None, overwrite=False, limit=None) -> int:
    trainer = DiffSynthTrainer()

    if annotator_id not in ANNOTATORS:
        print(f"Error: unsupported annotator {annotator_id!r}")
        return 1
    if fallback_id and fallback_id not in ANNOTATORS:
        print(f"Error: unsupported fallback {fallback_id!r}")
        return 1
    if fallback_id == annotator_id:
        fallback_id = None

    control_dir = trainer.control_dir(config)
    if control_dir is None:
        print("Error: this project has no control_dir (turn on control training first).")
        return 1

    images = trainer.dataset_images(config)
    if limit:
        images = images[:limit]
    if not images:
        print(f"Error: no images found in {config.dataset_dir}")
        return 1

    model_path = config.models_root / ANNOTATOR_MODELS_SUBDIR
    print(f"Annotating {len(images)} images with {annotator_id}"
          + (f" (fallback {fallback_id})" if fallback_id else ""))
    print(f"Output: {control_dir}")

    todo = [im for im in images if overwrite or not (control_dir / f"{im.stem}.png").exists()]
    if not todo:
        print(f"All {len(images)} control images already exist.")
        return 0
    if len(todo) < len(images):
        print(f"{len(images) - len(todo)} already done, {len(todo)} to go.")

    from PIL import Image
    from diffsynth.utils.controlnet import Annotator

    try:
        annotator = Annotator(annotator_id, model_path=str(model_path))
    except Exception as exc:
        print(f"Error: could not load the {annotator_id!r} detector: {exc}")
        return 1

    control_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = control_dir / "_annotator_manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    except Exception:
        manifest = {}

    # Fallback for images the primary finds nothing in: openpose needs a
    # readable body, so plates, props and back views come back blank. The
    # control model is a union across modalities, so a second detector keeps
    # those images in the run with a real control signal.
    fallback = None
    failed, fell_back = [], []
    for i, image_path in enumerate(todo, 1):
        try:
            image = Image.open(image_path).convert("RGB")
            control = annotator(image)
            used = annotator_id
            if fallback_id and _coverage(control) < BLANK_COVERAGE:
                if fallback is None:
                    print(f"(loading {fallback_id} for images {annotator_id} finds nothing in)")
                    fallback = Annotator(fallback_id, model_path=str(model_path))
                candidate = fallback(image)
                if _coverage(candidate) >= BLANK_COVERAGE:
                    control, used = candidate, fallback_id
                    fell_back.append(image_path.name)
            # PNG: control maps are flat line art, where JPEG blurs keypoints.
            control.save(control_dir / f"{image_path.stem}.png")
            manifest[f"{image_path.stem}.png"] = used
        except Exception as exc:
            failed.append((image_path.name, str(exc)))
        # Machine-readable progress line for the job runner.
        print(f"PROGRESS {i}/{len(todo)}", flush=True)

    try:
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True))
    except Exception as exc:
        print(f"Could not write {manifest_path.name}: {exc}")

    print(f"Wrote {len(todo) - len(failed)} control image(s)")
    if fell_back:
        print(f"{len(fell_back)} image(s) used {fallback_id} because {annotator_id} found nothing")
    for name, err in failed[:5]:
        print(f"Failed: {name}: {err}")

    blank = [p.name for p in sorted(control_dir.glob("*.png"))
             if not p.name.startswith("_") and control_coverage(p) < BLANK_COVERAGE]
    if blank:
        print(f"⚠️  {len(blank)} control image(s) are blank and will be dropped at training time")
    return 0 if not failed else 1


def main():
    parser = argparse.ArgumentParser(description="Generate control images for a LoRA dataset")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--models-root", type=Path, required=True)
    parser.add_argument("--annotator", default=None)
    parser.add_argument("--fallback", default=None, help='"none" disables it')
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    config = load_config(args.config, models_root=args.models_root)
    trainer = DiffSynthTrainer()
    annotator_id = args.annotator or trainer._opt(config, "annotator", "openpose")
    fallback = args.fallback if args.fallback is not None else trainer._opt(config, "control_fallback", "canny")
    fallback = None if fallback in (None, "", "none") else fallback
    sys.exit(annotate(config, annotator_id, fallback, args.overwrite, args.limit))


if __name__ == "__main__":
    main()
