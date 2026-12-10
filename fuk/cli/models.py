"""`fuk models list|get` — headless twin of Utilities → Models.

Status comes from the Model Manager's own helpers (model_manager_endpoints)
and downloads from fuk/utils/download_models.py, so the CLI, the panel and the
old download_models.sh all agree on what "downloaded" means.
"""

from __future__ import annotations

import json
import os
import sys

from cuss import cli

from fuk import paths

# Starter set offered by `fuk setup`. Must stay permissively licensed and
# ungated: an installer must never auto-download a non-commercial, gated or
# territory-limited model. Qwen-Image is Apache-2.0 and FUK's default image
# path (THIRD_PARTY_LICENSES.md, "Model weights").
STARTER = ["qwen_image"]

# Short licence notes per registry key, from THIRD_PARTY_LICENSES.md — keep in
# step with it. Shown in `models list` so nobody downloads 40 GB blind.
LICENCES = {
    "qwen_image": "Apache-2.0",
    "qwen_image_2512": "Apache-2.0",
    "qwen_image_edit_2511": "Apache-2.0",
    "qwen_image_control_union": "Apache-2.0",
    "qwen_image_control_union_2512": "Apache-2.0",
    "qwen_eligen": "Apache-2.0",
    "qwen_image_21": "Qwen Research Licence; non-commercial",
    "qwen_image_21_control": "Qwen Research Licence; non-commercial",
    "wan_i2v_a14b": "Apache-2.0",
    "wan_animate_a14b": "Apache-2.0",
    "wan_animate_replace_a14b": "Apache-2.0",
    "wan_vace_a14b": "unverified (PAI)",
    "wan_inp_a14b": "unverified (PAI)",
    "flux2_dev": "FLUX [dev] non-commercial; gated",
    "flux2_klein_4b": "unverified",
    "ltx2": "LTX-2.x Community (<$10M revenue)",
    "krea2_raw": "Krea 2 Community (<$1M revenue)",
    "krea2_turbo": "Krea 2 Community (<$1M revenue)",
    "minimax_h3_fl2va": "MiniMax H3 Community; territory-limited",
    "minimax_h3_ref2va": "MiniMax H3 Community; territory-limited",
    "minimax_h3_control": "MiniMax H3 Community; territory-limited",
    "qwen_video_edit": "none declared; research only",
    "trellis": "MIT",
    "trellis2": "MIT; loads gated DINOv3 (DINOv3 Licence)",
    "vggt": "CC-BY-NC-4.0",
}


def register(sub) -> None:
    p = sub.add_parser("models", help="list and download model weights")
    msub = p.add_subparsers(dest="models_command", metavar="<list|get>")

    lp = msub.add_parser("list", help="show models, what's downloaded, sizes, licences")
    lp.add_argument("--json", action="store_true")
    lp.add_argument("--sizes", action="store_true",
                    help="ask the hub for download sizes of missing models (network)")
    lp.set_defaults(func=cmd_list)

    gp = msub.add_parser("get", help="download models by key")
    gp.add_argument("keys", nargs="*", help="registry keys (see `fuk models list`)")
    gp.add_argument("--starter", action="store_true", help=f"the starter set: {STARTER}")
    gp.add_argument("--all-enabled", action="store_true", help="every enabled model")
    gp.add_argument("--source", choices=["huggingface", "modelscope"], default="huggingface",
                    help="try this hub first (default: huggingface; the other is the fallback)")
    gp.add_argument("-y", "--yes", action="store_true", help="don't ask for confirmation")
    gp.set_defaults(func=cmd_get)

    p.set_defaults(func=lambda a: p.print_help() or 0)


def _manager():
    """Import the Model Manager module the way the server does (bare, from ui/)."""
    for d in (str(paths.UI_DIR), str(paths.PKG_DIR)):
        if d not in sys.path:
            sys.path.insert(0, d)
    import model_manager_endpoints as mm

    return mm


def _registry() -> dict:
    with open(paths.CONFIG_DIR / "models.json", encoding="utf-8") as f:
        return json.load(f)


def model_rows(*, sizes: bool = False) -> list[dict]:
    mm = _manager()
    root = paths.models_root()
    rows = []
    for key, entry in mm._iter_models(_registry()):
        row = mm._model_status(root, key, entry)
        row["licence"] = LICENCES.get(key, "see THIRD_PARTY_LICENSES.md")
        row["starter"] = key in STARTER
        if sizes and not row["downloaded"] and row["downloadable"]:
            try:
                est = mm._estimate_model_size(entry)
                row["download_bytes_estimate"] = est.get("total_bytes") or est.get("bytes")
            except Exception:
                pass
        rows.append(row)
    return rows


def cmd_list(args) -> int:
    rows = model_rows(sizes=args.sizes)
    if args.json:
        keep = ("key", "name", "category", "pipeline", "enabled", "downloaded", "partial",
                "components_present", "components_total", "size_on_disk_bytes",
                "size_gb_estimate", "download_bytes_estimate", "licence", "starter",
                "downloadable")
        cli.emit_json({"models_root": str(paths.models_root()),
                       "models": [{k: r.get(k) for k in keep} for r in rows]})
        return 0

    cli.say(f"Models folder: {paths.models_root()}\n")
    for r in rows:
        # Pad before styling: ANSI codes would otherwise count toward the width.
        if r["downloaded"]:
            state = cli.style(f"{'downloaded':<14}", "green")
            size = cli.human_bytes(r["size_on_disk_bytes"])
        elif r["partial"]:
            partial = f"partial {r['components_present']}/{r['components_total']}"
            state = cli.style(f"{partial:<14}", "yellow")
            size = cli.human_bytes(r["size_on_disk_bytes"])
        elif not r["downloadable"]:
            state = cli.style(f"{'on first use':<14}", "dim")
            size = ""
        else:
            state = f"{'missing':<14}"
            est = r.get("download_bytes_estimate")
            size = (f"~{cli.human_bytes(est)}" if est else
                    f"~{r['size_gb_estimate']} GB" if r.get("size_gb_estimate") else "")
        flag = cli.style(" (starter)", "cyan") if r["starter"] else ""
        off = cli.style(" [disabled]", "dim") if not r["enabled"] else ""
        cli.say(f"  {r['key']:<30} {state} {size:>10}  {r['licence']}{flag}{off}")
    cli.say("\nDownload with `fuk models get <key>` (sizes: `fuk models list --sizes`).")
    return 0


def cmd_get(args) -> int:
    registry = _registry()
    mm = _manager()
    known = dict(mm._iter_models(registry))
    keys = list(args.keys)
    if args.starter:
        keys += STARTER
    if args.all_enabled:
        keys += [k for k, e in known.items() if e.get("enabled", True)]
    keys = list(dict.fromkeys(keys))
    if not keys:
        cli.fail("Name at least one model (or --starter / --all-enabled). "
                 "See `fuk models list`.")
        return 2
    unknown = [k for k in keys if k not in known]
    if unknown:
        cli.fail(f"Not in models.json: {', '.join(unknown)}")
        return 2

    root = paths.models_root()
    cli.say(f"Models folder: {root}")
    for k in keys:
        cli.say(f"  {k:<30} {LICENCES.get(k, 'see THIRD_PARTY_LICENSES.md')}")
    cli.say("Licences are listed in THIRD_PARTY_LICENSES.md. Gated repos need a Hugging Face "
            "token (Utilities → Models → HF token, or `hf auth login`).")
    if not cli.confirm("Download these now?", True, assume_yes=args.yes):
        return 1

    root.mkdir(parents=True, exist_ok=True)
    # Both must be set before diffsynth is imported by the downloader:
    # DiffSynth reads the base path at ModelConfig time.
    os.environ["DIFFSYNTH_MODEL_BASE_PATH"] = str(root)
    os.environ.setdefault("DIFFSYNTH_DOWNLOAD_SOURCE", args.source)
    for d in (str(paths.PKG_DIR / "utils"),):
        if d not in sys.path:
            sys.path.insert(0, d)
    import download_models as dl

    succeeded, failures = dl.download_all_models({k: known[k] for k in keys})
    if failures:
        cli.fail(f"{len(failures)} component(s) failed:")
        for key, label, model_id, pattern in failures:
            cli.say(f"    {key}: {label} {model_id} → {pattern}")
        cli.say("Re-run the same command to resume; completed files are skipped.")
        return 1
    cli.ok(f"Downloaded {succeeded} component(s).")
    # Shipped models start disabled; asking for one is the signal to show it.
    enabled = set_enabled(keys, True)
    if enabled:
        cli.ok(f"Enabled in the generation dropdowns: {', '.join(enabled)} "
               "(restart FUK if it's running).")
    return 0


def set_enabled(keys: list[str], enabled: bool) -> list[str]:
    """Flip `enabled` in the live models.json, the same field Utilities →
    Models toggles. Atomic write, UTF-8, same formatting as the panel's."""
    path = paths.CONFIG_DIR / "models.json"
    registry = _registry()
    changed = []
    for key in keys:
        entry = registry.get(key)
        if isinstance(entry, dict) and "pipeline" in entry and entry.get("enabled", True) != enabled:
            entry["enabled"] = enabled
            changed.append(key)
    if changed:
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(registry, indent=2, ensure_ascii=False) + "\n",
                       encoding="utf-8")
        os.replace(tmp, path)
    return changed
