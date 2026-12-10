"""`fuk doctor` — generic CUSS checks plus FUK's own layers."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from cuss import config as cuss_config
from cuss import doctor as d

from fuk import paths

DEFAULT_PORT = 8000
CU126_HINT = "or install the cu126 build: `uv sync --frozen --extra cu126`"


def register(sub) -> None:
    p = sub.add_parser("doctor", help="check every layer of the install")
    p.add_argument("--json", action="store_true", help="machine-readable output")
    p.add_argument("--no-gpu", action="store_true",
                   help="skip GPU/torch checks (CI machines have no GPU)")
    p.set_defaults(func=cmd_doctor)


def cmd_doctor(args) -> int:
    results = run_checks(gpu=not args.no_gpu)
    return d.report(results, as_json=args.json, app="fuk")


def run_checks(*, gpu: bool = True) -> list[d.Result]:
    checks = [d.check_platform, d.check_windows_long_paths, d.check_python]
    if gpu:
        checks += [d.check_gpu, lambda: d.check_torch(CU126_HINT), check_attention]
    checks += [
        check_config,
        check_models_root,
        check_folders,
        check_vendor,
        check_frontend,
        lambda: d.check_tool("ffmpeg"),
        lambda: d.check_tool("ffprobe"),
        check_video_encoder,
        check_realesrgan,
        check_trellis,
        check_trellis2,
        lambda: d.check_port(port()),
        lambda: d.check_ollama(ollama_host()),
    ]
    return d.run(checks)


def port() -> int:
    import os

    return int(os.environ.get("FUK_PORT") or cuss_config.get("apps.fuk.port", DEFAULT_PORT))


def ollama_host() -> str:
    import os

    return (os.environ.get("OLLAMA_HOST")
            or cuss_config.get("services.ollama_host")
            or "http://localhost:11434")


# ── FUK checks ───────────────────────────────────────────────────────────────

def check_attention() -> d.Result:
    try:
        import sageattention  # noqa: F401 — import is the check
    except Exception as e:
        fix = ("Optional: install the `sage` extra (`uv sync --frozen --extra cu132 --extra sage`)."
               if sys.platform == "win32" else "Reinstall the environment.")
        return d.Result("gpu.attention", "Attention", d.WARN,
                        f"SageAttention unavailable ({type(e).__name__}); "
                        "using standard attention (slower Wan)", fix=fix)
    # Triton compiles a small launcher with the system C compiler the first
    # time a kernel runs (the "_POSIX_C_SOURCE redefined" warning on first
    # generation is from that build and is harmless). With no compiler, the
    # first Wan generation fails instead. triton-windows bundles its own.
    if sys.platform != "win32":
        import shutil

        cc = next((c for c in ("cc", "gcc", "clang") if shutil.which(c)), None)
        if not cc:
            return d.Result("gpu.attention", "Attention", d.WARN,
                            "SageAttention installed, but no C compiler for Triton",
                            fix="Install gcc (Arch: base-devel, Ubuntu/Debian: build-essential, "
                                "Fedora: gcc), or start with `fuk run --no-sage`.")
    return d.Result("gpu.attention", "Attention", d.PASS, "SageAttention available")


def check_config() -> list[d.Result]:
    cfg, source = paths.APP.resolve_with_source("config")
    missing = [n for n in ("models.json", "defaults.json") if not (cfg / n).is_file()]
    if missing:
        return [d.Result("fuk.config", "Config", d.FAIL,
                         f"{', '.join(missing)} missing in {cfg}",
                         fix="Run `fuk setup`.")]
    results = [d.Result("fuk.config", "Config", d.PASS, f"Config: {cfg} ({source})")]
    for name in ("models.json", "defaults.json"):
        try:
            json.loads((cfg / name).read_text(encoding="utf-8"))
        except ValueError as e:
            results.append(d.Result(f"fuk.config.{name}", "Config", d.FAIL,
                                    f"{name} is not valid JSON: {e}",
                                    fix=f"Fix the file, or delete it and run `fuk setup` "
                                        f"to restore the template ({paths.TEMPLATES_DIR / name})."))
    try:
        from fuk.cli.setup import update_configs

        pending = sum(len(c) for c in update_configs(dry_run=True).values())
    except Exception as e:  # malformed JSON is reported above
        pending = 0
        results.append(d.Result("fuk.config.update", "Config", d.WARN,
                                f"Couldn't compare config with this version's templates: {e}"))
    if pending:
        results.append(d.Result("fuk.config.update", "Config", d.WARN,
                                f"{pending} setting(s) from this version aren't in your config yet",
                                fix="`fuk config update --dry-run` to review, then `fuk config update`."))
    if source == "legacy":
        results.append(d.Result("fuk.layout", "Config", d.PASS,
                                "Using the in-repo folders of a git checkout (legacy layout)"))
    return results


def check_models_root() -> list[d.Result]:
    root = paths.models_root()
    results = [d.check_dir_writable(root, "fuk.models_root", "Models folder"),
               d.check_disk_free(root, "disk.models", "Models drive")]
    shared = cuss_config.get("models_dir")
    if shared and Path(shared).expanduser().resolve() != root.resolve():
        results.append(d.Result(
            "fuk.models_root.drift", "Config", d.WARN,
            f"defaults.json models_root ({root}) differs from cuss.toml models_dir ({shared})",
            fix="DAMMIT reads cuss.toml. Run `fuk config set models_dir <folder>` to set both."))
    results.extend(check_models_present(root))
    return results


def check_models_present(root: Path) -> list[d.Result]:
    try:
        from fuk.cli.models import model_rows

        rows = model_rows()
    except Exception as e:
        return [d.Result("fuk.models", "Models", d.WARN, f"Couldn't read the model registry: {e}")]
    # Shipped models all start disabled: "enabled" means the user chose it.
    downloadable = [r for r in rows if r["downloadable"]]
    ready = [r for r in downloadable if r["downloaded"] and r["enabled"]]
    hidden = [r["key"] for r in downloadable if r["downloaded"] and not r["enabled"]]
    if not ready:
        if hidden:
            return [d.Result("fuk.models", "Models", d.FAIL,
                             f"Downloaded but not enabled: {', '.join(hidden)}",
                             fix="Enable them in Utilities → Models so they appear in the "
                                 "generation dropdowns.")]
        return [d.Result("fuk.models", "Models", d.FAIL, "No models downloaded yet",
                         fix="Pick models in Utilities → Models (enable + download), or "
                             "`fuk models list` then `fuk models get <key>`.")]
    partial = [r["key"] for r in downloadable if r["partial"] and r["enabled"]]
    status = d.WARN if partial else d.PASS
    return [d.Result("fuk.models", "Models", status,
                     f"{len(ready)} model(s) ready" + (f", {len(hidden)} downloaded but disabled"
                                                       if hidden else ""),
                     fix=f"Partially downloaded: {', '.join(partial)} — re-run "
                         f"`fuk models get {partial[0]}`." if partial else None)]


def check_folders() -> list[d.Result]:
    return [d.check_dir_writable(paths.APP.resolve(k), f"fuk.dir.{k}", f"{k.title()} folder",
                                 create=True)
            for k in ("data", "outputs", "cache")]


def check_vendor() -> list[d.Result]:
    from fuk.cli.vendor import load_manifest

    results = []
    try:
        import diffsynth  # noqa: F401 — import is the check
    except Exception as e:
        results.append(d.Result("fuk.vendor.diffsynth", "Vendor", d.FAIL,
                                f"DiffSynth-Studio does not import: {e}",
                                fix="Reinstall (release) or `fuk vendor sync` + `uv sync` (git)."))
    missing = [name for name, spec in load_manifest().items()
               if _platform_ok(spec) and not spec.get("optional")
               and not (paths.VENDOR_DIR / name).is_dir()]
    if missing:
        results.append(d.Result("fuk.vendor", "Vendor", d.WARN,
                                f"Vendor trees missing: {', '.join(missing)}",
                                fix="`fuk vendor sync` (git checkout) or reinstall (release)."))
    elif not results:
        results.append(d.Result("fuk.vendor", "Vendor", d.PASS, "Vendor trees present"))
    return results


def _platform_ok(spec: dict) -> bool:
    plats = spec.get("platforms")
    if not plats:
        return True
    current = "windows" if sys.platform == "win32" else "linux"
    return current in plats


def check_frontend() -> d.Result:
    if (paths.DIST_DIR / "index.html").is_file():
        return d.Result("fuk.frontend", "UI", d.PASS, "Built UI present")
    return d.Result("fuk.frontend", "UI", d.WARN,
                    "Built UI missing (fuk/ui/dist) — `fuk run` needs it",
                    fix="Release installs ship it. In a git checkout: `cd fuk/ui && bun run build`, "
                        "or use `fuk dev`.")


def check_video_encoder() -> d.Result:
    """Which H.264 encoder video output will use (cuss/media.py). The LGPL
    ffmpeg that setup downloads has no libx264; NVENC is the normal answer."""
    from cuss import paths as cuss_paths
    from cuss.media import h264_encoder

    if not cuss_paths.find_tool("ffmpeg"):
        return d.Result("tool.h264", "Encoder", d.SKIP, "No ffmpeg, so no video encoder")
    enc = h264_encoder()
    if enc == "mpeg4":
        return d.Result("tool.h264", "Encoder", d.WARN,
                        "No H.264 encoder in this ffmpeg; videos fall back to MPEG-4 Part 2",
                        fix="Update the NVIDIA driver (for NVENC), or point `fuk config set "
                            "ffmpeg` at a build with libx264.")
    return d.Result("tool.h264", "Encoder", d.PASS, f"Video encoder: {enc}")


def check_realesrgan() -> d.Result:
    from fuk.cli.setup import realesrgan_path

    exe = realesrgan_path()
    if exe:
        return d.Result("tool.realesrgan", "Upscaler", d.PASS, f"Real-ESRGAN NCNN ({exe})")
    return d.Result("tool.realesrgan", "Upscaler", d.WARN,
                    "Real-ESRGAN NCNN binary not found — AI upscaling unavailable",
                    fix="`fuk setup --tools` downloads it.")


def check_trellis() -> d.Result:
    if sys.platform == "win32":
        return d.Result("fuk.trellis", "3D", d.SKIP, "TRELLIS single-image 3D: Linux only")
    if (paths.VENDOR_DIR / "TRELLIS_ENV" / "READY").is_file():
        return d.Result("fuk.trellis", "3D", d.PASS, "TRELLIS environment built")
    return d.Result("fuk.trellis", "3D", d.SKIP,
                    "TRELLIS environment not built (optional, ~18 GB)",
                    fix="bash fuk/core/threed/install_trellis_env.sh")


def check_trellis2() -> d.Result:
    if sys.platform == "win32":
        return d.Result("fuk.trellis2", "3D", d.SKIP, "TRELLIS.2 single-image 3D: Linux only")
    if (paths.VENDOR_DIR / "TRELLIS2_ENV" / "READY").is_file():
        return d.Result("fuk.trellis2", "3D", d.PASS, "TRELLIS.2 environment built")
    return d.Result("fuk.trellis2", "3D", d.SKIP,
                    "TRELLIS.2 environment not built (optional, ~20 GB, 24 GB GPU)",
                    fix="bash fuk/core/threed/install_trellis2_env.sh")
