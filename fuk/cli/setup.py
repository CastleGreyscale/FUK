"""`fuk setup` — everything after the Python environment exists.

The bootstrap scripts (install/install.sh, install.ps1) only get uv, the
release and the environment in place, then call this. All real install logic
lives here, in Python, so it's the same on Linux and Windows and the future
Tauri first-run wizard can drive it (`fuk setup --json --yes`).

Re-runnable: every step skips what's already done, and live configs are never
overwritten (templates are copied only when the live file is missing — the
rule setup.sh always had).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import tarfile
import tempfile
import urllib.request
import zipfile
from pathlib import Path

from cuss import cli
from cuss import config as cuss_config
from cuss import paths as cuss_paths

from fuk import paths

WINDOWS = sys.platform == "win32"
EXE = ".exe" if WINDOWS else ""
PLACEHOLDER_MODELS = "/path/to/your/models"
DEFAULT_PORT = 8000

# LGPL static builds (never GPL: FUK is MIT and must stay redistributable).
FFMPEG_URL = {
    "linux": "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/"
             "ffmpeg-master-latest-linux64-lgpl.tar.xz",
    "win32": "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/"
             "ffmpeg-master-latest-win64-lgpl.zip",
}
NCNN_TOOLS = {
    # vendor dir name → (binary name, {platform: url})
    "realesrgan-ncnn": ("realesrgan-ncnn-vulkan", {
        "linux": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/"
                 "realesrgan-ncnn-vulkan-20220424-ubuntu.zip",
        "win32": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/"
                 "realesrgan-ncnn-vulkan-20220424-windows.zip",
    }),
    "rife-ncnn": ("rife-ncnn-vulkan", {
        "linux": "https://github.com/nihui/rife-ncnn-vulkan/releases/download/20221029/"
                 "rife-ncnn-vulkan-20221029-ubuntu.zip",
        "win32": "https://github.com/nihui/rife-ncnn-vulkan/releases/download/20221029/"
                 "rife-ncnn-vulkan-20221029-windows.zip",
    }),
}
# Default mask model only; the other sizes are listed in download_ckpts.sh.
SAM2_CHECKPOINTS = {
    "sam2.1_hiera_large.pt":
        "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt",
}


def register(sub) -> None:
    p = sub.add_parser("setup", help="first-run setup (safe to re-run)")
    p.add_argument("--models-dir", type=Path, help="where model weights go (shared with DAMMIT)")
    p.add_argument("-y", "--yes", action="store_true", help="accept defaults, no prompts")
    p.add_argument("--json", action="store_true", help="machine-readable summary (implies --yes)")
    p.add_argument("--no-tools", action="store_true", help="skip ffmpeg / NCNN / SAM2 downloads")
    p.add_argument("--tools", action="store_true", help="only (re)check the tool downloads")
    # Kept so existing callers (setup.sh flags, the RunPod Dockerfile, CI) don't
    # break; setup no longer offers model downloads — the Models panel does.
    p.add_argument("--no-models", action="store_true", help=argparse.SUPPRESS)
    p.set_defaults(func=cmd_setup)


def cmd_setup(args) -> int:
    yes = args.yes or args.json
    summary: dict = {"steps": []}

    def record(step: str, status: str, detail: str = "") -> None:
        summary["steps"].append({"step": step, "status": status, "detail": detail})
        if not args.json:
            {"ok": cli.ok, "skip": cli.ok, "warn": cli.warn, "fail": cli.fail}[status](
                f"{step}: {detail}" if detail else step)

    if not args.tools:
        models_dir = choose_models_dir(args.models_dir, yes=yes, quiet=args.json)
        write_configs(models_dir, record)
        publish_folders(record)

    if not args.no_tools:
        install_tools(record, quiet=args.json)


    from cuss import doctor as d

    from fuk.cli.doctor import run_checks

    results = run_checks(gpu=True)
    summary["doctor"] = {"status": d.worst(results), "results": [r.to_dict() for r in results]}
    if args.json:
        cli.emit_json(summary)
        return 0 if not any(s["status"] == "fail" for s in summary["steps"]) else 1

    cli.say()
    cli.say(cli.style("Checking the install (fuk doctor):", "bold"))
    d.report(results)
    cli.say()
    cli.say("Start FUK with:  " + cli.style("fuk run", "bold"))
    cli.say("Then download models in Utilities -> Models (or `fuk models list` / `fuk models get`).")
    return 0


# ── Config ───────────────────────────────────────────────────────────────────

def current_models_dir() -> Path | None:
    """The models folder already configured anywhere, or None on a fresh install."""
    defaults = paths.CONFIG_DIR / "defaults.json"
    try:
        root = json.loads(defaults.read_text(encoding="utf-8")).get("models_root")
        if root and not str(root).startswith(paths.PLACEHOLDER_PREFIX):
            return Path(root).expanduser()
    except (OSError, ValueError):
        pass
    shared = cuss_config.get("models_dir")
    return Path(shared).expanduser() if shared else None


def choose_models_dir(given: Path | None, *, yes: bool, quiet: bool) -> Path:
    if given:
        return given.expanduser().resolve()
    existing = current_models_dir()
    default = existing or (cuss_paths.shared_data_dir() / "models")
    if not quiet and not existing and not yes:
        cli.say(cli.style("Where should model weights go?", "bold"))
        cli.say("Models are 15–40 GB each; pick a drive with room. DAMMIT shares this folder.")
    answer = cli.ask("Models folder", str(default), assume_yes=yes or bool(existing))
    return Path(answer).expanduser().resolve()


def write_configs(models_dir: Path, record) -> None:
    cfg = paths.CONFIG_DIR
    cfg.mkdir(parents=True, exist_ok=True)
    (cfg / "tools").mkdir(exist_ok=True)

    # JSON-escape once: a Windows path's backslashes must survive inside "...".
    replacement = json.dumps(str(models_dir))[1:-1]
    created = []
    for template in sorted(paths.TEMPLATES_DIR.rglob("*.json")):
        rel = template.relative_to(paths.TEMPLATES_DIR)
        live = cfg / rel
        live.parent.mkdir(parents=True, exist_ok=True)
        if live.exists():
            continue  # existing files are merged by update_configs below
        text = template.read_text(encoding="utf-8").replace(PLACEHOLDER_MODELS, replacement)
        live.write_text(text, encoding="utf-8")
        # The reference copy beside the live file is also the base for the
        # next update's three-way merge (see update_configs).
        shutil.copyfile(template, live.with_name(live.name + ".template"))
        created.append(str(rel))

    updates = update_configs(models_dir)
    changed = {rel: ch for rel, ch in updates.items() if ch}
    detail = f"{cfg}"
    if created:
        detail += f" (created {len(created)} files)"
    if changed:
        n = sum(len(ch) for ch in changed.values())
        detail += f" (updated {n} settings in {', '.join(changed)}; backups saved beside them)"
    record("Config", "ok", detail)

    set_models_dir(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    record("Models folder", "ok", str(models_dir))


# Keys that belong to the user in an existing config: never added, changed or
# removed by an update (new entries still arrive with them set).
def _user_owned(rel: str):
    def owned(path: tuple[str, ...]) -> bool:
        if rel == "models.json":
            # A model's enable flag is the user's choice; paths are their disk.
            return len(path) >= 2 and path[-1] in ("enabled", "path")
        if rel == "defaults.json":
            return path in (("models_root",), ("tools", "blender_template"))
        if rel == "defaults_loras.json":
            return path[0] in ("defined_loras_path", "scanned_loras_path", "loras")
        return False
    return owned


def _filler(models_dir: Path):
    def fill(value):
        if isinstance(value, str):
            return value.replace(PLACEHOLDER_MODELS, str(models_dir))
        if isinstance(value, list):
            return [fill(v) for v in value]
        if isinstance(value, dict):
            return {k: fill(v) for k, v in value.items()}
        return value
    return fill


def update_configs(models_dir: Path | None = None, *, dry_run: bool = False) -> dict:
    """Merge this version's templates into the existing live configs
    (cuss/configmerge.py). Returns {relative file: [Change, ...]}."""
    from cuss.configmerge import update_file

    models_dir = models_dir or paths.models_root()
    fill = _filler(models_dir)
    results = {}
    for template in sorted(paths.TEMPLATES_DIR.rglob("*.json")):
        rel = template.relative_to(paths.TEMPLATES_DIR).as_posix()
        live = paths.CONFIG_DIR / rel
        if not live.is_file():
            continue
        base = live.with_name(live.name + ".template")
        results[rel] = update_file(live, template, base, user_owned=_user_owned(rel),
                                   fill=fill, dry_run=dry_run)
    return results


def set_models_dir(models_dir: Path) -> None:
    """Write the folder to both places it's read from (see fuk.paths.models_root)."""
    cuss_config.set("models_dir", str(models_dir))
    defaults = paths.CONFIG_DIR / "defaults.json"
    if not defaults.is_file():
        return
    text = defaults.read_text(encoding="utf-8")
    data = json.loads(text)
    if data.get("models_root") == str(models_dir):
        return
    # Edit the one line rather than re-serialising: defaults.json is
    # hand-tuned, and a full rewrite would reflow every block the user laid out.
    value = json.dumps(str(models_dir))
    new, n = re.subn(r'("models_root"\s*:\s*)"(?:[^"\\]|\\.)*"',
                     lambda m: m.group(1) + value, text, count=1)
    if n == 0 or json.loads(new).get("models_root") != str(models_dir):
        data["models_root"] = str(models_dir)
        new = json.dumps(data, indent=2) + "\n"
    defaults.write_text(new, encoding="utf-8")


def publish_folders(record) -> None:
    """Record FUK's folders in cuss.toml so DAMMIT (and the Tauri shell) can
    find FUK output without guessing where FUK is installed. Env-var overrides
    are deliberately not published — they are for throwaway runs."""
    published = []
    for kind in ("outputs", "cache"):
        path, source = paths.APP.resolve_with_source(kind)
        if source in ("legacy", "default") and not cuss_config.get(f"apps.fuk.{kind}_dir"):
            cuss_config.set(f"apps.fuk.{kind}_dir", str(path))
            published.append(kind)
    if cuss_config.get("apps.fuk.port") is None:
        cuss_config.set("apps.fuk.port", DEFAULT_PORT)
    record("Shared settings", "ok", str(cuss_config.config_file()))


# ── Tools ────────────────────────────────────────────────────────────────────

def _platform() -> str:
    return "win32" if WINDOWS else "linux"


def install_tools(record, *, quiet: bool) -> None:
    # imageio-ffmpeg's bundled binary counts as a fallback for ffmpeg only —
    # it has no ffprobe, so it doesn't make the download unnecessary.
    ffmpeg = cuss_paths.find_tool("ffmpeg")
    ffprobe = cuss_paths.find_tool("ffprobe")
    if ffmpeg and ffprobe and "imageio_ffmpeg" not in ffmpeg:
        record("ffmpeg", "skip", ffmpeg)
    else:
        try:
            install_ffmpeg(quiet=quiet)  # one archive provides both
            record("ffmpeg", "ok", str(cuss_paths.find_tool("ffmpeg")))
        except Exception as e:
            record("ffmpeg", "warn",
                   f"download failed ({e}); install ffmpeg + ffprobe and put them on PATH")

    # Into the shared CUSS bin folder, not the version folder: a release update
    # would otherwise re-download them (RIFE alone is 431 MB).
    for vendor_name, (binary, urls) in NCNN_TOOLS.items():
        legacy = paths.VENDOR_DIR / vendor_name / f"{binary}{EXE}"
        target = cuss_paths.bin_dir() / vendor_name / f"{binary}{EXE}"
        if legacy.is_file() or target.is_file():
            record(vendor_name, "skip", str(legacy if legacy.is_file() else target))
            continue
        try:
            fetch_archive(urls[_platform()], target.parent, quiet=quiet)
            if not WINDOWS:
                target.chmod(0o755)
            record(vendor_name, "ok", str(target))
        except Exception as e:
            record(vendor_name, "warn", f"download failed ({e})")

    # Release installs keep it with the other weights. A checkout (setup.sh)
    # sets FUK_SAM2_DIR to the vendor checkpoints folder, as before — the
    # RunPod image bakes it there, since pods repoint models_root at boot.
    sam_dir = Path(os.environ.get("FUK_SAM2_DIR") or paths.models_root() / "sam2")
    for name, url in SAM2_CHECKPOINTS.items():
        dest = sam_dir / name
        if dest.is_file() or (paths.VENDOR_DIR / "segment-anything-2" / "checkpoints" / name).is_file():
            record("SAM2 checkpoint", "skip", name)
            continue
        try:
            sam_dir.mkdir(parents=True, exist_ok=True)
            download(url, dest, quiet=quiet)
            record("SAM2 checkpoint", "ok", str(dest))
        except PermissionError:
            record("SAM2 checkpoint", "warn",
                   f"can't write to {sam_dir} — the models folder isn't writable by this user. "
                   "Pick one that is (`fuk config set models_dir <folder>`), then "
                   "`fuk setup --tools`")
        except Exception as e:
            record("SAM2 checkpoint", "warn", f"download failed ({e})")


def realesrgan_path() -> Path | None:
    for p in (paths.VENDOR_DIR / "realesrgan-ncnn" / f"realesrgan-ncnn-vulkan{EXE}",
              cuss_paths.bin_dir() / "realesrgan-ncnn" / f"realesrgan-ncnn-vulkan{EXE}"):
        if p.is_file():
            return p
    found = shutil.which("realesrgan-ncnn-vulkan")
    return Path(found) if found else None


def install_ffmpeg(*, quiet: bool) -> None:
    bin_dir = cuss_paths.bin_dir()
    bin_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        extract_to = tmp / "x"
        fetch_archive(FFMPEG_URL[_platform()], extract_to, quiet=quiet, flatten=False)
        for name in ("ffmpeg", "ffprobe"):
            hits = list(extract_to.rglob(f"bin/{name}{EXE}"))
            if not hits:
                raise FileNotFoundError(f"{name} not in archive")
            dest = bin_dir / f"{name}{EXE}"
            shutil.copyfile(hits[0], dest)
            if not WINDOWS:
                dest.chmod(0o755)


def download(url: str, dest: Path, *, quiet: bool) -> None:
    """Stream to a .part file, then rename: an interrupted download never
    looks complete."""
    part = dest.with_name(dest.name + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "cuss-installer"})
    with urllib.request.urlopen(req, timeout=60) as resp, open(part, "wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        done, last = 0, -1
        while chunk := resp.read(1 << 20):
            out.write(chunk)
            done += len(chunk)
            if not quiet and total:
                pct = done * 100 // total
                if pct != last and pct % 5 == 0:
                    last = pct
                    print(f"\r    {dest.name}: {pct}% of {cli.human_bytes(total)}",
                          end="", flush=True)
    if not quiet and total:
        print()
    part.replace(dest)


def fetch_archive(url: str, dest_dir: Path, *, quiet: bool, flatten: bool = True) -> None:
    """Download a .zip / .tar.xz and extract it into dest_dir. With flatten, a
    single top-level folder in the archive is stripped (the NCNN zips have one,
    and FUK expects the binary directly in its vendor dir)."""
    if not quiet:
        cli.step(f"Downloading {url.rsplit('/', 1)[-1]}")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        archive = tmp / url.rsplit("/", 1)[-1]
        download(url, archive, quiet=quiet)
        out = tmp / "out"
        if archive.suffix == ".zip":
            with zipfile.ZipFile(archive) as z:
                z.extractall(out)
        else:
            with tarfile.open(archive) as t:
                t.extractall(out, filter="data")
        root = out
        entries = list(out.iterdir())
        if flatten and len(entries) == 1 and entries[0].is_dir():
            root = entries[0]
        dest_dir.mkdir(parents=True, exist_ok=True)
        for item in root.iterdir():
            target = dest_dir / item.name
            if target.exists():
                continue
            shutil.move(str(item), target)
