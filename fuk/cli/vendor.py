"""`fuk vendor sync|status|export` — the pinned upstream trees in fuk/vendor/.

For git checkouts, CI and the release build. End users never run this: the
release tarball already contains the trees, checked out and patched. Pins live
in fuk/vendor_manifest.toml; patches in fuk/vendor/patches/.

**Standard library only.** One of the trees is `cuss` itself, so on a fresh
checkout this runs before cuss exists: fuk/cli/__init__.py dispatches
`vendor` here before importing anything else, and tests/test_installer.py
checks this file imports nothing outside the stdlib (or fuk's own package
root, which imports nothing).

Needs git. Behaviour matches setup.sh's old clone_pinned: a missing tree is
cloned at the pin and patched; an existing tree is never touched, but a HEAD
that doesn't match the pin is reported loudly — a stale vendor tree produces
bugs that look like FUK bugs.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

PKG_DIR = Path(__file__).resolve().parent.parent      # fuk/
VENDOR_DIR = PKG_DIR / "vendor"
MANIFEST = PKG_DIR / "vendor_manifest.toml"
PATCHES = VENDOR_DIR / "patches"


class _Out:
    """The few output helpers this needs, without cuss.cli."""

    @staticmethod
    def say(msg: str = "") -> None:
        print(msg, flush=True)

    @staticmethod
    def ok(msg: str) -> None:
        print(f"  ✓ {msg}", flush=True)

    @staticmethod
    def warn(msg: str) -> None:
        print(f"  ! {msg}", flush=True)

    @staticmethod
    def fail(msg: str) -> None:
        print(f"  ✗ {msg}", file=sys.stderr, flush=True)

    @staticmethod
    def step(msg: str) -> None:
        print(f"→ {msg}", flush=True)

    @staticmethod
    def style(msg: str, _style: str = "") -> str:
        return msg


cli = _Out()


def load_manifest() -> dict[str, dict]:
    with open(MANIFEST, "rb") as f:
        return tomllib.load(f)


def build_parser(parser: argparse.ArgumentParser | None = None) -> argparse.ArgumentParser:
    p = parser or argparse.ArgumentParser(prog="fuk vendor")
    vsub = p.add_subparsers(dest="vendor_command", metavar="<sync|status|export>")

    sp = vsub.add_parser("sync", help="clone missing trees at their pins and patch them")
    sp.add_argument("names", nargs="*", help="only these trees")
    sp.add_argument("--all-platforms", action="store_true",
                    help="include platform-limited trees (TRELLIS) regardless of OS")
    sp.set_defaults(func=cmd_sync)

    st = vsub.add_parser("status", help="pin vs HEAD, and whether patches are applied")
    st.set_defaults(func=cmd_status)

    ex = vsub.add_parser("export", help="copy tracked + patched files (no .git) for a release")
    ex.add_argument("dest", type=Path)
    ex.add_argument("--skip", nargs="*", default=[], help="trees to leave out")
    ex.set_defaults(func=cmd_export)

    p.set_defaults(func=cmd_status)
    return p


def main(argv: list[str]) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args) or 0)


def _git(*args: str, cwd: Path | None = None, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=cwd, check=check, capture_output=True, text=True)


def _platform_ok(spec: dict, all_platforms: bool) -> bool:
    plats = spec.get("platforms")
    if not plats or all_platforms:
        return True
    return ("windows" if sys.platform == "win32" else "linux") in plats


def _patches_for(spec: dict) -> list[Path]:
    sub = spec.get("patches")
    if sub is None:
        return []
    return sorted((PATCHES / sub).glob("0*.patch"))


def cmd_sync(args) -> int:
    if not shutil.which("git"):
        cli.fail("`fuk vendor sync` needs git. (Release installs don't — they ship the trees.)")
        return 1
    manifest = load_manifest()
    names = args.names or list(manifest)
    bad = [n for n in names if n not in manifest]
    if bad:
        cli.fail(f"Not in vendor_manifest.toml: {', '.join(bad)}")
        return 2
    failed = False
    for name in names:
        spec = manifest[name]
        if not _platform_ok(spec, args.all_platforms):
            cli.say(cli.style(f"  - {name}: skipped on this platform", "dim"))
            continue
        target = VENDOR_DIR / name
        sha = spec["sha"]
        if target.is_dir():
            head = _git("rev-parse", "HEAD", cwd=target, check=False).stdout.strip()
            if head == sha:
                cli.ok(f"{name} at pinned {sha[:8]}")
            else:
                cli.warn(f"{name} is at {head[:8] or 'unknown'} but the pin is {sha[:8]} — "
                         f"left untouched. To adopt the pin (discards local edits): "
                         f"git -C {target} fetch origin {sha} && git -C {target} checkout "
                         f"--detach {sha}")
            continue
        cli.step(f"Cloning {name} @ {sha[:8]}")
        clone = ["clone", "--quiet"]
        if spec.get("submodules"):
            clone.append("--recurse-submodules")
        try:
            _git(*clone, spec["url"], str(target))
            _git("checkout", "--quiet", "--detach", sha, cwd=target)
            if spec.get("submodules"):
                _git("submodule", "update", "--init", "--recursive", "--quiet", cwd=target)
        except subprocess.CalledProcessError as e:
            cli.fail(f"{name}: git failed: {e.stderr.strip()}")
            failed = True
            continue
        for patch in _patches_for(spec):
            res = _git("apply", str(patch), cwd=target, check=False)
            if res.returncode:
                cli.fail(f"{name}: {patch.name} did not apply: {res.stderr.strip()} "
                         f"(see fuk/vendor/patches/README.md)")
                failed = True
                break
            cli.ok(f"  {patch.name}")
    return 1 if failed else 0


def cmd_status(args) -> int:
    for name, spec in load_manifest().items():
        target = VENDOR_DIR / name
        if not target.is_dir():
            cli.warn(f"{name}: missing")
            continue
        head = _git("rev-parse", "HEAD", cwd=target, check=False).stdout.strip()
        pin = "at pin" if head == spec["sha"] else f"HEAD {head[:8]} ≠ pin {spec['sha'][:8]}"
        patches = _patches_for(spec)
        applied = sum(
            _git("apply", "--reverse", "--check", str(p), cwd=target, check=False).returncode == 0
            for p in patches)
        patch_txt = f", patches {applied}/{len(patches)}" if patches else ""
        (cli.ok if head == spec["sha"] and applied == len(patches) else cli.warn)(
            f"{name}: {pin}{patch_txt}")
    return 0


# Upstream demo material nothing in FUK runs: ~120 MB of the archive before
# filtering (SAM2 notebooks, VGGT/DA3 sample videos). DiffSynth's examples/ is
# NOT excluded — LoRA training runs examples/qwen_image/model_training/train.py.
_EXPORT_SKIP_SUFFIXES = {".ipynb", ".mp4", ".mov", ".webm", ".gif"}
_EXPORT_SKIP_DIRS = {"notebooks", "sav_dataset", "docs"}


def _export_wanted(name: str, rel: str) -> bool:
    parts = Path(rel).parts
    if Path(rel).suffix.lower() in _EXPORT_SKIP_SUFFIXES:
        return False
    if any(p in _EXPORT_SKIP_DIRS for p in parts[:-1]):
        return False
    # SAM2's demo/ is a web demo app.
    return not (name == "segment-anything-2" and parts[0] == "demo")


def cmd_export(args) -> int:
    """Tracked files only (so local scratch, checkpoints and .git stay out),
    in their current — patched — state, minus demo media. Run after `sync`."""
    dest: Path = args.dest
    for name in load_manifest():
        if name in args.skip:
            continue
        src = VENDOR_DIR / name
        if not src.is_dir():
            cli.fail(f"{name} missing — run `fuk vendor sync` first")
            return 1
        files = _git("ls-files", "-z", "--recurse-submodules", cwd=src).stdout.split("\0")
        count = 0
        for rel in filter(None, files):
            if not _export_wanted(name, rel):
                continue
            s = src / rel
            if not s.is_file():  # deleted in the working tree
                continue
            d = dest / name / rel
            d.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(s, d)
            count += 1
        cli.ok(f"{name}: {count} files")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
