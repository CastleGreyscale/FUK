"""Build the release archives the installers download: fuk.tar.gz and fuk.zip.

    python install/build_release.py --out release/

Contents (one top-level `fuk/` folder):
  * every git-tracked file at HEAD (or the working tree with --worktree)
  * fuk/ui/dist — the built UI, so users never need Node (build it first)
  * fuk/vendor/<tree> — the pinned upstream trees, already patched, tracked
    files only (via `fuk vendor export`), so users never need git

Needs only the standard library (the vendor export is stdlib-only; it never
imports torch or cuss), so it runs on a bare CI runner. Fixed asset names (no version
in the filename) are what let the installers use GitHub's stable
releases/latest/download/<name> URLs.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))


def tracked_files(worktree: bool) -> list[str]:
    cmd = ["git", "ls-files", "-z"]
    if worktree:
        cmd += ["--cached", "--others", "--exclude-standard"]
    out = subprocess.run(cmd, cwd=REPO, check=True, capture_output=True, text=True).stdout
    return sorted({f for f in out.split("\0") if f})


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=REPO / "release")
    ap.add_argument("--worktree", action="store_true",
                    help="include uncommitted and untracked (non-ignored) files — local tests")
    ap.add_argument("--skip-vendor", nargs="*", default=["TRELLIS", "TRELLIS2"],
                    help="vendor trees to leave out (default: TRELLIS and TRELLIS2, "
                         "Linux-only and optional)")
    args = ap.parse_args()

    dist = REPO / "fuk" / "ui" / "dist"
    if not (dist / "index.html").is_file():
        print("fuk/ui/dist is missing — run `bun run build` in fuk/ui first.", file=sys.stderr)
        return 1

    args.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp) / "fuk"
        for rel in tracked_files(args.worktree):
            src = REPO / rel
            if not src.is_file() or src.is_symlink():
                continue  # deleted in the worktree, or a (legacy) symlink
            dst = stage / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        shutil.copytree(dist, stage / "fuk" / "ui" / "dist", dirs_exist_ok=True)

        from fuk.cli import vendor

        rc = vendor.cmd_export(argparse.Namespace(dest=stage / "fuk" / "vendor",
                                                  skip=args.skip_vendor))
        if rc:
            return rc

        tar_path = args.out / "fuk.tar.gz"
        with tarfile.open(tar_path, "w:gz") as t:
            t.add(stage, arcname="fuk")
        zip_path = args.out / "fuk.zip"
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
            for f in sorted(stage.rglob("*")):
                if f.is_file():
                    z.write(f, Path("fuk") / f.relative_to(stage))
        for p in (tar_path, zip_path):
            print(f"{p}  {p.stat().st_size / 1e6:.1f} MB")
        for script in ("install.sh", "install.ps1"):
            shutil.copy2(REPO / "install" / script, args.out / script)
    return 0


if __name__ == "__main__":
    sys.exit(main())
