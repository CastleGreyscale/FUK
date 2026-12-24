"""`fuk update` — update a release install in place.

A release install (made by install.sh / install.ps1) records how it was made
in `.cuss-install.json` at the top of the version folder. Updating just runs
the same installer again: it installs the new release into its own version
folder, builds that folder's environment, then repoints the `fuk` launcher.
The running version's files are never overwritten, which matters on Windows
(a running .exe can't be replaced) and means a failed update leaves the old
version working.

Git checkouts update the git way; this command says so.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

from cuss import cli

from fuk import __version__, paths

MARKER = paths.REPO_DIR / ".cuss-install.json"


def register(sub) -> None:
    p = sub.add_parser("update", help="update a release install")
    p.add_argument("--version", dest="target", help="install this version instead of the latest")
    p.set_defaults(func=cmd_update)


def cmd_update(args) -> int:
    if not MARKER.is_file():
        if (paths.REPO_DIR / ".git").exists():
            cli.say("This is a git checkout. Update with:")
            cli.say("  git pull && fuk vendor sync && uv sync --frozen --extra cu132")
            return 0
        cli.fail(f"No install record ({MARKER.name}); reinstall with the installer from "
                 "https://fuk-ai.io")
        return 1

    # utf-8-sig: install.ps1 up to FUK 0.1.7 / DAMMIT 0.1.4 wrote the record with
    # Windows PowerShell 5.1's `Set-Content -Encoding UTF8`, which adds a BOM.
    info = json.loads(MARKER.read_text(encoding="utf-8-sig"))
    env = os.environ.copy()
    env["CUSS_INSTALL_ROOT"] = info["install_root"]
    if info.get("cuda_extra"):
        env["FUK_CUDA"] = info["cuda_extra"]
    if args.target:
        env["FUK_VERSION"] = args.target
    cli.say(f"Installed: fuk {__version__}. Running the installer to update…")

    if sys.platform == "win32":
        # Detached: this process (and the venv it runs from) must exit before
        # the launcher can be repointed and the old version cleaned up.
        script = f"irm {info['installer_url']} | iex"
        subprocess.Popen(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", script],
            env=env, creationflags=subprocess.CREATE_NEW_CONSOLE)
        cli.ok("The update continues in a new window.")
        return 0
    return subprocess.call(["sh", "-c", f"curl -LsSf {info['installer_url']} | sh"], env=env)
