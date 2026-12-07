"""`fuk` — the one entry point for installing, checking and running FUK.

    fuk setup            first-run: config, models folder, tools, models
    fuk run              start FUK (built UI + backend on one port)
    fuk dev              Vite dev server + backend (contributors)
    fuk doctor           check every layer; --json for programs
    fuk models list|get  see and download model weights
    fuk config ...       show or change settings
    fuk vendor sync      clone + patch the pinned vendor trees (dev / CI)
    fuk update           update a release install in place

Every subcommand that reports status takes --json. That output is the
contract the future Tauri shell calls, so keep its keys stable.
"""

from __future__ import annotations

import argparse
import sys

from fuk import __version__


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fuk", description="FUK: Framework for Unified Kreation (part of CUSS)")
    parser.add_argument("--version", action="version", version=f"fuk {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="<command>")

    from fuk.cli import config_cmd, doctor, models, run, setup, update, vendor

    for module in (setup, run, doctor, models, config_cmd, update):
        module.register(sub)
    vendor.build_parser(sub.add_parser("vendor", help="pinned vendor trees (git checkouts / CI)"))
    return parser


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    # Never die on output: a Windows console or a redirect (Out-File) may not
    # be UTF-8, and a ✓ that can't be encoded shouldn't abort a command.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    if argv[:1] == ["vendor"]:
        # Before anything imports cuss: on a fresh checkout cuss is one of the
        # trees this fetches.
        from fuk.cli import vendor
        return vendor.main(argv[1:])
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "func", None):
        parser.print_help()
        return 0
    try:
        return int(args.func(args) or 0)
    except KeyboardInterrupt:
        return 130
    except BrokenPipeError:
        # `fuk config show | head`: the reader left; that's not an error.
        import os

        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return 0


if __name__ == "__main__":
    sys.exit(main())
