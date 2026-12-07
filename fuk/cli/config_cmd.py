"""`fuk config` — where things live, and how to change it."""

from __future__ import annotations

from pathlib import Path

from cuss import cli
from cuss import config as cuss_config

from fuk import paths


def register(sub) -> None:
    p = sub.add_parser("config", help="show or change settings")
    csub = p.add_subparsers(dest="config_command", metavar="<show|set>")

    sp = csub.add_parser("show", help="resolved folders and shared settings")
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func=cmd_show)

    st = csub.add_parser("set", help="change a setting")
    st.add_argument("key", help="models_dir | port | outputs_dir | cache_dir | data_dir | "
                                "ffmpeg | ollama_host | any dotted cuss.toml key")
    st.add_argument("value", help="new value ('' to unset)")
    st.set_defaults(func=cmd_set)

    up = csub.add_parser("update", help="merge this version's new settings into your config")
    up.add_argument("--dry-run", action="store_true", help="show what would change, write nothing")
    up.add_argument("--json", action="store_true")
    up.set_defaults(func=cmd_update)

    p.set_defaults(func=cmd_show, json=False)


def snapshot() -> dict:
    folders = {}
    for kind in ("config", "data", "outputs", "cache"):
        path, source = paths.APP.resolve_with_source(kind)
        folders[kind] = {"path": str(path), "source": source}
    return {
        "folders": folders,
        "models_dir": str(paths.models_root()),
        "cuss_toml": str(cuss_config.config_file()),
        "shared": cuss_config.load(),
    }


def cmd_show(args) -> int:
    snap = snapshot()
    if getattr(args, "json", False):
        cli.emit_json(snap)
        return 0
    cli.say(cli.style("Folders", "bold"))
    for kind, info in snap["folders"].items():
        cli.say(f"  {kind:<8} {info['path']}  " + cli.style(f"({info['source']})", "dim"))
    cli.say(f"  {'models':<8} {snap['models_dir']}")
    cli.say()
    cli.say(cli.style("Shared settings", "bold") + f"  {snap['cuss_toml']}")
    text = cuss_config.dumps(snap["shared"]).strip() if snap["shared"] else "(none yet)"
    for line in text.splitlines():
        cli.say(f"  {line}")
    cli.say()
    cli.say(cli.style("Sources: env > cuss.toml > legacy (in-repo) > default", "dim"))
    return 0


_ALIASES = {
    "port": "apps.fuk.port",
    "outputs_dir": "apps.fuk.outputs_dir",
    "cache_dir": "apps.fuk.cache_dir",
    "data_dir": "apps.fuk.data_dir",
    "config_dir": "apps.fuk.config_dir",
    "ffmpeg": "tools.ffmpeg",
    "ffprobe": "tools.ffprobe",
    "ollama_host": "services.ollama_host",
}


def cmd_set(args) -> int:
    key, value = args.key, args.value
    if key == "models_dir":
        if not value:
            cli.fail("models_dir can't be empty.")
            return 2
        from fuk.cli.setup import set_models_dir

        folder = Path(value).expanduser().resolve()
        folder.mkdir(parents=True, exist_ok=True)
        set_models_dir(folder)
        cli.ok(f"models_dir = {folder} (cuss.toml and defaults.json)")
        return 0

    dotted = _ALIASES.get(key, key)
    parsed: object = value
    if dotted.endswith(".port"):
        try:
            parsed = int(value)
        except ValueError:
            cli.fail("port must be a number")
            return 2
    elif dotted.endswith("_dir") and value:
        parsed = str(Path(value).expanduser().resolve())
    cuss_config.set(dotted, parsed if value != "" else None)
    cli.ok(f"{dotted} = {parsed!r}" if value != "" else f"{dotted} unset")
    if dotted.endswith("_dir"):
        cli.say(cli.style("Folder changes apply the next time FUK starts. Existing files are "
                          "not moved.", "dim"))
    return 0


def cmd_update(args) -> int:
    """Three-way merge of shipped templates into the live config (see
    cuss/configmerge.py): new settings arrive, defaults the user never touched
    follow the new version, everything the user changed stays."""
    from fuk.cli.setup import update_configs

    results = update_configs(dry_run=args.dry_run)
    if args.json:
        cli.emit_json({
            "dry_run": args.dry_run,
            "files": {rel: [{"kind": c.kind, "path": ".".join(c.path), "old": c.old,
                             "new": c.new} for c in changes]
                      for rel, changes in results.items()},
        })
        return 0
    total = sum(len(c) for c in results.values())
    if not total:
        cli.ok(f"Config is up to date ({paths.CONFIG_DIR})")
        return 0
    for rel, changes in results.items():
        if not changes:
            continue
        cli.say(cli.style(rel, "bold"))
        for c in changes:
            cli.say(f"  {c.describe()}")
    if args.dry_run:
        cli.say(f"\n{total} change(s) would be made. Run `fuk config update` to apply.")
    else:
        cli.ok(f"Applied {total} change(s); the previous files were saved as *.bak-<time>.")
    return 0
