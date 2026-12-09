"""FUK: Framework for Unified Kreation"""

__version__ = "0.1.5"


def _vendored_cuss_on_path() -> None:
    """Make the vendored cuss importable when it isn't installed.

    cuss is its own repo, cloned into fuk/vendor/cuss by `fuk vendor sync`
    and installed by `uv sync`. An environment built before the switch (a
    pip venv) doesn't have it installed, and every `fuk.*` import loads this
    file first, so this is the one place that covers the CLI, the server and
    the tests alike. find_spec looks without importing, so `fuk vendor sync`
    still runs before cuss exists. A namespace spec (origin None) is the old
    in-repo cuss/ folder that git leaves behind with its __pycache__, not a
    real package.
    """
    import importlib.util
    import sys
    from pathlib import Path

    try:
        spec = importlib.util.find_spec("cuss")
    except (ImportError, ValueError):
        spec = None
    if spec is not None and spec.origin not in (None, "namespace"):
        return
    vendored = Path(__file__).resolve().parent / "vendor" / "cuss"
    if (vendored / "cuss" / "__init__.py").is_file():
        sys.path.insert(0, str(vendored))
        sys.modules.pop("cuss", None)


_vendored_cuss_on_path()
