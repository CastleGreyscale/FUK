"""UI conventions, shared with DAMMIT through cuss."""

import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
STYLES = REPO / "fuk" / "ui" / "src" / "styles"


def test_css_spacing_uses_the_scale():
    """Padding, margin and gap use the spacing tokens, not hard-coded values.

    Fix with `python -m cuss.stylecheck fuk/ui/src/styles --write`.
    """
    r = subprocess.run([sys.executable, "-m", "cuss.stylecheck", str(STYLES), "--check"],
                       capture_output=True, text=True, check=False)
    assert r.returncode == 0, r.stdout


def test_base_css_is_the_shared_copy():
    """styles/cuss/base.css is a copy of cuss's (Vite can't import from the
    vendored package). Refresh it: cp fuk/vendor/cuss/cuss/ui/base.css
    fuk/ui/src/styles/cuss/base.css"""
    import cuss

    shared = Path(cuss.__file__).parent / "ui" / "base.css"

    # Line endings aside: a Windows checkout may convert either copy to CRLF.
    def norm(f):
        return f.read_bytes().replace(b"\r\n", b"\n")

    assert norm(STYLES / "cuss" / "base.css") == norm(shared)
