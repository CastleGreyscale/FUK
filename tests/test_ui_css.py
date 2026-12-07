"""UI stylesheet conventions."""

import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def test_css_spacing_uses_the_scale():
    """Padding, margin and gap use the spacing tokens, not hard-coded values.

    Fix with `python fuk/ui/tools/spacing_sweep.py fuk/ui/src/styles --write`.
    """
    r = subprocess.run(
        [sys.executable, str(REPO / "fuk/ui/tools/spacing_sweep.py"),
         str(REPO / "fuk/ui/src/styles"), "--check"],
        capture_output=True, text=True, check=False,
    )
    assert r.returncode == 0, r.stdout
