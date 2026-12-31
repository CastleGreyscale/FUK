"""Reading a video clip must not fork a copy of the FUK server.

imageio-ffmpeg launches ffmpeg with a preexec_fn unless told not to, and that
makes Python fork the whole process. In a server with CUDA and many threads the
fork can deadlock, leaving a frozen copy that holds the port and the RAM.
"""

from __future__ import annotations

import ast
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

SERVER = Path(__file__).resolve().parent.parent / "fuk" / "ui" / "fuk_web_server.py"
SWITCH = "IMAGEIO_FFMPEG_NO_PREVENT_SIGINT"


def _switch_statement() -> tuple[int, ast.stmt]:
    """The server's top-level statement that sets the switch, and its line."""
    for node in ast.parse(SERVER.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Expr) and SWITCH in ast.dump(node):
            return node.lineno, node
    raise AssertionError(f"fuk_web_server.py no longer sets {SWITCH}")


def test_server_sets_the_switch_before_loading_anything():
    # From the source: importing the server starts the generation backend.
    line, node = _switch_statement()
    fake_os = SimpleNamespace(environ={})
    eval(compile(ast.Expression(node.value), str(SERVER), "eval"), {"os": fake_os})
    assert fake_os.environ == {SWITCH: "1"}

    tree = ast.parse(SERVER.read_text(encoding="utf-8"))
    first_app_import = min(n.lineno for n in tree.body if isinstance(n, ast.ImportFrom)
                           and n.module and n.module.split(".")[0] in {"fuk", "core", "fastapi"})
    assert line < first_app_import


@pytest.mark.parametrize("launch", ["read", "write"])
def test_imageio_ffmpeg_honours_the_switch(launch, monkeypatch, tmp_path):
    """Fails if an imageio-ffmpeg update drops or renames its switch."""
    imageio_ffmpeg = pytest.importorskip("imageio_ffmpeg")
    monkeypatch.setenv(SWITCH, "1")
    monkeypatch.setattr(imageio_ffmpeg._io, "get_ffmpeg_exe", lambda: "ffmpeg")
    seen = {}

    class Launched(Exception):
        pass

    def fake_popen(cmd, **kwargs):
        seen.update(kwargs)
        raise Launched

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    if launch == "read":
        clip = tmp_path / "clip.mp4"
        clip.write_bytes(b"")
        frames = imageio_ffmpeg.read_frames(str(clip))
    else:
        # The encoder is named so that it isn't looked up by running ffmpeg.
        frames = imageio_ffmpeg.write_frames(str(tmp_path / "out.mp4"), (64, 64), codec="libx264")
    with pytest.raises(Launched):
        frames.send(None)
    assert "preexec_fn" in seen
    assert seen["preexec_fn"] is None
