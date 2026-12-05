"""FUK's door to cuss.media (via fuk.paths, which makes `cuss` importable from
an editable install that predates it). Use h264_args instead of hard-coding
`-c:v libx264` — see cuss/media.py for why."""
# Import order matters: fuk.paths must come before cuss (it sets up the path).

from fuk import paths as _paths  # noqa: F401, I001

from cuss.media import h264_args, h264_encoder  # noqa: F401
