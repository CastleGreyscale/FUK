# syntax=docker/dockerfile:1
# FUK on RunPod — the whole app on a rented GPU ("lift-and-shift").
#
# Build with deploy/runpod/build.sh, not `docker build .` from the repo root:
# the script sends only git-visible files as the build context, so the venvs,
# models and outputs sitting in the working tree never reach the daemon.
#
# The image holds code and environment only. Everything that should outlive a
# pod — configs, weights, project files, outputs, the HF cache — lives on the
# /workspace volume, wired up by entrypoint.sh at boot.
#
# ── Why the layers are laid out like this ────────────────────────────────────
# Every pod start lands on whatever host has a free GPU, and that host pulls
# every layer it doesn't already have. So:
#   * The environment is built from the dependency files only (uv.lock, the
#     vendor manifest), never from FUK's code. A code-only change then rebuilds
#     just the small layers at the end, and a host that ran any recent image
#     pulls a few MB instead of the whole environment.
#   * The environment is split into several multi-GB layers rather than one, so
#     a cold host downloads and unpacks them in parallel.
#   * COPY --link keeps those layers independent of the base below them.
# This file does setup.sh's steps inline (setup.sh stays the checkout path) so
# that it can split them. Check a change with `docker history`: after editing
# only FUK code, every layer above "COPY . ." should be CACHED.

# ── base: OS packages, node, uv ──────────────────────────────────────────────
FROM ubuntu:24.04 AS base

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# Ubuntu 24.04 ships Python 3.12, the version FUK requires.
# build-essential stays in the runtime image: Triton (sage-attn) compiles its
# launcher stubs with the system C compiler at first use.
# libgl1/libglib2.0-0 back opencv; openssh-server is how you reach the pod.
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.12 python3.12-venv python3.12-dev \
        build-essential git git-lfs curl wget ca-certificates \
        ffmpeg libgl1 libglib2.0-0 \
        openssh-server rsync tmux nano htop \
    && curl -fsSL https://deb.nodesource.com/setup_20.x | bash - \
    && apt-get install -y --no-install-recommends nodejs \
    && rm -rf /var/lib/apt/lists/*

# Where setup.sh would put it.
RUN curl -LsSf https://astral.sh/uv/install.sh \
        | env UV_INSTALL_DIR=/root/.local/bin sh >/dev/null

WORKDIR /opt/fuk

# ── deps: the Python environment, vendor trees and tools (builder only) ──────
# Nothing in this stage reaches the image except what the final stage copies
# out of it, so its caches and scratch files cost nothing.
FROM base AS deps

ENV UV=/root/.local/bin/uv \
    UV_PROJECT_ENVIRONMENT=/opt/fuk/venv \
    UV_LINK_MODE=copy

# Vendor trees: `fuk vendor sync` is stdlib-only and needs just these files.
# Then `fuk vendor export` keeps what a release install ships (tracked,
# patched files; no .git, no demo media), which saves ~2 GB of git history.
COPY pyproject.toml uv.lock ./
COPY fuk/__init__.py fuk/vendor_manifest.toml fuk/
COPY fuk/cli/__init__.py fuk/cli/__main__.py fuk/cli/vendor.py fuk/cli/
COPY fuk/vendor/patches/ fuk/vendor/patches/
RUN "$UV" run --no-project --python 3.12 python -m fuk.cli vendor sync \
    && "$UV" run --no-project --python 3.12 python -m fuk.cli vendor export /tmp/vendor \
    && find fuk/vendor -mindepth 1 -maxdepth 1 ! -name patches -exec rm -rf {} + \
    && mv /tmp/vendor/* fuk/vendor/

# The torch wheel index follows the host *driver*: cu132 needs a driver that
# supports CUDA 13.2. Filter for that when deploying, or build with an older
# index (e.g. --build-arg FUK_TORCH_INDEX=cu126) for older hosts.
ARG FUK_TORCH_INDEX=cu132
# Everything in uv.lock except FUK itself, which is installed with the code.
# Bytecode is compiled here, once: otherwise the first import of torch & co.
# writes .pyc files into whichever layer runs it (the per-commit one, below)
# or, at runtime, onto the pod's disk on every boot.
# The cache mount only speeds up rebuilds after a uv.lock change.
RUN --mount=type=cache,target=/root/.cache/uv \
    case "$FUK_TORCH_INDEX" in cu132|cu126) ;; \
        *) echo "FUK_TORCH_INDEX must be cu132 or cu126" >&2; exit 1 ;; esac \
    && "$UV" sync --frozen --no-install-project --compile-bytecode \
           --extra "$FUK_TORCH_INDEX" --extra dev

# Tool downloads (`fuk setup`'s tools step: NCNN upscalers, the SAM2
# checkpoint). The URLs live in setup.py, so only it and what it imports are
# copied: a change elsewhere in FUK doesn't re-download ~1.4 GB. ffmpeg comes
# from apt. A failed download fails the build instead of shipping a pod
# without the tool.
COPY fuk/paths.py fuk/
COPY fuk/cli/setup.py fuk/cli/
RUN FUK_SAM2_DIR=/opt/fuk/fuk/vendor/segment-anything-2/checkpoints \
    venv/bin/python - <<'EOF'
from fuk.cli.setup import install_tools

failed = []

def record(step, status, detail=""):
    print(f"[tools] {step}: {status} {detail}", flush=True)
    if status in ("warn", "fail"):
        failed.append(step)

install_tools(record, quiet=True)
raise SystemExit(f"tool downloads failed: {failed}" if failed else 0)
EOF

# ── the image ────────────────────────────────────────────────────────────────
FROM base

# The environment in separate layers, biggest pieces on their own.
ARG SP=/opt/fuk/venv/lib/python3.12/site-packages
COPY --link --from=deps $SP/nvidia $SP/nvidia
COPY --link --from=deps $SP/torch $SP/torch
COPY --link --from=deps \
     --exclude=lib/python3.12/site-packages/nvidia \
     --exclude=lib/python3.12/site-packages/torch \
     /opt/fuk/venv /opt/fuk/venv
COPY --link --from=deps --exclude=segment-anything-2/checkpoints \
     /opt/fuk/fuk/vendor /opt/fuk/fuk/vendor
COPY --link --from=deps /opt/fuk/fuk/vendor/segment-anything-2/checkpoints \
     /opt/fuk/fuk/vendor/segment-anything-2/checkpoints
COPY --link --from=deps /root/.local/share/cuss/bin /root/.local/share/cuss/bin

# Frontend packages for `fuk dev` (what services.sh runs). npm, as setup.sh
# uses when bun is absent; its download cache is left out of the layer.
COPY fuk/ui/package.json fuk/ui/
RUN cd fuk/ui \
    && npm install --no-audit --no-fund --cache /tmp/npm-cache \
    && rm -rf /tmp/npm-cache

# ── FUK's code: everything below here is rebuilt on every commit ─────────────
# deploy/ is copied last: the pod scripts change far more often than FUK does.
COPY --exclude=deploy . .

# setup.sh writes first-run configs into the in-repo fuk/config and fuk/ui/data
# (from fuk/config_templates/); entrypoint.sh later swaps them for links onto
# the volume. The rm covers build contexts from before those stopped being
# committed symlinks.
RUN rm -f fuk/config fuk/ui/data && mkdir -p fuk/config/tools fuk/ui/data

# FUK itself into the existing environment (the dependencies are already
# there, so this installs FUK and re-links the editable vendor packages), then
# `fuk setup`'s config step. PYTHONDONTWRITEBYTECODE keeps the .pyc files
# setup's doctor would write (~90 MB) out of this per-commit layer.
ARG FUK_TORCH_INDEX=cu132
RUN --mount=type=cache,target=/root/.cache/uv \
    export PYTHONDONTWRITEBYTECODE=1 \
    && UV_PROJECT_ENVIRONMENT=/opt/fuk/venv UV_LINK_MODE=copy \
       /root/.local/bin/uv sync --frozen --extra "$FUK_TORCH_INDEX" --extra dev \
    && FUK_CONFIG_DIR=/opt/fuk/fuk/config FUK_DATA_DIR=/opt/fuk/fuk/ui/data \
       venv/bin/fuk setup --yes --no-tools

# Keep what setup produced as the seed for a fresh volume, then clear the
# directories so nothing at runtime reads the baked-in copies by mistake.
RUN mkdir -p /opt/fuk-seed \
    && mv fuk/config /opt/fuk-seed/config \
    && mv fuk/ui/data /opt/fuk-seed/data \
    && rm -rf fuk/cache fuk/outputs

COPY deploy/ deploy/

ARG FUK_GIT_SHA=unknown
LABEL org.opencontainers.image.revision="$FUK_GIT_SHA" \
      org.opencontainers.image.title="fuk-runpod"
ENV FUK_GIT_SHA="$FUK_GIT_SHA"

# 22 = SSH (expose as TCP on the pod). 3000/8000 are deliberately not meant to
# be exposed through RunPod's HTTP proxy: FUK has no authentication, and a proxy
# URL is reachable by anyone who has it. Reach the UI over `fukpod ui` instead.
EXPOSE 22

CMD ["/opt/fuk/deploy/runpod/entrypoint.sh"]
