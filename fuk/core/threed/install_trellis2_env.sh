#!/usr/bin/env bash
#
# TRELLIS.2 isolated environment installer
#
# Same arrangement as install_trellis_env.sh, and for the same reason:
# TRELLIS.2 needs torch 2.6-era CUDA extensions (CuMesh, FlexGEMM, o-voxel,
# nvdiffrast) that FUK's main venv (torch 2.9 + cu130) cannot host without
# putting Qwen and Wan at risk. It gets its own environment under
# fuk/vendor/TRELLIS2_ENV, and FUK talks to it over a subprocess (see
# trellis2_worker.py).
#
# This env is separate from TRELLIS v1's on purpose. The two share a torch
# version, but v1 needs spconv/kaolin/diff-gaussian-rasterization and v2 needs
# FlexGEMM/CuMesh/o-voxel. Keeping them apart means a v2 rebuild can never
# break a working v1, and either can be deleted on its own.
#
# Everything lands under fuk/vendor/ (gitignored) and the model cache.
#
# Usage:  bash fuk/core/threed/install_trellis2_env.sh
#
# Weights: TRELLIS.2-4B (MIT) plus three models its pipeline loads:
#   facebook/dinov3-vitl16-pretrain-lvd1689m   GATED: accept the DINOv3
#       licence on its Hugging Face page and log in (`hf auth login`) first
#   microsoft/TRELLIS-image-large              v1's sparse-structure decoder
#   ZhengPeng7/BiRefNet (MIT)                  background removal; replaces
#       the upstream default briaai/RMBG-2.0, which is gated and CC BY-NC
#
set -uo pipefail

THREED_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENDOR_DIR="$(cd "$THREED_DIR/../.." && pwd)/vendor"
ENV_ROOT="$VENDOR_DIR/TRELLIS2_ENV"
MAMBA_BIN="$ENV_ROOT/bin/micromamba"
ENV_PREFIX="$ENV_ROOT/env"
TRELLIS2_SRC="$VENDOR_DIR/TRELLIS2"
BUILD_DIR="$ENV_ROOT/build"
REPO="$(cd "$THREED_DIR/../../.." && pwd)"

# Weights go to <models root>/threed, the folder models.json's trellis2 path
# points at. Ask FUK's own venv for the models root rather than guessing it.
WEIGHTS_DIR="${TRELLIS_WEIGHTS_DIR:-}"
if [ -z "$WEIGHTS_DIR" ]; then
    for candidate in "$REPO/venv/bin/python" "$REPO/.venv/bin/python"; do
        [ -x "$candidate" ] || continue
        root="$(cd "$REPO" && "$candidate" -c 'from fuk import paths; print(paths.models_root())' 2>/dev/null)"
        [ -n "$root" ] && WEIGHTS_DIR="$root/threed" && break
    done
fi
WEIGHTS_DIR="${WEIGHTS_DIR:-$HOME/ai/models/threed}"

# Same toolchain as TRELLIS v1: torch 2.6.0 + cu126, built with CUDA 12.6's
# nvcc and gcc 13 (both from micromamba, not the system). Upstream tests
# torch 2.6.0 + cu124; cu126 is the same torch release.
PY_VERSION="3.10"
CUDA_VERSION="12.6"
GXX_VERSION="13"
TORCH_VERSION="2.6.0"
TORCHVISION_VERSION="0.21.0"
TORCH_INDEX="https://download.pytorch.org/whl/cu126"
XFORMERS_VERSION="0.0.29.post3"
# The first flash-attn release with prebuilt wheels for torch 2.6. An
# unpinned install picks up a wheel built for a different torch and dies on
# import with an undefined c10 symbol, which is exactly what happened in the
# v1 env.
FLASH_ATTN_VERSION="2.7.4.post1"

# Extension pins. Upstream's setup.sh clones these at HEAD; pinning them means
# a rebuild gets the code that was tested.
NVDIFFRAST_REV="253ac4fcea7de5f396371124af597e6cc957bfae"   # v0.4.0, as upstream
CUMESH_REV="12289e1062f0603f2f0d0771b02e1395d247f26f"
FLEXGEMM_REV="6dd94a859c26ee8246888502eada3dd8ad85532e"
UTILS3D_REV="9a4eb15e4021b67b12c460c7057d642626897ec8"      # as upstream

TRELLIS2_MODEL="${TRELLIS2_MODEL:-microsoft/TRELLIS.2-4B}"
DINOV3_MODEL="facebook/dinov3-vitl16-pretrain-lvd1689m"
REMBG_MODEL="${TRELLIS2_REMBG_MODEL:-ZhengPeng7/BiRefNet}"

log()  { printf '\033[96m[trellis2-env]\033[0m %s\n' "$*"; }
ok()   { printf '\033[92m[trellis2-env] ✔\033[0m %s\n' "$*"; }
warn() { printf '\033[93m[trellis2-env] ⚠\033[0m %s\n' "$*"; }
die()  { printf '\033[91m[trellis2-env] ✗\033[0m %s\n' "$*"; exit 1; }

[ -d "$TRELLIS2_SRC/trellis2" ] || die "TRELLIS.2 source not found at $TRELLIS2_SRC
  fuk vendor sync TRELLIS2"
[ -f "$TRELLIS2_SRC/o-voxel/third_party/eigen/CMakeLists.txt" ] \
    || die "o-voxel's Eigen submodule is missing:
  git -C $TRELLIS2_SRC submodule update --init --recursive"

mkdir -p "$ENV_ROOT/bin" "$BUILD_DIR"

# ---------------------------------------------------------------------------
# 1. micromamba: provisions the private toolchain, never touches the shell
# ---------------------------------------------------------------------------
if [ ! -x "$MAMBA_BIN" ]; then
    log "Fetching micromamba…"
    curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest \
        | tar -xvj -C "$ENV_ROOT" bin/micromamba >/dev/null 2>&1 \
        || die "micromamba download failed"
    chmod +x "$MAMBA_BIN"
fi
ok "micromamba: $("$MAMBA_BIN" --version 2>/dev/null || echo unknown)"

export MAMBA_ROOT_PREFIX="$ENV_ROOT/mamba_root"

# ---------------------------------------------------------------------------
# 2. Private toolchain env
# ---------------------------------------------------------------------------
if [ ! -x "$ENV_PREFIX/bin/python" ]; then
    log "Creating env (python $PY_VERSION, gcc $GXX_VERSION, CUDA $CUDA_VERSION)…"
    "$MAMBA_BIN" create -y -p "$ENV_PREFIX" -c conda-forge -c nvidia \
        "python=$PY_VERSION" \
        "gxx_linux-64=$GXX_VERSION" \
        "gcc_linux-64=$GXX_VERSION" \
        "cuda-toolkit=$CUDA_VERSION" \
        ninja cmake git \
        || die "env creation failed"
fi
ok "env: $("$ENV_PREFIX/bin/python" -V)"

PY="$ENV_PREFIX/bin/python"
PIP="$PY -m pip"

# nvcc and the private gcc must win over the system ones for every build.
export CUDA_HOME="$ENV_PREFIX"
export PATH="$ENV_PREFIX/bin:$PATH"
export CC="$(ls "$ENV_PREFIX"/bin/*-linux-gnu-gcc 2>/dev/null | head -1)"
export CXX="$(ls "$ENV_PREFIX"/bin/*-linux-gnu-g++ 2>/dev/null | head -1)"
[ -x "${CC:-}" ] || die "private gcc not found in $ENV_PREFIX/bin"
export CUDAHOSTCXX="$CXX"
# conda-forge's cuda-toolkit keeps headers and libs under targets/<arch>/;
# torch's cpp_extension only looks in $CUDA_HOME/include and lib64.
CUDA_TARGET="$ENV_PREFIX/targets/x86_64-linux"
if [ -d "$CUDA_TARGET/include" ]; then
    export CPATH="$CUDA_TARGET/include${CPATH:+:$CPATH}"
    export CPLUS_INCLUDE_PATH="$CUDA_TARGET/include${CPLUS_INCLUDE_PATH:+:$CPLUS_INCLUDE_PATH}"
    export LIBRARY_PATH="$CUDA_TARGET/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
    export LD_LIBRARY_PATH="$CUDA_TARGET/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    export NVCC_PREPEND_FLAGS="-I$CUDA_TARGET/include ${NVCC_PREPEND_FLAGS:-}"
fi
# 4090 = sm_89. One arch keeps the build to minutes.
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.9}"
export MAX_JOBS="${MAX_JOBS:-8}"
log "CC=$CC"
log "nvcc=$("$ENV_PREFIX/bin/nvcc" --version 2>/dev/null | tail -1)"

# ---------------------------------------------------------------------------
# 3. torch, then wheel-only deps
# ---------------------------------------------------------------------------
CURRENT_TORCH="$($PY -c 'import torch;print(torch.__version__)' 2>/dev/null || echo none)"
if [ "$CURRENT_TORCH" != "$TORCH_VERSION+cu126" ]; then
    log "Installing torch $TORCH_VERSION+cu126 (found: $CURRENT_TORCH)…"
    $PIP install --quiet --force-reinstall \
        "torch==$TORCH_VERSION" "torchvision==$TORCHVISION_VERSION" \
        --index-url "$TORCH_INDEX" || die "torch install failed"
fi
ok "torch: $($PY -c 'import torch;print(torch.__version__, torch.version.cuda)')"

# Every extension below is compiled against this torch ABI; a dependency that
# quietly upgrades torch would leave them failing with undefined symbols.
CONSTRAINTS="$ENV_ROOT/constraints.txt"
cat > "$CONSTRAINTS" <<EOF
torch==$TORCH_VERSION+cu126
torchvision==$TORCHVISION_VERSION+cu126
EOF
export PIP_CONSTRAINT="$CONSTRAINTS"

log "Installing TRELLIS.2 python deps…"
# One per install, so a single bad resolve can't abort the rest.
# transformers: DINOv3ViTModel arrived in 4.56; held below 5 because
# BiRefNet's remote code (trust_remote_code) is written against 4.x.
# kornia/timm/einops are BiRefNet's runtime imports. plyfile and zstandard
# are o-voxel's, installed here because o-voxel goes in with --no-deps.
for dep in pillow imageio imageio-ffmpeg tqdm easydict opencv-python-headless \
           ninja trimesh "transformers>=4.56,<5" safetensors huggingface_hub \
           kornia timm einops plyfile zstandard scipy; do
    $PIP install --quiet "$dep" || warn "dep failed: $dep"
done

$PIP install --quiet "git+https://github.com/EasternJournalist/utils3d.git@$UTILS3D_REV" \
    || warn "utils3d pinned revision failed"

# Sparse attention takes 'xformers' or 'flash_attn' only. xformers is the
# guaranteed backend; flash-attn is faster when its wheel matches.
$PIP install --quiet "xformers==$XFORMERS_VERSION" --index-url "$TORCH_INDEX" \
    && ok "xformers installed (sparse attention backend)" \
    || die "xformers install failed: TRELLIS.2 sparse attention has no usable backend"

if ! $PY -c "import torch, flash_attn_2_cuda" 2>/dev/null; then
    $PIP install --quiet "flash-attn==$FLASH_ATTN_VERSION" --no-build-isolation 2>/dev/null \
        || warn "flash-attn $FLASH_ATTN_VERSION unavailable: using xformers"
    # An installed-but-unloadable flash-attn is worse than none: it imports
    # far enough to be picked, then fails at the first forward pass. The
    # check loads torch first because the extension links against libtorch.
    if ! $PY -c "import torch, flash_attn_2_cuda" 2>/dev/null; then
        $PIP uninstall -y --quiet flash-attn 2>/dev/null
        warn "flash-attn does not load against torch $TORCH_VERSION: removed, xformers will be used"
    fi
fi
$PY -c "import torch, flash_attn_2_cuda" 2>/dev/null && ok "flash-attn loads"

FINAL_TORCH="$($PY -c 'import torch;print(torch.__version__)' 2>/dev/null || echo none)"
[ "$FINAL_TORCH" = "$TORCH_VERSION+cu126" ] \
    || die "torch drifted to $FINAL_TORCH: extensions would not load. Check $CONSTRAINTS"

# ---------------------------------------------------------------------------
# 4. CUDA extensions, built from source in $BUILD_DIR
# ---------------------------------------------------------------------------
build_ext() {
    local name="$1" url="$2" rev="$3" module="$4"
    if $PY -c "import $module" 2>/dev/null; then ok "$name already built"; return 0; fi
    log "Building $name…"
    local src="$BUILD_DIR/$name"
    [ -d "$src" ] || git clone --recursive "$url" "$src" >/dev/null 2>&1 || {
        warn "$name clone failed"; return 1; }
    (cd "$src" && git checkout -q "$rev" && git submodule update --init --recursive -q) \
        || { warn "$name: could not check out $rev"; return 1; }
    if $PIP install --no-build-isolation --no-deps "$src" 2>&1 | tail -20 \
            && $PY -c "import $module" 2>/dev/null; then
        ok "$name built"
    else
        warn "$name FAILED to build"
        return 1
    fi
}

# nvdiffrast: rasterises the mesh in UV space for texture baking.
build_ext nvdiffrast https://github.com/NVlabs/nvdiffrast.git "$NVDIFFRAST_REV" nvdiffrast.torch
# CuMesh: GPU mesh cleanup, remeshing, simplification and UV unwrapping.
build_ext CuMesh https://github.com/JeffreyXiang/CuMesh.git "$CUMESH_REV" cumesh
# FlexGEMM: the sparse 3D convolutions in every TRELLIS.2 decoder.
build_ext FlexGEMM https://github.com/JeffreyXiang/FlexGEMM.git "$FLEXGEMM_REV" flex_gemm

# o-voxel ships inside the TRELLIS.2 tree. It is built from a copy so the
# build artefacts land in $BUILD_DIR, not the pinned vendor checkout. Its
# pyproject names CuMesh and FlexGEMM as unpinned git deps, hence --no-deps:
# they are built above at their pins.
if $PY -c "import o_voxel" 2>/dev/null; then
    ok "o-voxel already built"
else
    log "Building o-voxel…"
    rm -rf "$BUILD_DIR/o-voxel"
    cp -r "$TRELLIS2_SRC/o-voxel" "$BUILD_DIR/o-voxel"
    if $PIP install --no-build-isolation --no-deps "$BUILD_DIR/o-voxel" 2>&1 | tail -20 \
            && $PY -c "import o_voxel" 2>/dev/null; then
        ok "o-voxel built"
    else
        warn "o-voxel FAILED to build"
    fi
fi

# nvdiffrec (renderutils) is not built: only trellis2.renderers' PBR preview
# renderer uses it, and FUK exports GLB without rendering a turntable.

# ---------------------------------------------------------------------------
# 5. Weights
# ---------------------------------------------------------------------------
TARGET="$WEIGHTS_DIR/$(basename "$TRELLIS2_MODEL")"
log "Fetching weights (TRELLIS.2 → $TARGET; the rest → Hugging Face cache)…"
$PY - "$TRELLIS2_MODEL" "$TARGET" "$DINOV3_MODEL" "$REMBG_MODEL" <<'PYEOF'
import sys
from huggingface_hub import snapshot_download, hf_hub_download

model, target, dinov3, rembg = sys.argv[1:5]
failed = False

def step(label, fn):
    global failed
    try:
        fn()
        print(f"  ok       {label}")
    except Exception as e:
        failed = True
        name = type(e).__name__
        print(f"  FAILED   {label}: {name}: {str(e).splitlines()[0] if str(e) else ''}")
        if "Gated" in name or "401" in str(e) or "403" in str(e):
            print(f"           Gated repo: accept its licence at https://huggingface.co/{label.split()[0]}")
            print(f"           and log in with `hf auth login`, then re-run this script.")

step(f"{model}", lambda: snapshot_download(model, local_dir=target))
# pipeline.json loads its sparse-structure decoder from TRELLIS v1's repo.
step("microsoft/TRELLIS-image-large (ss decoder)", lambda: [
    hf_hub_download("microsoft/TRELLIS-image-large", f"ckpts/ss_dec_conv3d_16l8_fp16.{ext}")
    for ext in ("json", "safetensors")])
step(f"{dinov3} (image conditioning)", lambda: snapshot_download(dinov3))
step(f"{rembg} (background removal)", lambda: snapshot_download(rembg))
sys.exit(1 if failed else 0)
PYEOF
WEIGHTS_OK=$?
[ $WEIGHTS_OK -eq 0 ] && ok "weights ready" \
    || warn "some weights are missing: the env is usable, but runs will fail until they download"

# ---------------------------------------------------------------------------
# 6. Verify what the mesh path actually imports
# ---------------------------------------------------------------------------
log "Verifying…"
TRELLIS2_SRC="$TRELLIS2_SRC" $PY - <<'PYEOF'
import os, sys
sys.path.insert(0, os.environ["TRELLIS2_SRC"])
try:
    import torch  # flash_attn_2_cuda links against libtorch: load it first
    import flash_attn_2_cuda  # noqa: F401
    os.environ.setdefault("ATTN_BACKEND", "flash_attn")
except ImportError:
    os.environ.setdefault("ATTN_BACKEND", "xformers")

required = ["torch", "nvdiffrast.torch", "cumesh", "flex_gemm", "o_voxel",
            "o_voxel.postprocess", "utils3d", "trimesh", "cv2", "xformers",
            "kornia", "timm", "einops"]
optional = ["flash_attn"]

missing = []
for m in required:
    try:
        __import__(m); print(f"  ok       {m}")
    except Exception as e:
        print(f"  MISSING  {m}: {type(e).__name__}: {e}"); missing.append(m)
for m in optional:
    try:
        __import__(m); print(f"  ok       {m} (optional)")
    except Exception:
        print(f"  absent   {m} (optional: xformers covers attention)")

try:
    from transformers import DINOv3ViTModel  # noqa: F401
    print("  ok       transformers.DINOv3ViTModel")
except Exception as e:
    print(f"  MISSING  transformers.DINOv3ViTModel: {type(e).__name__}: {e}")
    missing.append("transformers>=4.56")

try:
    from trellis2.pipelines import Trellis2ImageTo3DPipeline  # noqa: F401
    print("  ok       trellis2.pipelines")
except Exception as e:
    print(f"  MISSING  trellis2.pipelines: {type(e).__name__}: {e}")
    missing.append("trellis2")

print()
if missing:
    print("INCOMPLETE: missing", ", ".join(missing))
    sys.exit(1)
print("TRELLIS.2 environment is READY")
PYEOF

# FUK reads this marker as "the env imports cleanly". Weights are checked at
# run time, where a gated-model failure gets its own message.
if [ $? -eq 0 ]; then
    date -Iseconds > "$ENV_ROOT/READY"
    ok "Done. FUK will detect the environment at $ENV_PREFIX"
    [ $WEIGHTS_OK -eq 0 ] || exit 2
else
    rm -f "$ENV_ROOT/READY"
    warn "Environment is incomplete: TRELLIS.2 will report as unavailable in the UI."
    warn "TRELLIS v1 and VGGT are unaffected."
    exit 1
fi
