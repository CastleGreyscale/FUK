#!/bin/bash
# Build the FUK RunPod image.
#
#   deploy/runpod/build.sh                 # tag fuk-runpod:<sha>, plus :latest
#   FUK_IMAGE=ghcr.io/you/fuk-runpod deploy/runpod/build.sh --push
#   FUK_TORCH_INDEX=cu126 deploy/runpod/build.sh   # for hosts with older drivers
#
#   --push          push both tags once built (registry login needed)
#   --allow-dirty   let --push publish an image built from uncommitted changes
#   --zstd          with --push: compress the pushed layers with zstd instead of
#                   gzip. Hosts unpack them several times faster. Opt-in until a
#                   RunPod host has been seen pulling one; if a pod then fails
#                   with a "media type" or "unpack" error, push again without it.
#
# The build context is exactly the files git can see — tracked plus untracked
# but not ignored — taken from the working tree. That keeps venvs, models and
# outputs out of the context, and still lets you build uncommitted changes.
# A dirty tree is tagged <sha>-dirty so an image never claims a commit it isn't.
set -euo pipefail

PUSH=0
ALLOW_DIRTY=0
ZSTD=0
for arg in "$@"; do
    case "$arg" in
        --push) PUSH=1 ;;
        --allow-dirty) ALLOW_DIRTY=1 ;;
        --zstd) ZSTD=1 ;;
        *) echo "unknown option: $arg" >&2; exit 1 ;;
    esac
done

if [ "$ZSTD" = 1 ] && [ "$PUSH" = 0 ]; then
    echo "✗ --zstd only applies to a push: add --push." >&2
    exit 1
fi

cd "$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)"

IMAGE="${FUK_IMAGE:-fuk-runpod}"
SHA="$(git rev-parse --short HEAD)"
if [ -n "$(git status --porcelain)" ]; then
    SHA="$SHA-dirty"
fi

# Checked before the build, not after: a 10-minute build that can't be pushed
# is a waste. Pods pull :latest, so a dirty image would become what they run.
if [ "$PUSH" = 1 ] && [[ "$SHA" == *-dirty ]] && [ "$ALLOW_DIRTY" = 0 ]; then
    echo "✗ Uncommitted changes — commit first, or add --allow-dirty to push anyway." >&2
    git status --short >&2
    exit 1
fi

# zstd is chosen when the layers are exported, so a zstd push happens inside
# the build: the image is pushed under both -t tags and also kept locally.
OUTPUT=()
if [ "$ZSTD" = 1 ]; then
    OUTPUT=(--output type=image,push=true,compression=zstd,force-compression=true,oci-mediatypes=true)
fi

echo "→ Building $IMAGE:$SHA (torch index ${FUK_TORCH_INDEX:-cu132})"

# Deleted-but-tracked files are still listed by ls-files; filter to what exists
# (symlinks included, even dangling ones — the Dockerfile replaces those).
git ls-files -z --cached --others --exclude-standard --deduplicate \
    | while IFS= read -r -d '' f; do
        if [ -e "$f" ] || [ -L "$f" ]; then printf '%s\0' "$f"; fi
      done \
    | tar --null --no-recursion -T - -cf - \
    | docker build \
        -f deploy/runpod/Dockerfile \
        --build-arg FUK_TORCH_INDEX="${FUK_TORCH_INDEX:-cu132}" \
        --build-arg FUK_GIT_SHA="$SHA" \
        -t "$IMAGE:$SHA" -t "$IMAGE:latest" \
        "${OUTPUT[@]}" \
        -

echo ""
echo "✓ Built $IMAGE:$SHA"

if [ "$ZSTD" = 1 ]; then
    echo "✓ Pushed $IMAGE:$SHA and :latest (zstd layers)"
elif [ "$PUSH" = 1 ]; then
    docker push "$IMAGE:$SHA"
    docker push "$IMAGE:latest"
    echo "✓ Pushed $IMAGE:$SHA and :latest"
else
    echo "  Push with:  $0 --push   (or: docker push $IMAGE:$SHA && docker push $IMAGE:latest)"
fi
