#!/usr/bin/env bash
# Build the Aurora Vulkan compute stack and run its tests.
#
#   sw/vulkan/scripts/build.sh [build-dir]
#
# The build dir defaults to <repo>/build/vulkan (git-ignored).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../../.." && pwd)"
BUILD="${1:-$REPO/build/vulkan}"

"$HERE/fetch-vulkan.sh"

cmake -S "$REPO/sw/vulkan" -B "$BUILD"
cmake --build "$BUILD" -j"$(nproc)"

ctest --test-dir "$BUILD" --output-on-failure
