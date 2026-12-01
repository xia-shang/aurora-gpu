#!/usr/bin/env bash
# Build (if needed) and run the Vulkan compute demos and the triangle graphics
# demo through the system Vulkan loader, using the generated Aurora ICD
# manifest.
#
#   sw/vulkan/run.sh [build-dir]
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
BUILD="${1:-$REPO/build/vulkan}"
MANIFEST="$BUILD/aurora_icd.x86_64.json"

if [ ! -x "$BUILD/aurora_vk_demo" ] || [ ! -x "$BUILD/aurora_vk_triangle" ] ||
   [ ! -f "$BUILD/shaders/vecadd.spv" ]; then
    cmake -S "$REPO/sw/vulkan" -B "$BUILD"
    cmake --build "$BUILD" -j"$(nproc)"
fi

if [ ! -f "$MANIFEST" ]; then
    echo "missing ICD manifest: $MANIFEST" >&2
    exit 1
fi

export VK_ICD_FILENAMES="$MANIFEST"
export VK_LOADER_DEBUG="${VK_LOADER_DEBUG:-error}"

echo "== vecadd (SSBO + push constants) =="
"$BUILD/aurora_vk_demo" "$BUILD/shaders/vecadd.spv"
echo
echo "== saxpy (4-iteration loop) =="
"$BUILD/aurora_vk_demo" "$BUILD/shaders/saxpy.spv" saxpy
echo
echo "== triangle (graphics pipeline + software rasterizer) =="
"$BUILD/aurora_vk_triangle" "$BUILD/triangle.png"
