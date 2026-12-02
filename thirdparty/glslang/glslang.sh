#!/usr/bin/env bash
# Resolve glslangValidator without hard-coding a host path.
set -euo pipefail

if [[ -n "${AURORA_GLSLANG:-}" && -x "${AURORA_GLSLANG}" ]]; then
    exec "${AURORA_GLSLANG}" "$@"
fi

ROOT="${BUILD_WORKSPACE_DIRECTORY:-$(pwd)}"
for candidate in \
    "$ROOT/.tools/glslang/bin/glslangValidator" \
    "$(command -v glslangValidator || true)"; do
    if [[ -n "$candidate" && -x "$candidate" ]]; then
        exec "$candidate" "$@"
    fi
done

echo "error: glslangValidator not found." >&2
echo "       Run sw/vulkan/scripts/fetch-vulkan.sh or set AURORA_GLSLANG." >&2
exit 1
