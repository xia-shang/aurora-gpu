#!/usr/bin/env bash
# Compile the given GLSL shaders with glslangValidator, then run a test binary
# that was compiled with AURORA_SPV_DIR="." from the temporary shader dir.
#
# Usage: run_spv_test.sh <test-binary> <shader>...
#
# glslangValidator is external to Bazel. Accept it from $AURORA_GLSLANG, the
# local .tools/glslang tree (when `bazel test` is invoked from the workspace
# with the env var pointing there), or PATH. If it cannot be found the test
# prints SKIP and succeeds: the Bazel target is optional by design.
set -euo pipefail

BIN="$(realpath "$1")"
shift

GLSLANG="${AURORA_GLSLANG:-}"
if [[ -z "$GLSLANG" ]]; then
    GLSLANG="$(command -v glslangValidator || true)"
fi
if [[ -z "$GLSLANG" || ! -x "$GLSLANG" ]]; then
    echo "SKIP: glslangValidator not found."
    echo "      Set AURORA_GLSLANG=/path/to/glslangValidator, e.g."
    echo "      --test_env=AURORA_GLSLANG=\$PWD/.tools/glslang/bin/glslangValidator"
    exit 0
fi

OUT="$(mktemp -d)"
trap 'rm -rf "$OUT"' EXIT

for src in "$@"; do
    case "$src" in
        *.comp) out="$OUT/$(basename "$src" .comp).spv" ;;
        *) out="$OUT/$(basename "$src").spv" ;;
    esac
    echo "glslangValidator: $(basename "$src") -> $(basename "$out")"
    "$GLSLANG" -V --target-env vulkan1.1 "$src" -o "$out"
done

cd "$OUT"
exec "$BIN"
