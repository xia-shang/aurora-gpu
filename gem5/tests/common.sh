#!/usr/bin/env bash
# Shared environment for the Aurora gem5 test harness.
#
# The gem5 binary links against the Python used at build time.  When the tree
# was built with the rootless uv Python (see gem5/README.md), libpython lives
# in .tools/uv-python/*/lib and is not on the default loader path.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

GEM5_OPT="${GEM5_OPT:-$ROOT/.tools/gem5/build/RISCV/gem5.opt}"
GEM5_SRC="${GEM5_SRC:-$ROOT/.tools/gem5}"
RISCV="${RISCV:-$ROOT/.tools/riscv/usr/bin}"
OUTDIR="${OUTDIR:-$ROOT/build/gem5}"

find_libpython_dir() {
    local candidate
    for candidate in \
        "$ROOT"/.tools/uv-python/*/lib \
        "$ROOT"/.tools/venv/lib \
        /usr/lib/x86_64-linux-gnu \
        /usr/lib/aarch64-linux-gnu; do
        if compgen -G "$candidate/libpython3*.so*" >/dev/null 2>&1; then
            echo "$candidate"
            return 0
        fi
    done
    return 1
}

if libdir="$(find_libpython_dir)"; then
    export LD_LIBRARY_PATH="$libdir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

skip_or_fail() {
    local msg="$1"
    echo "SKIP: $msg" >&2
    if [[ "${STRICT:-0}" == "1" ]]; then
        echo "error: --strict requested, treating SKIP as a failure" >&2
        return 1
    fi
    return 0
}

require_gem5() {
    if [[ ! -x "$GEM5_OPT" ]]; then
        skip_or_fail "gem5 not built at $GEM5_OPT (build it as documented in gem5/README.md)" || exit 1
        exit 0
    fi
}

require_toolchain() {
    if [[ ! -x "$RISCV/riscv64-unknown-elf-gcc" ]]; then
        skip_or_fail "RISC-V bare-metal GCC not found at $RISCV (set RISCV=/path/to/bin)" || exit 1
        exit 0
    fi
}
