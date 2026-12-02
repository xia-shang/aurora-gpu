#!/usr/bin/env bash
# Build the gem5 RISCV binary from the pinned gem5 submodule with the
# Aurora EXTRAS overlay.
#
#   thirdparty/aurora-gem5/tests/build_gem5.sh [extra scons args...]
#
# Prerequisites: the gem5 submodule checked out (`git submodule update --init
# --depth 1 thirdparty/gem5`); a C++20 compiler
# (GCC 11..16 / Clang 14..22), scons, Python >= 3.10 with development headers,
# m4 and zlib development files.  See thirdparty/aurora-gem5/README.md for the
# rootless setup used in this workspace.
#
# Environment:
#   GEM5_SRC    gem5 submodule (default <repo>/thirdparty/gem5)
#   JOBS        parallel build jobs (default nproc)
#   SCONS       scons executable (default: scons, then .tools/venv/bin/scons)
#   PYTHON_CONFIG  python3-config for gem5's embedded Python
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
AURORA="$(cd "$HERE/.." && pwd)"
ROOT="$(cd "$AURORA/../.." && pwd)"
GEM5_SRC="${GEM5_SRC:-$ROOT/thirdparty/gem5}"
JOBS="${JOBS:-$(nproc)}"
SCONS="${SCONS:-scons}"

if [[ ! -f "$GEM5_SRC/SConstruct" ]]; then
    echo "error: $GEM5_SRC does not look like a gem5 checkout" >&2
    echo "       run: git submodule update --init --depth 1 thirdparty/gem5" >&2
    exit 1
fi
if [[ ! -f "$AURORA/src/SConscript" ]]; then
    echo "error: Aurora EXTRAS overlay missing at $AURORA/src" >&2
    exit 1
fi

if ! command -v "$SCONS" >/dev/null 2>&1; then
    if [[ -x "$ROOT/.tools/venv/bin/scons" ]]; then
        SCONS="$ROOT/.tools/venv/bin/scons"
    else
        echo "error: scons not found; install scons or activate the build venv" >&2
        exit 1
    fi
fi

cd "$GEM5_SRC"
echo "== building build/RISCV/gem5.opt with EXTRAS=$AURORA/src =="
"$SCONS" build/RISCV/gem5.opt -j"$JOBS" EXTRAS="$AURORA/src" "$@"
echo "== built $GEM5_SRC/build/RISCV/gem5.opt =="
