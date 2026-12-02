#!/usr/bin/env bash
# Build the gem5 RISCV binary with the Aurora EXTRAS source tree.
#
#   gem5/tests/build_gem5.sh
#
# Prerequisites: git, C++20 compiler (GCC 11..16 / Clang 14..22), scons,
# Python >= 3.10 with development headers, m4, zlib development files.
# The script is deliberately explicit rather than magic: it only clones the
# pinned gem5 tag if it is missing and then invokes scons with this tree as
# EXTRAS.  See gem5/README.md for the rootless setup used in this workspace.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
GEM5_SRC="${GEM5_SRC:-$ROOT/.tools/gem5}"
GEM5_TAG="${GEM5_TAG:-v26.0.0.0}"
JOBS="${JOBS:-$(nproc)}"
SCONS="${SCONS:-scons}"

if [[ ! -d "$GEM5_SRC/.git" ]]; then
    echo "== cloning gem5 $GEM5_TAG into $GEM5_SRC =="
    mkdir -p "$(dirname "$GEM5_SRC")"
    git clone --depth 1 --branch "$GEM5_TAG" \
        https://github.com/gem5/gem5.git "$GEM5_SRC"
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
echo "== building build/RISCV/gem5.opt with EXTRAS=$ROOT/gem5/src =="
"$SCONS" build/RISCV/gem5.opt -j"$JOBS" EXTRAS="$ROOT/gem5/src"
echo "== built $GEM5_SRC/build/RISCV/gem5.opt =="
