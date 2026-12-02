#!/usr/bin/env bash
# Development-only shortcut: copy the Aurora SimObject into an *external*
# gem5 source checkout so that an already-configured build only compiles the
# new device instead of re-running the whole EXTRAS configuration.
#
# This is NOT needed for the submodule tree: the canonical build is the EXTRAS
# command in thirdparty/aurora-gem5/README.md and
# thirdparty/aurora-gem5/tests/build_gem5.sh.  This helper exists only for a
# separate gem5 checkout that was already built without EXTRAS; it refuses to
# modify the pinned gem5 submodule.
#
# Usage:
#   GEM5_SRC=/path/to/other/gem5 thirdparty/aurora-gem5/tests/sync_into_gem5.sh
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
AURORA="$(cd "$HERE/.." && pwd)"
ROOT="$(cd "$AURORA/../.." && pwd)"
SUBMODULE="$ROOT/thirdparty/gem5"
GEM5_SRC="${GEM5_SRC:-${1:-}}"

if [[ -z "$GEM5_SRC" ]]; then
    echo "error: set GEM5_SRC=/path/to/external/gem5 (or pass it as \$1)" >&2
    echo "       the pinned submodule is built with EXTRAS and never synced" >&2
    exit 1
fi
GEM5_SRC="$(cd "$GEM5_SRC" && pwd)"

if [[ "$GEM5_SRC" == "$SUBMODULE" ]]; then
    echo "error: refusing to modify the pinned gem5 submodule at $SUBMODULE" >&2
    echo "       build it with EXTRAS=$AURORA/src instead" >&2
    exit 1
fi
if [[ ! -d "$GEM5_SRC/src" ]]; then
    echo "error: $GEM5_SRC does not look like a gem5 checkout" >&2
    exit 1
fi

DEST="$GEM5_SRC/src/dev/aurora"
mkdir -p "$DEST"
cp "$AURORA/src/dev/aurora/AuroraGPU.py" "$DEST/"
cp "$AURORA/src/dev/aurora/aurora_gpu.hh" "$DEST/"
cp "$AURORA/src/dev/aurora/aurora_gpu.cc" "$DEST/"
cp "$AURORA/src/dev/aurora/aurora_isa.hh" "$DEST/"
cp "$AURORA/src/dev/aurora/aurora_isa.cc" "$DEST/"
cat > "$DEST/SConscript" <<'EOF'
# Synced by Aurora's thirdparty/aurora-gem5/tests/sync_into_gem5.sh.
Import('*')
SimObject('AuroraGPU.py', sim_objects=['AuroraGPU'])
Source('aurora_gpu.cc')
Source('aurora_isa.cc')
DebugFlag('AuroraGPU', desc='Aurora GPU device transactions and launches')
EOF

echo "synced AuroraGPU sources into $DEST"
echo "now re-run: (cd $GEM5_SRC && scons build/RISCV/gem5.opt -j\$(nproc))"
