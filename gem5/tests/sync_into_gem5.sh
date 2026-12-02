#!/usr/bin/env bash
# Development-only shortcut: copy the Aurora SimObject into an existing gem5
# source checkout so that an already-configured build only compiles the new
# device instead of re-running the whole EXTRAS configuration.
#
# The canonical, from-scratch build is the EXTRAS command in gem5/README.md.
# This helper exists because a base gem5 build (without EXTRAS) can be minutes
# away from completion; after this sync, re-running plain scons picks up the
# new files via the normal source-tree walk.
#
# Usage:
#   gem5/tests/sync_into_gem5.sh [gem5-src-dir]
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
GEM5_SRC="${1:-${GEM5_SRC:-$ROOT/.tools/gem5}}"
DEST="$GEM5_SRC/src/dev/aurora"

if [[ ! -d "$GEM5_SRC/src" ]]; then
    echo "error: $GEM5_SRC does not look like a gem5 checkout" >&2
    exit 1
fi

mkdir -p "$DEST"
cp "$ROOT/gem5/src/dev/aurora/AuroraGPU.py" "$DEST/"
cp "$ROOT/gem5/src/dev/aurora/aurora_gpu.hh" "$DEST/"
cp "$ROOT/gem5/src/dev/aurora/aurora_gpu.cc" "$DEST/"
cp "$ROOT/gem5/src/dev/aurora/aurora_isa.hh" "$DEST/"
cp "$ROOT/gem5/src/dev/aurora/aurora_isa.cc" "$DEST/"
cat > "$DEST/SConscript" <<'EOF'
# Synced by Aurora's gem5/tests/sync_into_gem5.sh.
Import('*')
SimObject('AuroraGPU.py', sim_objects=['AuroraGPU'])
Source('aurora_gpu.cc')
Source('aurora_isa.cc')
DebugFlag('AuroraGPU', desc='Aurora GPU device transactions and launches')
EOF

echo "synced AuroraGPU sources into $DEST"
echo "now re-run: (cd $GEM5_SRC && scons build/RISCV/gem5.opt -j\$(nproc))"
