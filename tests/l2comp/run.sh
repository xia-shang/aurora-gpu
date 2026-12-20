#!/usr/bin/env bash
# Build and run the G4.2g.2 standalone CompressedBacking directed bench.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$ROOT/scripts/env.sh"
cd "$ROOT"
ulimit -v "${AURORA_VMEM_KB:-28000000}" 2>/dev/null || true
RTL_REL="${AURORA_L2COMP_RTL_REL:-build/rtl-l2comp}"
OBJ_DIR="${AURORA_L2COMP_OBJ_DIR:-$ROOT/build/l2comp_obj_dir}"
RTL="$ROOT/hw/$RTL_REL/CompressedBacking.sv"
if [[ "${SKIP_RTL:-0}" != "1" || ! -f "$RTL" ]]; then
  "$ROOT/scripts/sbt.sh" hw "runMain aurora.CompressedBackingGen $RTL_REL"
fi
mkdir -p "$OBJ_DIR"
verilator --cc --exe --build -O1 -j "${JOBS:-2}" \
  --top-module CompressedBacking \
  -Mdir "$OBJ_DIR" \
  -o comp_tb \
  -Wno-fatal -Wno-WIDTH -Wno-UNOPTFLAT -Wno-CASEINCOMPLETE \
  -Wno-UNUSEDSIGNAL -Wno-LATCH -Wno-MULTIDRIVEN -Wno-INFINITELOOP \
  "$RTL" "$ROOT/tests/l2comp/comp_tb.cpp"
"$OBJ_DIR/comp_tb" "$@"
