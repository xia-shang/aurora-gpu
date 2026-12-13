#!/usr/bin/env bash
# Build and run the G4.2 L2 unit testbench (MSHRs, hit-under-miss, merging,
# associativity, writeback/flush/invalidate).
#
#   tests/l2/run.sh              # elaborate if needed, then build and run
#   SKIP_RTL=1 tests/l2/run.sh   # reuse hw/build/rtl-l2/L2.sv
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$ROOT/scripts/env.sh"
cd "$ROOT"

ulimit -v "${AURORA_VMEM_KB:-28000000}" 2>/dev/null || true
SLICES="${AURORA_L2_SLICES:-1}"
if [[ "$SLICES" == "1" ]]; then
  RTL_REL="build/rtl-l2"
  OBJ_DIR="$ROOT/build/l2_obj_dir"
else
  RTL_REL="build/rtl-l2-s$SLICES"
  OBJ_DIR="$ROOT/build/l2_obj_dir_s$SLICES"
fi
RTL="$ROOT/hw/$RTL_REL/L2.sv"
if [[ "${SKIP_RTL:-0}" != "1" || ! -f "$RTL" ]]; then
  AURORA_L2_SLICES="$SLICES" \
    "$ROOT/scripts/sbt.sh" hw "runMain aurora.L2Gen $RTL_REL"
fi

mkdir -p "$OBJ_DIR"
verilator --cc --exe --build -O1 -j "${JOBS:-2}" \
  --top-module L2 \
  -Mdir "$OBJ_DIR" \
  -o l2_tb \
  -Wno-fatal -Wno-WIDTH -Wno-UNOPTFLAT -Wno-CASEINCOMPLETE \
  -Wno-UNUSEDSIGNAL -Wno-LATCH -Wno-MULTIDRIVEN -Wno-INFINITELOOP \
  "$RTL" "$ROOT/hw/rtl/l2_state_array.sv" "$ROOT/tests/l2/l2_tb.cpp"

"$OBJ_DIR/l2_tb" "$@"
