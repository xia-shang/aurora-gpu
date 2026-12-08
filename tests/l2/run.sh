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
RTL="$ROOT/hw/build/rtl-l2/L2.sv"
if [[ "${SKIP_RTL:-0}" != "1" || ! -f "$RTL" ]]; then
  "$ROOT/scripts/sbt.sh" hw "runMain aurora.L2Gen build/rtl-l2"
fi

mkdir -p "$ROOT/build/l2_obj_dir"
verilator --cc --exe --build -O1 -j "${JOBS:-2}" \
  --top-module L2 \
  -Mdir "$ROOT/build/l2_obj_dir" \
  -o l2_tb \
  -Wno-fatal -Wno-WIDTH -Wno-UNOPTFLAT -Wno-CASEINCOMPLETE \
  -Wno-UNUSEDSIGNAL -Wno-LATCH -Wno-MULTIDRIVEN -Wno-INFINITELOOP \
  "$RTL" "$ROOT/hw/rtl/l2_state_array.sv" "$ROOT/tests/l2/l2_tb.cpp"

"$ROOT/build/l2_obj_dir/l2_tb" "$@"
