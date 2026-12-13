#!/usr/bin/env bash
# Build and run the G3.5 v2 L1D unit testbench (2-way, sectors, LRU, MSHRs,
# hit-under-miss, write-through, 512-bit line ABI, atomics, flush).
#
#   tests/l1/run.sh              # elaborate if needed, then build and run
#   SKIP_RTL=1 tests/l1/run.sh   # reuse hw/build/rtl-l1/L1D.sv
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$ROOT/scripts/env.sh"
cd "$ROOT"

ulimit -v "${AURORA_VMEM_KB:-28000000}" 2>/dev/null || true
RTL_REL="build/rtl-l1"
OBJ_DIR="$ROOT/build/l1_obj_dir"
RTL="$ROOT/hw/$RTL_REL/L1D.sv"
if [[ "${SKIP_RTL:-0}" != "1" || ! -f "$RTL" ]]; then
  "$ROOT/scripts/sbt.sh" hw "runMain aurora.L1Gen $RTL_REL"
fi

mkdir -p "$OBJ_DIR"
verilator --cc --exe --build -O1 -j "${JOBS:-2}" \
  --top-module L1D \
  -Mdir "$OBJ_DIR" \
  -o l1_tb \
  -Wno-fatal -Wno-WIDTH -Wno-UNOPTFLAT -Wno-CASEINCOMPLETE \
  -Wno-UNUSEDSIGNAL -Wno-LATCH -Wno-MULTIDRIVEN -Wno-INFINITELOOP \
  "$RTL" "$ROOT/tests/l1/l1_tb.cpp"

"$OBJ_DIR/l1_tb" "$@"
