#!/usr/bin/env bash
# Build and run the G3.5 v2 L1I unit testbench (32 KiB, 2-way, exact LRU,
# MSHR merge/full, hit-under-miss, flush poisoning, 512-bit line ABI).
#
#   tests/l1i/run.sh              # elaborate if needed, then build and run
#   SKIP_RTL=1 tests/l1i/run.sh   # reuse hw/build/rtl-l1i/L1I.sv
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$ROOT/scripts/env.sh"
cd "$ROOT"

ulimit -v "${AURORA_VMEM_KB:-28000000}" 2>/dev/null || true
RTL_REL="build/rtl-l1i"
OBJ_DIR="$ROOT/build/l1i_obj_dir"
RTL="$ROOT/hw/$RTL_REL/L1I.sv"
if [[ "${SKIP_RTL:-0}" != "1" || ! -f "$RTL" ]]; then
  "$ROOT/scripts/sbt.sh" hw "runMain aurora.L1IGen $RTL_REL"
fi

mkdir -p "$OBJ_DIR"
verilator --cc --exe --build -O1 -j "${JOBS:-2}" \
  --top-module L1I \
  -Mdir "$OBJ_DIR" \
  -o l1i_tb \
  -Wno-fatal -Wno-WIDTH -Wno-UNOPTFLAT -Wno-CASEINCOMPLETE \
  -Wno-UNUSEDSIGNAL -Wno-LATCH -Wno-MULTIDRIVEN -Wno-INFINITELOOP \
  "$RTL" "$ROOT/tests/l1i/l1i_tb.cpp"

"$OBJ_DIR/l1i_tb" "$@"
