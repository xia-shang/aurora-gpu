#!/usr/bin/env bash
# Build and run the G4.2g.2 standalone 128 B L2 line/write-back bench
# (L2Gen with AURORA_L2_LINE=128 AURORA_L2_SIDEBAND=1, 16 KiB, 4-way,
# 128 B lines / two 64 B beats / four 32 B sectors).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$ROOT/scripts/env.sh"
cd "$ROOT"
ulimit -v "${AURORA_VMEM_KB:-28000000}" 2>/dev/null || true
RTL_REL="${AURORA_L2_128_RTL_REL:-build/rtl-l2-128}"
OBJ_DIR="${AURORA_L2_128_OBJ_DIR:-$ROOT/build/l2_128_obj_dir}"
RTL="$ROOT/hw/$RTL_REL/L2.sv"
if [[ "${SKIP_RTL:-0}" != "1" || ! -f "$RTL" ]]; then
  AURORA_L2_LINE=128 AURORA_L2_SIDEBAND=1 \
    "$ROOT/scripts/sbt.sh" hw "runMain aurora.L2Gen $RTL_REL"
fi
mkdir -p "$OBJ_DIR"
verilator --cc --exe --build -O1 -j "${JOBS:-2}" \
  --top-module L2 \
  -Mdir "$OBJ_DIR" \
  -o l2_128_tb \
  -Wno-fatal -Wno-WIDTH -Wno-UNOPTFLAT -Wno-CASEINCOMPLETE \
  -Wno-UNUSEDSIGNAL -Wno-LATCH -Wno-MULTIDRIVEN -Wno-INFINITELOOP \
  "$RTL" "$ROOT/hw/rtl/l2_state_array.sv" "$ROOT/tests/l2/l2_128_tb.cpp"
"$OBJ_DIR/l2_128_tb" "$@"
