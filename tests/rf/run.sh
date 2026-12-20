#!/usr/bin/env bash
# Build and run the G3.2/G3.1b standalone banked-RF/operand-collector bench.
#   tests/rf/run.sh              # elaborate (if needed), build and run
#   SKIP_RTL=1 tests/rf/run.sh   # reuse build/rtl-rf
#   AURORA_RF_BANKS=4 AURORA_OP_COLLECTOR_ENTRIES=1 tests/rf/run.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$ROOT/scripts/env.sh"
cd "$ROOT"

ulimit -v "${AURORA_VMEM_KB:-28000000}" 2>/dev/null || true
BANKS="${AURORA_RF_BANKS:-2}"
ENTRIES="${AURORA_OP_COLLECTOR_ENTRIES:-2}"
TAG="b${BANKS}e${ENTRIES}"
RTL_REL="${AURORA_RF_RTL_DIR:-build/rtl-rf-$TAG}"
OBJ_DIR="$ROOT/build/rf_obj_dir_$TAG"
RTL="$ROOT/hw/$RTL_REL/RfCollectorUnit.sv"
if [[ "${SKIP_RTL:-0}" != "1" || ! -f "$RTL" ]]; then
  AURORA_RF_BANKS="$BANKS" AURORA_OP_COLLECTOR_ENTRIES="$ENTRIES" \
    "$ROOT/scripts/sbt.sh" hw "runMain aurora.RfGen $RTL_REL"
fi

mkdir -p "$OBJ_DIR"
verilator --cc --exe --build -O1 -j "${JOBS:-2}" \
  --top-module RfCollectorUnit \
  -Mdir "$OBJ_DIR" \
  -o rf_tb \
  -Wno-fatal -Wno-WIDTH -Wno-UNOPTFLAT -Wno-CASEINCOMPLETE \
  -Wno-UNUSEDSIGNAL -Wno-LATCH -Wno-MULTIDRIVEN -Wno-INFINITELOOP \
  "$RTL" "$ROOT/tests/rf/rf_tb.cpp"

"$OBJ_DIR/rf_tb" "$@" --banks "$BANKS" --entries "$ENTRIES"
