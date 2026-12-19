#!/usr/bin/env bash
# Build and run the A5b/A5c bounded COPY/FILL directed Verilator bench.
#
#   tests/cp/run_copy.sh              # elaborate if needed, then build and run
#   SKIP_RTL=1 tests/cp/run_copy.sh   # reuse hw/build/rtl-cp/CommandProcessor.sv
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$ROOT/scripts/env.sh"
cd "$ROOT"

RTL="$ROOT/hw/build/rtl-cp/CommandProcessor.sv"
if [[ "${SKIP_RTL:-0}" != "1" || ! -f "$RTL" ]]; then
  "$ROOT/scripts/sbt.sh" hw "runMain aurora.CommandProcessorGen build/rtl-cp"
fi

mkdir -p "$ROOT/build"
verilator --cc --exe --build -O1 -j "${JOBS:-2}" \
  --top-module CommandProcessor \
  -Mdir "$ROOT/build/cp_copy_obj_dir" \
  -o cp_copy_tb \
  -Wno-fatal -Wno-WIDTH -Wno-UNOPTFLAT -Wno-CASEINCOMPLETE \
  -Wno-UNUSEDSIGNAL -Wno-LATCH -Wno-MULTIDRIVEN -Wno-INFINITELOOP \
  "$RTL" "$ROOT/tests/cp/cp_copy_tb.cpp"

"$ROOT/build/cp_copy_obj_dir/cp_copy_tb" "$@"
