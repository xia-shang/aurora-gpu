#!/usr/bin/env bash
# Build and run the G4.2g standalone bounded memory-controller unit bench.
#
#   tests/memctl/run.sh              # elaborate if needed, then build and run
#   SKIP_RTL=1 tests/memctl/run.sh   # reuse hw/build/rtl-memctl/MemController.sv
#   tests/memctl/run.sh --seed 123   # different seeded random differential seed
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$ROOT/scripts/env.sh"
cd "$ROOT"

ulimit -v "${AURORA_VMEM_KB:-28000000}" 2>/dev/null || true
RTL_REL="${AURORA_MEMCTL_RTL_REL:-build/rtl-memctl}"
OBJ_DIR="${AURORA_MEMCTL_OBJ_DIR:-$ROOT/build/memctl_obj_dir}"
RTL="$ROOT/hw/$RTL_REL/MemController.sv"
if [[ "${SKIP_RTL:-0}" != "1" || ! -f "$RTL" ]]; then
  "$ROOT/scripts/sbt.sh" hw "runMain aurora.MemControllerGen $RTL_REL"
fi

mkdir -p "$OBJ_DIR"
verilator --cc --exe --build -O1 -j "${JOBS:-2}" \
  --top-module MemController \
  -Mdir "$OBJ_DIR" \
  -o memctl_tb \
  -Wno-fatal -Wno-WIDTH -Wno-UNOPTFLAT -Wno-CASEINCOMPLETE \
  -Wno-UNUSEDSIGNAL -Wno-LATCH -Wno-MULTIDRIVEN -Wno-INFINITELOOP \
  "$RTL" "$ROOT/tests/memctl/memctl_tb.cpp"

"$OBJ_DIR/memctl_tb" "$@"
