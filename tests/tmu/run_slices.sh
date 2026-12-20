#!/usr/bin/env bash
# Build and run the G6.6s bounded multi-slice texture requester bench
# (four requester context slots sharing one sampler/cache).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$ROOT/scripts/env.sh"
cd "$ROOT"

ulimit -v "${AURORA_VMEM_KB:-28000000}" 2>/dev/null || true
RTL="$ROOT/hw/build/rtl-tmu"
if [[ "${SKIP_RTL:-0}" != "1" || ! -f "$RTL/TmuSliceUnit.sv" ]]; then
  "$ROOT/scripts/sbt.sh" hw "runMain aurora.TmuGen build/rtl-tmu"
fi

COMMON=(-Wno-fatal -Wno-WIDTH -Wno-UNOPTFLAT -Wno-CASEINCOMPLETE
        -Wno-UNUSEDSIGNAL -Wno-LATCH -Wno-MULTIDRIVEN -Wno-INFINITELOOP)
JOBS="${JOBS:-2}"
mkdir -p "$ROOT/build/tmu_slice_obj_dir"
verilator --cc --exe --build -O1 -j "$JOBS" \
  --top-module TmuSliceUnit \
  -Mdir "$ROOT/build/tmu_slice_obj_dir" -o slice_tb "${COMMON[@]}" \
  "$RTL/TmuSliceUnit.sv" "$ROOT/tests/tmu/slice_tb.cpp"
"$ROOT/build/tmu_slice_obj_dir/slice_tb" "$@"
