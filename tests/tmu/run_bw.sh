#!/usr/bin/env bash
# Batch 14 X5: build/run the deterministic TextureCache bandwidth/efficiency bench.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$ROOT/scripts/env.sh"
cd "$ROOT"
ulimit -v "${AURORA_VMEM_KB:-28000000}" 2>/dev/null || true
RTL="$ROOT/hw/build/rtl-tmu"
if [[ "${SKIP_RTL:-0}" != "1" || ! -f "$RTL/TextureCache.sv" ]]; then
  "$ROOT/scripts/sbt.sh" hw "runMain aurora.TmuGen build/rtl-tmu"
fi
COMMON=(-Wno-fatal -Wno-WIDTH -Wno-UNOPTFLAT -Wno-CASEINCOMPLETE
        -Wno-UNUSEDSIGNAL -Wno-LATCH -Wno-MULTIDRIVEN -Wno-INFINITELOOP)
JOBS="${JOBS:-2}"
mkdir -p "$ROOT/build/tmu_bw_obj_dir"
verilator --cc --exe --build -O1 -j "$JOBS" \
  --top-module TextureCache \
  -Mdir "$ROOT/build/tmu_bw_obj_dir" -o bandwidth_tb "${COMMON[@]}" \
  "$RTL/TextureCache.sv" "$ROOT/tests/tmu/bandwidth_tb.cpp"
"$ROOT/build/tmu_bw_obj_dir/bandwidth_tb" "$@"
