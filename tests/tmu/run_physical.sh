#!/usr/bin/env bash
# Build and run the G6.9g/rptmux physical 4-TMU/SM sampler replication bench
# (four independent samplers/private caches and a round-robin memory arbiter).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$ROOT/scripts/env.sh"
cd "$ROOT"
ulimit -v "${AURORA_VMEM_KB:-28000000}" 2>/dev/null || true
RTL="$ROOT/hw/build/rtl-tmu"
if [[ "${SKIP_RTL:-0}" != "1" || ! -f "$RTL/TmuPhysicalUnit.sv" ]]; then
  "$ROOT/scripts/sbt.sh" hw "runMain aurora.TmuGen build/rtl-tmu"
fi
COMMON=(-Wno-fatal -Wno-WIDTH -Wno-UNOPTFLAT -Wno-CASEINCOMPLETE
        -Wno-UNUSEDSIGNAL -Wno-LATCH -Wno-MULTIDRIVEN -Wno-INFINITELOOP)
JOBS="${JOBS:-2}"
mkdir -p "$ROOT/build/tmu_phys_obj_dir"
verilator --cc --exe --build -O1 -j "$JOBS" \
  --top-module TmuPhysicalUnit \
  -Mdir "$ROOT/build/tmu_phys_obj_dir" -o physical_tb "${COMMON[@]}" \
  "$RTL/TextureUnit.sv" "$RTL/TextureCache.sv" "$RTL/TmuPhysicalUnit.sv" \
  "$ROOT/tests/tmu/physical_tb.cpp"
"$ROOT/build/tmu_phys_obj_dir/physical_tb" "$@"
