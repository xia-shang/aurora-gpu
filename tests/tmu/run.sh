#!/usr/bin/env bash
# Build and run the G6.6b/c texture-unit and texture-cache unit testbenches.
#
#   tests/tmu/run.sh              # elaborate if needed, build and run both TBs
#   SKIP_RTL=1 tests/tmu/run.sh   # reuse hw/build/rtl-tmu/*.sv
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$ROOT/scripts/env.sh"
cd "$ROOT"

ulimit -v "${AURORA_VMEM_KB:-28000000}" 2>/dev/null || true
RTL="$ROOT/hw/build/rtl-tmu"
if [[ "${SKIP_RTL:-0}" != "1" || ! -f "$RTL/TextureUnit.sv" || ! -f "$RTL/TextureCache.sv" || ! -f "$RTL/SharedTextureCache.sv" ]]; then
  "$ROOT/scripts/sbt.sh" hw "runMain aurora.TmuGen build/rtl-tmu"
fi

COMMON=(-Wno-fatal -Wno-WIDTH -Wno-UNOPTFLAT -Wno-CASEINCOMPLETE
        -Wno-UNUSEDSIGNAL -Wno-LATCH -Wno-MULTIDRIVEN -Wno-INFINITELOOP)
JOBS="${JOBS:-2}"

mkdir -p "$ROOT/build/tmu_obj_dir" "$ROOT/build/tmu_cache_obj_dir" "$ROOT/build/shared_l1t_obj_dir"

verilator --cc --exe --build -O1 -j "$JOBS" \
  --top-module TextureUnit \
  -Mdir "$ROOT/build/tmu_obj_dir" -o tmu_tb "${COMMON[@]}" \
  "$RTL/TextureUnit.sv" "$ROOT/tests/tmu/tmu_tb.cpp"

verilator --cc --exe --build -O1 -j "$JOBS" \
  --top-module TextureCache \
  -Mdir "$ROOT/build/tmu_cache_obj_dir" -o cache_tb "${COMMON[@]}" \
  "$RTL/TextureCache.sv" "$ROOT/tests/tmu/cache_tb.cpp"

verilator --cc --exe --build -O1 -j "$JOBS" \
  --top-module SharedTextureCache \
  -Mdir "$ROOT/build/shared_l1t_obj_dir" -o shared_cache_tb "${COMMON[@]}" \
  "$RTL/SharedTextureCache.sv" "$ROOT/tests/tmu/shared_cache_tb.cpp"

"$ROOT/build/tmu_obj_dir/tmu_tb" "$@"
"$ROOT/build/tmu_cache_obj_dir/cache_tb" "$@"
"$ROOT/build/shared_l1t_obj_dir/shared_cache_tb" "$@"
