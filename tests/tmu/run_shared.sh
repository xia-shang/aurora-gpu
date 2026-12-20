#!/usr/bin/env bash
# Build and run only the G6.6q shared-L1T texture-cache directed/randomized
# bench (four tagged requester ports).  Reuses the TmuGen output directory.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$ROOT/scripts/env.sh"
cd "$ROOT"

ulimit -v "${AURORA_VMEM_KB:-28000000}" 2>/dev/null || true
RTL="$ROOT/hw/build/rtl-tmu"
if [[ "${SKIP_RTL:-0}" != "1" || ! -f "$RTL/SharedTextureCache.sv" ]]; then
  "$ROOT/scripts/sbt.sh" hw "runMain aurora.TmuGen build/rtl-tmu"
fi

COMMON=(-Wno-fatal -Wno-WIDTH -Wno-UNOPTFLAT -Wno-CASEINCOMPLETE
        -Wno-UNUSEDSIGNAL -Wno-LATCH -Wno-MULTIDRIVEN -Wno-INFINITELOOP)
JOBS="${JOBS:-2}"
mkdir -p "$ROOT/build/shared_l1t_obj_dir"
verilator --cc --exe --build -O1 -j "$JOBS" \
  --top-module SharedTextureCache \
  -Mdir "$ROOT/build/shared_l1t_obj_dir" -o shared_cache_tb "${COMMON[@]}" \
  "$RTL/SharedTextureCache.sv" "$ROOT/tests/tmu/shared_cache_tb.cpp"
"$ROOT/build/shared_l1t_obj_dir/shared_cache_tb" "$@"
