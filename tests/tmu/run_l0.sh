#!/usr/bin/env bash
# Build and run only the G6.6q.3 shared-L0 texture-cache directed/randomized
# bench (four tagged requester ports over a tagged downstream L1T-style port).
# Reuses the TmuGen output directory.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$ROOT/scripts/env.sh"
cd "$ROOT"

ulimit -v "${AURORA_VMEM_KB:-28000000}" 2>/dev/null || true
exec 9>"/tmp/opencode/aurora-build.lock"
flock 9
RTL="$ROOT/hw/build/rtl-tmu"
if [[ "${SKIP_RTL:-0}" != "1" || ! -f "$RTL/SharedL0TextureCache.sv" ]]; then
  "$ROOT/scripts/sbt.sh" hw "runMain aurora.TmuGen build/rtl-tmu"
fi

COMMON=(-Wno-fatal -Wno-WIDTH -Wno-UNOPTFLAT -Wno-CASEINCOMPLETE
        -Wno-UNUSEDSIGNAL -Wno-LATCH -Wno-MULTIDRIVEN -Wno-INFINITELOOP)
JOBS="${JOBS:-2}"
mkdir -p "$ROOT/build/shared_l0t_obj_dir"
verilator --cc --exe --build -O1 -j "$JOBS" \
  --top-module SharedL0TextureCache \
  -Mdir "$ROOT/build/shared_l0t_obj_dir" -o l0_cache_tb "${COMMON[@]}" \
  "$RTL/SharedL0TextureCache.sv" "$ROOT/tests/tmu/l0_cache_tb.cpp"
"$ROOT/build/shared_l0t_obj_dir/l0_cache_tb" "$@"
