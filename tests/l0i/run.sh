#!/usr/bin/env bash
# Build and run the G6.6q.4a shared-L0 instruction-line cache directed and
# randomized multi-port bench (four tagged requester ports over a tagged
# downstream L1I-style line-lookup port).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$ROOT/scripts/env.sh"
cd "$ROOT"

ulimit -v "${AURORA_VMEM_KB:-28000000}" 2>/dev/null || true
exec 9>"/tmp/opencode/aurora-build.lock"
flock 9
RTL="$ROOT/hw/build/rtl-l0i"
if [[ "${SKIP_RTL:-0}" != "1" || ! -f "$RTL/SharedL0InstructionCache.sv" ]]; then
  "$ROOT/scripts/sbt.sh" hw "runMain aurora.L0IGen build/rtl-l0i"
fi

COMMON=(-Wno-fatal -Wno-WIDTH -Wno-UNOPTFLAT -Wno-CASEINCOMPLETE
        -Wno-UNUSEDSIGNAL -Wno-LATCH -Wno-MULTIDRIVEN -Wno-INFINITELOOP)
JOBS="${JOBS:-2}"
mkdir -p "$ROOT/build/l0i_obj_dir"
verilator --cc --exe --build -O1 -j "$JOBS" \
  --top-module SharedL0InstructionCache \
  -Mdir "$ROOT/build/l0i_obj_dir" -o l0i_tb "${COMMON[@]}" \
  "$RTL/SharedL0InstructionCache.sv" "$ROOT/tests/l0i/l0i_tb.cpp"
"$ROOT/build/l0i_obj_dir/l0i_tb" "$@"
