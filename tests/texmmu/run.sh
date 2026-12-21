#!/usr/bin/env bash
# Build and run the standalone G6.6q.4b opt-in TextureUnit MMU-address bench.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$ROOT/scripts/env.sh"
cd "$ROOT"

ulimit -v "${AURORA_VMEM_KB:-28000000}" 2>/dev/null || true
exec 9>"/tmp/opencode/aurora-build.lock"
flock 9
RTL="$ROOT/hw/build/rtl-texmmu-unit"
if [[ "${SKIP_RTL:-0}" != "1" || ! -f "$RTL/TextureUnit.sv" ]]; then
  "$ROOT/scripts/sbt.sh" hw "runMain aurora.TexMmuGen build/rtl-texmmu-unit"
fi
COMMON=(-Wno-fatal -Wno-WIDTH -Wno-UNOPTFLAT -Wno-CASEINCOMPLETE
        -Wno-UNUSEDSIGNAL -Wno-LATCH -Wno-MULTIDRIVEN -Wno-INFINITELOOP)
JOBS="${JOBS:-2}"
mkdir -p "$ROOT/build/texmmu_obj_dir"
verilator --cc --exe --build -O1 -j "$JOBS" \
  --top-module TextureUnit \
  -Mdir "$ROOT/build/texmmu_obj_dir" -o texmmu_tb "${COMMON[@]}" \
  "$RTL/TextureUnit.sv" "$ROOT/tests/texmmu/tb_texmmu.cpp"
"$ROOT/build/texmmu_obj_dir/texmmu_tb" "$@"
