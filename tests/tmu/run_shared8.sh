#!/usr/bin/env bash
# Build and run the G6.9g/rptmux 8-requester shared L1T cache scale-out bench
# (wide 2-CU / multi-requester profile; default 4-port bench unchanged).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$ROOT/scripts/env.sh"
cd "$ROOT"
ulimit -v "${AURORA_VMEM_KB:-28000000}" 2>/dev/null || true
RTL="$ROOT/hw/build/rtl-tmu"
if [[ "${SKIP_RTL:-0}" != "1" || ! -f "$RTL/SharedTextureCache8.sv" ]]; then
  "$ROOT/scripts/sbt.sh" hw "runMain aurora.TmuGen build/rtl-tmu"
fi
COMMON=(-Wno-fatal -Wno-WIDTH -Wno-UNOPTFLAT -Wno-CASEINCOMPLETE
        -Wno-UNUSEDSIGNAL -Wno-LATCH -Wno-MULTIDRIVEN -Wno-INFINITELOOP)
JOBS="${JOBS:-2}"
mkdir -p "$ROOT/build/shared_l1t8_obj_dir"
verilator --cc --exe --build -O1 -j "$JOBS" \
  --top-module SharedTextureCache8 \
  -Mdir "$ROOT/build/shared_l1t8_obj_dir" -o shared8_tb "${COMMON[@]}" \
  "$RTL/SharedTextureCache8.sv" "$ROOT/tests/tmu/shared_cache8_tb.cpp"
"$ROOT/build/shared_l1t8_obj_dir/shared8_tb" "$@"
# G6.9g/rptmux S3.5 8-requester L0 texture and L0 instruction wrappers.
mkdir -p "$ROOT/build/shared_l0t8_obj_dir" "$ROOT/build/shared_l0i8_obj_dir"
verilator --cc --exe --build -O1 -j "$JOBS" \
  --top-module SharedL0TextureCache8 \
  -Mdir "$ROOT/build/shared_l0t8_obj_dir" -o shared_l0t8_tb "${COMMON[@]}" \
  "$RTL/SharedL0TextureCache8.sv" "$ROOT/tests/tmu/shared_l0_8_tb.cpp"
"$ROOT/build/shared_l0t8_obj_dir/shared_l0t8_tb" "$@"
verilator --cc --exe --build -O1 -j "$JOBS" \
  --top-module SharedL0InstructionCache8 -CFLAGS "-DUSE_L0I" \
  -Mdir "$ROOT/build/shared_l0i8_obj_dir" -o shared_l0i8_tb "${COMMON[@]}" \
  "$RTL/SharedL0InstructionCache8.sv" "$ROOT/tests/tmu/shared_l0_8_tb.cpp"
"$ROOT/build/shared_l0i8_obj_dir/shared_l0i8_tb" "$@"
