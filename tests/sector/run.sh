#!/usr/bin/env bash
# Build and run the G3.5d sector-fill MSHR unit benches (L1D + L2).
#
#   tests/sector/run.sh l1             # L1D sector-fill bench
#   tests/sector/run.sh l2             # L2 sector-fill bench
#   SKIP_RTL=1 tests/sector/run.sh l1  # reuse generated RTL
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$ROOT/scripts/env.sh"
cd "$ROOT"
ulimit -v "${AURORA_VMEM_KB:-28000000}" 2>/dev/null || true
WHICH="${1:-all}"
BLD="${JOBS:-2}"
build_l1() {
  local rtl_rel="build/rtl-l1-sf"
  local obj="$ROOT/build/l1_sector_obj_dir"
  local rtl="$ROOT/hw/$rtl_rel/L1D.sv"
  if [[ "${SKIP_RTL:-0}" != "1" || ! -f "$rtl" ]]; then
    AURORA_SECTOR_FILL=1 "$ROOT/scripts/sbt.sh" hw \
      "runMain aurora.L1Gen $rtl_rel"
  fi
  mkdir -p "$obj"
  verilator --cc --exe --build -O1 -j "$BLD" \
    --top-module L1D -Mdir "$obj" -o l1_sector_tb \
    -Wno-fatal -Wno-WIDTH -Wno-UNOPTFLAT -Wno-CASEINCOMPLETE \
    -Wno-UNUSEDSIGNAL -Wno-LATCH -Wno-MULTIDRIVEN -Wno-INFINITELOOP \
    "$rtl" "$ROOT/tests/sector/l1_sector_tb.cpp"
  "$obj/l1_sector_tb"
}
build_l2() {
  local rtl_rel="build/rtl-l2-sf"
  local obj="$ROOT/build/l2_sector_obj_dir"
  local rtl="$ROOT/hw/$rtl_rel/L2.sv"
  if [[ "${SKIP_RTL:-0}" != "1" || ! -f "$rtl" ]]; then
    AURORA_SECTOR_FILL=1 "$ROOT/scripts/sbt.sh" hw \
      "runMain aurora.L2Gen $rtl_rel"
  fi
  mkdir -p "$obj"
  verilator --cc --exe --build -O1 -j "$BLD" \
    --top-module L2 -Mdir "$obj" -o l2_sector_tb \
    -Wno-fatal -Wno-WIDTH -Wno-UNOPTFLAT -Wno-CASEINCOMPLETE \
    -Wno-UNUSEDSIGNAL -Wno-LATCH -Wno-MULTIDRIVEN -Wno-INFINITELOOP \
    "$rtl" "$ROOT/hw/rtl/l2_state_array.sv" "$ROOT/tests/sector/l2_sector_tb.cpp"
  "$obj/l2_sector_tb"
}
case "$WHICH" in
  l1) build_l1 ;;
  l2) build_l2 ;;
  all) build_l1; build_l2 ;;
  *) echo "usage: $0 l1|l2|all" >&2; exit 2 ;;
esac
