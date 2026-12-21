#!/usr/bin/env bash
# Build and run the G4.2g.4 opt-in 128 B L1D line-mode standalone bench.
#
#   tests/l1/run_128.sh            # default 128 B line variant, then +sectorFill
#   tests/l1/run_128.sh base       # 128 B line only (AURORA_L1_LINE=128)
#   tests/l1/run_128.sh sf         # 128 B line + AURORA_SECTOR_FILL=1
#   SKIP_RTL=1 tests/l1/run_128.sh # reuse generated RTL
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$ROOT/scripts/env.sh"
cd "$ROOT"

ulimit -v "${AURORA_VMEM_KB:-28000000}" 2>/dev/null || true
WHICH="${1:-all}"
BLD="${JOBS:-2}"

build_variant() {
  local variant="$1"
  local rtl_rel obj rtl
  local vflags=()
  if [[ "$variant" == "sf" ]]; then
    rtl_rel="build/rtl-l1-128-sf"
    obj="$ROOT/build/l1_128_sf_obj_dir"
    rtl="$ROOT/hw/$rtl_rel/L1D.sv"
    vflags+=(-CFLAGS "-DL1_128_SECTORFILL=1")
    if [[ "${SKIP_RTL:-0}" != "1" || ! -f "$rtl" ]]; then
      AURORA_L1_LINE=128 AURORA_SECTOR_FILL=1 "$ROOT/scripts/sbt.sh" hw \
        "runMain aurora.L1Gen $rtl_rel"
    fi
  else
    rtl_rel="build/rtl-l1-128"
    obj="$ROOT/build/l1_128_obj_dir"
    rtl="$ROOT/hw/$rtl_rel/L1D.sv"
    if [[ "${SKIP_RTL:-0}" != "1" || ! -f "$rtl" ]]; then
      AURORA_L1_LINE=128 "$ROOT/scripts/sbt.sh" hw \
        "runMain aurora.L1Gen $rtl_rel"
    fi
  fi
  mkdir -p "$obj"
  verilator --cc --exe --build -O1 -j "$BLD" \
    --top-module L1D -Mdir "$obj" -o l1_128_tb \
    -Wno-fatal -Wno-WIDTH -Wno-UNOPTFLAT -Wno-CASEINCOMPLETE \
    -Wno-UNUSEDSIGNAL -Wno-LATCH -Wno-MULTIDRIVEN -Wno-INFINITELOOP \
    "${vflags[@]}" \
    "$rtl" "$ROOT/tests/l1/l1_128_tb.cpp"
  "$obj/l1_128_tb"
}

case "$WHICH" in
  base) build_variant base ;;
  sf) build_variant sf ;;
  all) build_variant base; build_variant sf ;;
  *) echo "usage: $0 [base|sf|all]" >&2; exit 2 ;;
esac
