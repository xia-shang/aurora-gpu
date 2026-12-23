#!/usr/bin/env bash
# Build and run the S5.4 write-back L1D standalone bench for 64 B and 128 B
# line variants. Uses the shared build lock for elaboration/compile.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$ROOT/scripts/env.sh"
cd "$ROOT"
ulimit -v "${AURORA_VMEM_KB:-28000000}" 2>/dev/null || true
exec 9>"/tmp/opencode/aurora-build.lock"
flock 9
WHICH="${1:-all}"
build_variant() {
  local line="$1"
  local rtl_rel="build/rtl-l1-wb${line}"
  local obj="$ROOT/build/l1_wb${line}_obj_dir"
  local rtl="$ROOT/hw/$rtl_rel/L1D.sv"
  if [[ "${SKIP_RTL:-0}" != "1" || ! -f "$rtl" ]]; then
    AURORA_L1_LINE=$line AURORA_L1_WB=1 scripts/sbt.sh hw "runMain aurora.L1Gen $rtl_rel"
  fi
  mkdir -p "$obj"
  verilator --cc --exe --build -O1 -j "${JOBS:-2}" \
    --top-module L1D -Mdir "$obj" -o "l1_wb${line}_tb" \
    -Wno-fatal -Wno-WIDTH -Wno-UNOPTFLAT -Wno-CASEINCOMPLETE \
    -Wno-UNUSEDSIGNAL -Wno-LATCH -Wno-MULTIDRIVEN -Wno-INFINITELOOP \
    -CFLAGS "-DL1_WB_128=$([[ "$line" == 128 ]] && echo 1 || echo 0)" \
    "$rtl" "$ROOT/tests/l1/l1_wb_tb.cpp"
  "$obj/l1_wb${line}_tb"
}
case "$WHICH" in
  64) build_variant 64 ;;
  128) build_variant 128 ;;
  all) build_variant 64; build_variant 128 ;;
  *) echo "usage: $0 [64|128|all]" >&2; exit 2 ;;
esac
