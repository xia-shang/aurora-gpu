#!/usr/bin/env bash
# Build and run the A3.4b/A3.4c standalone 64/128-GPR x 64-lane wave64
# RF/collector bench.
#   tests/rf/run_wave.sh
#   SKIP_RTL=1 tests/rf/run_wave.sh
#   AURORA_RF_BANKS=4 AURORA_OP_COLLECTOR_ENTRIES=1 tests/rf/run_wave.sh
#   AURORA_RF_GPRS=128 tests/rf/run_wave.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$ROOT/scripts/env.sh"
cd "$ROOT"

ulimit -v "${AURORA_VMEM_KB:-28000000}" 2>/dev/null || true
# Serialize the sbt elaboration + Verilator build with scripted simulator
# builds on this shared host.
exec 9>"/tmp/opencode/aurora-build.lock"
flock 9
COMMON=(-Wno-fatal -Wno-WIDTH -Wno-UNOPTFLAT -Wno-CASEINCOMPLETE
        -Wno-UNUSEDSIGNAL -Wno-LATCH -Wno-MULTIDRIVEN -Wno-INFINITELOOP)
JOBS="${JOBS:-2}"
run_cfg() {
  local gprs="$1" banks="$2" entries="$3"
  case "$gprs" in
    64|128) ;;
    *) echo "run_wave.sh: GPRS must be 64 or 128 (got $gprs)" >&2; exit 2 ;;
  esac
  local tag="g${gprs}b${banks}e${entries}"
  local rtl_rel="build/rtl-rf-wave-$tag"
  local obj_dir="$ROOT/build/rf_wave_obj_$tag"
  local rtl="$ROOT/hw/$rtl_rel/RfWaveCollectorUnit.sv"
  if [[ "${SKIP_RTL:-0}" != "1" || ! -f "$rtl" ]]; then
    AURORA_RF_BANKS="$banks" AURORA_OP_COLLECTOR_ENTRIES="$entries" \
      AURORA_RF_GPRS="$gprs" \
      "$ROOT/scripts/sbt.sh" hw "runMain aurora.RfWaveGen $rtl_rel"
  fi
  mkdir -p "$obj_dir"
  verilator --cc --exe --build -O1 -j "$JOBS" \
    --top-module RfWaveCollectorUnit \
    -Mdir "$obj_dir" -o rf_wave_tb "${COMMON[@]}" \
    -CFLAGS "-DWAVE_GPRS=$gprs" \
    "$rtl" "$ROOT/tests/rf/rf_wave_tb.cpp"
  "$obj_dir/rf_wave_tb" "$@" --banks "$banks" --entries "$entries"
}
if [[ -n "${AURORA_RF_BANKS:-}" || -n "${AURORA_OP_COLLECTOR_ENTRIES:-}" || -n "${AURORA_RF_GPRS:-}" ]]; then
  run_cfg "${AURORA_RF_GPRS:-64}" "${AURORA_RF_BANKS:-2}" "${AURORA_OP_COLLECTOR_ENTRIES:-2}"
else
  run_cfg 64 2 2
  run_cfg 64 4 1
  run_cfg 128 2 2
fi
