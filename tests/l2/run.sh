#!/usr/bin/env bash
# Build and run the G4.2 L2 unit testbench (MSHRs, hit-under-miss, merging,
# associativity, writeback/flush/invalidate).
#
#   tests/l2/run.sh              # elaborate if needed, then build and run
#   SKIP_RTL=1 tests/l2/run.sh   # reuse hw/build/rtl-l2/L2.sv
#   AURORA_L2_PIPE=1 AURORA_L2_SLICES=8 AURORA_L2_BANKED=1 AURORA_L2_QOS=1 \
#     tests/l2/run.sh --random   # pipelined banked/QoS + reference-model mix
#   tests/l2/run.sh --policy --scrub --scrub-random  # G4.2f policy/scrub suite
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$ROOT/scripts/env.sh"
cd "$ROOT"

ulimit -v "${AURORA_VMEM_KB:-28000000}" 2>/dev/null || true
SLICES="${AURORA_L2_SLICES:-1}"
PIPE="${AURORA_L2_PIPE:-0}"
PIPE_DEPTH="${AURORA_L2_PIPE_DEPTH:-4}"
BANKED="${AURORA_L2_BANKED:-0}"
QOS="${AURORA_L2_QOS:-0}"
case "$PIPE" in
  1|true|TRUE|yes|YES) PIPE=1; PIPE_TAG="-p${PIPE_DEPTH}" ;;
  *) PIPE=0; PIPE_TAG="" ;;
esac
case "$BANKED" in
  1|true|TRUE|yes|YES) BANKED=1; BANK_TAG="-b" ;;
  *) BANKED=0; BANK_TAG="" ;;
esac
case "$QOS" in
  1|true|TRUE|yes|YES) QOS=1; QOS_TAG="-q" ;;
  *) QOS=0; QOS_TAG="" ;;
esac
TAG="${PIPE_TAG}${BANK_TAG}${QOS_TAG}"
if [[ "$SLICES" == "1" ]]; then
  RTL_REL="build/rtl-l2${TAG}"
  OBJ_DIR="$ROOT/build/l2_obj_dir${TAG//-/_}"
else
  RTL_REL="build/rtl-l2-s$SLICES${TAG}"
  OBJ_DIR="$ROOT/build/l2_obj_dir_s$SLICES${TAG//-/_}"
fi
RTL="$ROOT/hw/$RTL_REL/L2.sv"
if [[ "${SKIP_RTL:-0}" != "1" || ! -f "$RTL" ]]; then
  AURORA_L2_SLICES="$SLICES" AURORA_L2_PIPE="$PIPE" \
    AURORA_L2_PIPE_DEPTH="$PIPE_DEPTH" AURORA_L2_BANKED="$BANKED" \
    AURORA_L2_QOS="$QOS" \
    "$ROOT/scripts/sbt.sh" hw "runMain aurora.L2Gen $RTL_REL"
fi

mkdir -p "$OBJ_DIR"
verilator --cc --exe --build -O1 -j "${JOBS:-2}" \
  --top-module L2 \
  -Mdir "$OBJ_DIR" \
  -o l2_tb \
  -Wno-fatal -Wno-WIDTH -Wno-UNOPTFLAT -Wno-CASEINCOMPLETE \
  -Wno-UNUSEDSIGNAL -Wno-LATCH -Wno-MULTIDRIVEN -Wno-INFINITELOOP \
  "$RTL" "$ROOT/hw/rtl/l2_state_array.sv" "$ROOT/tests/l2/l2_tb.cpp"

"$OBJ_DIR/l2_tb" "$@"
