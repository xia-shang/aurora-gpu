#!/usr/bin/env bash
# Aurora gem5 calibrated-timing regression.
#
# Runs the timing-calibration firmware (vecadd, saxpy, shared_reduce,
# atomic_sum and the four MMA/cooperative-matrix kernels) through the native
# gem5 model in `--gpu-timing calibrated` mode and compares the modeled kernel
# cycles with the measured RTL kernel-active counters.
#
# Model selection (--model):
#   v1  g8timing-v1: the coefficients recorded in timing_baseline.json, fit
#       to the prebuilt fit-set RTL snapshot.  This is the historical
#       snapshot regression bound.
#   v2  g8timing-v2: the coefficients recorded in timing_baseline_v2.json,
#       refit on the current RTL build (1 CU x 2 warps) and including the
#       instruction-fetch/icache and control-flow terms.  The default is a
#       live measurement on the current RTL build; pass --baseline to replay a
#       recorded table instead.
#   v3  g8timing-v3: the queued L1/L2/MSHR/queue/DRAM hierarchy (V3/P5).  The
#       default replays the recorded current-RTL fit table; pass --live to
#       measure a fresh RTL build.
#
# This is a regression bound on the measured set, not a generalization claim:
# the calibrated coefficients were fit on these kernels.  See docs/10-gem5.md
# §5.2/§5.4/§5.5 and docs/14-verification-plan.md (V3).  Held-out kernels are a
# separate check: thirdparty/aurora-gem5/tests/run_gem5_holdout.sh.
#
# Usage:
#   thirdparty/aurora-gem5/tests/run_gem5_timing.sh [--model v1|v2|v3] [options]
#
# Options:
#   --model v1|v2|v3    timing model (default v1)
#   --live              v3: measure the RTL simulator instead of replaying
#   --strict            turn SKIP into a failure
#   --bound N           regression bound in percent (default 10)
#   --sim PATH          RTL simulator for a live v2 measurement
#                       (default $ROOT/build/obj_dir/aurora_sim)
#   --mma-sim PATH      MMA-enabled RTL simulator for the four MMA fit kernels
#                       (default $ROOT/build/obj_dir_mma/aurora_sim_mma)
#   --baseline FILE     use a recorded RTL/baseline JSON instead of a live run
#   --timing-json FILE  gem5 calibrated parameters (default: the model's
#                       timing_baseline*.json)
#
# Environment:
#   GEM5_OPT   path to build/RISCV/gem5.opt
#   RISCV      directory containing riscv64-unknown-elf-gcc
#   OUTDIR     output directory (default build/gem5)
#   STRICT=1   turn SKIP into a failure
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=./common.sh
source "$HERE/common.sh"

MODEL=v1
BOUND=10.0
BASELINE=""
TIMING_JSON=""
LIVE_FLAG=0
AURORA_SIM_MMA="$ROOT/build/obj_dir_mma/aurora_sim_mma"
while [[ $# -gt 0 ]]; do
    case "$1" in
        --model) MODEL="$2"; shift ;;
        --model=*) MODEL="${1#*=}" ;;
        --strict|-s) STRICT=1 ;;
        --live) LIVE_FLAG=1 ;;
        --bound) BOUND="$2"; shift ;;
        --bound=*) BOUND="${1#*=}" ;;
        --sim) AURORA_SIM="$2"; shift ;;
        --sim=*) AURORA_SIM="${1#*=}" ;;
        --mma-sim) AURORA_SIM_MMA="$2"; shift ;;
        --mma-sim=*) AURORA_SIM_MMA="${1#*=}" ;;
        --baseline) BASELINE="$2"; shift ;;
        --baseline=*) BASELINE="${1#*=}" ;;
        --timing-json) TIMING_JSON="$2"; shift ;;
        --timing-json=*) TIMING_JSON="${1#*=}" ;;
        *) echo "error: unknown argument $1" >&2; exit 2 ;;
    esac
    shift
done

case "$MODEL" in
    v1)
        TIMING_JSON="${TIMING_JSON:-$AURORA/tests/timing_baseline.json}"
        BASELINE="${BASELINE:-$AURORA/tests/timing_baseline.json}"
        WARPS=4
        LIVE=0
        GPU_TIMING=calibrated
        ;;
    v2)
        TIMING_JSON="${TIMING_JSON:-$AURORA/tests/timing_baseline_v2.json}"
        WARPS=2
        GPU_TIMING=calibrated
        if [[ -n "$BASELINE" ]]; then
            LIVE=0
        else
            # A live v2 run measures the current RTL build.  The recorded
            # table stays available through --baseline.
            BASELINE="$AURORA/tests/timing_baseline_v2.json"
            LIVE=1
        fi
        ;;
    v3)
        TIMING_JSON="${TIMING_JSON:-$AURORA/tests/timing_baseline_v3.json}"
        WARPS=2
        GPU_TIMING=queued
        if [[ $LIVE_FLAG == 1 ]]; then
            BASELINE="${BASELINE:-$AURORA/tests/timing_baseline_v3.json}"
            LIVE=1
        else
            # The checked-in V3 table was calibrated against the recorded
            # current-RTL counters; replay it unless --live is requested.
            BASELINE="${BASELINE:-$AURORA/tests/timing_baseline_v3.json}"
            LIVE=0
        fi
        ;;
    *) echo "error: --model must be v1, v2 or v3 (got '$MODEL')" >&2; exit 2 ;;
esac
for file in "$TIMING_JSON" "$BASELINE"; do
    if [[ ! -f "$file" ]]; then
        echo "error: JSON not found: $file" >&2
        exit 2
    fi
done
# The firmware make rule records TIMING_BASELINE as a prerequisite and runs in
# the firmware directory, so both paths must be absolute.
abs_path() {
    echo "$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"
}
TIMING_JSON="$(abs_path "$TIMING_JSON")"
BASELINE="$(abs_path "$BASELINE")"

require_gem5
require_toolchain
TIMING_DIR="$ROOT/build/gem5/timing-set"
if [[ $LIVE == 1 ]]; then
    require_sim
    if [[ ! -x "$AURORA_SIM_MMA" ]]; then
        echo "SKIP: MMA RTL simulator not built at $AURORA_SIM_MMA" >&2
        echo "      (run AURORA_MMA_SIM=1 scripts/build_sim.sh; set --mma-sim)" >&2
        exit 0
    fi
fi

mkdir -p "$OUTDIR"
echo "== building gem5 timing firmware (model $MODEL) =="
if [[ $LIVE == 1 ]]; then
    # Force the generator so the images/gold windows match the baseline the
    # report is about to use.
    rm -f "$ROOT/build/gem5/timing_vectors.h"
fi
make -C "$AURORA/firmware" timing RISCV="$RISCV" \
     TIMING_BASELINE="$BASELINE"

OUT="$OUTDIR/timing"
rm -rf "$OUT"
mkdir -p "$OUT"

echo "== running gem5: calibrated timing ($MODEL, 1 CU) =="
set +e
timeout 1800 "$GEM5_OPT" --outdir="$OUT" \
    "$AURORA/configs/aurora_fs.py" \
    --firmware "$ROOT/build/gem5/timing_firmware.elf" \
    --cpu timing --caches \
    --gpu-cus 1 --gpu-warps "$WARPS" \
    --gpu-cycle 1ns \
    --gpu-timing "$GPU_TIMING" \
    --gpu-timing-json "$TIMING_JSON" \
    --stats \
    --max-ticks 20000000000 \
    2>&1 | tee "$OUT/run.log"
rc=${PIPESTATUS[0]}
set -e

if [[ $rc -ne 0 ]]; then
    echo "FAIL: gem5 exited $rc (see $OUT/run.log)" >&2
    exit 1
fi
if ! grep -q "TIMING PASS all" "$OUT/run.log"; then
    echo "FAIL: timing firmware did not complete every kernel" >&2
    grep -E "TIMING (FAIL|TIMEOUT)" "$OUT/run.log" >&2 || true
    exit 1
fi

RTL_ARGS=()
if [[ $LIVE == 1 ]]; then
    echo "== measuring RTL sm__cycles_active with $AURORA_SIM =="
    python3 "$AURORA/tests/measure_rtl.py" \
        --vectors "$TIMING_DIR/vectors.json" \
        --images "$TIMING_DIR/images" \
        --gold "$TIMING_DIR/gold" \
        --sim "$AURORA_SIM" \
        --mma-sim "$AURORA_SIM_MMA" \
        --outdir "$OUT/rtl" \
        --out "$OUT/rtl.json"
    RTL_ARGS=(--rtl "$OUT/rtl.json")
fi

echo "== calibration table =="
python3 "$AURORA/tests/timing_report.py" "$OUT/run.log" \
    --baseline "$BASELINE" --bound "$BOUND" "${RTL_ARGS[@]}"

echo "== gem5 device timing stats =="
grep -E "auroraGPU\.(launches|workgroups|warpInstructions|modeledCycles|memoryStallCycles|gem5MissCycles|globalLineOps|sharedLineOps|l1Hits|l1Misses|l2Hits|l2Misses|dramRequests|l1MshrStallCycles|l2MshrStallCycles|queueStallCycles|scoreboardStallCycles|dramBusyCycles)" \
    "$OUT/stats.txt" || true

echo "PASS: gem5 calibrated timing ($MODEL) within +/-${BOUND}% on the measured set"
echo "      held-out validation: thirdparty/aurora-gem5/tests/run_gem5_holdout.sh"
echo "      log: $OUT/run.log  stats: $OUT/stats.txt"
