#!/usr/bin/env bash
# Aurora gem5 calibrated-timing held-out validation.
#
# Runs the held-out kernels (holdout_* in sw/aurora_asm/golden.py; never used
# to fit g8timing-v1 or g8timing-v2) through:
#
#   1. the reference emulator, via the architecture-gate golden source;
#   2. the native gem5 model with --gpu-timing calibrated, for modeled cycles;
#   3. the RTL Verilator simulator with --perf, for the measured
#      sm__cycles_active counter (never the host-visible cycles= line).
#
# The per-kernel errors are graded PASS/WARN/FAIL by holdout_report.py; the
# default bands are +/-10% (regression band) and +/-15% (V3 exit target).
# A kernel above the V3 target is a model defect and is reported as FAIL.
#
# Model selection (--model):
#   v1  g8timing-v1 parameters from timing_baseline.json.  The default RTL
#       reference is the prebuilt snapshot binary used to record the v1 fit
#       table; pass --baseline to replay the recorded numbers instead.
#   v2  g8timing-v2 parameters from timing_baseline_v2.json.  The default is a
#       live measurement on the current RTL build (build/obj_dir/aurora_sim);
#       pass --baseline to replay a recorded v2 table.
#   v3  g8timing-v3 parameters from timing_baseline_v3.json.  The default
#       replays holdout_baseline_v3.json; pass --live to measure the current
#       RTL build.
#
# Missing binaries:
#   * gem5 / RISC-V toolchain absent -> SKIP (STRICT=1 turns it into FAIL);
#   * RTL simulator absent          -> SKIP unless --baseline is given.
#
# Usage:
#   thirdparty/aurora-gem5/tests/run_gem5_holdout.sh [options]
#
# Options:
#   --model v1|v2|v3    timing model (default v1)
#   --live              v3: measure the RTL simulator
#   --strict            turn SKIP into a failure
#   --pass N            PASS band in percent (default 10)
#   --warn N            WARN/FAIL boundary in percent (default 15)
#   --sim PATH          RTL simulator (default build/obj_dir/aurora_sim)
#   --baseline FILE     use a recorded RTL JSON instead of running the sim
#   --timing-json FILE  gem5 calibrated parameters (default: the model's
#                       timing_baseline*.json)
#   --no-json           do not write report.json
#
# Environment:
#   GEM5_OPT, RISCV, OUTDIR, AURORA_SIM, STRICT
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=./common.sh
source "$HERE/common.sh"

MODEL=v1
PASS_BOUND=10.0
WARN_BOUND=15.0
BASELINE=""
TIMING_JSON=""
LIVE_FLAG=0
WRITE_JSON=1
while [[ $# -gt 0 ]]; do
    case "$1" in
        --model) MODEL="$2"; shift ;;
        --model=*) MODEL="${1#*=}" ;;
        --strict|-s) STRICT=1 ;;
        --live) LIVE_FLAG=1 ;;
        --pass) PASS_BOUND="$2"; shift ;;
        --pass=*) PASS_BOUND="${1#*=}" ;;
        --warn) WARN_BOUND="$2"; shift ;;
        --warn=*) WARN_BOUND="${1#*=}" ;;
        --sim) AURORA_SIM="$2"; shift ;;
        --sim=*) AURORA_SIM="${1#*=}" ;;
        --baseline) BASELINE="$2"; shift ;;
        --baseline=*) BASELINE="${1#*=}" ;;
        --timing-json) TIMING_JSON="$2"; shift ;;
        --timing-json=*) TIMING_JSON="${1#*=}" ;;
        --no-json) WRITE_JSON=0 ;;
        *) echo "error: unknown argument $1" >&2; exit 2 ;;
    esac
    shift
done

case "$MODEL" in
    v1)
        TIMING_JSON="${TIMING_JSON:-$AURORA/tests/timing_baseline.json}"
        WARPS=4
        GPU_TIMING=calibrated
        ;;
    v2)
        TIMING_JSON="${TIMING_JSON:-$AURORA/tests/timing_baseline_v2.json}"
        WARPS=2
        GPU_TIMING=calibrated
        ;;
    v3)
        TIMING_JSON="${TIMING_JSON:-$AURORA/tests/timing_baseline_v3.json}"
        WARPS=2
        GPU_TIMING=queued
        if [[ $LIVE_FLAG != 1 && -z "$BASELINE" ]]; then
            # The recorded V3 held-out table is the default reference; pass
            # --live (or --baseline '') to measure the current RTL build.
            BASELINE="$AURORA/tests/holdout_baseline_v3.json"
        fi
        ;;
    *) echo "error: --model must be v1, v2 or v3 (got '$MODEL')" >&2; exit 2 ;;
esac
if [[ ! -f "$TIMING_JSON" ]]; then
    echo "error: model parameters not found: $TIMING_JSON" >&2
    exit 2
fi

require_gem5
require_toolchain
if [[ -n "$BASELINE" ]]; then
    if [[ ! -f "$BASELINE" ]]; then
        echo "error: baseline JSON not found: $BASELINE" >&2
        exit 2
    fi
else
    require_sim
fi

mkdir -p "$OUTDIR"
echo "== building gem5 held-out timing firmware (model $MODEL) =="
make -C "$AURORA/firmware" holdout RISCV="$RISCV"

HOLDOUT_DIR="$ROOT/build/gem5/holdout"
OUT="$OUTDIR/holdout-run"
rm -rf "$OUT"
mkdir -p "$OUT"

echo "== running gem5: calibrated timing ($MODEL) on the held-out set =="
set +e
timeout 1800 "$GEM5_OPT" --outdir="$OUT" \
    "$AURORA/configs/aurora_fs.py" \
    --firmware "$ROOT/build/gem5/holdout_firmware.elf" \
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
    echo "FAIL: held-out firmware did not complete every kernel" >&2
    grep -E "TIMING (FAIL|TIMEOUT)" "$OUT/run.log" >&2 || true
    exit 1
fi

if [[ -n "$BASELINE" ]]; then
    RTL_JSON="$BASELINE"
    echo "== RTL reference: recorded baseline $BASELINE =="
else
    echo "== measuring RTL sm__cycles_active with $AURORA_SIM =="
    python3 "$AURORA/tests/measure_rtl.py" \
        --vectors "$HOLDOUT_DIR/vectors.json" \
        --images "$HOLDOUT_DIR/images" \
        --gold "$HOLDOUT_DIR/gold" \
        --sim "$AURORA_SIM" \
        --outdir "$OUT/rtl" \
        --out "$OUT/rtl.json"
    RTL_JSON="$OUT/rtl.json"
fi

echo "== held-out validation table =="
report_args=("$OUT/run.log" --rtl "$RTL_JSON" --pass "$PASS_BOUND" \
             --warn "$WARN_BOUND")
if [[ $WRITE_JSON == 1 ]]; then
    report_args+=(--json-out "$OUT/report.json")
fi
set +e
python3 "$AURORA/tests/holdout_report.py" "${report_args[@]}"
report_rc=$?
set -e

echo "== gem5 device timing stats =="
grep -E "auroraGPU\.(launches|workgroups|warpInstructions|modeledCycles|memoryStallCycles|gem5MissCycles|globalLineOps|sharedLineOps|l1Hits|l1Misses|l2Hits|l2Misses|dramRequests|l1MshrStallCycles|l2MshrStallCycles|queueStallCycles|scoreboardStallCycles|dramBusyCycles)" \
    "$OUT/stats.txt" || true

echo "      log: $OUT/run.log  stats: $OUT/stats.txt  report: ${RTL_JSON}"
exit $report_rc
