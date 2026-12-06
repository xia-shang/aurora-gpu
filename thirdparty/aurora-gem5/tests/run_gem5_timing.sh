#!/usr/bin/env bash
# Aurora gem5 calibrated-timing regression.
#
# Runs the timing-calibration firmware (vecadd, saxpy, shared_reduce,
# atomic_sum and the four MMA/cooperative-matrix kernels) through the native
# gem5 model in `--gpu-timing calibrated` mode and compares the modeled kernel
# cycles with the measured RTL kernel-active counters in
# `timing_baseline.json`.
#
# This is a regression bound on the measured set, not a generalization claim:
# the calibrated coefficients were fit on these kernels.  See docs/10-gem5.md
# §5.2 and docs/14-verification-plan.md (V3).  Held-out kernels are a
# separate check: thirdparty/aurora-gem5/tests/run_gem5_holdout.sh.
#
# Usage:
#   thirdparty/aurora-gem5/tests/run_gem5_timing.sh [--strict] [--bound N]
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

BOUND=10.0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --strict|-s) STRICT=1 ;;
        --bound) BOUND="$2"; shift ;;
        --bound=*) BOUND="${1#*=}" ;;
        *) echo "error: unknown argument $1" >&2; exit 2 ;;
    esac
    shift
done

require_gem5
require_toolchain

mkdir -p "$OUTDIR"
echo "== building gem5 timing firmware =="
make -C "$AURORA/firmware" timing RISCV="$RISCV"

OUT="$OUTDIR/timing"
rm -rf "$OUT"
mkdir -p "$OUT"

echo "== running gem5: calibrated timing (1 CU) =="
set +e
timeout 1800 "$GEM5_OPT" --outdir="$OUT" \
    "$AURORA/configs/aurora_fs.py" \
    --firmware "$ROOT/build/gem5/timing_firmware.elf" \
    --cpu timing --caches \
    --gpu-cus 1 --gpu-warps 4 \
    --gpu-cycle 1ns \
    --gpu-timing calibrated \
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

echo "== calibration table =="
python3 "$AURORA/tests/timing_report.py" "$OUT/run.log" --bound "$BOUND"

echo "== gem5 device timing stats =="
grep -E "auroraGPU\.(launches|workgroups|warpInstructions|modeledCycles|memoryStallCycles|gem5MissCycles|globalLineOps|sharedLineOps)" \
    "$OUT/stats.txt" || true

echo "PASS: gem5 calibrated timing within +/-${BOUND}% on the measured set"
echo "      held-out validation: thirdparty/aurora-gem5/tests/run_gem5_holdout.sh"
echo "      log: $OUT/run.log  stats: $OUT/stats.txt"
