#!/usr/bin/env bash
# Aurora gem5 smoke test.
#
# Builds the bare-metal firmware, runs the native AuroraGPU SimObject on the
# gem5 RISC-V full-system platform, and requires the firmware's three checks
# (legacy vecadd, legacy SAXPY, command-ring dispatch) to pass.
#
# Usage:
#   gem5/tests/run_gem5.sh [--strict] [-- gpu config options are fixed here]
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

if [[ "${1:-}" == "--strict" || "${1:-}" == "-s" ]]; then
    STRICT=1
fi

require_gem5
require_toolchain

mkdir -p "$OUTDIR"
echo "== building gem5 smoke firmware =="
make -C "$ROOT/gem5/firmware" smoke RISCV="$RISCV"

OUT="$OUTDIR/smoke"
rm -rf "$OUT"
mkdir -p "$OUT"

echo "== running gem5: smoke =="
set +e
timeout 1800 "$GEM5_OPT" --outdir="$OUT" \
    "$ROOT/gem5/configs/aurora_fs.py" \
    --firmware "$ROOT/build/gem5/aurora_firmware.elf" \
    --cpu timing --caches \
    --gpu-cus 4 --gpu-warps 4 \
    --gpu-cycle 1ns \
    --stats \
    --max-ticks 20000000000 \
    2>&1 | tee "$OUT/run.log"
rc=${PIPESTATUS[0]}
set -e

if [[ $rc -ne 0 ]]; then
    echo "FAIL: gem5 exited $rc (see $OUT/run.log)" >&2
    exit 1
fi
if ! grep -q "GEM5 SMOKE PASS" "$OUT/run.log"; then
    echo "FAIL: firmware did not report GEM5 SMOKE PASS (see $OUT/run.log)" >&2
    exit 1
fi

echo "== gem5 stats =="
grep -E "simTicks|simInsts|simOps|system\.auroraGPU|system\.mem_ctrl|board\.memory" \
    "$OUT/stats.txt" | head -40 || true

echo "PASS: gem5 AuroraGPU smoke (log: $OUT/run.log, stats: $OUT/stats.txt)"
