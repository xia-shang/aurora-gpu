#!/usr/bin/env bash
# Aurora architecture gate: run the native gem5 GPU model against the golden
# AISA workload/instruction suite produced by sw/aurora_asm/golden.py.
#
# This is the mandatory gate before RTL work for any AISA/architecture change:
#
#   change ISA -> add or update vectors in sw/aurora_asm/golden.py
#              -> thirdparty/aurora-gem5/tests/run_arch_gate.sh
#              -> only then RTL/Verilator validation
#
# Usage:
#   thirdparty/aurora-gem5/tests/run_arch_gate.sh [--strict]
#
# Environment:
#   GEM5_OPT   path to build/RISCV/gem5.opt
#   RISCV      directory containing riscv64-unknown-elf-gcc
#   OUTDIR     output directory (default build/gem5)
#   STRICT=1   turn SKIP into a failure (useful for release branches)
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
echo "== generating golden vectors (reference emulator) =="
PYTHONPATH="$ROOT/sw" python3 "$AURORA/tests/gen_gate_vectors.py" \
    --out "$OUTDIR/gate/gate_vectors.h"

echo "== building gem5 arch-gate firmware =="
make -C "$AURORA/firmware" gate RISCV="$RISCV"

OUT="$OUTDIR/gate-run"
rm -rf "$OUT"
mkdir -p "$OUT"

echo "== running gem5: architecture gate =="
set +e
timeout 1800 "$GEM5_OPT" --outdir="$OUT" \
    "$AURORA/configs/aurora_fs.py" \
    --firmware "$ROOT/build/gem5/gate_firmware.elf" \
    --cpu timing --caches \
    --gpu-cus 4 --gpu-warps 4 \
    --gpu-cycle 1ns \
    --stats \
    --max-ticks 20000000000 \
    2>&1 | tee "$OUT/run.log"
rc=${PIPESTATUS[0]}
set -e

if [[ $rc -ne 0 ]]; then
    echo "FAIL: gem5 arch gate exited $rc (see $OUT/run.log)" >&2
    exit 1
fi
if ! grep -q "GATE PASS all" "$OUT/run.log"; then
    echo "FAIL: architecture gate did not pass (see $OUT/run.log)" >&2
    grep -E "GATE (FAIL|MISMATCH|TIMEOUT|FAULT)" "$OUT/run.log" >&2 || true
    exit 1
fi

echo "== gate summary =="
grep -E "^(GATE|Aurora gem5 arch gate)" "$OUT/run.log"

# Every vector in the shared golden-vector list must have reported a pass.
# This catches a stale gate_vectors.h or a vector skipped by the firmware.
echo "== verifying every golden vector ran =="
while IFS= read -r name; do
    [[ -z "$name" ]] && continue
    if ! grep -qx "GATE PASS $name" "$OUT/run.log"; then
        echo "FAIL: golden vector '$name' did not report GATE PASS" >&2
        exit 1
    fi
done < <(PYTHONPATH="$ROOT/sw" python3 -c \
    'from aurora_asm import golden; print("\n".join(v.name for v in golden.VECTORS))')

echo "PASS: gem5 architecture gate (log: $OUT/run.log, stats: $OUT/stats.txt)"
