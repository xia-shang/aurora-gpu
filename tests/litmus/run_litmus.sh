#!/usr/bin/env bash
# G1.4 litmus gate.
#
# Without arguments: run every (test x style x scope) variant under the
# reference emulator and check the permitted/forbidden outcome sets.
#
#   tests/litmus/run_litmus.sh
#   tests/litmus/run_litmus.sh --gem5          # then the gem5 L0 arch gate
#   tests/litmus/run_litmus.sh --model weak    # accept weak outcomes (future)
#   tests/litmus/run_litmus.sh --emit-programs # regenerate the checked-in .s
#   tests/litmus/run_litmus.sh --check-programs
#
# The gem5 gate uses the shared build and RISC-V toolchain by default; set
# GEM5_OPT / RISCV / OUTDIR to override (see thirdparty/aurora-gem5/tests).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"

cd "$ROOT"
PYTHONPATH="$ROOT/sw${PYTHONPATH:+:$PYTHONPATH}" \
    python3 "$HERE/run_litmus.py" "$@"
