#!/usr/bin/env bash
# G5 MMA-enabled RTL system differential.
#
# Runs the INT8, FP16 and BF16 MMA 16x16x16 GEMM kernels (plain fragment ABI
# and the Vulkan cooperative-matrix staging shape) on the opt-in MMA-enabled
# Verilator system model and compares them word-for-word with the reference
# emulator.
#
# The MMA-enabled model is not the default build. Build it serially first:
#
#   AURORA_MMA_SIM=1 JOBS=1 scripts/build_sim.sh
#   tests/run_g5_mma_system.sh
#
# The build defaults to 1 CU x 1 warp, --output-split 2000, -O0 and one
# compiler job, and writes build/obj_dir_mma/aurora_sim_mma. When that binary
# is absent this script prints SKIP and exits 0, so the default (MMA-free)
# tree and CI stay green.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
source "$ROOT/scripts/env.sh"

SIM="${AURORA_MMA_SYSTEM_SIM:-$ROOT/build/obj_dir_mma/aurora_sim_mma}"
if [[ ! -x "$SIM" ]]; then
  echo "SKIP g5 MMA system differential: $SIM is absent" >&2
  echo "  build it with: AURORA_MMA_SIM=1 JOBS=1 scripts/build_sim.sh" >&2
  exit 0
fi

echo "== G5 MMA system differential: $SIM =="
python3 tests/run_mma_f16_sim.py --mma --perf --sim "$SIM"
