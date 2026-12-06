#!/usr/bin/env bash
# Elaborate the Chisel design and build the Verilator simulator.
set -euo pipefail

# Guard the host against a runaway firtool: a global OOM at >29 GB froze the
# machine during the 64-bit/I-fetch experiment. One heavy build at a time.
ulimit -v "${AURORA_VMEM_KB:-28000000}" 2>/dev/null || true
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/env.sh"
cd "$ROOT"

# Default system model: 1 CU x 2 warps, MMA-free. `AURORA_MMA_SIM=1` selects
# the opt-in MMA-enabled model (1 CU x 2 warps; the G3 scheduler needs >= 2).
# The MMA datapath
# expands the flattened C++ a lot, so the opt-in path defaults to one compile
# job, a much smaller Verilator output split and -O0. Keep the default build
# byte-for-byte what every other test expects (build/obj_dir/aurora_sim).
case "${AURORA_MMA_SIM:-0}" in
  1|true|TRUE|yes|YES) MMA_SIM=1 ;;
  *) MMA_SIM=0 ;;
esac

if [[ "$MMA_SIM" == 1 ]]; then
  RTL_DIR="${AURORA_RTL_DIR:-build/rtl-mma}"
  OBJ_DIR="${AURORA_OBJ_DIR:-build/obj_dir_mma}"
  SIM_NAME="${AURORA_SIM_NAME:-aurora_sim_mma}"
  JOBS="${JOBS:-1}"
  OUTPUT_SPLIT="${AURORA_SIM_OUTPUT_SPLIT:-2000}"
  CFLAGS_OPT="${AURORA_CFLAGS_OPT:--O0}"
else
  RTL_DIR="${AURORA_RTL_DIR:-build/rtl}"
  OBJ_DIR="${AURORA_OBJ_DIR:-build/obj_dir}"
  SIM_NAME="${AURORA_SIM_NAME:-aurora_sim}"
  JOBS="${JOBS:-2}"
  OUTPUT_SPLIT="${AURORA_SIM_OUTPUT_SPLIT:-20000}"
  CFLAGS_OPT="${AURORA_CFLAGS_OPT:--O0}"
fi

if [[ "${SKIP_RTL:-0}" != "1" ]]; then
  "$ROOT/scripts/sbt.sh" hw "runMain aurora.Generator $RTL_DIR"
fi
mkdir -p "$OBJ_DIR"
echo "[build_sim] mma=$MMA_SIM rtl=$RTL_DIR obj=$OBJ_DIR sim=$SIM_NAME" \
     "jobs=$JOBS split=$OUTPUT_SPLIT cflags=$CFLAGS_OPT" >&2
# Verilator 5.032's -O1 optimizer stalls on the default 4-way-L2 model (no
# output after several minutes); -O0 emits it quickly and only changes build
# time, not behaviour. Override with VERILATOR_OPT=-O1 to reproduce.
VERILATOR_OPT="${VERILATOR_OPT:--O0}"
verilator --cc --exe --build "$VERILATOR_OPT" -j "$JOBS" \
  --output-split "$OUTPUT_SPLIT" --output-split-cfuncs "$OUTPUT_SPLIT" \
  -CFLAGS "$CFLAGS_OPT" \
  --top-module AuroraTop \
  -Mdir "$OBJ_DIR" \
  -o "$SIM_NAME" \
  -Wno-fatal -Wno-WIDTH -Wno-UNOPTFLAT -Wno-CASEINCOMPLETE \
  -Wno-UNUSEDSIGNAL -Wno-LATCH -Wno-MULTIDRIVEN -Wno-INFINITELOOP \
  "hw/$RTL_DIR/AuroraTop.sv" sim/main.cpp \
  thirdparty/picorv32/picorv32.v
