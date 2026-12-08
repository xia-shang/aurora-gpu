#!/usr/bin/env bash
# Elaborate the Chisel design and build the Verilator simulator.
#
# Default flow (block-level elaboration, docs/20-block-elaboration.md):
#   1. scripts/build_blocks.sh generates
#      hw/build/rtl-blocks/{L2,GpuMcu,CP,ROP,CU}.sv (only the stale blocks are
#      regenerated);
#   2. aurora.Generator emits hw/build/rtl/AuroraTop.sv with blackbox
#      references to `L2`/`GpuMcu`/`CP`/`ROP`/`CU`;
#   3. Verilator compiles the top, the five block files and picorv32.
#
# AURORA_MONOLITHIC=1 restores the pre-pilot flow (all blocks elaborated inside
# `AuroraTop`; one SV file), for A/B testing or as a fallback.
#
#   scripts/build_sim.sh                    # incremental block flow
#   SKIP_RTL=1 scripts/build_sim.sh         # reuse existing SV
#   AURORA_MONOLITHIC=1 scripts/build_sim.sh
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

# Block-elaboration pilot (docs/20-block-elaboration.md).
BLOCK_RTL_DIR="${AURORA_BLOCK_RTL_DIR:-build/rtl-blocks}"
MONOLITHIC="${AURORA_MONOLITHIC:-0}"
case "$MONOLITHIC" in
  1|true|TRUE|yes|YES) MONOLITHIC=1 ;;
  *) MONOLITHIC=0 ;;
esac

# RTL paths are relative to the repository root; sbt runs from hw/.
rtl_path() { case "$1" in /*) printf '%s' "$1" ;; *) printf 'hw/%s' "$1" ;; esac; }

if [[ "${SKIP_RTL:-0}" != "1" ]]; then
  if [[ "$MONOLITHIC" == 1 ]]; then
    "$ROOT/scripts/sbt.sh" hw "runMain aurora.Generator $RTL_DIR --monolithic"
  else
    "$ROOT/scripts/build_blocks.sh"
    "$ROOT/scripts/sbt.sh" hw "runMain aurora.Generator $RTL_DIR"
  fi
fi
mkdir -p "$OBJ_DIR"
echo "[build_sim] mma=$MMA_SIM monolithic=$MONOLITHIC rtl=$RTL_DIR" \
     "blocks=$BLOCK_RTL_DIR obj=$OBJ_DIR sim=$SIM_NAME" \
     "jobs=$JOBS split=$OUTPUT_SPLIT cflags=$CFLAGS_OPT" >&2

RTL_SOURCES=()
if [[ "$MONOLITHIC" == 0 ]]; then
  # The top only references these modules; their bodies come from GenBlocks.
  # Every block file is mandatory: a missing one is an unresolved-module
  # error, not a silently smaller design. `CU.sv` contains the SIMT core, the
  # L1s and the shared memory; `CP.sv` contains DrawEngine; `GpuMcu.sv`
  # contains DeviceIommu/MMU/picorv32.
  for blk in L2 GpuMcu CP ROP CU; do
    RTL_SOURCES+=("$(rtl_path "$BLOCK_RTL_DIR")/$blk.sv")
  done
fi
# The L2 set-state array is an external macro in both flows (block and
# monolithic): hw/rtl/l2_state_array.sv is its behavioural simulation model.
RTL_SOURCES+=("$ROOT/hw/rtl/l2_state_array.sv")
RTL_SOURCES+=("$(rtl_path "$RTL_DIR")/AuroraTop.sv")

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
  "${RTL_SOURCES[@]}" sim/main.cpp \
  thirdparty/picorv32/picorv32.v
