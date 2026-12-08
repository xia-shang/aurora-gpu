#!/usr/bin/env bash
# Generate the block-level SystemVerilog for the block-elaboration flow.
#
#   scripts/build_blocks.sh                 # regenerate stale blocks only
#   scripts/build_blocks.sh l2              # L2 only (if stale; see --force)
#   scripts/build_blocks.sh mcu cp          # several blocks
#   scripts/build_blocks.sh all --force     # always regenerate every block
#   scripts/build_blocks.sh --check         # report staleness, generate nothing
#   scripts/build_blocks.sh --list          # print the blocks and dependencies
#
# Blocks: l2 mcu cp rop cu. Output defaults to
# hw/build/rtl-blocks/{L2,GpuMcu,CP,ROP,CU}.sv (override with
# AURORA_BLOCK_RTL_DIR). The top-level generator emits blackbox references to
# these modules; see docs/20-block-elaboration.md.
#
# The dependency lists below are what makes the incremental path trustworthy:
# an `AuroraTop`/graphics edit does not re-elaborate the L2 or MCU, while an L2
# (or shared config/bundle) edit does. If you add a shared file that a block
# instantiates, add it here; `--force` is the safe fallback.
#
# `CU.sv` contains the SIMT core, the L1s, the shared memory and the CU's own
# `CuMemArbiter`; `CP.sv` contains `DrawEngine`; `GpuMcu.sv` contains
# `DeviceIommu`, `MMU` and the MCU SRAM. None of those module names may also be
# defined by the top or by another block — the ABI check enforces that.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/env.sh"
cd "$ROOT"

# Same host guard as build_sim.sh: one heavy firtool at a time.
ulimit -v "${AURORA_VMEM_KB:-28000000}" 2>/dev/null || true

usage() {
  sed -n '2,26p' "$0" | sed 's/^# \{0,1\}//'
}

BLOCKS=(l2 mcu cp rop cu)
WHICH=()
FORCE=0
CHECK=0
LIST=0
for arg in "$@"; do
  case "$arg" in
    all) WHICH+=(l2 mcu cp rop cu) ;;
    l2|mcu|cp|rop|cu) WHICH+=("$arg") ;;
    *,*) IFS=',' read -r -a parts <<< "$arg"
          for p in "${parts[@]}"; do
            case "$p" in
              all) WHICH+=(l2 mcu cp rop cu) ;;
              l2|mcu|cp|rop|cu) WHICH+=("$p") ;;
              *) echo "build_blocks.sh: unknown block '$p'" >&2; exit 2 ;;
            esac
          done ;;
    --force) FORCE=1 ;;
    --check) CHECK=1 ;;
    --list) LIST=1 ;;
    -h|--help) usage; exit 0 ;;
    *)
      echo "build_blocks.sh: unknown argument '$arg'" >&2
      exit 2 ;;
  esac
done
if [[ ${#WHICH[@]} -eq 0 ]]; then
  WHICH=(l2 mcu cp rop cu)
fi

OUT_REL="${AURORA_BLOCK_RTL_DIR:-build/rtl-blocks}"
case "$OUT_REL" in
  /*) OUT="$OUT_REL" ;;
  *)  OUT="$ROOT/hw/$OUT_REL" ;;
esac
mkdir -p "$OUT"

SCALA="$ROOT/hw/src/main/scala/aurora"
COMMON_SOURCES=(
  "$SCALA/BlockIO.scala"
  "$SCALA/Bundles.scala"
  "$SCALA/Config.scala"
  "$SCALA/Host.scala"
  "$ROOT/hw/build.sbt"
  "$ROOT/hw/project/build.properties"
)
# L2 owns its data array; nothing else.
L2_SOURCES=(
  "${COMMON_SOURCES[@]}"
  "$SCALA/L2.scala"
  "$SCALA/L2Array.scala"
)
# GpuMcu instantiates PicoRV32Core (BlackBox -> thirdparty/picorv32/picorv32.v),
# the CP bundles (McuCpCtrl/McuCpStatus live in CommandProcessor.scala) and
# DeviceIommu -> MMU.
MCU_SOURCES=(
  "${COMMON_SOURCES[@]}"
  "$SCALA/GpuMcu.scala"
  "$SCALA/PicoRV32.scala"
  "$SCALA/DeviceIommu.scala"
  "$SCALA/MMU.scala"
  "$SCALA/CommandProcessor.scala"
)
# The CP drives its own DrawEngine.
CP_SOURCES=(
  "${COMMON_SOURCES[@]}"
  "$SCALA/CommandProcessor.scala"
  "$SCALA/DrawEngine.scala"
)
ROP_SOURCES=(
  "${COMMON_SOURCES[@]}"
  "$SCALA/ROP.scala"
)
# One CU = SIMTCore (scheduler, ALU, FPU, MMA) + L1D/L1I/SharedMem +
# CuMemArbiter + (with useMmu) MMU. Kept deliberately over-inclusive: a false
# "stale" only costs a re-run, a missed dependency costs a silently stale SV.
CU_SOURCES=(
  "${COMMON_SOURCES[@]}"
  "$SCALA/ComputeUnit.scala"
  "$SCALA/SIMTCore.scala"
  "$SCALA/Scheduler.scala"
  "$SCALA/ALU.scala"
  "$SCALA/FPU.scala"
  "$SCALA/MMA.scala"
  "$SCALA/Memory.scala"
  "$SCALA/SmemBank.scala"
  "$SCALA/Atomic.scala"
  "$SCALA/ISA.scala"
  "$SCALA/MMU.scala"
)

block_output() {
  case "$1" in
    l2) echo "L2" ;;
    mcu) echo "GpuMcu" ;;
    cp) echo "CP" ;;
    rop) echo "ROP" ;;
    cu) echo "CU" ;;
  esac
}
block_sources() {
  case "$1" in
    l2) printf '%s\n' "${L2_SOURCES[@]}" ;;
    mcu) printf '%s\n' "${MCU_SOURCES[@]}" ;;
    cp) printf '%s\n' "${CP_SOURCES[@]}" ;;
    rop) printf '%s\n' "${ROP_SOURCES[@]}" ;;
    cu) printf '%s\n' "${CU_SOURCES[@]}" ;;
  esac
}

if [[ "$LIST" == "1" ]]; then
  for b in "${BLOCKS[@]}"; do
    echo "$b -> $OUT/$(block_output "$b").sv"
    block_sources "$b" | sed 's/^/    /'
  done
  exit 0
fi

is_stale() {
  local out="$1"; shift
  [[ -f "$out" ]] || return 0
  local src
  for src in "$@"; do
    [[ "$src" -nt "$out" ]] && return 0
  done
  return 1
}

declare -A NEED=()
GEN=()
for b in "${WHICH[@]}"; do
  [[ -n "${NEED[$b]:-}" ]] && continue
  mapfile -t srcs < <(block_sources "$b")
  out="$OUT/$(block_output "$b").sv"
  if [[ "$FORCE" == "1" ]] || is_stale "$out" "${srcs[@]}"; then
    NEED[$b]=1
    GEN+=("$b")
  else
    NEED[$b]=0
  fi
done

if [[ ${#GEN[@]} -eq 0 ]]; then
  echo "[build_blocks] up to date: $OUT (requested ${WHICH[*]})"
  exit 0
fi

if [[ "$CHECK" == "1" ]]; then
  status=""
  for b in "${BLOCKS[@]}"; do
    [[ -n "${NEED[$b]:-}" ]] && status+="$b=${NEED[$b]} "
  done
  echo "[build_blocks] stale: $OUT ($status)"
  exit 3
fi

GEN_ARG="$(IFS=,; echo "${GEN[*]}")"
echo "[build_blocks] generating $GEN_ARG -> $OUT_REL"
"$ROOT/scripts/sbt.sh" hw "runMain aurora.GenBlocks $OUT_REL $GEN_ARG"
