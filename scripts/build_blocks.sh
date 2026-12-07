#!/usr/bin/env bash
# Generate the block-level SystemVerilog for the block-elaboration pilot.
#
#   scripts/build_blocks.sh                 # regenerate stale blocks only
#   scripts/build_blocks.sh l2              # L2 only (if stale; see --force)
#   scripts/build_blocks.sh mcu             # GpuMcu only
#   scripts/build_blocks.sh all --force     # always regenerate both
#   scripts/build_blocks.sh --check         # report staleness, generate nothing
#
# Output defaults to hw/build/rtl-blocks/{L2,GpuMcu}.sv (override with
# AURORA_BLOCK_RTL_DIR). The top-level generator emits blackbox references to
# these modules; see docs/20-block-elaboration.md.
#
# The dependency lists below are what makes the incremental path trustworthy:
# an `AuroraTop`/CU/graphics edit does not re-elaborate the L2 or MCU, while an
# L2 or MCU (or shared config/bundle) edit does. If you add a shared file that
# a block instantiates, add it here; `--force` is the safe fallback.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/env.sh"
cd "$ROOT"

# Same host guard as build_sim.sh: one heavy firtool at a time.
ulimit -v "${AURORA_VMEM_KB:-28000000}" 2>/dev/null || true

WHICH=all
FORCE=0
CHECK=0
for arg in "$@"; do
  case "$arg" in
    all|l2|mcu) WHICH="$arg" ;;
    --force) FORCE=1 ;;
    --check) CHECK=1 ;;
    -h|--help)
      sed -n '2,18p' "$0" | sed 's/^# \{0,1\}//'
      exit 0 ;;
    *)
      echo "build_blocks.sh: unknown argument '$arg'" >&2
      exit 2 ;;
  esac
done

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
L2_SOURCES=(
  "${COMMON_SOURCES[@]}"
  "$SCALA/L2.scala"
)
# GpuMcu instantiates PicoRV32Core (BlackBox -> thirdparty/picorv32/picorv32.v),
# CommandProcessor bundles, and DeviceIommu -> MMU.
MCU_SOURCES=(
  "${COMMON_SOURCES[@]}"
  "$SCALA/GpuMcu.scala"
  "$SCALA/PicoRV32.scala"
  "$SCALA/DeviceIommu.scala"
  "$SCALA/MMU.scala"
  "$SCALA/CommandProcessor.scala"
)

is_stale() {
  local out="$1"; shift
  [[ -f "$out" ]] || return 0
  local src
  for src in "$@"; do
    [[ "$src" -nt "$out" ]] && return 0
  done
  return 1
}

NEED_L2=0
NEED_MCU=0
if [[ "$WHICH" == "all" || "$WHICH" == "l2" ]]; then
  if [[ "$FORCE" == "1" ]] || is_stale "$OUT/L2.sv" "${L2_SOURCES[@]}"; then
    NEED_L2=1
  fi
fi
if [[ "$WHICH" == "all" || "$WHICH" == "mcu" ]]; then
  if [[ "$FORCE" == "1" ]] || is_stale "$OUT/GpuMcu.sv" "${MCU_SOURCES[@]}"; then
    NEED_MCU=1
  fi
fi

if [[ "$NEED_L2" == "0" && "$NEED_MCU" == "0" ]]; then
  echo "[build_blocks] up to date: $OUT (requested $WHICH)"
  exit 0
fi

if [[ "$CHECK" == "1" ]]; then
  echo "[build_blocks] stale: $OUT (L2=$NEED_L2 GpuMcu=$NEED_MCU)"
  exit 3
fi

if [[ "$NEED_L2" == "1" && "$NEED_MCU" == "1" ]]; then
  GEN=all
elif [[ "$NEED_L2" == "1" ]]; then
  GEN=l2
else
  GEN=mcu
fi
echo "[build_blocks] generating $GEN -> $OUT_REL (L2=$NEED_L2 GpuMcu=$NEED_MCU)"
"$ROOT/scripts/sbt.sh" hw "runMain aurora.GenBlocks $OUT_REL $GEN"
