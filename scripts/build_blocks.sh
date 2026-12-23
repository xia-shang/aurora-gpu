#!/usr/bin/env bash
# Generate the block-level SystemVerilog for the block-elaboration flow.
#
#   scripts/build_blocks.sh                 # regenerate stale blocks only
#   scripts/build_blocks.sh l2              # L2 only (if stale; see --force)
#   scripts/build_blocks.sh mcu cp          # several blocks
#   scripts/build_blocks.sh all --force     # always regenerate every block
#   scripts/build_blocks.sh --check         # report staleness, generate nothing
#   scripts/build_blocks.sh --list          # print the blocks and dependencies
#   scripts/build_blocks.sh --parallel 4    # stale blocks in separate JVMs
#   BLOCK_JOBS=5 scripts/build_blocks.sh    # same, via the environment
#
# Blocks: l2 mcu cp rop cu. Output defaults to
# hw/build/rtl-blocks/{L2,GpuMcu,CP,ROP,CU}.sv (override with
# AURORA_BLOCK_RTL_DIR). The top-level generator emits blackbox references to
# these modules; see docs/20-block-elaboration.md.
#
# --parallel [N] (or BLOCK_JOBS=N) runs one JVM per *stale* block, capped at N
# (no N: one per stale block), instead of one sbt `runMain` that elaborates
# them serially. One sbt run exports the runtime classpath and compiles if
# needed; the blocks then run `java -cp <classpath> aurora.GenBlocks` in
# parallel with no shared Chisel state and no `hw/target` lock contention.
# Each block writes its own .sv. With a single stale block the existing
# single-JVM path is used (there is nothing to parallelise).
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

# Same host guard as build_sim.sh: one heavy firtool at a time. -v is a
# per-process address-space limit, so it also holds for the parallel JVMs.
ulimit -v "${AURORA_VMEM_KB:-28000000}" 2>/dev/null || true

usage() {
  sed -n '2,28p' "$0" | sed 's/^# \{0,1\}//'
}

BLOCKS=(l2 mcu cp rop cu)
WHICH=()
FORCE=0
CHECK=0
LIST=0
# 0/unset: single sbt JVM, serial (the pre-parallel default).
# N >= 1: parallel block JVMs, at most N at a time. auto: one per stale block.
BLOCK_JOBS="${BLOCK_JOBS:-0}"
PARALLEL=0
PAR_LIMIT=0
case "$BLOCK_JOBS" in
  0) ;;
  auto|AUTO) PARALLEL=1 ;;
  *[!0-9]*|'') echo "build_blocks.sh: BLOCK_JOBS must be 0, N or auto" >&2; exit 2 ;;
  *) PARALLEL=1; PAR_LIMIT="$BLOCK_JOBS" ;;
esac

while (( $# )); do
  arg="$1"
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
    --parallel)
      PARALLEL=1
      if [[ "${2:-}" =~ ^[0-9]+$ ]]; then
        PAR_LIMIT="$2"; shift
      fi ;;
    --parallel=*)
      PARALLEL=1; PAR_LIMIT="${arg#*=}"
      [[ "$PAR_LIMIT" =~ ^[0-9]+$ ]] || {
        echo "build_blocks.sh: --parallel wants a number" >&2; exit 2; } ;;
    -h|--help) usage; exit 0 ;;
    *)
      echo "build_blocks.sh: unknown argument '$arg'" >&2
      exit 2 ;;
  esac
  shift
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
  "$SCALA/SimConfig.scala"
  "$SCALA/Host.scala"
  "$ROOT/hw/build.sbt"
  "$ROOT/hw/project/build.properties"
)
# L2 owns its data array; nothing else.
L2_SOURCES=(
  "${COMMON_SOURCES[@]}"
  "$SCALA/L2.scala"
  "$SCALA/L2Array.scala"
  "$SCALA/L2Sliced.scala"
)
# GpuMcu instantiates PicoRV32Core (BlackBox -> thirdparty/picorv32/picorv32.v),
# the CP bundles (McuCpCtrl/McuCpStatus live in CommandProcessor.scala) and
# DeviceIommu -> MMU.
# MCU_SOURCES also needs SharedMmu.scala for DeviceIommu's optional shared
# translation request/response types (G4.4.4b).
MCU_SOURCES=(
  "${COMMON_SOURCES[@]}"
  "$SCALA/GpuMcu.scala"
  "$SCALA/PicoRV32.scala"
  "$SCALA/DeviceIommu.scala"
  "$SCALA/MMU.scala"
  "$SCALA/SharedMmu.scala"
  "$SCALA/CommandProcessor.scala"
)
# The CP drives its own DrawEngine.
CP_SOURCES=(
  "${COMMON_SOURCES[@]}"
  "$SCALA/CommandProcessor.scala"
  "$SCALA/CopyEngine.scala"
  "$SCALA/DrawEngine.scala"
  "$SCALA/MMU.scala"
  "$SCALA/MmuArbiter.scala"
  "$SCALA/SharedMmu.scala"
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
  "$SCALA/RegisterFile.scala"
  "$SCALA/SIMTCore.scala"
  "$SCALA/MultiSimtCore.scala"
  "$SCALA/Scheduler.scala"
  "$SCALA/ALU.scala"
  "$SCALA/FPU.scala"
  "$SCALA/MMA.scala"
  "$SCALA/Memory.scala"
  "$SCALA/TextureUnit.scala"
  "$SCALA/TmuSlices.scala"
  "$SCALA/SharedTextureCache.scala"
  "$SCALA/SharedL0InstructionCache.scala"
  "$SCALA/AstcDecode.scala"
  "$SCALA/SmemBank.scala"
  "$SCALA/Atomic.scala"
  "$SCALA/ScalarUniform.scala"
  "$SCALA/ISA.scala"
  "$SCALA/MMU.scala"
  "$SCALA/MmuArbiter.scala"
  "$SCALA/SharedMmu.scala"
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

# Number of concurrent block JVMs: N, or one per stale block when unset.
GEN_JOBS="$PAR_LIMIT"
if (( GEN_JOBS <= 0 )); then
  GEN_JOBS=${#GEN[@]}
fi
if (( GEN_JOBS > ${#GEN[@]} )); then
  GEN_JOBS=${#GEN[@]}
fi

LOGDIR="$OUT/.logs"

# `export Compile/fullClasspath` prints the compile+runtime classpath (it also
# compiles if the sources are stale). Everything the generated JVM needs —
# hw/target classes, scala-library, chisel — is in that one line.
export_classpath() {
  local log="$LOGDIR/classpath.log" cp
  echo "[build_blocks] exporting runtime classpath (sbt) ..." >&2
  if ! "$ROOT/scripts/sbt.sh" hw "export Compile/fullClasspath" >"$log" 2>&1; then
    echo "[build_blocks] classpath export failed; see $log" >&2
    tail -n 8 "$log" >&2
    return 1
  fi
  cp="$(grep -E '^/' "$log" | tail -n 1 || true)"
  if [[ -z "$cp" || "$cp" != *"scala-library"* ]]; then
    echo "[build_blocks] no usable classpath in $log (last line: ${cp:-empty})" >&2
    return 1
  fi
  printf '%s\n' "$cp"
}

# Launch one block in its own JVM. sbt runs from hw/, so cd there to keep the
# relative output path and the generated SV identical to the serial flow.
block_java_opts=(-Xmx6G -Xss16M)
PAR_PIDS=()
declare -A PAR_BLOCK=()
PAR_FAIL=0

launch_block() {
  local b="$1" log="$LOGDIR/$b.log" pid
  ( cd "$ROOT/hw" && exec java "${block_java_opts[@]}" -cp "$BLOCK_CP" \
      aurora.GenBlocks "$OUT_REL" "$b" ) >"$log" 2>&1 &
  pid=$!
  PAR_PIDS+=("$pid")
  PAR_BLOCK["$pid"]="$b"
  echo "[build_blocks] started $b (pid $pid, log $log)"
}

# Reap one finished block, report it, and drop it from the running set.
reap_block() {
  local pid rc=0 name took log
  if wait -n -p pid "${PAR_PIDS[@]}"; then
    rc=0
  else
    rc=$?
  fi
  if [[ -z "${pid:-}" || -z "${PAR_BLOCK[$pid]:-}" ]]; then
    # wait -n -p not honoured (very old bash): fall back to the first pid.
    pid="${PAR_PIDS[0]}"
  fi
  local b="${PAR_BLOCK[$pid]}"
  unset 'PAR_BLOCK[$pid]'
  log="$LOGDIR/$b.log"
  name="$(block_output "$b")"
  if (( rc == 0 )); then
    took="$(grep -oE "\[aurora\] $name -> .* \([0-9]+ ms\)" "$log" | tail -n 1 || true)"
    echo "[build_blocks] $b done: ${took:-ok}"
  else
    echo "[build_blocks] $b FAILED (rc=$rc); log: $log" >&2
    tail -n 15 "$log" | sed 's/^/[build_blocks]   /' >&2
    # A failed firtool/Chisel run must not leave a newer file that the
    # staleness check would accept next time.
    rm -f "$OUT/$name.sv"
    PAR_FAIL=1
  fi
  local rest=() p
  for p in "${PAR_PIDS[@]}"; do
    [[ "$p" == "$pid" ]] || rest+=("$p")
  done
  PAR_PIDS=("${rest[@]}")
}

run_parallel() {
  mkdir -p "$LOGDIR"
  BLOCK_CP="$(export_classpath)" || return 1
  local b
  echo "[build_blocks] generating $GEN_ARG in parallel ($GEN_JOBS JVM(s)) -> $OUT_REL"
  for b in "${GEN[@]}"; do
    while (( ${#PAR_PIDS[@]} >= GEN_JOBS )); do
      reap_block
    done
    launch_block "$b"
  done
  while (( ${#PAR_PIDS[@]} > 0 )); do
    reap_block
  done
  (( PAR_FAIL == 0 ))
}

if [[ "$PARALLEL" == 1 && ${#GEN[@]} -gt 1 ]]; then
  run_parallel
else
  echo "[build_blocks] generating $GEN_ARG -> $OUT_REL"
  "$ROOT/scripts/sbt.sh" hw "runMain aurora.GenBlocks $OUT_REL $GEN_ARG"
fi
