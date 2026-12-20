#!/usr/bin/env bash
# Aurora GPU non-LLM / non-MMA simulator regression.
#
#   tests/run_all_sim.sh --fast                 # default: functional RTL tier
#   tests/run_all_sim.sh --slow                 # + RTL graphics, full CTest, SoC
#   tests/run_all_sim.sh --fast --slow          # everything
#   tests/run_all_sim.sh --fast --strict        # no SKIP accepted
#   tests/run_all_sim.sh --fast --report FILE   # Markdown report
#
# Every step runs serially. Logs, dumps and the machine-readable result table
# live under build/sim-regression/.  The simulator is built with
# JOBS=2 and the 28 GB virtual-memory cap (AURORA_VMEM_KB) if it is missing.
#
# Explicitly excluded because they belong to the LLM/MMA work preserved on the
# `feature/llm-mma` branch:
#   tests/test_mma_model.py, tests/run_mma_f16_sim.py,
#   tests/run_g5_mma_system.sh, tests/programs/{gemm_mma,coopmat_gemm_*}.s,
#   CTest {llm_extensions,coopmat_lowering,demo_llm,demo_coopmat}.
# The generic Vulkan compute path (vecadd, saxpy, plain matmul GEMM), the LLVM
# shader compiler and the RTL SimBackend are in scope.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
# shellcheck source=../scripts/env.sh
source "$ROOT/scripts/env.sh"

SIM="$ROOT/build/obj_dir/aurora_sim"
RUN_DIR="$ROOT/build/sim-regression"
LOG_DIR="$RUN_DIR/logs"
RESULTS="$RUN_DIR/results.tsv"
JOBS="${JOBS:-2}"
MAX_CYCLES="${MAX_CYCLES:-1000000}"
FAST=0
SLOW=0
STRICT=0
NO_BUILD=0
REPORT=""
STEP_TIMEOUT="${STEP_TIMEOUT:-7200}"
FAILURES=0
SKIPS=0
START_TS="$(date +%s)"

usage() {
  cat <<'EOF'
Aurora GPU non-LLM / non-MMA simulator regression.

  tests/run_all_sim.sh --fast                 # default: functional RTL tier
  tests/run_all_sim.sh --slow                 # + RTL graphics, full CTest, SoC
  tests/run_all_sim.sh --fast --slow          # everything
  tests/run_all_sim.sh --fast --strict        # no SKIP accepted
  tests/run_all_sim.sh --fast --report FILE   # Markdown report

Every step runs serially. Logs, dumps and the result table live under
build/sim-regression/.  The simulator is built with JOBS=2 and the 28 GB
virtual-memory cap (AURORA_VMEM_KB) if it is missing.

Explicitly excluded (LLM/MMA, preserved on feature/llm-mma):
  tests/test_mma_model.py, tests/run_mma_f16_sim.py,
  tests/run_g5_mma_system.sh, tests/programs/{gemm_mma,coopmat_gemm_*}.s,
  CTest {llm_extensions,coopmat_lowering,demo_llm,demo_coopmat}.
The generic Vulkan compute path (vecadd, saxpy, plain matmul GEMM), the LLVM
shader compiler and the RTL SimBackend are in scope.

  --sim PATH        use an existing aurora_sim (default build/obj_dir)
  --no-build        never build the simulator or the Vulkan tree
  --jobs N          build parallelism (default 2)
  --max-cycles N    graphics cycle bound (default 1000000)
EOF
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --fast) FAST=1 ;;
    --slow) SLOW=1 ;;
    --strict) STRICT=1 ;;
    --no-build) NO_BUILD=1 ;;
    --sim) SIM="$2"; shift ;;
    --jobs) JOBS="$2"; shift ;;
    --max-cycles) MAX_CYCLES="$2"; shift ;;
    --report) REPORT="$2"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown argument: $1 (try --help)" >&2; exit 2 ;;
  esac
  shift
done

export JOBS
if [ "$FAST" -eq 0 ] && [ "$SLOW" -eq 0 ]; then FAST=1; fi
case "$SIM" in /*) ;; *) SIM="$ROOT/$SIM" ;; esac
mkdir -p "$RUN_DIR" "$LOG_DIR"
: > "$RESULTS"

say() { printf '%s\n' "$*"; }
record() {
  # name, tier, status, cycles, seconds, log, note
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$1" "$2" "$3" "$4" "$5" "$6" "$7" \
    >> "$RESULTS"
}

extract_cycles() {
  local log="$1" c
  # Prefer the simulator's own status line (cycles=N status=0x...), then a
  # runner's "RTL cycles=N", then the older "<N> cycles" bench format.
  c="$(grep -oE 'cycles=[0-9]+ status=' "$log" 2>/dev/null | tail -1 | \
       grep -oE '[0-9]+')"
  if [ -z "$c" ]; then
    c="$(grep -oE '\([0-9]+ cycles\)' "$log" 2>/dev/null | tail -1 | \
         grep -oE '[0-9]+')"
  fi
  if [ -z "$c" ]; then
    c="$(grep -oE 'RTL cycles=[0-9]+' "$log" 2>/dev/null | tail -1 | \
         cut -d= -f2)"
  fi
  if [ -z "$c" ]; then
    c="$(grep -oE 'cycles=[0-9]+' "$log" 2>/dev/null | tail -1 | cut -d= -f2)"
  fi
  if [ -z "$c" ]; then
    c="$(grep -oE '[0-9]+ cycles' "$log" 2>/dev/null | tail -1 | awk '{print $1}')"
  fi
  printf '%s' "${c:--}"
}

run_step() {
  # run_step <name> <tier> <command...>
  local name="$1" tier="$2"; shift 2
  local log="$LOG_DIR/$name.log"
  local start end rc status cycles
  start="$(date +%s)"
  {
    echo "== $name ($tier) =="
    echo "== cwd: $ROOT"
    echo "== cmd: $*"
    echo
  } > "$log"
  say ""
  say "== [$tier] $name"
  say "   $*"
  ( cd "$ROOT" && timeout "$STEP_TIMEOUT" "$@" ) >> "$log" 2>&1
  rc=$?
  end="$(date +%s)"
  cycles="$(extract_cycles "$log")"
  if [ "$rc" -eq 0 ] && \
     grep -Eq '(^|: )SKIP(:| )|: SKIP |\*\*\*Skipped' "$log"; then
    status="SKIP"
    SKIPS=$((SKIPS + 1))
  elif [ "$rc" -eq 124 ] || [ "$rc" -eq 137 ]; then
    status="FAIL"
    FAILURES=$((FAILURES + 1))
    echo "   TIMEOUT after ${STEP_TIMEOUT}s" >> "$log"
  elif [ "$rc" -ne 0 ]; then
    status="FAIL"
    FAILURES=$((FAILURES + 1))
  else
    status="PASS"
  fi
  say "   -> $status ($((end - start))s elapsed, cycles=$cycles, log=$log)"
  record "$name" "$tier" "$status" "$cycles" "$((end - start))" \
    "${log#$ROOT/}" ""
  return "$rc"
}

skip_step() {
  # skip_step <name> <tier> <reason>
  local name="$1" tier="$2" reason="$3"
  local log="$LOG_DIR/$name.log"
  printf 'SKIP: %s\n' "$reason" > "$log"
  say ""
  say "== [$tier] $name"
  say "   SKIP: $reason"
  SKIPS=$((SKIPS + 1))
  record "$name" "$tier" "SKIP" "-" "0" "${log#$ROOT/}" "$reason"
}

ensure_sim() {
  if [ -x "$SIM" ]; then return 0; fi
  if [ "$NO_BUILD" -ne 0 ]; then
    skip_step "build-sim" "setup" "simulator absent and --no-build given"
    return 1
  fi
  run_step "build-sim" "setup" env JOBS="$JOBS" \
    AURORA_VMEM_KB="${AURORA_VMEM_KB:-28000000}" \
    "$ROOT/scripts/build_sim.sh"
  [ -x "$SIM" ]
}

ensure_vulkan() {
  if [ "$NO_BUILD" -ne 0 ]; then
    if [ -f "$ROOT/build/vulkan/CTestTestfile.cmake" ] && \
       [ -x "$ROOT/build/vulkan/aurora_vk_demo" ]; then
      return 0
    fi
    skip_step "build-vulkan" "setup" "Vulkan build absent and --no-build given"
    return 1
  fi
  if [ ! -f "$ROOT/build/vulkan/CTestTestfile.cmake" ]; then
    run_step "build-vulkan" "setup" cmake -S "$ROOT/sw/vulkan" \
      -B "$ROOT/build/vulkan" -DCMAKE_BUILD_TYPE=Release \
      -DAURORA_SIM="$SIM" || return 1
  fi
  if [ ! -x "$ROOT/build/vulkan/aurora_vk_demo" ]; then
    run_step "build-vulkan-compile" "setup" cmake --build \
      "$ROOT/build/vulkan" -j "$JOBS" || return 1
  fi
  return 0
}

vulkan_test() {
  # vulkan_test <name> <ctest -R regex>
  local name="$1" regex="$2"
  run_step "$name" "fast" env AURORA_SIM="$SIM" \
    ctest --test-dir "$ROOT/build/vulkan" --output-on-failure -j1 \
    -R "$regex"
}

# ---------------------------------------------------------------------- setup
if [ ! -d "$ROOT/thirdparty/picorv32" ] || \
   [ ! -f "$ROOT/thirdparty/picorv32/picorv32.v" ]; then
  say "warning: thirdparty/picorv32 is not populated; the simulator/MCU build" \
      "will fail (git submodule update --init thirdparty/picorv32)"
fi

if ! ensure_sim; then
  say "FATAL: no simulator at $SIM"
fi

# ------------------------------------------------------------------- fast tier
if [ "$FAST" -ne 0 ] && [ -x "$SIM" ]; then
  PY_MODULES=()
  for f in "$ROOT"/tests/test_*.py; do
    b="$(basename "$f" .py)"
    case "$b" in
      test_mma_model) continue ;;  # MMA-only, preserved on feature/llm-mma
    esac
    PY_MODULES+=("tests.$b")
  done
  run_step "python-suite" "fast" python3 -m unittest "${PY_MODULES[@]}"

  # Basic AISA v1 data path (separate rows for the three kernels).
  run_step "smoke-vecadd" "fast" python3 tests/run_smoke_sim.py \
    --sim "$SIM" --only vecadd
  run_step "smoke-saxpy" "fast" python3 tests/run_smoke_sim.py \
    --sim "$SIM" --only saxpy
  run_step "smoke-shared-reduce" "fast" python3 tests/run_smoke_sim.py \
    --sim "$SIM" --only shared_reduce

  run_step "atomics" "fast" python3 tests/run_atomics_sim.py --sim "$SIM"
  run_step "coalescer" "fast" python3 tests/run_coalesce_sim.py --sim "$SIM"
  run_step "l2-on-off" "fast" python3 tests/run_l2_sim.py --sim "$SIM"
  run_step "g3-scoreboard-smem" "fast" python3 tests/run_g3_sim.py --sim "$SIM"
  run_step "g4-fence-litmus" "fast" python3 tests/run_fence_sim.py --sim "$SIM"
  run_step "random-isa" "fast" python3 tests/random_isa/run_random_isa.py \
    --sim "$SIM" --seeds 16 --instructions 150
  run_step "random-isa-fp" "fast" python3 tests/random_isa/run_random_isa.py \
    --sim "$SIM" --seeds 16 --instructions 150 --kind fp
  run_step "random-isa-mem" "fast" python3 tests/random_isa/run_random_isa.py \
    --sim "$SIM" --seeds 16 --instructions 150 --kind mem
  # Bounded 64-bit integer ALU: directed wide mul/div/rem/min/max/neg/not,
  # immediate forms and divergence differential plus seeded random i64 corpus.
  run_step "alu64-rtl" "fast" python3 tests/run_alu64_sim.py --sim "$SIM"
  run_step "random-isa-i64" "fast" python3 tests/random_isa/run_random_isa.py \
    --sim "$SIM" --seeds 16 --instructions 150 --kind i64
  # G2.8 scalar 64-bit global memory: directed differential + seeded random.
  run_step "mem64-rtl" "fast" python3 tests/run_mem64_sim.py --sim "$SIM"
  run_step "random-isa-mem64" "fast" python3 tests/random_isa/run_random_isa.py \
    --sim "$SIM" --seeds 8 --instructions 80 --kind mem64
  run_step "g3-unit" "fast" "$ROOT/scripts/sbt.sh" hw test
  run_step "mcu" "fast" python3 tests/run_gpu_mcu_sim.py --sim "$SIM"
  run_step "g74-svc-rtl" "fast" python3 tests/run_g74_svc_sim.py --sim "$SIM"
  run_step "a2b-sched-rtl" "fast" python3 tests/run_a2b_sched_sim.py --sim "$SIM"
  run_step "a2c-fw-rtl" "fast" python3 tests/run_a2c_fw_sim.py --sim "$SIM"
  run_step "a2d-qpersist-rtl" "fast" python3 tests/run_a2d_qpersist_sim.py --sim "$SIM"
  run_step "a2e-hwcq-rtl" "fast" python3 tests/run_a2e_hwcq_sim.py --sim "$SIM"
  run_step "a2g-evq-rtl" "fast" python3 tests/run_a2g_evq_sim.py --sim "$SIM"
  run_step "a2h-protdoor-rtl" "fast" python3 tests/run_a2h_protdoor_sim.py --sim "$SIM"
  run_step "a2h2-mvec-rtl" "fast" python3 tests/run_a2h2_mvec_sim.py --sim "$SIM"
  run_step "cp-unit" "fast" tests/cp/run.sh
  run_step "cp-context" "fast" tests/cp/run_ctx.sh
  run_step "cp-preempt" "fast" tests/cp/run_preempt.sh
  run_step "cp-vm" "fast" tests/cp/run_vm.sh
  run_step "cp-packet" "fast" tests/cp/run_pkt.sh
  run_step "cp-copy" "fast" tests/cp/run_copy.sh
  run_step "preempt-rtl" "fast" python3 tests/run_preempt_sim.py --sim "$SIM"
  run_step "preempt-ckpt-rtl" "fast" python3 tests/run_preempt_ckpt_sim.py --sim "$SIM"
  run_step "cpvm-rtl" "fast" python3 tests/run_cpvm_sim.py --sim "$SIM"
  run_step "packet-rtl" "fast" python3 tests/run_packet_sim.py --sim "$SIM"
  run_step "copy-rtl" "fast" python3 tests/run_copy_sim.py --sim "$SIM"
  run_step "copy-sg-rtl" "fast" python3 tests/run_copy_sg_sim.py --sim "$SIM"
  run_step "copy-fw-rtl" "fast" python3 tests/run_copy_fw_sim.py --sim "$SIM"
  run_step "dma-async-rtl" "fast" python3 tests/run_dma_async_sim.py --sim "$SIM"
  run_step "dma-mq-rtl" "fast" python3 tests/run_dma_mq_sim.py --sim "$SIM"
  run_step "a5d2-overlap-rtl" "fast" python3 tests/run_a5d2_overlap_sim.py --sim "$SIM"
  run_step "a1c-engines-rtl" "fast" python3 tests/run_a1c_engine_sim.py --sim "$SIM"
  run_step "mmu-unit" "fast" python3 tests/mmu/run_mmu.py
  run_step "shared-mmu-unit" "fast" python3 tests/shared_mmu/run_shared_mmu.py
  run_step "shared-mmu-rtl" "fast" python3 tests/run_shared_mmu_sim.py \
    --sim "$ROOT/build/obj_dir_shared/aurora_sim"
  run_step "rop-unit" "fast" python3 tests/rop/run_rop.py
  run_step "iommu-unit" "fast" python3 tests/iommu/run_iommu.py
  run_step "l1-unit" "fast" tests/l1/run.sh
  run_step "l1i-unit" "fast" tests/l1i/run.sh
  run_step "l2-unit" "fast" tests/l2/run.sh
  run_step "tmu-unit" "fast" tests/tmu/run.sh
  run_step "tex-kernel" "fast" python3 tests/run_tex_sim.py --sim "$SIM"
  run_step "smem-unit" "fast" python3 tests/atomics/run_smem.py
  run_step "perf" "fast" python3 tests/perf/run_perf_sim.py --sim "$SIM"

  # Generic Vulkan compute + LLVM compiler + RTL SimBackend.  The plain
  # matmul demo is ordinary SPIR-V compute, not cooperative matrix.
  if ensure_vulkan; then
    vulkan_test "vulkan-api" \
      '^(aisa_encoding|icd_lifetime|loader_enumeration|spirv_compiler|spirv2aisa_cli|spirv2aisa_rejects_unsupported)$'
    vulkan_test "llvm-compiler" '^llvm_compiler$'
    vulkan_test "vulkan-demo-vecadd" '^demo_vecadd$'
    vulkan_test "vulkan-demo-saxpy" '^demo_saxpy$'
    vulkan_test "vulkan-demo-matmul" '^demo_matmul$'
    vulkan_test "vulkan-demo-vecadd-sim" '^demo_vecadd_sim$'
    vulkan_test "vulkan-demo-saxpy-sim" '^demo_saxpy_sim$'
    vulkan_test "vulkan-demo-matmul-sim" '^demo_matmul_sim$'
    vulkan_test "sim-backend-unit" '^sim_backend_unit$'
    vulkan_test "vulkan-texture-sim" '^texture_sampling_sim$'
  else
    for t in vulkan-api llvm-compiler vulkan-demo-vecadd \
             vulkan-demo-saxpy vulkan-demo-matmul vulkan-demo-vecadd-sim \
             vulkan-demo-saxpy-sim vulkan-demo-matmul-sim sim-backend-unit \
             vulkan-texture-sim; do
      skip_step "$t" "fast" "Vulkan build unavailable"
    done
  fi
elif [ "$FAST" -ne 0 ] && [ "$STRICT" -ne 0 ]; then
  FAILURES=$((FAILURES + 1))
fi

# ------------------------------------------------------------------- slow tier
if [ "$SLOW" -ne 0 ] && [ -x "$SIM" ]; then
  run_step "triangle-rtl" "slow" python3 tests/graphics/run_triangle.py \
    --sim "$SIM" --max-cycles "$MAX_CYCLES"
  run_step "cube-rtl" "slow" python3 tests/graphics/run_cube.py --sim "$SIM"

  if ensure_vulkan; then
    # Full CTest run minus the LLM/MMA/coopmat entries.
    run_step "vulkan-ctest-full" "slow" env AURORA_SIM="$SIM" \
      ctest --test-dir "$ROOT/build/vulkan" --output-on-failure -j1 \
      -E '(llm|coopmat|mma)'
  else
    skip_step "vulkan-ctest-full" "slow" "Vulkan build unavailable"
  fi

  run_step "soc-build" "slow" "$ROOT/scripts/build_soc.sh"
  if [ -x "$ROOT/build/soc_obj/aurora_soc_sim" ]; then
    run_step "soc-vecadd" "slow" env SKIP_BUILD=1 "$ROOT/tests/soc/run_soc.sh"
    run_step "soc-mmu" "slow" env SKIP_BUILD=1 "$ROOT/tests/soc/run_soc.sh" --mmu
    run_step "soc-ring" "slow" env SKIP_BUILD=1 "$ROOT/tests/soc/run_soc.sh" --ring
    run_step "soc-ring-multi" "slow" env SKIP_BUILD=1 \
      "$ROOT/tests/soc/run_soc.sh" --ring-multi
    run_step "soc-triangle32" "slow" env SKIP_BUILD=1 \
      "$ROOT/tests/soc/run_soc.sh" --ring --triangle32
  else
    for t in soc-vecadd soc-mmu soc-ring soc-ring-multi soc-triangle32; do
      skip_step "$t" "slow" "SoC simulator build failed"
    done
  fi
fi

# --------------------------------------------------------------------- report
TOTAL_SECONDS=$(( $(date +%s) - START_TS ))
say ""
say "================ summary ================"
awk -F'\t' '{printf "%-28s %-6s %-5s cycles=%-12s %ss\n", $1, $2, $3, $4, $5}' \
  "$RESULTS"
say "total: $TOTAL_SECONDS s, failures=$FAILURES, skips=$SKIPS"

if [ -n "$REPORT" ]; then
  mkdir -p "$(dirname "$REPORT")"
  python3 "$ROOT/tests/sim_regression_report.py" \
    "$RESULTS" "$REPORT" "$TOTAL_SECONDS" "$FAILURES" "$SKIPS" "$SIM"
fi

if [ "$FAILURES" -ne 0 ]; then exit 1; fi
if [ "$STRICT" -ne 0 ] && [ "$SKIPS" -ne 0 ]; then
  say "STRICT: $SKIPS skipped step(s)"
  exit 1
fi
exit 0
