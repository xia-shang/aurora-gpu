#!/usr/bin/env bash
# Build and run the A3.4a standalone multi-scheduler warp shell bench for the
# 2-scheduler round-robin, 4-scheduler round-robin and 2-scheduler GTO
# configurations. Each configuration elaborates WarpSchedulerShell into its
# own directory and compiles the directed/randomized Verilator bench.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$ROOT/scripts/env.sh"
cd "$ROOT"

ulimit -v "${AURORA_VMEM_KB:-28000000}" 2>/dev/null || true
COMMON=(-Wno-fatal -Wno-WIDTH -Wno-UNOPTFLAT -Wno-CASEINCOMPLETE
        -Wno-UNUSEDSIGNAL -Wno-LATCH -Wno-MULTIDRIVEN -Wno-INFINITELOOP)
JOBS="${JOBS:-2}"

run_cfg() {
  local s="$1" gto="$2" tag="$3"
  local rtl_rel="build/rtl-sched-shell-$tag"
  local obj_dir="$ROOT/build/sched_shell_obj_$tag"
  local rtl="$ROOT/hw/$rtl_rel/WarpSchedulerShell.sv"
  if [[ "${SKIP_RTL:-0}" != "1" || ! -f "$rtl" ]]; then
    AURORA_SCHEDULERS="$s" AURORA_GTO="$gto" AURORA_SHELL_WARPS=4 \
      "$ROOT/scripts/sbt.sh" hw "runMain aurora.SchedShellGen $rtl_rel"
  fi
  mkdir -p "$obj_dir"
  verilator --cc --exe --build -O1 -j "$JOBS" \
    --top-module WarpSchedulerShell \
    -Mdir "$obj_dir" -o sched_shell_tb "${COMMON[@]}" \
    -CFLAGS "-DMSCHED_S=$s -DMSCHED_GTO=$gto" \
    "$rtl" "$ROOT/tests/sched/sched_shell_tb.cpp"
  "$obj_dir/sched_shell_tb" "$@"
}

run_cfg 2 0 s2rr
run_cfg 4 0 s4rr
run_cfg 2 1 s2gto
run_cfg 4 1 s4gto
