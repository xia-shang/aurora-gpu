#!/usr/bin/env bash
# Build (incrementally) the fast and wide shader-cluster models and run the
# A3 kernel-corpus differential/throughput test.
#
#   tests/cluster/run.sh                 # build both models if stale, run test
#   SKIP_BUILD=1 tests/cluster/run.sh    # only run the test on existing models
#   tests/cluster/run.sh --max-cycles 1000000
#
# The fast model stays build/obj_dir/aurora_sim (1 CU x 2 warps).
# The wide model is AURORA_WIDE_SIM=1 -> build/obj_dir_wide/aurora_sim
# (2 CUs in one cluster x 4 wave32 streams, 4 LSU slots).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$ROOT/scripts/env.sh"
cd "$ROOT"

ulimit -v "${AURORA_VMEM_KB:-28000000}" 2>/dev/null || true
if [[ "${SKIP_BUILD:-0}" != "1" ]]; then
  scripts/build_sim.sh
  AURORA_WIDE_SIM=1 scripts/build_sim.sh
fi

exec python3 "$ROOT/tests/run_cluster_sim.py" \
  --fast-sim "$ROOT/build/obj_dir/aurora_sim" \
  --wide-sim "$ROOT/build/obj_dir_wide/aurora_sim" "$@"
