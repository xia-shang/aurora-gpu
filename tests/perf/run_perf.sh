#!/usr/bin/env bash
# End-to-end perf-trace test: vecadd + triangle with the Verilator model, then
# the aurora-prof analyzer. Requires scripts/build_sim.sh first.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
exec python3 tests/perf/run_perf_sim.py "$@"
