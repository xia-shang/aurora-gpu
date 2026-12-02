#!/usr/bin/env bash
# Runs the libaurora simulator integration test under Bazel.
#
# The upstream test exits 77 when no simulator or assembled vecadd image is
# available. Bazel has no SKIP return code, so map 77 (and a missing
# environment) to success with an explicit SKIP line.
set -euo pipefail

BIN="$1"

if [[ -z "${AURORA_SIM:-}" || -z "${AURORA_VECADD_BIN:-}" ]]; then
    echo "SKIP: set AURORA_SIM and AURORA_VECADD_BIN to run the simulator test"
    exit 0
fi

set +e
"$BIN"
rc=$?
set -e

if [[ $rc -eq 77 ]]; then
    echo "SKIP: test_vecadd reported unavailable simulator/backend"
    exit 0
fi
exit "$rc"
