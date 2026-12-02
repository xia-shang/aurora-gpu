#!/usr/bin/env bash
# Convenience wrapper: bazel run //thirdparty/gem5:smoke [-- --strict]
set -euo pipefail
ROOT="${BUILD_WORKSPACE_DIRECTORY:-$(pwd)}"
exec "$ROOT/gem5/tests/run_gem5.sh" "$@"
