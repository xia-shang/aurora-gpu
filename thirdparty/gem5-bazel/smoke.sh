#!/usr/bin/env bash
# Convenience wrapper: bazel run //thirdparty/gem5-bazel:smoke [-- --strict]
set -euo pipefail
ROOT="${BUILD_WORKSPACE_DIRECTORY:-$(pwd)}"
exec "$ROOT/thirdparty/aurora-gem5/tests/run_gem5.sh" "$@"
