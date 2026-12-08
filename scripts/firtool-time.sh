#!/usr/bin/env bash
# firtool timing wrapper for the block-elaboration measurements.
#
# `CHISEL_FIRTOOL_PATH` names a *directory* that must contain a `firtool`
# executable, so link this script into one:
#
#   mkdir -p build/firtool-wrapper
#   ln -sf ../../scripts/firtool-time.sh build/firtool-wrapper/firtool
#   CHISEL_FIRTOOL_PATH=$PWD/build/firtool-wrapper \
#     scripts/build_blocks.sh all --force
#
# Each invocation appends one line to `$AURORA_FIRTOOL_LOG`
# (default `build/firtool-times.log`):
#
#   <epoch-start> <wall-seconds> <peak-rss-kib> <argc>
#
# The `argc` field distinguishes the resolver's `--version` probe (1 argument)
# from a real elaboration run. Peak RSS is the firtool process's own maximum
# resident set, not the JVM's. See docs/20-block-elaboration.md §4.2.
set -uo pipefail

ROOT="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.." && pwd)"
REAL="${AURORA_REAL_FIRTOOL:-$ROOT/.tools/cache/llvm-firtool/1.62.1/bin/firtool}"
LOG="${AURORA_FIRTOOL_LOG:-$ROOT/build/firtool-times.log}"

if [[ ! -x "$REAL" ]]; then
  echo "firtool-time.sh: no firtool at $REAL" >&2
  exit 127
fi
mkdir -p "$(dirname "$LOG")"
/usr/bin/time -f "$(date +%s) %e %M $#" -a -o "$LOG" "$REAL" "$@"
