#!/usr/bin/env bash
# Aurora G0.2 gate matrix entry point.
#
#   scripts/run_g0_gate.sh                     # use existing build artifacts
#   scripts/run_g0_gate.sh --allow-missing-heavy
#   scripts/run_g0_gate.sh --build             # serial rebuild first (JOBS=2)
#   scripts/run_g0_gate.sh --skip-slow         # skip the two ~15 min RTL demos
#   scripts/run_g0_gate.sh --strict            # any SKIP fails the run
#
# The script never rebuilds by default.  It writes
# build/g0/<UTC timestamp>/manifest.json plus one log per step, and exits 0
# only when the manifest verdict is PASS.  See docs/15-g0-baseline.md.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Expose the pinned toolchain when it is present without overriding the user's
# HOME or sbt caches.  A normal system toolchain is still usable.
if [[ -d "$ROOT/.tools" ]]; then
    if [[ -x "$ROOT/.tools/root/usr/lib/jvm/java-21-openjdk-amd64/bin/java" ]]; then
        export JAVA_HOME="$ROOT/.tools/root/usr/lib/jvm/java-21-openjdk-amd64"
        export PATH="$JAVA_HOME/bin:$PATH"
    fi
    if [[ -d "$ROOT/.tools/root/usr/share/verilator" ]]; then
        export VERILATOR_ROOT="$ROOT/.tools/root/usr/share/verilator"
    fi
    export PATH="$ROOT/.tools/riscv/usr/bin:$ROOT/.tools/root/usr/bin:$ROOT/.tools/root/usr/share/verilator/bin:$ROOT/.tools/sbt/bin:$ROOT/.tools/bazel:$PATH"
fi

exec python3 "$ROOT/scripts/g0_gate.py" "$@"
