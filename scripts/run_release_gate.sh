#!/usr/bin/env bash
# Aurora G8.1 release/verification gate entry point.
#
#   scripts/run_release_gate.sh                     # existing artifacts, no builds
#   scripts/run_release_gate.sh --run-stale         # also execute stale rows (still SKIP)
#   scripts/run_release_gate.sh --strict            # release policy: no SKIP allowed
#
# The default run never rebuilds.  It runs the G0 matrix on the rows whose
# artifacts exist (or reuses --g0-manifest), adds the release-only rows
# (including the required RTL triangle/cube/TMU graphics rows), and writes
# build/release/<UTC timestamp>/manifest.json.  Stale artifacts are SKIPs, not
# passes.  Legacy tensor/LLM/MMA rows are listed but not scored.
# See docs/17-release-gate.md.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Expose the pinned toolchain when the worktree has no .tools of its own.  The
# release driver also accepts --tools-dir for an explicit location.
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

exec python3 "$ROOT/scripts/release_gate.py" "$@"
