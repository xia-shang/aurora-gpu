#!/usr/bin/env bash
# Source this before building. It expects the local toolchain under .tools/
# (see scripts/bootstrap-toolchain.sh). Everything stays inside the repo.
export AURORA_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export JAVA_HOME="$AURORA_ROOT/.tools/root/usr/lib/jvm/java-21-openjdk-amd64"
export PATH="$JAVA_HOME/bin:$AURORA_ROOT/.tools/sbt/bin:$AURORA_ROOT/.tools/root/usr/bin:$AURORA_ROOT/.tools/root/usr/share/verilator/bin:$PATH"
export VERILATOR_ROOT="$AURORA_ROOT/.tools/root/usr/share/verilator"
export HOME="$AURORA_ROOT/.tools/home"
# Keep the sbt server socket path short: a deep worktree path plus
# `.sbt/sbt-socket-.../sbt-load.sock` exceeds the Unix-domain socket limit.
# The cksum keeps separate worktrees from sharing a socket directory.
AURORA_RUNTIME_TAG="$(printf '%s' "$AURORA_ROOT" | cksum | awk '{print $1}')"
export XDG_RUNTIME_DIR="${AURORA_XDG_RUNTIME_DIR:-/tmp/aurora-run-$AURORA_RUNTIME_TAG}"
export XDG_CACHE_HOME="$AURORA_ROOT/.tools/cache"
export COURSIER_CACHE="$AURORA_ROOT/.tools/coursier"
export JAVA_TOOL_OPTIONS="-Djavax.net.ssl.trustStore=$JAVA_HOME/lib/security/cacerts -Djavax.net.ssl.trustStorePassword=changeit"
export SBT_OPTS="-Dsbt.global.base=$AURORA_ROOT/.tools/sbt-base -Dsbt.boot.directory=$AURORA_ROOT/.tools/sbt-boot -Dsbt.ivy.home=$HOME/.ivy2 -Xmx4G -Xss32m"
export PYTHONPATH="$AURORA_ROOT/sw:$AURORA_ROOT/tests"
mkdir -p "$HOME" "$COURSIER_CACHE" "$XDG_RUNTIME_DIR"
