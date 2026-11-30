#!/usr/bin/env bash
# sbt wrapper: keeps all caches inside the workspace. Usage: scripts/sbt.sh hw <cmd>
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/env.sh"
cd "$1"; shift
exec java $SBT_OPTS \
  -Duser.home="$HOME" \
  -Dsbt.boot.directory="$HOME/.sbt/boot" \
  -Dsbt.global.base="$HOME/.sbt/1.0" \
  -Dsbt.ivy.home="$HOME/.ivy2" \
  -jar "$ROOT/.tools/sbt/bin/sbt-launch.jar" "$@"
