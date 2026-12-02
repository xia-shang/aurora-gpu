#!/usr/bin/env bash
# Run the pinned Bazel without polluting $HOME.
#
#   scripts/bazel.sh build //sw/libaurora/...
#   scripts/bazel.sh test  //sw/libaurora/...
#
# Equivalent to putting .tools/bazel on PATH and sourcing scripts/env.sh, but
# self-contained enough to use from any shell.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="$ROOT/.tools/bazel"
BAZEL="${BAZEL:-$DEST/bazel}"

if [[ ! -x "$BAZEL" ]]; then
    echo "error: $BAZEL is missing; run scripts/fetch-bazel.sh" >&2
    exit 127
fi

mkdir -p "$DEST/cache" "$DEST/root"
exec "$BAZEL" "$@"
