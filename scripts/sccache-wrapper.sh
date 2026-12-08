#!/bin/sh
# CMake compiler launcher: keep sccache's cache inside the workspace (the
# sandbox may make ~/.cache read-only).
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export SCCACHE_DIR="${SCCACHE_DIR:-$ROOT/.tools/sccache}"
export SCCACHE_CACHE_SIZE="${SCCACHE_CACHE_SIZE:-5G}"
exec /usr/bin/sccache "$@"
