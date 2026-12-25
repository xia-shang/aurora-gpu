#!/usr/bin/env bash
# CMake/Verilator compiler launcher backed by a workspace-local sccache.
#
# sccache's cache key includes compiler command-line paths. Builds in git
# worktrees and separate build directories otherwise miss each other's cache
# entries even when source content is identical. Normalize every absolute path
# under this worktree to the stable `.aurora-root/...` spelling, with a local
# `.aurora-root` symlink back to the worktree root, so the compiler still reads
# the exact same files while sccache sees one path-independent command line.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
MAIN_ROOT="$ROOT"
if [[ -d "$ROOT/.tools" ]]; then
  TOOLS_REAL="$(cd "$ROOT/.tools" && pwd -P)"
  MAIN_ROOT="$(dirname "$TOOLS_REAL")"
  SCCACHE_DIR="${SCCACHE_DIR:-$TOOLS_REAL/sccache}"
else
  SCCACHE_DIR="${SCCACHE_DIR:-$ROOT/.tools/sccache}"
fi
export SCCACHE_DIR
export SCCACHE_CACHE_SIZE="${SCCACHE_CACHE_SIZE:-5G}"

# Stable relative root used in normalized command lines. The symlink in the
# worktree root lets tests and compilers resolve `.aurora-root/...` from either
# the source root or the CMake/Verilator build directory.
if [[ -d "$ROOT" ]]; then
  ln -sfn "$ROOT" "$ROOT/.aurora-root" 2>/dev/null || true
  if [[ -w "$PWD" ]]; then
    ln -sfn "$ROOT" "$PWD/.aurora-root" 2>/dev/null || true
  fi
fi

# Verilator generates a precompiled header and compiles every object with
# -include <generated>.pch; direct-mode sccache does not notice header changes
# behind such an include, so hash every generated header as an extra input.
# This makes the Verilator object cache safe across worktrees/builds while
# still allowing content-identical objects to hit the cache.
verilator_pch=0
prev_arg=""
for arg in "$@"; do
  if [[ "$prev_arg" == "-include" ]]; then
    if [[ ! -e "$arg" && -f "${arg}.gch" && -f "${arg%.*}" ]]; then
      # GCC resolves <name>.gch next to an existing <name> header, but its
      # preprocessor pass (-E, used by sccache dependency scanning) ignores
      # PCH files. Expose the textual header under the .fast/.slow name so
      # sccache can preprocess and still let GCC use the sibling .gch.
      ln -sfn "$(basename "${arg%.*}")" "$arg" 2>/dev/null || true
    fi
  fi
  prev_arg="$arg"
done
for arg in "$@"; do
  if [[ "$arg" == *"__pch.h"* ]]; then
    verilator_pch=1
  fi
done
if (( verilator_pch )); then
  shopt -s nullglob
  extra_headers=( "$PWD"/*.h )
  shopt -u nullglob
  if (( ${#extra_headers[@]} > 0 )); then
    extra_list="$(IFS=:; printf '%s' "${extra_headers[*]}")"
    if [[ -n "${SCCACHE_EXTRAFILES:-}" ]]; then
      export SCCACHE_EXTRAFILES="${SCCACHE_EXTRAFILES}:$extra_list"
    else
      export SCCACHE_EXTRAFILES="$extra_list"
    fi
  fi
fi

args=()
for arg in "$@"; do
  # Runtime path macros are compiled into binaries and may be used from an
  # arbitrary working directory. Only normalize the test shader dir macro
  # when it lives under <worktree>/build (tests run from the worktree root or
  # build directory where .aurora-root exists there), and leave all other -D
  # values untouched.
  if [[ "$arg" == -D* ]]; then
    if [[ "$arg" == -DAURORA_SPV_DIR=* && "$arg" == *"$ROOT/build/"* ]]; then
      arg="${arg//"$ROOT/build/"/.aurora-root/build/}"
    fi
    args+=("$arg")
    continue
  fi
  arg="${arg//"$ROOT"/.aurora-root}"
  if [[ "$MAIN_ROOT" != "$ROOT" ]]; then
    arg="${arg//"$MAIN_ROOT/.tools"/.aurora-root/.tools}"
  fi
  args+=("$arg")
done

exec /usr/bin/sccache "${args[@]}"
