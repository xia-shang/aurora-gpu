#!/bin/sh
# Run the vecadd demo through the opt-in LLVM compiler path.
#
#   run_llvm_demo.sh <aurora_vk_demo> <vecadd.spv> <icd.json>
#
# Exits 77 (CTest SKIP) when no LLVM `opt` binary can be found, so a checkout
# without the pinned toolchain stays green.  Nothing is downloaded here.
set -eu

if [ "$#" -lt 3 ]; then
    echo "usage: $0 <aurora_vk_demo> <shader.spv> <icd.json>" >&2
    exit 2
fi
demo=$1
spv=$2
icd=$3
shift 3

if [ -n "${AURORA_LLVM_OPT:-}" ] && [ -x "${AURORA_LLVM_OPT}" ]; then
    :
elif [ -n "${AURORA_LLVM_DIR:-}" ] && [ -x "${AURORA_LLVM_DIR}/bin/opt" ]; then
    AURORA_LLVM_OPT="${AURORA_LLVM_DIR}/bin/opt"
elif command -v opt >/dev/null 2>&1; then
    AURORA_LLVM_OPT=$(command -v opt)
else
    echo "SKIP: no LLVM opt found (run sw/vulkan/scripts/fetch-llvm.sh)" >&2
    exit 77
fi
export AURORA_LLVM_OPT
export AURORA_VK_COMPILER=llvm
export VK_ICD_FILENAMES="$icd"
export VK_LOADER_DEBUG=error
exec "$demo" "$spv" "$@"
