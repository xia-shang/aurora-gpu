#!/usr/bin/env bash
# Run the ICD storage-image test on the RTL SimBackend.
#
#   run_storage_images_rtl.sh <test-binary> <repo-root>
#
# Exits 0 on PASS, 1 on failure, and 77 (CTest SKIP_RETURN_CODE) when no
# simulator is available, so a host-only build still passes.
set -uo pipefail

if [ "$#" -ne 2 ]; then
    echo "usage: $0 <test-binary> <repo-root>" >&2
    exit 2
fi
TEST="$1"
REPO="$2"

if [ ! -x "$TEST" ]; then
    echo "FAIL: test binary '$TEST' is missing" >&2
    exit 1
fi

SIM="${AURORA_SIM:-}"
if [ -z "$SIM" ]; then
    for candidate in "$REPO/build/obj_dir/aurora_sim" \
                     "$PWD/build/obj_dir/aurora_sim"; do
        if [ -x "$candidate" ]; then
            SIM="$candidate"
            break
        fi
    done
fi
if [ -z "$SIM" ] || [ ! -x "$SIM" ]; then
    echo "storage_images_rtl: SKIP: no aurora_sim found" \
         "(set AURORA_SIM or build it with 'make sim')"
    exit 77
fi

AURORA_VK_BACKEND=sim AURORA_SIM="$SIM" "$TEST"
rc=$?
if [ "$rc" -ne 0 ]; then
    echo "FAIL: storage_images_rtl exited $rc" >&2
    exit 1
fi
exit 0
