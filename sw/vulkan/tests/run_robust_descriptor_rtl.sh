#!/usr/bin/env bash
# Run the G5.4 robust/null-descriptor and image-array test on the RTL
# SimBackend.
#
#   run_robust_descriptor_rtl.sh <test-binary> <repo-root>
#
# Exits 0 on PASS, 1 on failure, and 77 (CTest SKIP_RETURN_CODE) when no
# simulator is available.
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
    echo "robust_descriptor_rtl: SKIP: no aurora_sim found" \
         "(set AURORA_SIM or build it with 'make sim')"
    exit 77
fi

WORK="$(mktemp -d "${TMPDIR:-/tmp}/aurora-robust-XXXXXX")"
trap 'rm -rf "$WORK"' EXIT
AURORA_ROBUST_DUMP="$WORK/host.dump" AURORA_VK_BACKEND=ref "$TEST"
host_rc=$?
if [ "$host_rc" -ne 0 ]; then
    echo "FAIL: robust_descriptor host reference exited $host_rc" >&2
    exit 1
fi
AURORA_ROBUST_DUMP="$WORK/rtl.dump" AURORA_VK_BACKEND=sim \
    AURORA_SIM="$SIM" "$TEST"
rc=$?
if [ "$rc" -ne 0 ]; then
    echo "FAIL: robust_descriptor_rtl exited $rc" >&2
    exit 1
fi
if ! cmp -s "$WORK/host.dump" "$WORK/rtl.dump"; then
    echo "FAIL: robust_descriptor host vs RTL dump differs" >&2
    ls -l "$WORK/host.dump" "$WORK/rtl.dump" >&2
    exit 1
fi
WORDS=$(( $(wc -c < "$WORK/rtl.dump") / 4 ))
echo "robust_descriptor_rtl: RefBackend vs RTL byte-identical ($WORDS words)"
exit 0
