#!/usr/bin/env bash
# Run one Vulkan compute demo through the loader on the Verilator/RTL backend.
#
#   run_sim.sh <demo-binary> <shader.spv> <build-dir> <repo-root> <vecadd|saxpy|matmul>
#
# Exits 0 on PASS, 1 on failure, and 77 (CTest SKIP_RETURN_CODE) when no
# simulator is available, so a plain `cmake --build` + `ctest` without an RTL
# build still passes.  The simulator is resolved from AURORA_SIM, then
# <repo-root>/build/obj_dir/aurora_sim, then $PWD/build/obj_dir/aurora_sim.
set -uo pipefail

if [ "$#" -ne 5 ]; then
    echo "usage: $0 <demo-binary> <shader.spv> <build-dir> <repo-root> <vecadd|saxpy|matmul>" >&2
    exit 2
fi

DEMO="$1"
SHADER="$2"
BUILD="$3"
REPO="$4"
MODE="$5"

MANIFEST="$BUILD/aurora_icd.x86_64.json"
if [ ! -x "$DEMO" ]; then
    echo "FAIL: demo binary '$DEMO' is missing" >&2
    exit 1
fi
if [ ! -f "$SHADER" ]; then
    echo "FAIL: shader '$SHADER' is missing" >&2
    exit 1
fi
if [ ! -f "$MANIFEST" ]; then
    echo "FAIL: ICD manifest '$MANIFEST' is missing" >&2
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
    echo "demo_${MODE}_sim: SKIP: no aurora_sim found" \
         "(set AURORA_SIM or build it with 'make sim')"
    exit 77
fi

LOG="$BUILD/sim-${MODE}.log"
ARGS=("$SHADER")
if [ "$MODE" = "saxpy" ]; then
    ARGS+=("saxpy")
elif [ "$MODE" = "matmul" ]; then
    ARGS+=("matmul")
fi

echo "== Vulkan ${MODE} on the RTL simulator =="
echo "simulator: $SIM"
AURORA_VK_BACKEND=sim \
AURORA_SIM="$SIM" \
VK_ICD_FILENAMES="$MANIFEST" \
VK_LOADER_DEBUG="${VK_LOADER_DEBUG:-error}" \
    "$DEMO" "${ARGS[@]}" >"$LOG" 2>&1
rc=$?
cat "$LOG"
if [ "$rc" -ne 0 ]; then
    echo "FAIL: demo exited $rc (log: $LOG)" >&2
    exit 1
fi

if ! grep -q "physical device: Aurora GPU (AISA SimBackend)" "$LOG"; then
    echo "FAIL: the demo did not report the SimBackend physical device" >&2
    exit 1
fi

if [ "$MODE" = "saxpy" ]; then
    EXPECT="phase 1 saxpy loop: PASS (1024 elements"
elif [ "$MODE" = "matmul" ]; then
    EXPECT="phase 1 matmul: PASS (256 elements"
else
    EXPECT="phase 1 vecadd: PASS (1024 elements"
fi
if ! grep -qF "$EXPECT" "$LOG"; then
    echo "FAIL: expected '$EXPECT' in the demo output" >&2
    exit 1
fi
if ! grep -q "demo: PASS" "$LOG"; then
    echo "FAIL: the demo did not report overall PASS" >&2
    exit 1
fi

CYCLES="$(grep -o 'cycles=[0-9]*' "$LOG" | tail -n 1 | cut -d= -f2)"
if [ -z "$CYCLES" ]; then
    echo "FAIL: the simulator did not report a cycle count (log: $LOG)" >&2
    exit 1
fi
echo "PASS: ${MODE} verified 1024/1024 elements on the RTL simulator," \
     "cycles=${CYCLES} (log: $LOG)"
exit 0
