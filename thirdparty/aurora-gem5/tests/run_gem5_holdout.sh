#!/usr/bin/env bash
# Aurora gem5 calibrated-timing held-out validation.
#
# Runs the held-out kernels (holdout_* in sw/aurora_asm/golden.py, not used
# to fit g8timing-v1) through:
#
#   1. the reference emulator, via the architecture-gate golden source;
#   2. the native gem5 model with --gpu-timing calibrated, for modeled cycles;
#   3. the RTL Verilator simulator with --perf, for the measured
#      sm__cycles_active counter (never the host-visible cycles= line).
#
# The per-kernel errors are graded PASS/WARN/FAIL by holdout_report.py; the
# default bands are +/-10% (regression band) and +/-15% (V3 exit target).
# A kernel above the V3 target is a model defect and is reported as FAIL.
#
# The default RTL binary is the prebuilt snapshot used by timing_baseline.json.
# A fresh build from the current sources changes sm__cycles_active; pass
# --sim PATH to measure it (the drift is recorded in holdout_baseline.json).
#
# Missing binaries:
#   * gem5 / RISC-V toolchain absent -> SKIP (STRICT=1 turns it into FAIL);
#   * RTL simulator absent          -> SKIP unless --baseline is given.
#
# Usage:
#   thirdparty/aurora-gem5/tests/run_gem5_holdout.sh [options]
#
# Options:
#   --strict            turn SKIP into a failure
#   --pass N            PASS band in percent (default 10)
#   --warn N            WARN/FAIL boundary in percent (default 15)
#   --sim PATH          RTL simulator (default $ROOT/build/obj_dir/aurora_sim)
#   --baseline FILE     use a recorded RTL JSON instead of running the sim
#   --no-json           do not write report.json
#
# Environment:
#   GEM5_OPT, RISCV, OUTDIR, AURORA_SIM, STRICT
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=./common.sh
source "$HERE/common.sh"

PASS_BOUND=10.0
WARN_BOUND=15.0
BASELINE=""
WRITE_JSON=1
while [[ $# -gt 0 ]]; do
    case "$1" in
        --strict|-s) STRICT=1 ;;
        --pass) PASS_BOUND="$2"; shift ;;
        --pass=*) PASS_BOUND="${1#*=}" ;;
        --warn) WARN_BOUND="$2"; shift ;;
        --warn=*) WARN_BOUND="${1#*=}" ;;
        --sim) AURORA_SIM="$2"; shift ;;
        --sim=*) AURORA_SIM="${1#*=}" ;;
        --baseline) BASELINE="$2"; shift ;;
        --baseline=*) BASELINE="${1#*=}" ;;
        --no-json) WRITE_JSON=0 ;;
        *) echo "error: unknown argument $1" >&2; exit 2 ;;
    esac
    shift
done

require_gem5
require_toolchain
if [[ -n "$BASELINE" ]]; then
    if [[ ! -f "$BASELINE" ]]; then
        echo "error: baseline JSON not found: $BASELINE" >&2
        exit 2
    fi
else
    require_sim
fi

mkdir -p "$OUTDIR"
echo "== building gem5 held-out timing firmware =="
make -C "$AURORA/firmware" holdout RISCV="$RISCV"

HOLDOUT_DIR="$ROOT/build/gem5/holdout"
OUT="$OUTDIR/holdout-run"
rm -rf "$OUT"
mkdir -p "$OUT"

echo "== running gem5: calibrated timing on the held-out set =="
set +e
timeout 1800 "$GEM5_OPT" --outdir="$OUT" \
    "$AURORA/configs/aurora_fs.py" \
    --firmware "$ROOT/build/gem5/holdout_firmware.elf" \
    --cpu timing --caches \
    --gpu-cus 1 --gpu-warps 4 \
    --gpu-cycle 1ns \
    --gpu-timing calibrated \
    --stats \
    --max-ticks 20000000000 \
    2>&1 | tee "$OUT/run.log"
rc=${PIPESTATUS[0]}
set -e

if [[ $rc -ne 0 ]]; then
    echo "FAIL: gem5 exited $rc (see $OUT/run.log)" >&2
    exit 1
fi
if ! grep -q "TIMING PASS all" "$OUT/run.log"; then
    echo "FAIL: held-out firmware did not complete every kernel" >&2
    grep -E "TIMING (FAIL|TIMEOUT)" "$OUT/run.log" >&2 || true
    exit 1
fi

if [[ -n "$BASELINE" ]]; then
    RTL_JSON="$BASELINE"
    echo "== RTL reference: recorded baseline $BASELINE =="
else
    echo "== measuring RTL sm__cycles_active with $AURORA_SIM =="
    : > "$OUT/rtl.tsv"
    while IFS=$'\t' read -r name grid block gold_base gold_bytes; do
        [[ -z "$name" ]] && continue
        img="$HOLDOUT_DIR/images/$name.img"
        gold="$HOLDOUT_DIR/gold/$name.gold"
        if [[ ! -f "$img" ]]; then
            echo "FAIL: missing RTL image $img" >&2
            exit 1
        fi
        if [[ ! -f "$gold" ]]; then
            echo "FAIL: missing emulator gold $gold" >&2
            exit 1
        fi
        set +e
        timeout 900 "$AURORA_SIM" --image "$img" --grid "$grid" \
            --block "$block" --perf \
            --dump "$OUT/rtl-$name.dump" --dump-addr "$gold_base" \
            --dump-size "$gold_bytes" > "$OUT/rtl-$name.log" 2>&1
        rtl_rc=$?
        set -e
        if [[ $rtl_rc -ne 0 ]]; then
            echo "FAIL: aurora_sim exited $rtl_rc for $name " \
                 "(see $OUT/rtl-$name.log)" >&2
            exit 1
        fi
        if ! grep -Eq 'status=0x2([^0-9a-fA-F]|$)' "$OUT/rtl-$name.log"; then
            echo "FAIL: $name did not complete (see $OUT/rtl-$name.log)" >&2
            exit 1
        fi
        if ! cmp -s "$OUT/rtl-$name.dump" "$gold"; then
            echo "FAIL: $name result window differs from the emulator gold" >&2
            exit 1
        fi
        active=$(sed -nE 's/.*perf:.*sm_active=([0-9]+).*/\1/p' \
                 "$OUT/rtl-$name.log" | head -1)
        grid_cycles=$(sed -nE 's/.*perf:.*grid_cycles=([0-9]+).*/\1/p' \
                      "$OUT/rtl-$name.log" | head -1)
        total=$(sed -nE 's/^cycles=([0-9]+).*/\1/p' \
                "$OUT/rtl-$name.log" | head -1)
        if [[ -z "$active" || -z "$grid_cycles" || -z "$total" ]]; then
            echo "FAIL: could not parse RTL counters for $name" >&2
            exit 1
        fi
        printf '%s\t%s\t%s\t%s\n' "$name" "$active" "$grid_cycles" "$total" \
            >> "$OUT/rtl.tsv"
        echo "  $name sm_active=$active grid_cycles=$grid_cycles cycles=$total"
    done < <(python3 - "$HOLDOUT_DIR/vectors.json" <<'PY'
import json
import sys

data = json.load(open(sys.argv[1], encoding="utf-8"))
for kernel in data["kernels"]:
    print("%s\t%d\t%d\t%d\t%d" % (
        kernel["name"], kernel["grid"], kernel["block"],
        kernel["gold_base"], kernel["gold_bytes"]))
PY
)
    RTL_JSON="$OUT/rtl.json"
    python3 - "$OUT/rtl.tsv" "$RTL_JSON" "$AURORA_SIM" <<'PY'
import json
import sys

tsv, out, sim = sys.argv[1:4]
kernels = {}
for line in open(tsv, encoding="utf-8"):
    name, active, grid, total = line.rstrip("\n").split("\t")
    kernels[name] = {
        "rtl_active_cycles": int(active),
        "rtl_grid_cycles": int(grid),
        "rtl_total_cycles": int(total),
    }
json.dump({"sim": sim, "counter": "sm__cycles_active",
           "kernels": kernels}, open(out, "w", encoding="utf-8"), indent=2)
open(out, "a", encoding="utf-8").write("\n")
PY
fi

echo "== held-out validation table =="
report_args=("$OUT/run.log" --rtl "$RTL_JSON" --pass "$PASS_BOUND" \
             --warn "$WARN_BOUND")
if [[ $WRITE_JSON == 1 ]]; then
    report_args+=(--json-out "$OUT/report.json")
fi
set +e
python3 "$AURORA/tests/holdout_report.py" "${report_args[@]}"
report_rc=$?
set -e

echo "== gem5 device timing stats =="
grep -E "auroraGPU\.(launches|workgroups|warpInstructions|modeledCycles|memoryStallCycles|gem5MissCycles|globalLineOps|sharedLineOps)" \
    "$OUT/stats.txt" || true

echo "      log: $OUT/run.log  stats: $OUT/stats.txt  report: ${RTL_JSON}"
exit $report_rc
