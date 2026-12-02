#!/usr/bin/env bash
# Fast host-side check of the AISA interpreter used by the gem5 device.
#
# This compiles aurora_isa.cc without gem5 and compares the same golden vectors
# used by the arch gate.  It is a development aid / pre-check, not a substitute
# for gem5: the arch gate remains the required evidence for ISA changes.
#
# Usage: thirdparty/aurora-gem5/tests/run_isa_test.sh
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
AURORA="$(cd "$HERE/.." && pwd)"
ROOT="$(cd "$AURORA/../.." && pwd)"
OUT="${OUTDIR:-$ROOT/build/gem5}/isa_debug"
BIN="${OUTDIR:-$ROOT/build/gem5}/aurora_isa_test"

if ! command -v g++ >/dev/null 2>&1; then
    echo "SKIP: g++ not available" >&2
    exit 0
fi
mkdir -p "$OUT"
PYTHONPATH="$ROOT/sw" python3 "$HERE/gen_gate_vectors.py" \
    --out "$OUT/gate_vectors.h" --dump "$OUT" >/dev/null

g++ -std=c++20 -O2 -I"$AURORA/src" \
    "$AURORA/src/dev/aurora/aurora_isa.cc" \
    "$HERE/aurora_isa_test.cc" -o "$BIN"

failed=0
for meta in "$OUT"/*.meta; do
    name="$(basename "$meta" .meta)"
    read -r data_base gold_base grid block data_bytes gold_bytes < "$meta"
    if ! "$BIN" "$OUT/$name.code" "$OUT/$name.data" "$OUT/$name.gold" \
        "$data_base" "$gold_base" "$grid" "$block" \
        "$data_bytes" "$gold_bytes"; then
        failed=$((failed + 1))
    fi
done

if [[ $failed -ne 0 ]]; then
    echo "FAIL: $failed interpreter vector(s)" >&2
    exit 1
fi
echo "PASS: AISA interpreter matched all golden vectors"
