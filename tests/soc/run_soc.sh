#!/usr/bin/env bash
# Build and run the RV32I + Aurora GPU SoC simulation.
#
#   tests/soc/run_soc.sh             # vecadd firmware
#   tests/soc/run_soc.sh --triangle  # triangle firmware + PNG
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

"$ROOT/scripts/build_soc.sh"

set +e
"$ROOT/build/soc_obj/aurora_soc_sim" \
  --max-cycles "${MAX_CYCLES:-60000000}" "$@"
rc=$?
set -e

if [[ " $* " == *" --triangle "* ]] && [ -f "$ROOT/build/soc/triangle.ppm" ]; then
  python3 "$ROOT/tests/soc/ppm_to_png.py" \
    "$ROOT/build/soc/triangle.ppm" "$ROOT/build/soc/triangle.png" || true
fi

exit "$rc"
