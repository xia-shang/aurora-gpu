#!/usr/bin/env bash
# Build and run the RV32I + Aurora GPU SoC simulation.
#
#   tests/soc/run_soc.sh             # vecadd firmware
#   tests/soc/run_soc.sh --triangle  # triangle firmware + PNG
#   tests/soc/run_soc.sh --triangle32
#   tests/soc/run_soc.sh --ring      # vecadd submitted through the command ring
#   tests/soc/run_soc.sh --ring-multi  # two hardware CP contexts, private page
#                                      # tables for the same VAs, fault isolation
#   tests/soc/run_soc.sh --ring-preempt # multi-context mid-grid preempt/restore
#   tests/soc/run_soc.sh --boot-mcu    # GPU MCU firmware boot/mailbox/CP owner
#   tests/soc/run_soc.sh --fault-mem   # scripted CPU/L2 ECC/scrub/coherence faults
#   tests/soc/run_soc.sh --fault-cp    # CP ring/descriptor/CU/CP-VM faults
#   tests/soc/run_soc.sh --fault-mcu   # MCU boot trap/mailbox/update faults
#   tests/soc/run_soc.sh --fault-dma   # async-DMA descriptor fault/isolation/reset
#   tests/soc/run_soc.sh --fault-iommu # MCU device-IOMMU self-test/fault/clear/reset
#   tests/soc/run_soc.sh --shared-reduce # legacy shared-memory barrier reduction
#   tests/soc/run_soc.sh --soak-board  # bounded CPU/GPU/DRAM UMA soak proxy
#   tests/soc/run_soc.sh --ring --triangle32  # DRAW through the command ring
#   tests/soc/run_soc.sh --mmu       # vecadd through Sv39 page tables + fault test
#   tests/soc/run_soc.sh --uma       # CPU+GPU vecadd in the DRAM/UMA aperture (G4.6)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

if [[ "${SKIP_BUILD:-0}" != "1" ]]; then
  "$ROOT/scripts/build_soc.sh"
fi

set +e
"$ROOT/build/soc_obj/aurora_soc_sim" \
  --max-cycles "${MAX_CYCLES:-60000000}" "$@"
rc=$?
set -e

for base in triangle triangle32; do
  if [ -f "$ROOT/build/soc/$base.ppm" ]; then
    python3 "$ROOT/tests/soc/ppm_to_png.py" \
      "$ROOT/build/soc/$base.ppm" "$ROOT/build/soc/$base.png" || true
  fi
done

exit "$rc"
