#!/usr/bin/env bash
# Build the RV32I + Aurora SoC Verilator simulator and the bare-metal firmware.
#
# Prerequisites:
#   - the self-contained Chisel/Verilator toolchain (scripts/bootstrap-toolchain.sh)
#   - the rootless RISC-V toolchain under .tools/riscv (see docs/soc.md)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/env.sh"

echo "[soc] building firmware"
make -C "$ROOT/sw/soc" RISCV="$ROOT/.tools/riscv/usr/bin"

echo "[soc] elaborating AuroraSoC"
"$ROOT/scripts/sbt.sh" hw "runMain aurora.SoCGen build/rtl-soc"

echo "[soc] building Verilator model"
# The 4-way-L2 SoC model defeats Verilator 5.032's -O1 optimizer: the pass does
# not finish in 5+ minutes with no output, while -O0 emits the same model in
# well under a minute. -O0 only affects model-build time, not behaviour.
# Override with VERILATOR_OPT=-O1 when investigating that optimizer.
VERILATOR_OPT="${VERILATOR_OPT:--O0}"
mkdir -p "$ROOT/build"
verilator --cc --exe --build "$VERILATOR_OPT" -j "${JOBS:-8}" \
  --top-module AuroraSoC \
  -Mdir "$ROOT/build/soc_obj" \
  -o aurora_soc_sim \
  -CFLAGS -O0 \
  -Wno-fatal -Wno-WIDTH -Wno-UNOPTFLAT -Wno-CASEINCOMPLETE \
  -Wno-UNUSEDSIGNAL -Wno-LATCH -Wno-MULTIDRIVEN -Wno-INFINITELOOP \
  "$ROOT/hw/build/rtl-soc/AuroraSoC.sv" \
  "$ROOT/hw/rtl/l2_state_array.sv" \
  "$ROOT/thirdparty/picorv32/picorv32.v" "$ROOT/tests/soc/soc_tb.cpp"

echo "[soc] built $ROOT/build/soc_obj/aurora_soc_sim"
