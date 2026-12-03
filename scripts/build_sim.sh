#!/usr/bin/env bash
# Elaborate the Chisel design and build the Verilator simulator.
set -euo pipefail

# Guard the host against a runaway firtool: a global OOM at >29 GB froze the
# machine during the 64-bit/I-fetch experiment. One heavy build at a time.
ulimit -v "${AURORA_VMEM_KB:-28000000}" 2>/dev/null || true
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/env.sh"
cd "$ROOT"
if [[ "${SKIP_RTL:-0}" != "1" ]]; then
  "$ROOT/scripts/sbt.sh" hw "runMain aurora.Generator build/rtl"
fi
mkdir -p build
verilator --cc --exe --build -O1 -j "${JOBS:-2}" \
  --output-split 20000 --output-split-cfuncs 20000 \
  -CFLAGS -O0 \
  --top-module AuroraTop \
  -Mdir build/obj_dir \
  -o aurora_sim \
  -Wno-fatal -Wno-WIDTH -Wno-UNOPTFLAT -Wno-CASEINCOMPLETE \
  -Wno-UNUSEDSIGNAL -Wno-LATCH -Wno-MULTIDRIVEN -Wno-INFINITELOOP \
  hw/build/rtl/AuroraTop.sv sim/main.cpp \
  thirdparty/picorv32/picorv32.v
