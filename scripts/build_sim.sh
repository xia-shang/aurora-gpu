#!/usr/bin/env bash
# Elaborate the Chisel design and build the Verilator simulator.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/env.sh"
cd "$ROOT"
if [[ "${SKIP_RTL:-0}" != "1" ]]; then
  "$ROOT/scripts/sbt.sh" hw "runMain aurora.Generator build/rtl"
fi
mkdir -p build
verilator --cc --exe --build -O1 -j "${JOBS:-4}" \
  --top-module AuroraTop \
  -Mdir build/obj_dir \
  -o aurora_sim \
  -Wno-fatal -Wno-WIDTH -Wno-UNOPTFLAT -Wno-CASEINCOMPLETE \
  -Wno-UNUSEDSIGNAL -Wno-LATCH -Wno-MULTIDRIVEN -Wno-INFINITELOOP \
  hw/build/rtl/AuroraTop.sv sim/main.cpp
