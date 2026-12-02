# Aurora GPU gem5 integration

Status: **implemented and runnable in this tree** (gem5 v26.0.0.0, RISC-V
full-system bare-metal platform).  The Aurora model is a native gem5
`SimObject`; it is *not* a wrapper around `aurora_sim`.  It executes AISA
kernels inside gem5 and accesses the same system memory (UMA) as the
RISC-V CPU.  There is no PCIe endpoint and no separate VRAM: the existing
Aurora BAR0 register ABI is reused as a plain SoC MMIO aperture.

Files:

```
gem5/
  src/SConscript                  # EXTRAS build hook
  src/dev/aurora/AuroraGPU.py     # SimObject parameters
  src/dev/aurora/aurora_gpu.hh/cc # device: MMIO, CP ring, DMA, timing
  src/dev/aurora/aurora_isa.hh/cc # native AISA functional interpreter
  configs/aurora_fs.py            # RISC-V FS/UMA platform + device
  firmware/                       # RV64 bare-metal driver + test programs
  tests/run_gem5.sh               # smoke test (vecadd/saxpy/ring)
  tests/run_arch_gate.sh          # mandatory ISA/architecture gate
  tests/gen_gate_vectors.py       # serialises sw/aurora_asm/golden.py
  tests/programs/*.s              # instruction-level gate vectors
```

## Supported gem5

| Item | Value |
|---|---|
| gem5 release | `v26.0.0.0` |
| gem5 commit | `fed0e07e930fecf1e73dce94dd44e69a5bf70c46` |
| ISA / CPU | RISC-V, `RiscvTimingSimpleCPU` (default; `--cpu atomic` available) |
| OS | none; the firmware is a bare-metal RV64 ELF loaded by `RiscvBareMetal` |
| Host compiler | GCC 15.2 / C++20 (gem5's requirement); GCC 11..16 supported |
| Python | 3.13 used here; gem5 requires >= 3.10 |

## Build

System prerequisites (Debian/Ubuntu names): `build-essential scons m4
zlib1g-dev python3-dev`.  Clone gem5 **outside** the tracked tree and build
with `gem5/src` as the EXTRAS root:

```sh
cd /path/to/aurora
git clone --depth 1 --branch v26.0.0.0 https://github.com/gem5/gem5 .tools/gem5
cd .tools/gem5
scons build/RISCV/gem5.opt -j"$(nproc)" \
      EXTRAS=/path/to/aurora/gem5/src \
      PYTHON_CONFIG=python3-config
```

The `EXTRAS` mechanism compiles `aurora_isa.cc` / `aurora_gpu.cc`, generates
`params/AuroraGPU.hh`, and makes `m5.objects.AuroraGPU` importable.  Re-run
the same command after editing the device sources; only the Aurora objects and
the link are rebuilt.

Build evidence for this tree: the base gem5 binary was built with

```sh
scons build/RISCV/gem5.opt -j28
```

and the Aurora files were then synced into the checkout with
`gem5/tests/sync_into_gem5.sh` and rebuilt with the same scons command
(`BUILD_EXIT=0`).  The EXTRAS command above is the canonical path for a clean
tree; the sync helper exists because that base build was already in flight.

### Rootless build used for the evidence below

This workspace has no system `python3-dev`, `scons` or `m4`.  The exact
rootless setup was:

```sh
# Python 3.13 + scons in a workspace venv (uv, workspace cache)
UV_CACHE_DIR=$PWD/.tools/uv-cache uv venv --python 3.13 .tools/venv
uv pip install --python .tools/venv/bin/python 'scons>=4.8'
# zlib headers/libs and m4 extracted from Ubuntu debs into .tools/sysroot;
# .tools/bin/g++ and .tools/bin/gcc are wrappers adding -I/-L for zlib.
cd .tools/gem5
PATH=/path/to/aurora/.tools/bin:$PATH \
LD_LIBRARY_PATH=/path/to/aurora/.tools/uv-python/cpython-3.13*/lib \
PYTHON_CONFIG=/path/to/aurora/.tools/uv-python/cpython-3.13*/bin/python3.13-config \
scons build/RISCV/gem5.opt -j28 EXTRAS=/path/to/aurora/gem5/src
```

The build products live in `.tools/`, which is gitignored.

## Run the smoke test

The firmware drives the GPU both through the legacy MMIO launch registers and
through the command-processor ring, and exits with `m5_exit(0)` only if all
three tests pass:

```sh
gem5/tests/run_gem5.sh
# or directly:
gem5/firmware$ make smoke
$GEM5/build/RISCV/gem5.opt --outdir=build/gem5/smoke \
    gem5/configs/aurora_fs.py \
    --firmware build/gem5/aurora_firmware.elf --stats
```

The script prints the gem5 stats (CPU seconds/ticks/instructions and the
`system.aurora.auroraGPU.*` counters) and requires `GEM5 SMOKE PASS`.

## Architecture gate (mandatory before RTL)

Any AISA instruction or semantic change must first be added to the reference
emulator and to the golden vector list, then pass the gem5 gate:

```sh
# 1. edit sw/aurora_asm/emu.py / isa.py / assembler.py
# 2. add the workload or instruction vector:
#      sw/aurora_asm/golden.py     (vector metadata + expected window)
#      gem5/tests/programs/*.s     (if a new instruction-level vector)
# 3. run the gate
gem5/tests/run_arch_gate.sh
```

The gate runs `vecadd`, `saxpy_f32`, `relu`, `shared_reduce`, `atomic_sum`
and instruction-level ALU/FP/MISC vectors through the native gem5 model and
compares every word of the result window against the reference emulator.
A change without a passing gate is not accepted; RTL/Verilator validation is
the step *after* the gate.

The scripts skip with a clear message when gem5 or the RISC-V toolchain is
absent (useful for laptops/CI-disabled trees).  Add `--strict` (or
`STRICT=1`) to turn a SKIP into a failure.

## What is modeled

* RISC-V full-system platform with the Aurora device on the SoC I/O bus and a
  DMA port on the system bus (UMA; no PCIe/VRAM).
* Legacy BAR0 launch registers (`CODE/CONST/GRID/BLOCK/ENTRY/CONTROL`,
  `STATUS`, `FENCE_SEQ/ACK`, `IRQ_STATUS`, `MAGIC`, `VERSION`).
* Command-processor ring: `DISPATCH` (64-byte descriptor), `FENCE`, `WAIT`,
  `TIMESTAMP`, `WRITE_REG`, `NOP`; ring head/tail, fence ack, IRQ status,
  fault/clear-fault.  `DRAW`/`COPY`/`FILL` return the CP "not implemented"
  fault `0x40` because the graphics pipeline is not in the gem5 model yet.
* AISA v1 functional ISA inside the SimObject: per-lane GPRs, predicates,
  uniform registers, global/shared/constant memory, atomics, branches,
  barriers, warp ops, FP32 arithmetic/conversions.  TEX/MMA/FP16 arithmetic
  fault with `ILLEGAL_INSTRUCTION` (input vectors in the gate avoid them).
* Multi-CU scheduling: workgroups are assigned round-robin to `num_cus`;
  each workgroup runs its warps round-robin with a per-instruction cost
  model (global memory +24, shared +8, FP +4, control +6, barrier +20 cycles,
  configurable through SimObject parameters).
* Device-initiated memory traffic goes through the `DmaDevice` DMA port using
  gem5's atomic memory protocol, so code fetch, descriptors, AISA loads/stores
  and result writeback traverse gem5's memory system.  The PLIC source is
  raised on completion when the IRQ mask enables it.

## Limitations / not yet modeled

* **Functional execution with analytical timing**, not a cycle-accurate SM
  pipeline.  There is no instruction-level pipeline, scoreboard or occupancy
  model; `warps_per_cu` is reported but not enforced as a residency limit.
* Device memory accesses use gem5's **atomic** protocol (coherent with the
  reference config's uncacheable AISA windows) and add a fixed latency to the
  cycle estimate; they do not create per-access timing/back-pressure in the
  gem5 event queue.
* The GPU has no L1/L2 cache model.  Shared memory is modeled functionally.
  The reference config uses uncacheable AISA buffers so the CPU and the
  device observe the same memory.
* No rasterizer, ROP, TEX, MMA or graphics memory path.  CP `DRAW` faults.
* FP16/BF16 arithmetic and F2F conversions are not modeled yet (they fault).
* The interpreter is single-threaded per launch; gem5 time advances to the
  end of the modeled launch, so the device's fine-grained overlap with the CPU
  is approximated.
* No checkpoints/serialization of the device state yet; no PCIe.
* Exact cycle parity with the Chisel RTL is not a goal of this first model.

## Verification shortcuts

* `gem5/tests/run_isa_test.sh` compiles the interpreter without gem5 and
  checks it against all golden vectors (fast; useful before a gem5 rebuild).
* `gem5/tests/run_gem5.sh` is the full-system smoke test.
* `gem5/tests/run_arch_gate.sh` is the mandatory ISA/architecture gate.

## Measured evidence

Smoke run (`gem5/tests/run_gem5.sh`):

```
PASS vecadd-legacy
PASS saxpy-legacy
PASS ring-dispatch
GEM5 SMOKE PASS
gem5: exiting @ tick 343652000 ... code: 0
simTicks=343652000 simInsts=22370
system.aurora.auroraGPU.modeledCycles=378
```

Architecture gate (`gem5/tests/run_arch_gate.sh`): all 8 vectors pass
(`vecadd`, `saxpy_f32`, `relu`, `shared_reduce`, `atomic_sum`, `isa_alu`,
`isa_fp`, `isa_misc`) with `simTicks=1466006000` and 630 modeled GPU warp
instructions.  The full logs/stats are in `build/gem5/smoke/` and
`build/gem5/gate-run/`; see [`docs/10-gem5.md`](../docs/10-gem5.md) §10 for
per-vector numbers and caveats.
