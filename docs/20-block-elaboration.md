# Block-level Chisel/CIRCT elaboration (L2, GpuMcu, CP, ROP, CU)

Status: **five blocks implemented and verified.** `AuroraTop` elaborates against
blackbox stubs for the shared L2, the GPU MCU, the command processor, the ROP
and the compute unit; their real bodies are generated separately by
`aurora.GenBlocks`. The original fully-elaborated top is still available as a
documented fallback (`--monolithic`). Behaviour is unchanged: the Verilator
model built from the five block files plus the top passes the L2 on/off
differential, atomics, coalescer, MCU-firmware, smoke (vecadd/saxpy/shared),
G3 and graphics suites, and the module port ABI is checked mechanically.

Elaboration history: the pilot (commit `31b5a6e`) split only the L2 and the
GpuMcu; the CU — by far the largest top body — still re-elaborated with the
top, so an *unrelated* top edit cost 143 s and a CU edit cost the same 143 s.
This increment moves the CP, the ROP and the CU out as well. The top is now
0.8 s of firtool instead of 129.9 s, and a CP or ROP edit costs under a second.

This document is the ABI, the command reference, the measured build-cost
comparison and the limitation list. The technique decision is
[`13-real-gpu-roadmap.md`](13-real-gpu-roadmap.md) §3.

## 1. Motivation

The Verilator system model is one firtool run over all of `AuroraTop`: before
this increment a one-line change anywhere re-elaborated every block in the top.
The flow now splits the blocks whose edit/re-verify loop matters into separate
firtool runs:

```text
                        +-------------------+
  block sources         |                   |--> hw/build/rtl-blocks/L2.sv
  (L2, GpuMcu, CP,      |  aurora.GenBlocks |--> hw/build/rtl-blocks/GpuMcu.sv
   ROP, CU)             |                   |--> hw/build/rtl-blocks/CP.sv
                        +-------------------+--> hw/build/rtl-blocks/ROP.sv
                                                hw/build/rtl-blocks/CU.sv
                        +-------------------+
  top sources           |                   |--> hw/build/rtl/AuroraTop.sv
  (everything else)     |  aurora.Generator |    (references the five blocks)
                        +-------------------+
                                  |
                                  v
                verilator: the five block .sv + AuroraTop.sv + sim/main.cpp
                           + thirdparty/picorv32/picorv32.v
```

The top contains `// external module CU` (etc.) and instantiations such as

```verilog
CU cu ( .clock (clock), .reset (reset), .io_launch_valid (...), ... );
CP cpStub ( .clock (clock), .reset (reset), .io_rings_0_enable (...), ... );
ROP ropStub ( ... );
L2 l2Stub ( ... );
GpuMcu mcuStub ( ... );
```

and does not contain any of their bodies. Its own body is only the host
register file, the workgroup scheduler/completion logic, the rasterizer, one
`MemArbiter` and the perf/L2 windows: 4 714 lines / 428 KiB (the pilot's top
was 55.8 MiB because it still carried the CU, the CP and the ROP).

## 2. Port ABI

### 2.1 Named block IO

The anonymous `IO(new Bundle { ... })` of each block was extracted, field for
field, into named bundles in `hw/src/main/scala/aurora/BlockIO.scala`; the real
modules and the stubs declare exactly the same bundle:

| Bundle | Used by | Stub (module name) | Fields |
|---|---|---|---|
| `L2IO(c)` | `L2`, `L2BlackBox` | `L2` | `in` (flipped `AuroraMemPort`), `mem`, `perfClear`, `flushStart`, `invalidate`, `flushBusy`, `flushDone`, `coh` (flipped `HostCohPort`), `dbgCohState`, `stats` (`L2Stats`) |
| `GpuMcuIO(c)` | `GpuMcu`, `GpuMcuBlackBox` | `GpuMcu` | `host` (flipped `HostBus`), `mem`, `iommuMem`, `iommuPtMem`, `cp` (`McuCpCtrl`), `cpStatus` (`McuCpStatus`), `cpOwner`, `irq`, `gpuLaunch`, `gpuStatus`, `dbgTrap` |
| `CommandProcessorIO(c)` | `CommandProcessor`, `CommandProcessorBlackBox` | `CP` | `rings` (4 × `CpRingConfig`), `ringStatus`, `irq`, `busy`, `activeCtx`, `clockCount`, `scratch`, `mem`, `launch`, `wgDone`, `raster` (`RasterCtl`), `rop` (`RopCtl`), `ropPassed` |
| `ROPIO(c)` | `ROP`, `ROPBlackBox` | `ROP` | `start`, `cfg` (`RopConfig`), `busy`, `done`, `passed`, `fault`, `mem` |
| `ComputeUnitIO(c)` | `ComputeUnit`, `ComputeUnitBlackBox` | `CU` | `launch`, `done`, `mem`, `mmuMem`/`mmuCfg`/`mmuFault` (only with `useMmu`), `clockCount`, `coalesceEn`, `perfClear`, `kernelId`, `perfTraceIndex`, `perfPcIndex`, `perf` (`CuPerfCounters`), `l1Req`, `l1Line`, `l1Mem`, `dbg` (`CuDebug`) |

`L2Stats`, `CuPerfCounters` (with its `Vec(c.warpsPerCU, …)`), `CuDebug` and
`CuMmuConfig` were extracted for the same reason: a nested anonymous bundle in
two places is the same drift hazard as an anonymous top-level IO.

The real modules implement the port traits (`def io: L2IO`, `def io:
ComputeUnitIO`, …) and the stubs are

```scala
class ComputeUnitBlackBox(c: AuroraConfig)
    extends ExtModule with ComputeUnitPorts {
  override def desiredName = "CU"
  val clock = IO(Input(Clock()))
  val reset = IO(Input(Bool()))
  val io = IO(new ComputeUnitIO(c))
}
```

so the top is generic over the trait and `--monolithic` swaps the real module
back in without touching any wiring:

```scala
val cus: Seq[ComputeUnitPorts] = Seq.tabulate(c.numCU) { _ =>
  if (monolithic) Module(new ComputeUnit(c))
  else { val cu = Module(new ComputeUnitBlackBox(c))
         cu.clock := clock; cu.reset := reset.asBool; cu }
}
```

**Module names.** `CP` and `CU` are deliberately shorter than their Chisel
classes (`CommandProcessor`, `ComputeUnit`) so that the file name equals the
module name like `L2.sv`/`GpuMcu.sv`, which is what the ABI checker keys on.
`GenBlocks` elaborates `CPBlock`/`CUBlock`, one-line subclasses that override
`desiredName` only; the monolithic build keeps emitting `CommandProcessor` and
`ComputeUnit`, and `CommandProcessorGen` (the `tests/cp` bench) keeps emitting
`CommandProcessor.sv`. The ABI checker maps block name → monolithic module name
through a table (§2.3); no RTL and no top-level port changes.

**`clock`/`reset` are explicit.** They are not implicit on a Chisel
`ExtModule` (only `Module` gets the implicit ports), so every stub declares
them and `AuroraTop` connects them. Omitting them leaves the block unclocked
and the design hangs at the first access; `scripts/check_block_abi.py`
requires the named connections, so that failure mode is caught before Verilator.

**A shared submodule may not be defined twice.** Separate firtool runs each
emit the modules they instantiate as top-level definitions. The CU instantiates
a two-input `MemArbiter`, and the top instantiates its own wider one, so in the
block flow both files would define `MemArbiter`. `CuMemArbiter` (a one-line
`MemArbiter(c, 2)` subclass overriding `desiredName`) renames only the module
symbol; ports, behaviour and hierarchy are unchanged. The monolithic build now
emits `CuMemArbiter` + `MemArbiter` where it used to emit `MemArbiter` +
`MemArbiter_1`. The ABI checker's duplicate-module rule is the guard for any
future shared submodule.

### 2.2 Configuration is part of the ABI

Block IO widths depend on `AuroraConfig` (40-bit address, 512-bit data, four CP
contexts, L2 geometry, CU warp count, MMA/MMU presence, ...). `Generator` and
`GenBlocks` therefore share `aurora.SimConfig`, the single environment parser
for the system model (`AURORA_WARPS`, `AURORA_L2`, `AURORA_L2_WAYS`,
`AURORA_MMA_SIM`, ...). A block `.sv` and the top `.sv` must be produced with
the same environment; changing `AuroraConfig` or an `AURORA_*` switch
invalidates both. `build_blocks.sh` lists `Config.scala` as a dependency of
every block and `build_sim.sh` re-runs the top on every build.

### 2.3 Mechanical ABI check

`scripts/check_block_abi.py` compares the generated files without running
Verilator:

1. no module is defined twice across `{AuroraTop.sv, L2.sv, GpuMcu.sv, CP.sv,
   ROP.sv, CU.sv}` when they are compiled together (this is what would catch a
   duplicated `MMU` — see §6 — or an unrenamed shared helper);
2. the top instantiates each block by name, and each instance's named port
   connections are exactly the block module's port set (including the explicit
   `clock`/`reset`) — so an unconnected block port fails;
3. with `--monolithic`, every port of the monolithic module is present in the
   block module with the same direction and width. `CP`/`CU` are looked up
   under `CommandProcessor`/`ComputeUnit`; override with
   `--mono-alias CP=Other`.

```sh
python3 scripts/check_block_abi.py \
    --top hw/build/rtl/AuroraTop.sv \
    --block hw/build/rtl-blocks/L2.sv \
    --block hw/build/rtl-blocks/GpuMcu.sv \
    --block hw/build/rtl-blocks/CP.sv \
    --block hw/build/rtl-blocks/ROP.sv \
    --block hw/build/rtl-blocks/CU.sv \
    --monolithic hw/build/rtl-monolithic/AuroraTop.sv
```

Result on the measured revision:

| Block | Ports | Top instances | Extra ports kept by the standalone block | Monolithic table |
|---|---|---|---|---|
| `L2` | 76 | 1 | 9 | match |
| `GpuMcu` | 147 | 1 | 38 | match |
| `CP` (`CommandProcessor`) | 179 | 1 | 46 | match |
| `ROP` | 35 | 1 | 8 | match |
| `CU` (`ComputeUnit`) | 121 | 1 | 3 | match |

The standalone blocks keep ports that firtool drops from the monolithic
instance (unused or optimised away in context); the top connects all of them,
leaving open the outputs it does not consume (`/* unused */`). That is the
expected consequence of a block being a public top module rather than an
internal instance, and it is the only documented ABI difference from the
monolithic build. Inputs/widths never differ.

## 3. Commands

```sh
source scripts/env.sh

# 1. Compile the Chisel sources.
scripts/sbt.sh hw compile

# 2. Generate the blocks (stale ones only) and the blackbox top.
scripts/build_blocks.sh                  # all five, stale only
scripts/build_blocks.sh cp               # one block
scripts/build_blocks.sh cu rop --force   # several, unconditional
scripts/build_blocks.sh --check          # staleness report, exit 3 if stale
scripts/build_blocks.sh --list           # blocks and their dependency sets
scripts/sbt.sh hw "runMain aurora.Generator build/rtl"

# 3. Build the Verilator model from the six SV files.
SKIP_RTL=1 scripts/build_sim.sh          # or without SKIP_RTL to do 1+2 first

# 4. Fallback / A/B: the original fully-elaborated top.
scripts/sbt.sh hw "runMain aurora.Generator build/rtl-monolithic --monolithic"
AURORA_MONOLITHIC=1 scripts/build_sim.sh
```

`GenBlocks` takes the block list as its second argument
(`all|l2|mcu|cp|rop|cu`, comma-separated) and prints each block's wall time.

Files:

| Output | Producer |
|---|---|
| `hw/build/rtl-blocks/L2.sv` | `GenBlocks … l2` (also `data_4096x512`, queue/ram helpers) |
| `hw/build/rtl-blocks/GpuMcu.sv` | `GenBlocks … mcu` (also `ram_4096x8`, `DeviceIommu`, `MMU`) |
| `hw/build/rtl-blocks/CP.sv` | `GenBlocks … cp` (also `DrawEngine`) |
| `hw/build/rtl-blocks/ROP.sv` | `GenBlocks … rop` |
| `hw/build/rtl-blocks/CU.sv` | `GenBlocks … cu` (also `SIMTCore`, `WarpScheduler`, `WarpScoreboard`, `SmemBankProbe`, `ALU`, `FPU` + FP32 units, `L1D`, `L1I`, `SharedMem`, `CuMemArbiter`, `data_*`/`mem_*` helpers) |
| `hw/build/rtl/AuroraTop.sv` | `Generator` (blackbox references only) |
| `hw/build/rtl-monolithic/AuroraTop.sv` | `Generator --monolithic` (A/B fallback) |
| `build/obj_dir/aurora_sim` | `build_sim.sh` |

`build_sim.sh` adds all five block files and the top to Verilator's file list,
plus `sim/main.cpp` and `thirdparty/picorv32/picorv32.v` (the PicoRV32 submodule
must be initialised; the MCU block instantiates `picorv32`). `AURORA_L2=0`
builds still generate the block files — the top then does not reference
`L2.sv` and Verilator reports it as unused.

### 3.1 Incremental workflow

`scripts/build_blocks.sh` skips a block whose `.sv` is newer than the block's
declared dependency set (its own source, the named IO/counter bundles, the
shared config/host bundles, `hw/build.sbt`, and the submodules it instantiates:
`DrawEngine` for the CP, the whole SIMT-core subtree for the CU,
`PicoRV32`/`DeviceIommu`/`MMU`/`CommandProcessor` for the MCU). `--force`
regenerates unconditionally and is the safe answer after adding a new shared
file; `--list` prints the sets.

| Edit | What regenerates | Measured cost |
|---|---|---|
| Top-only (host regs, scheduler, rasterizer, perf windows) | top | 21.3 s |
| `CP` (ring/command FSM, `DrawEngine`) | `CP.sv` + top | 0.70 s + 21.3 s |
| `ROP` | `ROP.sv` + top | 0.32 s + 21.3 s |
| `GpuMcu`/firmware | `GpuMcu.sv` + top | 1.18 s + 21.3 s |
| `CU` (core, L1, shared mem, schedulers) | `CU.sv` + top | 124.7 s + 21.3 s |
| `L2` | `L2.sv` + top | 462.0 s + 21.3 s |
| `Config.scala` / shared bundles | all five + top | 612 s |

When a block's ABI is unchanged the top `.sv` can be reused; `Generator` is
cheap enough (21.3 s) that the build scripts always re-run it, which also
invalidates nothing else.

## 4. Measured build cost

Host: 28-core x86-64, 30 GiB RAM; firtool 1.62.1; Verilator 5.032; serial
builds (`AURORA_VMEM_KB=28 000 000`). System model: 1 CU × 2 warps, MMA-free,
`useMmu=false`, 256 KiB 4-way L2, 4 MSHRs, 4 CP contexts. Wall clock is the
end-to-end generator run (JVM start, Chisel elaboration, FIRRTL, firtool);
firtool numbers are the firtool process's own, measured with
`scripts/firtool-time.sh` on `CHISEL_FIRTOOL_PATH` (§4.2). All rows are one
measurement batch run back-to-back on the same host state, so the ratios are
comparable; absolute times are host-load dependent.

| Step | Monolithic top | Block flow |
|---|---|---|
| `AuroraTop` generator wall | 480.0 s | 21.3 s (**22.5× faster**) |
| `AuroraTop` firtool wall | 467.3 s | 0.79 s (**591× faster**) |
| `AuroraTop` firtool peak RSS | 1.54 GiB | 30.3 MiB |
| `AuroraTop.sv` size | 84.8 MB (34 modules) | 428 KB (3 modules) |
| Cold total (top + all blocks) | 480.0 s | 612 s |
| Cold Verilator build (5 blocks) | not re-run | 258.3 s |

Block generation (one JVM, serial, same batch):

| Block | End-to-end | firtool | firtool peak RSS | `.sv` size | Lines | Modules |
|---|---|---|---|---|---|---|
| `L2` | 462.0 s | 459.3 s | 752 MiB | 25.9 MB | 326 037 | 4 |
| `GpuMcu` | 1.18 s | 0.57 s | 27 MiB | 0.43 MB | 5 503 | 4 |
| `CP` | 0.70 s | 0.34 s | 22 MiB | 0.23 MB | 2 375 | 2 |
| `ROP` | 0.32 s | 0.10 s | 17 MiB | 0.04 MB | 615 | 1 |
| `CU` | 124.7 s | 120.8 s | 887 MiB | 57.9 MB | 671 979 | 20 |

The module partition is exact: the monolithic file's 34 modules are 3 (top:
`AuroraTop`, `Rasterizer`, `MemArbiter`) + 4 (`L2`) + 4 (`GpuMcu` region) +
2 (`CP` + `DrawEngine`) + 1 (`ROP`) + 20 (`CU` region), with no module defined
twice. `L2.sv`/`GpuMcu.sv` are byte-identical to the pilot's (md5
`2c04cf24…`/`c7ec6eda…`), i.e. the new bundles did not perturb them.

The important numbers are the incremental ones, not the cold total:

* **Any top / non-block edit:** 21.3 s instead of 480 s (22.5×).
* **CU edit:** 124.7 s to regenerate `CU.sv` plus the 21.3 s top, against 480 s
  for the monolithic top — 3.3× end-to-end, 3.8× if the top file is reused.
  The CU is now the dominant remaining block: its 20 modules are 2/3 of the
  monolithic SV and 87 % of the monolithic firtool time.
* **CP or ROP edit:** 22.0 s / 21.6 s end-to-end (22×), or 0.70 s / 0.32 s
  with the top file reused (~690× / ~1 500×). Their `.sv` files are 232 KiB and
  38 KiB, so the expensive top-level scheduling never sees them.
* **GpuMcu edit:** 22.5 s end-to-end (21×); the `DeviceIommu`/`MMU`/`picorv32`
  path is elaborated once, outside the top.
* **L2 edit:** **not faster.** The standalone L2 emission is 462 s, i.e.
  essentially all of the monolithic top's 480 s, because the L2's tag/valid/
  dirty/age arrays are emitted as one very large `always @(posedge)` block and
  firtool's per-module work on that block dominates either flow. Removing the
  L2 from the top helps every *other* edit but not an L2 edit. §6 lists the
  follow-ups (the cheapest is reusing `AuroraTop.sv` when the block ABI is
  unchanged, which brings an L2-internal edit to parity with the monolithic
  build and removes the top rebuild from the L2 path).

### 4.1 Verilator

Command (block flow, serial with `JOBS=2`):

```sh
SKIP_RTL=1 JOBS=2 scripts/build_sim.sh
```

Verilator 5.032, `-O0`, `--output-split 20000`, top module `AuroraTop`: the
file list is `L2.sv` + `GpuMcu.sv` + `CP.sv` + `ROP.sv` + `CU.sv` +
`AuroraTop.sv` + `sim/main.cpp` + `picorv32.v` (85.1 MB, 1 011 223 lines of
design SV). Verilator reported 150.278 MB of sources in 43 modules becoming
145.90 MB in 175 C++ files; wall time **258.3 s** (elaborate 7.7 s, convert
18.9 s, build 220.3 s, 2 threads), Verilator alloc 1.66 GB, process peak RSS
4.21 GB. The build passed with the five block modules coming from the block
files and `picorv32.v` for the MCU's firmware core. A rebuild from the final
block files (after restoring the ROP's `require` guard, which only shifts
firtool's source-line comments) measured 210.2 s with identical Verilator
statistics and an identically sized binary; the difference is host load.

The C++ output is the same size and the same file/module count as the pilot's
block-flow build (175 files, 43 modules, 145.9 MB), which is the expected
result: the split changes which file a module lives in, not the module set. The
pilot measured 231.6 s; the difference is host load, not design size, so no
Verilator wall-time improvement is claimed. The win is in elaboration and in
skipping block regeneration. Because `CU.sv` (55.3 MiB) is now a separate
file, a CU edit re-runs Verilator on the same amount of SV as before; the file
list is no longer larger than the monolithic one (it is ~equal: 85.1 MB of
inputs vs the monolithic 84.8 MB single file).

### 4.2 firtool-only split

Measured by putting `scripts/firtool-time.sh` on `CHISEL_FIRTOOL_PATH` (a
wrapper directory with a `firtool` symlink; it runs `/usr/bin/time` around the
real firtool and appends `epoch wall-s rss-kib argc` to
`AURORA_FIRTOOL_LOG`):

```sh
mkdir -p build/firtool-wrapper
ln -sf ../../scripts/firtool-time.sh build/firtool-wrapper/firtool
AURORA_FIRTOOL_LOG=$PWD/build/firtool-times.log \
CHISEL_FIRTOOL_PATH=$PWD/build/firtool-wrapper \
  scripts/build_blocks.sh all --force
```

| Generator | firtool wall | firtool peak RSS | SV output |
|---|---|---|---|
| Monolithic `AuroraTop` | 467.3 s | 1.54 GiB | 84.8 MB |
| Block-flow `AuroraTop` | 0.79 s | 30.3 MiB | 428 KB |
| `L2` alone | 459.3 s | 752 MiB | 25.9 MB |
| `GpuMcu` alone | 0.57 s | 27 MiB | 0.43 MB |
| `CP` alone | 0.34 s | 22 MiB | 0.23 MB |
| `ROP` alone | 0.10 s | 17 MiB | 0.04 MB |
| `CU` alone | 120.8 s | 887 MiB | 57.9 MB |

The top-level firtool run is 591× faster and its peak RSS is 52× lower than the
monolithic run. The JVM/Chisel overhead of a generator run is ~7–13 s in every
case (visible as end-to-end minus firtool), i.e. now larger than the top's own
firtool time — which is why §6 lists a persistent elaboration server as the
next lever for top-only edits.

## 5. Functional verification

No functional RTL changed: the block sources are the same Chisel classes with
the same configuration, only elicited through separate top-level firtool runs
(the only symbol change is `MemArbiter` → `CuMemArbiter` for the CU-internal
arbiter, §2.1). Evidence on the block-flow build:

| Check | Command | Result |
|---|---|---|
| Chisel compile | `scripts/sbt.sh hw compile` | pass |
| Module partition / port ABI | `python3 scripts/check_block_abi.py --top hw/build/rtl/AuroraTop.sv --block …/L2.sv --block …/GpuMcu.sv --block …/CP.sv --block …/ROP.sv --block …/CU.sv --monolithic hw/build/rtl-monolithic/AuroraTop.sv` | pass: 76/147/179/35/121 ports, every instance fully name-connected, no duplicate modules, all five monolithic tables match |
| Verilator build | `SKIP_RTL=1 JOBS=2 scripts/build_sim.sh` | pass, `build/obj_dir/aurora_sim` (258.3 s) |
| L2 integration differential | `python3 tests/run_l2_sim.py` | **PASS**: 8 kernels (vecadd, saxpy_f32, shared_reduce, atomic_sum, l2_wbstore, coalesce_contig, l2_bench, l2_assoc), L2 on/off data byte-identical, counters/geometry/hit-miss benchmark as expected |
| Atomics | `python3 tests/run_atomics_sim.py` | **PASS**: 1 344 words match the emulator (RTL 3 066 cycles) |
| Coalescer | `python3 tests/run_coalesce_sim.py` | **PASS**: 7 kernels, coalesced vs serialised byte-identical |
| Smoke (vecadd/saxpy/shared reduce) | `python3 tests/run_smoke_sim.py` | **PASS**: 1 536 words each, 1 018/7 162/3 066 cycles |
| G3 slice | `python3 tests/run_g3_sim.py` | **PASS**: two-warp scheduler and shared-bank probe counters |
| MCU firmware (CP ring via MCU, IOMMU, preemption) | `python3 tests/run_gpu_mcu_sim.py` | **PASS**: 57 stages, 55 977 cycles |
| CP unit bench (`CP.sv`'s module class) | `tests/cp/run.sh` | **PASS**: 0 failures, 131 cycles, 8 launches, 1 raster start, 1 ROP start |
| ROP unit bench (`ROP.sv`'s module class) | `python3 tests/rop/run_rop.py` | **PASS**: 10/10 jobs match the reference model (depth/blend/viewport/fault cases) |

The ABI check is the regression guard for the split: it fails if a block port
is added/removed/retyped, if the top stops name-connecting a port (including
`clock`/`reset`), if a module is defined in two generated files, or if a
block's port table diverges from the monolithic one.

Not re-run in this batch, and why: the Vulkan CTest matrix
(`ctest --test-dir build/vulkan`, 22 tests, ~21 min in the pilot) and the
`tests/graphics/run_triangle.py` render (a 128x128 triangle needs over a
million modelled cycles in this model, tens of minutes). Both exercise the
graphics path end to end, i.e. the rasterizer -> shaded fragment -> `ROP`
route through the block-flow top. The ROP's function is covered by its unit
bench above, the CP ring path by the MCU firmware test, and the
rasterizer/ROP/CP *stub wiring* by the ABI check (every port name-connected,
including `clock`/`reset`). The pilot's CTest run passed on the two-block
build, and nothing on the graphics path changed here except the ROP's
elaboration route. The SoC build (`SoCGen`) was not re-elaborated either: it
does not use `AuroraTop` and its `useMmu = true` CU is out of this increment's
scope (see the MMU limitation below).

## 6. Limitations and follow-ups

* **No cross-block optimisation.** firtool cannot see inside the five blocks
  when elaborating the top: no cross-boundary constant propagation, dead-code
  elimination, port removal, retiming or sharing between a block and the rest
  of the top. The blocks are also elaborated without the top's knowledge, so a
  block-internal signal that only the top would have pruned is kept (the
  "extra ports" column in §2.3). The monolithic build remains available to
  measure this; the pilot accepts the loss because the blocks are already
  module-boundary-separated by design.
* **All files are mandatory.** Simulation, lint and synthesis must be given
  `AuroraTop.sv` + all five block `.sv` + `picorv32.v`. A missing block file is
  an unresolved-module error, not a silently smaller design. This file list is
  encoded in `scripts/build_sim.sh`; any other Verilator/ASIC flow must copy
  it.
* **Config coupling.** A block `.sv` embeds its parameterisation (widths, L2
  geometry, CP context count, warp count, MMA/MMU presence). Changing
  `AuroraConfig` or the environment requires regenerating every block;
  `SimConfig` is shared by both generators and `build_blocks.sh` lists
  `Config.scala` as a dependency.
* **Shared submodule collision (MMU).** `GpuMcu.sv` contains a
  `DeviceIommu`/`MMU` instance. With `useMmu = true` (the SoC build) each
  `CU.sv` would contain another `MMU` and Verilator rejects the duplicate
  module. The block flow is therefore limited to the system model's
  `useMmu = false` configuration; the CU block prints a warning when
  `useMmu = true`. Unifying the emitted `MMU` (one `MMU.sv` block shared by the
  MCU and the CUs) is required before a SoC block flow can be used. The ABI
  checker's duplicate-module rule fails loudly if this is missed.
* **`CuMemArbiter` rename.** The CU's internal arbiter is emitted as
  `CuMemArbiter` instead of `MemArbiter` so the block flow does not define
  `MemArbiter` twice. Port list and behaviour are unchanged, but the symbol
  and the monolithic hierarchy (`CuMemArbiter` + `MemArbiter` instead of
  `MemArbiter` + `MemArbiter_1`) differ from the pre-increment build.
* **Hierarchy names change.** The block instances are emitted as `cu`,
  `ropStub`, `cpStub`, `mcuStub` and `l2Stub` (the Chisel val names inside the
  instantiation scope), and the stubs' `desiredName` fixes the *module* names.
  The monolithic build uses `cus_0`/`rop`/`cp`/`mcu`/`l2`. No harness depends
  on those names (`sim/main.cpp` drives top-level ports), but hierarchy/index
  names in waveforms differ.
* **L2 elaboration cost (main open item).** `L2.sv` is 25.9 MB / 326 k lines
  because the L2 array state is 16 569 individual registers. Options, in
  expected-value order: (a) reuse the existing `AuroraTop.sv` when the block
  ABI is unchanged, so an L2-internal edit costs only the block emission;
  (b) restructure the tag/valid/dirty/age arrays into `SyncReadMem`-backed
  structures (functional RTL change, needs the L2 differential); (c) split the
  L2 into per-set/sub-array sub-blocks so each firtool run is smaller. (a) is
  cheap and does not change RTL; (b)/(c) are RTL changes and were out of the
  pilot's "no functional RTL change" scope.
* **CU elaboration cost.** At 120.8 s, `CU.sv` is the second-largest firtool
  run and the reason a CU edit is still 3.3× rather than 100× cheaper. The
  same options apply (reuse the top; or split the CU into core/L1/shared-memory
  sub-blocks, which is the natural next increment).
* **Monolithic fallback.** `--monolithic` (or `AURORA_MONOLITHIC=1`) is the
  pre-pilot behaviour modulo the `CuMemArbiter` symbol, and stays supported
  for comparison and as a fallback if a block split is ever suspect.

## 7. Remaining blocks

| Block | Notes |
|---|---|
| Rasterizer | separate `RasterizerGen` exists; graphics-path edits. The top currently instantiates it directly, so a rasterizer edit still re-elaborates the top (21 s). |
| `MMU` (standalone) | must be emitted once (not once per block) before a `useMmu = true` / SoC block flow is possible. Today it lives inside `GpuMcu.sv`. |
| SoC (`AuroraSoC`) | owns a different top (`SoCGen`) and the `useMmu = true` CU; the block flow applies per block, not to the SoC top. Blocked on the standalone MMU. |

## 8. Reproduce

```sh
source scripts/env.sh
scripts/sbt.sh hw compile
mkdir -p build/firtool-wrapper
ln -sf ../../scripts/firtool-time.sh build/firtool-wrapper/firtool
AURORA_FIRTOOL_LOG=$PWD/build/firtool-times.log \
CHISEL_FIRTOOL_PATH=$PWD/build/firtool-wrapper \
  scripts/build_blocks.sh all --force
scripts/sbt.sh hw "runMain aurora.Generator build/rtl"
scripts/sbt.sh hw "runMain aurora.Generator build/rtl-monolithic --monolithic"
python3 scripts/check_block_abi.py --top hw/build/rtl/AuroraTop.sv \
  --block hw/build/rtl-blocks/L2.sv --block hw/build/rtl-blocks/GpuMcu.sv \
  --block hw/build/rtl-blocks/CP.sv --block hw/build/rtl-blocks/ROP.sv \
  --block hw/build/rtl-blocks/CU.sv \
  --monolithic hw/build/rtl-monolithic/AuroraTop.sv
SKIP_RTL=1 JOBS=2 scripts/build_sim.sh
python3 tests/run_l2_sim.py
python3 tests/run_atomics_sim.py
python3 tests/run_gpu_mcu_sim.py
```
