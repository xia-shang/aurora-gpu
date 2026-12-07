# Block-level Chisel/CIRCT elaboration (pilot: L2 and GpuMcu)

Status: **pilot implemented and verified.** `AuroraTop` now elaborates against
blackbox stubs for the shared L2 and the GPU MCU, whose real bodies are
generated separately by `aurora.GenBlocks`. The original fully-elaborated top
is still available as a documented fallback (`--monolithic`). Behaviour is
unchanged: the default Verilator model passes the L2, MCU, atomics/coalescer
and Vulkan CTest suites, and the module port ABI is checked mechanically.

This document is the ABI, the command reference, the measured build-cost
comparison and the limitation list for the pilot. The technique decision is
[`13-real-gpu-roadmap.md`](13-real-gpu-roadmap.md) §3.

## 1. Motivation

The Verilator system model is one firtool run over all of `AuroraTop`: a
one-line change in the L2, the MCU, the CP, a CU or the graphics path
re-elaborates every block in the top. The pilot splits the two blocks whose
edit/re-verify loop is most frequent — the shared **L2** and the **GpuMcu**
(which drags in `DeviceIommu`, `MMU` and `picorv32`) — into separate firtool
runs:

```text
                 +------------------+
  block sources  |  aurora.GenBlocks |--> hw/build/rtl-blocks/L2.sv
  (L2, GpuMcu)   +------------------+    hw/build/rtl-blocks/GpuMcu.sv
                                              |
  top sources    +------------------+         |  file list for Verilator /
  (all other     | aurora.Generator |--> hw/build/rtl/AuroraTop.sv
   blocks)       +------------------+    (refs L2/GpuMcu only)
                                              |
                     verilator ---------------+ + sim/main.cpp
                                                + thirdparty/picorv32/picorv32.v
```

The top now contains `// external module L2` / `// external module GpuMcu`
instantiations and does not contain either block body:

```verilog
GpuMcu GpuMcu ( .io_host_valid (...), ... );
L2 L2 ( .io_in_req_valid (...), ... );
```

## 2. Port ABI

### 2.1 Named block IO

The anonymous `IO(new Bundle { ... })` of `L2` and `GpuMcu` was extracted,
field for field, into named bundles in `hw/src/main/scala/aurora/BlockIO.scala`:

| Bundle | Used by | Fields |
|---|---|---|
| `L2IO(c)` | `L2`, `L2BlackBox` | `in` (flipped `AuroraMemPort`), `mem`, `perfClear`, `flushStart`, `invalidate`, `flushBusy`, `flushDone`, `coh` (flipped `HostCohPort`), `dbgCohState`, `stats` (`L2Stats`) |
| `GpuMcuIO(c)` | `GpuMcu`, `GpuMcuBlackBox` | `host` (flipped `HostBus`), `mem`, `iommuMem`, `iommuPtMem`, `cp` (`McuCpCtrl`), `cpStatus` (`McuCpStatus`), `cpOwner`, `irq`, `gpuLaunch`, `gpuStatus`, `dbgTrap` |

The `L2Stats` counter bundle is named for the same reason. The real modules
implement `L2Ports`/`GpuMcuPorts` (`def io: ...IO`), and the stubs are

```scala
class L2BlackBox(c: AuroraConfig) extends ExtModule with L2Ports {
  override def desiredName = "L2"
  val io = IO(new L2IO(c))
}
class GpuMcuBlackBox(c: AuroraConfig) extends ExtModule with GpuMcuPorts {
  override def desiredName = "GpuMcu"
  val io = IO(new GpuMcuIO(c))
}
```

so the top is generic over the trait and `--monolithic` swaps the real module
back in without touching any wiring:

```scala
val mcu: GpuMcuPorts =
  if (monolithic) Module(new GpuMcu(c)) else Module(new GpuMcuBlackBox(c))

val l2: Option[L2Ports] =
  if (!c.useL2) None
  else if (monolithic) Some(Module(new L2(c)))
  else Some(Module(new L2BlackBox(c)))
```

Port names are the firtool flattening of the bundle (`io_in_req_bits_addr`,
`io_stats_readHits`, ...), identical for `Module` and `ExtModule` with the same
bundle. The build checks this rather than assuming it (§2.3).

`clock`/`reset` are **not** implicit on a Chisel `ExtModule` (only `Module`
gets the implicit ports). The stubs therefore declare them explicitly and
`AuroraTop` connects them:

```scala
class L2BlackBox(c: AuroraConfig) extends ExtModule with L2Ports {
  override def desiredName = "L2"
  val clock = IO(Input(Clock()))
  val reset = IO(Input(Bool()))
  val io = IO(new L2IO(c))
}
// in AuroraTop, block-flow branch only:
val m = Module(new L2BlackBox(c))
m.clock := clock
m.reset := reset.asBool
```

Omitting these leaves the blackbox instance unclocked and the design hangs at
the first memory access; `scripts/check_block_abi.py` now requires the named
connections, so that failure mode is caught before a Verilator run.

### 2.2 Configuration is part of the ABI

Block IO widths depend on `AuroraConfig` (40-bit address, 512-bit data, four CP
contexts, L2 geometry, ...). `Generator` and `GenBlocks` therefore share
`aurora.SimConfig`, the single environment parser for the system model
(`AURORA_WARPS`, `AURORA_L2`, `AURORA_L2_WAYS`, ...). A block `.sv` and the top
`.sv` must be produced with the same environment; changing `AuroraConfig` or an
`AURORA_*` switch invalidates both (the build script treats `Config.scala` as a
dependency of both blocks, and `build_sim.sh` re-runs the top on every build).

### 2.3 Mechanical ABI check

`scripts/check_block_abi.py` compares the generated files without running
Verilator:

1. no module is defined in two of `{AuroraTop.sv, L2.sv, GpuMcu.sv}` when they
   are compiled together;
2. the top instantiates `L2` and `GpuMcu`, and each instance's named port
   connections are exactly the block module's port set (minus the implicit
   `clock`/`reset`);
3. with `--monolithic`, every port of the monolithic `L2`/`GpuMcu` module is
   present in the block module with the same direction and width.

```sh
python3 scripts/check_block_abi.py \
    --top hw/build/rtl/AuroraTop.sv \
    --block hw/build/rtl-blocks/L2.sv \
    --block hw/build/rtl-blocks/GpuMcu.sv \
    --monolithic hw/build/rtl-monolithic/AuroraTop.sv
```

Result on the measured revision: `L2: 76 ports, GpuMcu: 147 ports`, both
instances complete, monolithic tables match, no duplicate module definitions.
The standalone blocks keep 9 (L2) and 38 (GpuMcu) ports that firtool drops
from the monolithic instance (unused or optimised away in context); the top
connects all of them, leaving open the outputs it does not consume
(`/* unused */`). That is the expected consequence of a block being a public
top module rather than an internal instance, and it is the only documented ABI
difference from the monolithic build. Inputs/widths never differ.

## 3. Commands

```sh
source scripts/env.sh

# 1. Compile the Chisel sources.
scripts/sbt.sh hw compile

# 2. Generate the blocks (stale ones only) and the blackbox top.
scripts/build_blocks.sh                  # all|l2|mcu [--force]
scripts/sbt.sh hw "runMain aurora.Generator build/rtl"

# 3. Build the Verilator model from the three SV files.
SKIP_RTL=1 scripts/build_sim.sh          # or without SKIP_RTL to do 1+2 first

# 4. Fallback / A/B: the original fully-elaborated top.
scripts/sbt.sh hw "runMain aurora.Generator build/rtl-monolithic --monolithic"
AURORA_MONOLITHIC=1 scripts/build_sim.sh
```

Files:

| Output | Producer |
|---|---|
| `hw/build/rtl-blocks/L2.sv` | `GenBlocks … l2` (also `data_4096x512`, queue/ram helpers) |
| `hw/build/rtl-blocks/GpuMcu.sv` | `GenBlocks … mcu` (also `ram_4096x8`, `DeviceIommu`, `MMU`) |
| `hw/build/rtl/AuroraTop.sv` | `Generator` (blackbox references only) |
| `hw/build/rtl-monolithic/AuroraTop.sv` | `Generator --monolithic` (A/B fallback) |
| `build/obj_dir/aurora_sim` | `build_sim.sh` |

`build_sim.sh` adds `L2.sv`, `GpuMcu.sv` and the top to Verilator's file list,
plus `sim/main.cpp` and `thirdparty/picorv32/picorv32.v` (the PicoRV32 submodule
must be initialised; the MCU blackbox's real file instantiates `picorv32`).
`AURORA_L2=0` builds still generate the block files — the top then does not
reference them and Verilator reports them as unused; the MCU file is always
required because the MCU is always instantiated.

### 3.1 Incremental workflow

`scripts/build_blocks.sh` skips a block whose `.sv` is newer than the block's
declared dependency set (its own source, the named IO/counter bundles, the
shared config/host bundles, `hw/build.sbt`, and — for the MCU — the
`PicoRV32`/`DeviceIommu`/`MMU`/`CommandProcessor` sources). `--force`
regenerates unconditionally, and is the safe answer after adding a new shared
file.

* **Only L2/MCU changed:** `scripts/build_blocks.sh l2` (or `mcu`) regenerates
  that one block; the top is re-elaborated by `Generator` (or can be reused
  when the block ABI is unchanged; see §6).
* **Only other top blocks changed:** `build_sim.sh` finds both block `.sv`
  up to date and only re-elaborates the (cheap) blackbox top.
* **Config / shared bundle changed:** both blocks and the top are regenerated.

The ABI is stable as long as the named IO bundle and `SimConfig` do not change;
an L2-internal edit does not change `AuroraTop.sv` at all, so the top file can
be kept (the measured top regeneration is nonetheless reported below).

## 4. Measured build cost

Host: 28-core x86-64, 30 GiB RAM; firtool 1.62.1; Verilator 5.032; serial
builds (`AURORA_VMEM_KB=28 000 000`). System model: 1 CU × 2 warps, MMA-free,
256 KiB 4-way L2, 4 MSHRs. Wall clock is the end-to-end generator run (JVM
start, Chisel elaboration, FIRRTL, firtool); peak RSS is the generator
process tree's maximum resident set. All rows in this section are one
measurement batch run back-to-back on the same host state, so the ratios are
comparable; absolute times are host-load dependent (a second, unloaded batch
measured 348 s / 108 s end-to-end for the same two tops, a 3.2× ratio
consistent with the 3.6× firtool ratio below).

| Step | Monolithic top | Block flow |
|---|---|---|
| `AuroraTop` generator wall | 476.1 s | 142.6 s (**3.3× faster**) |
| `AuroraTop` generator peak RSS | 1.56 GiB | 0.85 GiB |
| `AuroraTop.sv` size | 80.9 MiB (34 modules) | 55.8 MiB (26 modules) |
| Block generation | — (inside top) | `L2.sv` 476.2 s, 24.7 MiB (4 modules); `GpuMcu.sv` 2.6 s, 0.42 MiB (4 modules) |
| Cold total (top + blocks) | 476 s | 627 s |
| Verilator build (block flow) | not re-run | 231.6 s |

The important numbers are the incremental ones, not the cold total:

* **AuroraTop / non-block edit:** 143 s instead of 476 s, because the L2's
  16 569-register array logic (325 760 of the monolithic file's 1 010 127
  lines) is no longer fed to firtool.
* **GpuMcu edit:** 2.6 s to regenerate `GpuMcu.sv` (+ the 143 s top), against
  476 s for the monolithic top; ~3.3× faster even when the top is rebuilt, and
  ~180× if the top file is reused. The 0.42 MiB block output means the
  expensive `DeviceIommu`/`MMU`/`picorv32` path is elaborated once, outside the
  top.
* **L2 edit:** **not yet faster.** The standalone L2 emission is 476 s, i.e.
  essentially all of the monolithic top's 476 s, because the L2's tag/valid/
  dirty/age arrays are emitted as one very large `always @(posedge)` block and
  firtool's per-module work on that block dominates either flow. Removing the
  L2 from the top helps every *other* edit but not an L2 edit. §6 lists the
  follow-ups (the cheapest is reusing `AuroraTop.sv` when the block ABI is
  unchanged, which brings an L2-internal edit to parity with the monolithic
  build and removes the top rebuild from the L2 path).

The module partition is exact: the monolithic file's 34 modules are 26 (top) +
4 (L2 + `data_4096x512` + its two FIFO/helper modules) + 4 (`GpuMcu` +
`DeviceIommu` + `MMU` + `ram_4096x8`), with no module defined twice. The block
SV is deterministic: regenerating `L2.sv`/`GpuMcu.sv` in a later batch produced
byte-identical files.

### 4.1 Verilator

Command (block flow, serial with `JOBS=2`):

```sh
SKIP_RTL=1 JOBS=2 scripts/build_sim.sh
```

Verilator 5.032, `-O0`, `--output-split 20000`, top module `AuroraTop`:
92.579 MB of sources in 43 modules became 145.85 MB in 175 C++ files;
wall time **231.6 s** (elaborate 8.7 s, convert 18.4 s, build 193.5 s,
2 threads), Verilator alloc 1.66 GB, process peak RSS 4.21 GB. The build
passed with the `L2`/`GpuMcu` modules coming from the block files
(`L2.sv`, `GpuMcu.sv`) and `picorv32.v` for the MCU's firmware core.

The monolithic Verilator build was not re-run: the block file list is 7.7 MB
*larger* than the monolithic one (standalone blocks keep extra ports), so no
Verilator wall-time improvement is claimed. The win is in elaboration and in
skipping block regeneration, not in Verilator.

### 4.2 firtool-only split

Measured by putting a `firtool` wrapper (which runs `/usr/bin/time -v`) on
`CHISEL_FIRTOOL_PATH`, so these are the firtool process's own numbers rather
than the generator total:

| Generator | firtool wall | firtool peak RSS | SV output |
|---|---|---|---|
| Monolithic `AuroraTop` | 463.5 s | 1.56 GiB | 80.9 MiB |
| Block-flow `AuroraTop` | 129.9 s | 0.85 GiB | 55.8 MiB |
| `L2` alone | 466.8 s | 0.69 GiB | 24.7 MiB |
| `GpuMcu` alone | 0.69 s | 28.5 MiB | 0.42 MiB |

The top-level firtool run is 3.6× faster and its peak RSS is 1.8× lower. The
standalone L2 run costs the same as the whole monolithic top: the L2 module
body (the 16 569-register array logic) is what dominates firtool, whether it
is nested in the top or the top of its own file. The JVM/Chisel overhead of a
generator run is ~7–13 s in every case, i.e. small next to firtool.

## 5. Functional verification

No functional RTL changed: the block sources are the same Chisel classes with
the same configuration, only elicited through a separate top-level firtool
run. Evidence on the block-flow build:

| Check | Command | Result |
|---|---|---|
| Chisel compile | `scripts/sbt.sh hw compile` | pass |
| Module partition / port ABI | `python3 scripts/check_block_abi.py --top hw/build/rtl/AuroraTop.sv --block hw/build/rtl-blocks/L2.sv --block hw/build/rtl-blocks/GpuMcu.sv --monolithic hw/build/rtl-monolithic/AuroraTop.sv` | pass: 76 L2 / 147 GpuMcu ports, no duplicate modules, monolithic table matches |
| Verilator build | `SKIP_RTL=1 JOBS=2 scripts/build_sim.sh` | pass, `build/obj_dir/aurora_sim` |
| L2 integration differential | `python3 tests/run_l2_sim.py` | **PASS**: 8 kernels (vecadd, saxpy_f32, shared_reduce, atomic_sum, l2_wbstore, coalesce_contig, l2_bench, l2_assoc), L2 on/off data byte-identical, counters/geometry/hit-miss benchmark as expected |
| MCU firmware | `python3 tests/run_gpu_mcu_sim.py` | **PASS**: 57 stages, 55 977 cycles (boot, mailbox, aperture, device IOMMU, CP ring, preemption/context restore) |
| Coalescer | `python3 tests/run_coalesce_sim.py` | **PASS**: 7 kernels, coalesced vs serialised byte-identical |
| Atomics | `python3 tests/run_atomics_sim.py` | **PASS**: 1 344 words match the emulator (RTL 3 066 cycles) |
| Vulkan CTest | `ctest --test-dir build/vulkan --output-on-failure` | **22/22 passed** (including the five RTL tests: `demo_vecadd_sim`, `demo_saxpy_sim`, `sim_backend_unit`, `demo_triangle_rtl`, `demo_cube_rtl`); total 1 231.9 s |

The ABI check is the regression guard for the split: it fails if a block port
is added/removed/retyped, if the top stops name-connecting a port (including
`clock`/`reset`), or if two of the generated files define the same module.

## 6. Limitations and follow-ups

* **No cross-block optimisation.** firtool cannot see inside `L2`/`GpuMcu` when
  elaborating the top: no cross-boundary constant propagation, dead-code
  elimination, port removal, retiming or sharing between the block and the
  rest of the top. The blocks are also elaborated without the top's
  knowledge, so a block-internal signal that only the top would have pruned is
  kept. The monolithic build remains available to measure this; the pilot
  accepts the loss because the blocks are already module-boundary-separated by
  design (the L2 is a cache with a frozen port contract; the MCU wraps a
  third-party BlackBox anyway).
* **All files are mandatory.** Simulation, lint and synthesis must be given
  `AuroraTop.sv` + `L2.sv` + `GpuMcu.sv` (+ `picorv32.v`). A missing block file
  is an unresolved-module error, not a silently smaller design. This file list
  is encoded in `scripts/build_sim.sh`; any other Verilator/ASIC flow must copy
  it.
* **Config coupling.** The block `.sv` embeds the block's parameterisation
  (widths, L2 geometry, CP context count). Changing `AuroraConfig` or the
  environment requires regenerating both blocks; `SimConfig` is shared by both
  generators and `build_blocks.sh` lists `Config.scala` as a dependency.
* **Shared submodule collision.** `GpuMcu.sv` contains a `DeviceIommu`/`MMU`
  instance (kept as separate modules in the standalone emission). A
  configuration that also elaborates `MMU` in the CUs (`useMmu = true`, the SoC
  build) would define `MMU` both in `GpuMcu.sv` and in the top, which Verilator
  rejects as a duplicate module. The block flow is therefore limited to the
  system model's `useMmu = false` configuration; unifying the emitted `MMU` is
  required before the SoC build can use it.
* **Hierarchy names change.** The block instances are emitted as `m`/`m_1`
  (the Chisel val names inside the instantiation scope), and the stubs'
  `desiredName` fixes the *module* names. The monolithic build uses `l2`/`mcu`.
  No harness depends on those names (`sim/main.cpp` drives top-level ports),
  but hierarchy/index names in waveforms differ.
* **L2 elaboration cost (main open item).** `L2.sv` is 24.7 MiB / 326 k lines
  because the L2 array state is 16 569 individual registers. Options, in
  expected-value order: (a) reuse the existing `AuroraTop.sv` when the block
  ABI is unchanged, so an L2-internal edit costs only the block emission;
  (b) restructure the tag/valid/dirty/age arrays into `SyncReadMem`-backed
  structures (functional RTL change, needs the L2 differential); (c) split the
  L2 into per-set/sub-array sub-blocks so each firtool run is smaller. (a) is
  cheap and does not change RTL; (b)/(c) are RTL changes and were out of the
  pilot's "no functional RTL change" scope.
* **Monolithic fallback.** `--monolithic` (or `AURORA_MONOLITHIC=1`) is
  byte-for-byte the pre-pilot behaviour and stays supported for comparison and
  as a fallback if a block split is ever suspect.

## 7. Remaining blocks

The pilot covers L2 and GpuMcu. The next candidates, in the order suggested by
edit frequency and ABI difficulty:

| Block | Notes |
|---|---|
| CP (`CommandProcessor`) | large, self-contained, already separately generated for `tests/cp/`; it pulls no shared submodule |
| ROP | separate `ROPGen` exists; small/medium |
| CU (`ComputeUnit`) | one module reused `numCU` times; largest remaining top body, currently still in the top |
| Rasterizer | separate `RasterizerGen`; graphics-path edits |
| SoC (`AuroraSoC`) | owns a different top (`SoCGen`); the block flow applies per block, not to the SoC top |

`MMU` must be emitted once (not per block) before a `useMmu = true` block flow
can be used.

## 8. Reproduce

```sh
source scripts/env.sh
scripts/sbt.sh hw compile
scripts/build_blocks.sh all --force
scripts/sbt.sh hw "runMain aurora.Generator build/rtl"
scripts/sbt.sh hw "runMain aurora.Generator build/rtl-monolithic --monolithic"
python3 scripts/check_block_abi.py --top hw/build/rtl/AuroraTop.sv \
  --block hw/build/rtl-blocks/L2.sv --block hw/build/rtl-blocks/GpuMcu.sv \
  --monolithic hw/build/rtl-monolithic/AuroraTop.sv
SKIP_RTL=1 scripts/build_sim.sh
python3 tests/run_l2_sim.py
python3 tests/run_gpu_mcu_sim.py
```
