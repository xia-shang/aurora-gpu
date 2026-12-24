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
                           + hw/rtl/l2_state_array.sv (L2 set-state model)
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

and does not contain any of their bodies. Its own body is the host register
file, the workgroup scheduler/completion logic, the rasterizer, one
`MemArbiter`, the perf/L2 windows, (A5d) the bounded `DmaEngine` module
(an independent physical memory master appended to the arbiter; emitted inside
`AuroraTop.sv`, not a sixth block), and (A2h) the top-only
`ProtectedDoorbell` module (a second independent line master appended after
the DMA slot; also emitted inside `AuroraTop.sv`): the pilot's top was 55.8 MiB because it
still carried the CU, the CP and the ROP. The A5d `DmaEngine` is a top-only module (its `CopyEngine` wrapper is named `DmaCopyEngine` so it does not collide with the `CopyEngine` module inside `CP.sv`); the fresh build ABI check reports `L2 266 / GpuMcu 233 / CP 416 / ROP 108 / CU 222` ports OK, with 71 Verilator modules and the same five block files (A2h/A2h.2 add no block port change: the shared engine, single-vector `0x24e0..0x253f` window and multi-vector `0x26c0..0x271f` table live in `AuroraTop.sv`, and its idle-disabled arbiter slot preserves default cycles; the fresh A2h/A2h.2 build counts are recorded in docs/06 §9).

G6.9g/G6.9g.2 bounded render-pass secondary command buffers, multi-subpass
composition and input/preserve attachment breadth add no RTL block, port, ABI
or configuration change: `vkCmdExecuteCommands`, `vkCmdNextSubpass(2)` and
per-subpass inheritance are ICD command-recording state that validates
render-pass/subpass state and submits the accepted draws through the existing
RefBackend/RTL draw/ROP path; input attachments reuse the existing texture
descriptor/`TLD` path and subpass transitions issue only a host fence/layout
state update. The five block files, top ABI and module count are unchanged and
no new MMIO window is used (the free tail `0x22d0..0x22ff` remains unused).
The combined-build top-only `ProtectedDoorbell` line master now drives the
existing `io.mem.req.bits.cachePolicy` field to zero alongside `sectorMask`
(a one-line elaboration fix only; no port/ABI change). Fresh default build for
this slice: blocks `L2 8.3 s / GpuMcu 2.1 s / CP 2.6 s / ROP 19.6 s / CU 247.3 s`,
top elaboration 11 s, ABI `L2 275 / GpuMcu 240 / CP 437 / ROP 125 / CU 238` OK,
Verilator wall 626.132 s (elab 13.437 / cvt 30.254 / bld 560.767; 271.364 MB
sources, 73 modules, 236.706 MB in 328 C++ files, 2,497.379 MB alloc).

A5d.2 adds runtime-opt-in physical graphics/compute overlap control/hazard
monitor and the `A5D2_*` window (`0x2360..0x23bf`) to the top and a second
`DrawEngine`/compute-lane scheduling state to the CP (runtime
`overlapEnable`/`overlapHazard*`/`overlapClear` inputs and an `overlapStats`
output bundle with launch-owner attribution). The combined default block flow
reports `L2 266 / GpuMcu 237 / CP 435 / ROP 124 / CU 236` ports OK; A5d.2's
branch build measured Verilator 544.438 s (72 modules, 270.895 MB -> 235.984 MB
/ 324 C++ files), with final incremental blocks `GpuMcu 5.723 s / CP 2.228 s`.

A5d.3 extends the top-only `DmaEngine` into two `DmaQueueEngine` instances
(queue 0 legacy `0x2200..0x22cf`, queue 1 compact `DMAQ_*` `0x27e0..0x283f`)
that share one serialized 64-byte-line master through an internal mux and a
fair descriptor scheduler. It adds no block port (the five block ABI counts
are unchanged), no new top-level arbiter master (still one DMA arbiter slot),
and its disabled reset state emits no traffic; the measured default Verilator
module/source/cycle counts are recorded in docs/06 §9.

## 2. Port ABI

### 2.1 Named block IO

The anonymous `IO(new Bundle { ... })` of each block was extracted, field for
field, into named bundles in `hw/src/main/scala/aurora/BlockIO.scala`; the real
modules and the stubs declare exactly the same bundle:

| Bundle | Used by | Stub (module name) | Fields |
|---|---|---|---|
| `L2IO(c)` | `L2`, `L2BlackBox` | `L2` | `in` (flipped `AuroraMemPort`), `mem`, `perfClear`, `flushStart`, `invalidate`, `flushBusy`, `flushDone`, `coh` (flipped `HostCohPort`), `dbgCohState`, `stats` (`L2Stats`) |
| `GpuMcuIO(c)` | `GpuMcu`, `GpuMcuBlackBox` | `GpuMcu` | `host` (flipped `HostBus`), `mem`, `iommuMem`, `iommuPtMem`, `cp` (`McuCpCtrl`), `cpStatus` (`McuCpStatus`), `cpOwner`, `irq`, `gpuLaunch`, `gpuStatus`, `dbgTrap` |
| `CommandProcessorIO(c)` | `CommandProcessor`, `CommandProcessorBlackBox` | `CP` | `rings` (4 × `CpRingConfig`), `ringStatus`, `irq`, `busy`, `activeCtx`, `clockCount`, `scratch`, `mem`, `launch`, `wgDone`, `raster` (`RasterCtl`), `rop` (`RopCtl`), `ropPassed`, `copyReadPolicy`/`copyWritePolicy` (G4.2g.3 3-bit COPY/FILL line hints) |
| `ROPIO(c)` | `ROP`, `ROPBlackBox` | `ROP` | `start`, `cfg` (`RopConfig`), `busy`, `done`, `passed`, `fault`, `mem` |
| `ComputeUnitIO(c)` | `ComputeUnit`, `ComputeUnitBlackBox` | `CU` | `launch`, `done`, `mem`, `mmuMem`/`mmuCfg`/`mmuFault` (only with `useMmu`), `sharedMmuReq`/`sharedMmuResp` (only with `sharedMmu`), `sharedTexReq`/`sharedTexResp`/`sharedTexStats` (only with `sharedL1t`), `tmuSliceStats` (only with `tmuSlices > 1`), `clockCount`, `coalesceEn`, `rfCollectorEn`/`rfClear` (G3.2/G3.1b opt-in RF control), `scalarExportReq`/`scalarExportEnable`/`scalarClear`/`scalarPerf` (only with A3.2 `scalarExport`), `schedShellPerf` (only with A3.4a `schedulers > 1`, 16 optional per-scheduler counter fields; default CU ABI unchanged), `perfClear`, `tmuInvalidate`, `gpuFenceReq`/`gpuFenceAck`, `l1Invalidate`, `kernelId`, `perfTraceIndex`, `perfPcIndex`, `perf` (`CuPerfCounters`, including the 12 G3.2/G3.1b RF evidence counters), `l1Req`, `l1Line`, `l1Mem`, `dbg` (`CuDebug`) |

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
`MemArbiter(c, 3)` subclass overriding `desiredName`) renames only the module
symbol; ports, behaviour and hierarchy are unchanged. The monolithic build now
emits `CuMemArbiter` + `MemArbiter` where it used to emit `MemArbiter` +
`MemArbiter_1`. The ABI checker's duplicate-module rule is the guard for any
future shared submodule.

### 2.2 Configuration is part of the ABI

Block IO widths depend on `AuroraConfig` (40-bit address, 512-bit data, four CP
contexts, L2 geometry, CU warp count, MMA/MMU presence, ...). `Generator` and
`GenBlocks` therefore share `aurora.SimConfig`, the single environment parser
for the system model (`AURORA_WARPS`, `AURORA_L2`, `AURORA_L2_WAYS`,
`AURORA_L2_SLICES`, `AURORA_MMA_SIM`, ...). A block `.sv` and the top `.sv`
must be produced with
the same environment; changing `AuroraConfig` or an `AURORA_*` switch
invalidates both. `build_blocks.sh` lists `Config.scala` as a dependency of
every block and `build_sim.sh` re-runs the top on every build.

### 2.3 Mechanical ABI check

**G3.5d sector-fill ABI note.** `AuroraConfig.sectorFill` (default `false`;
`AURORA_SECTOR_FILL=1`) is part of the same `SimConfig` contract, so the
default block builds and opt-in sector-fill block builds must use the same
environment. `AuroraMemReq`/`AuroraMemResp` carry a 2-bit `sectorMask`
sideband (bit `s` = 32-byte sector `s` at line offset 32·s) that widens the
existing 512-bit memory ports inside `AuroraMemPort` without adding a new
transaction shape; all masters drive the full mask unless they are the opt-in
L1D/L2 sector-fill path. `L2Stats` gains eleven sector-fill fields and the CU
perf bundle five L1D sector-fill fields, so the flattened `L2`/`CU`/top port
counts grow by those read-only outputs (measured after the fresh build below).
`tests/sector/run.sh` elaborates standalone L1D/L2 benches with
`AURORA_SECTOR_FILL=1` into `build/rtl-l1-sf`/`build/rtl-l2-sf`; the default
`build/rtl-blocks` build stays `sectorFill=false` and keeps the pre-G3.5d
behavior/port semantics aside from the extra sideband/stats bits. A fresh
default `JOBS=2 scripts/build_sim.sh` on this continuation revision measured
block generation `L2 7.710 s`, `GpuMcu 2.483 s`, `CP 2.353 s`, `ROP 18.070 s`,
`CU 206.210 s` (sbt block total 239 s; top 13 s), ABI `L2 266 / GpuMcu 233 /
CP 416 / ROP 124 / CU 236` all OK, and Verilator wall 455.011 s (elab 9.834 /
cvt 26.686 / bld 397.882; 270.036 MB sources in 70 modules -> 235.018 MB in
315 C++ files, 2,481.160 MB alloc).

outputs: the fresh default-block check on the combined batch-8 revision
reports `[abi] L2: 275 / GpuMcu: 240 / CP: 437 / ROP: 125 / CU: 238 ports,
all OK` (G4.2g.2 widens memory request bundles with the 3-bit `cachePolicy`
sideband and adds L2 sideband-clear/stats ports; A5d.2 adds 19 CP overlap
control/hazard/evidence ports; A2h/A3.2 default top/opt-in gates leave block
port counts unchanged). Final combined batch-8 default top elaborated in 19 s
after the `ProtectedDoorbell` cachePolicy-init integration fix; blocks
elaborated in the first pass at `L2 9.095 s / GpuMcu 2.749 s / CP 2.817 s /
ROP 21.696 s / CU 288.906 s`; Verilator 433.514 s with 73 modules / 271.345 MB
-> 236.706 MB in 328 C++ files / 2,497.312 MB alloc, command wall 7m39.72 s. (the G3.5d table before the later A2g/A2f/vary4 merges was `L2 266 /
GpuMcu 221 / CP 395 / ROP 108 / CU 180`; previous pre-G3.5d table was `L2 251
/ GpuMcu 215 / CP 384 / ROP 105 / CU 173`). The G6.5j continuation adds the `wideGroup` input and six `wide2*` evidence

G4.2g.2 widens the memory-request bundles with the 3-bit `cachePolicy` sideband (`L2 275 / GpuMcu 240 / CP 418 / ROP 125 / CU 238` in its branch build), adds the top-only `CompressedBacking` sidecar and `L2X_*` window; G4.2g.3 adds two 3-bit `copyReadPolicy`/`copyWritePolicy` inputs to `CommandProcessorIO` (the top drives them from the `MEMHINT_*` window, 0 in default builds) and an opt-in source of non-zero `cachePolicy` sideband on CP/DMA COPY/FILL data lines while the generated block files and block list are unchanged; the combined batch-8 default build row below records the final merged ABI.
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
| `L2` | 275 | 1 | — | match |
| `GpuMcu` | 240 | 1 | — | match |
| `CP` (`CommandProcessor`) | 439 | 1 | — | match |
| `ROP` | 134 | 1 | — | match |
| `CU` (`ComputeUnit`, fast) | 238 | 1 | — | match |
| `CU` (`AURORA_WIDE_SIM=1`, `numCU=2`, pre-G3.5d) | 169 | 2 | — | pass |

The `ROP` count includes the two G6.5h `RopConfig` inputs
(`alphaToCoverage`/`alphaToOne`), the G6.5j `wideMode` config input, the
continuation `wideGroup` config input, the eight `wide*` pair evidence
outputs and six `wide2*` quad evidence outputs, the G6.5j.3 `wide3Mode` config
input and eight `wide3*` early-Z evidence outputs, and the A4a/A1e `memFault`
translation-fault input. The G6.5j.4a wide 4× MSAA early-Z/Hi-Z grouping
profile adds one `wide4Mode` config input and ten `wide4*` evidence outputs
only when `c.ropWide` is true; the G6.5j.4c 8x normal continuation adds two
more opt-in config inputs (`wide4NormalMode`, `wide4Reserved`) sharing that
same evidence/counter bundle and no new MMIO or output ports. The default
`ROP` block port list therefore stays 134 and the opt-in wide profile grows
to 147 ports while keeping the default ABI exact. The opt-in wide profile
elaborates the same block files in its own
`build/rtl-rop-wide*`/`build/rtl-blocks-rop-wide*` directories
(`AURORA_ROP_WIDE=1 scripts/build_sim.sh`) with the opt-in ROP port list (147
ports including `wide4Mode`, `wide4NormalMode`, `wide4Reserved` and ten
`wide4*` outputs); the default block stays `ropWide=false`. The G6.5j.4b opt-in atomic colour RMW profile
(`AURORA_ROP_ATOM=1`) similarly adds four config inputs (`atomMode`,
`atomFormat`, `atomOp`, `atomReserved`) and seventeen `atom*` evidence outputs
only when `c.ropAtom` is true (155 ports in the opt-in atom elaboration),
leaving the default ROP block at 134 ports in its own
`build/rtl-rop-atom*`/`build/rtl-blocks-rop-atom*` directories; the default
block stays `ropAtom=false`. The G6.5j.4a fresh default build
(`JOBS=2 scripts/build_sim.sh`, wall 2,208 s including shared-lock wait)
measured `[abi] L2 275 / GpuMcu 240 / CP 439 / ROP 134 / CU 238 ports, all
OK`; blocks `L2 7.667 s / GpuMcu 2.824 s / CP 2.966 s / ROP 14.836 s /
CU 214.115 s` (sbt 244 s, top 11 s), Verilator 472.361 s (elab 8.717 /
cvt 25.658 / bld 419.077; 75 modules, 273.060 MB sources -> 238.358 MB in 335
C++ files, 2,519.938 MB alloc). The standalone opt-in ROP elaboration
uses the opt-in port list in separate `build/rop-wide/rtl/ROP.sv`: G6.5j.4a
measured 145 ports, and G6.5j.4c adds two opt-in config inputs
(`wide4NormalMode`/`wide4Reserved`) with no new outputs for 147 ports, while
the default standalone ROP elaboration stays 134 ports in
`build/rop/rtl/ROP.sv`. The G3.5d sector-fill ABI carries the 2-bit `sectorMask` fields on every
block's `AuroraMemPort` request/response and the new `SECTOR_*` read-only stats


**G6.6s multi-slice texture ABI note.** `AuroraConfig.tmuSlices` (default
`1`; `AURORA_TMU_SLICES=2|4` or `AURORA_TMU4=1` in `SimConfig`) is part of the
same configuration contract as the other opt-in profiles. The default
`tmuSlices=1` build elaborates the unchanged single `TextureUnit` path and
keeps the exact `CU.sv` port surface (single `sharedTexReq`/`sharedTexResp`/
`sharedTexStats` when `sharedL1t`). With `tmuSlices > 1` the CU instantiates
`TmuSliceUnit` (`TmuSliceScheduler` + one shared `TextureUnit`) and adds one
`TmuSliceSchedStats` output bundle to `ComputeUnitIO` (per-slice
request/response/texel/fault vectors plus request-stall, response-stall and
issue-wait cycles). It adds no cache requester ports (one shared sampler/cache
per CU unchanged). The opt-in profile builds into separate
`build/rtl-tmu<S>`/`build/rtl-blocks-tmu<S>`/`build/obj_dir_tmu<S>`
directories (`*-shared-l1t-tmu<S>` when combined with `AURORA_SHARED_L1T=1`),
so default block ABIs and cycle contracts are untouched. The new
`TMU_SLICE_*` host window (`0x2160..0x21bf`) is disjoint from every earlier
window and is checked by `tests/test_host_regs.py`; `TmuSliceUnit.sv` is also
emitted by `TmuGen` for the standalone four-requester bench. Measured ABI:
default fast build `L2 266 / GpuMcu 233 / CP 416 / ROP 117 / CU 236`; the
opt-in `AURORA_TMU4=1` proxy reports `CU 255` ports (the 19-port
`TmuSliceSchedStats` evidence bundle) with every other block port count
unchanged.
**G4.2g.3 request cache-policy hint ABI note.** The opt-in window is top-only
`MEMHINT_*` (`0x28a0..0x28c3`, 9 registers) and only populated when
`l2PolicySideband` is built; default builds read zero/ignore writes. The only
block port change is two 3-bit inputs on `CommandProcessorIO` (`copyReadPolicy`,
`copyWritePolicy`) driven by `AuroraTop` (and 0 when the window is not built or
disabled); `DmaEngine` is top-only and gains the same two inputs internally.
`CopyLineReq` (an internal bundle used inside CP/DmaEngine) adds the 3-bit
`policy` field; the external block ABI widths for `AuroraMemPort` are
unchanged. No new block file is added. Measured fresh builds: default
`JOBS=2 scripts/build_sim.sh` reports ABI `L2 275 / GpuMcu 240 / CP 439 / ROP
125 / CU 238 ports, all OK` (blocks L2 8.614 s / GpuMcu 2.484 s / CP 2.561 s /
ROP 17.883 s / CU 237.398 s, top 10 s; Verilator 541.720 s, 73 modules,
271.375 MB sources -> 236.715 MB in 328 C++ files); the combined opt-in
`AURORA_L2_LINE=128 AURORA_L2_COMP_BACKING=1 AURORA_L2_SIDEBAND=1` profile
reports the same ABI and Verilator 632.222 s (74 modules, 275.153 MB ->
246.635 MB in 338 C++ files). Prototype/helper names are unchanged except the
two new CP input ports; `tests/test_host_regs.py` pins the top-only `MEMHINT_*`
window.


**G6.6q.4a shared-L0 instruction-cache ABI note.** `AuroraConfig.sharedL0i`
(default `false`; `AURORA_SHARED_L0I=1`) is a separate opt-in profile built
into `build/rtl-shared-l0i`, `build/rtl-blocks-shared-l0i` and
`build/obj_dir_shared_l0i/aurora_sim`. `SharedL0InstructionCache` and its
`SharedL0ILineBridge` are top-only modules in `AuroraTop.sv` (not a sixth
block file); the CU block gains three opt-in client ports only when
`sharedL0i=true` (`sharedL0iReq`, `sharedL0iResp`, `sharedL0iStats`) and
removes its private L1I from the opt-in path. Default builds keep the exact
`CU.sv` port surface and the per-CU L1I; the top-only `L0I_SHARED_*` window
(`0x2840..0x289f`) is checked disjoint by `tests/test_host_regs.py` and reads
zero when the profile is off. `L0IGen` emits `SharedL0InstructionCache.sv`
for the standalone four-port bench. Unsupported combinations are rejected
loudly by `AuroraConfig` and `scripts/build_sim.sh`.

**G6.6q.4c private-L1I-plus-shared-L0I hierarchy ABI note.**
`AuroraConfig.sharedL0iHier` (default `false`; `AURORA_SHARED_L0I_HIER=1`
implies `AURORA_SHARED_L0I=1` in the environment/build profile) is a separate
opt-in profile built into `build/rtl-shared-l0i-hier`,
`build/rtl-blocks-shared-l0i-hier` and
`build/obj_dir_shared_l0i_hier/aurora_sim`; the flat G6.6q.4a directories and
ABI are unchanged. The top still instantiates the same top-only
`SharedL0InstructionCache` and `SharedL0ILineBridge` modules, but each CU
retains its private `L1I` and adds `L1ISharedL0IAdapter` internally (not a new
top or block module). The opt-in hierarchy `CU.sv` keeps the existing
`sharedL0iReq`/`sharedL0iResp`/`sharedL0iStats` client ports (now driven by the
private L1I adapter) and adds four hierarchy-only inputs
(`sharedL0iL1InvalidateGlobal`, `sharedL0iL1InvalidateAddr`,
`sharedL0iL1InvalidateAddrValid`, `sharedL0iInvalidateDrop`); the private L1I
module gains an optional `lineInvalidate` port only in this profile. Default
and flat shared-L0I `CU.sv` port surfaces are unchanged, and no new
`L0I_SHARED_*` word or other MMIO window is added (`L0I_SHARED_CTL` bit2 and
read bit8 reuse the existing 24-word window). `AuroraConfig` and
`scripts/build_sim.sh` reject hierarchy combinations loudly (hierarchy
requires `sharedL0i`, 2-way private L1I, power-of-two private sets >= 2 and
2..8 private MSHRs, plus all flat shared-L0I profile exclusions).

**G6.6q.3 shared-L0 texture-cache ABI note.** `AuroraConfig.sharedL0t`
(default `false`; `AURORA_SHARED_L0T=1`, which implies `AURORA_SHARED_L1T=1`)
instantiates `SharedL0TextureCache` only inside `AuroraTop.sv` (a top-only
module like `SharedTextureCache`, not a sixth block file). CU/block port
lists are therefore unchanged from the existing `sharedL1t`/`tmuSlices`
profiles; the top connects each CU `sharedTexReq`/`sharedTexResp` to L0 and
wires L0's single tagged downstream port to `SharedTextureCache` port 0 (the
shared L1T is elaborated with one requester port in this hierarchy). Default
`sharedL0t=false` builds elaborate none of it and read the `L0T_SHARED_*`
window as zero. The profile lives in separate directories
(`build/rtl-shared-l1t-l0t[-tmu<S>]`,
`build/rtl-blocks-shared-l1t-l0t[-tmu<S>]`,
`build/obj_dir_shared_l1t_l0t[_tmu<S>]`) so default contracts and the plain
shared-L1T profiles stay untouched; `TmuGen` emits `SharedL0TextureCache.sv`
for the standalone four-port bench and the host window `0x2600..0x265f` is
checked disjoint by `tests/test_host_regs.py`. Measured opt-in build
(`AURORA_SHARED_L0T=1 AURORA_TMU_SLICES=4`): ABI `L2 275 / GpuMcu 240 /
CP 437 / ROP 125 / CU 270` OK (L2/GpuMcu/CP/ROP blocks unchanged from the
shared-L1T/TMU profile; CU adds the four-slice requester stats ports), CU.sv
248,023 ms, top 17 s, Verilator 497.707 s (278.444 MB sources in 76 modules
into 246.561 MB / 343 C++ files, 2,600.824 MB alloc).
**G4.2g.2 L2 line/compressed-backing/sideband ABI note.** The opt-in
increment adds `AuroraMemReq.cachePolicy` (3-bit per-request policy sideband,
all existing masters drive 0), two `L2IO` inputs (`sidebandClear`,
`sidebandClearCounters`), a 10-bit `L2EccInject.bit` (the 128 B line bit index
covers the high 64 B half), and five `L2Stats` outputs
(`policySidebandReqs`/`Rejects`/`Fault`, `lineBytes`, `lineBeats`). The
separately elaborated `L2.sv` and its blackbox stub both use the shared
`L2IO`/`L2Stats` bundles, so the ABI check covers them mechanically; the
default `l2LineBytes=64`, `l2CompBacking=false`, `l2PolicySideband=false`
build keeps behavior and cycle contracts unchanged. The opt-in
`CompressedBacking` sidecar is instantiated only inside `AuroraTop.sv` when
`l2CompBacking=true` (not a sixth block file), sitting between the L2
external port and `io.mem`. `AURORA_L2_LINE=128`, `AURORA_L2_COMP_BACKING=1`
and/or `AURORA_L2_SIDEBAND=1` select the separate opt-in profile directories
(`build/rtl-l2x`, `build/rtl-blocks-l2x`, `build/obj_dir_l2x`); unsupported
combinations with slices/pipeline/banked/QoS/sector-fill/memCtl fail
elaboration loudly in `AuroraConfig`. Measured builds: fresh default
`JOBS=2 scripts/build_sim.sh` regenerated `GpuMcu 5.889 s / CP 2.827 s /
ROP 21.625 s / CU 250.754 s` (L2.sv reused from the same source), reported
ABI `L2 275 / GpuMcu 240 / CP 418 / ROP 125 / CU 238 ports, all OK` and
Verilator **511.083 s** (elab 14.173 / cvt 34.435 / bld 441.211; 72 modules,
270.606 MB sources -> 235.660 MB in 323 C++ files, 2,487.148 MB alloc);
the opt-in profile regenerated `L2 12.867 s / GpuMcu 2.247 s / CP 2.750 s /
ROP 19.069 s / CU 199.002 s`, reported the same ABI and Verilator
**562.148 s** (elab 11.249 / cvt 30.530 / bld 499.551; 73 modules,
274.355 MB sources -> 245.527 MB in 333 C++ files, 2,543.715 MB alloc).
outputs, so the ROP interface stays at the default block port count (134 in
the current merged ABI); the opt-in wide elaboration adds the optional
`ROP_WIDE4_*` and batch-13 `ROP_FULL_*` inputs/outputs only when
`AuroraConfig.ropWide` is true, and the opt-in atom elaboration widens
`atomFormat` to three bits only when `ropAtom` is true. Default block ABI,
cycle contracts and host windows remain unchanged; the new `ROP_FULL_*`
window at `0x2a00..0x2a3c` is checked disjoint by `tests/test_host_regs.py`.
The combined batch-8 default build row records the final measured counts. The G3.2/G3.1b increment adds two RF control inputs and twelve RF perf-counter
outputs to `ComputeUnitIO`, hence CU 222 -> 236 after the A2f/rfbank merges. The A4a/A1e top also elaborates `GfxMemTranslator`/`GfxVMU` inside
`AuroraTop.sv` (no duplicate module with `GpuMcu.sv`'s `MMU`). The standalone blocks keep ports that
firtool drops from the monolithic instance (unused or optimised away in
context); the top connects all of them,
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
scripts/build_blocks.sh --parallel 4     # stale blocks in up to 4 JVMs (§4.4)
BLOCK_JOBS=auto scripts/build_blocks.sh  # one JVM per stale block
scripts/sbt.sh hw "runMain aurora.Generator build/rtl"

# 3. Build the Verilator model from the six SV files.
SKIP_RTL=1 scripts/build_sim.sh          # or without SKIP_RTL to do 1+2 first
BLOCK_JOBS=4 scripts/build_sim.sh        # same, with parallel block generation
scripts/build_sim.sh --parallel 4

# Wide A3 shader-cluster model (2 CUs x 4 warps in one cluster) in its own
# rtl-wide / rtl-blocks-wide / obj_dir_wide directories:
AURORA_WIDE_SIM=1 scripts/build_sim.sh

# G4.2g.2/G4.2g.3 opt-in 128 B L2 / compressed backing / per-request sideband
# profile (also enables CP COPY/FILL + async DMA request hint emission):
AURORA_L2_LINE=128 AURORA_L2_COMP_BACKING=1 AURORA_L2_SIDEBAND=1 \
  scripts/build_sim.sh
python3 tests/run_cluster_sim.py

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
| `hw/build/rtl-blocks-wide/*.sv` | `AURORA_WIDE_SIM=1 scripts/build_sim.sh` (via `GenBlocks`) |
| `hw/build/rtl-wide/AuroraTop.sv` | `AURORA_WIDE_SIM=1 scripts/build_sim.sh` (via `Generator`) |
| `build/obj_dir_wide/aurora_sim` | `AURORA_WIDE_SIM=1 scripts/build_sim.sh` |
| `hw/build/rtl-tmu<S>`, `hw/build/rtl-blocks-tmu<S>`, `build/obj_dir_tmu<S>/aurora_sim` | `AURORA_TMU_SLICES=2|4` / `AURORA_TMU4=1 scripts/build_sim.sh` (G6.6s opt-in requester slices) |
| `hw/build/rtl-shared-l1t-l0t[-tmu<S>]`, `hw/build/rtl-blocks-shared-l1t-l0t[-tmu<S>]`, `build/obj_dir_shared_l1t_l0t[_tmu<S>]/aurora_sim` | `AURORA_SHARED_L0T=1 [AURORA_TMU_SLICES=4] scripts/build_sim.sh` (G6.6q.3 opt-in shared L0 over shared L1T) |
| `hw/build/rtl-phys-tmu[-shared-{l1t,l0t,hier}]`, `hw/build/rtl-blocks-phys-tmu[-shared-{l1t,l0t,hier}]`, `build/obj_dir_phys_tmu[_shared_{l1t,l0t,hier}]/aurora_sim` | `AURORA_PHYS_TMU=4 [AURORA_SHARED_L1T=1|AURORA_SHARED_L0T=1|AURORA_SHARED_HIER=1] scripts/build_sim.sh` (G6.9g/rptmux + Batch-15 G6.6q.4 physical 4-TMU shared hierarchy) |
| `hw/build/rtl-shared-l0i`, `hw/build/rtl-blocks-shared-l0i`, `build/obj_dir_shared_l0i/aurora_sim` | `AURORA_SHARED_L0I=1 scripts/build_sim.sh` (G6.6q.4a opt-in shared L0 instruction-line cache) |
| `hw/build/rtl-shared-l0i-hier`, `hw/build/rtl-blocks-shared-l0i-hier`, `build/obj_dir_shared_l0i_hier/aurora_sim` | `AURORA_SHARED_L0I_HIER=1 scripts/build_sim.sh` (G6.6q.4c opt-in private-L1I plus shared-L0I hierarchy; implies `AURORA_SHARED_L0I=1`) |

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
| Cold total (top + all blocks) | 480.0 s | ~151 s |
| Cold Verilator build (5 blocks) | not re-run | 186.8 s |

The **monolithic column is the pre-macro pilot batch**, kept as the A/B
baseline for the split. The §4.3 macro applies to the monolithic flow too and
cuts its firtool from 467.3 s to ~98 s (branch measurement), so the current
monolithic cost is well below 480 s; the block flow is the default and its
numbers above are the macro build.

Block generation (one JVM, serial, same batch):

| Block | End-to-end | firtool | firtool peak RSS | `.sv` size | Lines | Modules |
|---|---|---|---|---|---|---|
| `L2` | 3.0 s | 0.80 s | 26.1 MiB | 419 KB | 5 497 | 4 |
| `GpuMcu` | 1.18 s | 0.57 s | 27 MiB | 0.43 MB | 5 503 | 4 |
| `CP` | 0.70 s | 0.34 s | 22 MiB | 0.23 MB | 2 375 | 2 |
| `ROP` | 0.32 s | 0.10 s | 17 MiB | 0.04 MB | 615 | 1 |
| `CU` | 124.7 s | 120.8 s | 887 MiB | 57.9 MB | 671 979 | 20 |

The `L2` row is the §4.3 set-state macro. Before it the L2 was 462.0 s /
459.3 s firtool / 752 MiB / 25.9 MB / 326 037 lines, i.e. the one block the
block split did not speed up; §4.3 removes that outlier. The other rows are
unchanged measurements from the same batch.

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
* **L2 edit:** **fixed by §4.3.** The standalone L2 used to be 462 s / 25.9 MB
  because its 16 569-register tag/valid/dirty/age array became one 274 888-
  line `always @(posedge)` block. That state now lives behind the external
  `L2StateArray` macro: `L2.sv` emission is 0.80 s of firtool (3.0 s
  end-to-end) and 419 KB, and the top file does not change for an L2-internal
  edit. The L2 is no longer the block-flow outlier.

### 4.1 Verilator

Command (block flow, serial with `JOBS=2`):

```sh
SKIP_RTL=1 JOBS=2 scripts/build_sim.sh
```

Verilator 5.032, `-O0`, `--output-split 20000`, top module `AuroraTop`: the
file list is `L2.sv` + `GpuMcu.sv` + `CP.sv` + `ROP.sv` + `CU.sv` +
`AuroraTop.sv` + `hw/rtl/l2_state_array.sv` + `sim/main.cpp` +
`picorv32.v` (~57.6 MB, 690 763 lines of design SV). The macro model is a
required source in both the block and monolithic flows; a missing one is an
unresolved-module error, not a silently smaller L2. Verilator reported
**97.189 MB of sources in 44 modules becoming 96.977 MB in 167 C++ files**
(alloc 1.05 GB); wall time **186.8 s** (elaborate 3.7 s, convert 9.6 s, build
167.1 s, 2 threads) from an empty `build/obj_dir`.

For comparison, the reverted register-array build was 150.270 MB of sources in
43 modules, 145.90 MB in 175 C++ files, 248.9 s (`build/logs/sim_l2revert.log`).
The macro build is one module more (the `L2StateArray` instance) but 35 % less
input, 33 % smaller C++ and ~25 % faster to build, because the 25.5 MB
`always` block that used to implement the L2 set state is no longer part of
Verilator's input. A CU edit still re-runs Verilator over `CU.sv` (55.3 MiB,
the remaining heavyweight block), but the design input is now ~57.6 MB instead
of ~85.1 MB.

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

### 4.3 L2 set-state macro (the one block-internal RTL change)

`L2StateArray` (`hw/src/main/scala/aurora/L2Array.scala`) is the only functional
RTL change in this increment: the L2's four-way `{tag, valid, dirty, age}`
state is no longer 16 569 individual Chisel registers. Each set is one
`SETW = ways * (tag + age + 2)`-bit word in an external macro:

| Port | Direction | Meaning |
|---|---|---|
| `clock`, `reset` | in | synchronous active-high reset clears every word |
| `r0_addr`/`r0_data` | in/out | combinational read, accept-path tag lookup (L2 hit counters) |
| `r1_addr`/`r1_data` | in/out | combinational read for the slot / flush / coherence / fill engine |
| `we`/`waddr`/`wdata` | in | one whole set word per cycle |
| `clear` | in | drop valid+dirty of every line in one cycle (`L2.invalidate`) |

The word layout (way `w` at `[w*WAYW +: WAYW]`) is
`{age, comp-tag, dirty, valid, tag}`, matching `L2.scala`'s
`packWay`/`setWay` helpers. The G4.2b compression tag is two bits per sector
(way width `TAGW + AGEW + SECTORS*(2 + COMPW)`); it is part of the same single
wide set word, so the hit path knows a line is fully compressed without an
extra lookup and the data array can be skipped. Behaviour is the former
register array's exactly: a read in the cycle of a write returns the *old*
word, `we` updates at the clock edge, `clear` has priority over `we` (the L2
only asserts it in `idleNoWork`), and reset clears every set to zero. The L2
builds each next word from the current read, so the tag-hit path, the flush
scanner, the G4.3 coherence FSM and the fill path keep their cycle counts. The
L2 unit TB is cycle-for-cycle identical (44 checks, 349 cycles) and `tests/l2`
covers the single-write-port arbitration.

The behavioural model is `hw/rtl/l2_state_array.sv`; firtool treats it as an
opaque `external module`, so the L2 block's firtool run is **459.3 s → 0.80 s
(~575×; the branch's earlier run measured 414.2 s → 0.80 s, 518×)** and its
output is 25.9 MB / 326 037 lines → 419 KB / 5 497 lines. With
`AURORA_L2_SLICES=2|4|8|16` the wrapper instantiates that many `L2Slice` cores
(each an `L2` with a fixed slice id) and therefore one `L2StateArray` macro
per slice, or two per slice when `AURORA_L2_BANKED=1` splits the set state
into even/odd banks; the per-slice set count is `SETS / slices` and the port
contract above is unchanged. The per-slice L2 counter vectors widened to 16
slots (the L2 block now has 266 ports in the default build: 251 before G3.5d plus the 4 `sectorMask` sideband fields and 11 sector-fill stats outputs) and the top
connects the extra ports; the ABI check passes for the default and 16-slice
pipelined/banked/QoS builds. Measured elaboration/build cost for the opt-in
16-slice pipelined+banked+QoS model (`AURORA_L2_SLICES=16 AURORA_L2_PIPE=1
AURORA_L2_BANKED=1 AURORA_L2_QOS=1`, separate `build/rtl-blocks-l2pipe16` /
`build/obj_dir_l2pipe16`): `L2.sv` 26.0 s (vs 6.6 s at 1 slice in the
current default build), `CU.sv` 185.8 s (the `l2Pipe=true` CU), Verilator 303.8 MB sources in 82 modules ->
276.4 MB in 430 C++ files, wall 474.1 s with `JOBS=2`, peak allocator usage
2.8 GB. The default 1-slice build is 244.9 MB sources, 64 modules, 278 C++
files, 445.6 s, 2.2 GB. Verilator always needs the `AURORA_VMEM_KB`
address-space limit and the shared build flock; do not run multiple Verilator
builds at once (see `scripts/build_sim.sh`).

#### Why it was briefly reverted, and why it is kept

Master reverted the macro in `55a4c04` with "IOMMU page-table reads and L2
regression fail". Re-verifying the same tree on a clean build shows that
neither failure belongs to the macro:

* **MCU/IOMMU/ctx1.** The failing run (`build/logs/mcu_revert.log`) booted a
  **2476-byte** `build/gpu-fw/gpu_fw.bin`, an image older than the
  `sw/gpu-fw` sources (the current image is 5876 bytes). That image predates
  `0761d21` ("route the MCU aperture through the device IOMMU"), so the
  `mcu-iommu-*` and ctx1 stages were simply not in the firmware. After
  rebuilding the image, the same RTL passes all **84 stages / 65 376 cycles**
  — and the failing log was taken *after* the revert, i.e. on the reverted
  build. `tests/run_gpu_mcu_sim.py` now rebuilds an image that is older than
  its sources even when `--skip-build` is passed, and prints its size.
* **`run_l2_sim.py` "hang".** The default model is `-O0` and runs at roughly
  1.5 ms per cycle; `l2_bench` alone is 78 842 cycles (~2 min per on/off side),
  so the full 8-kernel on/off matrix is ~5 min. A run killed inside `l2_bench`
  is a timeout, not a hang: the post-revert `build/logs/l2_revert.log` stops
  after the seventh `assembled …` line and `l2_revert2.log` later completed
  the same build. The macro build is strictly smaller and ~25 % faster to
  build than the register-array one, so it cannot be the cause of a slowdown.
  `run_l2_sim.py` now flushes a per-kernel progress line so a killed run
  identifies the slow kernel.

Limits, kept deliberately explicit:

* This file is a **simulation** model. Synthesis must bind `L2StateArray` to a
  2R1W register file, or to a 1R1W synchronous SRAM (which costs one tag-lookup
  cycle and needs the L2 FSM re-timed). The port list is the contract.
* One clocked write port assumes at most one state engine writes per cycle.
  Slot, flush, coherence and fill are mutually exclusive today; a future
  engine must share the port rather than add a second one.
* `clear` is one-cycle bulk over all 1024 sets (fine at simulation scale; an
  SRAM macro would pipeline or serialise it).
* The read is combinational, so the tag lookup keeps its current cycle. A
  synchronous-read model would add a cycle and change the L2's timing.

### 4.4 Parallel block elaboration

The blocks are independent top-level firtool runs, so `build_blocks.sh` can
elaborate them in separate JVMs instead of serially inside one sbt `runMain`:

```sh
scripts/build_blocks.sh --parallel 4     # stale blocks, at most 4 JVMs
scripts/build_blocks.sh --parallel       # one JVM per stale block
BLOCK_JOBS=auto scripts/build_blocks.sh  # same through the environment
BLOCK_JOBS=4 scripts/build_sim.sh        # plumbed through the full build
scripts/build_sim.sh --parallel 4
```

Mechanics:

* one `sbt export Compile/fullClasspath` run compiles if needed and prints the
  runtime classpath;
* each stale block then runs
  `java -Xmx6G -Xss16M -cp <classpath> aurora.GenBlocks <out> <block>` from
  `hw/`, up to N at a time (N defaults to the number of stale blocks and is
  capped by it);
* there is no shared Chisel state and no `hw/target` lock contention: every
  block writes exactly its own `{L2,GpuMcu,CP,ROP,CU}.sv`. The top is still
  generated afterwards by one `Generator` run;
* per-block logs go to `hw/build/rtl-blocks/.logs/<block>.log`; a failed JVM's
  output file is removed so the staleness check cannot accept a partial file,
  and the script exits non-zero;
* a single stale block keeps the pre-existing single-sbt-JVM path (there is
  nothing to parallelise and the classpath export would only add startup cost);
* `build_sim.sh` runs `check_block_abi.py` after generation for both the serial
  and the parallel path, so a duplicated module or a mis-connected port still
  fails before Verilator.

Measured on the same host (28 cores, 30 GiB; `all --force`; block generation
only — the top is not included; each parallel row includes the ~5 s classpath
export, each serial row the sbt/JVM startup):

| Jobs | Wall | Speedup | Longest block in that run |
|---|---|---|---|
| serial, one JVM | 141.7 s | 1.00× | `CU` 129.9 s |
| `--parallel 2` | 136.8 s | 1.04× | `CU` 125.4 s |
| `--parallel 4` | 135.6 s | 1.05× | `CU` 127.0 s |
| `--parallel 8` (5 blocks → 5 JVMs) | 132.4 s | 1.07× | `CU` 126.9 s |

With the §4.3 L2 macro in place the CU is 92–96 % of the serial block time, so
parallelism can only overlap the L2 and the three sub-second blocks with it:
the structural saving is the ~9 s between 141.7 s and 132.4 s, and the
run-to-run spread (host load, CU firtool 125–130 s) is of the same order. Jobs
beyond 2 change almost nothing because only the CU is heavy. A single block JVM
costs ~2 s more than its serial share (L2 3.9 s → 3.3–3.4 s, CP 0.75 s → 2.5–2.9 s),
so for a set of cheap stale blocks the serial path is still the right choice.

The feature was added for the **pre-macro** L2, where the overlap was large
(branch base `55a4c04`, same host; block generation only):

| Jobs | Wall | Speedup | `L2` | `CU` |
|---|---|---|---|---|
| serial, one JVM | 504.3 s | 1.00× | 403.1 s | 93.0 s |
| `--parallel 2` | 351.4 s | 1.43× | 345.6 s | 107.3 s |
| `--parallel 4` | 375.2 s | 1.34× | 370.1 s | 85.6 s |
| `--parallel 8` (5 JVMs) | 400.1 s | 1.26× | 394.3 s | 93.9 s |

There the L2's 400 s firtool run and the CU's 90–125 s run overlap almost
completely and the ~125 s CU is removed from the critical path; the spread
between 2/4/8 jobs is L2 run-to-run variance (345–394 s), not a job-count
effect. This is the configuration in which `BLOCK_JOBS` is worth setting; with
an L2 this cheap the remaining lever is splitting the CU itself (§6).

Memory: each JVM runs with `-Xmx6G` and its firtool child peaks at 26 MiB (L2)
to ~865 MiB (CU); five concurrent blocks are far below the host's 30 GiB, and
the `AURORA_VMEM_KB` address-space `ulimit` still applies to every child.

## 5. Functional verification

The block split itself changes no functional RTL: the block sources are the
same Chisel classes with the same configuration, only elicited through separate
top-level firtool runs (the only symbol change is `MemArbiter` →
`CuMemArbiter` for the CU-internal arbiter, §2.1). The one functional change is
the L2 set-state macro (§4.3), covered by the L2 differential and the L2 unit
bench below. Evidence on the block-flow build:

| Check | Command | Result |
|---|---|---|
| Chisel compile | `scripts/sbt.sh hw compile` | pass |
| Module partition / port ABI | `python3 scripts/check_block_abi.py --top hw/build/rtl/AuroraTop.sv --block …/L2.sv --block …/GpuMcu.sv --block …/CP.sv --block …/ROP.sv --block …/CU.sv --monolithic hw/build/rtl-monolithic/AuroraTop.sv` | pass: current default ABI `L2 275 / GpuMcu 240 / CP 439 / ROP 134 / CU 238`, every instance fully name-connected, no duplicate modules, all five monolithic tables match (historical pilot port counts 76/147/179/35/121 retained in history) |
| Verilator build | `JOBS=2 scripts/build_sim.sh` (clean) | pass, `build/obj_dir/aurora_sim` (Verilator wall 519.755 s; 75 modules; 339 C++ files; pre-merge fresh-baseline RC1 metrics in `docs/06` §13; merged fresh rebuild blocked by shared-lock queue) |
| L2 integration differential | `python3 tests/run_l2_sim.py` | **PASS**: 9 kernels (vecadd, saxpy_f32, shared_reduce, atomic_sum, l2_wbstore, coalesce_contig, l2_bench, l2_assoc, l2_zero), L2 on/off data byte-identical, counters/geometry/hit-miss benchmark/compression as expected |
| L2 unit bench (MSHRs, hit-under-miss, flush/invalidate, coherence, atomics) | `tests/l2/run.sh` | **PASS**: 44 checks, cycle-identical 349 cycles |
| Atomics | `python3 tests/run_atomics_sim.py` | **PASS**: 1 344 words match the emulator (RTL 3 066 cycles) |
| Coalescer | `python3 tests/run_coalesce_sim.py` | **PASS**: 9 kernels (7 existing + 2 64-bit), coalesced vs serialised byte-identical |
| Smoke (vecadd/saxpy/shared reduce) | `python3 tests/run_smoke_sim.py` | **PASS**: 1 536 words each, 1 018/6 138/3 066 cycles |
| G3 slice | `python3 tests/run_g3_sim.py` | **PASS**: two-warp scheduler and shared-bank probe counters |
| MCU firmware (CP ring via MCU, IOMMU, preemption, A2 queue scheduler) | `python3 tests/run_gpu_mcu_sim.py` | **PASS**: current 202-stage firmware evidence in `docs/06` §9 (14,788-byte firmware; historical A2d 1,337,984-cycle run); block-flow pilot row retained as history |
| A2f mid-WG checkpoint/restore + spill master plumbing | `python3 tests/run_preempt_ckpt_sim.py` | **PASS**: repeated multi-context mid-WG resume, spill dump/evidence and rejection matrix (see docs/06 §9) |
| CP unit bench (`CP.sv`'s module class) | `tests/cp/run.sh` | **PASS**: 0 failures, 131 cycles, 8 launches, 1 raster start, 1 ROP start |
| A3 wide shader-cluster model (`AURORA_WIDE_SIM=1`) | `AURORA_WIDE_SIM=1 scripts/build_sim.sh`; `python3 tests/run_cluster_sim.py` | **PASS**: wide `CU.sv` 544.4 s / 222 MB; ABI check `CU: 169 ports, 2 top instance(s)`, `[abi] OK`; fast ABI `CU: 167 ports, 1 top instance(s)`; corpus 1,536 words per smoke/G3 kernel + 256 `cluster_grid` + 256 `cluster_warps` (wide-only block 128) + 384 mixed match the emulator on both models; `cluster_grid` grid 8 x block 32 fast 10,055 / wide 5,052 grid cycles (1.99x); `cluster_warps` grid 2 x block 128 wide 440 grid cycles, both CUs `warp_issued=[16,16,16,16]` and `max_pending=4`; 27 aggregate counters equal the sum of both CU windows |
| ROP unit bench (`ROP.sv`'s module class) | `python3 tests/rop/run_rop.py` | **PASS**: 10/10 jobs match the reference model (depth/blend/viewport/fault cases) |

The ABI check is the regression guard for the split: it fails if a block port
is added/removed/retyped, if the top stops name-connecting a port (including
`clock`/`reset`), if a module is defined in two generated files, or if a
block's port table diverges from the monolithic one.

**G6.6r.2/G6.6r.3 ASTC breadth elaboration note.** The bounded ASTC
1..4-partition, non-standard-footprint, HDR-profile-to-UNORM8 and
descriptor-validation changes live entirely inside the existing
`AstcDecode`/`TextureUnit` combinational logic in the `CU` block. G6.6r.3
adds the four-partition CEM/class-M configuration, `hash52` `d` partition term
and fourth endpoint offset inside the same `AstcDecode` object. They add no
block port, top-level instantiation, host MMIO window or performance register,
so the `CU`/top port ABI and every default cycle contract remain unchanged;
the regenerated CU block and fresh-build evidence are recorded in
`docs/06-verification.md` §9.

Not re-run in this batch, and why: the Vulkan CTest matrix
(currently 270 configured entries / 161 `SKIP_RETURN_CODE` rows with
`AURORA_SIM` configured; see `docs/06-verification.md` §13 for the RC
regression evidence) and the `tests/graphics/run_triangle.py` render (a
128x128 triangle needs over a million modelled cycles in this model, tens of
minutes). Both exercise the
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
  `AuroraTop.sv` + all five block `.sv` + `hw/rtl/l2_state_array.sv` (the L2
  set-state model) + `picorv32.v`. A missing file is an unresolved-module
  error, not a silently smaller design. This file list is encoded in
  `scripts/build_sim.sh`; any other Verilator/ASIC flow must copy it.
* **Config coupling.** A block `.sv` embeds its parameterisation (widths, L2
  geometry/slice count/banked/QoS switches, CP context count, CU
  count/cluster grouping, warp count, LSU slot count, MMA/MMU presence).
  Changing `AuroraConfig` or the environment requires regenerating every
  block; `SimConfig` is shared by both generators and `build_blocks.sh` lists
  `Config.scala` and `SimConfig.scala` as dependencies. The staleness check
  does not hash the environment, so use a separate output directory per
  profile (`AURORA_L2_SLICES`/`AURORA_L2_PIPE`/`AURORA_L2_BANKED`/
  `AURORA_L2_QOS` builds need their own RTL/block/object dirs; `build_sim.sh`
  accepts `AURORA_RTL_DIR`/`AURORA_BLOCK_RTL_DIR`/`AURORA_OBJ_DIR`/

  `AURORA_SIM_NAME`). The G3.2/G3.1b RF profile
  (`AURORA_RF_BANKS`/`AURORA_OP_COLLECTOR_ENTRIES`) auto-selects its own
  `build/rtl-rf`, `build/rtl-blocks-rf` and `build/obj_dir_rf/aurora_sim_rf`
  directories; the A3.2 opt-in scalar/export profile
  (`AURORA_SCALAR_EXPORT=1`) likewise selects `build/rtl-scalar`,
  `build/rtl-blocks-scalar` and `build/obj_dir_scalar/aurora_sim_scalar`
  (and is rejected when combined with other opt-in profiles); the A3.4a
  multi-scheduler warp shell (`AURORA_SCHEDULERS=2|4`, with `AURORA_WARPS`
  >= schedulers and divisible; optionally combined with `AURORA_RF_BANKS`/
  `AURORA_OP_COLLECTOR_ENTRIES`, which adds a `-rf<B>e<E>` suffix) selects
  `build/rtl-sched<S>...`, `build/rtl-blocks-sched<S>...` and
  `build/obj_dir_sched<S>.../aurora_sim_sched<S>...` and is rejected with
  other opt-in profiles; invalid scheduler counts/warp geometry reject
  before elaboration; other profiles should be built in place only with
  `--force`.
  `AURORA_SIM_NAME`) or pass `--force` when switching switches in place.
  The G4.2g memory controller is likewise top-only and opt-in
  (`AURORA_MEMCTL=1`): when off, `MemController.scala` is not instantiated
  and the default `AuroraTop.sv`/block ABI is unchanged; an opt-in build
  emits `MemController` inside the top elaboration output and should use its
  own RTL/object dirs (`build/rtl-memctl-top`, `build/obj_dir_memctl`).
  `tests/memctl/run.sh` elaborates the standalone controller module into
  `hw/build/rtl-memctl` and needs no new block port. Measured on this
  revision: default fresh `JOBS=2 scripts/build_sim.sh` kept ABI `L2 266 /
  GpuMcu 233 / CP 416 / ROP 108 / CU 222` and Verilator 570.865 s (69 modules,
  264.189 MB sources → 229.068 MB in 310 C++ files, 2,434.402 MB alloc); the
  opt-in `AURORA_MEMCTL=1` top build reused the unchanged blocks and
  compiled 70 modules / 264.331 MB → 229.723 MB in 314 C++ files in 564.115 s
  (2,436.984 MB alloc), same block ABI.
  The A3.2 branch slice fresh-build measurements: default blocks 242 s + top
  10 s + Verilator 468.563 s (72 modules, 270.598 MB → 235.697 MB / 323 C++
  files, 2,487 MB alloc), ABI `L2 266 / GpuMcu 237 / CP 416 / ROP 124 / CU
  236` OK; opt-in scalar top 11 s reusing scalar blocks (scalar block pass
  299 s; CU 263.492 s) + Verilator 523.657 s (74 modules, 271.173 MB →
  236.001 MB / 329 C++ files, 2,491.566 MB alloc), ABI `L2 266 / GpuMcu 237 /
  CP 416 / ROP 124 / CU 249` OK (scalar profile adds the optional `scalar*`
  CU ports; default CU port count stays 236).
  Elaborating 16 L2 slices multiplies the L2 block generation time (~26 s
  measured) and 2x state macros per slice when banked; Verilator source size
  grows from 245 MB (default 1 slice) to 304 MB (16-slice pipe/banked/QoS) and
  peak memory to ~2.8 GB with `JOBS=2` (safe within the 30 GB host, but do not
  overlap builds; the shared flock serialises them).
* **Shader cluster is a grouping, not a shared block.** `clusterCUs` groups
  complete CUs in `AuroraConfig`/`AuroraTop` for dispatch/telemetry; the CUs in
  a cluster do not share an LDS, register file, export path or SIMD datapath.
  The wide model has 2 CU instances of the same `CU` module and the ABI check
  requires every instance's port set to match. True per-SIMD32 datapaths,
  full scalar/uniform scheduler split, 64+ GPR/thread physical RF, per-lane
  fragment export bus, wave64 and a physical four-scheduler SM remain future
  A3 work; the bounded opt-in index-banked vector RF / operand collector
  (`rfBanks`, `operandCollectorEntries`), the bounded opt-in scalar ALU +
  scalar export bus (`scalarExport`) and the bounded opt-in multi-scheduler
  warp shell (`schedulers=2|4`; separate optional `CU` `schedShellPerf` port
  only in that profile, plus an optional top-level debug evidence port and
  `scheduler_shell` perf JSON object; no new MMIO window) add small CU/RTL
  state in their opt-in profiles and leave the default CU elaboration/cycle
  contracts unchanged. The scheduler shell is 2/4 scheduler contexts
  time-multiplexed over the existing single shared issue slot, not four
  physical SIMD32 datapaths or a full four-scheduler SM.
* **Shared submodule collision (MMU).** `GpuMcu.sv` contains a
  `DeviceIommu`/`MMU` instance. The G4.4 continuation invalidation protocol
  adds four external device-IOMMU invalidation/ack ports to `GpuMcuIO`
  (`iommuInvAll`, `iommuInvPasid`, `iommuInvPasidVal`, `iommuInvAck`), so the
  opt-in block ABI increases accordingly; the default `tlbInvalidation=false`
  build ties them to zero/false and keeps the module absent from
  `AuroraTop`. In the opt-in `AURORA_TLB_INV=1` profile the full block ABI
  check passes with `L2 266 / GpuMcu 237 / CP 416 / ROP 117 / CU 236` ports
  (`GpuMcu` +4 from the device-IOMMU invalidation/ack ports). (The G4.4
  two-stage graphics path deliberately
  names its internal stage-1/stage-2 Sv39 instances `StageMmu` and (G4.4.3
  nested) `NestedStageMmu`, distinct from `MMU`, so the top and `GpuMcu.sv`
  still share no duplicate module definition. G4.4.3 adds no block source,
  block port, or new host window: it extends the top-only `TwoStageMmu` and
  `GfxMemTranslator` and uses `TS_MMU_CTL` bit1 / capability bit5 / status
  bit4 inside the existing `0x1d80..0x1def` window. A fresh default block-flow
  build on this branch reports `L2 275 / GpuMcu 240 / CP 437 / ROP 125 / CU
  238` ports (all OK), 74 Verilator modules and no duplicate
  `MMU`/`StageMmu`/`NestedStageMmu` definition; the NestedStageMmu/StageMmu
  instances live only in the top's `GfxMemTranslator`/`TwoStageMmu` hierarchy.) With
  `useMmu = true` (the SoC build) each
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
* **L2 set-state macro (§4.3).** The former 25.9 MB / 326 k-line `L2.sv` is now
  419 KB / 5 497 lines with 0.80 s of firtool, because the 16 569-register
  tag/valid/dirty/age array is the external `L2StateArray`. The model
  `hw/rtl/l2_state_array.sv` is a required Verilator source in both flows and
  is a **simulation** model: synthesis must bind it to a 2R1W register file
  (or a 1R1W SRAM plus one tag-lookup cycle). The single write port is a real
  constraint (one state engine writes per cycle). The L2 `data` array and all
  policy (MSHR, writeback, atomics, flush, coherence, age-LRU) are unchanged,
  and `tests/l2` + `run_l2_sim.py` cover the macro build.
* **CU elaboration cost.** At 120.8 s, `CU.sv` is the second-largest firtool
  run and the reason a CU edit is still 3.3× rather than 100× cheaper. The
  same options apply (reuse the top; or split the CU into core/L1/shared-memory
  sub-blocks, which is the natural next increment).
* **Monolithic fallback.** `--monolithic` (or `AURORA_MONOLITHIC=1`) is the
  pre-pilot behaviour modulo the `CuMemArbiter` symbol, and stays supported
  for comparison and as a fallback if a block split is ever suspect.
* **A2h top-only engine.** `ProtectedDoorbell` follows the A5d pattern: it is
  instantiated directly in `AuroraTop.scala` (emitted into `AuroraTop.sv`, not
  a sixth block), so the five-block port ABI and the `GpuMcu`/`CP` blocks are
  unchanged. It contributes one extra internal arbiter slot appended after
  `dmaArbSlot`; reset disabled and masked means it issues no request/traffic
  and leaves the existing default cycle contracts exact. Its `A2H_*` window
  `0x24e0..0x253f` is integrated in the top host read mux and host write
  decode; `sim/main.cpp` mirrors the constants for directed scripts. Fresh
  A2h default build (all blocks regenerated because `Host.scala` changed):
  ABI `L2 266 / GpuMcu 237 / CP 416 / ROP 124 / CU 236` ports OK, 73 Verilator
  modules, 270.754 MB sources -> 235.916 MB in 326 C++ files, Verilator wall
  483.550 s; see docs/06 §9. The host read-mux helper was restored in this
  branch because the base merge had left a stale `hostRdataMux()` reference;
  the restored helper covers all existing windows including the new A2H
  window.
* **A2h.2 top-only multi-vector table (no ABI change).** The bounded
  multi-vector message-interrupt table is implemented inside the same
  top-only `ProtectedDoorbell` module and reuses its existing line master, so
  it adds no block, port, arbiter slot or Verilator module-count change. Its
  disjoint `A2H_MV_*` window `0x26c0..0x271f` is added to the top `pdmInGlobal`
  host decode alongside `A2H_*` and mirrored in `sim/main.cpp`; reset
  disabled/masked means zero added memory traffic and exact default cycle
  contracts. `ProtectedDoorbell.scala` also initializes the G4.2g.2
  `cachePolicy` request field to 0 alongside `sectorMask` (the merged base
  integration fix). Fresh A2h.2 default build: blocks `L2 6.664 s / GpuMcu
  2.030 s / CP 2.066 s / ROP 13.491 s / CU 208.397 s` (sbt 235 s), top 11 s,
  ABI `L2 275 / GpuMcu 240 / CP 437 / ROP 125 / CU 238` ports OK (same five
  block files; top-only engine), Verilator 476.262 s / 73 modules / 271.489 MB
  -> 236.897 MB in 328 C++ files / 2,499.531 MB alloc; build wall 36m8.651 s
  including shared-lock wait. `a2h2_mvec_rtl` PASS 34,115 cycles / 152 checks
  / 4 dumps; see docs/06 §9.

* **G5.4.2 descriptor breadth elaboration note.** G5.4.2 (bounded runtime
  descriptor arrays and non-zero dynamic buffer descriptor offsets) changes
  only the host shader front-end (`spirv_to_llvm.cpp`/`compiler.hpp`), ICD
  descriptor/command validation and Vulkan tests/docs.  It adds no MMIO
  window, ISA word, RTL module, block port or top-level instantiation, so the
  five-block port ABI is unchanged and the default simulator profile and all
  checked-in cycle contracts are exact.  Fresh default `JOBS=2 scripts/build_sim.sh`
  on the merged tree: ABI `L2 275 / GpuMcu 240 / CP 437 / ROP 125 / CU 238` OK;
  blocks `L2 8.239 s / GpuMcu 1.894 s / CP 2.043 s / ROP 16.531 s / CU 223.430 s`
  (sbt total 254 s), top elaboration 12 s; Verilator 494.746 s (73 modules,
  271.366 MB -> 236.706 MB in 328 C++ files, 2,496.543 MB alloc); smoke
  1,018/6,138/3,066 and G3 1,016/297/`max_pending=2`/1,016 contracts exact.  The combined batch-8 merges also
  needed the master one-line `ProtectedDoorbell` initialization of
  `io.mem.req.bits.cachePolicy := 0.U` in the top-only A2h engine plus removal
  of a duplicated `set_tests_properties` tail block in `sw/vulkan/CMakeLists.txt`
  so the fresh build/configures cleanly; neither changes default behavior.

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
# Wide shader-cluster A/B (separate outputs; 2 CU instances in the top):
AURORA_WIDE_SIM=1 JOBS=2 scripts/build_sim.sh
python3 tests/run_cluster_sim.py
python3 tests/run_l2_sim.py
python3 tests/run_atomics_sim.py
python3 tests/run_gpu_mcu_sim.py
```

Batch-13 rptmux S3.1/S3.2 (dynamic viewport/scissor, partial render areas,
1..8 subpasses, partial/multi-rectangle colour resolves, aliasing rejection)
are ICD command-recording/validation and copyback changes only: they add no
RTL block, port, configuration or MMIO window, and the free tail
`0x22d0..0x22ff` remain unused (Batch-15 G6.6q.4 assigns `0x2a40..0x2a7f` to the
physical 4-TMU `TMU_ARB_*` evidence window). S3.3 extends the existing
ASTC decoder in `AstcDecode.scala`/`TextureUnit.scala` with additive internal
RGBA16F IDs `64..91` and 8-bit `texFormat` handling; it does not change the
default block ports or ABI. S3.4 adds the opt-in `TmuPhysicalUnit` module
(emitted by `TmuGen` as `TmuPhysicalUnit.sv` for the standalone bench and
synthesized inside `ComputeUnit` only when `physicalTmus=4`; default builds
instantiate no new module and keep `CU 238` ports). Its private per-TMU arbiter
evidence bundle is an optional CU output (`physTmuStats`) wired to the
disjoint read-only `TMU_ARB_*` window (`0x2a40..0x2a7f`, docs/perf.md §3.18d;
default/non-physical builds read zero); the existing `TMU_SLICE_*` window
reports per-slot counts. Batch-15 G6.6q.4 composes `physicalTmus=4` with
`sharedL1t`/`sharedL0t`/`sharedHier`: the opt-in combined profile exposes
four tagged shared-TMU ports per CU in the CU block ABI (absent from default
and single-TMU shared profiles) and maps them to the shared L0/L1T cache
ports; combined profile directories are
`hw/build/rtl-phys-tmu-shared-hier`, `rtl-phys-tmu-shared-l0t` and
`rtl-phys-tmu-shared-l1t` with matching `rtl-blocks-` and `obj_dir_` names.
S3.5 adds `sharedHier` configuration (combining the already-present shared
L0T/L1T and L0I paths) and `TmuGen` emits distinct 8-requester and 16-requester
wrappers `SharedTextureCache8/16.sv`, `SharedL0TextureCache8/16.sv` and
`SharedL0InstructionCache8/16.sv` for the standalone scale-out benches while
preserving the default 4-port SV module names. Exact default/opt-in ABI and
module-count results are recorded in docs/06 §9 and §13.
