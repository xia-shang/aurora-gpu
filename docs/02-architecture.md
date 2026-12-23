# Aurora GPU — Architecture

> **Implementation status.** This document describes the target architecture;
> the rest of this note is the implemented-vs-target split. The tree is a
> **bring-up baseline with partial verification**: the implemented list below
> runs at fixed configurations, not as a production GPU. The normative plan is
> [`13-real-gpu-roadmap.md`](13-real-gpu-roadmap.md) (G0–G8) and the evidence
> layers are [`14-verification-plan.md`](14-verification-plan.md) (V0–V5).
>
> **Implemented in the current RTL (`AuroraTop`):** the SIMT cores with
> L1I/L1D and shared memory, the conservative lane coalescer inline in the SIMT
> LSU (no standalone `Coalescer` module), 32-bit global/shared atomics, a
> per-CU Sv39 MMU/TLB/page walker on global data accesses
> (`AuroraConfig.useMmu`, `MMU.scala`, `tests/mmu/`), the command processor +
> DrawEngine + 16-byte ring, the triangle rasterizer, the ROP with depth test
> and blending, the launch/CSR register file, and the Verilator harness. The
> compute path, VS→raster→FS→ROP (including the two-triangle depth/blend demo
> and the 128×128 cube), CP ring launches, and SoC Sv39 vecadd run in Verilator;
> the Vulkan compute subset runs on the host reference backend and on the RTL
> through `SimBackend`.
>
> **G4.4.4a opt-in coherent I/O broadcast slice:** `AuroraConfig.cohIo`
> (`AURORA_COH_IO=1`) elaborates a top-level `CohIoCoordinator` with host window
> `COH_IO_*` (`0x25a0..0x25ff`) that dispatches explicit domain/epoch
> INVALIDATE/FLUSH/FENCE commands in fixed CP -> CU group -> MCU -> DMA order
> with ordered acknowledgements, L2 writeback before local invalidations, CU
> L1D/L1I/TMU flush, CP-VM/MCU-IOMMU flush, DMA quiescence, fence sequence,
> timeout/retry/fault evidence and per-master ack counters. It is a bounded
> maintenance coordinator, not a coherent fabric; default builds instantiate
> nothing, add no block ports, read zero in the window and preserve every
> cycle/ABI contract (`docs/mmu-integration.md` §11).
>
> **G3 first slice (partial, not a G3 claim):** a ready-mask round-robin/GTO
> warp scheduler, a per-warp memory scoreboard with a background
> single-outstanding LSU, a 32-bank shared-memory array and warp-level
> bank-conflict counters. The bounded opt-in A3.4a multi-scheduler warp shell
> (2/4 scheduler contexts over the existing single shared issue slot) landed;
> > a production four-scheduler SM with four physical SIMD32 datapaths, full
> production 64+ GPR/thread banked RF timing/area, full operand-collector/
> scalar scheduler split, wave64 texture/MMA/checkpoint and remaining
> cache/MSHR breadth stay target/backlog (bounded opt-in A3.4b/A3.4c RTL
> profiles cover the functional RF/wave64/multi-scheduler/uniform subset).
>
> **Not implemented / still target:** a sliced/MSHR/ECC L2 and memory
> controller (the G4 slice has one shared write-back `L2` in `AuroraTop`, see
> [`03-memory-model.md`](03-memory-model.md) §3), a texture unit, a DMA engine, general-purpose system memory behind
> the SoC interconnect (UMA; the current SoC uses 4 MiB of on-chip SRAM),
> Vulkan graphics on the RTL, a shared GPU MMU/PASID, a fetch uTLB, LLM
> tensor formats beyond INT8/FP16 MMA (BF16/FP8/TF32/INT4), `ldmatrix`/async
> copies, and full primitive assembly beyond the rasterizer's per-triangle
> setup.
> INT8/FP16 MMA and 64/128-bit global/shared accesses are implemented in the
> bring-up configuration (MMA is gated out of the default Verilator top; wide
> accesses are serialised 32-bit transactions).
> A discrete PCIe/VRAM host is **not** in the plan: the GPU
> is SoC-integrated and shares system memory with the CPU. The RTL rasterizer
> is intentionally simple: no top-left fill rule, no perspective-correct
> interpolation and no early-Z. The G6.1 primitive assembler in front of it
> does the near/far + guard-band clipping and back-face culling; the ROP does
> depth test/write and blending after shading. See `docs/07-roadmap.md` §3.
>
> The current MMIO map is in `docs/04-driver-api.md` §3 and the current CP
> register map in `docs/cp-abi.md` §9; the CP/ring map in §6 below is the older
> target sketch and is superseded by `docs/cp-abi.md`. `AuroraConfig.fbWidth/
> fbHeight` are not wired into `AuroraTop`; demos set the raster dimensions via
> MMIO (128×128 for the standalone triangle/cube, 256×256 default).
>
> An Sv39-compatible MMU/TLB/page walker is integrated on the SIMT global data
> path and (G4.4b, partial) the instruction-fetch path: per-CU TLB + per-CU
> 8-entry page-walk cache, a dedicated walker memory master joined into the
> primary memory port, one MMU port shared by LSU and fetch through a
> round-robin arbiter, and an `MMU_ENABLE`/`SATP`/`MMU_FLUSH`/`MMU_FAULT` CSR
> window. Under `MMU_ENABLE=1` the L1I is PA-indexed/tagged and a fetch fault
> reports ISA code 3 with `MMU_FAULT` bit 17 (`exec`). The code VA is 32 bits;
> there is no fetch uTLB, shared GPU MMU/PASID, two-stage translation or
> remote shootdown yet. See `docs/mmu-integration.md`.
>
> **Production plan.** This document describes the bring-up architecture and
> its target refinements. The production-grade requirements are different in
> kind: 4-scheduler SMs, scoreboards/operand collectors, a banked register
> file, MSHR/sectored caches, a sliced L2 + memory controller, I/O-coherent
> L2, contexts/preemption and real texture/MSAA blocks. Those technique
> decisions and the phased G0–G8 plan are in
> [`13-real-gpu-roadmap.md`](13-real-gpu-roadmap.md) §3–§4; the verification
> layers and current status are in
> [`14-verification-plan.md`](14-verification-plan.md).

## 1. System overview

```
        Vulkan application
                │  Vulkan 1.3 API
        libvulkan_aurora.so  (ICD)
                │  libaurora: BOs, launches, fences
                │  AISA code + command stream
────────────────┼──────────────────────────────────────────────────────────────
                │  SoC interconnect: AXI4-Lite CSRs + AXI4 memory masters
┌───────────────▼─────────────────────────────────────────────────────────────┐
│ AuroraGPU (SoC-integrated)                                                  │
│                                                                             │
│  HostIF ──► CommandProcessor ──► WorkgroupScheduler ──► CU0 ──► L1I/L1D ──┐  │
│    │             │   │                                 CU1 ──► L1I/L1D ──┤  │
│    │             │   └──► DrawEngine ──► PrimitiveAssembly ──► Rasterizer │  │
│    │             │                       │                                │  │
│    │             │                       └──► FragmentBuffer              │  │
│    │             └──► ROP (depth, blend) ◄── fragment export                │  │
│    │                                                                        │  │
│    └──► IRQ                         L2 slices (2 × 128 KiB) ◄──────────────┘  │
│                                          │                                    │
│                                          └──► AXI4 masters ──► system memory │
└──────────────────────────────────────────────────────────────────────────────┘
```

### 1.1 Implemented structure (for contrast with the target above)

```
 AuroraTop (current)
  HostBus MMIO / CP ring
        │
        ├── GpuMcu (PicoRV32 firmware/front-end processor: 16 KiB SRAM,
        │     context/scheduler state, CP ring control/status, GPU aperture)
        │
        ├── CommandProcessor + DrawEngine ───────────────┐
        ├── CU0..CU1 (L1I/L1D + smem; optional Sv39      ├─ MemArbiter ──► io.mem
        │   MMU walker) ─────────────────────────────────┘   (primary)
        Rasterizer ──┐
        ROP ─────────┴─────────────────────────────────────── MemArbiter ──► io.mem2
                                                                (graphics)

 AuroraSoC wraps AuroraTop:
  RV32I CPU ── AXI4-Lite ──► BAR0 CSRs
 4 MiB SRAM ◄── Axi4Ram ×2 ◄── Axi4Master ×2 ◄── io.mem (L2) / io.mem2 (tied off)
```

`AuroraTop` merges every device master and drives the shared `L2`; only
`io.mem` carries traffic to the Verilator memory model (or the SoC's primary
AXI4 master). `io.mem2` is retained for interface compatibility but tied off.

Single clock domain in v1 (target 500 MHz on a modern process; simulation uses
an abstract memory latency). The design is fully parameterized by
`AuroraConfig` (number of CUs, warps/CU, cache sizes, framebuffer size).

## 2. Compute unit (CU)

A CU is an independent SIMT processor with:

- 4 resident warps (configurable), each 32 lanes.
- 32 × 32-bit GPRs per lane, 16 uniform registers, 8 predicates per lane.
- A 4-stage in-order pipeline per issue slot: fetch, decode, execute, writeback.
- One warp instruction issued per cycle; execution of all 32 lanes is
  combinational (the `sublanes` parameter reserves a time-multiplexed datapath
  for area-optimized builds).
- Functional units: integer ALU, FP32 FMA/div/sqrt, branch unit, LSU, SFU.
- 32 KiB shared memory, physically split into 32 interleaved 4-byte banks
  (`AuroraConfig.smemBanks`); the v1 port is still one word per cycle, so the
  bank mapping and the warp-level conflict probe (G3.6) are observable but not
  yet exploited by a multi-lane port. Workgroup barriers and atomics are
  supported.
- 32 KiB 2-way L1 data cache (64-byte lines, two 32-byte sectors, four MSHRs), 8 KiB L1 instruction cache; both use 64-byte lines.
- TLB (32 entries) and a page-table walker request port to the MMU.

**Shader clusters (A3, first increment).** `AuroraConfig.clusterCUs` groups
`clusterCUs` contiguous CUs into one *shader cluster* (`numCU` must be a
multiple of `clusterCUs`; the architectural default is one cluster of 2 CUs,
the fast simulation model uses 1 CU per cluster). Each CU in a cluster is still
a complete shader core with its own L1I/L1D, 32 KiB LDS, MMU and wave32
streams; the cluster is a configuration/telemetry grouping, not a shared
per-cluster memory or export block yet. The wide model
(`AURORA_WIDE_SIM=1`) is 2 CUs in one cluster with `warpsPerCU=4` and
`lsuSlots=4`; the fast model stays 1 CU x 2 warps with 2 LSU slots.

A resident warp is one architectural **wave32 stream** (32 lanes). The CU
currently has **one 32-lane SIMD datapath and one issue slot per cycle**, so
its resident wave32 streams are time-multiplexed on that datapath by the
ready-mask scheduler; four resident warps do not mean four physical SIMD32
pipelines. The wide model can have all four warps issue-ready and up to four
memory instructions outstanding (four LSU slots), but still issues at most one
warp instruction per CU per cycle. The bounded opt-in A3.2 branch
slice adds a dedicated 32-bit scalar/uniform ALU and a 16-record ordered
scalar export bus (`SCALAR_*` `0x2480..0x24dc`) in its own profile, and the
bounded opt-in A3.4a multi-scheduler warp shell (`schedulers=2|4`) adds 2/4
scheduler contexts owning resident warps with deterministic local
round-robin/GTO and fair top-level round-robin/oldest-priority arbitration
into the same single shared issue slot; default `schedulers=1` elaborates the
legacy single-scheduler behavior with unchanged ABI and cycle contracts. The
opt-in A3.4b/A3.4c profiles add the 64/128-GPR banked physical RF, wave64
v2-L memory/uniform execution, physical multi-scheduler SIMD slices (now
allowing multiple interleaved resident warps per slice), and a dedicated
scalar/uniform scheduler with a 64/128-entry uniform file; all remain bounded
opt-in functional/structural profiles (the full-system 128-GPR wave64 build
and production four-SIMD32 timing/area are deferred). Evidence is in docs/06 §9: the wide model
matches the fast model and emulator on the kernel corpus (including block-128
4-warp workgroups on both CUs), all 27 checked aggregate counters sum the two
per-CU windows, and the `cluster_grid` multi-workgroup kernel runs 10,055
grid cycles on the fast model vs 5,052 on the wide model (1.99x).

### 2.1 Scheduling

Warps are scheduled among *ready* warps by a ready-mask scheduler: round-robin
by default, with an optional GTO (greedy-then-oldest) policy selected by
`AuroraConfig.gto`. A warp is not ready while:

- it waits for an instruction-cache fill,
- it has an outstanding memory operation (per-warp scoreboard; only that warp
  is blocked),
- it is at a barrier that has not been released,
- it has been parked behind a busy single-outstanding LSU, or all lanes have
  exited.

The ready mask covers every resident warp (`warpsPerCU=4` in the wide model;
the GTO/round-robin unit benches exercise all four warps). The scheduler holds
one instruction in flight per warp and issues one warp instruction per cycle,
so the four wave32 streams are time-multiplexed on the CU's single SIMD
datapath. With `AuroraConfig.backgroundMemory` (default) the LSU
keeps the in-flight access in a separate state machine, so other ready warps can
still issue ALU/FP/control instructions while one warp waits; the scoreboard
records exactly which warp owns the access and the PMU counts long-scoreboard
stalls. Setting `backgroundMemory=false` restores the original blocking
behaviour. This is still in-order per warp and single-issue; a
multi-outstanding LSU and per-warp out-of-order execution remain G3.4/G3.1
work in `docs/13-real-gpu-roadmap.md`.

**Bounded opt-in multi-scheduler warp shell (A3.4a).** `AuroraConfig.schedulers`
(default `1`) selects 1, 2 or 4 scheduler contexts over the CU's resident
warps. Warp `w` is owned by scheduler `w % schedulers`, so each context owns
`warpsPerCU / schedulers` resident wave32 streams. Each scheduler applies the
existing `RoundRobin` or `Gto` policy to its own ready mask (the same mask
derived from the per-warp scoreboard, barriers, active lanes and LSU/TEX slot
back-pressure), then a deterministic top-level arbiter selects one ready
scheduler candidate into the single shared issue slot: round-robin across
eligible scheduler contexts (advancing only on `fire`) or greedy-then-oldest
priority by the local candidate's age (ties: lowest scheduler index). The
shell is cycle- and counter-equivalent to the legacy `WarpScheduler` at
`schedulers=1` and exposes per-scheduler `eligible` (ready warp-cycles),
`grant` (enabled cycles with a ready local candidate), `issue` (won shared
issue slots) and `stall` (ready candidate not issued) counters in addition to
the legacy aggregate counters. It does not add issue bandwidth, RAM/LSU
ports, or a second SIMD32 datapath: scoreboard-blocked warps, operand-
collector prefetches and banked-RF role scheduling still feed/consume the same
single issue slot and per-warp readiness contract. The profile is a separate
opt-in build (`AURORA_SCHEDULERS=2|4`, optionally combined with banked RF/
operand collector, own `build/rtl-sched*`/`build/obj_dir_sched*` directories);
invalid scheduler counts, non-divisible resident-warp counts and incompatible
profiles reject loudly at config/build time. Per-scheduler evidence is exposed
on an opt-in top-level debug port and in the `aurora.perf.v1` `scheduler_shell`
JSON object (no new MMIO window); default `schedulers=1` omits the optional
ports and keeps the CU/top block ABI and all checked-in cycle contracts
unchanged. 64+ GPR/thread physical RF, wave64 and four physical SIMD32
datapaths per CU remain separate backlog.

### 2.2 Memory path

Per-lane virtual addresses (64-bit) are translated by the CU TLB, then sent to
L1D. The conservative coalescer in the SIMT LSU merges 4-byte-aligned lanes
that share a 64-byte line into one line-mode L1D request (one line read per
group, or one strobed 512-bit line write), and falls back to one lane per L1
transaction for everything else. It is implemented inline in `SIMTCore`
(`AuroraConfig.coalesce`) rather than behind a separate `Coalescer` module
boundary.

L1D is direct-mapped, 64-byte lines, write-through with no write-allocate.
The integrated G4.2 L2 is one shared 256 KiB, 4-way set-associative
(`l2Ways` 1/2/4) write-back cache with 64-byte lines, exact age-LRU and four
MSHR fill entries; the device stream is single-outstanding, so the MSHR
merge/hit-under-miss paths are exercised by `tests/l2/`. The target is two or
more hashed slices interleaved on address bit 6. The current memory port
carries a full 64-byte line per request, not 32-byte beats.

## 3. Graphics pipeline

Draws are executed as a sequence of stages orchestrated by the `DrawEngine`.
The list below is the target; the parenthetical notes state what this revision
actually implements.

1. **Vertex fetch + vertex shader.** The vertex shader is an ordinary AISA
   kernel. Each thread reads its attributes from the vertex buffer, computes
   the clip-space position, and writes a 32-byte vertex record
   `{x,y,z,w, r,g,b,a}` to the vertex output buffer. *Implemented:* the VS is a
   kernel writing the packed 32-byte record; the RTL rasterizer reads three
   consecutive records per triangle.
2. **Primitive assembly.** Reads the vertex output buffer, forms triangles
   (list/strip), computes the signed area, culls back faces (configurable),
   clips against the near plane, and performs perspective divide + viewport
   transform. *Current RTL:* `PrimitiveAssembler.scala` (G6.1) handles
   triangle lists, near/far + guard-band clipping, Vulkan front/back-face
   culling, the fixed-point perspective divide/viewport transform and the
   provoking-vertex flat payload. Strips/fans and index fetch remain host
   unsupported (`vkCmdDrawIndexed` is rejected). The Vulkan RTL path drives
   it; the CP DRAW path still takes pre-transformed records.
3. **Rasterization.** Edge-function rasterizer walks 2×2 pixel quads inside the
   triangle bounding box, applies the top-left fill rule, interpolates
   varyings perspective-correctly, and performs early depth test. *Current RTL:*
   2×2 quads with an explicit partial-quad mask, the top-left fill rule and
   scissor; RTL-interpolated 24-bit depth, 1/w and up to two
   smooth/noperspective varying blocks; no MSAA or early-Z. Fragment records
   carry the interpolated values; the fragment shader no longer re-derives
   them for the supported locations.
4. **Fragment shading.** For every covered pixel the rasterizer writes a
   64-byte fragment payload to the fragment buffer. A fragment-shader kernel is
   then dispatched over all pixels; threads with an empty coverage bit exit
   immediately. The shader reads the payload, computes its color, and exports it
   through `STG`/`EXP`. *Implemented:* the FS kernel is dispatched by the
   legacy MMIO path or by the CP's DRAW sequence; it writes the shaded RGBA8
   color to fragment record word 6 (byte offset 24).
5. **ROP.** The fragment shader writes its shaded RGBA8 color to fragment
   record word 6. The ROP then reads each record, performs the depth test/write
   (`LESS`/`LEQUAL`/`ALWAYS`/`NEVER`) against a 24-bit depth buffer, blends the
   shaded color with the destination (`none`/`src-alpha`/`additive`), applies
   the per-channel write mask, and writes the final color buffer.
   *Implemented:* `ROP.scala`, programmed through MMIO or run by a CP DRAW;
   depth compare/write and blending happen after fragment shading (no early-Z).

Stages 1 and 4 run on the same SIMT cores as compute kernels; there is no
separate shader ISA. This is the central design choice: *graphics is compute
with fixed-function helpers*. On the RTL Vulkan path only the input attribute
fetch, varying interpolation/scissor and float→RGBA8 packing remain on the
host (G6.2 will move interpolation/coverage rules into the rasterizer); the
non-ICD `tests/graphics/` demos and the CP drive the same fixed-function
blocks directly.

## 4. Command processor

The CP reads 16-byte command headers from a ring buffer in device memory:

```
struct AuroraCmd { u32 opcode; u16 flags; u16 size; u64 payload; };
```

Supported commands: `NOP`, `DISPATCH`, `DRAW`, `COPY`, `FILL`, `FENCE`,
`WAIT`, `TIMESTAMP`, `WRITE_REG`. Descriptors are fetched through the L2.
The CP owns the workgroup scheduler, retires fences, raises the interrupt line
(and the CP `IRQ_STATUS` bits), and updates the ring head pointer.

Draw commands are decomposed by the DrawEngine into VS dispatch, rasterization,
and FS dispatch. The engine is a state machine, not a general-purpose core, so
its behavior is fully documented and testable.

## 5. Memory hierarchy and MMU

Target:

- Unified 48-bit virtual address space shared with the host driver.
- 4 KiB pages, 3-level page table (Sv39-compatible layout: 9+9+9+12).
- Per-CU 32-entry TLB; a shared page-walk cache; 2 MiB megapage support.
- Device memory is a 256 MiB window in simulation and a configurable BAR in
  silicon; the framebuffer, command ring, and buffers live there.
- v1 can run with translation disabled (`MMU_ENABLE=0`) for bring-up.

Implemented:

- Global `LDG`/`STG` use Sv39 translation when `AuroraConfig.useMmu` is set and
  firmware sets `MMU_ENABLE`; instruction fetch uses the same per-CU MMU
  (G4.4b, 32-bit code VA), while shared and constant accesses remain physical.
- Per-CU 32-entry TLB and per-CU 8-entry page-walk cache; 4 KiB, 2 MiB and
  1 GiB leaves. The G4.4 first increment adds 9-bit ASIDs and global entries
  to both arrays, `MMU_FLUSH_ASID` flush-by-ASID shootdown, U/S + SUM/MXR
  enforcement, and an explicit fault-and-software-manage A/D policy. The
  fetch slice shares the MMU through a single-outstanding round-robin arbiter
  and tags/indexes the L1I by translated PA. No shared GPU MMU/PASID,
  fetch uTLB, two-stage translation or remote/device shootdown yet.
- The SoC build (`useMmu=true`) runs vecadd through real page tables; the
  standalone Verilator build defaults to `useMmu=false` (`PA = VA[39:0]`).
  Details and the CSR window are in `docs/mmu-integration.md`.

## 6. Host interface

The implemented 32-bit register window is the one in `Host.scala`; the
normative per-register map is `docs/04-driver-api.md` §3 and the CP window is
`docs/cp-abi.md` §9. The windows are:

| Range | Contents |
|---|---|
| `0x000–0x03c` | identity, status, launch, fence and IRQ registers |
| `0x040–0x05c` | scratch registers |
| `0x060–0x0d0` | debug registers, lane-coalescer control/counters |
| `0x080–0x0a8` | rasterizer launch and status |
| `0x0e0–0x13c` | PC / instruction history |
| `0x140–0x178` | ROP configuration, status, passed/fault counters |
| `0x180–0x1bc` | command processor: enable, ring base/size/head/tail, fences, IRQ, fault |
| `0x1c0–0x1d4` | rasterizer/arbiter debug, coalescer memory counter |
| `0x2000–0x2090` | G6.1/G6.10 primitive assembler: clip/index/restart/instance input, viewport/cull config, status |
| `0x1e0–0x1f8` | MMU enable/SATP/flush/fault window |
| `0x2c0–0x2ff` | GPU firmware processor: boot, SRAM load, mailbox, IRQ, context/preemption |
| `0x200–0x12ff` | performance counters, workgroup trace, PC hotspots (`docs/perf.md`) |

A launch is started by writing `CONTROL[0]` on the legacy path, or by writing
`CP_RING_TAIL` when `CP_ENABLE` is set. The CP writes `CP_RING_HEAD` after
retiring commands and raises an interrupt when `CP_IRQ_STATUS & CP_IRQ_MASK`
is non-zero. The older target sketch (`RING_BASE=0x10`, `RING_SIZE=0x18`, …)
in previous revisions was never implemented; `docs/cp-abi.md` is authoritative.

For the RV32I SoC the register file is wrapped in an AXI4-Lite slave and the
two memory ports in AXI4 masters; the Verilator harness drives `HostBus`/the
two `AuroraMemPort`s directly. The GPU is integrated on the SoC and shares
general-purpose system memory with the CPU (UMA); a discrete PCIe/VRAM card is
not part of the plan. See `docs/09-host-integration.md`.

### 6.1 GPU firmware / front-end processor

`AuroraTop` contains a PicoRV32 RV32I firmware processor (`GpuMcu`) that boots
from a private 16 KiB SRAM and owns the GPU context/scheduler state. It can
take ownership of the command processor configuration (`MCU_CTL.cp_owner`),
program the ring base/size/fence sequence, ring `CP_RING_TAIL`, observe
`CP_RING_HEAD`/`CP_FENCE_ACK`/`CP_IRQ_STATUS`/`CP_FAULT`, and switch contexts
at command boundaries. Its memory master is an input to the primary
`MemArbiter`, so a 256 MiB aperture at `0x8000_0000` reaches the same UMA
memory as the CUs/CP. The host window, firmware ABI, boot flow, gem5 model and
bring-up limitations are in [docs/11-gpu-mcu.md](11-gpu-mcu.md). Status is
**implemented and RTL-verified for the bring-up scope**: the RV32I firmware
boots, the mailbox/aperture/CP path runs, and four contexts switch at command
boundaries (`--mcu-test`, 26 stages). Production gaps (multi-ring hardware,
IOMMU on the aperture, mid-command preemption, MCU I-cache/MPU/ECC, power/clock
gating) are G7 work.

## 7. Configuration

| Parameter | Default | Notes |
|---|---|---|
| `numCU` | 2 | 1–16 |
| `clusterCUs` | 2 | shader-cluster grouping: `numCU` must be a multiple; each cluster groups complete CUs |
| `warpsPerCU` | 4 | power of two; resident wave32 streams per CU (time-multiplexed on one SIMD datapath) |
| `lsuSlots` | 2 | independent LSU instruction slots (1/2/4); wide model uses 4 |
| `smemBanks` | 32 | 4-byte banks; must divide `smemBytes/4` |
| `gto` | false | round-robin default; GTO age-based hook |
| `backgroundMemory` | true | decouple the single-outstanding LSU from issue |
| `lanes` | 32 | fixed for AISA v1 |
| `smemBytes` | 32 KiB | per CU |
| `l1Bytes` | 32 KiB | per CU (2-way, 64 B lines, 32 B sectors, 4 MSHRs) |
| `l2Bytes` | 256 KiB | shared |
| `addrBits` | 40 | physical address |
| `fbWidth × fbHeight` | 256 × 256 | not wired into `AuroraTop`; raster MMIO sets the demo size |

The Verilator `Generator` and the SoC generator override the defaults to keep
the fast C++ model bounded: the default fast system model is `numCU=1`,
`clusterCUs=1`, `warpsPerCU=2`, `lsuSlots=2`, `useMMA=false`; the SoC build
additionally sets `useMmu=true`. The synthesizable default keeps 2 CUs in one
`clusterCUs=2` cluster × 4 warps with MMA enabled, `useMmu=false` and the
coalescer enabled.

| Build profile | Selection | numCU | clusterCUs | warpsPerCU | lsuSlots | Output |
|---|---|---|---|---|---|---|
| fast (**default**) | none | 1 | 1 | 2 | 2 | `build/rtl`, `build/rtl-blocks`, `build/obj_dir/aurora_sim` |
| wide shader cluster | `AURORA_WIDE_SIM=1 scripts/build_sim.sh` | 2 | 2 | 4 | 4 | `build/rtl-wide`, `build/rtl-blocks-wide`, `build/obj_dir_wide/aurora_sim` |
| MMA opt-in (legacy) | `AURORA_MMA_SIM=1` | 1 | 1 | 2 | 2 | `build/rtl-mma`, `build/rtl-blocks`, `build/obj_dir_mma/aurora_sim_mma` |

`AURORA_NUM_CU`, `AURORA_CLUSTER_CUS`, `AURORA_WARPS` and `AURORA_LSU_SLOTS`
override individual `SimConfig` knobs for directed builds. `CLUSTER_INFO`
(`0x143c`) reads back `[7:0]=clusterCUs`, `[15:8]=numClusters`, and the perf
trace `config` object carries `cluster_cus`/`num_clusters`.

## 8. Verification strategy

- **ISA level:** Python reference simulator, assembler round-trip and emulator
  differential tests; the RTL-vs-emulator random differential suite is still a
  target.
- **Architecture gate:** every new instruction or architecture change runs
  through the native gem5 model (RISC-V CPU + `AuroraGPU` SimObject) before
  RTL, using `thirdparty/aurora-gem5/tests/run_arch_gate.sh`; see
  [`docs/07-roadmap.md` §7](07-roadmap.md) and
  [`docs/10-gem5.md`](10-gem5.md). gem5 is a git submodule at
  `thirdparty/gem5/`.
- **Unit level:** Verilator testbenches for `SharedMem` atomics, MMU, ROP and
  the command processor; Chisel module benches for ALU/FPU/L1D/L2 are still a
  target.
- **System level:** Verilator runs real kernels, CP ring launches, triangles and
  the cube; memory images are compared against the reference emulator/models.
  The SoC adds CPU+GPU and MMU runs.
- **Driver level:** `libaurora` mock + simulator tests; Vulkan ICD tests run
  against both the reference backend and the RTL compute backend.

This is **partial verification** at the V0/V1/V2 bring-up level; there is no
random ISA differential, formal, coverage, calibrated timing (V3), FPGA (V4) or
CTS (V5). See [`docs/06-verification.md`](06-verification.md) for the commands
and [`docs/14-verification-plan.md`](14-verification-plan.md) for the levels,
evidence rules and current-stage table.
