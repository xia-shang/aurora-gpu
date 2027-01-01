# Aurora GPU — Technique decisions and historical G0–G8 archive

Status: **historical/non-normative reference.** The live whole-project roadmap,
phase/board state and task queue are maintained only in
[`07-roadmap.md`](07-roadmap.md). The product scope/gap matrix is
[`21-graphics-gpu-plan.md`](21-graphics-gpu-plan.md), the architecture
reference is [`22-modern-gpu-architecture.md`](22-modern-gpu-architecture.md),
and verification evidence is [`06-verification.md`](06-verification.md) /
[`14-verification-plan.md`](14-verification-plan.md). Do not update current
status here.

This archive preserves the bring-up-vs-production gap analysis, technique
decisions D1–D14, and the historical G0–G8 work packages/evidence that led to
the current program. The gem5 architecture gate (see
[`07-roadmap.md`](07-roadmap.md) §7 and [`10-gem5.md`](10-gem5.md)) remains
mandatory for ISA/architecture changes.

# Legacy, out of product scope (technique/history reference)

Everything below this heading is retained as the **legacy technique and
history reference**. The normative product plan is
[`21-graphics-gpu-plan.md`](21-graphics-gpu-plan.md); where the two differ on
scope, docs/21 wins. Tensor/MMA/cooperative-matrix/LLM material, FP8/TF32/INT4
formats and the G5 tensor/LLM phase are legacy, unmaintained regression
history, not product goals or claims. They are kept here because the technique
analysis and verification records remain useful; no new work extends them.

## 1. How to read this document

- **§2** is the gap analysis: what the bring-up baseline does, what a real GPU
  does instead, and the cost of each shortcut.
- **§3** is the technique selection: one decision per block, with the
  alternatives that were rejected and the conditions that would reopen them.
- **§4** preserves the historical G0–G8 work packages, dependencies, exit
  criteria, verification levels and explicit deferrals. It is an archive, not
  the live plan: current phase status, board queue, backlog and batch state
  are maintained only in [`07-roadmap.md`](07-roadmap.md).
- **§5** defines how gem5 becomes a credible architecture model and what it
  cannot validate.
- **§6** lists non-goals and the specific failure modes that would make this a
  toy.
- **§7** records risks and the decisions that are still ambiguous.
- The layered verification strategy (`V0`–`V5`), the current-stage table and
  the path to total-system verification are in
  [`14-verification-plan.md`](14-verification-plan.md).

"Current" below means *this revision of the tree*, not a claim about the target.
The bring-up items are kept in the history and in
[roadmap §1](07-roadmap.md#1-current-project-snapshot); this
plan augments them, it does not erase them.

## 2. Gap analysis: bring-up baseline vs production-grade GPU

The baseline is a coherent vertical slice. Its architecture is deliberately
minimal: one instruction in flight per warp, one outstanding memory request,
one ring, no contexts, no texture unit, one shared write-back L2, no coherent memory
protocol, no preemption, and a functional gem5 model with analytical timing.
Those choices are correct for bring-up and wrong for a real GPU. The table
names the shortcut, the production technique, and the tradeoff.

### 2.1 ISA, control flow and data types

| Area | Bring-up baseline | Production-grade technique | Tradeoff / consequence |
|---|---|---|---|
| Encoding | AISA v1: fixed 64-bit word, 5-bit register fields (32 GPRs/lane), 18-bit immediate | Fixed 128-bit instruction word (SASS/Xe-class) or a disciplined 64-bit+extension format; 8-bit register fields, 64–128+ registers/thread, 32-bit immediates, compact literal/constant pools | 64-bit v1 cannot address a real shader register file or encode tensor descriptors without prefixes. A wider word costs I-cache density; keeping v1 costs spills and compiler gymnastics |
| Execution model | One 32-lane warp per instruction, warp-uniform control flow only; `BRA.P` on divergence is a fault | Warp/SIMT execution with explicit divergence and reconvergence (`BSSY`/`BSYNC`/`PBREAK`, mask stack), plus subgroup/warp ops | Without divergence, any real shader with a data-dependent `if` or `while` is rejected. A mask stack is cheaper than per-thread PCs but constrains unstructured control flow |
| Uniform datapath | 16 uniform registers, `*_uni` operand bit; mostly a scalar side-channel | Separate uniform/scalar datapath (dedicated scalar units and uniform register files) with its own issue and register file, so address/loop/descriptor arithmetic does not consume vector RF bandwidth | A uniform side-channel that shares vector issue slots gives back much of the benefit; a real scalar unit is extra area and another scheduler client |
| Predication | 8 predicates/lane, per-instruction predicate enable/invert | Same idea, but with predicate definition/use tracking and predicate register allocation by the compiler | 8 predicates is adequate for shaders; the missing piece is compiler support and divergence correctness, not more predicate bits |
| FP formats | FP32 with FMA fused in spec but not in RTL (`FMUL`+`FADD`); FP16 scalar in the LLM host path; FP16 MMA now in RTL and gem5 (FP32 accumulate); BF16/FP8/TF32 absent | IEEE-754 FP32 with fused FMA, FP16/BF16 storage and math, FP8 (E4M3/E5M2), TF32 for tensor inputs, defined rounding modes, denormal handling, NaN payload rules | Each format is a datapath and a numerics test surface. Emulator-only FP16 is not a GPU feature; FP8 without a defined scale/rounding contract is a correctness trap |
| Integer/tensor | INT8 and FP16 `MMA.M16N8K16` in RTL (INT8 dot tree; FP16 is a 16-step binary32 chain) and in the gem5 model; no packed INT8 destination; no FP8/INT4/TF32, no `ldmatrix`/async copies | Warp-level MMA (`m16n8k16` FP16/BF16, `m16n8k32` INT8/FP8, `m16n8k8` TF32), FP32 accumulate, packed destinations, sparse variants later; `mbarrier` + async copies | One INT8 shape is a demo, not a tensor architecture. More shapes multiply datapath/verification cost and must be driven by compiler/CTS coverage |
| Addressing | 64-bit VA container, Sv39 only (39 translated bits), 40-bit PA; per-lane addresses serialised through the LSU; I-fetch VA is 32-bit | Flat 64-bit VA, 48-bit PA (4-level radix), global/shared/constant/private spaces, base+offset and descriptor addressing, unaligned access policy, vector 64/128-bit accesses | Sv39-only, 32-bit code VA and the per-CU MMU block large allocations and real contexts. 48-bit page tables cost more walker levels and TLB reach |
| Memory model | `MEMBAR`/`FENCE` implements bounded CTA/GPU/SYS ordering over the single write-back L2 (G4.3); atomics are 32-bit and best-effort across the SoC bridge; no weak visibility or class-7 scoped-op RTL | Weak memory model with scoped acquire/release (`.cta`/`.gpu`/`.sys`), cache operators (`.ca`/`.cg`/`.cs`/`.cv`/`.wt`), device-scope SC atomics for all widths, litmus-tested ordering | A real fence is now present, but a weak model needs per-line/scope visibility in L1/L2 and a broader litmus runner; it cannot be bolted on by the compiler alone |
| ISA identity | Custom AISA, custom assembler/emulator, no external ABI | Keep AISA as a *GPU* ISA but make it RISC-V-adjacent for ELF/ABI, debug and tooling; not a wholesale RVV switch | A fully custom ISA has no upstream compiler/debugger ecosystem. Adopting RVV wholesale imports a CPU vector model that fits warp-SIMT poorly (see D1) |

### 2.2 Microarchitecture

| Area | Bring-up baseline | Production-grade technique | Tradeoff / consequence |
|---|---|---|---|
| Issue | One warp instruction per CU per cycle; round-robin over "ready" warps; one instruction in flight per warp | 4 warp schedulers per SM (one per sub-partition), each issuing one warp instruction per cycle; 16–32 resident warps; GTO/loose-RR with age tracking | One issue slot and 2–4 warps cannot hide memory latency. Four schedulers multiply RF/operand bandwidth and area |
| Dependency tracking | A warp stalls on *any* memory operation; no scoreboard | Per-warp scoreboard (6+ barrier slots) and per-register dependency tracking; fixed-latency ALU bypass, scoreboard for memory/long-latency/MMA; operand collector decouples RF read from issue | Without a scoreboard, one outstanding load per warp makes latency hiding impossible. A scoreboard and collector add CAMs, bypass muxes and verification states |
| Register file | 32 GPRs/lane, one read/write port per operand in the core; no banking analysis | 64–128+ regs/thread, 256 KiB/SM class RF, multiple banks, wide operand reads, broadcast of uniform values, collector queues | A small unbanked RF serialises operands and caps occupancy. Banking is an area/timing/compiler-allocation co-design problem |
| Branch/reconvergence | Warp-uniform only; divergence faults; `BSSY`/`BSYNC` reserved | SIMT reconvergence stack with explicit tokens, or Volta-style independent thread scheduling with per-thread PCs; at minimum a correct mask stack and forward-progress rule | The stack is cheap but needs structured CFG and can deadlock on divergent spin-wait; per-thread PCs cost area but solve unstructured progress. Start with the stack, test the pathological cases |
| LSU/coalescing | Conservative naturally aligned 4-/8-/16-byte global line coalescer (64-bit accesses split/merged as little-endian word pairs; G2.10 bounded 128-bit global `LDG`/`STG`/`LD`/`ST` split/merged as four little-endian words in aligned even 4-register GPR/UR windows and line-coalesced; all non-atomic; all-selector 64-bit global `ATOM`/`RED` and shared `ATOMS` with `.U64`/`.S64` MIN/MAX; shared/constant 128-bit and 16-byte atomics fault/reject); one outstanding request; per-lane fallback | Full coalescer with sector masks, same-word store merge, 1/2/4/8/16-byte lanes, per-warp multiple outstanding requests, MSHRs per sector | One outstanding request and limited lane widths leave most of the memory level parallelism unused. MSHRs and sector masks are where the area and correctness work is |
| L1 | **G3.5 v2 first increment:** L1D 32 KiB 2-way, 64 B lines with two 32 B sectors, exact LRU, four MSHRs (merge + hit-under-miss), write-through/no-write-allocate, 512-bit transfer; L1I 32 KiB 2-way (256 sets, 64 B lines) with exact LRU, four MSHRs, request queue and hit-under-miss, PA-tagged, single-outstanding fills. The 64 B line is forced by the existing L1/L2 ABI; the LSU still holds one request until its response | 32–64 KiB per SM, 128 B lines with 32 B sectors, write-back option, sector-fill MSHRs, L1I prefetch/shared L1T, tag/data banking, true LSU-side outstanding requests | 64 B-line/single-outstanding L1 turns strided/atomics traffic into a serial queue. Sector fills and LSU-side MSHRs are where the remaining concurrency work is |
| Shared memory | 32 KiB single-ported 32-bit array, simple barrier; 64/128-bit LDS/STS are split into 32-bit word transactions (no bank parallelism or swizzle) | 32-bank (4 B) SRAM with conflict-free swizzle, 64/128-bit per-lane accesses, broadcast/multicast, named barriers, async-copy landing, bank-conflict counters | A single-ported array serialises every access and makes GEMM/attention kernels impossible to tune. Banking/swizzle constrains the compiler and the load/store layout |
| L2 | One shared 256 KiB **4-way set-associative** write-back L2 in `AuroraTop` (64 B lines, exact LRU, four MSHR fill entries with merge/hit-under-miss, flush/invalidate, `L2_*`+MSHR/eviction counters; the default device stream is single-outstanding); **G4.2g** adds an opt-in **bounded external memory controller** (`AuroraConfig.memCtl`/`AURORA_MEMCTL=1`, default off) with 4-entry queue, 4 banks/open rows, deterministic row-hit/miss timing, refresh with bounded deferral, priority/row/aging arbitration and `MEMCTL_*` host evidence (64 B line ABI; 128 B mode loud-rejected); **G4.2f** adds **ECC scrub-on-read** (corrected read repairs raw codewords in place and queues one bounded full-line `kScrub` writeback ahead of later writes/atomics/flush/coherence, with `L2_SCRUB_*` host control/busy/fault/counters and injected-fault evidence) and validated **global cache-policy hints** (`L2_POLICY_CTL`: default, streaming/evict-first, no-allocate/write-through; reserved encodings rejected loudly with sticky fault/count/last); opt-in **1/2/4/8/16 hashed slices** (`AuroraConfig.l2Slices`, default 1) with per-slice tag/data/MSHR/compression/ECC state and per-slice counters (16-slot extended window); opt-in **A3b pipelined multi-outstanding fabric** (`AuroraConfig.l2Pipe`, `AURORA_L2_PIPE=1`) with per-slice pending tables, a 16-entry 4-bit external-id wrapper table, slice-tagged routing and ordering interlocks; opt-in **banked slice storage** (`AURORA_L2_BANKED=1`, even/odd state/data ports) and **FR-FCFS-like external-port scheduler** (`AURORA_L2_QOS=1`/`L2_QOS_CTL`); **G3.5d** adds opt-in bounded sector-fill MSHRs (`AURORA_SECTOR_FILL=1`, request/response sector masks, partial installs/upgrades, dirty/compression/ECC-preserving partial paths, `0x1d40..0x1d7c` evidence); `AuroraConfig.useL2=false` / `--l2 0` bypasses it and `AURORA_L2_WAYS=1` builds direct-mapped; **G4.2g.3** adds opt-in bounded CP COPY/FILL and async DMA COPY/FILL request cache-policy hint emission through that sideband with the disjoint `MEMHINT_*` `0x28a0..0x28c3` window/counters and loud reserved fault matrix (shader/compiler in-instruction emission remains open) | Sliced, hashed L2 (16+ slices), 64 B lines, set-associative, MSHRs, write-back, ECC, sectored, with a memory controller and QoS | The serial default still serialises device traffic, and even the A3b option is a bounded per-slice table (2/4 deep, 8-entry arbiters, 16 external ids); the opt-in G4.2g profile adds a bounded external controller (4-entry queue/open rows/refresh/aging). Single-slice builds remain FIFO at the external port; 128 B lines, shader/compiler in-instruction policy sideband, and a full multi-outstanding DRAM protocol remain open (sector fills and controller are opt-in bounded 64 B-ABI) |
| Clocks/area | Single clock, no synthesis target, abstract memory latency | Synthesis/FPGA trial, clock-domain plan, power domains, area/timing budget per block, latency/throughput targets from the model | Without an implementation target, "real GPU" is unverifiable. Synthesis is a schedule risk but cannot be skipped forever |

### 2.3 Memory, UMA and IOMMU

| Area | Bring-up baseline | Production-grade technique | Tradeoff / consequence |
|---|---|---|---|
| Memory system | One merged 512-bit master stream through a shared write-back L2 to a flat 256 MiB Verilator array; 4 MiB SRAM SoC; `io.mem2` retained but tied off | Sliced L2 + memory controller + DRAM scheduling (FR-FCFS), ECC, refresh, QoS, address hashing; UMA over the SoC interconnect | A flat array with a fixed latency cannot answer bandwidth or contention questions. A real controller is a block with its own verification and calibration |
| Coherence | None; uncached device mappings and explicit fences assumed | GPU L2 as the GPU point of coherence, I/O-coherent with the CPU's LLC over the SoC fabric (an ACE-Lite/CHI-class AMBA fabric or the SoC's native coherent fabric); L1 non-coherent, acquire/release at kernel boundaries; GPU page-table walkers coherent | Full MESI between CPU and GPU L1/L2 is expensive and unnecessary for a UMA device if the programming model is respected. "No coherence at all" makes shared buffers and CPU/GPU handoff fragile |
| MMU | Per-CU Sv39 TLB + walker on `LDG`/`STG` and (G4.4b) instruction fetch; G4.4 first increment adds 9-bit ASIDs/global entries, flush-by-ASID, U/S+SUM/MXR and a software-managed A/D policy; the 32-bit fetch VA shares the LSU's MMU port through a round-robin arbiter; **G4.4 two-stage slice** adds opt-in graphics-path `TwoStageMmu` VA->GPA->HPA with stage-attributed faults/`TS_MMU_*`; **G4.4 invalidation continuation** adds opt-in `TlbInvalidation` (`DTLB_*` `0x2100..0x215f`) with four-entry global/VMID/ASID/VA-range queue, timeout/retry/stale-epoch/IRQ/completion evidence, exact `SharedMmu` VA-range TLB match and conservative PWC drop; still no fetch uTLB, full nested two-stage across engines, PCIe-class page-request transport or per-device shootdown outside `SharedMmu` | Shared GPU MMU with per-process page tables, PASID/ASID, two-stage translation, dedicated fetch uTLB, hardware A/D, TLB shootdown, 48-bit VA/PA; RISC-V IOMMU on the SoC | Per-CU walkers duplicate state and cannot support contexts or isolation. A shared MMU + IOMMU is the only credible multi-process design |
| Device IOMMU | G4.5 first increment: `DeviceIommu` translates the GPU MCU aperture with 8 PASID contexts, a 64-byte memory PASID table, Sv39 via the same walker/TLB, flush-by-PASID and a sticky exact-IOVA fault record; A1a/A5b/A5c give the CP its own per-context CP-VM record for ring/descriptor/TIMESTAMP and COPY/FILL descriptor/list-entry/line traffic, while rasterizer/ROP are covered by the per-engine graphics translator (with bounded two-stage `TS_MMU_*`) and an independent DMA master is still physical; G4.4 invalidation continuation adds `DeviceIommu.flushAck`/`GpuMcuIO.iommuInv*` so protocol invalidations reach the MCU IOTLB and completion waits for its ack | One shared RISC-V IOMMU for every GPU engine (CP, MCU, copy/DMA, display), two-stage translation, PCIe-class page-request interface, device-TLB shootdown, 48-bit IOVA | Device DMA must be isolated per process; the MCU aperture moves first because it already has a single-outstanding line port and firmware to own the tables |
| Atomics | 32-bit, best-effort SoC RMW; `MEMBAR` no-op | Device-scope SC atomics (32/64-bit, min/max/bitwise/CAS), red/atom in L2, memory-scope fences, forward-progress guarantees | A best-effort RMW silently loses updates. L2 atomics need serialisation per line and interaction with the coherence protocol |
| Compression | None | Framebuffer/color/depth compression (AFBC/DCC-class), zero/constant lossless compression in L2; no lossy general compression in v2 | Compression saves UMA bandwidth but adds metadata, clears, and format-specific correctness cases |
| Security | None | IOMMU isolation, firmware authentication (optional), fault containment, hang detection, per-context reset | An unprotected GPU can DMA over the CPU. Security is a gate, not a later feature, once contexts exist |

### 2.4 Front-end, contexts and preemption

| Area | Bring-up baseline | Production-grade technique | Tradeoff / consequence |
|---|---|---|---|
| Command front-end | Hardware CP state machine, one 16-byte ring, no firmware core | Hardware CP/queue engine + a GPU system processor running firmware (RISC-V GSP-class) for scheduling, contexts, power, error handling; multiple rings (graphics/compute/copy), doorbells, priority | Firmware on a general core buys flexibility and costs a second ISA/boot path. A hardwired CP cannot implement contexts or preemption cleanly |
| Contexts | No contexts, no ASIDs, one global address space per launch | Per-process contexts with GPU page tables, ASID/VMID, context save/restore areas, per-context scheduling and fault isolation | No contexts means no multi-process and no robust recovery. Context save/restore is a large state surface (RF, shared, scores, CP) |
| Preemption | None; a draw/dispatch runs to completion | Mid-draw/mid-dispatch preemption at instruction/warp/triangle boundaries; save/restore or replay; compute preemption; reset | A real OS/driver needs preemption for fairness, watchdog and debug. Save/restore of the full pipeline state is expensive; start with boundary preemption and replay |
| Reset/power | Reset only; single clock | Per-block reset, power gating, clock gating, idle states, thermal/power telemetry, hang watchdog | Power is a product requirement for an SoC GPU. Without power domains the design is not integrable |
| Fault handling | First fault latches; limited codes | Per-context fault isolation, precise fault reporting (PC, lane, address, context), recoverable page faults, GPU hang detection and reset | A single latched fault kills the device for all clients. Real GPUs need per-context containment |

### 2.5 Graphics

| Area | Bring-up baseline | Production-grade technique | Tradeoff / consequence |
|---|---|---|---|
| Primitive assembly | Per-triangle setup for a list; near clip; no strip, no culling, no far clip | Full primitive assembly: lists/strips/fans, index fetch, back-face culling, guard-band + near/far clipping, perspective divide, viewport transform, provoking-vertex rules | A list-only rasterizer cannot run real content. Clipping and provoking-vertex rules are correctness-critical and Vulkan-specified |
| Rasterization | Edge functions at pixel centers, clamped bbox; top-left fill rule + scissor + 2×2 quads and perspective-correct 1/w/two varyings with bounded dFdx/dFdy (G6.2); fixed-pattern 4×/8× sample coverage with fractional per-sample shading (`minSampleShading` in (0,1], lowest N covered sample ids shaded/replicated) and averaged-centroid/`Sample` input interpolation (G6.5/G6.5i), bounded 4×/8× MSAA derivatives from the unqualified interpolation plane (G6.5i), per-sample D24S8/D32S8 stencil and MSAA fast clear (G6.5b), non-RGBA8 MSAA colour and depth/stencil resolve breadth (G6.5c), alpha-to-coverage ordered target-0 alpha threshold coverage and alpha-to-one source alpha replacement (G6.5h); 1×/4×/8× per-sample stencil-aware early-Z with multi-level (8×8/16×16/32×32) Hi-Z; arbitrary coverage subsets remain loud | Fixed-point edge setup, top-left fill rule, 2×2 pixel quads, perspective-correct barycentrics, sample coverage, scissor, derivatives, early-Z/Hi-Z, depth bounds, stencil | Without the fill rule, adjacent triangles double-shade or leave cracks; without quads, derivatives and texture LOD are wrong. Hi-Z is a bandwidth optimization, not optional at scale |
| ROP | Late depth test + blend, 24-bit depth, one fragment stream | 4–8 pixels/cycle ROP, 32-bit depth + 8-bit stencil, MSAA resolve, 64-bit color, sRGB, blend modes, write masks, fast clear, compression | A single late-Z ROP cannot meet bandwidth or MSAA requirements. ROP is also where framebuffer compression and resolve live |
| Textures | `TEX`/`TXL`/`TLD` fault; no sampler, no texture cache | 4 TMUs/SM, texture cache, bilinear/trilinear/anisotropic filtering, LOD/clamp/wrap, sRGB, shadow compare, integer formats, BC/ASTC decompression, format conversion | Texturing is a datapath plus a cache plus a format zoo. There is no shortcut that is both correct and fast |
| MSAA | Fixed-pattern 4×/8× sample positions, coverage masks, per-sample depth/colour in RGBA8/RGB10A2/sRGB8_ALPHA8/RGBA16, per-sample 8-bit stencil (D24S8/D32S8), fast clear, exact per-format N×→1× colour resolve and bounded depth/stencil resolve on the RTL rasterizer/ROP and host reference (G6.5/G6.5b/G6.5c); fractional sample-rate shading (`minSampleShading` in (0,1]) with `gl_SampleID`/`gl_SamplePosition`/`gl_SampleMask*`, averaged `Centroid`/`Centroid NoPerspective` interpolation (rounded Q16.16 covered-sample average; full coverage equals pixel centre), bounded 4×/8× MSAA derivatives (unqualified-plane forward difference at pixel-centre/selected-sample anchor), and `Sample` input decoration forcing per-sample shading; alpha-to-coverage (ordered target-0 alpha threshold mask) and alpha-to-one (format-max source alpha before blend/store) at 4×/8×; no arbitrary implementation-chosen subsets | 4×/8× MSAA with sample positions, coverage masks, fractional per-sample shading, resolve, sample-rate shading control | MSAA multiplies raster/ROP/cache state. Post-processing AA is not a substitute for API sample counts |
| Geometry/tessellation | None | Hardware tessellator (hull/domain) or compute-based geometry first; mesh shaders later; well-defined patch/primitive distribution | Geometry/tessellation is a large block. Compute-based geometry is a credible staging step, but Vulkan tessellation features require the real stages |
| Tiling | Immediate-mode only | Immediate-mode raster is the v2 choice; render-pass tiling/binning is introduced only if measured UMA bandwidth requires it; TBDR is deferred | TBDR helps bandwidth/power on mobile-class UMA but changes synchronization, memory layout and the driver. Do not mix it in before the IMR path is correct |

### 2.6 Compute, tensor and the compiler

| Area | Bring-up baseline | Production-grade technique | Tradeoff / consequence |
|---|---|---|---|
| Matrix | INT8 and FP16 `MMA.M16N8K16` in RTL (FP16 is a sequential FP32 chain); the default Verilator system config stays MMA-free, with an opt-in MMA system model that builds inside the 28 GB cap | Warp MMA with multiple shapes/types, FP32 accumulate, register/shared operands, `ldmatrix`, async pipeline; cooperative matrix lowered to MMA | One shape and one type is a demo. Tensor throughput comes from the pipeline, not the MAC array alone |
| Async data movement | Ordinary loads; A5b/A5c add bounded synchronous hardware COPY/FILL command engine (legacy/packet opcodes 3/4, 64 KiB bound, byte-granular addresses/lengths, deterministic overlapping memmove direction, optional strict no-overlap, destination-phase word/byte FILL, bounded 1..16-entry scatter-gather lists with all-or-nothing validation/stop-at-fault and per-entry CP-VM translation, `COPY_*` evidence, firmware COPY/FILL producer jobs); **A5d** adds a bounded asynchronous host-doorbell DMA ring engine with an independent physical line master, completion records/fence/IRQ/error evidence and real compute-overlap counters (physical-only, translation rejected `0x5d`), and **A5d.3** adds a second independent ring/CQ/fence/IRQ/fault queue context (`DMAQ_*`) with fair round-robin descriptor scheduling over the single serialized physical path and fault isolation between queues; **A5d.2** adds opt-in physical graphics/compute overlap with independent queue heads/fences/IRQs and a bounded same-line write hazard fault; no async shared-memory copies | Bounded asynchronous bulk copies with barriers, multi-stage shared-memory pipelines, prefetch, async group commit/wait, multi-queue overlap, independent async DMA/device-IOMMU master with translation, cache-policy hints | Synchronous copies serialise memory and math. Async copies need barriers, scoreboards and careful shared-memory lifetime rules |
| Cooperative matrix | Lowered to two MMA ops for both advertised types; FP16/INT8 datapaths and 128/64-bit staging exist in RTL. The RTL `SimBackend` cooperative-matrix execution path is still open | `VK_KHR_cooperative_matrix` lowered to warp MMA, with defined shapes/types and subgroup ops; scalar fallback only for correctness, never advertised as acceleration | A "cooperative matrix" implemented as a scalar loop is the canonical toy. The API must map to hardware MMA to be real |
| Compiler | LLVM pipeline for every shipped shader: scalarised SPIR-V→LLVM IR front-end, `opt`, isolated LLVM-IR→AISA emitter; liveness RA, cooperative-matrix lowering and structured divergence (`BSSY`/`BSYNC`/`PBREAK`), matrices/helper functions/specialization constants | LLVM + SPIRV-LLVM-Translator with an AISA backend; wider uniform analysis, scheduling, subgroup/cooperative-matrix lowering; wider SPIR-V (images, 64-bit ALU) | A hand-written emitter cannot scale to real shaders. The legacy emitter has been deleted; LLVM is the only compiler and coverage is tested per shader category. Structured divergence, matrix/helper, bounded wave32 subgroup, bounded 64-bit integer ALU, scalar 64-bit global/shared memory lowering, all-selector 64-bit global/shared atomics and bounded 128-bit vector global memory lowering (`<4 x i32>`/`<4 x float>` storage buffers) are in place; scheduling/spill, shared/constant 128-bit memory, 16-byte atomics, saturation/widening forms and per-thread PCs remain open |
| LLM kernels | Hand-written GEMV/GEMM, INT8/FP16 storage+math, INT8 dot | Cooperative-matrix GEMM/GEMV/attention, quantization (INT8/FP8) with defined scales, async pipeline, tiling chosen by the compiler | Hand-tuned demos do not generalise. Standard Vulkan extensions only; no invented capability bits |

### 2.7 Validation, performance and software

| Area | Bring-up baseline | Production-grade technique | Tradeoff / consequence |
|---|---|---|---|
| gem5 | Functional interpreter + analytical timing, atomic DMA, fixed adders | Functional → timing → cycle-level calibrated model; timing DMA, MSHRs/queues, cache models, DRAM model; stats and calibration against RTL | The current model can validate semantics, not performance. A calibrated model needs a microbenchmark suite, RTL traces and a maintained error budget |
| RTL verification | Verilator system tests, a few module benches, Python models | UVM/constrained-random for blocks, formal for MMU/coherence/arbiters, random ISA differential RTL-vs-emulator, functional coverage, assertion-based verification | System tests alone cannot find corner-case bugs in caches/coherence/preemption. UVM/formal is a large but unavoidable investment |
| Performance | Functional counters and an analyzer | PMU-style counters (issue, stalls, occupancy, sectors, DRAM bytes, queue depth), reproducible workloads, roofline-style analysis with stated assumptions | Counters without workloads are decoration. Never publish a FLOPS/bandwidth number without the workload, configuration and measurement method |

| Vulkan | Compute + headless graphics subset; 189 CTest entries / 115 `SKIP_RETURN_CODE` properties with `AURORA_SIM` configured (optional simulators/toolchains/`DEQP_VK_BIN` absent rows skip); no CTS | Vulkan 1.3 core subset + standard KHR/EXT extensions; dEQP-VK CTS subset with a tracked expected-failure list; validation layers as failures; no vendor extensions | "Our subset works" is not conformance. A tracked CTS subset is the only honest measure; full CTS remains a non-goal for v2 |
| Driver/OS | User-space `libaurora` with mock/simulator backend; no ioctl | User-space driver + kernel shim for contexts/VM/queues/fences; SoC/UMA memory management; no PCIe/DRM for the SoC target | Without a kernel interface there are no real contexts, no isolation, and no multi-process |

## 3. Technique selection

Each decision states the choice, the rejected alternatives, why, the
consequences, and what would reopen it. These are architecture decisions, not
implementation details; changing one requires the gem5 gate and a docs update.

### D1 — ISA: AISA v2, warp-SIMT and RISC-V-adjacent, not RVV

**Decision.** Keep AISA as the GPU ISA and define **AISA v2**:

- a fixed **128-bit** instruction word with 8-bit register fields,
  64+ architectural registers per thread, 32-bit immediates and compact
  literal pools;
- a 32-lane warp with explicit divergence (`BSSY`/`BSYNC`/`PBREAK`, mask
  stack) and subgroup operations;
- a separate uniform/scalar datapath and register file;
- FP16/BF16/FP8(E4M3,E5M2)/TF32/INT8/INT4 formats with defined rounding,
  saturation and NaN rules; FP32 fused FMA in RTL;
- 64-bit flat addressing with global/shared/constant/private spaces, vector
  64/128-bit accesses and descriptor-based tensor addressing;
- a weak memory model with scoped acquire/release and cache operators;
- warp-level MMA encodings (`m16n8k16` FP16/BF16, `m16n8k32` INT8/FP8,
  `m16n8k8` TF32) and async-copy/TMA-class bulk operations.

The ISA stays **RISC-V-adjacent**, not RISC-V: ELF/ABI, debug and the firmware
environment follow RISC-V where that buys tooling, while the instruction
encoding, warp execution and vector register model remain AISA/GPU-specific.
There is no RVV encoding and no `vsetvl` model. AISA v1 remains the bring-up
encoding and is kept decodable during the transition.

**Rejected.** (a) A wholesale switch to RVV: `vsetvl`/vector-length-agnostic
code, per-element register layout and CPU exception semantics do not map to a
fixed 32-lane warp, per-lane predicates and reconvergence; Vortex-style
RVV+SIMT is a research compromise, not a simpler path. (b) Keeping 64-bit v1
and adding prefixes for every new feature: the 5-bit register field is the
binding constraint; prefixes make decode and scheduling harder than a fixed
wider word. (c) A vendor binary-compatible ISA: no legal/open path and no
reason to inherit another vendor's constraints.

**Consequences.** Assembler, emulator, gem5 interpreter, RTL decoder and LLVM
backend all change; AISA v2 is a spec-freeze milestone (G1), not an incremental
opcode. The 128-bit word costs I-cache density; the compiler must use uniform
registers and constant pools aggressively. **Reopen if** synthesis shows the
128-bit I-fetch/decode is the area/timing bottleneck, or if LLVM's RISC-V
backend can be reused more cheaply than expected with a 64-bit+extension
format.

### D2 — Microarchitecture: 4 schedulers/SM, GTO, scoreboard + operand collector

**Decision.** A v2 SM has four sub-partitions, each with one 32-lane warp
scheduler issuing at most one warp instruction per cycle. Resident warps:
16 per SM at first (4 per scheduler), expandable to 32. Scheduling is
GTO/loose-round-robin with age matrices; a warp is eligible only when its
scoreboard dependencies are clear and its issue slot is free. Per-warp
scoreboards (6+ slots) cover memory, MMA and other long-latency operations;
fixed-latency ALU/FP results bypass. An operand collector (2–4 entries per
scheduler) decouples RF reads from issue.

**Rejected.** (a) Dual-issue per scheduler: it doubles operand bandwidth and
area for workloads that are latency- rather than issue-bound; modern GPU
schedulers issue one instruction per cycle per scheduler. (b) A fully
out-of-order per-warp pipeline: GPU latency hiding comes from warp-level
parallelism, and OoO per warp multiplies rename/scoreboard state with little
benefit. (c) Keeping the one-instruction-in-flight FSM: it caps memory-level
parallelism at one request per warp.

**Consequences.** RF banking, bypass networks, collector queues and scoreboard
CAMs become first-order area/timing costs. The compiler must schedule for
latency and register pressure. **Reopen if** profiling shows the four
schedulers are consistently issue-starved by RF/collector bandwidth, or if a
2-scheduler SM is enough for the target workloads.

### D3 — Register file: 256 KiB/SM class, banked, with a uniform file

**Decision.** Target a 256 KiB/SM register file (64K × 32-bit, a
256 KiB accelerator-class capacity) with multiple banks, wide per-operand reads,
write ports sized to the issue rate, and a separate uniform register file on
the scalar datapath. Register allocation and bank assignment are co-designed
with the LLVM backend; occupancy is a first-class compiler knob.

**Rejected.** (a) A small 32-register file with spills: it caps shader
complexity and destroys occupancy. (b) A single-ported monolithic array:
operand reads would serialise and the collector would stall. (c) A register
file per sub-partition only: it prevents workgroup-wide register sharing and
complicates occupancy.

**Consequences.** The RF is one of the largest blocks and a synthesis/timing
risk. Banking conflicts become a compiler/scheduling concern. **Reopen if**
area or timing at the target node (or FPGA) makes 256 KiB/SM infeasible; then
fall back to 128 KiB/SM and record the occupancy impact.

### D4 — Divergence: mask stack with explicit reconvergence first

**Decision.** Implement per-warp active masks with a hardware reconvergence
stack and explicit `BSSY`/`BSYNC`/`PBREAK` tokens. Structured control flow
from SPIR-V/LLVM uses the stack directly. Divergent spin-waits and other
unstructured cases get a defined forward-progress rule (reconvergence-point
scheduling and a watchdog), not silent deadlock.

**Rejected.** (a) Per-thread PCs / independent thread scheduling immediately:
it solves unstructured divergence but costs a PC and scheduling state per
thread and a much more complex scheduler. (b) Compiler-only if-conversion:
it cannot handle loops with side effects and grows code exponentially.

**Consequences.** Some unstructured divergent programs may be slower or
rejected until ITS exists. The ISA and compiler must agree on the stack
discipline and the forward-progress contract. **Reopen if** CTS/real shaders
or subgroup deadlock tests expose cases the mask stack cannot make progress on;
then add per-thread PCs as a v3 feature, not as a patch.

### D5 — Memory hierarchy: sectored L1 + MSHRs, sliced write-back L2, ECC

**Decision.** Per SM: 32–64 KiB L1D, 128 B lines with four 32 B sectors,
set-associative, per-sector MSHRs (32+ outstanding), write-through on global
stores initially, read-allocate; 16 KiB L1I with its own MSHRs; a shared
texture cache later. L2: 16+ hashed slices, 64 B lines, set-associative,
write-back, sectored, ECC, per-slice MSHRs, and a memory controller with DRAM
scheduling, refresh and QoS. The L2 is the GPU point of coherence.

**Rejected.** (a) Direct-mapped, one-outstanding, no-MSHR caches: they turn
real access patterns into serial queues. (b) A single monolithic L2: it cannot
be physically placed or scaled, and one hot address blocks the device.
(c) Write-back L1 immediately: it adds dirty-line coherence state before the
protocol is proven; start write-through and revisit.

**Consequences.** Coherence, ECC, compression and MSHR replay become a large
verification surface. Memory-side compression (zero/constant) can be added
early; framebuffer compression follows the ROP. **Reopen if** write-through
L1 traffic dominates measured bandwidth; then move to write-back with an
acquire/release invalidate protocol.

### D6 — Coherence and IOMMU: I/O-coherent L2, non-coherent L1, RISC-V IOMMU

**Decision.** The GPU L2 is I/O-coherent with the CPU's last-level cache over
the SoC fabric (an ACE-Lite/CHI-class AMBA fabric or the SoC's native coherent
fabric). GPU L1s are
**not** coherent: global stores are write-through, and acquire/release
operations plus kernel/submission boundaries perform the required
invalidate/flush. Page-table walks are coherent. On the SoC side, use the
**RISC-V IOMMU** (two-stage translation, device contexts, PASID, optional ATS)
rather than a bespoke SMMU.

**Rejected.** (a) Full MESI between CPU and GPU L1/L2: expensive, hard to
verify, and unnecessary for an I/O-coherent UMA device that respects the
programming model. (b) No coherence at all with only uncached mappings: it
makes CPU/GPU handoff and shared buffers fragile and blocks Vulkan's memory
model. (c) A custom SMMU: the RISC-V IOMMU already matches the CPU platform
and has a specification and ecosystem.

**Consequences.** The memory model document and the Vulkan memory model must
agree on availability/visibility and cache operators. Coherence litmus tests
are a gate. **Reopen if** the SoC fabric cannot provide I/O coherence; then
fall back to a software-managed model with explicit cache maintenance and
document the stronger restrictions.

### D7 — Front-end: RISC-V GSP firmware + hardware CP and multiple rings

**Decision.** A small RISC-V GPU system processor (GSP-class, RV32IMAC or
RV64) runs firmware for scheduling, contexts, power, error handling and
firmware update. A hardware command processor/queue engine handles multiple
rings (graphics, compute, copy), doorbells, fences and preemption requests.
The CP never interprets shader code; it sequences contexts and hardware
blocks. Firmware is open source and reproducible.

**Rejected.** (a) A hardwired CP only: it cannot implement contexts,
preemption, power management or policy changes without RTL revisions. (b) A
general-purpose application core as the GPU front-end: it drags in a
host-class core and an OS, and duplicates the SoC CPU. (c) Firmware on the
main application CPU: it couples GPU scheduling to the OS and prevents
independent reset.

**Consequences.** A second ISA/boot path, firmware tooling, a mailbox/doorbell
protocol and a security boundary. **Reopen if** firmware turns out to be on
the critical path for simple submits; then keep the fast path in hardware and
firmware only for policy.

### D8 — Contexts and preemption: per-process contexts, boundary-first preemption

**Decision.** Per-process contexts with GPU page tables, ASID/VMID, context
save/restore areas, per-context scheduling and fault isolation. Preemption is
implemented first at command/draw/dispatch boundaries and at warp/triangle
boundaries for compute/graphics; instruction-level preemption follows if
needed. A reset path recovers a hung context without resetting the device.

**Rejected.** (a) No contexts: no multi-process, no isolation, no robust
recovery. (b) Run-to-completion only: unacceptable for interactive graphics
and watchdogs. (c) Full instruction-level preemption from day one: large state
and verification cost; boundary preemption covers most policy needs.

**Consequences.** Save/restore state is large (RF, shared memory, scoreboards,
CP state); the driver and firmware must define it. **Reopen if** a workload
requires tighter latency than boundary preemption provides.

### D9 — Graphics: immediate-mode IMR with hierarchical Z, not TBDR

**Decision.** Keep an immediate-mode renderer: full primitive assembly and
clipping, top-left fill rule, 2×2 quads, perspective-correct interpolation,
early-Z/Hi-Z, stencil, 4×/8× MSAA, ROP with resolve and compression, and a real
texture unit. Add render-pass tile binning only if measured UMA bandwidth
demands it. TBDR is deferred.

**Rejected.** (a) TBDR now: it changes synchronization, framebuffer layout and
the driver, and the existing Vulkan subset/RTL assume immediate mode. (b) A
host reference rasterizer for "graphics support": it does not exercise the
RTL and cannot be called a GPU feature. (c) Post-processing AA instead of
MSAA: it does not implement the API's sample counts.

**Consequences.** IMR costs bandwidth on a UMA device; compression and Hi-Z are
the mitigations. The graphics pipeline is a multi-phase effort, not one
milestone. **Reopen if** the target is explicitly a low-power mobile-class
SoC and measured bandwidth/power makes TBDR necessary; then it is a v3
re-architecture, not an add-on.

### D10 — Texture: 4 TMUs/SM with a texture cache and format support

**Decision.** Four texture units per SM, a dedicated texture cache, bilinear/
trilinear/anisotropic filtering (2×/4× at first), LOD/clamp/wrap, sRGB,
shadow compare, integer formats, BC1–BC7 and ASTC decompression, and format
conversion. Texture sampling is a hardware block, not a shader loop.

**Rejected.** (a) Software sampling in the shader: correct but far too slow
and it does not provide derivatives/LOD semantics. (b) Bilinear-only forever:
real content needs mipmaps and anisotropy. (c) A separate texture ISA: the
existing `TEX` class is the right place; keep it in AISA v2.

**Consequences.** The format zoo and filter precision are a large verification
surface; the texture cache shares L2 bandwidth with the CUs. **Reopen if**
format support is constrained by silicon area; drop ASTC before dropping
mipmapping or sRGB.

### D11 — Compute/tensor: warp MMA + async copies, cooperative matrix maps to MMA

**Decision.** Warp-level MMA with FP16/BF16/FP8/INT8/INT4/TF32 inputs and FP32
accumulate, register and shared-memory operands, `ldmatrix`, and a TMA-class
bulk-copy engine with `mbarrier` for multi-stage pipelines. Vulkan
`VK_KHR_cooperative_matrix` is lowered to these instructions. A scalar
fallback may exist for correctness but is never advertised as acceleration.

**Rejected.** (a) A scalar-only "cooperative matrix": the canonical toy; it
does not exercise tensor hardware and misleads users. (b) One INT8 shape: it
cannot cover LLM/attention workloads. (c) Vendor-specific matrix extensions:
the task requires standard extensions only.

**Consequences.** MMA shapes/types multiply the datapath and numerics tests;
async copies require shared-memory lifetime and barrier discipline. **Reopen
if** the compiler cannot map a standard cooperative-matrix shape efficiently;
then restrict the advertised shape set rather than fake the feature.

### D12 — Compiler: LLVM + SPIRV-LLVM-Translator with an AISA backend

**Decision.** Replace the hand-written SPIR-V→AISA emitter with an LLVM-based
compiler: SPIR-V → LLVM IR → LLVM optimization → AISA backend (TargetMachine/MC
layer or a well-isolated IR→AISA emitter) → AISA binary. The backend implements
divergence/reconvergence, uniform-datapath analysis, register allocation
(greedy/linear scan with pressure heuristics), list scheduling for latency
hiding, subgroup/cooperative-matrix lowering and the AISA ABI.

**Implemented choice.** The in-tree front-end emits the scalar Aurora ABI
directly and the pipeline shells out to `opt`; the hand-written compiler has
been **deleted** (no fallback).  SPIRV-LLVM-Translator is not used yet: the
prebuilt toolchain ships no translator, and its vector/address-space IR would
need a normalisation layer back to the scalar ABI anyway.  The optimized-IR
uniformity analysis and structured divergence lowering (`BSSY`/`BSYNC`/
`PBREAK`) are implemented (G2.4); register allocation is a liveness allocator;
list scheduling and spilling remain open.  Revisit the translator when the
shader set grows past the current opcode list.

**Rejected.** (a) Continuing to extend the hand-written emitter: it cannot
scale to real shaders or optimization. (b) GLSLang→SPIR-V→custom codegen
without LLVM: better front-end, same codegen dead end. (c) A vendor compiler:
no open, reproducible path.

**Consequences.** A pinned LLVM toolchain, a new backend and a long test tail.
The ISA had to stabilize first (D1), and the backend is gated by the same
differential/CTS tests that justified deleting the hand-written lowering.
**Reopen if** LLVM's code size/build cost becomes unacceptable: revisit the
backend/toolchain split then; do not reintroduce a second spelling of the
shader lowering.

### D13 — Validation: gem5 gate for architecture, RTL for truth, UVM/formal for blocks

**Decision.** Keep the rule **spec → emulator golden vectors → gem5 gate →
RTL**. Add: (a) a calibrated gem5 timing model (§5); (b) random ISA
differential RTL-vs-emulator; (c) UVM/constrained-random and formal for
caches, coherence, MMU/IOMMU, arbiters and preemption; (d) PMU-style counters
and a reproducible workload suite; (e) a tracked Vulkan CTS subset. No
performance claim without a stated workload, configuration and measurement
method.

**Rejected.** (a) RTL-only validation: too slow and too late for architecture
work. (b) gem5-only validation: it cannot prove RTL timing or implementation
correctness. (c) "Tests pass" as the only gate: no coverage, no formal, no
differential.

**Consequences.** Verification effort grows faster than RTL effort; plan for
it. **Reopen if** a block is simple enough that formal alone is cheaper than
UVM; record the argument.

### D14 — Software: Vulkan 1.3 core subset + standard extensions, CTS subset

**Decision.** Target a documented **Vulkan 1.3 core subset**, including the
1.3 core promotions it relies on (synchronization2, dynamic rendering,
maintenance4, copy-commands2, shader integer dot product) and the 1.2
promotions (timeline semaphores, descriptor indexing, buffer device address),
plus the standard extensions that are not core: `VK_KHR_cooperative_matrix`,
and the `VK_KHR_shader_float16_int8` / `VK_KHR_16bit_storage` /
`VK_KHR_8bit_storage` set the LLM path already uses (integer dot product is
core in 1.3). Add `VK_EXT_subgroup_size_control` only if variable subgroup
size is implemented; the target subgroup size is 32 to match a warp. Run a tracked
dEQP-VK CTS subset; validation-layer errors are failures. No invented
extensions and no custom capability bits. LLM kernels use the same standard
extension set.

**Rejected.** (a) A custom "Aurora" extension set: unportable and a toy
signal. (b) Full CTS as a v2 gate: too large; a tracked subset is honest and
incremental. (c) Host-emulated graphics behind the ICD: it is not a GPU
implementation.

**Consequences.** CTS triage is ongoing engineering; features not in the
subset must fail loudly (`VK_ERROR_FEATURE_NOT_PRESENT`). **Reopen if** a
required workload needs an extension outside the list; add it explicitly with
CTS coverage, not silently.

## 4. Historical G0–G8 work-package archive

This section is the normative production plan. The old P0–P8 plan in
[roadmap §4](07-roadmap.md#4-whole-project-phase-plan)
is bring-up history, not the plan: P0 stays mandatory and each old item is
mapped to the G phase that continues it.

**G0 is complete on `73bf4e2`** (strict gate: 14/14 PASS, manifest
`build/g0/20261203T160702Z/manifest.json`). No other G phase is complete; the baseline is
frozen and relabelled, but the reproducible measurement sweep and the evidence
manifest are not finished). G1/G2/G3 are substantially advanced (verified v2
reference slices, LLVM structured-divergence lowering, RTL mask-stack/subgroup
ops/scoreboard/banked shared memory), G4 now has a real L2, MMU v2, device
IOMMU, translated I-fetch and two-warp contention coverage, G6 has an RTL
triangle/cube path and an RTL texture unit, and G8 has the release gate, gem5
L0/L1-v2 and seeded random int/FP/memory differentials. None of the production
phases meets its full exit gate yet. The only evidence accepted as "current"
is the bring-up inventory in
[verification §9](06-verification.md) and the current-stage table in
[verification plan §5](14-verification-plan.md).

**Verification levels.** Every phase names the `V0`–`V5` levels it needs for
exit; they are defined in [`14-verification-plan.md`](14-verification-plan.md):

| Level | Layer | Gate question |
|---|---|---|
| V0 | Unit/block testbenches | Does the block implement its frozen interface and corner cases? |
| V1 | Subsystem (CU, L2, MMU/IOMMU, CP, ROP, TMU) | Do the blocks work together, including faults and arbitration? |
| V2 | SoC full-system RTL | Does the integrated GPU+CPU+firmware system run the workload matrix? |
| V3 | Calibrated gem5 timing model | Does the model predict RTL behaviour within a stated error budget? |
| V4 | FPGA/emulation | Does the design close timing and survive long soak outside simulation? |
| V5 | Vulkan CTS subset and LLM workloads | Does the API subset conform and the end-to-end AI workload run? |

A phase is **done** only when (a) its exit criteria are checked commands with
recorded evidence at the named levels, (b) the documents are updated in the
same change, and (c) the full earlier gate matrix still passes. RTL compiles
are not evidence; a gem5-only result is not RTL evidence.

**Vulkan extension boundary (G5/G6).** Only the standard extensions selected in
D14 are permitted. An extension is advertised only when the RTL path executes
it. No vendor extension and no invented capability bit: a feature that is not
in the set fails loudly (`VK_ERROR_FEATURE_NOT_PRESENT`). The permitted set is:
Vulkan 1.3 core plus the promotions it relies on (synchronization2, dynamic
rendering, maintenance4, copy-commands2, shader integer dot product, timeline
semaphores, descriptor indexing, buffer device address), the
`VK_KHR_cooperative_matrix`, `VK_KHR_shader_float16_int8`,
`VK_KHR_16bit_storage` and `VK_KHR_8bit_storage` set the LLM path uses, and
`VK_EXT_subgroup_size_control` only if variable subgroup size is implemented.

### 4.1 Historical G0–G8 status dashboard (frozen; live status in 07-roadmap.md)

| Phase | Status | Requires | Depends on | Verification for exit |
|---|---|---|---|---|
| G0 Baseline freeze and measurement | **done** (`73bf4e2`) | — | — | strict V0/V1 gate + gem5 L0, 14/14 PASS |
| G1 AISA v2, memory model, reference semantics | in progress (spec + 64-bit, numeric, divergence, subgroup, scoped-memory and v2-L reference slices; some v2-L classes/ELF/weak memory open) | G0 | G0 | V0 + gem5 L0 |
| G2 LLVM shader compiler | partial (LLVM-only pipeline + control-sensitive structured divergence + bounded wave32 subgroup lowering; scheduling/spill/object emission and broader SPIR-V open) | G1 ABI freeze (v1 start allowed) | G1 | V0 differential + V5 CTest |
| G3 Microarchitecture v2 | partial (G3.1/G3.3/G3.3b/G3.6/G3.7: scoreboard, ready-mask scheduler, background LSU, mask-stack divergence, RTL subgroup ops/exit codes, 32-bank smem + PMU; RF/LSU/L1 v2 open) | G1 | G1 (may overlap G2) | V0/V1/V2 + V3 L1 |

| G4 Memory/UMA, MMU/IOMMU and coherence | partial (4-way write-back L2/MSHR + 32 B sectors + SECDED/ECC injection + zero/constant sector compression + opt-in 1/2/4/8/16 hashed slices with per-slice counters, opt-in A3b pipelined/banked-slice external scheduler, opt-in G3.5d bounded L1D/L2 sector-fill MSHRs, opt-in G4.2f ECC scrub-on-read/cache-policy hints, opt-in G4.2g bounded external controller (4-entry queue/open rows/refresh/aging `MEMCTL_*`), opt-in G4.2g.2 bounded 128 B L2 line/write-back, 8-entry compressed backing sidecar and per-request cache-policy sideband (`L2X_*`), host-write aperture, MMU v2 ASID/priv/A-D, device IOMMU on the MCU aperture, translated I-fetch, two-warp contention, bounded two-stage graphics path (`TS_MMU_*`) and opt-in DTLB invalidation (`DTLB_*`; batch-9 G4.4.3 nested stage-1 PTE GPA walks and G4.2g.3 cache-policy hint emission active); L1 128 B lines/multi-outstanding DRAM protocol/in-instruction sideband emission/general compressed backing/framebuffer-DCC-lossy compression/coherence/UMA open) | G1, G3 | G1, G3 | V1/V2 + formal + V3 L1 |
| G5 Compute/tensor and LLM | partial (bounded 2-D/3-D compute dispatch and invocation builtins on RefBackend+RTL; bounded synchronous COPY/FILL hardware commands with CP/CP-VM integration, byte-granular memmove and scatter-gather lists, and `COPY_*` evidence (A5b/A5c); INT8/FP16 RTL+gem5; RGBA8 general-compute storage images on RefBackend+RTL; storage-buffer and fixed sampled/storage image descriptor arrays with conservative robustBufferAccess/nullDescriptor on RefBackend+RTL; BDA on RefBackend; batch-9 G5.4.2 descriptor-indexing/robustness breadth active; async multi-queue overlap/other image formats/multi-warp open) | G1, G2, G3, G4 | G1–G4 | V0/V1/V2 + V5 |
| G6 Graphics v2 | partial (verified G6.9g secondary command buffers, G6.6r.2 ASTC/partial copies, G6.5j opt-in pair/quad ROP, G6.6q shared L1T and G6.6s requester contexts; batch-9 G6.9g.2 multi-subpass/input attachments, G6.6q.3 L0 texture cache, G6.5j.3 wide early-Z/Hi-Z and G6.6r.3 ASTC continuation active; geometry open) | G2, G3, G4 | G2, G3, G4 | V1/V2 + V5 |
| G7 Front-end, contexts, preemption, firmware | partial (four rings, per-context watchdog, MCU firmware, A1c graphics/compute engine classes/WAIT_OTHER/kernel command-interface ring, A2d queue persistence/completion records, A2e bounded hardware completion-queue writer/DMA with IRQ, A2g event queue/coalescing, A2h bounded hardware-validated protected queue doorbell table + single-vector message-signalled interrupt, opt-in A5d.2 braided graphics fixed-function/compute overlap with independent queue fences and bounded same-line write hazard fault; batch-9 A2h.2 multi-vector MSI, G7.4 firmware service split and A5d.3 multi-ring DMA active; true overlapping execution, scatter/gather/multi-ring completion queues, full per-process MSI-X/protected doorbell ecosystem, contexts/save-restore/preemption/driver ABI open) | G3, G4 | G3, G4 | V1/V2 + V3 L1 |
|

`partial` always means "a bring-up foundation exists"; it never means the
phase's scope is complete.

### G0 — Baseline freeze, measurement and relabelling

**Status:** partial — the baseline exists and is labelled; the reproducible
measurement manifest and counter sweep are open. **Verification:** V0/V1
bring-up evidence + gem5 L0. **Depends on:** none. **Unblocks:** G1.

**G0.2 evidence (this revision).** The gate matrix is now executable as
`scripts/run_g0_gate.sh`, which records revision, tool versions, artifact
hashes and per-step PASS/FAIL/SKIP in `build/g0/<timestamp>/manifest.json`.
A no-rebuild run on the `f62ed28` baseline is recorded in
[15-g0-baseline.md](15-g0-baseline.md#6-current-status-2026-12-03-f62ed28):
10 rows pass, the MCU row fails because the reused simulator predates the MCU
dispatch/IRQ commits, and gem5 L0 is skipped because `gem5.opt` is not built.
The full G0.2 gate matrix therefore stays **open** until a `--build --strict`
run on a clean frozen revision is green; the manifest is not yet a
frozen-SHA evidence table.

| # | Work package (ordered) | Deliverable | Done when |
|---|---|---|---|
| G0.1 | Freeze the baseline: commit/tag, pinned toolchain and submodule SHAs, RTL/sim configuration (CUs, warps, MMA off, MMU on the SoC), gate commands. | Baseline manifest in [verification plan §5](14-verification-plan.md) and [roadmap §1](07-roadmap.md). | A reader reproduces the table without guessing a config. |
| G0.2 | Re-run the bring-up gate matrix on that manifest: Python, CTest, RTL system/unit TBs, SoC, MCU, gem5 smoke + arch gate. | Evidence table: revision, config, command, result. | Every row is PASS or a filed defect; skips are explained. |
| G0.3 | Freeze a counter baseline (cycles, issue, stall reasons, L1/L2 sectors, DRAM bytes) for vecadd, SAXPY, reduction, atomics and triangle at the fixed config. | Versioned baseline table plus raw `aurora-prof` JSON artifacts referenced by path/hash. | Two consecutive runs agree; no performance claim is attached. |
| G0.4 | Relabel every document: bring-up baseline vs target, no conformance claim, no unsupported "done". | Doc diff across README and `docs/`. | A claim-word grep and the link check are clean. |
| G0.5 | Define V0–V5 and wire every G phase to the levels it needs. | [14-verification-plan.md](14-verification-plan.md). | Every phase gate names its V-levels and evidence. |

**Deliverables:** baseline manifest and evidence table; the verification plan;
the relabelled document set. **Exit criteria:** (a) manifest and evidence table
checked in; (b) gate matrix green on the manifest; (c) baseline counters
reproducible; (d) no unsupported claim; (e) V0–V5 referenced by every phase.
**Risks:** stale numbers unless the manifest is re-run on RTL changes
(mitigation: G8 release re-run); Verilator memory limits — MMA-enabled full-top
builds exceed the current host budget (mitigation: record the config and keep
MMA builds opt-in). **Explicitly deferred:** any architecture change; a hosted
CI service.

### G1 — AISA v2, memory model and reference semantics

**Status:** in progress — **spec + verified reference slices**. AISA v1
remains the bring-up ISA; `MEMBAR` is still a no-op and no RTL implements v2.
[`16-aisa-v2.md`](16-aisa-v2.md) now specifies the v2 register file/vector
view, divergence and mask stack, 64-bit flat addressing, the scoped memory
model, the data formats and the dual-decode encoding (64-bit v2-C + 128-bit
v2-L). The **implemented** increments are the 64-bit class-7 slice
(`F2F.E4M3`, `F2F.E5M2`, `FP82F.E4M3`, `FP82F.E5M2`, `LEA.64`, plus the
retrofitted `F2F.F16`/`F2F.F32`/`F2F.BF16`/`FADD.F16`/`FMUL.F16`), the G1.3
numeric-format slice (`F2F.TF32`, `TF322F`, `BF162F`, `I2I.S8/U8/S4/U4`,
`PACK.S4/U4`, `UNPACK.S4/U4`) and the class-3 divergence reference slice
(`BSSY`/`BSYNC`/`PBREAK`, mask stack depth 8, static structured-CFG
validation and the dynamic mask-stack faults), in the assembler, the
reference emulator and the gem5 interpreter.  The G1.4 scoped-memory slice
(scoped `LDG`/`STG`/`ATOM`/`RED`/`ATOMS`, `MEMBAR`/`FENCE` and the 54-variant
litmus corpus) is implemented in the same models.  **G1.1/G1.6** now also
include the **v2-L 128-bit reference slice**: the frozen 16-byte word layout,
the full 64-GPR file, the `V0..V15 = R4n..R4n+3` alias (no separate vector
file), `R32..R63` addressing, `IADD/ISUB/IMUL/MOV.S32`, `VLD/VST.128` with
scoped order/scope and the 128-bit vector ALU/bitwise ops, plus the
`--isa v1|v2` assembler target and the `.isa v2` directive.  The **G1.2/G1.5
subgroup/warp + capability slice** adds `BALLOT.SYNC`, `MATCH.ANY`, the six
`REDUX` selectors, the defined `SHFL` broadcast/butterfly forms,
`S2R %isa_version`/`%isa_features`/`%warps_per_cta`, and a
`.note.aurora.isa`/`aurora-isa` capability descriptor emitted by the
assembler.  The bounded **64-bit integer ALU slice** (§9.9 of `docs/16`)
specifies and implements `AND/OR/XOR/SHL/SHR/SAR64`, `SETP.*64`, `SEL64`,
`SEXT64/ZEXT64`, `NEG64/NOT64`, `MOV64`, `LEA.64` and the op-31
`MUL64/DIV64/REM64/MIN64/MAX64` group plus bounded class-7 immediates alongside
the v1 `IMAD.WIDE`/`IADD64`/`ISUB64`/`SETP.EQ64`; it is implemented in the
emulator/toolchain, RTL (with a fixed-64-cycle iterative multiply/divide/
remainder unit) and bounded LLVM lowering (see G2/G3 below); the bounded
scalar 64-bit global memory slice (aligned non-atomic `LDG.U64`/`STG.U64`
split/merge, 64-bit line coalescing, RTL + compiler + `SimBackend`) lands as
G2.8; G2.9 adds bounded 64-bit shared loads/stores (`int64_shared`:
`LDS.64`/`STS.64`); G2.9b extends 64-bit atomics to all eight selectors on
global `ATOM`/`RED` and shared `ATOMS` (`ADD/MIN/MAX/AND/OR/XOR/EXCH/CAS`,
`.U64`/`.S64` MIN/MAX).  G5.x completes the scalar SPIR-V 64-bit breadth
(bitfield/bitreverse/bitcount, carry/borrow/extended multiply, rotates,
GLSL builtins, exact i64<->f32 conversions, 64-bit push constants, `u64vec2`
storage layout, compute/vertex/fragment) and advertises `shaderInt64`; 128-bit/
saturating results, 16-byte atomics, shared/constant 128-bit vector memory,
64-bit graphics stage I/O, `Float64`, scoped class-7 RTL forms and gem5
updates for the new ops remain deferred (bounded global 128-bit vector memory
landed separately in G2.10).  They pass the emulator corpus (391 tests, 5 skipped), the host
interpreter differential (27/27 vectors) and the native gem5 L0 gate
(`run_arch_gate.sh --strict`, 27/27 vectors).
**Remaining G1 work is not done** — the weak/TSO memory system, the v2-L
FP/CTRL/MMA/UNIFORM classes, FP8/TF32/INT4 MMA formats, a real ELF/loader
integration for the capability note, gem5 coverage of the bounded 64-bit ALU
class-7 ops and per-thread PCs remain open/deferred; the G1 reference slices
other than the bounded 64-bit integer ALU slice make no RTL claim.
**Verification:** V0 emulator + gem5 L0. **Depends on:** G0. **Unblocks:** G2
(ABI), G3 (decode/execution), G4 (memory model). No RTL implementation in this
phase.

| # | Work package (ordered) | Deliverable | Done when |
|---|---|---|---|
| G1.1 | Encoding freeze: 128-bit word layout, 8-bit register fields, 64+ registers/thread, 32-bit immediates and constant pools, field maps, v1 dual-decode. | `docs/01-isa.md` v2 encoding chapter per D1 + `sw/aurora_asm/isa.py` metadata. | Every listed instruction has a complete encoding; no undefined fields. |
| G1.2 | Divergence and reconvergence: mask stack, `BSSY`/`BSYNC`/`PBREAK`, structured-CFG discipline, forward-progress contract, subgroup/warp ops. | Spec text, assembler/disassembler, emulator tests. | Directed divergence/reconvergence vectors pass; a divergent spin-wait has a defined outcome, not a hang. |
| G1.3 | Data types and numerics: FP16/BF16/FP8(E4M3,E5M2)/TF32/INT8/INT4 contracts; rounding, saturation, NaN payloads, FP32 fused FMA, tensor fragment layouts. | Spec + emulator + numeric vectors. | The FP corner-case suite passes for every added format; FP32 `FFMA` is specified as fused. |
| G1.4 | Memory model: scoped acquire/release (`.cta`/`.gpu`/`.sys`), cache operators, all-width atomics, fence semantics; update [memory model](03-memory-model.md). | Spec + litmus corpus (MP/SB/LB/IRIW/WRC/RWC-style) + runner. | Only allowed outcomes occur; availability/visibility is stated operationally. |
| G1.5 | Reference implementation: assembler round-trip, emulator semantics, ABI/ELF/debug conventions, golden-vector framework. | `sw/aurora_asm` changes + `golden.py` vectors. | Assembler/disassembler round-trip; the emulator implements every new instruction. |
| G1.6 | gem5 interpreter port and gate extension. | `thirdparty/aurora-gem5/src/dev/aurora/aurora_isa.cc` + gate vectors. | Every vector passes the native gem5 L0 gate with `--strict`; no RTL change was needed to claim G1. |

**Progress this revision (only what is verified):**

| # | State | Evidence |
|---|---|---|
| G1.1 | Partial: dual-decode scheme and v2-C field contract frozen; the v2-L 128-bit layout is **frozen and implemented** (16-byte words, 8-bit `rd/ra/rb/rc`, 8-bit `typ`, `imm32`, `scope`/`flags`, 64 GPRs, `V0..V15` alias), with the `--isa v1|v2` target; `S2R %isa_version`/`%isa_features`/`%warps_per_cta`, the `.note.aurora.isa` note and `aurora-isa` JSON capability descriptor are implemented in the models/toolchain (no loader consumes them); constant pools (`LDC.64`) and the remaining v2-L classes are spec-only | `docs/16` §7.4/§9.7/§9.8, `isa.py`, `capability.py`, `tests/test_aisa_v2.py` (`TestV2LEncoding`, `TestIsaMode`, `TestCapabilityABI`), `isa_v2_vecreg`, `isa_v2_r64`, `isa_v2_capability`, gem5 gate |
| G1.2 | Partial: mask stack depth 8, `BSSY`/`BSYNC`/`PBREAK`, static structured-CFG checks plus dynamic overflow/underflow/misnest/unbalanced/double-arrival faults, barrier divergence guard; directed nested-if/else, loop-break, uniform-branch, reconvergence, predication and spin-wait-watchdog tests; v2 subgroup/warp ops (`BALLOT.SYNC`, `MATCH.ANY`, `REDUX.*`, `SHFL` broadcast/butterfly) are implemented over the active/path mask with the divergence fault; per-thread PCs remain spec-only | `tests/test_aisa_v2.py` (`TestSubgroup*`), `isa_v2_divergence`, `isa_v2_loop_break`, `isa_v2_subgroup`, gem5 gate |
| G1.3 | Partial: FP16/BF16/FP8 conversion, TF32 rounding/reinterpretation, BF16 widening and INT8/INT4 saturating conversion plus pack/unpack implemented with the shared integer RNE and canonical-NaN contract; FP8/TF32/INT4 MMA shapes and tensor fragment layouts are spec-only | `tests/test_aisa_v2.py`, `isa_v2_numerics`, `isa_v2_numeric2`, gem5 gate |
| G1.4 | Partial: scoped `LDG`/`STG`, scoped 32/64-bit `ATOM`/`RED`/`ATOMS`, `MEMBAR`/`FENCE` order+scope forms and fault checks implemented in the assembler, Python emulator and gem5 interpreter; MP/SB/LB/IRIW/WRC/RWC corpus (54 variants) + runner assert permitted/forbidden outcomes. The reference models are still SC, so weak/TSO outcomes are not modeled; real weak semantics and RTL fences are G4 | `tests/test_aisa_v2.py`, `tests/test_litmus.py`, `tests/litmus/`, `isa_v2_scoped_mem` + `litmus_*` vectors, gem5 gate |
| G1.5 | Partial: reference assembler/disassembler round-trip for every implemented instruction, including the G1.4 scoped ops, the G1.1 v2-L 128-bit forms (16-byte records, `.qword` fallback, `--isa v1|v2`) and the subgroup/capability ops; the `.note.aurora.isa` note and `aurora-isa` JSON are emitted and parsed; debug conventions and a real ELF/loader path remain spec-only | `run_isa_test.sh` PASS, 27 vectors |
| G1.6 | Partial: gem5 interpreter implements all six slices (64-bit, numeric, divergence, scoped memory, v2-L 128-bit, subgroup/capability) with the 64-GPR file, the vector alias and the capability registers; no RTL port | `run_arch_gate.sh --strict` PASS, 27 vectors |
| G1.7 | Partial: bounded 64-bit integer ALU slice (v1 class-0 64-bit words + class-7 `LEA.64`/`AND64..MOV64`/`SETP.*64`/`SEL64`/`SEXT64`/`ZEXT64`/`NEG64`/`NOT64` and op-31 `MUL64`/`DIV64`/`REM64`/`MIN64`/`MAX64`, register and class-7 immediate forms); emulator, assembler/disassembler, C++ RefBackend/SimBackend, RTL `ALU64`/`SIMTCore` (bounded 64-step iterative mul/div/rem) and bounded LLVM lowering including i64 mul/div/rem/negate/not/loop/phi; scalar 64-bit global loads/stores (G2.8) build on the paired-register representation; 128-bit/saturating results, `R32..R63` in v1/v2-C, 16-byte/vector memory in the narrow path and v2-L 64-bit classes remain deferred (G2.9/G2.9b add bounded 64-bit shared lowering and all-selector global/shared atomics); gem5 port not updated in this increment | `tests/test_aisa_v2.py`, `tests/run_alu64_sim.py`, `tests/run_mem64_sim.py`, `tests/random_isa/run_random_isa.py --kind i64|mem64`, `tests/test_llvm_compiler.cpp` `int64_alu`/`int64_wide`/`int64_mem`, `tests/test_sim_backend.cpp` |

**Deliverables:** frozen AISA v2 spec; updated memory-model spec; assembler,
emulator and gem5 interpreter; extended golden-vector corpus. **Exit
criteria:** (a) encoding and semantics frozen (v2.0); (b) assembler round-trip
and emulator implement every new instruction; (c) divergence and memory-model
litmus vectors pass in the emulator; (d) the gem5 L0 gate runs all vectors with
`--strict`; (e) no RTL change is required for the claim. **Risks:** encoding
churn once the LLVM MC layer is prototyped (mitigation: freeze after a
paper-decode review; dual-decode v1); litmus tooling work (mitigation: reuse a
small in-tree runner, not an external model checker). **Explicitly deferred:**
RTL implementation, per-thread-PC independent scheduling (D4), RVV.

### G2 — LLVM shader compiler

**Status:** done for every shipped shader category.  The Vulkan stack is
LLVM-only: SPIR-V → in-tree scalarising LLVM IR front-end → external LLVM 18
`opt` (verify/mem2reg/instcombine/simplifycfg) → isolated LLVM-IR→AISA emitter.
`spirv2aisa.cpp` has been deleted and `AURORA_VK_COMPILER` no longer exists;
a missing `opt` fails configure and runtime compilation loudly.  Covered:
vecadd/SAXPY (loops/phi), shared memory + barriers, LLM GEMV/fp16/int8 dot
(including saturating forms), all six graphics stages (triangle, cube,
depth-tested triangle), VK_KHR_cooperative_matrix INT8/FP16 GEMM, and
structured per-lane divergence.  The graphics breadth increment adds
`discard`/`OpKill` (AISA `KILL` plus a fragment discard-status word the host
and RTL ROP honour), `FragCoord`, `FrontFacing`, flat/integer and
noperspective varyings, the common `GLSL.std.450` ops (clamp/min/max/sqrt/
abs/floor/ceil/trunc/fract, integer abs/min/max/clamp), and uniform
`OpSwitch`.  `FragCoord`, `FrontFacing`, flat varyings and `discard` are
pixel-checked on RefBackend and on the RTL graphics path
(`graphics_breadth_sim`); the GLSL/int kernels are executed on both backends,
while the RTL math vector omits `FSqrt` because the current RTL FPU model
reports it unsupported.  The shader-breadth increment adds column-major
`mat2/3/4` lowering (`OpMatrixTimesVector`/`VectorTimesMatrix`/
`MatrixTimesMatrix`/`MatrixTimesScalar`/`OpTranspose`, std430 `MatrixStride`,
`OpDot` and constant `OpVectorShuffle`), GLSL helper functions
(`OpFunctionCall` emitted as internal LLVM functions and expanded by
`always-inline`+`globaldce`, so helper loops and nested calls survive to
inlining), and default-valued specialization constants.  `matrix_ops`,
`helper_functions`, `spec_const` and the vertex-stage `mat_transform.vert`
are differential-tested on RefBackend and the RTL model; matrix values are
scalar SSA, so shapes whose live set exceeds the 23-GPR budget (for example a
live `mat4*mat4`) are rejected instead of spilled.  G2.4 adds a uniformity
analysis over the
optimized IR: uniform branch conditions keep the old `BRA`/`BRA.P` fast path;
structured non-uniform selections open `BSSY` regions closed by `BSYNC` at the
immediate post-dominator, and divergent loop exits use `PBREAK` inside the
loop's region.  `test_llvm_compiler` compiles a nested if/else and a per-lane
break loop, runs them on RefBackend, and compares every lane against a
hand-written AISA kernel and the CPU formula; `test_sim_backend` repeats the
same words on the RTL `aurora_sim` model.  The subgroup increment adds
`OpGroupNonUniform*` lowering to `VOTE.*`/`SHFL.*`/`MATCH.ANY`/`REDUX.*` with
active/path-mask semantics, subgroup size/id/lane/mask builtins, and
`subgroup_*` differential kernels covering vote/ballot, integer/float/logical
reductions and scans, shuffles/quad, divergent branches, partial second wave
(block 48) and four-wave block-128 independence; the ICD advertises the
implemented compute-stage wave32 operations while rejecting clustered/
partitioned/64-bit-extended forms loudly.  The bounded 64-bit integer ALU slice also lowers i64
add/sub/mul/div/rem/bitwise/shifts/compares/select, `sext`/`zext`/`trunc`,
`OpSNegate`/`OpNot` and bounded structured loop `phi`s on aligned register
pairs (`int64_alu` and `int64_wide` compiled kernels, RefBackend + RTL
`SimBackend`).  G2.8 adds scalar 64-bit global memory (`uint64_t`/`int64_t`
storage-buffer loads/stores, dynamic/constant indices, divergent branch) to
the narrow-address compiler and both backends (`int64_mem`), with an explicit
non-atomic two-word split contract.  G2.9 adds bounded 64-bit shared
loads/stores (`int64_shared`: `LDS.64`/`STS.64`) and all-selector 64-bit global/shared
atomics (`atomic64`, `atomic64_breadth`: `ATOM`/`RED`/`ATOMS` `.U64`/`.S64`
ADD/MIN/MAX/AND/OR/XOR/EXCH/CAS) with atomic little-endian word-pair RMW;
16-byte atomics, saturating/128-bit forms, shared/constant 128-bit memory
and unstructured i64 CFG remain rejected loudly.  G5.x completes the bounded
scalar 64-bit SPIR-V surface (bitfield insert/extract, bitreverse/bitcount,
carry/borrow and extended multiply, saturating abs/sign/min/max/clamp,
find-bit, rotate, exact i64<->f32 conversions, 64-bit push constants and
`u64vec2` std430) and advertises `shaderInt64 = VK_TRUE` for that surface
across compute/vertex/fragment; 64-bit graphics stage I/O, `Float64`
conversions, vector `OpPhi` and 64-bit `OpSwitch` remain loud rejections.
G2.10 adds the bounded 128-bit global vector memory contract
(`LDG.128`/`STG.128`/`LD.128`/`ST.128` or whole `<4 x i32>`/`<4 x float>`
storage-buffer lowering): naturally 16-byte-aligned four little-endian word
transactions in aligned even four-register GPR/UR windows, code-1/2/3 fault
checks, predication/divergence, line coalescing, and explicit non-atomic
four-word semantics across emulator, RTL LSU/L1/L2/coalescer, compiler,
RefBackend and `SimBackend`; shared/constant 128-bit and 16-byte atomics
remain loudly rejected.
Evidence/commands:
`ctest --test-dir build/vulkan` now has 84 CTest entries; the host slice is
37 pass + 1 skip, and the targeted RTL rows (`demo_*_sim`,
`sim_backend_unit`, `alu64_rtl`, `random_isa_i64_rtl`, ...) pass.
`PYTHONPATH=sw python3 -m unittest discover -s tests` is
457 tests OK (5 skipped); `tests/run_g3_sim.py` passes the RTL mask-stack
slice.  The legacy
`--reject-divergent-branches` flag is now a deprecated compatibility knob;
truly unstructured divergent CFG still fails loudly.  The
pre-removal differential test proved metadata parity for every category and
bit-identical vecadd/SAXPY output.  Remaining gaps (mipmapped sampling/other
storage-image formats and image atomics, the rest of GLSL.std.450,
lane-varying `OpSwitch`, saturating/128-bit 64-bit forms, 64-bit
memory/atomics, atomics, RTL FPU div/sqrt, SPIRV-LLVM-Translator,
object/ELF emission, scheduling/spill, per-thread PCs, irreducible CFG) are
documented in
[LLVM compiler](12-llvm-compiler.md).  **Verification:** V0 compiler tests
(`llvm_compiler`, `spirv_compiler`, `coopmat_lowering`, `graphics_pipeline`) +
V5 CTest/loader (39 entries; the RTL tests run when `aurora_sim` is
available).  **Depends on:** G1 ABI freeze.  **Unblocks:** G5/G6 shader
lowering quality.

| # | Work package (ordered) | Deliverable | Done when |
|---|---|---|---|
| G2.1 | Pin LLVM; reproducible fetch script; no vendored blob. | Pinned toolchain script + version manifest. | Done: LLVM 18.1.8, SHA-256 pinned, CMake requires `opt`. SPIRV-LLVM-Translator remains unused (see decision); Bazel still discovers `opt` at run time. |
| G2.2 | AISA backend skeleton: isolated LLVM-IR→AISA emitter; AISA ABI and object/ELF emission. | Backend source + ABI document. | Emitter + `CompileResult` ABI done; object/ELF emission and a standalone ABI document remain. |
| G2.3 | Compute coverage: vecadd, SAXPY, reduction, GEMV, GEMM, cooperative matrix. | Compiler + differential tests vs emulator. | Done for vecadd/SAXPY/shared_rotate/LLM GEMV/dot/coopmat; reduction not exercised. |
| G2.4 | Divergence/reconvergence lowering, uniform-datapath analysis, register allocation, list scheduling, occupancy heuristics. | Backend passes + targeted shaders. | **Divergence lowering done:** optimized-IR uniformity analysis, structured selections → `BSSY`/`BSYNC`, divergent loop exits → `PBREAK`, nested regions coalesced, `P2R`/`R2P` for `select i1`; nested-if/else and per-lane-break vectors match a hand-written AISA kernel on RefBackend and the RTL sim. Liveness RA is done; scheduling/spill and occupancy numbers remain. |
| G2.5 | Subgroup and cooperative-matrix intrinsics lower to AISA MMA; vertex/fragment shaders for the graphics path. | Lowering tests + pixel-exact triangle/cube. | Done on RefBackend: MMA.M16N8K16 INT8/FP16 GEMM and pixel-checked triangle/cube/depth. Vertex/fragment stages now also execute on the RTL (G6), so the compile path is exercised on both backends. Graphics breadth: `discard`/`FragCoord`/`FrontFacing`, flat/integer varyings and uniform `OpSwitch`, with RefBackend and RTL pixel/differential tests. Shader breadth: `mat2/3/4`, `OpTranspose`, `OpDot`, `OpVectorShuffle`, helper functions and default specialization constants, differential-tested on RefBackend and the RTL (`matrix_ops`, `helper_functions`, `spec_const`). Bounded wave32 subgroup lowering: vote/ballot/ballot-bit/shuffle/quad/integer+float/logical reductions and scans plus subgroup builtins, differential-tested on RefBackend and RTL; clustered/partitioned/64-bit-extended forms rejected. |
| G2.6 | Make LLVM the only compiler; integrate into loader tests. | CMake/CTest wiring + docs. | Done: legacy deleted, `AURORA_VK_COMPILER` removed, 39 CTest entries, missing LLVM fails loudly. |
| G2.8 | Bounded narrow-address scalar 64-bit global memory (`int64_t`/`uint64_t` loads/stores). | AISA/assembler/emulator + RTL LSU/L1/L2 coalescing + LLVM/Vulkan lowering + directed/random differentials + docs. | Done: aligned `LDG.U64`/`STG.U64`/`LD.U64`/`ST.U64` little-endian word split/merge into aligned pairs, direct/dynamic/predicated/divergent forms, code-1/2 fault checks, 64-bit line coalescing and counters; `tests/run_mem64_sim.py`, `random_isa --kind mem64`, `int64_mem.spv` on RefBackend + RTL `SimBackend`; explicit non-atomic split-store boundary; 64-bit atomics, 64-bit shared compiler lowering and 128-bit vector memory rejected/fault loudly. |
| G2.9 | Bounded 64-bit shared-memory compiler lowering + 64-bit global atomics (`ATOM.ADD/EXCH/CAS.U64`, `RED.ADD/EXCH.U64`). | AISA/assembler/emulator + RTL LSU/L1/L2 8-byte RMW + LLVM/RefBackend/SimBackend + directed/random differentials + docs. | Done: aligned 64-bit shared `LDS.64`/`STS.64` lowering (dynamic index, predication/divergence, little-endian pairs, compile-time/runtime alignment rejections) and bounded global atomics with same-line ordering, MSHR/coalescer interaction and code-1/2 faults; `int64_shared.spv`, `atomic64.spv`, `tests/run_atomic64_sim.py`, `random_isa --kind atom64`, `tests/test_mem64.py`; `shaderInt64` advertisement landed later in the G5.x scalar breadth row. |
| G2.9b | Remaining 64-bit global atomic selectors + shared 64-bit `ATOMS`. | AISA/assembler/emulator + RTL `AtomicALU64`/SIMTCore/`SharedMem`/L1/L2 + LLVM/RefBackend/SimBackend + directed/random differentials + docs. | Done: all eight selectors (`ADD/MIN/MAX/AND/OR/XOR/EXCH/CAS`) for global `ATOM`/`RED` and shared `ATOMS`, `.S64` signed MIN/MAX via the memory `S` bit and unsigned `.U64`, little-endian pair RMW and shared two-word serialised RMW, same-line ordering/MSHR/coalescer preservation, loud code-1/2 faults; `atomic64_breadth.comp`, `atomic64.spv`, extended `run_atomic64_sim.py`/`run_mem64_sim.py`/`test_mem64.py`/random `atom64`; 16-byte atomics, shared/constant 128-bit memory and `shaderInt64` remain unadvertised. |
| G2.10 | Bounded 128-bit vector global memory (`LDG.128`/`STG.128`/`LD.128`/`ST.128`, whole `<4 x i32>`/`<4 x float>` storage-buffer lowering). | AISA/assembler/emulator + RTL LSU/L1/L2/coalescer + LLVM/RefBackend/SimBackend + directed/random differentials + docs. | Done: naturally 16-byte-aligned four-word little-endian split/merge in aligned even four-register GPR/UR windows, code-1/2/3 fault checks, predication/divergence, line coalescing (`coalesce_128_contig`), explicit non-atomic four-word semantics; `tests/run_mem128_sim.py`, `random_isa --kind mem128`, `tests/test_mem128.py`, `vec128_mem.comp` on RefBackend + RTL `SimBackend`; shared/constant 128-bit, malformed/unaligned windows and 16-byte atomics fault/reject loudly. |

**Deliverables:** LLVM-only compiler (done); pinned toolchain (done); liveness
RA, structured divergence lowering and cooperative-matrix lowering (done);
wider SPIR-V and scheduling/spill (remaining). **Exit criteria:** (a) the
documented shader set compiles and passes the same loader/CTest suite (done, 39
entries); (b) differential evidence was recorded before deleting the legacy
lowering (done); (c) divergence policy and cooperative-matrix shaders are
handled (done for the shipped set, including structured per-lane divergence);
(d) the build is pinned and reproducible (LLVM 18.1.8); (e) performance is
reported only with a workload and counters. **Risks:** LLVM toolchain size,
wider SPIR-V coverage. **Explicitly deferred:** images/samplers, unimplemented
16-byte atomics, shared/constant 128-bit memory and saturating/128-bit forms, object/ELF emission, per-thread PCs,
irreducible CFG and an LLVM toolchain for GPU firmware.

### G3 — Microarchitecture v2

**Status:** partial (second microarchitecture slice). The SM still issues one
warp instruction per cycle, but it now has an explicit ready-mask scheduler
(round-robin default, GTO/age hook), a per-warp memory scoreboard and a
decoupled LSU with two independent memory-instruction slots, so up to two
warps can have an access outstanding and only the owning warps are blocked;
the shared-memory array is physically banked (32 banks x 4 B) and reports
warp-level bank conflicts.  G3.3's first increment adds warp divergence and
reconvergence in RTL: a per-warp mask stack of depth 8, `BSSY`/`BSYNC`/
`PBREAK`, and a bounded per-region continuation list. **G3.2/G3.1b** adds an
opt-in bounded banked vector RF/operand collector (2/4/8 index banks, 1/2/4
buffered collector entries, banked 64-bit pair writeback) with the default
1 bank/0 entries unchanged; 32 GPRs/lane logical storage, the single issue
port, 64+ GPR/256 KiB physical RF, scalar/uniform split, MSHRs and the
four-scheduler SM shell are still target. The functional PMU counters gained
scoreboard/scheduler, shared-bank and `RF_*` register-file/collector fields.
**Verification:** V0/V1/V2 + V3 L1 (calibration v2 on the current RTL + held-out v2: 4 PASS / 1 WARN / 0 FAIL; V3 open on structural gaps).
**Depends on:** G1; may
overlap G2.

| # | Work package (ordered) | Deliverable | Done when |
|---|---|---|---|
| G3.1 | SM shell: four sub-partition schedulers, GTO/loose-RR with age tracking, 16–32 resident warps, per-warp scoreboard and operand collector (D2). | RTL + scheduler/scoreboard unit TBs. | A warp stalls only on real dependencies; issue eligibility is checked by directed tests. |
| G3.2 | Register file: 64+ registers/thread, banked 256 KiB/SM class RF, separate uniform file, wide operand reads (D3). **Partial:** opt-in index-banked vector RF + bounded operand collector + banked 64-bit pair writeback (`RF_*`), plus opt-in A3.2 bounded scalar/uniform ALU and scalar export bus (`SCALAR_*`, branch slice), evidence, standalone/Chisel/full-RTL differentials landed; default 1 bank/0 entries unchanged. | RF RTL + bank-conflict TB + synthesis/timing trial. | Directed bank patterns meet the read-port budget; the area/timing trial is recorded. |
| G3.3 | Divergence in RTL: mask stack, `BSSY`/`BSYNC`/`PBREAK`, reconvergence tokens, subgroup ops. | Core changes + divergence TBs. | Divergent kernels execute and reconverge; the forward-progress rule is tested. |
| G3.4 | LSU/coalescer v2: sector masks, same-word store merge, 1/2/4/8/16-byte lanes, multiple outstanding requests, per-sector MSHRs. | LSU RTL + random address-pattern differential. | Coalesced and serialised paths match the emulator; outstanding-request counters move as modelled. |
| G3.5 | L1 v2: 32–64 KiB, 128 B lines/32 B sectors, set-associative, MSHRs, hit-under-miss, L1I MSHRs (D5). **First increments:** 32 KiB 2-way L1D (four MSHRs, 64 B lines/two 32 B sectors) and 32 KiB 2-way L1I (four MSHRs, 64 B lines). | Cache RTL + TB + formal/random checks. | Hit/miss/evict/replay behaviours pass; no starvation under a miss burst. |
| G3.6 | Shared memory v2: 32 banks (4 B), swizzle, 64/128-bit per lane, broadcast/multicast, named barriers, conflict counters. | Smem RTL + bank-conflict TB. | A conflict-free matrix access is conflict-free by counter; barrier edge cases pass. |
| G3.7 | PMU/trace: issue, stall reason, occupancy, sectors, MSHR occupancy, bank conflicts. | Counter RTL + `aurora-prof` fields + docs. | Counters explain a measured cycle count on the microbenchmark suite. |
| G3.8 | Calibrated model: gem5 L1/L2 model of the new SM, calibration report and area/timing trial. | Model config + report (V3 L1). | The model tracks RTL direction on the fixed suite within the stated budget. |

**Slice status (verified):**

* **G3.1 partial.** `WarpScheduler` (`hw/src/main/scala/aurora/Scheduler.scala`)
  is a ready-mask picker; the default `RoundRobin` policy reproduces the pre-G3
  issue order, and `AuroraConfig.gto=true` selects an age-since-last-issue
  greedy-then-oldest policy (ties: lowest warp index). `WarpScoreboard` counts
  outstanding memory instructions per warp (two-bit saturating) and drives
  issue eligibility. With `backgroundMemory=true` (default) the LSU runs behind
  issue: another ready warp can issue while one warp waits, and only the owner
  warp is scoreboard-blocked. Since G3.4 two warps can be waiting on their own
  memory instruction at once (two LSU slots). Directed Chisel benches and a
  two-warp RTL kernel (`g3_warp_dual.s`, block 64) check the counters and the
  result. **Not done:** four sub-partition schedulers, 16-32 resident warps,
  per-warp out-of-order execution; the operand collector landed as the bounded
  opt-in G3.2/G3.1b increment below. `warpsPerCU=4` elaborates
  (scheduler and scoreboard unit benches run at 4 warps; a 1-CU x 4-warp
  `AuroraTop` elaboration was run, but the simulation regression stays at 2
  warps); the checked-in Verilator model remains 2 warps. Because translation
  now runs in the background memory FSM, the SoC Sv39 path was re-elaborated
  and `aurora_soc_sim --mmu` re-run (PASS).
* **G3.3 partial (mask stack / divergence).** `SIMTCore` now implements the
  frozen G1 mask-stack semantics: one stack per warp (depth 8) with
  `BSSY`, `BSYNC` and `PBREAK`; a divergent `BRA`/`BRA.P` appends the
  fall-through mask and PC to the innermost region's continuation list and
  continues with the taken mask; a path that reaches `BSYNC`, `EXIT`s its last
  lane or `PBREAK`s every lane walks the stack in a dedicated `sPath` state
  (resume a continuation LIFO, otherwise pop and reconverge at `BSYNC+8`).
  `EXIT`/`KILL` record an `exited` mask so a resumed path can never revive a
  lane. The dynamic contract matches the emulator: overflow/underflow, a
  `BSYNC` at the wrong PC, double arrival, a divergent branch or `PBREAK`
  without an open region, and an unbalanced region fault with code 1;
  `BAR.SYNC` on a split/waiting region faults with code 5. Continuations are
  bounded at 32 per region (the architectural bound: pairwise-disjoint lane
  sets; overflow is a code-1 fault, never a silent drop);
  the launch-done latch waits for every open region and for the path walk to
  finish. Evidence: `tests/run_g3_sim.py` runs `g3_divergence.s` (nested
  data-dependent if/else, a per-lane `PBREAK` loop and an inverted `@!P0 BRA`
  region), `g3_divergence_peel.s` (ten continuations in one region, deep LIFO)
  through the RTL and compares the whole output region, every lane value and
  the reconverged `%lanemask` with the emulator, and checks the negative
  `g3_divergence_fault.s` vector (code 1). The reference suite also covers
  inverted predicates, predicated `KILL`, unguarded `PBREAK` and the
  `JMP.IND` convergent-predicate fault (`tests/test_aisa_v2.py`). **G3.3b
  adds the v2 subgroup/warp ops:** `BALLOT.SYNC`, `MATCH.ANY` and all six
  `REDUX` selectors execute in RTL over the active/path mask, with the
  split-warp `BALLOT.SYNC` fault; `EXIT` records per-lane codes and
  `S2R %exitcode` returns 0 for a lane that is still running, matching the
  reference. Evidence: `tests/run_g3_subgroup_sim.py` compares the whole
  output window with the emulator for the full mask, a divergent path mask and
  a post-`KILL` 16-lane mask (`g3_subgroup.s`), checks 16 distinct exit codes
  (`g3_exitcode.s`), and runs an undefined-selector and a split-warp
  `BALLOT.SYNC` fault vector (both code 1). The LLVM compiler now lowers the
  bounded SPIR-V subgroup surface (vote/ballot/ballot-bit/shuffle/quad/
  reduction/scan and subgroup builtins) to these AISA primitives over the
  active/path mask; `subgroup_*.spv` kernels execute word-exact on RefBackend
  and the RTL `SimBackend` (see G2/G5 below). **Not done:** per-thread-PC
  independent scheduling (spec-only), unstructured/irreducible CFG (the G2.4
  front-end still rejects it), and clustered/partitioned/64-bit-extended
  subgroup forms (rejected loudly). `warpsPerCU=4` is unchanged.
* **G3.2/G3.1b partial (bounded opt-in banked RF + operand collector).**
  `AuroraConfig.rfBanks` (default 1; 2/4/8 opt-in) maps vector GPR index
  `addr % rfBanks` to banks with one 32-lane role per bank per cycle; uniform
  and R0 reads use the separate path. `operandCollectorEntries` (default 0;
  1/2/4 opt-in) prefetches a ready non-executing warp's instruction during
  another warp's execute cycle, captures its operand roles one-per-bank per
  cycle and replays same-bank roles on later cycles; ready entries issue
  directly to `sExec`, stale/mismatched entries are discarded by PC, and the
  prefetch candidate excludes the executing warp and scoreboard-blocked warps
  so PC/predicate/active/mask/register state is stable. With `rfBanks>1`,
  64-bit pair results (including iterative `WIDE64`) commit even/odd words in
  one cycle instead of `sAluHi`. Runtime `RF_CTL.bit0=0` restores the legacy
  fetch path; `RF_CFG`/`RF_CTL` and counters/evidence live at `0x20a0..0x20d4`
  (`RF_*`) and in perf JSON `register_file`. Evidence: standalone
  `RfCollectorUnit` Verilator bench (`tests/rf/run.sh`), full-RTL differential
  (`tests/run_rf_sim.py`) with exact emulator/default outputs, bank-conflict
  and collection counters, measured opt-in cycle improvement, and negative
  configuration rejection in `RfSpec`; default build remains 1 bank/0 entries
  with all default contracts unchanged. **Not done:** 64+ GPRs/thread, 256
  KiB/SM physical RF, full independent scalar/uniform scheduler/datapath
  (bounded scalar ALU + scalar export bus in the opt-in A3.2 branch slice
  below), 4 sub-partition schedulers, area/timing trial, per-warp OoO,
  collector with `useMmu`, and full physical multi-port banking; the G3 gate
  remains partial.
* **A3.2 bounded scalar/uniform datapath and scalar export bus — branch slice
  (opt-in).** `AuroraConfig.scalarExport` (default false; opt-in
  `AURORA_SCALAR_EXPORT=1` with separate `build/rtl-scalar`/
  `build/rtl-blocks-scalar`/`build/obj_dir_scalar` outputs; rejected with
  `useMmu`, `rfBanks>1` or `operandCollectorEntries>0`) adds a dedicated
  32-bit scalar lane `ScalarUniformUnit` executing eight bounded class-4
  uniform ALU opcodes (`UADD/USUB/UAND/UOR/UXOR/USHL/USHR/USAR`) once per
  warp from the existing 16-word uniform file (`UR0` hardwired zero) and
  `UEXP` exporting one uniform word plus 16-bit tag through a round-robin
  `ScalarExportBus` into a bounded 16-entry ordered ring. Host mode
  validation accepts only mode 0; unsupported modes/reserved fields reject
  loudly with sticky fault/count/last code/reject evidence; a full ring
  back-pressures the warp with exact stall counters; a disabled bus faults
  `UEXP` with code 8 (`EXPORT_FAULT`). Exact evidence lives in the disjoint
  `SCALAR_*` window `0x2480..0x24dc` (capability/geometry, CTL/status,
  accepted/popped/occupancy/stalls/rejects/faults/last, per-CU scalar
  insts/reads/exports/export-stalls/inst-rejects/last-info, ring head/tail,
  selected record meta/value, W1P pop/clear). The default profile elaborates
  no scalar/export state, faults the opcodes as illegal instructions and
  keeps all checked-in cycle contracts. Evidence: `tests/test_scalar_uniform.py`,
  Chisel `ScalarSpec`, `tests/test_host_regs.py` disjointness, full-RTL
  differential `tests/run_scalar_export_sim.py` (`scalar_export_sim_rtl`);
  see docs/06 §9. Limits: not a separate issue port/scheduler or 64-register
  uniform file, no compiler lowering, no per-lane fragment export bus.
* **G3.4 partial (multiple outstanding requests, first increment).**
  `SIMTCore` now elaborates `AuroraConfig.lsuSlots` (default 2) independent
  memory-instruction slots. Each slot owns one warp access from decode to
  retire: owner warp, opcode/width, captured per-lane address/store/compare
  words, and its own lane/word walk. Small in-order request queues in front of
  the L1D and shared-memory ports carry `{owner slot, owner warp, lane,
  request id}` metadata, so a response is routed to the owning slot and only
  that warp's scoreboard entry is released. The per-warp scoreboard therefore
  reports real concurrency: `max_pending` is the peak number of warps with a
  live memory instruction (2 on `g3_dual_mem`), and `pending_cycles` sums their
  occupancy. Atomics and MMU translation deliberately keep the old
  single-outstanding contract: an atomic is admitted only when every slot is
  empty, no new memory instruction is admitted while an atomic is live, and
  `useMmu=true` folds the LSU to one slot (the MMU port and its fault/retire
  path are unchanged). A `MEMBAR`/`FENCE` also owns the whole LSU. The L1D,
  shared-memory array, top `MemArbiter` and L2 remain single-outstanding, so
  the slots overlap the decode/lane-walk/queue gap between two warps rather
  than adding cache MSHRs. Evidence: `tests/run_g3_sim.py` adds
  `g3_dual_mem.s` (block 64, two warps x two global loads) and requires
  `max_pending >= 2`; A/B against an `AURORA_LSU_SLOTS=1` build gives 305
  kernel grid cycles / `max_pending` 2 / 348 pending warp-cycles / 148
  long-scoreboard stall cycles for two slots versus 445 grid cycles /
  `max_pending` 1 / 338 pending warp-cycles / 261 long-scoreboard cycles for
  one slot (same image, same block 64, byte-identical results). **Flow-through
  fix:** the first queue registered every request, adding one cycle per shared
  lane request; `shared_reduce` regressed 3,066 → 5,114 total cycles (PMU grid
  3,041 → 4,098, long-scoreboard 2,186 → 3,243 for 1,056 shared lane
  requests). The queues are now `flow=true`, so an empty queue forwards the
  slot request to the port in the same cycle while a non-empty queue still
  buffers the other slot; `shared_reduce` is back to 3,066 cycles on both
  builds without losing `max_pending=2`. **Still open:**
  sector masks, same-word store merge,
  1/2/8/16-byte lane accesses, per-sector MSHRs, true multiple outstanding
  requests through the L1D/L2, and per-warp multiple requests (the scoreboard
  still blocks a warp on its first access). **Fence fix:** the extra slot made
  the generic control epilogue advance the PC when a `MEMBAR` had to park for a
  busy LSU, silently skipping the fence. `MEMBAR` is now excluded from that
  epilogue; a parked fence keeps its PC and retries, and the G4.3 gate reports
  the same 3 handshakes / 532 wait cycles in the 1-slot and 2-slot builds.
* **G3.5 partial (L1D v2, first increment).** The per-CU `L1D` is now **32
  KiB, 2-way set-associative** (256 sets), with exact LRU, **two 32-byte
  sectors** per line and per-sector valid bits, **four MSHR fill entries**
  (same-line merge and hit-under-miss), and a request queue that accepts a new
  request while a fill is outstanding. The line stays **64 B** because the
  L1/L2 transfer ABI is one 512-bit line per fill/write; the task's 128 B option
  would require two external transactions per fill and a new L2-side contract,
  so it is deferred. Stores remain write-through/no-write-allocate; a
  write/atomic/flush poisons a matching in-flight fill so pre-write data is
  delivered to its original waiters but never installed. The external stream
  is still single-outstanding; `L1Resp` has no id, so a small reply queue
  returns out-of-order completions in request order. Counters (read misses,
  write hits, sector reads/hits/misses, evictions, MSHR alloc/merge/full,
  hit-under-miss) are in the aggregate `0x1560` window and `aurora-prof`.
  Evidence: `tests/l1/run.sh` (directed 2-way/sector/LRU/merge/MSHR-full/
  hit-under-miss/write-through/line-ABI/atomic/flush bench, 410 cycles);
  `tests/random_isa/run_random_isa.py --kind mem`; smoke/coalescer/L2
  integration pass with unchanged data and the same vecadd/SAXPY/reduce cycle
  counts. (**G3.5d sector-fill increment:** opt-in `sectorFill` adds bounded
  sector-granular fill MSHRs through L1D/L2 with request/response masks,
  partial installs/upgrades, same-line coalescing, hit-under-miss on valid
  sectors, per-sector poisoning/replay and sector-preserving partial
  write/atomic/flush/ECC/compression/scrub paths; external ABI stays 64 B and
  default 410-cycle behavior is unchanged; evidence in `tests/sector/`.)
  **Still open:** a 128 B line, write-back, true LSU-side multiple outstanding
  requests through the L1D (the LSU still holds one request until its response),
  tag/data banking and formal/coverage. The G3 gate therefore remains partial.

* **G3.5 partial (L1I v2, first increment).** The per-CU instruction cache is
  now **32 KiB, 2-way set-associative** (256 sets, exact per-set LRU) with
  **64-byte lines** and **four MSHR fill entries** (same-line merge and
  hit-under-miss). The line stays 64 B because the L1/L2 fill ABI is one
  512-bit transaction, exactly as for the L1D; a 128 B I-line would need two
  external line reads per fill and a new L2-side contract, so it is deferred.
  A small request queue accepts a new fetch while a fill is outstanding, and
  the external fill stream remains **single-outstanding** so the L2 ABI is
  unchanged. `ICacheResp` has no request id, so out-of-order completions are
  buffered and returned strictly in request order; PA indexing/tagging is
  preserved and the virtual PC is debug-only. A flush drops resident lines and
  poisons in-flight fills: pre-flush fetches still complete (a runtime MMU
  flush must not strand the core) but their lines are not installed, so the
  next fetch refills. New counters (fetches, hits, misses, line fills,
  evictions, MSHR alloc/merge/full, hit-under-miss, bytes and geometry) are in
  the aggregate `0x15b0` window and the existing per-CU
  `I_REQS/I_HITS/I_MEM_REQS/I_MEM_BYTES` words. Evidence: `tests/l1i/run.sh`
  (directed cold/warm, 2-way/LRU, merge, hit-under-miss, MSHR-full, flush
  poisoning and full 64 B line bench); `l1i_rtl` CTest; the fast
  `run_all_sim.sh` tier. On the integrated model the smoke/L2/coalescer data
  are byte-identical: vecadd 1,018, saxpy 6,138 and shared_reduce 3,066 cycles
  are unchanged, the other G3 directed kernels stay at 1,016 cycles, and
  `g3_dual_mem` improves 299 -> 297 grid cycles (the fill request issues in the
  processing cycle). The 16x150 random int and mem differentials pass with
  identical data and drop one cycle per cold line fill (int 10,641 -> 10,602;
  every mem seed 40 cycles faster, max 30,021 -> 29,981); fp seeds 0-13 match
  and the seed-14 `P3` mismatch is unchanged from master. **Still open:**
  128 B lines, L1I prefetch, a shared instruction cache/L0, and tag/data
  banking.  The read-only shared L1T texture cache across CU TMUs landed
  for A3: true per-SIMD32 datapaths, full scalar/uniform scheduler split
  (bounded scalar ALU + scalar export bus in the opt-in A3.2 branch slice),
  vector RF banking beyond the bounded collector, per-lane fragment export
  bus, shared L0/instruction cache (the read-only shared L1T texture cache
  increment landed opt-in in G6.6q, the four-slice requester front-end in
  G6.6s and the bounded shared read-only L0 texture line cache in G6.6q.3;
  the shared instruction-cache half remains open), more L2 slices with a pipelined
* **A3 shader-cluster first increment (parameterised cluster / wide model).**
  `AuroraConfig.clusterCUs` groups complete CUs into a shader cluster
  (architectural default 2 CUs; fast simulation 1 CU). The fast model stays
  1 CU × 2 warps with `lsuSlots=2`; the wide model
  (`AURORA_WIDE_SIM=1 scripts/build_sim.sh`) is 2 CUs in one 2-CU cluster ×
  4 wave32 streams with `lsuSlots=4` in separate `rtl-wide`/`rtl-blocks-wide`/
  `obj_dir_wide` outputs. The wide build's block ABI check elaborates two `CU`
  instances, and `tests/run_cluster_sim.py` compares the corpus (vecadd, saxpy,
  shared_reduce, G3 block 64/128 kernels, multi-workgroup grid, mixed two-grid
  script) word-for-word with the emulator on both models, checks aggregate =
  sum of both CU counter windows, workgroup distribution across both CUs and
  all four per-warp issue counters. Measured: `cluster_grid` grid 8 x block 32
  is 10,055 fast vs 5,052 wide grid cycles (1.99x); the mixed two-grid script
  is 836 vs 452 grid cycles (1.85x); wide `cluster_warps` grid 2 x block 128 is
  440 grid cycles with `warp_issued=[16,16,16,16]` and `max_pending=4` on both
  CUs; all 27 checked aggregate counters equal the sum of the two CU windows.
  Full evidence is in [docs/06](06-verification.md) §9. **Important limit:** each CU has one
  32-lane SIMD datapath and one issue slot per cycle; the four resident wave32
  streams are time-multiplexed, not four physical SIMD32 engines, and the
  cluster grouping does not add a shared LDS, export bus or cache. Still open
  opt-in in G6.6q. The four-slice texture requester front-end landed opt-in in
  G6.6s, and the bounded shared read-only L0 texture line cache over shared
  L1T landed opt-in in G6.6q.3 (instruction-cache sharing, physical
  four-TMU/SM replication and 128 B L1 texture lines remain open). The G3 gate
  therefore remains partial.
* **A3.2 bounded scalar/uniform datapath and scalar export bus — branch slice
  (opt-in).** See the G3 status bullet above: dedicated 32-bit scalar ALU for
  eight bounded uniform ops, a 16-record ordered scalar export ring, the
  disjoint `SCALAR_*` window `0x2480..0x24dc`, loud mode/disabled-bus
  rejection and exact counters, with default cycle contracts unchanged. Full
  scalar/uniform scheduler split, 64-register file and per-lane fragment export
  remain future A3/scale-out work.
  arbiter, MMU/TLB hierarchy, cache-policy hints, and wave64 compute-only execution
  (wave32 only today).

* **G3 64-bit integer ALU slice.** `ALU64` and `SIMTCore` implement the
  bounded class-7 64-bit integer ALU slice and the v1 64-bit ALU words in
  RTL: aligned even register pairs (low word first), uniform pair/scalar
  sources, pair alignment/range and reserved-field fault codes, predicate
  results and divergence-aware per-lane writes.  Pair writeback uses the
  existing single register write port over two cycles (`sExec` writes the low
  word, `sAluHi` writes the high word and advances PC), keeping the default
  32-bit/FP/memory kernel cycle contracts unchanged: vecadd 1,018, saxpy
  6,138, shared_reduce 3,066, g3_dual_mem 297 grid cycles.  Evidence:
  `tests/run_alu64_sim.py` (directed arithmetic/bitwise/shift/compare/select/
  widen/R0/uniform program and a divergent predicated program, word-exact
  against the emulator, plus illegal encodings faulting code 1 in both
  models), `tests/random_isa/run_random_isa.py --kind i64` (seeded random
  i64 corpus comparing every GPR/predicate word), and the `int64_alu`
  compiler kernels on RefBackend and the RTL `SimBackend`.  `ALU64` implements
  bounded fixed-64-cycle iterative multiply/divide/remainder (`sAluIter`,
  then the existing low/high pair writeback) plus min/max and class-7
  register/immediate forms; old 32-bit/FP/memory cycle contracts are
  unchanged.  **G2.8 scalar 64-bit global memory:** aligned non-atomic
  `LDG.U64`/`STG.U64`/`LD.U64`/`ST.U64` (two little-endian word transactions,
  aligned pairs, predication/divergence, code-1/2 fault checks, L1D 64-bit
  line coalescing and counters) are implemented in the emulator/RTL/LLVM
  compiler and `SimBackend`; G2.9 adds bounded 64-bit shared lowering
  (`LDS.64`/`STS.64`) and all-selector 64-bit global/shared atomics
  (`ATOM`/`RED`/`ATOMS` `.U64`/`.S64`) across assembler/emulator/RTL/compiler/
  backends; G2.10 adds bounded 128-bit global vector memory
  (`LDG`/`STG`/`LD`/`ST` `typ=7`, four little-endian word transactions in
  aligned even four-register GPR/UR windows, 16-byte alignment faults,
  predication/divergence, line coalescing, LLVM `<4 x i32>`/`<4 x float>`
  storage-buffer lowering on RefBackend/SimBackend), while shared/constant
  128-bit and 16-byte atomics fault/reject loudly.
  Deferred: 128-bit/saturating ALU results, class-7 compare/select immediates,
  R32..R63 in v1/v2-C, shared/constant 128-bit memory, scoped class-7 RTL
  forms, v2-L 64-bit classes, gem5 updates for the new ops.
* **G3.6 partial.** `SharedMem` is physically 32 interleaved 4-byte banks
  (`AuroraConfig.smemBanks`, address bits `[6:2]` select the bank) behind the
  unchanged scalar `SmemReq`/`SmemResp` contract. `SmemBankProbe` observes each
  shared-memory instruction's warp address pattern and counts lane-word
  accesses, bank cycles and conflict cycles; loads to one word are treated as
  a broadcast, stores are serialised. Counters are in the per-CU PMU window.
  A directed unit bench covers conflict-free, 2-way, 32-way, broadcast and
  64-bit patterns; `g3_smem_bank.s` checks data and exact counters on the RTL
  (6 warp accesses, 192 lane-word accesses, 70 bank cycles, 64 conflict
  cycles). **Not done:** a multi-lane-per-cycle banked port (the v1 LSU still
  issues one word per cycle, so the counter models the banked array rather than
  measuring saved stalls), swizzle, named barriers.
* **G3.7 partial.** New MMIO/`aurora-prof` metrics: scoreboard pending cycles,
  scheduler eligible warp-cycles/grants, and shared bank conflicts/accesses/
  cycles. The metrics are documented in [perf](perf.md); no calibrated model.
* **Still missing for the G3 exit gate:** G3.2 remainder (64+ GPRs, 256 KiB/SM
  physical banked RF, independent scalar/uniform datapath, wide operand reads
  beyond the bounded opt-in collector; see the partial bullet above), G3.3 remainder (v2 subgroup ops in
  RTL; per-thread PCs are explicitly deferred), G3.4 (multiple outstanding
  requests across warps is done; sector masks, same-word store merge,
  1/2/8/16-byte lanes, per-sector MSHRs and true L1D/L2 request concurrency
  remain; opt-in bounded sector-fill MSHRs landed in G3.5d), G3.5 remainder
  (128 B line/write-back, L1I prefetch, shared L1T, LSU-side multiple
  outstanding requests), G3.8 (calibrated gem5 model, area/timing trial), the
  four-scheduler SM shell and the unit benches for RF/L2. The G3 claim remains
  **partial**.

**Deliverables:** SM v2 RTL; block/subsystem TBs; PMU; calibration report;
area/timing trial. **Exit criteria:** (a) unit benches for scheduler/RF/
scoreboard/LSU/L1/smem; (b) vecadd/SAXPY/reduction/GEMM run on the new
pipeline; (c) the cycle model is calibrated; (d) occupancy/stall counters
explain measured cycles; (e) no regression in the gem5 gate or Vulkan compute
tests; (f) a synthesis or FPGA trial is recorded. **Risks:** area/timing of
4 schedulers + 256 KiB/SM RF and build memory for wide RTL (the earlier
64-bit/I-fetch RTL attempt was reverted after a firtool OOM, commit `b64cd42`);
mitigation: synthesis trial first, fall back to 2 schedulers/128 KiB with the
impact recorded, and keep elaboration bounded. **Explicitly deferred:**
per-thread PCs, per-warp out-of-order execution, dual-issue per scheduler.

### G4 — Memory/UMA, MMU/IOMMU and coherence

**Status:** partial. A per-CU Sv39 MMU/TLB/walker translates
global `LDG`/`STG` when `useMmu=true`; the 64/128-bit accesses are serialised
word transactions. The L2 integration slice is now real: `AuroraTop` merges
the CU L1, MMU page-walk, CP, MCU, rasterizer and ROP masters into one arbiter
and places the shared `L2` (`L2.scala`) between that stream and external
memory. G4.2 turned it into a 256 KiB, 64-byte-line, **4-way set-associative**
write-back cache with exact age-LRU, **four MSHR fill entries** (merging and
hit-under-miss), allocate-on-read, write-through on a store miss, a
dirty-writeback flush at host-visible boundaries, atomics forwarding, explicit
flush/invalidate for the out-of-band Verilator host, and cycle / MSHR /
eviction counters in the `0x1300` and `0x13b0` MMIO windows.
`AuroraConfig.useL2=false` builds the old bypass, `--l2 0`/`L2_CTL` toggles it
at run time, and `AURORA_L2_WAYS=1` builds the direct-mapped A/B model.
`AURORA_L2_SLICES=2|4` elaborates the hashed sliced wrapper; 1 stays the
monolithic cache. Still missing from G4: L1-side 128 B lines and
sector-granular external bandwidth, in-instruction cache-policy emission,
general/lossy/framebuffer compressed backing, a full multi-outstanding DRAM
controller, an I/O-coherent fabric, I-fetch translation, ASID/shootdown
completion, IOMMU and UMA boot; `MEMBAR` remains no-op. (8/16 slices, banked
slice ports and bounded FR-FCFS-like scheduler landed; opt-in G4.2f scrub/
global hints, G4.2g bounded controller, G4.2g.2 bounded 128 B L2 line/
compressed backing/per-request sideband and G4.2g.3 bounded CP COPY/FILL +
DMA request hint emission landed; shader/compiler in-instruction emission
and shader reuse of the L2 sideband remain open.)
The **first G4.3 increment** is now in place: a coherent host-write aperture
removes the "fresh 64-byte line + explicit L2 flush/invalidate" workaround for
command-ring and doorbell publication (see the G4.3 status below).
**Verification:** V1/V2 + formal + V3 L1. **Depends on:** G1, G3.

| # | Work package (ordered) | Deliverable | Done when |
|---|---|---|---|
| G4.1 | Address map: 48-bit VA/PA (four-level page tables), UMA memory map, QoS policy; update [host integration](09-host-integration.md) and [memory model](03-memory-model.md). | Spec + config. | Every consumer uses one documented map; no 39-bit truncation. |
| G4.2 | L2 and controller: 16+ hashed slices, 64 B lines, set-associative, MSHRs, write-back, ECC, zero/constant compression; FR-FCFS controller with refresh and QoS (D5). | L2/controller RTL + TB + formal on arbitration. | Traffic passes; ECC inject/correct; queue and bandwidth stats are reported. |
| G4.3 | Coherence: I/O-coherent L2 over the SoC fabric, non-coherent write-through L1, acquire/release at kernel boundaries, coherent page walks (D6). **Partial:** coherent host-write aperture + bounded CTA/GPU/SYS RTL fences + a passing two-warp RTL MP/SB fence runner; the fabric protocol, weak visibility and a full RTL litmus runner over all six shapes remain. | Protocol RTL + litmus runner on gem5 and RTL. | Litmus tests observe only allowed outcomes on both models. |
| G4.4 | MMU v2: shared GPU MMU, per-process page tables, PASID/ASID, I-fetch translation, two-stage translation, hardware A/D, TLB shootdown, bounded invalidation protocol. | MMU RTL + TB + formal on the walker/TLB. **Partial:** per-CU I-fetch translation + faults (32-bit code VA), per-context CP-VM (A1a), opt-in shared CP+CU+graphics hierarchy (A1d/A4a/A1e), graphics rasterizer/ROP/assembler translation, bounded graphics-path two-stage Sv39 (`TwoStageMmu`/`TS_MMU_*`), opt-in nested stage-1 PTE GPA->HPA fetches (G4.4.3) and bounded remote/device-TLB invalidation protocol (`TlbInvalidation`/`DTLB_*`, VA-range shared TLB match, timeout/retry/stale-epoch/IRQ, device-IOMMU ack) landed; full nested two-stage across engines, fetch uTLB, PCIe-class page-request transport, per-device shootdown outside SharedMmu and hardware A/D remain. | Multi-process isolation, I-fetch faults and shootdown tests pass. |
| G4.5 | RISC-V IOMMU on the SoC aperture; device contexts, PASID, optional page-request interface. | IOMMU integration + fault-injection tests. **Partial:** MCU aperture device IOMMU (with flush acknowledge to the invalidation protocol) plus CP-VM and graphics per-context/shared translation; DMA/scanout and unifying the MCU IOMMU remain. | One context cannot DMA another's memory; faults are precise and contained. |
| G4.6 | UMA boot on general-purpose system memory; CPU/GPU shared buffers and coherent handoff at submission boundaries. | SoC + firmware changes + boot test. | CPU+GPU share buffers without copy; the memory map is documented. |
| G4.7 | Error handling: ECC correctable/uncorrectable injection, MSHR replay, fault reporting. | Fault-injection tests. | Correctable errors are logged; uncorrectable errors contain the context. |

**G4.2 status (this revision).** The L2 is integrated, not bypassed: every
device master reaches it through one arbiter (`AuroraTop`), so it is the GPU
point of coherence for the blocks behind it. The implemented policy is
**4-way set-associative** (`l2Ways` 1/2/4, default 4; 1024 sets at 4-way) with
exact age-LRU, write-back with allocate-on-read and write-through on a store
miss; a dirty victim is written back on eviction, before a dirty-line atomic
and on `flush`. Four MSHR entries track line fills: a second miss to the same
line merges, and a hit while a fill is outstanding is serviced without waiting
for it. The top-level device stream still presents one request at a time (the
masters and `MemArbiter` are single-outstanding); the L2 accepts up to six
requests internally, which the unit testbench drives with a pipelined stream.
Grid, rasterizer, ROP and CP-fence boundaries hold the visible completion until
the flush drains, so the host observes the result through the backing store.
Atomics are forwarded as uncached RMWs and a matching dirty line is cleaned
first; MMU page-walk reads allocate in the same L2. The G3.5 v2 32 KiB 2-way
L1D now sits in front of this L2; because it holds a full 32 KiB working set,
the `l2_bench` integration microbenchmark was widened to 768 lines (48 KiB) so
the warm pass still exercises the L2 hit path through a 2-way L1.

Evidence: the extended `tests/run_l2_sim.py` (vecadd/SAXPY/shared_reduce/
atomic_sum/word-store merge/coalescer/`l2_bench`/`l2_assoc`/`l2_zero`, 9
kernels, L2 on/off byte-identical plus emulator golden, geometry, sector,
compression and ECC-clean checks; `l2_bench` 768 warm hits / 772 fills (48 KiB working set),
`l2_assoc` 124 hits / 9 misses / 0 evictions at set 500); `tests/l2/` (standalone 16 KiB 4-way L2:
sector-granular dirty writeback, SECDED correct/uncorrectable injection, plus
the G4.2 associativity/MSHR/hit-under-miss/writeback/invalidate/coherence/
atomic checks); the atomics test (1344 words, 72 forwarded RMWs), the
coalescer A/B (7/7 kernels), the MCU firmware test (48 stages), and the
`l2:`/`L2_*` counters (sets/ways/evictions/MSHR alloc/merge/full/
hit-under-miss/sectors/ECC). A bounded triangle run completed the VS kernel
and the hardware rasterizer (5832 fragments) through the G4.2 L2; the
full ROP pass was not re-measured under G4.2 because the `-O0` Verilator model
exceeded the practical runtime budget, so the previous slice's full-triangle
result is **not** re-claimed here. The ROP/MCU/CP RTL is unchanged; their
line-read/line-write/atomic paths are covered by the L2 integration tests.

**G4.2b status (first ECC/sector increment).** Lines are now split into two
32-byte sectors with independent valid and dirty bits in the external
`L2StateArray` macro. By default a fill still installs a full 64-byte line;
G3.5d adds opt-in bounded sector-fill MSHRs (`AURORA_SECTOR_FILL=1`) with
partial mask-bounded installs/upgrades and sector-preserving
write/atomic/ECC/compression/scrub paths behind the 64-byte external ABI.
A store marks only the sectors its byte strobes
touch, and dirty writeback sends a byte strobe selecting the dirty sectors, so
a partially dirty line does not rewrite its clean half. Each 32-bit word is
protected by SECDED (39,32: 32 data, 6 Hamming, 1 overall). Decode corrects
single-bit errors, logs them in `L2_ECC_CORRECTED`, and returns corrected
data. A double-bit error increments `L2_ECC_UNCORRECTED`, drops the line so
corrupt data is never written back, sets the sticky `L2_ECC_FAULT`/`L2_STATUS`
bit 5, and fails the request closed with zero data. `L2_ECC_CTL`/`L2_ECC_ADDR`
at `0x13f8`/`0x13fc` inject a bit flip into the next read of a chosen line
(single or double) so both paths are testable from the host.
`tests/l2/` covers sector partial writes (32-byte, not 64-byte, external
write), corrected injection, uncorrectable containment/refill, and the sticky
fault clear; `tests/run_l2_sim.py` adds a sector-geometry and ECC-clean check
to every existing kernel. Still open after this increment: ECC scrub on read, hashed slices/banks, and
the FR-FCFS memory controller (zero/constant compression landed in the next
increment; G3.5d later adds opt-in sector-fill/merge MSHRs). The ECC counters are no longer
stubs; `L2_BANKS` remains 0.

**G4.2b status (second increment: zero/constant compression).** Every 32-byte
sector now carries a 2-bit compression tag in the `L2StateArray` macro (raw,
all-zero, or all-one-repeated-word) and a constant sector keeps one 32-bit
value in a small `compVal` memory read in parallel with the line. A compressed
sector stores no SECDED codewords: a fill elides its eight data-array words, a
read reconstructs it from the tag/value and skips ECC decode (so stale words
cannot raise phantom errors), and a store to it decompresses first and then
re-classifies the merged bytes. A store that writes the same zero/constant
back keeps the sector compressed and elides the array write. When every sector
of a line is compressed the hit path suppresses the data-array read entirely.
Flush, dirty eviction, the pre-atomic clean writeback and the host-coherence
writeback all use the reconstructed line, so dirty compressed sectors expand
to their full 32 bytes; atomics keep the uncached RMW fallback and a clean
compressed line needs no clean (its backing-store copy already matches).
Because the backing store is uncompressed this saves **data-array** reads and
writes (SRAM traffic/energy), not external bytes; a compressed backing store,
framebuffer/DCC metadata and lossy formats are **deferred**.
Counters `L2_COMP_SECTORS`/`_LINES`/`_DECOMPRESSIONS`/`_AVOIDED_WRITES`/
`_AVOIDED_READS` sit at `0x1440..0x1450` after the GPU-fence window and are
printed in the `l2:` summary.
`tests/l2/` adds zero/constant reconstruction, partial-write decompression,
same-value store elision, writeback expansion, ECC-on-compressed-line and
compressed-dirty-atomic cases (105 checks, 1047 cycles, `comp_sect=10
comp_line=5 decomp=2 comp_avoid_w=16 comp_avoid_r=13`).
`tests/run_l2_sim.py` adds `tests/programs/l2_zero.s` (an all-zero and an
all-constant line read, re-stored and re-read) to the on/off differential, so
the L2-on and L2-off dumps stay byte-identical while the counters prove the
sector tags were used.
Still open: hashed slices/banks, ECC scrub on read, the FR-FCFS controller
with QoS, and any framebuffer/DCC or lossy compression (G3.5d adds opt-in
bounded sector-fill MSHRs).
`L2_BANKS` remains 0.

**G4.2c status (first hashed-slice increment).** `AuroraConfig.l2Slices`
(default 1) now selects **1, 2, 4, 8 or 16 independent hashed slices**. Slice `s` owns
the lines whose low line-index bits (just above the 64-byte offset) equal `s`;
the per-slice set index uses the next bits and the tag carries every remaining
high bit. The total line count and `l2Bytes` capacity are unchanged
(1024 global sets at 4-way = 512 per slice with 2 slices), each slice owns its
own tag array, data SRAM, MSHR table, compression values and SECDED state, and
a slice reconstructs the full external address from its tag, set and fixed
slice id. The new `L2Sliced` wrapper (`hw/src/main/scala/aurora/L2Sliced.scala`)
keeps the external `L2IO` ABI: it dispatches requests by the slice bits,
arbitrates the slices' fills/writebacks/stores/atomics onto the one
single-outstanding external port, routes responses back, broadcasts
flush/invalidate and acknowledges only after every slice has drained, and
delivers a host-coherent write or ECC injection only to the owning slice.
Lines are disjoint, so per-line coherence in one slice is sufficient. Scalar
`L2_*` counters remain cache-wide sums; `L2_SLICES` (`0x1458`) reports the
configured count and `L2_SLICE_BASE` (`0x1460`, stride `0x20`) exposes
requests/hits/misses/fills/evictions per slice. The `l2:` summary prints the
same vectors.
`tests/l2/` runs unchanged against both geometries (1 slice: 114 checks,
1064 cycles; 2 slices: 122 checks, 854 cycles with concurrent per-slice flush
scans; the opt-in 4-slice build passes the same 122 checks in 728 cycles) and
adds
same-local-set/different-slice alias, per-slice counter-sum and dispatch
checks. `tests/run_l2_sim.py --slices 1|2` passes the 9-kernel on/off
differential with byte-identical dumps for both builds; `l2_bench` spreads
its sequential requests near-evenly across the two slices and `l2_assoc` still holds all four
aliasing lines with no evictions. The external-memory request counts are
identical, and the measured kernel `cycles=` field is identical except when
the host's 1024-cycle STATUS poll boundary moves (`l2_zero`, `saxpy`); the RTL
`flush_cycles` counter is 781 vs 784, so the slices do not change external
work. Still deferred: 128 B lines, sector-granular external bandwidth, ECC
scrub-on-read, cache-policy hints, a full DRAM controller with refresh, and
fabric-level coherence (opt-in bounded sector-fill MSHRs landed in G3.5d). `L2_BANKS` reports 0 on single-port builds and 2 on the opt-in
banked build.

**G4.2c/A3b scale-out increment (8/16 slices, banked storage, QoS scheduler).**
`AuroraConfig.l2Slices` accepts any power of two in 1..16; `L2Sliced`
elaborates 8/16 independent `L2Slice` cores and uses a 16-entry wrapper
external-id table (slice + core tag per entry, total in-flight cap
`min(16, slices x depth)`) so out-of-order responses route correctly with
16 slices. `L2_SLICES` reads 1/2/4/8/16 and `L2_PIPE_CFG[12:8]` carries the
5-bit slice count. The extended `0x1b00..0x1cff` window exposes all 16
per-slice counter slots (the legacy `0x1460` window stays the slices-0..3
alias). Opt-in `AURORA_L2_BANKED=1` splits each slice's state/data/compression
arrays into even/odd set banks (`L2_BANKS=2`), allowing fill completion on one
bank to overlap an opposite-bank slot tag/data action with same-bank
interlock and `L2_BANK_PARALLEL_CYCLES`/`L2_BANK_CONFLICT_CYCLES` evidence.
Opt-in `AURORA_L2_QOS=1` (or host `L2_QOS_CTL.bit0`) schedules the multi-slice
external port with a bounded FR-FCFS-like policy (1 KiB row hit > atomic/read/
write class > wait age > round-robin), preserving per-slice same-line/atomic
interlocks and flush/fence drains; counters occupy `0x1d00..0x1d27`. The
serial default 1-slice build elaborates one bank and no wrapper and keeps all
checked-in cycle contracts (vecadd 1,018, saxpy 6,138, shared_reduce 3,066,
g3_dual_mem 297, l2_bench 2,044 grid cycles at latency 16, unit 1,064 cycles).
Evidence and exact measured numbers (1/2/4/8/16 unit matrix, randomized
reference-model mix, banked overlap, row-locality A/B 50 vs 22 cycles at
8 slices with 1 KiB row penalty 16, 16-slice pipelined full-model on/off and
`l2_pipe_bench`, build costs) are in docs/06 §9 and docs/20 §4.3. **G4.2f increment (ECC scrub-on-read + bounded cache-policy hints).**
A corrected read hit now repairs the stored SECDED raw-sector codewords and
queues a bounded full-line scrub writeback (`kScrub`) through the same FIFO
external queue, clearing dirty state only because the full corrected merged
line is committed; ordering with later writes/evictions/atomics/flush and
host coherence is preserved, double-bit errors still drop the line with no
scrub, and injected scrub faults latch sticky `L2_SCRUB_STATUS.bit2` /
`L2_SCRUB_FAULTS` while keeping the repaired array copy. `L2_POLICY_CTL`
selects default (`0`), streaming/evict-first (`1`) or no-allocate/write-through
(`2`) globally; unsupported `3`/reserved writes are rejected loudly with
sticky fault/count/last-word evidence. Evidence: `tests/l2/run.sh --policy
--scrub --scrub-random` (default baseline 1,064 cycles unchanged; extended
directed + 24-round randomized injections across words/sectors; policy A/B
shows default line-0 reread hit vs evict-first miss and two no-allocate bypass
fills with zero MSHR allocation; scrub schedules/completes/faults and full
64-byte dirty-line writeback; fault-injected scrub; flush/atomic/eviction
coherence) plus MMIO validation script `tests/run_l2_policy_sim.py`; docs/06
§9 has exact evidence/counts. **G4.2g increment (opt-in bounded external memory
controller).** `AuroraConfig.memCtl` (`AURORA_MEMCTL=1`, default false) inserts
`MemController.scala` between the L2 external port (or pre-L2 bypass stream)
and `io.mem`: a bounded 4-entry request table, 4 banks with per-bank 1 KiB open
rows (4 x 64 B lines per bank row), deterministic 2-cycle row-hit / 6-cycle
row-miss service, 64-cycle refresh interval / 4-cycle busy with bounded
deferral behind at most one active transfer, priority class atomic > read >
write, open-row preference, 8-cycle aging promotion with oldest-first ordering
and strict same-line arrival order, preserving request id, sectorMask and
atomic sidebands. The host window `MEMCTL_*` (`0x19b0..0x19ff`, 20 registers)
exposes capability, validated control, status, fault/last-reject evidence and
row-hit/miss, bank-conflict, refresh/deferral, aging, class-grant, queue-cycle,
peak-queue, active/refresh-active and last-address counters. `MEMCTL_CTL`
accepts only line mode 0 (64 B); line mode 1 (unsupported 128 B), modes 2/3
and reserved bits reject loudly with sticky fault/count/last while keeping the
previous controls. The default build stays bypassed and cycle-identical;
128 B lines/write-back, per-request/in-instruction policy sideband, a
multi-outstanding bank-parallel/DRAM-protocol controller and compressed
backing/MESI remain open. Remaining
G4.2 gaps: single-slice builds stay FIFO at the external port, the L2 wrapper
scheduler has no refresh/DRAM-bank timing (the bounded opt-in G4.2g
`MemController` on the external port adds that timing), 128 B
lines/write-back sectors, per-request/in-instruction policy sideband,
compressed backing store/MESI, and fabric-level coherence; G3.5d lands opt-in
bounded sector-fill MSHRs behind the 64 B external ABI and G4.2g adds the
bounded opt-in controller profile (standalone 70-check directed+random bench,
opt-in full-RTL differential; docs/06 §9).

**G4.2g.2 increment (opt-in 128 B L2 lines, compressed backing, per-request
policy sideband).** `AuroraConfig.l2LineBytes` (default 64;
`AURORA_L2_LINE=128`) doubles the L2 line to four 32 B sectors over two 64 B
external beats while keeping the 512-bit device/backing ABI; fills issue two
ordered backing reads, half-hit/write merge into one tag, dirty half/full
writebacks emit one/two beats, and ECC/scrub/compression/atomic/coherence keep
their semantics (`L2_ECC_CTL` bit index widens to `[12:3]`). It is supported
only in single-slice serial mode and is rejected loudly at elaboration with
slices/pipe/banked/QoS/sector-fill/memCtl. `AuroraConfig.l2CompBacking`
(`AURORA_L2_COMP_BACKING=1`) adds the top-integrated 8-entry
`CompressedBacking` sidecar that absorbs full-line zero/constant writes and
serves read hits from metadata, expands on partial divergence/atomic/eviction/
drain/disable/host coherence, and drains every entry before flush completion
is released; unsupported combinations are build-time rejects.
`AuroraConfig.l2PolicySideband` (`AURORA_L2_SIDEBAND=1`) adds
`AuroraMemReq.cachePolicy[2:0]` (0 inherit, 1 default, 2 evict-first,
3 no-allocate; 4..7 reserved/sticky fault/reject counters, all existing
masters drive 0 and no shader instruction emits it yet). The disjoint
`L2X_*` window (`0x2420..0x247f`, 24 registers) provides capability, validated
control with loud mismatched-line-mode/reserved rejection, line/geometry
readback, sideband counters and compressed-backing occupancy/absorbed-write/
read-elision/expansion/drain/backing counters. Evidence: standalone 128 B
bench `tests/l2/run_128.sh` (66 checks), compressed-backing bench
`tests/l2comp/run.sh` (51 checks), host-MMIO + integrated opt-in kernel
differential `tests/run_l2_line128_sim.py`, and Python model
`tests/test_l2_line128.py`; exact numbers are in docs/06 §9. Default 64 B
behavior and every checked-in cycle contract are unchanged. Remaining limits:
serial single-slice only, 8-entry 64 B compressed line table, per-request
sideband is an L2-boundary contract (no instruction encoding), and the
external beat ABI/controller remain 64 B.

**G4.2g.3 increment (opt-in bounded request cache-policy hint emission).**
On an `l2PolicySideband` build, the CP COPY/FILL line adapter and the
asynchronous DMA COPY/FILL data-line engine now emit configured
`AuroraMemReq.cachePolicy` hints (per-direction source/read and
destination/write 3-bit fields; 0 inherit, 1 default, 2 evict-first,
3 no-allocate; reserved 4..7 passed through and loud-rejected at the L2 with
sticky fault/counters and global fallback). `CopyLineReq.policy` carries the
hint only for COPY/FILL data lines: CP ring/descriptor/packet/TIMESTAMP and
CP-VM page-walk traffic plus DMA descriptor/list/CQ traffic stay 0. The
disjoint 9-register `MEMHINT_*` window (`0x28a0..0x28c3`, inside the assigned
`0x28a0..0x28ff` reservation) provides capability, per-master/per-direction
enable+policy controls, sticky host-control fault/count/last for reserved
control bits, W1P clear bits, and exact emitted-request counters; default
builds read zero and ignore writes. `tests/run_policy_hint_sim.py` validates
the default/opt-in MMIO matrix and integrated CP COPY/FILL + async DMA
COPY/FILL traffic with byte-exact outputs, exact emission/L2X counters,
effective-policy evidence and reserved 4..7 fault/fallback; details in
docs/06 §9. Honest limits: master-request emission only, no shader ISA or
compiler lowering of cache hints yet, no per-command descriptor hint field,
and no silicon bandwidth claim.

**A3b status (pipelined multi-slice L2/fabric, opt-in).** `AuroraConfig.l2Pipe`
(default false; `AURORA_L2_PIPE=1`, `AURORA_L2_PIPE_DEPTH=2|4`) adds bounded
multiple-outstanding requests end to end without changing the serial default:
the SIMT LSU keeps multiple global line requests in flight, L1D/L1I and both
memory arbiters have pending tables with id preservation, each L2 slice has a
depth-2/4 external transaction table with same-line/atomic interlocks and an
id-routed out-of-order response path, and `L2Sliced` round-robins/taggle-routes
pipelined requests across hashed slices. Same-line ordering (except concurrent
reads that merge in the MSHR), atomics, flush/invalidate, host coherence and
fences drain/observe all in-flight transactions. The existing free MMIO tail
gains `L2_PIPE_*` (`0x16c0..0x16dc`) plus per-slice busy/peak/resp words at
`0x1460+i*0x20 + 0x14/0x18/0x1c`; `tests/l2/` (serial default and
`AURORA_L2_PIPE=1` builds) and `tests/run_l2_pipe_sim.py` validate ordering,
out-of-order response ids, byte-exact data and the measurements recorded in
docs/06 §9. Still open: L1 128 B lines, shader/compiler in-instruction policy sideband
(the L2-boundary per-request sideband landed opt-in in G4.2g.2 and bounded CP
COPY/FILL + async DMA request emission landed in G4.2g.3), a
multi-outstanding/DRAM-protocol controller (the bounded opt-in G4.2g
open-row/refresh/aging controller landed; the wrapper bounded FR-FCFS-like
scheduler landed in the scale-out increment), fabric-level coherence and
unbounded/arbitrary transaction issue (the A3b port is a bounded per-slice
table with a 16-id wrapper cap, and a lone fast CU is limited by its two
resident warps).

**G4.3 status (first increment: coherent host-write aperture).** The GPU now
has an explicit host-coherent store path (`HostCohPort` on `AuroraTop`,
`L2.io.coh`). An out-of-band host writer announces a store; the L2 stops
accepting device requests, drains to idle, writes back a dirty copy of the
matching line, invalidates it, and asserts `done`; the host commits the store
while the aperture is still open, then releases it. The next device fetch
misses and observes the host data. `AuroraSoC` wires this to every RV32I store
into shared SRAM (the CPU request is held until the L2 is done and the SRAM
write has completed), so `sw/soc` can append commands to an already-fetched
command-ring line and publish them with `CP_CTX_TAIL` without any manual
flush. `sim/main.cpp` uses the same aperture for its out-of-band device
memory writes; `--host-coh 0` keeps the old flush/invalidate path as a
diagnostic fallback.

One ordering rule is part of the contract and is easy to get wrong: a host
store must be issued only after **its own** coherence operation reports
`done`. Reusing the previous operation's completion lets a store slip through
while its window is pending; the aperture then never releases and the device
stream stalls. `AuroraSoC` enforces this per store (`cohPend` and
`cohDoneSeen` for the same request) and the L2 clears any stale `done` level
on the request edge. `AuroraSoC` exposes `dbgCohPend`/`dbgCohDoneSeen`/
`dbgCohStoreIssued`/`dbgCohDone`/`dbgCohState` so the testbench can see it.

Evidence (serial, `JOBS=2`, Verilator `-O0`): `tests/l2/` passes 44 checks,
including clean-line invalidate/refetch with host data and dirty writeback
before the host store, in addition to the G4.2 checks. On the SoC,
`soc_ring_multi` passes in `20075` cycles with `coh w=100 hit=2 inv=2
wait=432 pub0=3 pub1=3`: it repairs a faulted context by rewriting the ring
line the CP already fetched and appends `0x60`/`0x70` NOP+FENCE to an
already-cached context-0 line, and the CP observes both with **no** explicit
flush or invalidate; it re-checks `L2_COH_*`/`CP_CTX_PUBLISHED` evidence and
still exercises the explicit flush/invalidate registers once as a
fallback/diagnostic. `vecadd` (10697 cycles), `--ring` (11999), `--mmu`
(90199) and `--ring --triangle32` (104722, `TRIANGLE OK (ring)`, 392
fragments/pixels) pass unchanged. The standalone sim's MCU test passes all 48
stages both on the aperture (`50992` cycles) and on the legacy
flush/invalidate fallback (`--host-coh 0`, `76383` cycles), and
`tests/run_l2_sim.py` passes its 8-kernel L2 on/off differential.

Deliberately **not** claimed: this is invalidate-on-host-write, not a MESI
protocol. Device-device coherence still relies on one single-outstanding L2
being the only GPU point of coherence; there are no hashed slices or peer
devices. The SoC CPU has no data cache, so no CPU-cache coherence is needed or
implemented. The GPU L1D/L1I stay non-coherent/write-through; there is no
coherent page walk, IOMMU/ATS or UMA boot; the first-increment scope had no
weak-model acquire/release and `MEMBAR` was still a no-op (the second increment
below replaces that). Host *reads* are not announced; they rely on the
kernel/raster/ROP/CP-fence boundary flush.

**G4.3 status (second increment: real scoped RTL fences).** `MEMBAR`/`FENCE`
is now a bounded ordering operation in the CU and top. The class-3 op-6 word
decodes `imm18[2:0]` scope, `imm18[4:3]` order and the reserved upper field;
scope 3, a non-zero reserved `imm18` field, or non-zero `typ`/`sat`/`abs`/`neg`
bits fault with `ILLEGAL_INSTRUCTION` (code 1). All legal orders are
conservatively treated as `ACQ_REL`. A `CTA` fence parks the issuing warp in
`sFence` until the single-outstanding LSU/TEX path and its scoreboard entry
drain, which also orders shared-memory operations at the `SharedMem` port. A
`GPU`/`SYS` fence then asserts `gpuFenceReq`; the top joins the existing
single-outstanding L2 flush sequencer (stop accepting, drain slots/MSHRs/
external writes, write back dirty lines), pulses `gpuFenceAck`, and broadcasts
an L1D invalidate with a fill epoch so a pre-fence fill cannot revalidate a
stale line. `SYS` is identical to `GPU` in this single-device domain. The
design stays honest about its limits: one write-back L2 with no per-line
sharing state, non-coherent L1Ds (invalidated, not kept coherent), a
single-outstanding CU/arbiter stream, and no store-buffer/scope-window weak
model. Class-7 scoped `LDG`/`STG`/`ATOM`/`RED`/`ATOMS` words still fault in the
RTL, so the RTL litmus uses v1 accesses plus `MEMBAR`.

Evidence: `python3 tests/run_fence_sim.py` runs two-warp MP and SB programs
with GPU fences, a directed producer/consumer store + `ATOM.ADD` + fence
program (and its CTA twin), legal raw order/scope words, and illegal
scope/reserved-field words. It checks the `tests/litmus/corpus.py` permitted/
forbidden outcome sets, exact visibility of the writer's data and atomic, the
top-level `smsp__membar_gpu_ops`/`smsp__membar_gpu_wait_cycles` counters, and
the reference fault code. **PASS**: MP `(0,1)` and SB `(1,1)` are permitted,
MP/SB run 2,040 cycles, the directed program runs 3,064 cycles with
`smsp__membar_gpu_ops=3`, wait 532 cycles and L2 flush 532, and the legal/
illegal raw words match. The earlier SB `(256,256)` failure was a PC-handoff
bug: the fence advanced the PC at the end of the wait, so the fetch pipeline
re-fetched the MEMBAR and skipped the first post-fence instructions. The fix
makes the fence own the memory FSM (`memIsFence`) and advances the PC when the
fence starts, using the proven memory retire path. All legal scopes still take
the conservative GPU handshake. The 54-variant emulator corpus
(`tests/litmus/`) remains the model-side gate; a full RTL runner over all six
shapes is still missing.

Deliberately **not** claimed by this fence increment: weak visibility,
store-buffer/TSO outcomes, per-scope visibility windows, acquire/release
without a whole-L2 flush, class-7 RTL decode, 8/16-bit and 16-byte atomics,
and a multi-CU/multi-slice coherence protocol. The L1D invalidate is a whole-CU
broadcast, not a per-line acquire; a GPU fence is O(L2) in the worst case.

**G4.4 status (first increment: ASIDs, privilege, A/D policy, shootdown).**
The per-CU Sv39 MMU now has the context-isolation half of MMU v2:

- A 9-bit ASID from `satp[59:44]` tags both the 32-entry fully associative TLB
  and the 8-entry page-walk cache. A leaf's `G` bit (or `G` on any non-leaf
  ancestor) makes the entry global: it matches every ASID and survives
  flush-by-ASID. `MMU_FLUSH_ASID` (0x01fc) implements SFENCE.VMA-with-ASID;
  `MMU_FLUSH` still clears everything. A flush epoch stops a walk accepted
  before the flush from refilling either array with a stale translation.
- `MmuReq.user` plus `MMU_PRIV` (0x01dc: U/S, SUM, MXR) enforce the PTE `U`
  bit. U-mode may only use U pages; S-mode may only execute S pages and needs
  SUM for U-page loads/stores (SUM never permits execution); MXR permits a
  load from an execute-only page. A privilege mismatch returns detailed code
  8; the CU still maps any non-zero code to ISA page fault 3.
- The A/D policy is explicit **fault-and-software-manage**: the walker never
  writes a PTE, `A=0` (any access) or `D=0` (write) faults with code 7, and
  software sets the bit, shoots the ASID down and retries. `MMU.scala` and
  `tests/test_mmu_model.py` implement exactly the same rule.
- The `satp` MMIO ABI exposes the ASID through `SATP_HI[27:12]`
  (`satp[59:44]`); the MMU window gains `MMU_PRIV` (0x01dc) and
  `MMU_FLUSH_ASID` (0x01fc).

Evidence: the standalone differential passes 331/331 requests, including
directed ASID separation with no flush, ASID reuse, flush-by-ASID, global
TLB/PWC entries, PWC flush-by-ASID, U/S+SUM+MXR faults, A/D faults and 10
directed instruction-fetch (`exec`) requests; the model unit tests and SoC
page-table-layout tests pass; the SoC `--mmu` firmware adds a real two-ASID
context switch (no flush, then flush-by-ASID), a U-mode/S-mode+SUM stage on
page tables in SRAM, and the G4.4b remapped-code/fetch-fault matrix:
`MMU CTX OK`, `IFETCH OK`, `IFETCH FAULT OK`, `soc_tb: PASS` (see
[mmu-integration](mmu-integration.md) §4).

**G4.4b fetch slice (partial).** Instruction fetch now translates through the
same per-CU Sv39 MMU when `MMU_ENABLE=1`. `pc` stays virtual (branch targets,
`pc+8`, `pcHist`, debug); the L1I indexes/tags/fills by the translated PA, so
a VA remap cannot alias a stale line. LSU and fetch share one MMU port through
a single-outstanding round-robin `MmuPortArbiter`; fetch never gets
unconditional priority. A fetch fault reports ISA code 3 and sets
`MMU_FAULT` bit 17 (`exec`, bit 16 remains write), and the L1I has a
flush/fill-epoch path wired to host MMU flush/shootdown and launch. The SoC
firmware launches the same kernel through an identity code VA and a remapped
code VA (`0x4000_3000 -> PA 0x0004_0000`), then checks the exact fault words
`0x0302_0301` (X=0), `0x0302_0701` (A=0), `0x0302_0201` (invalid) and
`0x0302_0801` (S-mode fetch of U code).

Deliberately **not** claimed: the fetch VA is 32 bits; there is no fetch
uTLB, shared GPU MMU/PASID, full two-stage translation or remote/device TLB
shootdown; code pages are not hardware-coherent (a rewrite needs the
flush/launch path). Each CU still keeps its own TLB/PWC. A bounded two-stage
slice (`TwoStageMmu`, graphics data path only, §9 of `mmu-integration.md`)
landed later; ATS/PRI, remote TLB invalidation, IOMMU/ATS on every engine
(G4.5), UMA boot (G4.6) and the I/O-coherent fabric (G4.3 remainder) remain. This
slice changes GPU-MMU RTL and the MMIO/satp ABI, not AISA instructions or
golden vectors; gem5 and the AISA emulator have no GPU page-table or
instruction-fetch-translation model, so the gem5 arch gate does not apply and
no gem5 evidence is claimed.

**G4.4c contention slice.** The shared LSU/fetch MMU port is now exercised
under real two-warp contention:

- The `SOC_MMU` firmware gains `MMU 2WARP OK`: a `R_BLOCK=64` launch (two
  32-lane warps) of a 64-element vecadd through the remapped fetch VA
  `0x4000_3000`, with A/C translated by new leaves `l0[4]`/`l0[5]` and B
  through the identity leaf. The firmware checks all 64 physical results and
  the testbench re-reads them plus the `0x3060` evidence block; the full
  `--mmu` run is 210,410 cycles (up 11,464 from the 198,946-cycle G4.4b
  baseline).
- `MmuArbiterSpec` adds a sustained both-valid test: 128 rounds with both
  ports requesting continuously, one acceptance per three-cycle response
  round trip, strict owner alternation, owner-only response routing and a
  final 64/64 data/fetch split (no starvation).

Deliberately **not** claimed: there is still no CU-level fetch-vs-data
**fault** race test. Both ports can fault only through the same sticky
`MMU_FAULT` record and the kernel aborts on the first one, so the directed
race would re-test the existing latch policy rather than arbitration. The
two-warp SoC stage plus the sustained arbiter unit test are the contention
evidence; a full fault-race harness (per-port fault queues or a fault-injecting
MMU model) remains the gap.

**G4.4 bounded two-stage slice (graphics data path + host window).** The
`TwoStageMmu` unit chains two Sv39 engines under `StageMmu`: stage 1 maps VA
to GPA with the graphics `satp`; stage 2 maps GPA to HPA with `s2Satp` under
supervisor device permissions. It is wired into `GfxMemTranslator` for the
per-engine rasterizer/ROP/primitive-assembler path with a second walker master
appended to the existing arbiter/L2 stream, and exposed by the disjoint
`TS_MMU_*` window `0x1d80..0x1def` (`0x27191f` capability, control, stage-2
SATP, flush/flush-ASID, status, per-stage TLB/walk/fault counters, sticky
fault info/VA/GPA/tags and clear). Stage 2 is off at reset: `TS_MMU_CTL=0`
passes requests combinationally through stage 1 with zero stage-2 requests or
counters. Faults carry `stage=1/2`; codes 10 (unsupported stage-2 MODE/root,
including bare) and 11 (GPA bit 39 out of range) reject loudly with no memory
request; `TS_MMU_FLUSH`/`FLUSH_ASID` clear both stages and the internal
`s2Flush` clears stage 2 only. Evidence: `tests/two_stage/run_two_stage.py`
PASS 22 requests / 371 cycles (stage1 hit=5 miss=14 walk=14, stage2 hit=2
miss=10 walk=10, lines=43, translations=9, faults s1=4/s2=3, rejects=4,
flush=7, flushAsid=1); `tests/test_two_stage_mmu_model.py` 10/10;
`tests/run_two_stage_sim.py` PASS 2m24.6 s on the fresh default build (raw
graphics baseline vs VA->GPA->HPA byte-exact, stage-2 remap+flush, CP
translated DRAW through both stages, stage-2 vertex fault
`info=0x1102`/VA `0x40002000`/GPA `0x42000`/tags `0x02022203`/CP `0x5c` with
no colour mutation and recovery). Existing `gfx_vm` 185 cycles and
`gfxvm_sim` RTL pass unchanged; fresh build ABI `L2 266 / GpuMcu 233 / CP 416
/ ROP 108 / CU 222`, Verilator 421.710 s, default smoke 1,018/6,138/3,066
cycles and G3 297/`max_pending=2` unchanged; CTest 164 rows / 98 skip
properties. Honest limits: stage-1 PTE addresses are physical, permission
checks are independent per stage, and no ATS/PRI, remote TLB shootdown,
nested two-stage on CP/CU/MCU or independent DMA/scanout translation.

**G4.4.3 nested stage-1 PTE GPA->HPA continuation.** The opt-in nested walk
(`TS_MMU_CTL` bit1, capability bit5, status bit4; requires stage-2 enable)
extends `TwoStageMmu`/`NestedStageMmu` so every stage-1 PTE line fetch is a
guest-physical address translated GPA->HPA through the existing stage-2 Sv39
walker, TLB and PWC (supervisor read, `SUM=1`, `MXR=0`, `D=0` not required),
then read at the translated HPA on the stage-1 master. Stage-1 root/table
pointers/leaves are GPAs; stage-2 page tables remain physical; lower 39-bit
GPAs sign-extend into the canonical Sv39 container and bit 39 rejects with
code 11. Stage-1 PTE/leaf faults remain stage 1; a stage-2 translation fault
on a PTE fetch aborts the stage-1 walk, increments `TS_MMU_STAGE2_FAULTS` and
reports stage 2 with the faulting PTE GPA in `TS_MMU_LAST_FAULT_GPA_*`;
nested-without-stage-2 rejects loudly with code 12 (`TS_MMU_REJECTS++`) and no
memory request, and `sharedMmu=true` builds reject nested graphics requests
with code 12. Both-stage `TS_MMU_FLUSH`/`FLUSH_ASID` clear nested PTE caches
and in-flight pre-flush walks cannot refill stale stage-1/stage-2 entries;
s2-only flush preserves stage-1 entries while data remaps reload. No new
window or block port is added; default `TS_MMU_CTL=0` and mode bit0-only paths
are unchanged. Evidence: directed `tests/two_stage/run_two_stage.py` PASS
47 requests / 1,386 cycles (`s1hit=7 s1miss=33 s1walk=33 s2hit=9 s2miss=61
s2walk=61 lines=163 s1lines=64 s2lines=99 trans=20 s1fault=7 s2fault=9
reject=9 flush=19 flushAsid=2`); `tests.test_two_stage_mmu_model
tests.test_host_regs` 34 tests pass; fresh default build ABI `L2 275 / GpuMcu
240 / CP 437 / ROP 125 / CU 238` OK (Verilator 569.427 s, 74 modules, 330 C++
files); full-RTL `tests/run_two_stage_sim.py` PASS 159.77 s (CTest
`two_stage_rtl` 166.65 s) with nested table-page remap/flush, byte-exact raw
baseline and code-12 CP graphics rejection; targeted CTest `two_stage_mmu_unit`
22.45 s / `gfx_vm_unit` 24.40 s / `gfxvm_rtl` 231.71 s PASS; default contracts smoke 1,018/6,138/3,066, G3 297/`max_pending=2`, L1D/L1I/L2
410/306/1,064 unchanged; Python 732 tests / 5 skipped; CTest 189 rows / 115
skip properties. Remaining limits: single-outstanding nested graphics walk,
independent per-stage permission checks, no nested two-stage on CP/CU/MCU,
no ATS/PRI or hardware A/D.

**G4.4 bounded remote/device-TLB invalidation protocol continuation.** The
opt-in `TlbInvalidation` (`AuroraConfig.tlbInvalidation`, `AURORA_TLB_INV=1`)
adds a four-entry FIFO invalidation protocol with host window `DTLB_*`
(`0x2100..0x215f`; capability `0x0140_043f`): global/VMID/ASID/VA-range
scopes with descriptor validation, deterministic completion sequence and
scope counters, drain-busy deferral, programmable timeout/retry with
retry-exhausted terminal fault, stale-epoch suppression of descriptors covered
by an applied global invalidation, and completion/fault IRQ mask/W1C
semantics. Broadcasts are wired into the CP-VM/CU/graphics two-stage/
`SharedMmu`/`DeviceIommu` flush paths; `SharedMmu` adds exact VA-range TLB
span-overlap matching (matching-ASID/VMID PWC entries conservatively dropped)
and `DeviceIommu`/`GpuMcuIO` add a one-cycle flush acknowledge that completion
waits for. Default `tlbInvalidation=false` builds instantiate nothing and read
zero; opt-in builds reset `DTLB_CTL=0`. Evidence: directed
`tests/tlb_inv/run_tlb_inv.py` PASS 92 checks / 178 cycles; model
`tests/test_tlb_invalidation_model.py` 9/9; extended
`tests/shared_mmu/run_shared_mmu.py` PASS 40 requests (`flushVa=2`);
`tests/run_tlb_inv_sim.py` PASS 1m56.4 s on the fresh opt-in build
(30,994 cycles; window/scopes/negative/timeout/retry/stale/IRQ, raw two-stage
graphics baseline byte-exact, stage-2 remap via DTLB invalidation wired to
CP/GFX/TS flush paths with `graphics_flush_asid=12`/`ts_flush_asid=12`/
`cp_flush_asid=12`, and a concurrent 7,323-cycle CP->DrawEngine two-stage
DRAW matching the healthy colour with zero faults; final protocol
`completed=14`, `epoch=0x04010c0c`, `timeouts=5`, `faults=12`,
`deferrals=37`); fresh build ABI `L2 266 / GpuMcu 237 / CP 416 / ROP 117 /
CU 236`, Verilator 426.098 s (71 modules, 266.583 MB sources -> 231.726 MB),
default contracts unchanged (smoke 1,018/6,138/3,066, G3 297/`max_pending=2`,
L1D/L1I/L2 410/306/1,064, two-stage RTL exact, gfxvm RTL unchanged, CTest 174
rows / 106 skip, Python 643 tests / 5 skipped). Honest limits: no
PCIe-class transport or page-request messages, per-engine CP/CU/graphics MMUs
map VMID/VA-range conservatively to flush-all/flush-by-ASID, no per-device
independent acknowledge ports, no multi-outstanding invalidations, and no
stage-2 on CP/CU/MCU or independent DMA/scanout.

**G4.5 status (first increment: device IOMMU on the MCU aperture).** The
GPU MCU aperture is now translated by a small per-PASID device IOMMU
(`DeviceIommu.scala`), so firmware can run its GPU-memory accesses through
IOVA instead of raw system physical addresses:

- Eight PASID contexts are described by a 64-byte memory PASID table (entry
  `i`: `word0[27:0] = root PPN`, `word0[31] = valid`). Firmware loads the line
  explicitly (`IOMMU_TABLE_LOAD`); the hardware caches the entries in
  registers, so a translation never pays a table walk. Reloading pulses a
  flush-all.
- Each request carries an exact 40-bit IOVA and a 3-bit PASID. The PASID
  becomes the ASID of a synthetic Sv39 `satp` (`MODE=8`) handed to one
  existing [`MMU`](../hw/src/main/scala/aurora/MMU.scala) instance; PTE
  layout, permissions, A/D policy, the 32-entry IOTLB and the 8-entry
  page-walk cache are the MMU v2 implementation, not a copy. Device requests
  are S-mode with `SUM=MXR=1`, so user pages are usable but `R/W/X` and A/D
  are still checked.
- A PASID outside the programmed table / with `valid=0` faults with code 9;
  all other faults use the MMU v2 codes. Faults are contained: the aperture
  read returns `0xffff_ffff` (writes are dropped) and the sticky record keeps
  the exact IOVA, PASID and access type. `IOMMU_FLUSH` and
  `IOMMU_FLUSH_PASID` map to the MMU flush/flush-by-ASID and give the device
  IOTLB SFENCE.VMA-with-ASID semantics.
- The MCU MMIO window (0x40a4..0x40d4) programs the table base/size, enable,
  current PASID, flushes, fault status/address and a firmware self-test
  register; mailbox commands `IOMMU_REG` (read one register) and
  `IOMMU_CLEAR` let the host verify it. Firmware builds two roots (identity
  2 MiB leaf + a remapped 4 KiB window), runs a directed boot self-test
  (identity, remap, permission and invalid-PTE faults, PASID isolation,
  invalid PASID, flush-by-PASID shootdown), then leaves translation enabled;
  the existing MCU stages still pass because their addresses are
  identity-mapped and the dispatch kernel/ring path is unchanged.

Evidence: the standalone differential passes 150/150 requests (table load,
bypass, 4K/2M/1G leaves, permission/A-D/invalid faults, PASID isolation,
global entries, selective flushes, exact fault records and 120 seeded random
requests); `--mcu-test` adds nine `mcu-iommu-*` stages and the full
`tests/run_gpu_mcu_sim.py` run passes (see
[mmu-integration](mmu-integration.md) §7 and
[11-gpu-mcu](11-gpu-mcu.md) §9). The unchanged MMU v2/fetch differential still
passes 331/331, the SoC `--mmu` mode still passes (198,946 cycles,
`MMU FAULT OK`/`MMU CTX OK`/`IFETCH OK`/`IFETCH FAULT OK`) and the legacy SoC
modes still pass, so the device path did not disturb the CU MMU or the
physical bypass.


Deliberately **not** claimed for the device IOMMU itself: the MCU aperture
remains single-stage, an independent async DMA master is still physical
(rasterizer/ROP/primitive-assembler were later covered by the A4a/A1e
`GfxMemTranslator`, and the G4.4 bounded `TwoStageMmu` adds a graphics-path
VA->GPA->HPA stage-2 slice in `TS_MMU_*`), while the CP-side A1a unit
translates rings/descriptors/TIMESTAMP and A5b/A5c bounded COPY/FILL
list-entry/line traffic. There is no ATS/PRI or device-TLB invalidation
protocol, bounded graphics-path nested stage-1 PTE GPA translation landed in G4.4.3 (not on all engines), no memory-resident
PASID-table walk per request, no 48-bit IOVA, no two-stage on the MCU/CP/CU
paths and no shared SMMU. The MCU aperture is a single PASID at a time
because it has one outstanding request. The device IOMMU is a host/device
MMIO/RTL ABI change, not an AISA instruction or golden vector change: the gem5
MCU model and the AISA emulator do not execute this path, so no gem5 model
update or arch-gate evidence is claimed. Full G4 is still open
(ATS/PRI/shared IOMMU and nested translation across engines, coherent fabric,
UMA boot, ECC).

**G4.6 status (first increment: CPU+GPU shared buffers in a UMA aperture).**
`AuroraSoC` now has a general-purpose system-memory model next to the 4 MiB
SRAM, and a real firmware/test path that shares a buffer between the CPU and
GPU without a copy:

- **Memory map.** `0x0000_0000`–`0x003f_ffff` is the existing 4 MiB SRAM;
  `0x4000_0000`–`0x40ff_ffff` is a **16 MiB flat DRAM/UMA model**, addressed
  by the RV32I CPU and by the GPU's 40-bit AXI masters. The aperture is a
  separate array, so it cannot alias SRAM. The GPU's two `Axi4Ram` slaves
  select SRAM or DRAM per 64-byte line; CPU and debug traffic use the same
  decoder. The model has byte strobes and a fixed timing stand-in (8-cycle
  read, 4-cycle acknowledged write, one outstanding request).
- **Shared buffer.** The `SOC_UMA` firmware copies `vecadd_uma.s` to SRAM,
  initialises A/B/C at `0x4000_0100/0200/0400` with CPU stores, launches the
  GPU on those same physical addresses, and checks C in place. A second
  submission rewrites A in place (`3*i+100`) and checks `4*i+107`, so the
  test covers host-written data after the first launch cached the line, not
  just a cold buffer. An SRAM/DRAM alias probe writes distinct values at
  `0x70000` and `0x4007_0000` and reads both back.
- **Coherence policy (explicit, no hidden L1 claim).** The CPU has no data
  cache. Every CPU store into shared memory goes through the G4.3 host-write
  aperture: the L2 cleans and invalidates the matching line before the store
  commits to the SRAM/DRAM backing port. The GPU L1D is non-coherent and is
  invalidated at every kernel launch in `AuroraTop`, before the CU's first
  fetch. Kernel completion is already released only after the L2 flush. GPU
  writes are therefore visible to the CPU after `STATUS.done`; CPU writes are
  visible to the next launch. `MEMBAR.GPU` still provides intra-kernel
  acquire/release.

Evidence: `tests/soc/run_soc.sh --uma` passes with `UMA OK` and
`soc_tb: PASS (mode=uma ... C_errors=0 A_errors=0 ev=554d4101/32/7/131
alias=5a5a5a5a/a5a5a5a5 ev2=554d4102/100/107/231 dram_acc=440 dram_wr=193
cycles=18795)`. The testbench re-reads A/C from the DRAM model through the
debug port and requires nonzero DRAM access/write counters. The unchanged SRAM
paths still pass in the same build: default vecadd 10,697 cycles, CP ring
12,004, two-context ring 238,237, Sv39 MMU 211,097, and the 32×32 triangle
109,529 (full VS→raster→FS→ROP). The full `scripts/build_soc.sh` runs
`-DSOC_UMA` in the firmware `make`.

Deliberately **not** claimed: this is not a real DDR controller — there are no
banks/rows, refresh, ECC, compression, FR-FCFS scheduling or QoS, and the
latency is fixed. There is no CPU cache or cache-coherent fabric and no
general IOMMU over CPU/GPU shared buffers (G4.5's device IOMMU covers only the
MCU aperture). The map is 32-bit from the CPU's side (RV32I) and 40-bit on the
GPU bus, not the 48-bit G4.1 target. The framebuffer/BO/ring still use SRAM in
the shipped workloads; moving them to the UMA aperture is follow-up work. No
gem5 memory-system evidence is claimed for this increment: it is an SoC
memory-map/bus change with a flat RTL model, not an AISA instruction or golden
vector change.

**Deliverables:** L2 + memory controller; coherence protocol and litmus suite;
MMU v2; IOMMU; UMA boot; error-injection suite. **Exit criteria:** (a) litmus
tests pass on gem5 and RTL; (b) IOMMU isolation test; (c) UMA boot with CPU+GPU
and real system memory; (d) I-fetch translation and ASID shootdown; (e)
L2/MSHR/ECC error injection; (f) gem5 timing mode reports queue/bandwidth
stats. **Risks:** coherence protocol complexity and formal effort (mitigation:
staged write-through, formal properties on the protocol, reuse the RISC-V
IOMMU); elaboration memory for wide/I-fetch RTL (mitigation: build shaping
before the change). **Explicitly deferred:** full CPU/GPU MESI with coherent
L1s, write-back L1, lossy general compression.

### G5 — Compute/tensor and LLM

**Status:** partial (foundation plus a verified 16×16×16 system path). INT8 and
FP16 `MMA.M16N8K16` execute in the assembler, reference emulator, native gem5
interpreter and an RTL `MMAUnit`; the FP16 RTL datapath is a 16-step binary32
chain. The 64-bit shared-memory staging width (`LDS.64`/`STS.64`, `typ=6`) is
implemented as aligned 32-bit word transactions; shared 128-bit (`typ=7`) is
unsupported and faults code 1 in the bounded G2.10 contract. The opt-in
MMA-enabled Verilator system model (`AURORA_MMA_SIM=1`, 1 CU × 2 warps,
`--output-split 2000`, one job, 28 GB cap) elaborates in 4.25 min and builds
the Verilator model in 18 min at 9.6 GiB peak RSS, then runs the INT8/FP16
GEMM kernels plus the Vulkan RefBackend
cooperative-matrix staging shape word-exactly against the emulator
(`tests/run_g5_mma_system.sh`; 3,064–7,160 RTL cycles, two MMA ops per GEMM).
The default Verilator config stays MMA-free. Still open: FP8/BF16/TF32/INT4,
`ldmatrix`/swizzle, async copies, multi-warp `MMA.SYNC`, and the full
ICD/`SimBackend` cooperative-matrix launch path. **Verification:** V0/V1/V2 +
V5. **Depends on:** G1–G4.

**General-compute atomics (G5 bring-up increment).** Independent of the
tensor work packages, the LLVM compiler now lowers the 32-bit integer SPIR-V
RMW atomics (`OpAtomicIAdd`, `OpAtomicISub`, `OpAtomicSMin`, `OpAtomicUMin`,
`OpAtomicSMax`, `OpAtomicUMax`, `OpAtomicAnd`, `OpAtomicOr`, `OpAtomicXor`,
`OpAtomicExchange`, `OpAtomicCompareExchange`) on storage buffers and
workgroup memory to AISA `ATOM`/`ATOMS`, and both the RefBackend and the RTL
`SimBackend` execute them.  The AISA v1 word is sequentially consistent at
device scope, so the Device/Workgroup/Subgroup/Invocation scopes and the
Relaxed/Acquire/Release/AcquireRelease/SequentiallyConsistent orders are
subsumed; the RTL requires `imm18[17:3]=0`, so the compiler folds a constant
byte offset into the address register.  Recorded evidence: `atomic.spv`
(2×64 threads, 13 contended atomics per invocation) passes on RefBackend
(245 AISA words, 980 warp instructions) and on the RTL model (20,457 cycles);
`test_sim_backend` and `llvm_compiler` run the positive and negative vectors.
**Explicitly deferred:** 8/16-bit, 16-byte and floating-point atomics (the
RTL implements 32-bit `ATOM`/`ATOMS` and all-selector 64-bit global/shared
`ATOM`/`RED`/`ATOMS`), `OpAtomicLoad`/`Store`/flag ops, and the AISA v2
scoped class-7 atomic encodings with a real weak-memory model (G4).

**General-compute storage images (G5 bring-up increment).** The LLVM compiler
now lowers `OpImageRead`, `OpImageWrite` and `OpImageQuerySize` for a
single-layer, non-MS, non-arrayed RGBA8 (`layout(rgba8) uniform image2D`)
storage image.  No new AISA instruction was needed: the ICD fills a 32-byte
storage-image descriptor in the constant bank (texel base, width, height, row
pitch, format), and the backend emits ordinary `LDC`/`LDG`/`STG` with
`base + y*rowPitch + x*4` addressing, UNORM expand/round conversion and a
bounds guard.  Out-of-range reads return zero and out-of-range writes are
discarded (robust access), implemented with a signed clamp, `SETP.EQ` and a
predicated `STG`/`MOV`.  The ICD accepts `VK_DESCRIPTOR_TYPE_STORAGE_IMAGE`
only with `VK_IMAGE_USAGE_STORAGE_BIT`, `VK_FORMAT_R8G8B8A8_UNORM`, one mip,
1×, layout `GENERAL`, and validates the shader binding kind against the
pipeline layout so a storage image cannot be silently used as a sampled image.
Both backends execute it: RefBackend compares every byte of a 16×16 copy and
covers OOB read/write, and the RTL `SimBackend` runs the ICD pipeline on a
64×1 workgroup (2,025 cycles, exact bytes; the RTL evidence shader keeps its
64×1 block while the launch path is now also bounded 2-D/3-D).  **Explicitly deferred:**
RGBA32F/UINT/SINT texel formats, arrayed/3D/cube/mipmapped storage images,
image atomics (`OpImageTexelPointer`), sparse images, and formatless
descriptors that expect a non-RGBA8 layout.  These fail loudly at pipeline
creation.

**Wave32 subgroup operations (G5 general-compute increment).** The LLVM
compiler lowers SPIR-V `OpGroupNonUniform*` for compute shaders onto the
existing AISA subgroup primitives and bounded active-mask walks: `Elect`,
`All`/`Any`/`AllEqual` (`VOTE.*`, `MATCH.ANY`), `Ballot` and ballot bit/count/
find operations, `Broadcast/BroadcastFirst`, `Shuffle/Xor/Up/Down`,
`QuadBroadcast/QuadSwap`, and 32-bit integer/float/logical reductions plus
inclusive/exclusive scans (`REDUX.*` for fast integer reductions, exact
32-step `SHFL.IDX` walks for multiply/float/scan forms).  One 32-lane wave is
one subgroup: `SubgroupId = warpgid`, `SubgroupLocalInvocationId = laneid`,
`SubgroupSize = SubgroupMaxSize = 32`, `NumSubgroups = ceil(block/32)` at run
time, and partial last waves keep their active mask.  Structured divergence
`BSSY`/`BSYNC` limbs feed the current active mask to vote/ballot/reduction/
shuffle.  The ICD reports subgroup size 32, compute stage, and `BASIC | VOTE |
ARITHMETIC | BALLOT | SHUFFLE | SHUFFLE_RELATIVE | QUAD` (not in all stages)
with `subgroupBroadcastDynamicId = TRUE`, and does not advertise
`VK_KHR_shader_subgroup_extended_types` or `VK_EXT_subgroup_size_control`;
clustered/partitioned ops, non-Subgroup scopes, 64-bit/8/16-bit subgroup
forms and subgroup use in graphics stages fail loudly.  Evidence:
`llvm_compiler` compares every subgroup kernel word-for-word against the CPU
on RefBackend; `sim_backend_unit` runs the same compiled kernels on the RTL
`SimBackend` with byte-identical output (block 48 covers two warps with a
partial second wave; the fast RTL model has two resident warps, so the
block-128 kernel is verified on RefBackend/CPU); `g3_subgroup_rtl` covers the
raw AISA subgroup primitives and fault vectors; `llm_extensions` checks the
advertised subgroup properties/features.  Deferred: clustered/partitioned
forms, 64-bit/8/16-bit subgroup types, subgroup in graphics stages, and
block-128 execution on the fast 2-warp RTL build.

**Bounded 2-D/3-D compute dispatch (G5 bring-up increment).** The AISA
launch ABI (`KernelLaunch`), CP DISPATCH descriptor and host 3-D shape window
carry per-axis grid/block dimensions (`gx,gy,gz,bx,by,bz`) additively while
legacy 1-D total encodings stay unchanged. Limits: each grid axis 1..65535
with total workgroups 1..2^32-1 (overflow rejected), each block axis 1..128
with total threads 1..128; unsupported descriptor flags/zero axes/over-limit
shapes fault loudly. Workgroups launch once each in x-fastest order and the
RTL/emulator/RefBackend derive identical 3-D `WorkgroupId`, `NumWorkgroups`,
`LocalInvocationId`, `GlobalInvocationId`, `LocalInvocationIndex` and
`WorkgroupSize`; CP workgroup-boundary preemption keeps the linear cursor.
Evidence lives in `dispatch3d_host`/`dispatch3d_rtl` (CPU-verified
direct/indirect 1-D/2-D/3-D word-exact outputs plus negative matrix) with the
existing 1-D smoke cycle contracts unchanged.

**General-compute descriptor arrays and buffer device address (G5 bring-up
increment).** The compiler now accepts fixed-size storage-buffer descriptor
arrays, including a dynamic index, and the ICD reserves consecutive
constant-bank slots (`descriptorCount` 1..32).  AISA `LDC` has an immediate
offset, so the dynamic index lowers to bounded `LDC` pairs selected by
`SETP.EQ` + predicated `MOV`; that selection stays inside the RTL subset and
runs on both the RefBackend and `SimBackend` (1,001 RTL cycles for the
one-workgroup test).  Variable descriptor count (allocated 1..layoutCount),
partially bound and storage-buffer update-after-bind are accepted; runtime
arrays and image arrays are rejected at layout creation.
`VK_KHR_buffer_device_address` is implemented on the host RefBackend:
`vkGetBufferDeviceAddress`, `VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT`, and
SPIR-V `PhysicalStorageBuffer` pointers (`OpConvertUToPtr`/`OpConvertPtrToU`,
`OpLoad`/`OpStore`) lowered to 64-bit `LDG`/`STG`/`IMAD.WIDE`.  The RTL has no
narrow-address compile path for `PhysicalStorageBuffer`/`inttoptr`, so BDA
is hidden on `AURORA_VK_BACKEND=sim`, rejected at device/pipeline creation,
and the compiler emits a `PhysicalStorageBuffer` diagnostic rather than
narrowing the pointer.  **Verification:** V0/V5 compiler+RefBackend tests and
the RTL descriptor-array row.

**G5.4 conservative robust access, null descriptors and image descriptor
arrays.**  Core `robustBufferAccess` and `VK_EXT_robustness2::nullDescriptor`
are implemented (the `*2` robustness2 features remain false and
`robustImageAccess` stays false).  A robust compile guards every
storage-buffer load/store/atomic with a descriptor-range check and selects a
zero-load or discard-store scratch pointer from published constant-bank
addresses, making scalar, 64-bit and 128-bit accesses all-or-nothing out of
range and returning zero/discarding writes (and zeroing atomic results).
Runtime descriptor arrays and non-buffer partial binding are no longer the
only rejected forms: fixed 2..32-element sampled and storage image descriptor
arrays now execute with dynamic uniformly indexed sampled images and
per-lane non-uniform storage image indices, partial binding, variable
descriptor count, update-after-bind and `dstArrayElement` updates; a trailing
null descriptor slot makes out-of-range dynamic image indices conservative
zero descriptors, and null sampled images are valid zero-page 1×1 descriptors
matching the sampled type/array/cube/volume shape.  Runtime image arrays,
separate-sampler arrays, 1-element image arrays and non-uniform sampled image
indexing remain loudly rejected.  Both RefBackend and RTL SimBackend execute
the same guarded/selected AISA words; a SIMTCore fix latches the uniform texturing
descriptor address from the active lane at issue (no new ISA word or cycle), the
host/RTL `robust_descriptor` rows check exact uint words, normalized image
bytes and descriptor validation, and the default non-robust compiler path and
all checked-in cycle contracts are unchanged.

**G5.4.2 bounded runtime descriptor arrays and non-zero dynamic offsets.**
`runtimeDescriptorArray` is advertised (and accepted at device creation).
`OpTypeRuntimeArray` descriptor variables for storage/uniform buffers and
sampled/storage images derive their bounded 1..32 (buffers) / 2..32 (images)
length from the pipeline-layout `descriptorCount`; the compiler requires that
bound (missing layout count rejects loudly; `spirv2aisa` accepts
`--binding-count`). Runtime arrays reuse the fixed-array slot selection and
compose with trailing image null slots, partial binding, update-after-bind,
`dstArrayElement` and variable descriptor count. Fixed-count
`STORAGE_BUFFER_DYNAMIC`/`UNIFORM_BUFFER_DYNAMIC` scalar and array bindings
consume ordered 16-byte-aligned dynamic offsets, reject wrong counts and
misalignment at bind without disturbing the prior binding, and apply the
offset to the descriptor base at submission with a base+dynamic+range bounds
check against the buffer size; offsets compose with update-after-bind.
Variable-count dynamic buffers, missing runtime layout bounds, out-of-range
dynamic offsets, separate-sampler arrays, 1-element image arrays and
non-uniform sampled arrays remain loudly rejected; uniform block shaders stay
outside the compiler subset. No ISA word, MMIO window or RTL module is added,
so default compiler output and all checked-in cycle contracts stay exact.

**Scalar 64-bit integer breadth and shaderInt64 (G5.x increment).** The LLVM
front-end and backend complete the bounded scalar SPIR-V 64-bit surface on the
existing AISA v2 class-7/memory words and 32-bit POPC/CLZ/BREV: bitfield
insert/extract, bit-reverse/count, carry/borrow and extended multiply, GLSL
`SAbs`/`SSign`/min/max/clamp and `FindILsb`/`FindSMsb`/`FindUMsb`, rotate
idioms, exact integer<->binary32 conversions (round-to-nearest-even and
saturating truncation, NaN-to-zero), 64-bit push-constant members, scalarised
`u64vec2` std430 storage layout, and `llvm.*` intrinsic recognition for
`instcombine` output (`abs`/`smin`/`smax`/`umin`/`umax`/`fshl`/`fshr`/
`usub.sat`/`fabs`).  The class-0 `SETP` unsigned-selector encoding is fixed so
32-bit signed/unsigned compares match the emulator and RTL.  `int64_ops`,
`int64_vec`, `int64_extended`, `int64_push.vert` and `int64_push.frag`
(RefBackend + RTL `SimBackend`) cover directed/random compute and
vertex/fragment staging; 64-bit graphics stage I/O and `Float64` conversions
are rejected loudly.  The ICD sets `VkPhysicalDeviceFeatures::shaderInt64`
true and `llm_extensions` checks the core and `Features2` queries and device
creation.  **Verification:** V0/V2/V5 compiler, RefBackend and RTL rows.

| # | Work package (ordered) | Deliverable | Done when |
|---|---|---|---|
| G5.1 | MMA ISA/numerics contract: `m16n8k16` FP16/BF16, `m16n8k32` INT8/FP8, `m16n8k8` TF32, INT4, FP32 accumulate, packed destinations, NaN/rounding rules. | Spec + emulator + numeric vectors. | Every advertised shape/type has a golden numerics test. |
| G5.2 | MMA datapath v2: multi-shape pipeline, register and shared-memory operands, swizzled layouts, packed results. | RTL + unit TB + numerics. | Throughput and numerical results match the contract. |
| G5.3 | Data movement: `ldmatrix`/`LDSM`, shared swizzle/banking, `cp.async`/TMA-class bulk copy, `mbarrier`, multi-stage pipeline. | RTL + pipelining tests. | A multi-stage GEMM runs without a race; barrier/lifetime rules are tested. |
| G5.4 | `MMA.SYNC` multi-warp and async-group commit/wait; scoreboard integration. | Core changes + tests. | Multi-warp tiles execute; no lost wakeups. |
| G5.5 | Vulkan lowering: `VK_KHR_cooperative_matrix` on the RTL `SimBackend` path, defined shapes/types, subgroup ops; scalar fallback never advertised. | ICD + lowering + extension tests. | Cooperative-matrix tests run on the RTL path, not only the RefBackend. |
| G5.6 | LLM kernels: GEMV/GEMM/attention with INT8/FP8 quantization (defined scales), tiling chosen by the compiler (G2). | Kernels + correctness + counters. | Kernels run on RTL and gem5 with counters and defined tolerances. |
| G5.7 | Build: MMA-enabled target config within the host budget, or a documented elaboration cap and a split build. | Build script/config. | **Done for the 16×16×16 system model:** `AURORA_MMA_SIM=1` builds 1 CU × 2 warps under the 28 GB cap (4.25 min elaboration + 18 min Verilator, 9.6 GiB peak, split 2000, one job); the default config stays MMA-free. |

**Deliverables:** MMA v2; async/`ldmatrix` data path; RTL cooperative-matrix
path; LLM kernels; target build. **Exit criteria:** (a) a numerics suite for
every advertised shape/type; (b) cooperative-matrix CTS subset passes; (c) LLM
kernels run on RTL and gem5 with counters; (d) the LLVM compiler lowers the
same shaders; (e) no scalar fallback is advertised as acceleration; (f) a
performance report exists or no performance claim is made. **Risks:** shape ×
type × numerics verification multiplies; the host memory ceiling blocks the
full-top MMA build (mitigation: restrict the advertised set first; split the
build). **Explicitly deferred:** sparse tensor formats, FP64, vendor matrix
extensions, multi-GPU.

### G6 — Graphics v2 on the RTL path

**Status:** partial (RTL triangle/cube slice; **G6.1 primitive assembly**,
**G6.2 raster-rule increment**, **G6.4 ROP v2**, **G6.6b/c TMU**,
**G6.8 ROP v2 through the ICD**, and **G6.9 dynamic rendering + timestamp/
occlusion queries + conditional rendering** landed; host MSAA). The bring-up RTL
runs VS→primitive-assembly→rasterizer→FS→ROP for a single triangle at
128×128, a two-triangle depth/blend demo (5,832 fragments, pixel-checked), a
depth-tested cube and a 32×32 SoC triangle. **G6.1** adds
`PrimitiveAssembler.scala`: triangle-list/strip/fan near/far + 2w guard-band
clipping, optional UINT16/UINT32 index fetch (`firstIndex`/`vertexOffset`),
primitive restart for indexed strips/fans (G6.1c: format reset value,
segment-local winding/origin/provoking rules), the four adjacency topologies
without a geometry stage (full adjacency window fetched/validated, only the
Vulkan main line/triangle rasterized with segment-local restart/provoking),
Vulkan front/back culling, Q32.32 perspective divide, fixed-point viewport and
last/first provoking vertex; the ICD no longer performs clip/cull/divide/pack on
the host. **G6.2 (first increment)** adds the Vulkan top-left fill rule to
the RTL rasterizer (sample-at-pixel-centre, both windings canonicalised to the
same positive-area traversal, so a shared edge is owned exactly once) and a
signed-offset/non-negative-extent scissor rectangle applied in the RTL raster
path; the ICD no longer filters fragments by scissor on the host. The second
G6.2 increment adds 2×2 pixel-quad scanning with an explicit partial-quad mask
(coverage and top-left ownership unchanged), perspective-correct RTL
interpolation of 1/w plus up to four four-component Q8.24 varying blocks
(smooth or noperspective) for the first four non-flat fragment inputs
(G6.2e: blocks 0/1 inline in line 0, blocks 2/3 in a final 64-byte extension
line; a fifth non-flat location and unsupported precision reject loudly at
pipeline creation), and RTL-interpolated 24-bit viewport depth. The ICD stops
interpolating those locations and stops mapping NDC z. The G6.5 increment now adds fixed-pattern
4×/8× sample coverage and per-sample depth/colour in the RTL rasterizer/ROP,
with an exact N×→1× resolve; fractional sample-rate shading (`minSampleShading`
in (0, 1]) shades the lowest `N = max(1, ceil(minSampleShading * samples))`
covered samples per pixel, emits one record per selected sample with
sample-position depth/varying interpolation and
`gl_SampleID`/`gl_SamplePosition`/`gl_SampleMask*` builtins, and replicates
the lowest selected sample to the remaining covered samples. G6.5i upgrades
centroid and centroid+noperspective inputs to the rounded Q16.16 averaged
covered-sample centroid for non-sample-shaded MSAA and the selected sample
position under sample shading; a SPIR-V `Sample` input forces per-sample
shading. The G6.2d/G6.5i increments add bounded fragment derivatives:
`OpDPdx`/`OpDPdy`/`OpFwidth` on the first two non-flat varying inputs lower
to a 64-byte derivative line (byte 64 at 1×, byte 128 after the MSAA side
line at 4×/8×; unchanged for 3/4-block jobs, where the block 2/3 extension
line follows last) carrying forward differences of the unqualified
interpolation plane to the helper-extrapolated `(x+1, y)`/`(x, y+1)` anchors
at the pixel-centre or selected-sample anchor. Implicit texture LOD consumes
the same derivative area through `TEX.GRAD`. Derivative requests for the
third/fourth non-flat locations reject loudly at draw validation; G6.2e
centroid interpolation covers all four blocks and preserves the existing
64/128/192-byte records for ≤2 blocks while 3/4-block records are
128/192/256 bytes.
**G6.4** turns the ROP into a configurable v2: RGBA8, RGB10A2,
sRGB8_ALPHA8 and 64-bit RGBA16 colour, nine blend modes, D24/D24S8/D32 depth
with an 8-bit stencil and ops, and byte-strobed fast clear. The ICD
`vkCmdDraw` path drives the RTL triangle/cube pipeline at 64×64
(`demo_triangle_rtl`, `demo_cube_rtl`, `demo_textured_cube_rtl`, `cull_rtl`):
the cube is byte-exact and the triangle gradient differs by at most one 8-bit
LSB on ~4% of pixels because interpolation uses the RTL's 16.16 screen
positions. The host still does vertex attribute fetch, flat component
forwarding and float→RGBA8 packing, while 1/w, depth and up to four Q8.24
varying blocks interpolate in the RTL rasterizer (more than four non-flat
inputs reject loudly). The G6.5 increment now covers fixed-pattern 4×/8×
MSAA on both the host reference and the RTL path, including fractional
sample-rate shading (`minSampleShading` in (0,1], lowest N covered sample ids
shaded/replicated), averaged-centroid/`Sample` interpolation qualifiers and
bounded 4×/8× MSAA derivatives. The G6.3 increment adds a bounded 1× early-Z
test-only pass before fragment shading; G6.3b/c extend it with stencil-aware
rejection (invariant-stencil compare/read masks on D24S8/D32S8), a job-local
multi-level conservative Hi-Z pyramid (8×8 base plus 16×16/32×32 reductions),
inclusive depth bounds, constant bias and depth clamp. G6.3e extends the same
contract to fixed-pattern 4×/8× MSAA with per-sample coverage, depth, stencil
compare/read masks, bounds/bias and per-sample conservative multi-level Hi-Z.
G6.3f extends Hi-Z with bounded per-tile masked stencil min/max for invariant
stencil states (rejecting only when no covered sample can pass both depth and
stencil) and enables exact per-fragment/per-sample early-Z point tests for all
eight depth compares, including EQUAL/NOTEQUAL/NEVER; NOTEQUAL with same-draw
depth writes defers loudly, and Hi-Z remains monotone-only. Still open:
stencil-mutating early-Z shadow state, geometry/tessellation, and CTS. **G6.5i averaged centroid + bounded
MSAA derivatives** (G6.5i) are implemented across the host RefBackend and RTL
rasterizer/ICD/SimBackend; arbitrary coverage subsets, ROP throughput and
CTS remain open. The**G6.6b/c/d/e increments** now run class-5 `TEX`/`TXL`/`TLD` on the RTL
path: a per-CU texture unit with a 4 KiB 2-way
read-only texture cache (64 B lines, 32 sets, 2 MSHRs) implements RGBA8
UNORM/sRGB sampling with the exact Q16.16 contract, CLAMP_TO_EDGE and REPEAT,
integer texel fetch, packed mip levels with nearest-mip or trilinear
selection, and a fixed LOD/bias.  The **G6.6d increment** adds BC1..BC5
decompression with an exact shared integer decode and compressed-line fetches,
MIRRORED_REPEAT and CLAMP_TO_BORDER (transparent/opaque black/opaque white),
and AISA-level RGBA8 UINT/SINT fetch/sample paths; the Vulkan ICD accepts BC
sampled/transfer images and the new address modes, and G6.6g later exposes
RGBA8 UINT/SINT through `usampler2D`/`isampler2D` (nearest-only, one mip).
The **G6.6e increment** adds depth-compare sampling (all
eight compares, R8/R16/D16/D32, nearest and 2×2 weighted-linear PCF) and a
bounded fixed-LOD 1/2/4-tap U-axis anisotropy filter.  The **G6.6f increment**
connects the G6.2d fragment derivatives to the TMU: `TEX.GRAD` carries
`ddx(u), ddx(v), ddy(u), ddy(v)` in `ra+2..ra+5`, the RTL TMU (not the host)
computes `rho`/LOD, adds the sampler bias and applies the integer-quantized
Vulkan `[minLod, maxLod]` clamp, then selects the mip pair and trilinear
weight.  `OpImageSampleImplicitLod`/`OpImageSampleDrefImplicitLod` lower to
`TEX.GRAD` with derivative loads from the fragment staging area; a coordinate
with no fragment-input gradient and 4×/8× MSAA with derivatives fail loudly.
`TEX`/`TXL`/`TLD` stay explicit/no-derivative.  The **G6.6o increment**
replaces the bounded major-axis filter with bounded rotated elliptical
anisotropy in one exact clean-room Q16.16 contract shared by RTL TMU, Python
emulator, RefBackend, ICD and TMU bench (`texture_aniso_ellipse` in
`backend.hpp`): signed derivative-scaled components form a 2x2 covariance
(`xx,xy,yy`), the major eigenvector gives Q16.16 `(cos,sin)` filter-axis
rotation, the minor footprint length `isqrt(lambdaMin<<16)` drives the
implicit LOD, and squared-eigenvalue tiers `lambdaMax >= 4/16/64*lambdaMin`
select 1/2/4/8 taps capped by `maxAnisotropy`/`maxSamplerAnisotropy` 1..8
(zero minor uses the maximum; at most 8 sub-samples / 32 raw bilinear
fetches per mip).  Ellipse taps sit one texel apart across N texels and
rotate by `(cos,sin)`; `TEX`/`TXL` keep the fixed U-axis maximum with offsets
extended to odd sixteenths for 8 taps and non-anisotropic `TEX.GRAD` keeps
the original L-infinity LOD and single tap.  Anisotropy on integer/BC/TLD or
with non-depth compare faults descriptor code 1; cube/cube-array taps use the
seamless cross-face map.  Class-5 `TEX.CUBE` opcode 9 encodes implicit-LOD
cube/cube-array shadow compare (direction x/y, gradients, z, layer/index,
compare reference in `rc`); legacy `TEX.GRAD` cube compare without `rc`
faults code 1.  The **G6.6p increment** extends the exact contract to
3D/volume anisotropy and shadow-compare anisotropy: `TEX.GRAD` reads optional
`rc..rc+1` as raw `(ddx_w, ddy_w)` on volumes, scales by depth, selects
1/2/4/8 W taps from the `wLen/uvMinor` ratio and caps `uvTaps*wTaps` to 4
linear (8 raw fetches/sample, at most 32 raw taps) or 8 nearest; W offsets
use the same centred Q16.16 spacing, the implicit-LOD minor length is
`min(uvMinor,wLen)` when `wLen!=0`, and fixed-axis `TEX`/`TXL` volumes cap UV
taps with one W slice. Compare+anisotropy samples each ellipse/W tap as
compare/PCF and averages the 0/255 results with the same equal-tap weights on
2D/array/cube/cube-array/volume depth formats; integer/BC/ASTC/TLD
anisotropy, compare on colour, depth without compare, compare with TLD/TXL,
legacy cube-compare `TEX.GRAD` without `rc`, non-cube `TEX.CUBE` and
non-square cube faces still fault code 1. GLSL 450 has no `sampler3DShadow`,
so 3D shadow compare stays a raw/SPIR-V/TMU contract without a GLSL source
surface (documented remaining gap).  The **G6.6j increment**
adds bounded 2D
array textures: `arrayLayers` 1..64 on sampled/transfer-only images (all
existing sampled formats: RGBA8 UNORM/sRGB/UINT/SINT, BC1..BC5, bounded ASTC
LDR 4x4/6x6/8x8 and R8/R16/D16/D32 shadow), `VK_IMAGE_VIEW_TYPE_2D_ARRAY`
with `baseArrayLayer`/`layerCount` (and 2D layer views), `sampler2DArray`/
`usampler2DArray`/`isampler2DArray`/`sampler2DArrayShadow`, vec3/ivec3/vec4
coordinates lowered to an additive AISA `ra+7` layer operand, and a tightly
packed layer-major layout (each layer holds its complete mip ladder at
`layer * layer_size`; copies and mip staging accept multi-layer ranges).
Nearest/linear/trilinear/TEX.GRAD/anisotropy/compare/BC/ASTC all select and
filter inside one layer; layer coordinates use exact `floor(x + 0.5)` and
out-of-range layers deterministically fault code 3 (Vulkan's undefined/robust
case).  The **G6.6k increment** adds bounded cube and cube-array textures:
`VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT` images with 6..60 face layers in
multiples of 6 (+X,-X,+Y,-Y,+Z,-Z, same layer-major mip layout), 2D face /
2D_ARRAY / CUBE / CUBE_ARRAY views (`baseArrayLayer`/`layerCount` face-range
validation, cube view exactly 6 layers, cube array 6*N), `samplerCube` /
`samplerCubeArray` plus integer/shadow variants, vec3/vec4 direction+cube
coordinates, and a shared exact integer face selection (`mag =
floor(min(|c|,64)*65536)`, signed two's-complement sc/tc, major axis ties
X->Y->Z, face table, Q16.16 `sQ = floor(((ma+sc)*32768)/ma)` / tQ, layer
`face + cubeIndex*6`, with Vulkan table `tc=-y` on both Z faces).  Direction
x/y/z use AISA slots `ra+0/ra+1/ra+6`, cube array index `ra+7`, bounded cube
TLD gather tap selector `ra+2` and descriptor offset `ra+3`; cube compare
`TEX.GRAD` without `rc` rejects code 1 while zero/NaN directions and
out-of-range cube indices reject code 3.
Filtering, mips, trilinear, TEX.GRAD/anisotropy, BC/ASTC/integer/shadow are
seamless across cube-face edges (G6.6n: out-of-face filter taps map to the
adjacent face inside the same cube; cube-array taps keep the cube index fixed,
and non-square cube faces reject code 1); cube shadows support explicit Lod 0
`TEX` compare and implicit-LOD `TEX.CUBE` compare with seamless cross-face
compare taps; cube `TEX.GRAD`/`TEX.CUBE` use the bounded x/y derivative
contract.  3D views on 2D images, 3D images with cube flags,
multisample arrays, array attachments/storage, combined cube flags and
cube+attachment/storage/MSAA usage are rejected loudly.  The **G6.6l
increment** adds bounded 3D volume sampling (uncompressed RGBA8
UNORM/sRGB/UINT/SINT and R8/R16/D16/D32 shadow volumes, z-slice mip layout,
trilinear U/V/W, integer fetch/nearest, deterministic W addressing and TLD z
faults; details and evidence in the G6.6 table row below).  The host still performs only
fixed-function clip/viewport/culling/interpolation and image upload; it does
not sample or pre-filter.  The host RefBackend/ICD texture increment remains
the reference for the Vulkan surface (combined image sampler, RGBA8
UNORM/sRGB and BC1..BC5 with packed mips, `OpImageSampleImplicitLod`/
`OpImageFetch`, textured-cube demo).  The G6.5 MSAA
increment now runs on both paths: the 2×2 rasterizer evaluates the four or
eight fixed sample positions over 4×/8× colour/depth attachments, the ROP does
per-sample depth test/write and colour writes, and the ROP resolves to 1× with
the exact average.  The host RefBackend keeps the reference implementation for
`vkCmdResolveImage` and the host demo.  Fractional sample-rate shading
(`minSampleShading` in (0, 1]) runs the lowest N covered samples per pixel on
both backends (sample builtins, sample-position depth/varying interpolation,
per-sample depth/colour and exact resolve; the lowest selected sample is
replicated to the remaining covered samples). G6.5i upgrades
centroid/centroid-noperspective inputs to the rounded Q16.16 averaged
covered-sample centroid (or the selected sample under sample shading), makes
centroid-qualified and sample-shaded 4×/8× derivatives use the unqualified
interpolation plane at the pixel-centre or selected-sample anchor, and the
SPIR-V `Sample` input decoration forces per-sample shading;
alpha-to-coverage/alpha-to-one are supported on the bounded 4×/8× path
(ordered target-0 alpha threshold masks and format-max source alpha before
blend/store), while 1×/other sample counts, arbitrary coverage subsets and
unsupported derivative locations remain rejected.
The G6.5b increment adds per-sample 8-bit stencil on D24S8/D32S8 (all compare
ops, pass/fail/depth-fail ops, read/write masks, packed vs separate layout)
and MSAA fast clear for 1..4 RGBA8 colour targets and D24/D24S8/D32/D32S8
depth/stencil attachments through the ROP, render passes and dynamic
rendering; G6.5c removes the non-RGBA8 MSAA colour and depth/stencil resolve
caps with RGBA8/RGB10A2/sRGB8_ALPHA8/RGBA16 (attachment 0 only for RGBA16)
targets, mixed-format MRT, exact per-format colour resolve, and bounded
depth/stencil resolve attachments/dynamic D32 depth resolve (extended to
dynamic colour resolve and combined D24S8/D32S8 depth/stencil by G6.9f).
**Verification:** V1/V2 + V5. **Depends on:** G2, G3, G4.

| # | Work package (ordered) | Deliverable | Done when |
|---|---|---|---|
| G6.1 | Primitive assembly: lists/strips/fans, index fetch, primitive restart, instancing, back-face culling, guard-band plus near/far clip, provoking-vertex rules, perspective divide and viewport transform. | RTL + setup TB + Vulkan-specified cases. | **Partial (lists/strips/fans + points/lines + adjacency + indexed + indexed restart + instancing):** `PrimitiveAssembler.scala` does near/far + 2w guard-band clip, Vulkan front/back culling, Q32.32 perspective divide + fixed-point viewport, last/first provoking-vertex selection, triangle-list/strip/fan topology (odd strip triangles swap the first two vertices), optional UINT16/UINT32 index fetch with `firstIndex`/`vertexOffset`, and G6.1c primitive restart for indexed strips/fans (format reset value, segment-local winding parity/fan origin/provoking vertex, reset values never fetched as vertices); the ICD's RTL path no longer performs any of them on the host. **Adjacency (G6.1):** `LINE_LIST_WITH_ADJACENCY` (4-vertex window, main line slots 1,2), `LINE_STRIP_WITH_ADJACENCY` (segment-local 4-window, `max(0,N-3)` lines), `TRIANGLE_LIST_WITH_ADJACENCY` (6-vertex window, main triangle slots 0,2,4) and `TRIANGLE_STRIP_WITH_ADJACENCY` (six-consecutive segment-local window advancing by two, main `p0,p2,p4` with odd-last-two winding order, `max(0,floor((N-4)/2))` triangles) are accepted through Vulkan/ICD/RTL without a geometry shader stage: the full adjacency window is fetched/validated by host staging and RTL, while only the main line/triangle is clipped/rasterized with Vulkan segment-local restart/provoking rules. List-topology (including adjacency-list) restart, UINT8/invalid index types and out-of-range indices (including adjacency-only vertices) are rejected loudly; line adjacency shares points/lines culling/MSAA policy, triangle adjacency shares triangle policy. `vkCmdBindIndexBuffer`/`vkCmdDrawIndexed` and strips/fans are supported. `tests/graphics/run_assembler.py` compares packed records, transformed vertices and fragments pixel-exactly against the integer model for lists, strips, fans, points, lines, adjacency, indexed draws and restart segments; `indexed_rtl` compares indexed list/strip/fan/restart images RefBackend vs RTL byte-exactly; `adjacency_rtl` requires each adjacency image to equal its base topology image byte-for-byte direct and indexed; `cull_rtl` runs Vulkan cull/winding cases through the loader. G6.10 adds `instanceCount`/`firstInstance`, `VkVertexInputBindingDivisorDescription` 1..32 with `gl_InstanceIndex`, and an internal RTL assembler instance loop (`instancing_rtl`). `VK_EXT_provoking_vertex` remains. **G6.11:** point/line topology assembly (`POINT_LIST`, `LINE_LIST`, `LINE_STRIP`, plus indexed line-strip restart) emits one/two-vertex records in the same ABI: points clip by near/far only, lines use a segment clipper against the same six planes, and the provoking payload is the sole point vertex or the second line vertex (LAST_VERTEX). `run_assembler` covers points at centres/edges, PointSize 1/4, near/far point clipping, horizontal/vertical/diagonal/steep lines, strip sharing, restart, line clipping and flat/smooth interpolation; `primitives_rtl` compares the Vulkan image RefBackend vs RTL byte-exactly. **Wide lines:** `lineWidth` in `[1.0, 8.0]` in 1/16-pixel steps is supported for LINE_LIST/LINE_STRIP (including indexed strip restart and wide adjacency lines) on the 1x path: width 1.0 stays byte-identical to the half-open diamond-exit path, while widths >1 use the documented exact Q16.16 butt-capped rectangle test (`0 <= U < L2`, `4*V^2 <= L2*lineWidth^2`, lateral edges inclusive, final cap half-open) with the same t-projection interpolation of 1/w, depth, up to four Q8.24 varying blocks and flat provoking vertex; the new `RASTER_LINEWIDTH` register is at `0x0524` (`0x14e0..0x16ac` untouched). ICD limits advertise `lineWidthRange=[1,8]` and `lineWidthGranularity=1/16`; <=0, negative, NaN, >8, and MSAA wide lines are rejected loudly, and `pointSizeRange` remains `[1,1]` because the compiler subset has no `gl_PointSize`. `wide_lines_rtl` compares widths 1/2/3.5/8 horizontal/vertical/diagonal/steep/strip/restart/gradient Vulkan images RefBackend vs RTL byte-exactly and `run_assembler` checks the fixed-point model word-exactly; stipple, line joins beyond butt caps and MSAA wide lines remain open. Geometry/tessellation remain absent, so adjacency with tessellation is unsupported. |
| G6.2 | Rasterizer v2: fixed-point edge setup, top-left fill rule, 2×2 quads, perspective-correct barycentrics, scissor, sample coverage. | RTL + coverage TB + reference differential. | **Partial (seven bounded increments):** (1) top-left fill/shared-edge ownership + scissor; (2) 2×2 quads with partial masks and perspective-correct 1/w + one Q8.24 varying; (3) RTL-interpolated 24-bit depth and two smooth/noperspective varying blocks; (4) bounded dFdx/dFdy/fwidth computed from the quad interpolation planes, lowered to staging loads, with flat/non-input derivatives rejected loudly; (5) G6.6f consumes the same derivative line for implicit texture LOD (`TEX.GRAD`) and reserves it for `texture()` even without explicit `dFdx`, G6.6i/G6.6o reuse those four derivatives in the TMU for bounded rotated elliptical anisotropy (derivative covariance/eigenvector rotation and minor-axis LOD); (6) G6.5i extends the derivative line to 4×/8× MSAA (byte 128 after the MSAA line), supports centroid-qualified and sample-shaded/fractional anchors via the unqualified plane at the pixel-centre/selected-sample anchor, and adds averaged-centroid interpolation (rounded Q16.16 covered-sample average); (7) G6.2e extends RTL interpolation to four non-flat locations via a 256-byte triangle record and a final 64-byte fragment extension line (blocks 2/3), with centroid on all four blocks, unchanged 64/128/192-byte ≤2-block records, 128/192/256-byte 3/4-block records, derivative lines still covering only blocks 0/1 (third/fourth derivative locations rejected loudly at draw validation), and loud pipeline rejection of 5+ non-flat locations or unsupported precision. `raster_rules_rtl`, `perspective_rtl`, `perspective2_rtl`, `derivatives_rtl`, `msaa_centroid_deriv_*`, `vary4_host`/`vary4_rtl`/`vary4_raw_rtl` and the assembler corpus are byte/pixel exact. **G6.11:** the rasterizer also covers points as a `PointSize` square (1.0..64.0 at 1/16 granularity; ICD default 1.0), width-1 lines with a documented half-open diamond-exit interval test, and wide lines 1..8 in 1/16 steps as a fixed-point butt-capped rectangle (width 1 unchanged); 1/w, depth and up to four Q8.24 varying blocks interpolate along the line, flat uses the provoking vertex, and culling/MSAA/derivatives/invalid widths on points/lines fault loudly. |
| G6.3 | Depth: early-Z, Hi-Z, depth bounds, stencil. | RTL + TB. | **Partial (1× and 4×/8× per-sample stencil-aware early-Z + multi-level bounded Hi-Z + depth bounds/clamp/bias):** `ROP.scala` has a test-only `earlyZ` pass that reads each fragment's depth (and at 4×/8× each covered sample's per-sample depth) and (when enabled on D24S8/D32S8) per-pixel/per-sample stencil, applies the configured depth/bounds compare and stencil compare/read mask, compacts survivors in place (64-byte 1× records; both 64-byte lines of 128-byte MSAA records) and reports exact tested/rejected/shaded/cycles (`0x14e0..0x14f4`); a 4×/8× fragment survives iff at least one covered unmasked sample passes, records with no covered sample are dropped, and the pass never writes colour/depth/stencil so the late-Z ROP stays bit-identical. Non-monotone compares (`NEVER`/`EQUAL`/`NOTEQUAL`) fault 3 in the ROP and are deferred loudly by the ICD. Stencil-aware early-Z requires the stencil attachment to be invariant across the pass (`stencilWriteMask == 0` or all three stencil ops `KEEP`); mutating stencil ops, derivative-line fragment records and alpha-to-coverage/alpha-to-one (coverage derived after shading) fault 3 in the ROP and are deferred loudly to the late-Z ROP by the ICD. `DrawEngine` runs the 1× CP pass before FS and shades only `ceil(shaded/32)` workgroups; the ICD enables early-Z for the 1× and 4×/8× depth paths and for invariant-stencil pipelines at both counts. G6.3b adds inclusive Vulkan depth bounds, a constant depth bias applied once before bounds/depth/write, depth clamp in the primitive assembler (near/far clip planes skipped), and a job-local 8×8 conservative Hi-Z table; G6.3e applies inclusive bounds, constant bias and clamp per sample on 4×/8× MSAA. G6.3c extends Hi-Z to a three-level job-local pyramid (8×8 base up to 128×128, plus 16×16 and 32×32 reductions; 256+64+16 bounded entries) rebuilt from the current depth attachment per early-Z job, checking the coarsest level first and rejecting a fragment only when its final (biased) depth(s) prove every depth in the tile fails LESS/LEQUAL/GREATER/GEQUAL (at 4×/8× every covered unmasked sample must fail, with tile bounds covering every stored sample); uncertain tiles fall back to the exact per-sample/per-fragment test. Per-level counters live at `ROP_HIZ_L1_TILES`/`L1_TILES_REJECTED`/`L2_TILES`/`L2_TILES_REJECTED`/`LEVELS` (`0x15ec..0x15fc`) while `0x15a0..0x15ac` keep the 8×8 base semantics. D32/D32S8 fragment depths (1× and every 4×/8× sample depth) are scaled from the rasterizer 24-bit domain into the full 32-bit ROP domain once before early-Z/late ROP. Test evidence: ROP bench 120/120 directed jobs plus 100/100 seeded random differential jobs match the independent model (stencil-aware D24S8/D32S8 mixed/all-pass/all-reject at 1×/4×/8× where early-Z leaves memory untouched and late-Z equals direct; 32×32/64×64 per-sample L2 rejections, L1-only rejection, mixed boundaries, visible-sample rescue and uncovered-sample non-rescue; 4×/8× bounds/bias inclusive + saturation; loud fault 3 matrix), Python model suite incl. 4×/8× early-Z/Hi-Z tests, `earlyz_stencil_host`/`hiz_multi_host`/`earlyz_msaa_host`, 16×16 `earlyz_stencil_rtl`/`hiz_multi_rtl`, and bounded raw `earlyz_msaa_rtl`; targeted existing `earlyz_rtl` reruns PASS (360.90 s) and `msaa_stencil_host` passes in host CTest (long legacy `hiz_rtl`/`rop_v2_rtl`/`mrt_msaa_rtl`/`occlusion_rtl` RTL rows were not rerun beyond the bounded new row and standalone ROP bench so the same-build budget stays bounded). Still open: EQUAL/NOTEQUAL depth early-Z (non-monotone), stencil-mutating early-Z (needs shadow stencil state), and block compression. |

| G6.4 | ROP v2: 4–8 pixels/cycle, 32-bit depth + 8-bit stencil, 64-bit color, sRGB, blend modes, write masks, fast clear, resolve, compression. | RTL + TB + pixel differential. | **Partial (RTL functional subset):** four colour formats (RGBA8, RGB10A2, sRGB8_ALPHA8, RGBA16), nine blend modes, per-channel write masks, D24/D24S8/D32 depth with 8-bit stencil compare/ops, and fast clear; matches the Python reference in the standalone ROP bench (34 directed + 500 randomised) and the system host-register differential. G6.8 reaches the same surface from `vkCmdDraw`. G6.9 adds bounded multiple render targets: up to four 1x colour attachments with per-target base/format/blend/mask, read from fragment output locations 0..3 and written in one batched ROP pass. G6.12 extends the same batched ROP job to 4×/8× MSAA for 1..4 colour targets sharing per-sample depth, with per-target per-sample blend/mask and per-attachment color resolves (`ROP_RESOLVE_BASE1..3`); G6.5c broadens the MSAA colour breadth to RGB10A2/sRGB8_ALPHA8/RGBA16 targets (RGBA16 at attachment 0 only) with exact per-field colour resolve, and adds bounded depth/stencil resolve over the raw depth/stencil arrays (`ROP_RESOLVE_DEPTH_MODE`/`STENCIL_MODE` at `0x049c..0x04a8`, depth sample-zero/average/min/max, stencil sample-zero/min/max, stencil AVERAGE rejected). G6.5b adds 4×/8× per-sample 8-bit stencil on D24S8 (packed in each sample word) and D32S8 (separate N bytes/pixel at `stencilBase`), all compare/ops/read/write masks, and MSAA ROP fast-clear for 1..4 colour targets plus D24/D24S8/D32/D32S8 depth/stencil (the D32S8 separate-stencil base must be N-byte aligned at 4×/8×). The same 1× and 4×/8× MRT paths also run through dynamic rendering with shared optional D32/D24S8/D32S8 depth/stencil, all-or-none AVERAGE colour resolves and bounded depth/stencil resolve modes with one shared resolve view for dual aspects (G6.9f; partial/mismatched resolves and unsupported modes remain loudly rejected). The 1× D32/D32S8 RTL fragment depth word is scaled from the rasterizer 24-bit domain to full 32-bit once before the early-Z pass and the late ROP. Still deferred: full 4–8 px/cycle throughput (opt-in G6.5j bounded normal/early-Z and G6.5j.4a 4× MSAA early-Z/Hi-Z pairing landed), wide normal MSAA/MRT pairing, RGBA16 in a secondary target, compression. |
| G6.5 | MSAA: 4×/8× sample positions, coverage masks, per-sample shading, resolve. | RTL + tests. | **Partial (RTL + host RefBackend/ICD):** fixed-pattern 4×/8× sample positions, per-sample coverage from the 2×2 quad rasterizer, one fragment per covered pixel shaded at the pixel centre when `sampleShadingEnable = VK_FALSE`, ROP per-sample depth test/write and per-sample colour storage (RGBA8/RGB10A2/sRGB8_ALPHA8/RGBA16, RGBA16 attachment 0 only) over 4×/8× colour/depth attachments, and exact per-field N×→1× colour resolve via a resolve attachment; `vkCmdResolveImage` uses the same per-format average. `sampleRateShading` is advertised true: with `sampleShadingEnable = VK_TRUE` and `minSampleShading` in `(0, 1]` the RTL and host rasterizers shade the lowest `N = max(1, ceil(minSampleShading * samples))` covered sample ids per pixel (one record per selected sample with depth and smooth/noperspective/centroid interpolation at the selected sample position, RTL `RASTER_SAMPLE_SHADING` at `0x0528` and `RASTER_SHADED_SAMPLES` at `0x052c`, side-record words 25/26 carry selected sample id and full coverage), replicate the lowest selected sample to the remaining covered samples, run FS once per selected sample, lower `gl_SampleID`/`gl_SamplePosition`/`gl_SampleMaskIn`/`gl_SampleMask` through a conditional 16-byte staging block, and write sample-indexed colour/depth with exact resolve. `Centroid`/`Centroid NoPerspective` fragment inputs evaluate at the lowest covered sample (or the shaded sample under sample shading); `Flat` ignores centroid/sample; SPIR-V `Sample` input forces per-sample shading; `minSampleShading <= 0`/`> 1`/NaN/infinity, derivatives of centroid inputs and MSAA derivatives are rejected loudly. G6.5h adds 4×/8× `alphaToCoverageEnable` and `alphaToOneEnable` (`alphaToOne` feature advertised): sample `s` (0-based, lowest ids first) survives iff `a*N >= (s+1)*amax` on target-0 source alpha in attachment 0's format (RGBA8/sRGB8_ALPHA8 8-bit, RGB10A2 2-bit, RGBA16 16-bit), intersecting raster coverage, pipeline sample mask and `gl_SampleMask`; alpha-to-one forces each active target's source alpha to its format maximum before blend/store, and with both flags coverage uses the original alpha then stored/blended alpha becomes 1.0. MRT coverage always uses attachment 0 and applies uniformly to all targets; per-sample/fractional records threshold their own alpha against their existing coverage bits; resolves average the resulting samples unchanged. `ROP_ALPHA_TO_COVERAGE` (`0x04ac`) and `ROP_ALPHA_TO_ONE` (`0x04b0`) wire the RTL ROP; 1×/other sample counts, clear/early-Z ROP jobs and 2×/16× attachments are rejected loudly (`alpha_coverage_host`, `alpha_coverage_rtl`, ROP model). `msaa_rtl` covers edge/interior/per-sample depth/resolve for both counts plus raw sample-shaded records, `sample_shading_host`/`sample_shading_rtl` cover builtins, interpolation, masks and per-sample depth against an independent model and RefBackend/RTL byte differential, `msaa_pipeline_rtl` runs the ICD suite on `AURORA_VK_BACKEND=sim`, and `msaa_pipeline`/`demo_msaa` cover the host path. G6.12 adds 2..4 RGBA8 colour targets at 4×/8× with per-target blend/mask and per-attachment resolves (`mrt_msaa_host`, `mrt_msaa_rtl`, raw `msaa_rtl` MRT cases), with render-pass resolves all-or-none per attachment, dynamic-rendering MRT with the all-or-none AVERAGE colour-resolve contract and `vkCmdResolveImage` per attachment. G6.5b adds 4×/8× per-sample stencil on D24S8/D32S8 with all compare ops, pass/fail/depth-fail ops and read/write masks, per-sample depth+stencil memory layouts, and MSAA ROP fast clear for 1..4 RGBA8 colour targets and D24/D24S8/D32/D32S8 depth/stencil attachments through render passes, `vkCmdClear*Image` and dynamic rendering (`msaa_stencil_host`, `msaa_stencil_rtl`, raw ROP model/standalone/`run_rop_v2` jobs); G6.5c adds non-RGBA8 MSAA colour breadth (RGB10A2, sRGB8_ALPHA8, RGBA16 attachment 0 only, mixed-format MRT), exact per-field colour resolve, render-pass depth/stencil resolve attachments (`vkCreateRenderPass2` + `VkSubpassDescriptionDepthStencilResolve`) and dynamic-rendering D32 depth resolve with bounded modes (`msaa_breadth_host`, `msaa_breadth_rtl`, `run_rop_v2`, ROP model). Unsupported resolve modes, secondary RGBA16 targets and mismatched resolve attachments remain loud. G6.5j adds an opt-in bounded dual-lane 1x ROP profile (see row below). |
| G6.6 | Texture: 4 TMUs/SM, texture cache, bilinear/trilinear/anisotropy, LOD/clamp/wrap, sRGB, shadow compare, integer formats, BC/ASTC decompression. | RTL + TMU TB + format matrix. | **Partial (RTL TMU increments 1–12 (G6.6b–s) + host RefBackend):** one TMU/CU with a 4 KiB 2-way texture cache and 2 MSHRs; RGBA8 UNORM/sRGB, BC1/BC2/BC3/BC4/BC5 and all 14 standard 2D ASTC LDR UNORM/sRGB footprints (padded partial edge blocks; generic 1..4 partitions, eight bounded non-standard footprints, opt-in HDR-profile-to-UNORM8 and partial ASTC copies; dual-plane 4-partition/>18-endpoint blocks and ASTC RGBA16F/HDR formats rejected loudly), R8/R16/D16/D32 TEX/TXL/TLD/TEX.GRAD (including G6.6r explicit Grad/nonzero-Lod surface), nearest/bilinear/trilinear, packed/strided mips, CLAMP_TO_EDGE/REPEAT/MIRRORED_REPEAT/CLAMP_TO_BORDER (transparent/opaque black/opaque white), exact Q16.16 weights, exact integer BC decode, RGBA8 UINT/SINT nearest fetch/sample (raw 32-bit lanes), warp-uniform 48-byte descriptor, host-visible counters and `TMU_CTL` invalidate. G6.6e adds depth compare (all eight `VkCompareOp`s, R8/R16/D16/D32, nearest and 2×2 weighted-linear PCF, `OpImageSampleDref*`, border interaction) and bounded anisotropy (`maxAnisotropy` 1/2/4, 1/2/4 filtered taps; compare+aniso rejected). G6.6f adds implicit LOD: `TEX.GRAD` carries the four UV derivatives, the TMU computes `rho = max(|ddx_u|·w, |ddx_v|·h, |ddy_u|·w, |ddy_v|·h)` and a piecewise-linear `log2`, adds the Q4.4 `mipLodBias`, applies the integer-quantized `[minLod, maxLod]` clamp, and selects the mip pair/trilinear weight. G6.6i added major-axis anisotropy; G6.6o replaces it with bounded rotated elliptical filtering: `TEX.GRAD` forms the signed 2x2 derivative covariance, rotates taps along the major eigenvector (Q16.16 cos/sin), selects implicit LOD from the minor footprint length, and chooses 1/2/4/8 taps from squared-eigenvalue tiers capped by the sampler maximum (`maxAnisotropy`/`maxSamplerAnisotropy` 1..8; 8 sub-samples/32 raw bilinear taps per mip at most), while `TEX`/`TXL` retain the fixed U-axis maximum extended to odd-sixteenth 8-tap offsets and non-anisotropic `TEX.GRAD` keeps the original L-infinity LOD. G6.6p adds bounded 3D/volume U/V/W anisotropy (optional `rc` W-gradient pair, capped UV×W sub-samples, `min(uvMinor,wLen)` LOD) and shadow-compare anisotropy on 2D/array/cube/cube-array/volume depth formats; integer/BC/TLD anisotropy, compare on colour, depth without compare, compare with TLD/TXL, legacy cube-compare `TEX.GRAD` without `rc` and non-cube `TEX.CUBE` reject code 1 loudly. G6.6h adds bounded ASTC LDR 2D decompression (ASTC 4x4/6x6/8x8 UNORM/sRGB, 16-byte blocks, full-level copies, void-extent, 1/2 partitions, dual-plane, all 12 weight ranges, LDR endpoint modes 0/1/4/5/6/8/9/10/12/13) with one exact integer contract shared by the RTL TMU (`AstcDecode.scala`), Python emulator and RefBackend; out-of-subset HDR modes, 3/4 partitions, illegal/reserved/void-extent errors and unsupported footprints fault with code 1 / are rejected loudly, and `texture_astc_host`/`texture_astc_rtl` plus `tests/tmu` and `run_tex_sim.py` compare ASTC bit-for-bit. G6.6g exposes `VK_FORMAT_R8G8B8A8_UINT/SINT` sampled/transfer images to Vulkan: SPIR-V `usampler2D`/`isampler2D` `texelFetch` (`OpImageFetch`) and explicit Lod 0 nearest (`OpImageSampleExplicitLod`) lower to `TLD`/`TEX` with raw `uvec4`/`ivec4` results (no float conversion; 8-bit channels zero/sign-extended), while linear filtering, mip/trilinear flags, TXL/TEX.GRAD, implicit LOD, compare/anisotropy, non-integer border colours and mismatched shader/view format classes are rejected loudly; R8/RG8 integer formats remain rejected. The Vulkan surface also accepts RGBA8 UNORM/sRGB, BC1..BC5 and shadow sampled/transfer images, reporting `maxSamplerAnisotropy=4`/`maxSamplerLodBias=8`; a derivative-less implicit coordinate and 4×/8× MSAA derivatives are rejected. `tests/tmu` covers sampling/mips/trilinear/sRGB/BC/ASTC/address modes/compare/aniso/cache/integer; raw `tex_sample.s`/`tex_mip.s`/`tex_dref.s`/`tex_grad.s` compare against the fixed-point model. **G6.6j** adds bounded 2D array textures: `vkCreateImage` accepts `arrayLayers` 1..64 for sampled/transfer-only 1× images of the existing sampled formats (RGBA8 UNORM/sRGB/UINT/SINT, BC1..BC5, bounded ASTC LDR 4x4/6x6/8x8, R8/R16/D16/D32 shadow), with a documented tightly packed layer-major layout (each layer's complete mip ladder, `vkGetImageSubresourceLayout` `arrayPitch = layer_size`), multi-layer `VkBufferImageCopy` upload/readback with `baseArrayLayer`/`layerCount`, and `VkImageViewType 2D_ARRAY` views (`baseArrayLayer`/`layerCount`; cube/cube-array/1D/3D images and image views, `CUBE_COMPATIBLE` and `2D_ARRAY_COMPATIBLE` flags, multisample arrays, array attachments/storage images, partial-mip 2D_ARRAY views, and shader/view type mismatches are rejected loudly). SPIR-V `OpTypeImage` Arrayed=1 lowers `sampler2DArray`/`usampler2DArray`/`isampler2DArray`/`sampler2DArrayShadow` vec3/ivec3/vec4 coordinates to additive `ra+7` layer operands in the 48-byte TEX descriptor (`flags` bit7 arrayed + layer count in the `MIP_COUNT` high 16 bits; non-arrayed 2D encodings unchanged). The RTL TMU, Python emulator, RefBackend and TMU testbench share the exact layer selection `floor(x+0.5)` for normalized sampling, signed integer layer for TLD, layer-major mip base addressing for every format (including BC/ASTC block rows and 1/2/4-byte integer/shadow texels), no cross-layer filtering, and deterministic code-3 faults for out-of-range/NaN/inf layers. Evidence: `texture_array_host` (transfer/layout/mip staging, subset view, integer array fetch, nearest/linear/trilinear pixel checks, negative matrix), `texture_array_rtl` (RefBackend vs RTL byte-exact 16×16 nearest/linear/trilinear + array-fetch compute), `run_tex_sim.py` array differential (RGBA8/BC/ASTC/int/shadow, border/repeat/mips/TEX.GRAD/anisotropy/layer faults) and `tests/tmu` array cases. **G6.6k** adds bounded cube/cube-array textures: cube-compatible 1× sampled/transfer images with 6..60 face layers in multiples of 6 (`maxImageDimensionCube=4096`), 2D face/2D_ARRAY/CUBE/CUBE_ARRAY views (base/layer face-range checks, 6-layer cube views, 6*N cube arrays, full mip range), `samplerCube`/`usamplerCube`/`isamplerCube`/`samplerCubeArray`/... and explicit-Lod0 shadow variants, vec3/vec4 direction coordinates lowered to cube intrinsics (+ `ra+6` z, `ra+7` cube index), descriptor flag bit 27, and a shared exact face mapping (magnitude `floor(min(|c|,64)*65536)`, signed two's-complement sc/tc, ties X->Y->Z, face table, Q16.16 `sQ=floor(((ma+sc)*32768)/ma)`, layer `face+cubeIndex*6`) with deterministic code-3 faults for zero/NaN directions and out-of-range cube indices and bounded cube TLD gather taps and code-1 rejection for cube compare `TEX.GRAD` without `rc`/bad layer counts. G6.6n makes cube filtering seamless across face edges within the same cube (square faces; non-square descriptors fault code 1, cube-array taps stay on the same cube), cube shadows are explicit-Lod0 only, implicit cube LOD uses the bounded x/y derivative contract, and cube/cube-array attachments/storage/MSAA/combined flags/3D remain rejected loudly. G6.6o adds implicit-LOD cube/cube-array shadow compare through class-5 `TEX.CUBE` opcode 9 (direction x/y, gradients, z, layer/index, compare reference in `rc`) with seamless cross-face compare taps; legacy cube compare `TEX.GRAD` without `rc` remains rejected code 1. Evidence: `texture_cube_host` (limits/format queries, layout/transfer/readback, subset views, six-face direction field + edge coverage, nearest/linear/explicit-Lod/cube-array/shadow pixel checks, implicit-LOD cube shadow pixel check, negative matrix), `texture_cube_rtl` (RefBackend vs RTL byte differences across seven 16×16 draws), `run_tex_sim.py` cube differential including `tex_cube_shadow.s` (RGBA8/BC/ASTC/int/shadow, six faces/edges/corners/ties, cube arrays, TEX/TXL/TEX.GRAD/TEX.CUBE, faults) and `tests/tmu` cube cases. **G6.6l** adds bounded 3D volumes: `VK_IMAGE_TYPE_3D` images with `extent.depth` 1..256 and `arrayLayers=1`, 1x sampled/transfer-only, `VK_IMAGE_VIEW_TYPE_3D` views, and `sampler3D`/`usampler3D`/`isampler3D` sampling/fetch. The supported volume formats are uncompressed `R8G8B8A8_UNORM`, `R8G8B8A8_SRGB`, `R8G8B8A8_UINT`, `R8G8B8A8_SINT` plus the scalar shadow formats `R8_UNORM`, `R16_UNORM`, `D16_UNORM`, `D32_SFLOAT`; compressed BC/ASTC volumes, numeric/other formats, 3D attachments/storage/MSAA/arrays, cube-2D-array compatibility flags, and non-3D views on 3D images (or 3D views on 2D images) are rejected loudly. Each mip level packs `depth_i=max(1,depth>>i)` tightly packed z-slices of `pitch_i*rows_i` bytes; `vkGetImageSubresourceLayout` reports `offset` (mip base), `rowPitch`, `depthPitch = slice_size`, `size = slice_size*depth_i`, `arrayPitch = 0`; copies support `imageOffset.z`/`imageExtent.depth` (with `baseArrayLayer=0`, `layerCount=1`) and dense or `bufferRowLength`/`bufferImageHeight`-padded slices. The 48-byte TEX descriptor adds flag bit 28 (volume), W address mode in bits 29..30, base depth in `MIP_COUNT` bits 16..31, and the per-lane normalized W / signed TLD z coordinate in `ra+7` (preserving all 2D/array/cube encodings). The RTL TMU, Python emulator, RefBackend and TMU testbench share the exact contract: Q16.16 W with the same clamp/repeat/mirror/border transform as U/V; nearest selects one texel; linear performs exact bilinear U/V per slice for the two clamped z slices and blends the two 8-bit results by the Q16.16 W fraction with round-to-nearest (8 taps); mip depth halves with each level; integer formats stay nearest-only with raw `uvec4`/`ivec4`; `TEX.GRAD` uses the existing U/V derivative contract (the W derivative is outside the AISA operand block); 3D anisotropy and compressed 3D fault code 1; out-of-range TLD z faults code 3 deterministically; `CLAMP_TO_BORDER` in W returns the border colour. 3D shadow R8/R16/D16/D32 compare is implemented in the shared TMU/emulator/RefBackend and compiler Dref intrinsics (explicit/implicit), but GLSL 450 has no `sampler3DShadow` spelling, so the Vulkan surface verifies volume format layout/transfer while compare sampling is exercised by the raw differential and TMU bench. Evidence: `texture_volume_host` (limits/format queries, layout/transfer/readback, dense/padded z-slice copies, four shadow-format transfers, per-slice nearest/linear/trilinear + explicit-Lod draws, integer `texelFetch`/Lod-0 compute, negative create/view/copy matrix), `texture_volume_rtl` (RefBackend vs RTL 0/6,144 byte differences), `run_tex_sim.py` volume differential (148 positive/72 fault cases overall, 0 word mismatches; volume section 41,876 cycles), and `tests/tmu` volume cases. **G6.6n** makes cube filtering seamless across face edges within the same cube (square faces, non-square descriptors fault code 1; cube-array taps stay on one cube) with the shared exact tap mapping in RTL/emulator/RefBackend/TMU bench, pinned by edge/corner/cube-array/trilinear/compare expected blends and non-square/compare+anisotropy loud faults; evidence: `tests/tmu` 18,813 cycles, raw cube differential 149 positive/74 fault cases exact (358,194 cycles), `texture_cube_host` and focused 7/7 host rows. **G6.6r** adds bounded explicit-Grad/nonzero-Lod lowering (`textureGrad` -> `TEX.GRAD`, `textureLod` -> `TXL`; Dref Lod 0/Grad only, compare+TXL rejected loudly), patched-SPIR-V 3D shadow compare draws on the ICD RefBackend/RTL (Dim=3D Depth=1 implicit and explicit Lod 0; GLSL 450 `sampler3DShadow` spelling still absent), and all 14 standard 2D ASTC LDR footprints (4x4..12x12 UNORM/sRGB, padded partial edge blocks, separate `Dw`/`Dh` infill scaling); **G6.6r.2** extends the shared exact decoder to 1..3 partitions, eight non-standard footprints (descriptor IDs 44..59, 60..63 reserved), an opt-in bounded HDR-profile-to-UNORM8 path (even-ASTC descriptor flag bit31; endpoint modes 2/3/7/11/14/15 + HDR void extent; not an RGBA16F/float surface; HDR block without bit31 faults code 1) and bounded block-aligned partial ASTC buffer/image copies with padded edges; 4 partitions, reserved footprints, compressed 3D volumes and HDR formats without the opt-in flag reject loudly. Still open: anisotropy beyond the bounded 1/2/4/8-tap rotated-ellipse/3D budget, 3D shadow compare GLSL spelling, full RGBA16F/4-partition ASTC and compressed 3D-volume breadth, R8/RG8 integer formats, integer render targets/storage images, multisample-array images, compressed 3D volumes, physical 4 TMUs/SM sampler replication (opt-in G6.6s four-slice requester contexts share one sampler/cache), shared L0/instruction cache, MMU-translated texture addresses and sRGB render targets. |
| G6.7 | Geometry/tessellation: a documented compute-based staging step first; a hardware tessellator only if measured necessary. | Staging pipeline + tests. | **Partial (compute staging landed):** [`geometry-staging.md`](geometry-staging.md) defines the contract: a compute shader expands control data into device vertex/index buffers, a buffer barrier orders the writes, and a normal indexed draw consumes them on both RefBackend and the RTL SimBackend (`geometry_staging_host`, `geometry_staging_rtl`; 6,528-byte dump byte-exact, dispatch 11,241 cycles + barrier 0 + staged draw 53,012 vs direct draw 53,012 on RTL, 2,464 staged bytes + 2,432 draw-read bytes). `geometryShader`/`tessellationShader` remain `false`; pipelines with geometry/tessellation stages fail loudly, `pTessellationState` without tessellation stages is ignored per Vulkan, while plain adjacency topologies are accepted without a geometry stage; the explicit Batch-14 X3 measurement/decision and Batch-15 residual closure are in [`geometry-staging.md`](geometry-staging.md). No hardware GS/TS exists; the bounded hardware proposal, prerequisites (adjacency/instancing) and evidence gate are in that document. |
| G6-res15 | Batch-15 residual graphics full-pipeline state breadth and geometry decision closure: dynamic stencil test/op/masks/reference, depth bounds, constant depth bias/enable, primitive topology/restart, vertex binding stride and viewport/scissor-with-count; explicit geometry/tessellation deferral closure | ICD/RefBackend/RTL differential and loud negative matrix | **Landed (bounded core Vulkan 1.3 dynamic state via the existing per-draw snapshot; no RTL/Scala/ISA/MMIO/block-ABI change).** `sw/vulkan/src/icd/icd.cpp` accepts the additional dynamic states, validates setters/effective state and applies them to both RefBackend and `execute_rtl_draw` through the existing `Cmd::graphics` snapshot: stencil face masks are bounded to `FRONT_AND_BACK` (single shared ROP state), stencil ops/tests/masks/reference drive the real ROP path; depth bounds and constant-only depth bias (slope/clamp must be 0) map to existing ROP fields; primitive topology switches among the ten supported list/strip/fan/point/line/adjacency topologies with restart restricted to strips; `vkCmdBindVertexBuffers2` supplies dynamic binding strides (`pSizes` rejected, stride `1..2048` and attribute-range checked); `vkCmdSetViewportWithCount`/`vkCmdSetScissorWithCount` accept exactly one slot. Missing/duplicate/invalid states and unsupported combinations (patch topology, non-strip restart, point/line MSAA, missing attributes, stencil without D24S8/D32S8, depth bounds without depth) reject loudly with no partial draw. Geometry/tessellation remains explicitly deferred: `geometryShader`/`tessellationShader` false, GS/TS stages and dynamic patch topology rejected, non-null `pTessellationState` without tessellation stages ignored per Vulkan, plain adjacency accepted, compute-staging retained (no hardware GS/TS claim). Evidence: `test_dynamic_state` host/RefBackend and RTL SimBackend positive pixel/depth/stencil draws plus negative matrix; `geometry_staging_host`; `validation_matrix_host`; detailed per-slice evidence, commands, default-contract proof and honest gaps are in [`06-verification.md`](06-verification.md). |
| G6.5j | Opt-in wide ROP throughput profile and MSAA mask/ROP pipeline optimization: config + env build knob default OFF, deterministic dual/pair/quad ordering/collision handling, host evidence windows, model/raw differentials. | `AuroraConfig.ropWide`, `AURORA_ROP_WIDE=1`, `ROP_WIDE_*` pair window `0x1ed8..0x1efc`, `ROP_WIDE2_*` quad window `0x20e0..0x20fc`, `ROP_WIDE3_*` early-Z window `0x2660..0x2684`, `ROP_WIDE4_*` 4× MSAA early-Z/Hi-Z grouping window `0x2720..0x274c`, G6.5j.4b `AuroraConfig.ropAtom`/`AURORA_ROP_ATOM=1`/`ROP_ATOM_*` atomic colour RMW window `0x2540..0x258c`, ROP pair/quad/early-Z/MSAA-Hi-Z/atomic paths + mask skip, tests/docs. | **Partial bounded increment (G6.5j continuation + G6.5j.3 + G6.5j.4a + G6.5j.4b):** opt-in dual-lane 1x normal fragment pair path, 4-lane quad normal-fragment path with pair-/quad-local depth/stencil/colour line buffers and exact same-pixel/same-line RMW ordering, the G6.5j.3 bounded 2/4-lane wide early-Z pairing path (1x non-Hi-Z early-Z groups: unique depth/optional-stencil line reads once, one-cycle invariant test, exact in-order survivor compaction, odd-tail/out-of-range serial fallback and fallback for Hi-Z/MSAA/clear/resolve/non-early-Z jobs), and the G6.5j.4a bounded 2/4-lane 4× MSAA early-Z/Hi-Z grouping path (unique active depth/optional-stencil line reads once, lane-ordered conservative Hi-Z tile skips with exact masks/counters, per-sample test and both-line survivor compaction in exact order, strict serial fallback for clear/resolve/MRT/8×/tails/out-of-range), and the G6.5j.4b bounded per-fragment atomic colour RMW path (opt-in `ROP_ATOM_*` window, RGBA8_UINT/R32_UINT ADD/MIN/MAX/AND/OR/XOR/EXCH/CAS with byte masks/CAS compare, 4-fragment line-buffered group forwarding in exact serial pixel order, strict serial atomic tails/depth-stencil/out-of-range groups and existing serial fallback for non-integer formats/MSAA/clear/resolve/MRT/alpha, loud reserved mode/format/op/bit fault 3; default ROP ABI stays 134 ports); default remains serial/byte/cycle/ABI-unchanged. Full 4–8 px/cycle throughput, wide normal MSAA/MRT pairing, non-integer atomic formats and any Vulkan attachment-atomic API remain open. Evidence: opt-in standalone benches byte-exact directed+seeded-random and pair/quad/early-Z/MSAA-Hi-Z/atomic counters; details in docs/06 §9 and docs/perf §3.19. |
| G6.8 | Graphics on the RTL path from the ICD/`SimBackend`; remove host-reference graphics from the supported claim. | ICD/backend changes. | **Partial:** triangle/cube/textured-cube at 64×64 run on RTL through the loader (`demo_triangle_rtl`, `demo_cube_rtl`, `demo_textured_cube_rtl`), `texture_sampling_sim` executes TEX/TLD on the RTL TMU, and `msaa_pipeline_rtl` runs 4×/8× MSAA through the RTL rasterizer/ROP. This increment exposes ROP v2 from `vkCmdDraw`: RGBA8/RGB10A2/sRGB/RGBA16 colour, D24S8/D32S8 depth+stencil, all eight depth compares, nine blend modes, per-channel masks and ROP fast clear for render-pass/explicit clears (`rop_v2_host`, `rop_v2_rtl`). Storage-buffer descriptor arrays also execute here; buffer device address stays RefBackend-only because the RTL AISA subset has no 64-bit ALU. Core indirect draw/indexed-draw/dispatch and the bounded `VK_KHR_draw_indirect_count` forms now feed the same direct path (`indirect_host`, `indirect_compute_host`, `indirect_rtl`); the argument block is read from the UMA image by host glue at submit time because the RTL CP has no indirect fetch. G6.9 MRT is also exposed from `vkCmdDraw` for render passes: 1–4 colour attachments (RGBA8/RGB10A2/sRGB per target), shared optional depth, per-attachment load/store/clear, and per-attachment blend enable/mode/write mask from `VkPipelineColorBlendAttachmentState` (`mrt_host`, `mrt_rtl`). G6.12 additionally allows MRT with 4x/8x MSAA for 1–4 colour targets (including mixed non-RGBA8 formats, RGBA16 target 0 only) sharing D24/D24S8/D32/D32S8 depth, per-target per-sample blend/mask and per-attachment resolves (`mrt_msaa_host`, `mrt_msaa_rtl`); dynamic rendering exposes the same 1–4 colour + optional D32 attachment and MSAA MRT paths (`dynamic_rendering_mrt_host`, `dynamic_rendering_mrt_rtl`), while MSAA colour breadth (including non-RGBA8 formats and mixed-format MRT) and bounded depth/stencil resolve attachments/dynamic depth resolve are supported by G6.5c (MSAA stencil and fast clear are supported by G6.5b). G6.9c conditional rendering also runs through this ICD/SimBackend path: `vkCmdBegin/EndConditionalRenderingEXT` map to CP `COND_BEGIN`/`COND_END`, the CP decides run/skip from device memory, and skipped draws are never submitted to the RTL rasterizer/FS/ROP while fences/head/queries progress (`conditional_host`, `conditional_rtl` compare dumps byte-for-byte). Bounded 2-D/3-D compute dispatch and the full invocation builtin set execute through this same ICD/SimBackend path (`dispatch3d_host`, `dispatch3d_rtl`), including indirect 2-D/3-D dispatch and loud rejection of zero/over-limit/overflow shapes. Geometry and removing the host-reference claim remain. |
| G6.9 | Vulkan 1.3 dynamic rendering and query pools through the same ICD/backend path. | ICD + RTL CP `TIMESTAMP`/`QUERY_BEGIN`/`QUERY_END` + ROP 64-bit query counter; host and RTL tests. | **Partial:** `vkCmdBeginRendering`/`vkCmdEndRendering` map `VkRenderingInfo` (1–4 colour attachments + optional shared D32/D24S8/D32S8 depth, per-attachment clear/load/store and blend/mask, fragment outputs 0..3, full-extent render area, 1× or 4×/8× MSAA MRT) onto the existing render-pass attachment machinery; `VkPipelineRenderingCreateInfo` pipelines are checked for per-attachment colour/depth/stencil format and sample-count compatibility at draw time (combined depth formats require matching `stencilAttachmentFormat`). G6.9f adds all-or-none per-attachment 1× AVERAGE dynamic colour resolves (`resolveMode`/`resolveImageView`/`resolveImageLayout`) and combined D24S8/D32S8 dynamic depth/stencil attachments (matching `pStencilAttachment` same view/layout) with bounded depth/stencil resolve modes (`SAMPLE_ZERO`/`AVERAGE`/`MIN`/`MAX` depth, `SAMPLE_ZERO`/`MIN`/`MAX` stencil, one shared resolve view when both aspects resolve). Dynamic-rendering secondary execution/suspend-resume, partial/unmatched colour or depth/stencil resolves, mismatched resolve views, stencil `AVERAGE` and secondary-target RGBA16 paths stay rejected loudly. Timestamp query pools create/reset/read 64-bit results; on `AURORA_VK_BACKEND=sim` each timestamp is a real CP `TIMESTAMP` command writing the model clock, on RefBackend it is the host steady clock. **G6.9b occlusion queries:** `VK_QUERY_TYPE_OCCLUSION` pools (any count), `vkCmdBeginQuery`/`vkCmdEndQuery` inside or outside render passes/dynamic rendering (but not spanning them, nested, mismatched, end-without-begin, active at `vkEndCommandBuffer`, or in secondary buffers), `VK_QUERY_CONTROL_PRECISE_BIT` (`occlusionQueryPrecise=TRUE`), reset, 32/64-bit results with availability/WAIT/PARTIAL, exact passed-fragment (1x) or passed-sample (4x/8x) counting including discard exclusion, no-depth draws, multi-draw accumulation, early-Z/Hi-Z exclusion, and a real GPU path: CP `QUERY_BEGIN` (zero result + active range, CP-VM translated) / `QUERY_END`, final ROP job adds its count with 32→64-bit carry in device memory (early-Z pass never increments), SimBackend maps begin/end to CP commands, RefBackend uses its exact host counter. **G6.9c conditional rendering:** `VK_EXT_conditional_rendering` (spec version 2; `conditionalRendering=TRUE`, `inheritedConditionalRendering=FALSE`) with a 32-bit device-memory predicate buffer/offset, nonzero runs / zero skips, and `VK_CONDITIONAL_RENDERING_INVERTED_BIT_EXT` flipping the test; `vkCmdBeginConditionalRenderingEXT`/`vkCmdEndConditionalRenderingEXT` may be used inside or outside render passes/dynamic rendering but cannot span either boundary, be nested, end without begin, or remain active at `vkEndCommandBuffer`; secondary inheritance and 64-bit/compare-op predicates are not implemented. Conditional skip covers draws (direct/indirect/indexed), dispatches (direct/indirect), copies, fills, updates, resolves and clears; barriers, query commands, timestamp/copy operations and fences still execute, so a skipped draw launches no VS/raster/FS/ROP and cannot increment an active occlusion query while the submission fence/head still advance. `vkCmdCopyQueryPoolResults` copies bounded 32/64-bit query results (availability/WAIT/PARTIAL flags) into a device buffer so a previous occlusion-query ROP result gates a later conditional draw; the end-to-end test covers predicate 0/1, invert, skipped/executed queries, query-result-on/off, conditional compute dispatch and validation. GPU path: CP `COND_BEGIN` (payload u64 predicate address, flags bit2 inverted) reads the 32-bit word through the CP memory master/CP-VM, evaluates run/skip, skips following `DISPATCH`/`DRAW` units without descriptor fetch or engine launch until `COND_END` while fences/queries/head retire; invalid/misaligned predicates fault `0x54`, CP-VM translation faults `0x53`, and per-context state is exposed at `CP_CTX_COND`; packet-ring opcodes add `COND_BEGIN`/`COND_END` (bitmap `0x1fe7`). SimBackend maps begin/end to real CP conditional commands; RefBackend evaluates the same device-memory word. Pipeline-statistics pools remain rejected; 64-bit/compare-op conditional forms, secondary conditional inheritance, `vkCmdWriteTimestamp2` and `vkCmdWaitEvents2` remain open. Evidence: `dynamic_rendering_host`, `dynamic_rendering_mrt_host`, `dynamic_rendering_resolve_host`, `queries_host`, `occlusion_host`, `conditional_host`, `dynamic_rendering_rtl`, `dynamic_rendering_mrt_rtl`, `dynamic_rendering_resolve_rtl`, `queries_rtl`, `occlusion_rtl`, `conditional_rtl`, CP packet conditional phase in `tests/cp/run_pkt.sh`, raw ROP query accumulation in `tests/rop/run_rop.py`, and the dynamic-rendering/timestamp/occlusion/conditional validation matrices. |
| G6.9g | Render-pass secondary command buffers, multi-subpass and input attachments. | ICD/RefBackend/RTL differential + strict validation; no new RTL hardware command or MMIO window. | **Landed (bounded render-pass secondary command buffers + G6.9g.2 multi-subpass/input/preserve breadth):** allocation at `VK_COMMAND_BUFFER_LEVEL_SECONDARY`, `vkCmdBeginCommandBuffer` inheritance validation (valid same-device render pass, subpass 0..N-1, matching framebuffer or null, no pNext/query inheritance), draw-only recording (graphics-state binds + direct/indexed/indirect draws for the inherited render pass/subpass), `vkCmdBeginRenderPass(..., VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS)` + `vkCmdExecuteCommands` with null-framebuffer resolution, inline/secondary byte-exact 1× colour/depth and 4× MSAA colour/depth/resolve output. G6.9g.2 adds 1..4 subpasses (`vkCmdNextSubpass`/`vkCmdNextSubpass2`), per-subpass colour/depth references, last-subpass resolves, preserve attachment lists, bounded ordered subpass dependencies (`VK_DEPENDENCY_BY_REGION_BIT` accepted; invalid/backwards/flagged rejected), and 1× RGBA8_UNORM input-attachment sampling (`VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT`, `subpassInput`/`OpImageRead` -> exact per-pixel `TLD` fetch; read-only descriptor view must match the active subpass slot) with per-subpass secondary command buffers and byte-identical inline/secondary + RefBackend/RTL output (`multi_subpass_host` 0.26 s; `multi_subpass_rtl` PASS 399.25 s, 8 dumps/1,024 B, 0 colour byte differences and depth within 1 24-bit step, 4 RTL draws at 32 fragments). Strict validation rejects >4 subpasses, zero/duplicate colour refs, bad/overlapping/MSAA/non-RGBA8/not-earlier inputs, bad preserve/dependency/resolve forms, wrong subpass/input-index/pipeline-layout and mismatched input descriptors, nested/direct-queue-submit/unended/other-subpass execute, inline draws under secondary contents, active query/conditional contexts, and unsupported commands in secondaries. Still loudly rejected: dynamic-rendering secondary execution, suspend/resume, secondary query/conditional inheritance, >4 subpasses and MSAA/multi-subpass input breadth beyond 1× RGBA8_UNORM. Evidence: `secondary_commands_host` 0.13 s; `secondary_commands_rtl` PASS PASS 701.78 s (fresh; 711.16 s original): 10 dumps (2,816 B), 8 RTL draws, inline==secondary byte-identical on each backend, RefBackend-vs-RTL 0 colour/resolve byte differences and depth within one 24-bit step, and the updated five-subpass/overlapping-input-attachment negative matrix; default inline/single-subpass pixels, smoke/G3 cycles and MMIO windows unchanged (no new RTL command/window). |

**Host texture increment (G6.6 partial).** `VK_IMAGE_USAGE_SAMPLED_BIT`,
`VkImageView`, `VkSampler` (nearest/linear, clamp/repeat/mirror/border),
combined image samplers, `vkCmdCopyBufferToImage` and validated layout
transitions are implemented in `sw/vulkan`. `OpImageSampleImplicitLod`/
`OpImageFetch` lower to class-5 `TEX`/`TLD`; the RefBackend executes them as
the texture unit with perspective-correct UV supplied by the software
rasterizer. The G6.6c increment adds `R8G8B8A8_SRGB` sampled/transfer images
and a packed mip ladder (1..13 levels, per-level copies, view ranges and
barriers), with nearest-mip or trilinear sampling selected by `mipmapMode` and
a fixed `mipLodBias`. The G6.6d increment adds BC1/BC2/BC3 UNORM/SRGB and
BC4/BC5 UNORM sampled/transfer images (full-mip compressed copies, exact
RGBA8 decode before filtering), MIRRORED_REPEAT, CLAMP_TO_BORDER
(transparent/opaque black/opaque white) and integer-format/flag validation.
Limits: no derivative-based implicit LOD (the shader can compute `dFdx`/`dFdy`,
but the TMU uses the fixed LOD/bias), sRGB is decoded after 8-bit filtering and
is not a render-target
format, bounded 2D array images up to 64 layers and bounded cube/cube-array
images up to 60 face layers with seamless cross-face filtering within one cube
(3D/multisample arrays remain rejected; non-square cube faces reject code 1),
no separate samplers, a
bounded G6.6o/G6.6p rotated elliptical anisotropy contract (derivative
covariance eigenvector rotation, minor-axis LOD, 1/2/4/8 taps; `TEX`/`TXL`
keep the fixed U-axis maximum extended to 8 taps; 3D volumes add U/V/W
derivative footprint, capped UV×W sub-sample budgets and compare+anisotropy
with per-tap compare/PCF), all 14 standard 2D ASTC LDR footprints (4x4..12x12
UNORM/sRGB with padded partial-edge blocks and exact shared integer decode)
plus G6.6r.2 bounded 3-partition LDR, eight non-standard footprints (internal
format IDs 44..59), opt-in bounded HDR-profile-to-UNORM8 blocks (even-ASTC
flag bit31; not RGBA16F) and block-aligned/padded partial ASTC copies; G6.6r.3
adds generic four-partition decode (shared or class/M CEM, 4-way hash52
selector, <=18 endpoint integers; dual-plane four-partition and >18-endpoint
blocks stay loud), while HDR without bit31, Vulkan SFLOAT/RGBA16F formats,
reserved IDs 60..63 and compressed 3D volumes remain rejected/fault loudly,
and G6.6r explicit Grad/nonzero-Lod lowering
(`textureGrad` -> `TEX.GRAD`, float `textureLod` -> `TXL`; Dref Lod 0/Grad
only, compare+TXL rejected) with 3D shadow compare exercised on the ICD
RefBackend/RTL through patched-SPIR-V Dim=3D Dref fixtures (the GLSL
`sampler3DShadow` spelling remains absent). G6.6g exposes Vulkan RGBA8 UINT/SINT
sampled images (`usampler2D`/`isampler2D`, `texelFetch` and explicit Lod 0
nearest) with raw `uvec4`/`ivec4` words and no implicit LOD or filtering on
integer formats; R8/RG8 integer formats, integer render targets and integer
storage images remain rejected. On `AURORA_VK_BACKEND=sim` the same
Vulkan surface now reaches the RTL TMU; unsupported class-5 ops and sampler
features still fail loudly. Evidence: `texture_sampling` (host) and
`demo_textured_cube` (512×512, 106414/106414 covered pixels matching the CPU
reference); `texture_sampling_sim` and `demo_textured_cube_rtl` at 64×64 run
the same shaders on the RTL TMU. The fixed-point contract is the normative
comparator (`tests/tmu`, `tests/run_tex_sim.py`); the float reference is only
allowed a one-LSB difference on bilinear edges.

**RTL raster-rule + quad/perspective/depth increment (G6.2 evidence).**
`python3 -m unittest tests.test_rasterizer_model` passes 41 tests (and
`tests.test_primitive_assembler_model` 10), including top-left ownership in
both windings, 2×2 partial-quad masks at box/viewport/scissor edges, a seeded
60-quad shared-edge corpus (no double-owned pixel), 80 random scissor
intersections, a seeded perspective-interpolation corpus checked against a
double-precision formula, a depth-gradient corpus, and a second Q8.24 block
with smooth/noperspective slot arithmetic. `tests/graphics/run_assembler.py`
runs 23 directed `A` jobs in 22,403 assemble + 80,574 raster cycles (2,705
fragments); the shared diagonal emits 136+120 fragments with an empty
intersection and a 256/256 union, subrect / negative / empty scissors emit
88 / 44 / 0 fragments, and the perspective cases (112 / 150 / 81 fragments)
plus the two-block cases (`persp_attrs2` 112, `persp_attrs2_clip` 102,
`persp_nopersp` 112, `persp_attrs2_nopersp` 112) match every 64-byte field:
x, y, RTL-interpolated depth, flat payload, interpolated 1/w, primitive id and
both Q8.24 attribute blocks, all word-exact against the Python model.

The Vulkan/ICD `perspective_rtl` row draws a triangle with per-vertex
1/w = 1, 1/2, 1/4 and a different four-component varying at each vertex:
1,128/1,128 interior pixels match the double-precision CPU reference on both
backends, depth is 0.5 everywhere, and RefBackend vs RTL has 0 byte
differences. The RTL draw took raster 10,177 (assembler+raster) / FS 74,729 /
ROP 48,085 cycles with 1,128/1,128 fragments passing. The new
`perspective2_rtl` row adds a second (noperspective) varying and a sloped
depth (NDC z = 0.2/0.4/0.5333): 1,128/1,128 interior pixels match, depth has
0 mismatches, RefBackend vs RTL is byte-exact, and the RTL draw takes raster
10,177 / FS 76,777 / ROP 48,085 cycles. `raster_rules_rtl` still draws the
diagonal quad and two scissor cases for both windings (2,304/2,304, 256/256
and 256/256 covered pixels, 0 differences). At 64×64 the cube remains
byte-exact (1,663 fragments, 0 reference and 0 depth mismatches) and the
triangle is byte-exact at 1,352 fragments. The six requested graphics CTest
rows (`assembler_rtl`, `perspective_rtl`, `perspective2_rtl`,
`demo_triangle_rtl`, `demo_cube_rtl`, `raster_rules_rtl`) pass 6/6.
`run_triangle.py` (raw `R` path) remains pixel-exact at 128×128: the single
triangle emits 5,832 fragments with raster 48,105 / FS 220,146 / ROP 154,581
cycles, and the depth/blend demo emits 6,382 fragments with 5,832 depth-passed
and raster 52,201 / FS 240,626 / ROP 239,573 cycles; every colour pixel and
all 16,384 depth words match the models.

**G6.1b strip/fan + indexed input assembly (evidence).** The directed
`assembler_rtl` row is now 31 `A` jobs (29,637 assemble + 115,278 raster
cycles, 4,663 fragments): it adds a shared-vertex strip (both provoking
vertices), a culled strip, a fan, and UINT16/UINT32 indexed lists plus an
indexed strip and a `vertexOffset` fan. Packed records, transformed vertices
and fragments stay word-exact. `indexed_rtl` runs four shared-vertex draws
(UINT16/UINT32 lists with non-zero `firstIndex`, a strip, and a
`vertexOffset` fan) on both backends: 912/912/912/1364 covered pixels and 0
RefBackend-vs-RTL byte differences. The list/strip draws take vs 3,049 /
raster 9,135 / FS 32,745 / ROP 25,549 cycles; the fan takes raster 12,207 /
FS 48,105 / ROP 37,837. The negative matrix rejects primitive restart at
pipeline creation (adjacency is now accepted; see the G6.1 adjacency evidence
below), drops a draw with a missing/invalid index buffer, and fails the submit
for an out-of-range index. In the same run
`raster_rules_rtl` (1,204.5 s), `demo_triangle_rtl` (244.0 s) and
`demo_cube_rtl` (579.5 s) all PASS with unchanged list-path pixels.

**G6.1c indexed primitive restart (evidence).** The directed
`assembler_rtl` row adds UINT16/UINT32 restart strips (two shared-vertex
segments), degenerate/empty segments with a reset at the end, a segment-local
provoking-vertex case, and UINT16/UINT32 restart fans (including a trailing
reset). The row is now 40 cases, 38,081 assemble + 85,456 raster cycles and
6,989 fragments; packed records, transformed vertices and fragments remain
word-exact against `tests/test_primitive_assembler_model.py`; the test
asserts that the second strip segment restarts its winding parity and that
each fan segment uses its own first index as origin. `indexed_rtl` adds a
UINT16 restart strip and a UINT32 restart fan to the four existing draws and
requires byte-identical RefBackend-vs-RTL images (6 draws,
912/912/912/1364/912/1364 pixels, 0 differences); the restart strip takes
raster 16,299 / FS 64,489 / ROP 49,101 cycles and the restart fan raster
23,467 / FS 96,233 / ROP 73,677. Its negative matrix rejects restart on a triangle list (and adjacency lists)
while accepting strip restart (including adjacency strips). UINT8 indices stay
loudly rejected (no `VK_EXT_index_type_uint8`); the reset value is never
fetched as a vertex. The list/strip/fan and
UINT16/UINT32 non-restart paths are unchanged.


**G6.1 adjacency topologies (evidence).** `PrimitiveAssembler.scala` takes a
4-bit topology value and fetches the full adjacency window (4 vertices for
adjacency lines, 6 for adjacency triangles; `mainWinIdx` selects the Vulkan
main line slots 1,2 or triangle slots 0,2,4, with the odd triangle-strip
`p0,p2,p4` last-two swap), so the host staging range and RTL indexed fetch
validate adjacency-only vertices too. Directed `assembler_rtl` is now 69 cases
(64,999 assemble + 122,938 raster cycles, 8,415 fragments): the 9 new
adjacency cases cover all four topologies, shared indices, reordered
`firstIndex`/`vertexOffset`/`vertexBaseIndex`, last/first provoking payloads,
strip culling, segment-local restart and an out-of-range trailing adjacency
index that aborts with `assemble FAULT status=0x6` (main slots 0,2,4 valid,
slot 5 invalid). `adjacency_rtl` PASS in 711.41 s at 16×16: direct and indexed
draws of each adjacency topology produce images byte-identical to their base
topology on RefBackend and SimBackend (line list 23/23, line strip 20/20,
triangle list 66/66, triangle strip 45/45 covered pixels), and the two backends
have 0 byte differences across the 8,192-byte adjacency dump; all 16 RTL draws
take raster 1,953 cycles (FS 2,025/3,049/4,073, ROP 929/1,953 by topology).
The validation matrix rejects line-adjacency culling/MSAA, adjacency-list
restart and the out-of-range adjacency vertex, accepts triangle-adjacency
culling/MSAA and adjacency-strip restart, and rejects geometry/tessellation
stages (the pipeline contract is exactly vertex+fragment). The adjacency
`indexed_rtl` rerun (1,916.17 s), `primitives_rtl` (116.71 s) and
`demo_triangle_rtl` (381.69 s) remain green; the host CTest suite passes
33/33 relevant rows. Remaining gaps: no geometry shader and no tessellation
stage, hence adjacency with tessellation is unsupported; without a geometry
shader only the six-consecutive segment-local strip-adjacency window is
fetched (non-final geometry-shader `p_i` neighbor references `v[2i-2]`/
`v[2i+6]` are never consumed); `VK_EXT_provoking_vertex` remains.

**G6.10 instancing (evidence).** `vkCmdDraw` and `vkCmdDrawIndexed` now honour
`instanceCount` 1..64 and any non-overflowing `firstInstance`; the two indirect
forms feed the same path. The ICD parses
`VkPipelineVertexInputDivisorStateCreateInfoEXT` (same sType as KHR), fetches
per-instance attributes as `floor((firstInstance + i) / divisor) * stride`,
launches the vertex stage once per instance with `GRAPHICS_INSTANCE_INDEX`, and
stages contiguous per-instance output blocks. The RTL `PrimitiveAssembler`
loops over `ASM_INSTANCE_COUNT` blocks at `ASM_INSTANCE_STRIDE`, regenerates
list/strip/fan/indexed/restart primitives in instance-major order, and stamps a
global primitive id so the host glue recovers the instance. `instancing_rtl`
PASSes in 994.70 s: 9 draw cases, 147,456-byte RefBackend/RTL images with 0
differences. The RTL assembler emitted 1/3/4/4/3/3/3/3/3 triangle records for the
single/three/four-first2/four-divisor2/indexed/indirect cases (one per
instance); `three` took raster 2,034 / FS 8,169 / ROP 7,085 cycles and
`four_divisor2` raster 3,058 / FS 10,217 / ROP 9,133. The single-instance
regression is 1 triangle / 72 fragments (raster 1,010 / FS 4,073 / ROP 2,989),
direct==indirect for both list and indexed, the zero-instance and over-limit
draws leave the clear image unchanged, and divisor 33 / an overrunning
per-instance vec4 are rejected at pipeline creation. The advertised
`maxVertexAttribDivisor` is 32; the backend instance cap is 64 and the staged
instance-record cap is 1,048,576. Instancing with 4x/8x MSAA and divisors above
32 are not exercised; per-instance attributes are limited to the 16-byte
canonical record layout. The vertex stage is still launched once per instance
on the host (with `gl_InstanceIndex` as a launch constant); only triangle
generation is inside the RTL assembler. The transformed-original side output
(`ASM_TV_BASE`) covers instance 0 for an instanced draw, matching its
single-instance layout; the ICD does not consume it.
**RTL ROP v2 (G6.4) evidence.** `python3 tests/rop/run_rop.py` elaborates the
standalone ROP and runs 34 directed jobs plus a seeded randomised
differential over the whole contract: RGBA8
min/max/subtract/reverse-subtract/dst-alpha/one-minus-src-alpha with write
masks; RGB10A2 source-alpha and per-field masks; sRGB encode of all 256
8-bit codes and sRGB source-alpha; 64-bit RGBA16 source-alpha and
reverse-subtract with byte-pair masks; D24S8 stencil equal/incr, fail ops and
write masks; D32 depth with the separate u8 stencil buffer; and fast clears of
colour/depth/stencil including the D24S8 depth-only and stencil-only
preserve cases. Every per-job memory dump, `passed`, `fault`, `cleared` and
`clear_lines` value matches `tests/test_rop_model.py`; 500/500 random trials
(w=1..32, h=1..16, random formats/blends/depth functions/stencil/clear) also
match. `tests/graphics/run_rop_v2.py` repeats seven representative cases
through the `AuroraTop` host window (0x0400 registers + the extended `O`
script) and compares colour/depth/stencil bytes pixel-exactly (7/7). Cycles
for the 34 directed jobs (6,423) are recorded in
`docs/06-verification.md` §10. The throughput target
(4–8 pixels/cycle) is **not** met: the ROP still processes one fragment per
iteration with one outstanding memory request, because multi-pixel throughput
would require the rasterizer/quad rewrite owned by G6.2/G6.5.

**RTL ROP v2 through the ICD (G6.8) evidence.** `ctest -R '^rop_v2_host$'`
runs `test_graphics` in `AURORA_VK_ROP_V2` mode on RefBackend and
`rop_v2_rtl` repeats it on the SimBackend, comparing every colour/depth/
stencil attachment byte for byte. The mode selects all four ROP colour
formats (RGBA8, RGB10A2, sRGB8_ALPHA8, RGBA16) with D24S8/D32S8 depth+
stencil fast clears, then draws a styled 32x32 triangle with src-alpha blend,
stencil `INCR_SAT` and an R-only write mask. It also checks that stencil with
`D32_SFLOAT`, an unsupported blend factor, split front/back stencil state and
sampled usage on RGB10A2/RGBA16 fail at creation. No host fallback is used:
the SimBackend ROP job carries the format/blend/stencil/clear words and the
RefBackend host ROP mirrors the same integer rules. On the reference host each
32x32 fast clear completes in 973 ROP cycles; the styled draw rasterizes 338
fragments (vs 3,049 / raster 4,031 / fs 7,145 cycles) with ROP 14,285 cycles
for the blend+stencil pass and 12,237 for the R-only write-mask pass. All ten
colour/depth/stencil dumps are byte-identical between RefBackend and RTL.

**RTL MRT (G6.9) evidence.** `mrt_host` runs `test_graphics` in
`AURORA_VK_MRT` mode and `mrt_rtl` repeats it through `SimBackend`, comparing
four 32x32 colour attachments byte for byte. The pass has four 1x colour
attachments (RGBA8, RGB10A2, sRGB8_ALPHA8, RGBA8) plus a shared D32 depth
attachment; each attachment has its own `CLEAR`/`LOAD`/`DONT_CARE` state,
clear value, blend enable/mode and write mask, and the fragment shader writes
locations 0..3 (three constants and one `gl_FragCoord`-varying output). The
host checks attachment 0's constant colour, the preserved `LOAD` and clear
pixels outside the triangle, and attachment 3's R|B mask; the RTL row requires
zero byte differences for all four attachments. On the RTL row the batched
draw is a single ROP job over 338 fragments at 31,661 cycles (early-Z is on:
338 tested, 0 rejected, Hi-Z builds 16 tiles in 11,069 cycles); the three
per-attachment clears are separate 941-cycle clear jobs. `mrt_rtl` passes in
386.2 s. Negative cases are five colour
attachments, a framebuffer colour-view format mismatch, a missing colour
attachment, and a 4x MSAA render pass with an RGBA16 secondary target that must fail
at creation (mixed-format non-RGBA8 MRT and depth/stencil resolve are covered
by `msaa_breadth_rtl`). Missing
shader outputs are deterministic: the fragment output staging is zeroed, so an
unwritten location becomes transparent black, never stale memory.

**Dynamic-rendering MRT (G6.9) evidence.** `dynamic_rendering_mrt_host` and
`dynamic_rendering_mrt_rtl` run the depth-tested near/far scene through both
`vkCmdBeginRendering`/`vkCmdEndRendering` and the equivalent render pass for
2 colour attachments (RGBA8 + RGB10A2, CLEAR/LOAD) and 4 colour attachments
(RGBA16 target 0 + RGB10A2 + sRGB + RGBA8, CLEAR/CLEAR/LOAD/DONT_CARE, mixed
per-target blend/mask) with a shared D32 depth attachment, plus 2×RGBA8 4×
MSAA MRT. Dynamic rendering and the render pass match byte-for-byte on colour
and depth on both backends (0 differences; near/far depth counts 512/1,288 at
64×64 1× and 2,048/5,393 at 4×). The RTL run at 16×16 writes 22 dumps: all 16
colour dumps are byte-identical RefBackend vs RTL, and the 6 depth dumps differ
only at 1 24-bit depth step (96 bytes at 1×, 384 bytes at 4× from the existing
RTL primitive-assembler floor vs host round); the RTL row passes in 1226.14 s.
RTL batched draws: 1× 160 fragments (128 passed) raster 2,973 / FS 30,697 /
ROP 9,120 cycles (2 targets) and 13,216 cycles (4 targets), early-Z on with
160 tested / 0 rejected and 4 Hi-Z tiles; 4× MSAA 167 fragments (143 passed,
192 FS invocations) raster 3,997 / FS 36,841 / ROP 12,192 cycles; each
per-attachment clear job is 928 ROP cycles. The validation matrix rejects
0/5 attachments, mismatched extents/sample counts/formats/pipeline counts,
RGBA16 secondary targets, D24S8 depth, stencil attachments, dynamic resolve,
non-full render areas, multiview/layers, dynamic-rendering secondary
execution/suspend/resume flags, bad layout/load/store/sType, active rendering
at `vkEndCommandBuffer`, start/end outside recording, and mismatched draws
leave the cleared targets unchanged.

**Dynamic-rendering colour/combined depth-stencil resolve (G6.9f) evidence.** `dynamic_rendering_resolve_host` and `dynamic_rendering_resolve_rtl` exercise the bounded 8×4 dynamic-rendering attachment breadth: all-or-none per-attachment AVERAGE colour resolves on 1..4 mixed-format 4×/8× MRT targets with shared D32 depth, clear-only dynamic resolves, alpha-to-coverage/alpha-to-one with per-sample shading, averaged-centroid interpolation compared with the equivalent render pass, and combined D24S8/D32S8 dynamic depth/stencil attachments at 1×/4×/8× with depth SAMPLE_ZERO/AVERAGE/MIN/MAX and stencil SAMPLE_ZERO/MIN/MAX (including depth-only/stencil-only preservation of the untouched aspect). All 46 dumps (20,480 bytes) match the independent models/render-pass equivalence checks and are byte-identical RefBackend vs RTL (0 differences; RTL driver 1,285.68 s, 12 draws, 59 ROP jobs including 921-cycle clear/resolve-only jobs and 1,945-2,969-cycle depth/stencil draws); the negative matrix rejects partial/unsupported colour resolves, mismatched resolve formats/extents/samples/usage/layout/aliases, combined stencil without a matching view, stencil on depth-only D32 and mismatched dual resolve views. Default fast contracts (smoke 1,018/6,138/3,066 cycles, G3 297/`max_pending=2`, L1D 410, L1I 306, L2 1,064) and existing render-pass/MSAA outputs are unchanged.

**RTL TMU increment 1 (G6.6b) evidence.** `tests/tmu/run.sh` builds the
standalone `TextureUnit`/`TextureCache` benches: sampling (nearest/bilinear,
clamp/repeat, TLD, descriptor faults, cache hit/invalidate) passes with 441
cycles and 61 texel fetches; the cache bench passes hit/miss, same-line merge,
MSHR-full, invalidate and LRU with 91 cycles. `tests/run_tex_sim.py` runs
`tests/programs/tex_sample.s` on `aurora_sim` and the fixed-point emulator:
five descriptor/filter/wrap cases match word-for-word and three negative cases
(TLD out of range, invalid descriptor, non-uniform `rb`) fault with codes 3/1/1
(13,264 counted cycles). CTest adds `texture_sampling_sim` and
`demo_textured_cube_rtl` at 64x64; `texture_sampling_sim` passed in 3,441 s
with 4096/4096 pixels matching for nearest, linear, REPEAT, clamp-wrap and
texelFetch (shade 184,297 / 235,497 / 195,561 / 195,561 / 190,441 cycles),
and `demo_textured_cube_rtl` passed in 678 s (raster 28,659 / shade 222,185 /
ROP 99,305 cycles, 1,663 covered pixels, 0 CPU-reference mismatches, 44
pixels at exactly one 8-bit LSB from the float reference).  The raw kernel is
the exact comparator; the host float reference is allowed one 8-bit LSB on
bilinear edges.

**RTL TMU increment 2 (G6.6c) evidence.** The descriptor's reserved bytes now
carry mip count/stride, format and flags (sRGB, trilinear, signed Q4.4 bias).
The TMU selects a mip from a TXL explicit LOD or the descriptor bias, samples
nearest-mip or two mips with the Q16 blend, decodes sRGB through a literal
256-entry ROM shared with the emulator and C++ unit, and rejects integer
formats, more than 13 mips, unaligned strides and reserved flag bits loudly.
`tests/tmu/run.sh`: sampling passes in 1,092 cycles with 68 line reads, 189
texel fetches, 7 TXL, 8 trilinear lanes, 6 expected faults, 175 cache hits and
68 misses; the cache bench is unchanged at 91 cycles.  `tex_mip.s` adds six
positive raw cases (nearest mip, trilinear, strided ladder, descriptor bias,
sRGB nearest/trilinear) and four negative descriptors to the
emulator/`aurora_sim` differential; all 11 positive cases match word-for-word
and the 7 fault cases report codes 1/1/1/1/3/1/1 in 31,636 counted cycles.  The ICD creates packed mip chains and
`R8G8B8A8_SRGB` sampled/transfer images (per-level copies, subresource layout,
view/barrier ranges, sampler mip map mode and `mipLodBias`); `texture_sampling`
adds a bias-1 mip case and a bias-2 sRGB case, each 4096/4096 pixels exact, and
rejects sRGB render targets and oversized mip counts.  On
`AURORA_VK_BACKEND=sim` the same two 64×64 draws pass on the RTL TMU
(4096/4096 pixels each; shade 184,297 / raster 33,779 / ROP 109,545 cycles per
draw) with `AURORA_SIM_TIMEOUT_MS=900000`.  A standalone mip/sRGB demo is
deferred in favour of this loader/ICD case, which is the same command path a
demo would use.

**RTL TMU increment 4 (G6.6e) evidence.**  `tests/tmu/run.sh` reports the
sampling bench at 6,695 cycles / 361 line reads / 1,918 texel fetches / 36
bilinear + 24 trilinear lanes / 1,807 cache hits / 361 misses / 17 expected
faults; the cache bench is unchanged (91 cycles, 12 checks).  New directed
checks cover all eight compares on R8/R16/D16/D32 (nearest), D16/D32 2x2
weighted-linear PCF, compare with transparent/white border depth, NaN
references, 2x/4x nearest/linear and trilinear anisotropy, and loud rejection
of compare-on-colour, depth-without-compare, compare+aniso, anisotropy code 3,
anisotropy on integer formats and anisotropy/compare with TLD/TXL.
`tests/run_tex_sim.py` (CTest `texture_tmu_diff_sim`) runs 63 positive cases
and 17 fault cases in 122,400 counted cycles with zero mismatched words: the
new `tex_dref.s` kernel supplies the reference in `ra+2` and covers all four
formats, D16/D32 linear PCF, border compare and NaN; the anisotropy cases run
through the mip kernel (2x/4x nearest/linear and trilinear).  The host
`texture_sampling` row passes in 0.38 s with 18 new pixel-exact rows (D16 all
compares, D16/D32 linear, R16/R8, compare-border and 2x/4x nearest/linear
aniso) plus `maxSamplerAnisotropy=4`/`maxSamplerLodBias=8`; the existing rows
stay green.  The RTL ICD nearest row passes 4096/4096 pixels; the raw
differential is the exact comparator for the new matrix.

**RTL TMU increment 5 (G6.6f, implicit LOD) evidence.**  `tests/tmu/run.sh`
reports the sampling bench at 7,300 cycles / 382 line reads / 2,212 texel
fetches / 40 bilinear + 59 trilinear lanes / 2,090 hits / 17 expected faults;
the cache bench is unchanged (91 cycles, 12 checks).  The new `TEX.GRAD` cases
cover nearest and trilinear mip selection over LOD 0/0.5/1/1.5/2/2.5/3,
negative derivative magnitudes, +0.5 Q4.4 bias and a minLod=1/maxLod=2 clamp,
all against the TB's fixed-point model.  `tests/run_tex_sim.py` (CTest
`texture_tmu_diff_sim`) runs 64 positive cases and 18 fault cases in 131,604
counted cycles with zero mismatched words; the new `tex_grad.s` kernel takes
8,186 cycles for five TEX.GRAD instructions over 32 lanes, and a
`minLod > maxLod` descriptor faults with code 1.  The host `texture_lod` row
passes seven 16x16 cases (256/256 pixels each) in 0.17 s; `texture_lod_rtl`
passes in 1,016 s with zero RefBackend/RTL byte differences (integer LOD
draws use 18,409 FS cycles; the two-mip trilinear draws 26,601).
`demo_textured_cube_rtl` passes in 1,332 s with 0/1,663 CPU-reference
mismatches; its textured pipeline now consumes derivatives, so early-Z is
deferred to the late-Z path (raster 50,085 / FS 311,273 / ROP 102,317 cycles).
`derivatives_rtl` stays green (192 s).  The existing `texture_sampling_sim`
row also stays green in 7,776 s after raising its per-dispatch simulator bound
to 1 h (the -O0 TMU datapath now carries the implicit-LOD logic) and its CTest
bound to 4 h.  Remaining TMU gaps: anisotropy beyond the bounded
1/2/4/8-tap rotated ellipse/3D budget (no larger kernels), MSAA derivatives,
ASTC RGBA16F/HDR float surfaces, compressed 3D volumes and a GLSL
`sampler3DShadow` source spelling for 3D shadow compare (SPIR-V Dim=3D,
patched-SPIR-V ICD draws, raw and TMU coverage are implemented); G6.6r.3
adds generic four-partition ASTC decode within the bounded RGBA8 contract
(dual-plane four-partition and >18-endpoint blocks remain loud faults).

**RTL TMU increment 6 (G6.6g, Vulkan integer sampled images) evidence.**
`tests/tmu/run.sh` reports the sampling bench at 7,642 cycles / 402 line
reads / 2,236 texel fetches / 23 expected faults / 2,118 hits / 402 misses;
new checks add 16-texel RGBA8 UINT/SINT TLD fetch, integer border 0/1 words,
integer TLD out-of-range code-3 faults and integer mip/TXL/TEX.GRAD/linear
rejections.  `texture_tmu_diff_sim` passes in 505.26 s with 67 positive and
21 fault cases, zero mismatched words.  `llvm_compiler` passes in 1.22 s with
integer fetch/sample shaders at 45/45/67/67 AISA words (uvec4/ivec4 i32
lanes, no float conversion) and the implicit-LOD integer negative rejected.
Host `texture_sampling` passes in 0.81 s with 256/256 words per integer case
and the full negative matrix; `texture_integer_rtl` passes in 23.80 s with
four 2,025-cycle RTL kernels (8,100 cycles), 4,096 exact output bytes and 0
RefBackend/RTL byte differences.  `texture_lod_rtl` stays green in 960.23 s
with 0/7,168 byte differences.

**RTL TMU increment 7 (G6.6i, bounded major-axis anisotropy) evidence.**
`tests/tmu/run.sh` reports the sampling bench at 13,580 cycles / 620 line
reads / 237 instructions / 48 TLD / 13 TXL / 4,006 texel fetches / 67
bilinear + 63 trilinear lanes / 37 expected faults / 3,860 cache hits / 620
misses (cache bench unchanged 91 cycles, 12 checks).  New TEX.GRAD cases pin
U-major and V-major stretch, ratio-3/4 tap selection, diagonal derivatives
(equal axis lengths -> 1 tap; U-major 4x -> 4 taps), zero minor length,
sampler 2x cap, nearest/linear, repeat/border, trilinear LOD 1.5 and
compare+aniso rejection; TEX/TXL keep the fixed U-axis maximum.  The raw
`tex_aniso.s` differential runs 98 positive and 37 fault cases in 220,374
counted cycles with zero mismatched words (new TEX.GRAD aniso cases plus a
directed Python tap-average check and the existing 1x/2x/4x/trilinear TEX
anisotropy regression), faulting code 3, compare+aniso and reserved flags
with code 1 (G6.6p later enabled compare+anisotropy and volume anisotropy).
On Vulkan, `texture_anisotropy_host` passes in 0.06 s (8
16x16 cases, 8,192 bytes, exact in both backends; host suite 43 tests 42 pass
+ CTS skip in 4.63 s), and `texture_anisotropy_rtl` passes in 1,191.78 s
with zero RefBackend/RTL byte differences (eight 16x16 draws, raster 5,021 /
ROP 8,096 cycles each, FS 21,481/33,769/25,577 by case); the case images
make U-major and V-major selection differ and reject maxAnisotropy 8;
G6.6p supersedes the compare+anisotropy rejection.  Targeted regressions stay green: `texture_lod_rtl`
926.97 s (0 byte differences), `texture_astc_rtl` 402.68 s, and
`texture_integer_rtl` 34.59 s.

**RTL TMU increment 9 (G6.6o, bounded rotated elliptical anisotropy + implicit-LOD cube shadows) evidence.**  `tests/tmu/run.sh` passes in 7.96 s with the sampling bench at 20,047 cycles / 1,052 line reads / 321 instructions / 59 TLD / 18 TXL / 6,027 texel fetches / 96 bilinear + 97 trilinear lanes / 67 expected faults / 5,617 hits / 1,052 misses (cache bench unchanged 91 cycles / 12 checks).  New cases pin 8x rotated rank-1 (+45/-45 deg) and nonzero-minor elliptical footprints, 4x rotated covariance, fixed-U 8-tap `TEX`, and implicit-LOD cube/cube-array R8 shadow compare nearest/linear with seamless compare taps, plus `TEX.CUBE` non-cube and legacy `TEX.GRAD` cube-compare negative faults.  The shared exact contract (`texture_aniso_ellipse` in `backend.hpp`) is mirrored by the RTL TMU, Python emulator, RefBackend, ICD and TMU bench; a 200-case random C++/Python contract differential also matches exactly.  Raw `tests/run_tex_sim.py` passes in 1,907.99 s: 154 positive cases and 75 fault cases, 369,422 counted cycles, 0 mismatched words (adds 8x rotated nearest/linear, independent directed ellipse contract, `tex_cube_shadow.s` cube/cube-array implicit-LOD compare nearest/linear, and `TEX.CUBE`/compare-aniso negatives; cube section 92,890 cycles).  Host ICD/compiler rows pass 8/8 in 3.69 s: `texture_anisotropy_host` 0.06 s (8 16x16 draws, 8,192 bytes, `maxSamplerAnisotropy=8`, rejects maxAnisotropy 9 and compare+anisotropy), `texture_cube_host` 0.24 s (adds implicit-LOD cube shadow compare nearest/linear seamless), `llvm_compiler` 1.95 s (`OpImageSampleDrefImplicitLod` for cube/cube-array lowers to `TEX.CUBE`; derivative-less negative rejected), plus `texture_sampling` 0.89 s, `texture_lod` 0.09 s, `texture_astc_host` 0.05 s, `texture_array_host` 0.12 s, `texture_volume_host` 0.29 s.  CTest with `AURORA_SIM` configured remains 131 rows / 75 skip.  Fresh branch Verilator build: 249.716 MB/66 modules/285 C++ files in 449.820 s (2.24 GB alloc) after 208 s block generation; default smoke 1,018/6,138/3,066 cycles and G3 297 grid cycles/`max_pending=2` confirmed on the fresh build; L1D/L1I/L2 sources untouched (410/306/1,064-cycle contracts preserved).

**G6.6q.4a (opt-in shared read-only L0 instruction-line cache, default unchanged) — evidence.**  `SharedL0InstructionCache.scala` adds a top-only bounded tagged 2 KiB/2-way/16-set/64-byte-line exact-LRU service with 2 MSHRs (`AURORA_SHARED_L0I=1`, separate profile, optional `_BYTES`/`_WAYS`/`_MSHRS`), serving CU instruction fetch through opt-in CU client ports and a single-outstanding line-to-pair adapter; the per-CU L1I is bypassed in this profile. It implements cross-port hits/merges/hit-under-miss, per-port 8-entry response FIFOs/outstanding backpressure, a single tagged downstream line lookup bridged to a read-only memory master, fill poisoning, host/device line invalidation, global `L2_CTL`/`L0I_SHARED_CTL` bit1 invalidate and L0-only `L0I_SHARED_CTL` bit0 invalidate, and the disjoint `L0I_SHARED_*` window `0x2840..0x289f` (docs/perf.md §3.18c). Evidence: `SharedL0ISpec` config negative matrix (3 tests); `tests/test_l0i.py` model (9 tests); standalone four-port `tests/l0i/l0i_tb.cpp` **95 checks / 6,789 cycles**; full-RTL `tests/run_l0i_sim.py` **PASS 14,810 cycles** (vecadd 1,001 / saxpy 6,121 exact outputs; host patch refills one line; global/L0-only/L2 invalidation; device STG snoop patch 0x1111->0x2222); default-window zero check; opt-in build ABI `L2 275 / GpuMcu 240 / CP 439 / ROP 134 / CU 251` (CU.sv 214,824 ms, Verilator 532.954 s, 271.224 MB/72 modules/320 C++ files); default fresh build ABI `CU 238` and contracts smoke 1,018/6,138/3,066, G3 297/`max_pending=2`, L1D 410/L1I 306/L2 1,064; Python 815 tests/5 skipped, CTest 203 rows/124 skip (see docs/06 §9). Honest limits: shared L0I replaces the opt-in per-CU L1I path rather than layering in front of it, single downstream port, fixed 64 B lines, no physical four-TMU/sampler replication, no MMU-translated texture addresses, wide 2-CU opt-in build not run.

G6.6q.3 (opt-in shared read-only L0 texture line cache over shared L1T, default unchanged) — evidence.**  `SharedL0TextureCache.scala` adds a top-only bounded tagged 2 KiB/2-way/16-set/64-byte-line exact-LRU service with 2 MSHRs in front of `SharedTextureCache` (`AURORA_SHARED_L0T=1` implies `AURORA_SHARED_L1T=1`, optional `_BYTES`/`_WAYS`/`_MSHRS`, compatible with `AURORA_TMU_SLICES=2|4`), with cross-port hits/merges/hit-under-miss, per-port 8-entry response FIFOs/outstanding backpressure, single tagged downstream L1T lookup, fill poisoning, host/device line invalidation, global two-level invalidates (`TMU_CTL`/`L2_CTL`/`L1T_SHARED_CTL`), L0-only `L0T_SHARED_CTL` invalidate draining/discarding in-flight downstream fills without leak/install, and the disjoint `L0T_SHARED_*` window `0x2600..0x265f` (docs/perf.md §3.18b). Evidence: `SharedL0Spec` config rejection (3 tests); `tests/test_tmu_l0.py` model (9 tests); standalone `tests/tmu/l0_cache_tb.cpp` 95 checks / 6,789 cycles (4 tagged ports, directed backpressure/merge/LRU/invalidation/fill-poison/local invalidate + 6,000-round random); full-RTL `tests/run_tex_l0_sim.py` PASS 20,342 cycles / CTest 129.12 s: nearest/linear/sRGB-trilinear four-slice outputs word-exact (3,049/4,073/5,097 cycles; slots `[2,2,1,1]`; L0 reqs/hits/misses 204/198/6, 588/582/6, 1,076/1,068/8; L1T reqs/misses/mem 6/6/6, 6/6/6, 8/8/8), 64x64 bilinear eviction scan exact (5,097 cycles; 243 misses/fills, 211 evictions, 345 hits), host coherent write/L0-only/two-level invalidate hierarchy, STG+MEMBAR snoop coherence, invalid-descriptor fault code 1; fresh opt-in build ABI `L2 275 / GpuMcu 240 / CP 437 / ROP 125 / CU 270` (CU.sv 248,023 ms, top 17 s, Verilator 497.707 s, 278.444 MB/76 modules/343 C++ files, 2,600.824 MB alloc); fresh default build ABI `CU 238` and exact contracts smoke 1,018/6,138/3,066, G3 297/`max_pending=2`, TMU sampling 30,643 cycles/1,366 lines, cache 91/12, shared cache 6,659/78, L1D 410 / L1I 306 / L2 1,064; Python 733 tests/5 skipped, CTest JSON 192 rows/116 skip. Honest limits: bounded L0 line cache over one shared sampler per CU (not physical four-TMU/SM replication or a shared instruction cache), single downstream L0→L1T port, wide 2-CU shared-L0 build not run.

**G6.6s four-slice texture requester contexts (opt-in) — increment 12 evidence.**  `TmuSlices.scala` adds `TmuSliceScheduler` and `TmuSliceUnit` for the opt-in `AuroraConfig.tmuSlices` profile (`AURORA_TMU_SLICES=2|4` / `AURORA_TMU4=1`; default `1` keeps the single `TextureUnit` path, CU ABI and all checked-in cycle contracts).  Four bounded requester context slots per CU (request buffer + response port each, round-robin assignment of texture instructions and round-robin issue into the existing shared `TextureUnit` sampler/cache, owner-slot response tagging with backpressure) share one sampler/cache datapath; this is requester breadth, not physical four-TMU/SM replication.  Evidence: `TmuSliceSpec` negative config rejection (slices 3/8/0 loud, 2/4 accepted with 2-warp default CU); pure-Python `tests/test_tmu_slices.py` cycle model of the round-robin scheduler (directed issue/owner routing, response backpressure/fault counters, request/issue-wait counters, six-request two-warp rotation, 25-seed randomized invariants); standalone `tests/tmu/slice_tb.cpp` passes 263 checks in 2,789 cycles (four concurrent contexts, deterministic order, backpressure, per-slot counters, fault isolation, 240 seeded random requests); full-RTL `tests/run_tex_slices_sim.py` passes in 50.95 s CTest (56 s direct): three 0x2800-byte output regions word-exact vs the emulator (nearest 3,049 / linear 3,049 / sRGB trilinear 4,073 cycles, 10,171 total), `TMU_SLICE_CTL=0x1041`, six requests/responses rotating `[2,2,1,1]` across all four slots, per-slot texels `[64,64,32,32]` / `[256,256,32,32]` / `[500,500,32,32]`, stalls 217/315/489, per-CU cache `reqs/hits/misses` 204/198/6, 588/582/6 and 1076/1068/8, and matching invalid-descriptor fault code 1; opt-in build ABI `CU 255` ports (other blocks unchanged), CU block 231,773 ms, Verilator 442.138 s (270.546 MB in 72 modules into 237.202 MB/324 C++ files, elab 13.201 / cvt 28.700 / bld 384.313; 2,502.293 MB alloc); host `TMU_SLICE_*` window `0x2160..0x21bf` disjointness and sim-constant checks pass; Python suite 640 tests / 5 skipped. Default fresh build: smoke 1,018/6,138/3,066, G3 297 grid cycles/`max_pending=2`, default TMU sampling 24,764 cycles / cache 91 cycles / shared cache 6,659 cycles (78 checks), L1D 410 / L1I 306 / L2 1,064 cycles, CTest `texture_tmu_slices_config` 5.37 s / `_unit` 74.19 s / `_rtl` 50.95 s PASS. Physical four-TMU/SM sampler replication and a shared instruction cache remain open (shared L0 texture-cache breadth landed in G6.6q.3).

**RTL TMU increment 11 (G6.6q, opt-in shared read-only L1T texture cache) evidence.**  `SharedTextureCache.scala` adds the default-off bounded shared service:
`AuroraConfig.default` is unchanged (the default per-CU `TextureUnit` wrapper
still instantiates the 4 KiB `TextureCache` and the sampling bench remains 21,731 cycles / 1,105 line reads / 6,680 hits / 1,105 misses; the cache bench remains 91 cycles / 12 checks).  The opt-in `AURORA_SHARED_L1T=1` fast build (separate `build/rtl-shared-l1t`, `build/rtl-blocks-shared-l1t`, `build/obj_dir_shared_l1t`) adds one 16 KiB 2-way 128-set exact-LRU 4-MSHR cache shared by the CU TMU requester ports, with explicit 8-bit transaction tags echoed with a `src` port index, round-robin arbitration, per-port 8-entry response FIFOs and outstanding caps, shared hits/MSHR merges/hit-under-miss, per-line host/arbiter-write snoop invalidation with in-flight-fill poisoning, and global invalidation on `TMU_CTL`/L2 invalidate/`L1T_SHARED_CTL`.  The fast build block ABIs are `L2 251 / GpuMcu 215 / CP 391 / ROP 106 / CU 186` (the shared-mode CU adds 13 tagged-client ports); `CU.sv` 212.646 s, Verilator 255.370 MB / 69 modules / 305 C++ files, 401.382 s wall (elab 8.782, cvt 24.735, bld 353.573; 2.344 GB alloc).  `tests/tmu/shared_cache_tb.cpp` (four tagged requester ports, 16 KiB 2-way/128-set/4-MSHR) passes **78 checks** in 6,659 cycles: directed cross-port hit/miss sharing, 3-port same-line MSHR merge, hit-under-miss, 4-MSHR-full stall, 8-entry response-FIFO backpressure and FIFO ordering, exact LRU eviction, high-address/mip/format tag distinctness, host/device line invalidation, in-flight fill poisoning and global invalidation, plus a 6,000-round seeded randomized multi-port phase (1,473 requests, 237 hits, 985 misses, 251 merges, 1,009 memory reads; `reqs = hits + misses + merges` and per-port sums exact).  `texture_shared_l1t_cache_rtl` CTest row passes in 71.61 s.  Raw full-RTL `tests/run_tex_shared_sim.py --mode fast` passes in 32.23 s (CTest 31.98 s): geometry/status/per-port sums exact; cold launch `reqs=34 hits=31 misses=3 mem=3`; host coherent write event `host_inv 0->1`, `inv_lines 0->1`, second launch refills only the invalidated texel line (`misses 3->4`, `hits 31->64`, `mem 3->4`) and returns the new texel word; `TMU_CTL` global invalidate (`invs 0->1`, `inv_lines 1->4`) forces 3 refills (`misses 4->7`) with exact post-invalidate output; `L1T_SHARED_CTL` W1P bit0 similarly invalidates (`invs 1->2`, `inv_lines 4->7`, `misses 7->10`); the device-write snoop kernel (`STG` + `MEMBAR.GPU`) observes `write_inv=65`, `inv_lines=1`, `misses=4` and returns the device-written texel on the second sample.  Host window disjointness passes in `tests.test_host_regs` (5 tests); Python suite 584 tests / 5 skipped; targeted host texture rows 7/7 pass in 1.74 s.  Wide 2-CU shared-L1T block/top elaboration and ABI check pass (`CU.sv` 661.913 s; `L2 251 / GpuMcu 215 / CP 391 / ROP 106 / CU 188`, 2 top instances); its full Verilator compile and wide raw run were not completed in the bounded build window.  Default non-texture cycle contracts (smoke 1,018/6,138/3,066 cycles; G3 `g3_dual_mem` 297 grid cycles/`max_pending=2`; L1/L1I/L2 410/306/1,064) and the default `tests/tmu` 21,731/91-cycle benches remain unchanged; 4 TMUs/SM remains open (one TMU per CU; the shared service itself supports up to 16 tagged requester ports and is tested with four).

**RTL TMU increment 10 (G6.6p, bounded 3D/volume anisotropy + shadow-compare anisotropy) evidence.**  `tests/tmu/run.sh` passes in 1m10.03 s with the sampling bench at 21,731 cycles / 1,105 line reads / 329 instructions / 59 TLD / 18 TXL / 7,127 texel fetches / 103 bilinear + 97 trilinear lanes / 62 expected faults / 6,680 hits / 1,105 misses (cache bench unchanged 91 cycles / 12 checks); new cases cover volume UV/W nearest/linear budgets, zero-W single slice, fixed-axis volume TEX, 2D R8 compare anisotropy through TEX/TEX.GRAD, cube R8 TEX.CUBE compare anisotropy and volume R8 compare nearest/linear, plus directed `texture_aniso_volume()` budget checks.  Raw `tests/run_tex_sim.py` passes in 32m57.91 s with 169 positive cases, 70 fault cases, 374,542 counted cycles and 0 mismatched words (new 3D/compare section 26,558 cycles): new `tex_aniso3d.s` supplies `rc` W gradients, volume color/compare cases and 2D/array/cube/cube-array compare anisotropy; directed Python checks pin the 4/8 sub-sample caps and zero-W slice rule.  Host/ICD/compiler: `texture_volume_host` adds three smooth-W volume anisotropy draws (256/256 pixels each), `texture_anisotropy_host` accepts compare+anisotropy, `texture_cube_host` adds cube implicit-LOD compare anisotropy, `texture_sampling` adds D16 compare anisotropy (4096/4096 pixels each) and `llvm_compiler` compiles `volume_aniso.frag` to `TEX.GRAD` with the W-gradient `rc` pair; host CTest `-E 'sim|rtl'` 55 rows: 53 passed + 2 skipped in 17.07 s; Python 573 tests / 5 skipped OK; CTest JSON 135 rows / 78 skip.  Fresh branch `JOBS=2 scripts/build_sim.sh`: CU block 199.811 s; ABI `L2 239 / GpuMcu 215 / CP 384 / ROP 105 / CU 173` OK; Verilator 250.717 MB sources in 67 modules into 210.451 MB/289 C++ files, wall 415.259 s (elaborate 9.247 s, convert 21.070 s, build 370.136 s; 2,257.551 MB alloc).  Default contracts confirmed: smoke 1,018/6,138/3,066 cycles and G3 `g3_dual_mem` 297 grid cycles/`max_pending=2` (other G3 rows 1,016 cycles/fault code 1); L1D/L1I/L2 sources untouched (410/306/1,064 cycles).

**MSAA (G6.5 partial, RTL + host RefBackend/ICD).** `samples = 4` and
`samples = 8` are accepted for linear RGBA8 colour and D32 depth render-pass
attachments; the linear image layout stores N samples per pixel
(`rowPitch = width*N*4`). The host rasterizer and the RTL 2×2 rasterizer use
the same fixed sample positions — 4× `(3/8,1/8)`, `(7/8,3/8)`, `(1/8,5/8)`,
`(5/8,7/8)` and the standard 8× pattern in sixteenths `(9,5)`, `(7,11)`,
`(13,9)`, `(5,3)`, `(3,13)`, `(1,7)`, `(11,15)`, `(15,1)` — emit one fragment
per covered pixel, shade it once at the pixel centre (no sample shading), and
the ROP performs per-sample depth test/write and colour writes. On the RTL
path an MSAA fragment record is two 64-byte lines: the A20 record plus the
4-/8-bit coverage mask and four/eight per-sample depths. The RTL ROP resolves
N×→1× into the resolve attachment with `round((s0+...+sN-1)/N)` per channel;
`vkCmdResolveImage` uses the same exact average. Uncovered samples keep the
clear value, so edges blend with the background without bleeding.
`sampleRateShading` is supported at 4×/8× with `minSampleShading` in `(0, 1]`:
the lowest `N = max(1, ceil(minSampleShading * samples))` covered sample ids
emit one record each at their sample position, with sample builtins
`gl_SampleID`/`gl_SamplePosition`/`gl_SampleMaskIn`/`gl_SampleMask`,
sample-position depth/smooth/noperspective/centroid interpolation and
sample-indexed ROP depth/colour writes; the lowest selected sample's result is
replicated to the remaining covered samples. G6.5i upgrades `Centroid`/`Centroid NoPerspective` inputs to the rounded
Q16.16 averaged covered-sample centroid (or the selected sample under sample
shading), and implements bounded 4×/8× MSAA derivatives (unqualified plane at
the pixel-centre/selected-sample anchor; centroid does not change the
derivative plane; derivative-producing early-Z deferred to late-Z). `Flat`
ignores centroid/sample and a SPIR-V `Sample` input forces full per-sample
shading. `minSampleShading <= 0`/`> 1`/NaN/infinity, derivatives of
flat/non-input inputs, third/fourth non-flat locations (the derivative line
covers only the first two), point/line derivatives,
1× alpha-to-coverage/alpha-to-one, 2×/16×, multisampled sampling/copy and
multisample transfer usage are rejected loudly; the RTL path further rejects
unlisted colour formats, unsupported depth formats and an empty sample mask.
G6.5b adds
D24S8/D32S8 per-sample stencil and MSAA fast clear; G6.5c adds
RGBA8/RGB10A2/sRGB8_ALPHA8/RGBA16 (attachment 0 only) colour breadth,
mixed-format MRT, exact per-field colour resolve and bounded depth/stencil
resolve attachments/dynamic D32 depth resolve. Core Vulkan has no
depth/stencil `vkCmdResolveImage`, so `test_msaa` and `test_msaa_breadth`
inspect the per-sample N× depth attachment and resolved attachment bytes.
Evidence: `msaa_rtl` (raw RTL edge/interior/per-sample-depth/exact-resolve
differential at both counts plus the loud-fault matrix: 4× 6,328 fragments,
raster 89,050 / FS 188,403 / ROP 379,853 cycles; 8× 6,344 fragments, raster
89,050 / FS 189,427 / ROP 406,477 cycles; every 4× colour/depth word
(65,536 B each), 8× colour/depth word (131,072 B each) and 1× resolve
(16,384 B) byte exact; column 32 keeps near samples 0/2 at depth `0x400000`
and 1/3/4/5 at 8×, resolves to (128,128,0,255) at both counts),
`msaa_pipeline_rtl` (4× and 8× ICD draws plus the 1× and rejection matrix on
`AURORA_VK_BACKEND=sim`: `test_msaa: PASS`; 4× edge raster 31,661 / FS 75,753 /
ROP 137,165 (2,168 fragments), 8× far+near raster 59,309+31,661 /
FS 145,385+77,801 / ROP 286,669+179,149 (4,160+2,184 fragments), 1× regression
raster 18,349 / FS 71,657 / ROP 56,269 (2,048 fragments)),
`msaa_pipeline` (host fixed patterns, edge/interior coverage, per-sample depth,
exact average, explicit resolve, 1× regression, validation: PASS including the
8× sample-1,3,4,5 split) and `demo_msaa` (256×256 1×/4× PNG comparison
unchanged). **G6.12 MRT+MSAA evidence:** the raw `msaa_rtl` row adds 2- and
4-target RGBA8 batches at 4× and 8× (224/226 fragments; raster 4,054; FS
13,299/14,323; ROP 17,313/31,649 at 4× and 18,337/32,673 at 8× cycles) and
checks every per-sample colour (4,096/8,192 B), depth (4,096 B), and
per-attachment resolve (1,024/2,048 B) against the independent model, while
the single-target 4×/8× regressions stay byte-exact (raster 89,046; FS
168,947/169,971; ROP 385,965/412,589). `mrt_msaa_host` passes the 2/4-target
4×/8× edge, mask, blend, clear, resolve-average and negative matrix;
`mrt_msaa_rtl` passes in 429.29 s with 28 dumps and 0 RefBackend-vs-RTL byte
differences, 64/65 fragments per draw, ROP 6,049 cycles for 2 targets and
9,121 cycles for 4 targets in one batched job at both sample counts (raster
1,010, assembler+raster 1,953, FS 12,265/18,409; early-Z/Hi-Z off).
`msaa_pipeline_rtl` stays green (3,363.27 s), as do targeted `mrt_rtl`
(301.13 s), `rop_v2_rtl` (221.97 s) and `earlyz_rtl` (265.81 s). Render-pass
`pResolveAttachments` accepts one 1× resolve per colour attachment in
canonical index order (all-or-none); partial resolves use
`vkCmdResolveImage` per attachment. **G6.5 sample-rate shading evidence:** `sample_shading_host` passes in
0.30 s: 4×/8× per-sample shading with `gl_SampleID`/`gl_SamplePosition`/
`gl_SampleMaskIn`/`gl_SampleMask`, sample-position smooth interpolation,
per-sample depth pass/fail at the edge (2/4 and 4/8 samples), exact N×→1×
resolve, pipeline sample masks, the non-sample-shaded regression, and loud
fractional-`minSampleShading`, 1× alpha-to-coverage/alpha-to-one and sampled-MSAA-target rejections.
`sample_shading_rtl` passes in 1087.78 s with 16 attachment dumps and 0
RefBackend-vs-RTL byte differences over eight 8×8 draws: 4× shaded 400
fragments / 416 FS invocations (raster 8,093 / FS 20,457 / ROP 21,408
cycles), 8× shaded 800 fragments / 800 invocations (raster 12,189 / FS 39,913
/ ROP 41,888), 4×/8× non-sample-shaded 132/134 fragments at 160 invocations
(raster 5,021 / FS 8,169 / ROP 8,096 and 9,120), 4×/8× sample-mask 144/288
fragments with 80/136 passed (raster 2,973 / 5,021, FS 9,193 / 16,361,
ROP 4,000 / 6,048), and 4×/8× pipeline-mask 256/512 fragments with 128/256
passed (raster 5,021 / 8,093, FS 13,289 / 25,577, ROP 8,096 / 16,288).
The extended raw `msaa_rtl` sample-shaded cases also pass (bounded raw
subset: 4× 1,568 sample records, raster 20,434 / FS 64,499 / ROP 69,536
cycles; 8× 3,136 records, raster 38,866 / FS 124,915 / ROP 156,576 cycles;
every per-sample colour/depth byte and exact resolve matches the model), and
the targeted `msaa_pipeline_rtl` (3,331.00 s), `mrt_msaa_rtl` (351.27 s),
`rop_v2_rtl` (250.98 s), `earlyz_rtl` (281.17 s) and `occlusion_rtl`
(1,264.32 s) rows stay green. The full 64×64 raw `msaa_rtl` row was not
rerun after the new raw sample cases were added because the legacy 4×/8×
raw draws alone exceed an hour on the `-O0` model; the existing non-sample
MSAA paths are covered by the targeted ICD rows above. Remaining G6 MSAA
work: arbitrary implementation-chosen fractional subsets, `gl_FragCoord`
sample offsets and wider resolve-mode/dynamic-stencil breadth beyond the
bounded G6.5c contract. Averaged centroid interpolation and bounded 4×/8×
MSAA derivatives landed in G6.5i (`msaa_centroid_deriv_host`/`_rtl`/`_raw_rtl`).

**G6.5 fractional sample-rate shading and centroid interpolation evidence.**
`centroid_fractional_host` passes: fractional `minSampleShading` 0.25/0.5/0.75/1.0
at 4×/8× (N = 1/2/3/4 and 2/4/6/8 selected covered samples), per-sample
colour/depth/exact resolve against an independent per-triangle model,
`gl_SampleMask` output under fractional shading, centroid smooth and
centroid-noperspective edge/interior/diagonal/perspective bands (G6.5i
averaged-centroid evaluation), centroid + fractional sample shading
interaction, the `Sample` input decoration forcing per-sample shading with
`sampleShadingEnable = VK_FALSE`, and loud rejection of `minSampleShading <= 0`/
`>1`/NaN/infinity, 1× alpha-to-coverage/one (centroid+derivatives now accepted
and covered by the G6.5i test).
`centroid_fractional_rtl` passed in 775.49 s with 14 attachment dumps and 0
RefBackend-vs-RTL byte differences over the bounded 8×8 subset (fractional
4× min 0.25/0.75, 8× min 0.5, fractional sample-mask 4× min 0.25, centroid
non-sample 4×, centroid+fractional sample 8× min 0.5); the RTL draws ran
raster 5,019/7,067/8,091/2,971/1,947/2,971 and FS 8,169/17,385/23,529/6,121/
6,121/13,289 cycles with 160/352/480/96/64/160 FS invocations. The bounded
16×16 raw `run_msaa.py --only-fractional-raw` cases pass all six fractional
thresholds (4× N=1/2/3 records 430/847/1,213; 8× N=2/4/6 records 861/1,696/
2,427; every per-sample colour/depth/resolve byte matches the independent
model), and the raw configuration faults for `shaded_samples > samples` and a
non-zero count without sample shading fire. Targeted RTL regressions on the
same build pass: `earlyz_rtl` 300.77 s, `mrt_msaa_rtl` 485.21 s,
`msaa_breadth_rtl` 620.86 s and `sample_shading_rtl` 1,281.01 s; host CTest
`-E '(rtl|sim)'` 51/51 (2 skipped) and Python 536 tests / 5 skipped.

**G6.5i averaged centroid + bounded 4×/8× MSAA derivatives evidence.**
`msaa_centroid_deriv_host` passes in 0.50 s with 11 independent-model cases
(averaged centroid values at 4×/8× including the host-side third location,
partial masks differing from pixel centre/lowest sample, full coverage equal
to pixel centre, sample-shaded/fractional overrides, non-centroid and
centroid-qualified dFdx/dFdy/fwidth bands, pipeline sample mask,
alpha-to-coverage and derivative-producing early-Z deferral) and validation
(flat derivative rejected at pipeline creation, centroid derivative accepted,
third-location derivative rejected at draw validation).
`msaa_centroid_deriv_rtl` passes in 482.15 s over the bounded 4×4 subset:
5 attachment dumps, 0 RefBackend-vs-RTL byte differences; cent4/cent8 draw
10 fragments each (raster 1,947 assemble+raster, FS 3,049, ROP 921 cycles,
32 FS invocations); cderiv4 defers early-Z loudly for derivative records
(FS 4,073 / ROP 1,945); cderiv8 exercises alpha-to-coverage + sample mask
(FS 4,073 / ROP 921); cderiv4_shaded min 0.5 emits 20 fragments (FS 4,073 /
ROP 1,945). Bounded raw `msaa_centroid_deriv_raw_rtl` passes in 64.71 s:
7 cases, 36/36/36/36/36/72/248 fragments, 91,392 record bytes byte-exact
against the independent model (raster 976/986/986/986/986/2,010/5,082
cycles), derivative lines identical between centroid and non-centroid, 8
partial pixels per 4×/8× differing from centre and lowest sample, and four
negative faults. Targeted RTL regressions (`-j2`, wall 1,863.65 s):
`centroid_fractional_rtl` PASS 1,119.45 s (0 RefBackend-vs-RTL byte
differences) and `sample_shading_rtl` PASS 1,863.64 s. Host CTest
`-E 'sim|rtl'` 56 rows: 54 pass + 2 skip in 17.39 s; Python suite 577
tests / 5 skipped; CTest `json-v1` 139 rows / 81 SKIP entries; fresh
`JOBS=2 scripts/build_sim.sh` Verilator 429.724 s (67 modules, 289 C++
files, 2,248.9 MB alloc).

**G6.5b MSAA stencil and fast-clear evidence.** The ROP gains per-sample
8-bit stencil on D24S8 (stencil packed in each sample word) and D32S8
(separate N-byte-per-pixel stencil array at N-byte-aligned `stencilBase`)
with all eight compare functions, pass/fail/depth-fail operations and
read/write masks, plus MSAA fast clear of 1..4 RGBA8 colour targets and
D32_SFLOAT/D24S8/D32S8 depth/stencil arrays. `PYTHONPATH=sw:tests python3 -m
unittest tests.test_rop_model` passes 81 tests (new per-sample stencil ops,
depth interaction, D32S8 8x masks, 4x/8x colour+depth+stencil clears, resolve
and loud D24/resolve-mode/alignment negatives). The standalone ROP bench
`python3 tests/rop/run_rop.py --random 100` passes 54/54 directed jobs
(6,881 ROP cycles) plus 100/100 random trials, including the new 4x/8x
D24S8/D32S8 stencil and MSAA clear/resolve jobs, and the host-window
differential `python3 tests/graphics/run_rop_v2.py --sim
build/obj_dir/aurora_sim` passes 10/10 cases including 4x MSAA D24S8 stencil
replace+resolve, 8x MSAA colour+depth+D32S8 stencil fast clear and 4x MSAA
D32S8 separate-stencil masking. `msaa_stencil_host` passes in 0.51 s: 4x/8x D24S8/D32S8 stencil
edge/interior pass/fail/depth-fail ops with per-sample depth/colour/readback
match the independent model; render-pass clears for D32_SFLOAT/D24S8/D32S8,
dynamic-rendering D32 clears (0 byte differences vs render pass) and
`vkCmdClearColorImage`/`vkCmdClearDepthStencilImage` (stencil preserved) match
the model; validation accepts MSAA non-RGBA8 colour formats and keeps
unsupported usage/resolve combinations and stencil on D32_SFLOAT loud.
`msaa_stencil_rtl` passes in 1595.29 s on `AURORA_VK_BACKEND=sim`: all 24
dumps (172,032 bytes per backend) are byte-identical RefBackend vs RTL with
`test_msaa_stencil: PASS`; RTL stencil draws ran 272/158-162/272 fragments
with ROP 15,264/9,120/11,168 cycles (4x D24S8), 19,360/12,192/12,192 (4x
D32S8), 16,288/11,168/12,192 (8x D24S8), 21,408/14,240/13,216 (8x D32S8),
and 16x16 MSAA clear jobs 928-1,952 ROP cycles. Targeted regressions
`rop_v2_rtl` (259.36 s), `earlyz_rtl` (306.72 s) and `mrt_msaa_rtl`
(510.66 s) pass on the new simulator, and host CTest (43/43 non-RTL rows,
including `sample_shading_host`, `msaa_pipeline`, `mrt_msaa_host`,
`rop_v2_host`, `msaa_stencil_host`) passes; the legacy 64x64 raw `msaa_rtl`
row and the long `msaa_pipeline_rtl`/`sample_shading_rtl` rows were not rerun
because their -O0 simulator time exceeds the bounded test budget (the host
counterparts and the bounded 16x16 `msaa_stencil_rtl` row own the regression
proof).

**G6.5c MSAA colour breadth and depth/stencil resolve evidence.** The ROP
gains RGB10A2/sRGB8_ALPHA8/RGBA16 per-sample MSAA colour storage (RGBA16 is
two u32 words per sample, 8 bytes/sample; target-0 only in MRT), exact
per-field colour resolves (stored 8-bit channel bytes for RGBA8/sRGB8, 10:10:10:2
fields for RGB10A2, four 16-bit fields for RGBA16), per-target blend/mask and
fast clear in every format, and separate depth/stencil resolve mode/base
registers at `0x049c..0x04a8` (depth SAMPLE_ZERO/AVERAGE/MIN/MAX on raw depth
with 24-bit quantization in the ICD path; stencil SAMPLE_ZERO/MIN/MAX, stencil
AVERAGE and both-NONE loud; mode NONE for one aspect preserves that aspect).
The ICD adds mixed-format 4×/8× MRT colour validation and allocation/readback,
`vkCreateRenderPass2` + `VkSubpassDescriptionDepthStencilResolve` depth/stencil
resolve attachments (with 1× matching-format/extent/usage checks and an RTL
resolve-only ROP path), dynamic-rendering D32 depth resolve
(`resolveMode`/`resolveImageView`), per-format `vkCmdResolveImage` colour
resolve, and loud validation for unsupported resolve modes, mismatched/bad
attachments, secondary RGBA16 targets and invalid MSAA usage. `test_msaa_breadth`
passes on the host in 0.25 s (8×4 mixed-format MRT at 4×/8×, four render-pass2
depth/stencil resolve cases across D24S8/D32S8/D32, dynamic D32 resolve,
negative matrix) and `msaa_breadth_rtl` passes in 631.61 s with 23 dumps and
0 RefBackend-vs-RTL byte differences (`test_msaa_breadth: PASS`; mixed MRT
draws 64/65 fragments, FS 12,265/18,409, ROP 9,112 cycles; resolve draws
24-25 fragments, FS 2,025, ROP 1,944 cycles; resolve-only ROP jobs 920
cycles). `PYTHONPATH=sw:tests python3 tests/graphics/run_rop_v2.py --sim
build/obj_dir/aurora_sim` passes 15/15 cases including 4× RGB10A2, 8× sRGB8
and 4× RGBA16 MSAA blends/resolves plus D24S8 depth-average/stencil-max and
D32S8 sample-zero/min resolve; `tests.test_rop_model` passes 86 tests (full
Python suite 534 tests / 5 skipped in 6.88 s). Targeted RTL regressions stay
green: `rop_v2_rtl` 260.03 s, `earlyz_rtl` 284.16 s, `mrt_msaa_rtl` 532.02 s;
host CTest `-E 'rtl|sim'` passes 46 tests + 1 CTS skip in 4.86 s (including
`msaa_stencil_host`, `msaa_breadth_host`, `rop_v2_host`, `msaa_pipeline`).
Long legacy rows (`msaa_stencil_rtl`, `msaa_pipeline_rtl`,
`sample_shading_rtl`, 64×64 raw `msaa_rtl`) were not rerun because their
`-O0` simulator time exceeds the bounded test budget.

**G6.5j opt-in wide ROP profile evidence — landed (default unchanged).**
`AuroraConfig.ropWide` (`AURORA_ROP_WIDE=1`) and `ROP_WIDE_CTL` mode 1 select a
bounded dual-lane 1× pair path in `ROP.scala` (`ROP_WIDE_CFG/CTL/JOBS/
FAST_JOBS/PAIRS/FAST_FRAGS/FALLBACK_FRAGS/HAZARD_PAIRS/COLLISIONS/
COLOR_SKIPS`, disjoint window `0x1ed8..0x1efc`); the continuation adds
`ROP_WIDE2_CTL` group mode 1 (`ROP_WIDE2_CFG/CTL/FAST_JOBS/QUADS/FAST_FRAGS/
FALLBACK_FRAGS/HAZARD_QUADS/COLLISIONS`, disjoint window
`0x20e0..0x20fc`) for a bounded four-lane quad path on the same eligible 1×
single-target job class. Pair-/quad-local depth, optional separate-stencil and
colour 64-byte line buffers read each unique line once and write each dirty
line once with combined byte strobes; lane k tests/blends against the lowest
earlier matching lane's updated buffer so same-pixel/same-line collisions,
depth writes, packed D24S8/separate D32 stencil ops, blend modes, channel
masks, bounds/bias and all colour formats match the serial model byte-for-byte
for every collision subset. Out-of-range quads/pairs and 1–3 record tails use
the exact serial path; MSAA/MRT/early-Z/Hi-Z/clear/resolve jobs stay serial
with an optional zero-write-mask colour-RMW skip and report fallback evidence;
reserved mode/group selectors 2/3 and mode 1 on a default build fault 3
without touching memory. `tests/test_rop_wide.py` + `tests.test_rop_model` +
`tests.test_host_regs` pass 125/125 tests. Standalone opt-in bench
`tests/rop/run_wide.py` passes **83/83** jobs byte-exact with exact
`ROP_WIDE_*`/`ROP_WIDE2_*` counters: pair cycles 201->190 independent, 201->138
same-line, 123->104 same-pixel collision, 101->70 D24S8, 125->86 D32, 69->56
all colour formats, 126->94 odd tail, 77->64 query, 73->57 bounds/bias, 51->45
MSAA zero-mask skip (clear/early-Z/resolve unchanged 81/65/1,025; sparse
mixed-pass 65 vs 59); quad cycles 201->188 independent, 201->116 same-line,
159->116 collision, 101->59 mixed hazard, 101->59/125->65 D24S8/D32 stencil,
87->59 all colour formats, 126->83/176->133 tails, 77->61 query, 73->59
bounds/bias (clear/early-Z/MSAA-resolve unchanged 81/65/251); full Python
suite 636 tests / 5 skipped OK. Fresh default
build (`JOBS=2 scripts/build_sim.sh`) reports ABI `L2 266 / GpuMcu 233 /
CP 416 / ROP 124 / CU 236`, Verilator 455.011 s (2,481 MB alloc), smoke
1,018/6,138/3,066 and G3 297/`max_pending=2` unchanged; default host raw
passes 8/8 mode-0 jobs with zero counters plus five mode/group rejections,
and CTest JSON is 172 rows / 104 skip entries (host filter 62).

**G6.5j.3 opt-in bounded wide early-Z pairing — landed (default unchanged).**
`ROP_WIDE3_CTL` (`0x2664`) under `ROP_WIDE_CTL` mode 1 selects 0 serial
fallback (default), 1 2-lane pair or 2 4-lane quad early-Z grouping; mode 3
faults 3 under wide mode 1 and is ignored in mode 0. Eligibility is bounded to
1× non-Hi-Z early-Z jobs: unique depth/optional-stencil line reads are shared
per group, the invariant depth/stencil/bounds/bias test is evaluated once for
all lanes with no attachment writes, and survivors compact in exact stream
order with full 64-byte record bytes. Out-of-range groups and 1–3 tails fall
back to the serial path at the same stream index; Hi-Z, 4×/8× MSAA, clear,
resolve and non-early-Z jobs keep the exact serial path and report fallback
evidence. The disjoint `ROP_WIDE3_*` window `0x2660..0x2684` (inside
`0x2660..0x26bf`) exposes CFG/CTL plus jobs/fast-jobs/groups/fast-fragments/
passed-fragments/fallback/hazard-groups/collisions counters; existing
`ROP_WIDE_*`/`ROP_WIDE2_*` windows and default serial cycles are unchanged.
Evidence: `tests.test_rop_wide` adds wide3 config/rejection, model-
equivalence (all eight compares, D24/D24S8/D32 stencil, bounds/bias, OOR) and
Hi-Z/MSAA fallback cases; Python suite **728 tests / 5 skipped OK** (6.65 s);
standalone opt-in `tests/rop/run_wide.py` passes **277/277** jobs byte-exact
with exact wide/wide2/wide3 counters (directed + 80 seeded-random early-Z
trials, 0 failures) and measured cycles independent 65→64 (pair 1.02x)/59
(quad 1.10x), same-line 125→106 (1.18x)/88 (1.42x), collision 57→48 (1.19x)/
39 (1.46x), D24S8 65→47 (1.38x), D32 81→51 (1.59x), bounds/bias 57→48 (1.19x)/
39 (1.46x), 5/7 tails 80→78/73 and 110→103 (Hi-Z 171, MSAA-early-Z 51, clear
81 fallback cycles unchanged); opt-in ROP elaboration 40 s, Verilator 47.393 s
(elab 0.731 / cvt 5.182 / bld 40.464; 2.553 MB sources / 5 modules / 16.352 MB
in 18 C++ files / 185.090 MB alloc). Fresh default `JOBS=2 scripts/build_sim.sh`
PASS (wall 6,445 s with lock wait): ABI `L2 275 / GpuMcu 240 / CP 437 / ROP
134 / CU 238` OK, blocks `L2 8.885 / GpuMcu 2.254 / CP 2.508 / ROP 22.306 /
CU 282.182 s`, Verilator 627.281 s (73 modules, 271.590 MB sources ->
236.929 MB in 328 C++ files, 2,499.398 MB alloc); default host raw 9/9 mode-0
jobs zero counters + 6 fault-3 rejections, smoke 1,018/6,138/3,066 and G3
297/`max_pending=2` exact; CTest JSON 189 rows / 115 skip entries, targeted
`rop_v2_host`/`earlyz_stencil_host`/`hiz_multi_host` pass and
`rop_wide_raw_rtl` skip-77 (opt-in full-system simulator unbuilt). Integration
fixes: `ProtectedDoorbell.cachePolicy := 0.U` (master 04a7a25) and duplicated
A5d.2 CTest footer removed (master 8b849de equivalent). Details in docs/06 §9
and docs/perf §3.19.

**G6.5j.4a opt-in bounded wide 4× MSAA early-Z/Hi-Z grouping — landed
(default unchanged).** `ROP_WIDE4_CTL` (`0x2724`) under `ROP_WIDE_CTL` mode 1
selects 0 serial fallback (default), 1 2-lane pair or 2 4-lane quad grouping
for eligible in-bounds 4× MSAA early-Z fragment jobs with optional Hi-Z; mode
3 faults 3 under wide mode 1 and is ignored in mode 0. Two/four 128-byte
records (line 0 plus side line) are fetched into lane registers, a whole-group
bounds precheck falls back before writes at the same stream index, active-lane
Hi-Z lookup runs in lane order with the exact serial tile masks/skip counters,
each unique depth/optional-D32-stencil line is read once per group, all lanes'
per-sample depth/stencil/bounds/bias tests evaluate together, and survivors
compact both 64-byte lines in exact stream order. Clear, resolve, MRT, 8×,
non-early-Z, out-of-range and 1..3 tail records use the exact serial path. The
disjoint 12-register `ROP_WIDE4_*` window `0x2720..0x274c` (inside
`0x2720..0x277f`) exposes CFG/CTL plus jobs/fast-jobs/groups/fast-frags/
passed-frags/rejected-frags/fallback/hazard-groups/collisions/Hi-Z-skips; the
`wide4Mode` input and ten evidence outputs exist only when `ropWide` is built,
so the default `ROP` block ABI stays 134 ports with unchanged cycles/pixels.
Evidence: `tests.test_rop_wide` adds wide4 reserved/ignore/model-equivalence,
all-format/Hi-Z/stencil/bounds/OOR and strict serial-fallback cases; standalone
opt-in `tests/rop/run_wide.py` passes **397/397** jobs byte-exact with exact
wide/wide2/wide3/wide4 counters (including 40 directed wide4 jobs and 80
seeded-random 4× MSAA early-Z/Hi-Z jobs; 0 failures): pair/quad cycles
independent 81→76/73 (1.07x/1.11x), same-line/pixel 97→84/77
(1.15x/1.26x), 5-tail 120→114/111 (1.05x/1.08x), 7-tail quad 166→157 (1.06x),
mixed Hi-Z 360→359/352 (1.00x/1.02x), D24S8 stencil 374→360 (1.04x), D32
stencil 396→398 and all-Hi-Z-reject 332→334 (bounded near-neutral); clear/
resolve/MRT/8× fallback serial paths and wide4 counters exact, mode-3 fault 3
and mode-0 selector ignored. Opt-in ROP elaboration 38 s, Verilator 68.524 s
(elab 0.949 / cvt 7.870 / bld 58.441; 2.811 MB sources / 5 modules / 19.751 MB
in 19 C++ files / 304.336 MB alloc). Details in docs/06 §9 and docs/perf
§3.19.

**G6.5j.4b opt-in bounded per-fragment atomic colour RMW — landed (default
unchanged).** A separate opt-in profile (`AuroraConfig.ropAtom`,
`AURORA_ROP_ATOM=1`, own `build/rtl-rop-atom*`/`build/rtl-blocks-rop-atom*`/
`build/obj_dir_rop_atom` directories) adds a disjoint 20-register `ROP_ATOM_*`
window at `0x2540..0x258c` (`END 0x2590`, inside the assigned
`0x2540..0x259f` range): CFG (`0x00ff0417` when built, 0 on default), CTL
(mode 0 off/serial, 1 atomic, 2/3 reserved), OP (format RGBA8_UINT/R32_UINT,
ops ADD/MIN/MAX/AND/OR/XOR/EXCH/CAS in bits [7:4], reserved encodings fault
3) and 17 per-job counters. The bounded integer-colour contract reinterprets
the existing 64-byte fragment record (`colorFormat=0`, 4 B/pixel, single 1x
target): word 6 is the source operand, word 4 is the full 32-bit CAS compare,
RGBA8_UINT applies unsigned per-byte operations with wrapping ADD and R32_UINT
applies a 32-bit unsigned operation; the 4-bit write mask gates byte lanes.
Eligible depth/stencil-less jobs with >=4 fragments process 4-fragment groups
over four lane-local 64-byte line buffers: whole-group bounds precheck, unique
line loads, strict lane-order forwarding for same-line/same-pixel hazards and
one union-strobe writeback per touched line; out-of-range groups and 1..3
tails use the strict serial atomic path, as do depth/stencil-enabled eligible
jobs. Non-RGBA8 formats, MSAA, clear, early-Z/Hi-Z, resolve, MRT and alpha
flags fall back to the exact existing serial ROP path with deterministic
fallback counters. Reserved/invalid mode/format/op/reserved-bit requests fault
3 before touching memory; mode 0 ignores selectors. Default builds omit the
atom config inputs and 17 evidence outputs from the ROP block ABI (default ROP
stays 134 ports; opt-in atom ROP is 155), keep the host window zero/inert and
every checked-in cycle/ABI/pixel contract unchanged. This is a hardware
ROP-atomic primitive driven by raw ROP jobs, not a claim of Vulkan
fragment-shader attachment atomics. Independent model tests
(`tests/test_rop_model.py`, 9 atom tests; targeted model/wide/host 160/160 OK)
and the opt-in standalone Verilator bench `tests/rop/run_atom.py` pass
**122/122** jobs byte-exact against the independent model with exact counters
(RGBA8_UINT/R32_UINT all eight ops and masks, CAS, same-line/same-pixel group
hazards, line loads/hits/writes, tails 1..9, out-of-range groups, depth/stencil
serial atomic, strict fallbacks, reserved fault-3 rejects, query and seeded
random differentials; Verilator 73.041 s, elab 0.639 / cvt 5.470 / bld 66.129;
2.871 MB sources / 5 modules / 21.136 MB in 20 C++ files / 364.973 MB alloc).
Default host raw `tests/graphics/run_rop_atom.py --default-ok` passes **8/8**
jobs byte-exact with `ROP_ATOM_CFG=0` and the whole window zero/inert; the
fresh default build keeps ROP at 134 ports, ABI
`L2 275 / GpuMcu 240 / CP 439 / ROP 134 / CU 238` OK, and default contracts
exact (smoke 1,018/6,138/3,066; G3 297/`max_pending=2`; L1D/L1I/L2 sources
untouched at 410/306/1,064).
Honest gaps: bounded to 1x single-target integer colour, 4-fragment groups with
no persistent cross-group line cache and no full 4–8 px/cycle throughput claim,
non-integer atomic formats open, and the opt-in full-system simulator raw row
(`rop_atom_raw_rtl`) remains skip-77 while the standalone bench covers the
profile. Details in docs/06 §9 and docs/perf §3.19.

**G6.5h alpha-to-coverage / alpha-to-one evidence.** `alpha_coverage_host`
passes in 0.97 s: 4×/8× RGBA8 threshold sweep columns (ordered
`a*N >= (s+1)*amax` target-0 alpha masks with depth writes and exact resolve),
RGB10A2/sRGB8_ALPHA8/RGBA16 format breadth at both counts, pipeline sample-mask
intersection, per-sample and fractional shading interactions, MRT + src-alpha
blend with both flags (target-0 alpha drives coverage; alpha-to-one forces
each target's source alpha to format max), and the validation matrix
(`alphaToOne` advertised; 1× alpha flags and 2× images rejected). The
`tests.test_rop_model` delta adds 4 tests (96/96 total PASS: ordered masks for
all four formats/counts, alpha-to-one no-blend and src-alpha blend, both flags
combined, and 1×/clear/early-Z configuration faults). `alpha_coverage_rtl`
passes in 498.01 s over the bounded 8×4, 23-attachment subset with 0
RefBackend-vs-RTL byte differences: 4× sweep 40 fragments / 26 passed (raster
1,010 / FS 3,049 / ROP 2,969 cycles), 8× sweep 40/30 (1,010 / 3,049 / 2,969),
4× RGB10A2 and RGBA16 40/32 each (1,010 / 2,025 / 2,969), 8× sRGB8 40/32
(1,010 / 2,025 / 2,969), 4× per-sample shading 128/64 (2,034 / 5,097 / 6,041),
and 4× MRT+blend 40/32 (1,010 / 4,073 / 3,993). Host CTest `-E 'sim|rtl'`
passes and the Python suite is 547 tests / 5 skipped in 6.30 s. Targeted
existing RTL rows `sample_shading_rtl` and `centroid_fractional_rtl` are
rerun on the same build in parallel (`sample_shading_rtl` PASS 1,285.98 s;
`centroid_fractional_rtl` PASS 790.71 s; wall 1,285.99 s), and the default
smoke/G3 contracts stay exact (vecadd 1,018 / saxpy 6,138 / shared_reduce
3,066 cycles; `g3_dual_mem` 297 grid cycles / `max_pending=2`). The RTL alpha
flags use the ordered target-0 threshold masks and format-max source-alpha
replacement documented in docs/05-vulkan.md §5.3 and docs/vulkan-rtl-backend
§5; 1× flags, clear/early-Z raw jobs and unsupported sample counts
fault/reject loudly.

**G6.3e per-sample 4×/8× MSAA early-Z + Hi-Z evidence.** The test-only
`earlyZ` pass now consumes 128-byte 4×/8× records (both 64-byte lines) as well
as 1× records: each covered sample in the record coverage intersect pipeline
sample mask is tested against its own D24/D24S8/D32 depth word and, on
D24S8/D32S8, its per-sample stencil byte with invariant-stencil compare/read
masks, inclusive bounds, constant bias and clamped final depth; a fragment
survives iff at least one covered sample passes and survivors compact in place.
Hi-Z builds its job-local 8×8/16×16/32×32 tile bounds over every stored sample
and rejects only when every covered unmasked sample provably fails the monotone
compare (visible-sample rescue and uncovered-sample non-rescue). Clear/resolve,
NEVER/EQUAL/NOTEQUAL with Hi-Z, mutating stencil state, invariant-stencil
all-fail Hi-Z tile cases, depth-writing Hi-Z, alpha-to-coverage/alpha-to-one,
`>128×128` Hi-Z grids fault 3 or defer loudly while G6.3f makes every depth
compare an exact early-Z point test; derivative-producing records stay on
late-Z. Evidence: `tests.test_rop_model`
passes 101 tests; `tests/rop/run_rop.py --random 100` passes 120/120 directed
plus 100/100 seeded random jobs with 40,680 cycles (705 fragment-path fragments
in 32,434 cycles, 11,727 clear target-pixels in 8,246 cycles);
`earlyz_msaa_host` passes in 1.11 s (D24S8/D32S8 × 4×/8× per-sample stencil,
bounds/bias, clamp and multi-level Hi-Z); `earlyz_msaa_rtl` runs the bounded
raw 4×/8× early-Z/Hi-Z matrix through the full simulator host window in 71.26 s, matching the independent model for every fragment compaction, count and colour/depth/stencil dump on both counts: 4× mixed `2/3/2` (5 fragments, ez_cycles 179), sample-mask `1/1/1` (69), D24S8 stencil-aware `1/1/1` (80), D32S8 `1/1/1` (96), inclusive bounds+bias `2/1/2` (121), 32×32 multi-level Hi-Z `0/4/0` (16 base tiles / 4 rejected, L1 4/0, L2 1/1, levels 3, skipped 4, ez_cycles 3503; 10,234 simulator cycles), and 8× `2/3/2` (183), `1/1/1` (69/80/96), `2/1/2` (125), Hi-Z `0/4/0` (L2 1/1, levels 3, skipped 4, ez_cycles 5807; 12,282 cycles); a manual bounded ICD RTL fast check (4× D24S8 per-sample stencil-aware and
multi-level Hi-Z on the `SimBackend` at 16×16) also passes in 10m45.8 s with
early-Z `272/272/0` (far) and `272/119/153` (near) plus Hi-Z `4/0`+`1/1`
rejections and levels 3; fresh default build 435.795 s; Python suite 561 tests / 5
skipped in 6.10 s; host CTest `-E 'sim|rtl'` 55 rows: 54 passed + `cts_deqp_api`
skip in 46.62 s; CTest json-v1 133 rows / 76 skip rows.

**G6.3f stencil-aware conservative Hi-Z + non-monotone early-Z evidence.** The ROP's three Hi-Z levels carry 80-bit job-local entries (32-bit depth min/max plus 8-bit masked stencil min/max per tile) for invariant D24S8/D32S8 stencil states; a tile rejects a fragment only when every covered unmasked sample fails the monotone depth bound or the tile stencil bounds prove every stored stencil value fails the stencil compare, so no covered sample can pass both. All eight depth compares are exact per-fragment/per-sample early-Z point tests (EQUAL/NOTEQUAL/NEVER/ALWAYS); NOTEQUAL with same-draw depth writes defers loudly in the ICD, and non-monotone Hi-Z or mutating stencil ops fault 3. Evidence: `tests.test_rop_model` passes 107 tests; standalone ROP bench passes 164/164 directed + 100/100 seeded random jobs in 47,377 cycles (781 fragment-path fragments in 38,537 cycles, 12,079 clear target-pixels in 8,840 cycles), including D24S8/D32S8 all-pass/all-fail/partial/multi-level stencil Hi-Z at 1×/4×/8×, all eight stencil compares, bounds/bias and the fault-3 matrix; full Python suite 589 tests / 5 skipped OK in 6.85 s; host CTest `-E 'sim|rtl'` 57 rows: 55 passed + 2 skipped (`shared_mmu_unit`, `cts_deqp_api`) in 40.80 s, CTest json-v1 145 rows / 86 skip rows (unchanged), `earlyz_stencil_host` PASS 1.02 s with the new G6.3f second pass. Raw host-window RTL `tests/graphics/run_msaa.py --only-earlyz-raw --sim build/obj_dir/aurora_sim` PASS in 183.36 s: 4×/8× EQUAL `1/1/1`, NOTEQUAL `1/1/1`, NEVER `0/2/0`, ALWAYS bounds+bias `2/1/2`; D24S8/D32S8 stencil all-fail `0/2/0` (`hz=1/L2=1/skip=2`), all-pass depth-fail `0/2/0`, and partial stencil fallback `1/1/1` (`hz=0/L2=0/skip=0`) match the independent model dump-for-dump through the full simulator host window. Fresh `JOBS=2 scripts/build_sim.sh` exit 0: block `CU` 250.780 s, `ROP` 9.935 s, ABI `L2 251 / GpuMcu 215 / CP 391 / ROP 106 / CU 173` OK, Verilator wall 593.085 s (elab 11.918, cvt 29.848, bld 532.607; 253.018 MB sources, 69 modules, 303 C++ files, 2,300.492 MB alloc). Defaults on the fresh model: smoke `vecadd` 1,018 / `saxpy` 6,138 / `shared_reduce` 3,066 cycles (1,536 words each); G3 `g3_warp_dual` 1,016, `g3_dual_mem` 297 grid cycles / `max_pending=2`, `g3_smem_bank` 1,016, divergence/peel 1,016 + fault code 1; L1D/L1I/L2 sources untouched (410/306/1,064-cycle contracts). The long full-ICD `earlyz_stencil_rtl` row was not rerun beyond host and bounded raw rows.

**Deliverables:** primitive assembly; rasterizer v2; ROP v2; MSAA; TMU;
RTL graphics through the ICD. **Exit criteria:** (a) triangle/cube/textured/
MSAA demos are pixel-exact against the reference and run on RTL; (b) top-left
and shared-edge coverage tests; (c) texture format/filter/derivative tests;
(d) graphics CTS subset passes; (e) depth/blend/MSAA resolve correct; (f)
bandwidth measured with counters, not claimed. **Risks:** feature creep
(mitigation: scope fixed to IMR + MSAA + texture; geometry via compute staging
first) and host-only shortcuts being presented as GPU features (mitigation:
every G6 exit test names an RTL command). **Explicitly deferred:** TBDR, mesh
shaders, ray tracing, a hardware tessellator before measurement, lossy
compression.

### G7 — Front-end, contexts, preemption and firmware

**Status:** partial (multi-ring + per-context hang watchdog + G7.5 user-space
ABI slice + G7.4a nested-IRQ/idle firmware + G7.7 compute workgroup-boundary
preemption/restore + A1c bounded dedicated queue-engine classes/cross-engine
wait/kernel command-interface control ring + A2d queue-state persistence/
device-memory completion records + A2e bounded hardware completion-queue
writer/DMA with IRQ/status evidence, A2g bounded 8-entry pending-event queue/
backpressure and opt-in completion-IRQ coalescing/persistence, and opt-in A2f
bounded mid-workgroup compute checkpoint/restore). The `CommandProcessor` now
has four hardware ring contexts: per-context base/size/head/tail, doorbell,
fence sequence/ack, IRQ status/mask, fault latch, debug scratch, reset and
priority/preempt controls. A command-boundary scheduler applies strict 2-bit
priority and round-robin among equal priorities; a fault or `preempt` request
stops only its own context, so another ring keeps draining. Context 0 keeps
the pre-G7 single-ring register meaning. The RTL is verified by
`tests/cp/cp_tb.cpp` (legacy context-0 ABI), `tests/cp/cp_ctx_tb.cpp`
(independent heads/fences, priority + boundary preemption, reset aborting an
in-flight command of only its own context, fault/reset isolation) and
`tests/soc/run_soc.sh --ring-multi` (two contexts submitted by RV32I
firmware, fresh-line publication, fault isolation, L2-invalidate repair at
the saved head, and post-reset recovery on a new ring base). The `GpuMcu`
firmware addresses any hardware context through `CP_CTX_SEL`; `--mcu-test`
submits to two contexts with independent fences/heads.
G7.6's first increment (G7.6a) adds a **per-context hang watchdog**:
`CP_CTX_WATCHDOG` (BAR0 `0x13ec`) is a cycle threshold selected with
`CP_CTX_SEL`. Its counter is armed only while that context owns an in-flight
command and is cleared at completion, so an idle ring cannot trip it. Expiry
latches fault `0x48` for that context only, records the command head and
opcode in `CP_CTX_HANG_HEAD`/`CP_CTX_HANG_OPCODE`, sets `CP_CTX_STATUS` bit 4
and the context's fault IRQ, and removes only that context from the runnable
set; `CP_CTX_CLEAR_FAULT` or `CP_CTX_RESET` recovers it. The RTL is verified
in `tests/cp/cp_ctx_tb.cpp` (threshold trip, other-context continuation,
clearFault/reset recovery, no idle false trigger) and by the
`tests/soc/run_soc.sh --ring-multi` hang phase (a never-satisfied `WAIT`).
G7.6b adds **precise per-context fault records** for the first fault:
`SIMTCore` latches the faulting PC, the CU fault code, the first lane/warp,
the faulting virtual address and an access type (none/load/store/fetch). The
record reaches the host through the `CU_FAULT*` window
(`0x1424..0x1430`) and the CU `faultRecord` block port, and it travels on
`WgDone` so the CP can latch it per context in
`CP_CTX_FAULT_PC/ADDR/OPCODE/INFO` (`0x1410..0x1420`, selected by
`CP_CTX_SEL`). A CP-originated fault latches the command opcode and zero
PC/lane/address; a CU fault latches all five fields. The record is cleared only
by that context's `CP_CTX_CLEAR_FAULT`/`CP_CTX_RESET` (CU: next launch). The
RTL is verified by `tests/cp/cp_ctx_tb.cpp` phase 10/11 (exact directed CU
evidence, two-context isolation, clear-vs-reset scoping), the
`--ring-multi` CU-fault stage (a `TRAP` kernel at `0x40008` while the other
ring drains) and the `--mmu` instruction-fetch fault case (access=fetch, PC =
faulting VA). Existing fault codes are unchanged.
G7.7 adds **mid-grid preemption and context restore for compute DISPATCH**.
A running grid can now stop after its current workgroup retires (never inside
a workgroup), with the next-workgroup index, the validated dispatch descriptor
(`codeAddr`/`constAddr`/`entryPc`/`GRID`/`BLOCK`) and the engine cursor saved
per context. The ring head stays at the DISPATCH, so the existing per-context
fence sequence/ack, fault evidence, page-table record and scratch are
untouched. Another context runs, and clearing `CP_CTX_PREEMPT` (or writing
`CP_CTX_RESUME`) resumes at exactly the saved workgroup with an identical
workgroup sequence and final memory. Evidence is host-visible through
`CP_CTX_WG_PROGRESS`/`SAVED_WG`/`PREEMPT_STATUS`/`PREEMPT_CYCLES`
(BAR0 `0x14f8..0x1508`). The RTL is verified by
`tests/cp/cp_preempt_tb.cpp` (`tests/cp/run_preempt.sh`: A preempted after N
workgroups, B to completion, A resumed, every fake-CU output word identical;
drain bounded by one workgroup; a held-workgroup negative reports watchdog
`0x48`; a DRAW request reports deferred/unsupported and remains
command-boundary) and `tests/run_preempt_sim.py` (two real compute grids on the
Verilator top, 448 output words word-identical to the uninterrupted run and to
the reference emulator; `savedWg=3`, measured drain 92 cycles). The granularity
is workgroup-boundary by default: there is no default register-file,
shared-memory, mid-instruction, mid-warp or mid-DRAW save/restore, and an
individual workgroup that cannot drain is reported by the watchdog, not
silently paused. The opt-in **A2f** profile extends this path to bounded
mid-workgroup compute checkpoint/restore: on `CP_CTX_PREEMPT` the CU quiesces
at a safe instruction boundary (drained LSU/TEX/fence, completed stores
persisted, no partial instruction/store), rejects active
atomics/barriers/textures/derivatives/unsupported execution-unit state by code
or out-of-budget state/touched-LDS windows, and otherwise spills the complete
SIMT state (GPRs, predicates, masks, divergence/mask-stack, PC, workgroup/thread
metadata) plus touched shared-memory words through a real per-CU 64-byte-line
spill master into the configured GPU/system-memory window. The CP records the
in-flight WG cursor (`PREEMPT_STATUS.bit4`) and resumes by re-launching that
same WG with restore; results are byte-identical to an uninterrupted run across
repeated preempt/resume and two independently checkpointed contexts, with
metadata/counters/fault evidence in the disjoint `A2F_*` window
(`0x1f80..0x1fff`). Default profile-off WG-boundary/DRAW and cycle contracts
are unchanged; mid-DRAW/graphics checkpointing is still open. Details and the
spill format are in `docs/cp-abi.md` §9.6.1; evidence is
`tests/run_preempt_ckpt_sim.py` (`a2f_wg_preempt_rtl`) and the extended CP
bench (`tests/cp/run_preempt.sh`).
**Vulkan 1.3 copy-command breadth (G7/Vulkan 1.3 slice).** The ICD now
advertises `VK_KHR_copy_commands2` and implements the six Vulkan 1.3 core
entry points plus KHR aliases (`vkCmdCopyBuffer2`, `vkCmdCopyImage2`,
`vkCmdCopyBufferToImage2`, `vkCmdCopyImageToBuffer2`, `vkCmdBlitImage2`,
`vkCmdResolveImage2`, with core `vkCmdCopyImage`/`vkCmdBlitImage`): bounded
multi-region buffer copy, buffer↔image and image↔image subresource copies
across mip levels, array layers and 3D z slices with validated/padded
row/height pitches and full-mip compressed copies, nearest (4-byte RGBA8
UNORM/SRGB/UINT/SINT) and linear (RGBA8_UNORM Q16.16 clamp-to-edge bilinear)
blits, and the existing full-image 4×/8×→1× colour resolve through the real
RTL ROP on SimBackend.  Unsupported aspects/formats/filters/sample counts,
non-null pNext transform/extension chains, overlaps and bad offsets/strides
reject loudly at record time with no partial mutation; there is no format
conversion, 2D↔3D copy mixing, depth/stencil copy/resolve or multisampled
copy.  The RefBackend/RTL `copy_commands2_rtl` dump is byte-identical over
2,336 bytes (0 differences) with a real 64-thread storage-image RTL compute
dispatch (2,025 cycles) and two 4×/8× RTL ROP resolve jobs (921 cycles each);
negative/host suites are `copy_commands2_negative_host`/`copy_commands2_host`.
CTest now configures 148 rows / 87 `SKIP_RETURN_CODE` rows.  Limits and exact
validation are in docs/05 §5.8 and docs/vulkan-rtl-backend §5.10.
G7.5's first increment (G7.5a) lands the **user-space half of the
driver/kernel ABI**: opaque contexts with an allocated ASID/VMID, per-context
GPU virtual-address maps over UMA BOs, context-private BOs, hardware queues
with a ring/doorbell and 0..3 priority, sequence timeline fences with
owner-scoped wait/query, and per-context/per-queue fault query and reset. The
mock backend enforces cross-context address/fence rejection and reset
isolation deterministically (`tests/driver/test_libaurora.c`, 415 checks).
`AURORA_ABI_VERSION` is 2. The Verilator script backend rejects
`aurora_context_create()` with `AURORA_ERR_NOSYS`: the CP RTL already has the
`CP_CTX_*` bank/fences/reset, but `sim/main.cpp` has no
program-doorbell-poll/readback command for it and MMIO is not persisted across
runs, so there is no honest simulator path yet. On the Vulkan side the same
CP fence sequence is now used for timeline semaphores: a queue-submission
signal on `AURORA_VK_BACKEND=sim` runs a real `FENCE` command and publishes the
Vulkan value only after `CP_FENCE_ACK` reaches it (`timeline_semaphores_sim`),
while the host RefBackend publishes at submission completion. **No kernel
module, DRM or ioctl layer is included.**
Missing: per-process page tables/IOMMU on the aperture (G4.4/G4.5), hardware
ASID/VMID tagging, a kernel shim, the simulator driver `CP_CTX` submit hook,
mid-DRAW/graphics preemption, general multi-workgroup checkpoint scheduling
beyond the opt-in single-CU A2f compute profile, a general measured preemption
latency budget beyond the workgroup-boundary drain, nested IRQ handling,
CU/rasterizer/ROP drain on per-context reset, first-fault replay (the G7.6b
record is diagnostic, not an architectural snapshot), MCU I-cache/MPU/ECC and
power/clock gating. The RV32I SoC ring publication path is now coherent
for host *stores* (the G4.3 host-write aperture): the host can rewrite a
consumed ring line and ring the doorbell without a manual flush. This is not a
full CPU/GPU coherent fabric (no CPU cache, no IOMMU, no peer-device
coherence); see cp-abi §9.2.
**Verification:** V1/V2 + V3 L1 (V3 not started). **Depends on:** G3, G4.

| # | Work package (ordered) | Deliverable | Done when |
|---|---|---|---|
| G7.1 | CP/queue engine v2: multiple hardware rings (graphics/compute/copy), doorbells, priorities, per-ring fences and IRQs (D7). | RTL + CP TB + ring-wrap tests. | Concurrent rings retire independently; fences are per-ring. **A5d.3 adds two independent async DMA queue rings/CQs/fences/IRQs/fault latches with fair descriptor scheduling over one serialized physical path.** |
| G7.2 | Contexts: per-process GPU page tables (G4), ASID/VMID, context save/restore areas for RF, shared memory, scoreboards and CP state (D8). | RTL + firmware + save/restore tests. | Contexts restore bit-exactly across compute and graphics. |
| G7.3 | Preemption: boundary-first, then warp/triangle boundaries; drain/abort; watchdog; measured latency budget. | RTL + firmware + latency test. | Preemption latency is measured and bounded; a hung context can be preempted. |
| G7.4 | Firmware: GPU system processor scheduler, power/clock gating, error handling, firmware update, interrupt handler; MCU I-cache/MPU/ECC. | Firmware + RTL + boot tests. | Firmware boots, handles IRQs, updates safely and gates clocks. **G7.4a done: nested IRQ + functional idle/wake + safe-boot handshake; G7.4 service-split breadth adds PM/SEC ownership locks, one-shot auth and isolated evidence (`G74_*`); real clock/power gating, live update and I-cache/MPU/ECC open.** |
| G7.5 | Driver/kernel ABI for contexts, VM, queues and fences; document it and drive it from gem5 full-system. | ABI doc + driver + gem5 test. | A multi-process submission sequence runs in gem5 and RTL. **G7.5a done in user space/mock; kernel + gem5/RTL sequence still open.** |
| G7.6 | Reset and fault containment: per-context reset, hang detection, precise fault reporting (PC/lane/address/context). | RTL + fault-injection tests. | A wedged context is reset without resetting the device. |
| G7.7 | Compute mid-grid preemption/context restore: workgroup-boundary pause, saved next-WG cursor + descriptor, another context runs, bounded drain, loud rejection of unsupported mid-command state; opt-in A2f bounded mid-workgroup full-SIMT checkpoint/restore. | RTL + CP bench + two-context/repeated RTL system test + docs. | A preempted grid resumes at the saved workgroup with word-identical output; drain is measured; unsupported states report instead of corrupting; A2f mid-WG dump/restore and rejection matrix pass while defaults stay cycle-identical. |

**Slice status (verified).** G7.1 is **partial**: four independent hardware
rings retire at command boundaries, each with its own doorbell, head, fence,
IRQ status/mask, fault and priority/preempt control. A1c adds per-context
queue-engine class tags (`CP_CTX_ENGINE`: shared/legacy, graphics, compute,
reserved), fair per-class arbitration with independent pending/head/fence
progress, cross-engine `WAIT_OTHER` (legacy/packet opcode 13), CP engine
evidence at `0x16e0..0x1704`, and a firmware-owned kernel command-interface
control ring (mailbox `0x70..0x73`, records over the A2 queue table, evidence
`0x1710..0x173f`) with engine/ring/VM/permission/state validation and fault
recovery. Execution still serializes at the single shared
`DrawEngine`/raster/ROP/CU path by default; A5d.2 adds opt-in CP physical
graphics/compute overlap on two DrawEngine instances with independent queue
heads/fences/IRQs and a bounded same-line write hazard fault. There is still no
default-line overlapping graphics+compute execution, more than four hardware
queues, or a separate translated/multi-queue async copy/DMA engine (A5b/A5c
add bounded synchronous COPY/FILL through the CP and A5d/A5d.3 add an
independent physical async ring DMA master with two independent ring/CQ/fence/
IRQ/fault contexts, completion records/fences/IRQ and compute overlap), host-mmio user doorbell/packet queue hardware, or indirect packet
buffers, and ring-wrap
stress beyond the directed tests remains limited. G7.3 is **partial**: boundary-first
preemption is implemented and tested in RTL; `reset(i)` also aborts an
in-flight CP command without disturbing other contexts (cp_ctx_tb phase 7).
G7.7 adds workgroup-boundary preemption and bounded drain for compute
DISPATCH (save/restore of the next-WG cursor and descriptor; see below), but
instruction/warp-level and mid-DRAW preemption and full RF/shared-memory
save/restore are still missing; a hung command or workgroup can be detected by
the per-context watchdog and then aborted by `clearFault`/`reset`. G7.6 is **partial**: per-context reset, fault
containment, per-context hang detection (threshold, head/opcode evidence,
fault IRQ, no idle false trigger) and precise first-fault records
(CU PC/lane/address/access passed on `WgDone` and latched per context in the CP,
with CP-fault opcode/context evidence) are implemented for CP and CU state;
CU/raster/ROP drain/reset and replay from a fault record are still missing.
G7.5 is **partial**: the user-space context/VM/queue/fence
ABI and its mock-backend isolation tests are implemented (G7.5a), but there is
no kernel module/DRM and the simulator/gem5 full-system sequence has not run.
G7.2 is **partial (first increment)**: each hardware CP context carries a GPU
page-table record (satp root/MODE/ASID, enable, VMID tag) programmed through
`CP_CTX_PT_*`. At a command-boundary context switch the CP muxes the incoming
context's satp onto the per-CU MMUs and uses a small ASID→satp shadow to pulse
flush-by-ASID when cached entries for an incoming ASID cannot be proven to
match its root. `cp_ctx_tb` checks the selection/shootdown
semantics, and `tests/soc/run_soc.sh --ring-multi` runs the same kernel over
the same GPU VAs in two contexts with private page tables (same VA → different
PA) and shows that a page fault in one context does not disturb the other.
Context 0 resets to the legacy physical-address ABI; the global `MMU_*` window
still owns the MMUs when no ring context requests translation. Remaining G7.2 work: a shared
GPU MMU/PASID beyond the per-CU MMU, two-stage translation, remote/device TLB
shootdown, per-context U/S/SUM/MXR, and full save/restore of RF/shared/
scoreboards/CP state.
G7.4's first increment (G7.4a) adds **bounded nested MCU interrupts and a
functional idle/clock-gating policy**. `start.S` saves/restores q0..q3 as well
as the caller-saved GPRs; `MCU_IRQ_MASK` gates CP fence/fault (bit3), trap
(bit4) and preemption (bit5) sources. A fence IRQ that arrives while LAUNCH or
FENCE_WAIT is active is dispatched at a safe point at depth 2
(`IRQ_NEST_MAX`/`IRQ_NESTED_TOTAL`), while a mailbox command that arrives
during an active handler is counted (`IRQ_PENDING_NEST`) and tail-chained after
`retirq`; the in-flight command snapshots `MBOX_IN` before the ACK so the late
command cannot corrupt it, and `IRQ_LOST` stays 0. The firmware enters a
host-programmed idle state after a quiet period with no mailbox, preemption,
CP IRQ or busy context, and a mailbox/doorbell/preemption/fence IRQ wakes it.
The RTL models gating functionally: it counts idle cycles, idle entries, wakes
and per-wake latency in the `0x1520` MCU evidence window. `UPDATE_CHECK`
validates a staged image header (magic/length/checksum) as a safe-boot
handshake; live/A/B/signed update, real clock or power-domain gating,
per-context power states, MCU I-cache/MPU/ECC and a reset sequencer remain
missing. G7.4 service-split breadth adds two independent logical service
channels (`PM` power/clock `0x50..0x5f`, `SEC` update/security `0x60..0x6f`)
with MCU mailbox front-end claim/owner/one-shot-auth control (`0x80..0x84`),
isolated per-service counters/last-accept/reject/fault/auth and domain-state
evidence in `G74_*` (`0x2780..0x27df`), while keeping the reset default open
and the firmware image byte-identical; rejected calls never wake firmware or
mutate `PWR_CTL`/A2c boot metadata. Boundaries: same MCU/flat MMIO (not a
hardware security boundary or separate processors), 8-bit wrapping counters,
reset-clears sessions, no signature/root-of-trust/live flash. Evidence: the G7.4 test was 84 stages / 65,376 cycles; A2 extends the same
`--mcu-test` to 120 stages / 165,556 cycles including nested
hold/tail-chain, depth-2 fence dispatch, idle→wake latency/counters, update
accept/reject and the firmware queue scheduler (priority, packet-mode queue,
workgroup-boundary preempt/resume, fault isolation/reset, legacy regression,
service split); A1c extends it to **139 stages / 408,735 cycles** with the kernel command
interface ring (configure/bad-ring/bad-doorbell, independent graphics/compute
queue dispatch with real vecadd/TIMESTAMP/FENCE, engine/ring/VM/permission/
state faults and clear-fault recovery, enable/disable/query/reset/preempt
controls) and adds `tests/run_a1c_engine_sim.py` (`a1c_engines_rtl`) for real
triangle DRAW + vecadd DISPATCH on dedicated engine classes in both submission
orders, cross-engine waits and preempt/reset isolation; `tests/run_gpu_mcu_sim.py`
asserts every stage.
The remaining named work for this phase is: a shared GPU
MMU/PASID and two-stage translation, a kernel shim and a simulator/gem5
`CP_CTX` submission path, per-context reset/drain of in-flight CU/raster/ROP
state, full context save/restore, replay from a first-fault record,
host-coherent (or uncached) ring publication, real power/clock gating, and a
live firmware-update/boot-ROM protocol. A2d queues persist bounded state in
MCU-surviving model registers and write completion records from firmware; A2e
replaces that write path with one host-configured hardware completion-queue
writer/DMA engine (32/64-byte little-endian records, precise config fault
evidence, completion/fault IRQ status and top-level host IRQ line) integrated
with the firmware scheduler's existing event flow while keeping A2d as the
default when disabled. A2g adds a bounded eight-entry pending-event FIFO (active record plus eight
staged events) with strict in-order atomic record commits, precise full-
rejection/backpressure, opt-in threshold/timer completion-IRQ coalescing (fault
IRQ immediate, default immediate completion preserved) and opt-in warm-
reset configuration persistence. A2h adds a separate top-level
`ProtectedDoorbell` engine with an eight-slot hardware-validated queue table
(write-only owner keys, arm lock/disarm, generation rotation and isolated
owner/queue/tail fault evidence) and one validated message-interrupt vector
that issues real 4-byte device-memory writes with sticky pending/mask/W1C-ack
semantics; the existing device IRQ line (including firmware mailbox/fence
fault IRQ and A2g HWCQ/EVQ completion IRQ) is an edge source. A2h.2 adds the
bounded opt-in multi-vector table in the disjoint `A2H_MV_*` window
(`0x26c0..0x271f`): eight validated target/data vectors with per-vector
enable/mask, sticky pending/W1C acknowledge and delivered counters, ten routed
sources (eight per-queue accepted doorbells, fault and external IRQ edge),
lowest-vector delivery arbitration sharing the legacy line master and loud
reserved/vector/address/busy faults; reset disabled/masked and legacy
single-vector window unchanged. It is a bounded hardware-validated table and
bounded multi-vector message path, not per-process MMIO/IOMMU page protection
or an arbitrary-scale vector ecosystem. Remaining completion-queue/front-end gaps are explicit:
no scatter/gather descriptor ring or multiple hardware rings, no full
per-process protected doorbell/multi-vector message-interrupt ecosystem, no separate
top-level DMA master/engine-cache maintenance beyond the MCU aperture/device
IOMMU path, no chip-power-loss persistence, and partial in-flight-word residue
possible on abort; see `docs/11-gpu-mcu.md` §3.1g/§3.1h/§3.1i/§3.1j/§4.15/§4.16/
§4.17/§4.18 and `docs/06-verification.md`.

**Deliverables:** multi-ring CP; context save/restore; preemption; production
firmware; driver ABI; per-context reset. **Exit criteria:** (a) multi-context
submission and isolation; (b) preemption latency measured and bounded;
(c) save/restore correct for compute and graphics; (d) per-context reset
recovers a hang; (e) firmware boot/update documented; (f) gem5 full-system
drives contexts and preemption. **Risks:** save/restore state explosion and
firmware on the critical path (mitigation: boundary-first preemption and
replay; policy in firmware, fast path in hardware). **Explicitly deferred:**
instruction-level preemption, SR-IOV/multi-GPU, PCIe/DRM.

### G8 — Validation, performance, conformance and release

**Status:** partial (G8.1 first increment). The release gate
[`scripts/run_release_gate.sh`](../scripts/run_release_gate.sh) executes the
G0 matrix plus the release-only rows, checks expected counts and artifact
provenance, and writes a V0–V5 manifest; see
[`17-release-gate.md`](17-release-gate.md). The V5 subset and
expected-failure policy is [`17-conformance.md`](17-conformance.md); no CTS
result exists. **Verification:** all of V0–V5 plus the release gate.
**Depends on:** G0–G7.

**Current levels (first no-rebuild gate run).** **V0 PASS on the gate rows**
(Python 391 tests with 5 documented skips, libaurora 415 checks; V0 closure is
open), **V1–V5 SKIP**, with gem5 **L0** PASS (32 vectors), host Vulkan CTest
17/17 and the LLVM compiler gate 6/6. The **random ISA differential**
increment runs seeds 0..63 × 300 integer-ALU/SETP/MISC and 32 seeds × 200
finite-FP32 instructions through the RTL and compares every GPR/predicate word
with the emulator (`tests/random_isa/run_random_isa.py`); G8.2c adds 32 seeds ×
200 seeded `LDG`/`STG` `.U32`/`.S32` instructions over an initialized 8 KiB
window and compares the whole data region as well as the register dump. It is
a V0/V2 corpus, not full V0 closure: 64/128-bit, unaligned, atomic, shared,
MMU, control flow, fault injection and coverage remain open. The FP run
found four real FPU numerics bugs, now fixed and covered by `aurora.FPUSpec`.
The gem5 **L1 calibration v2** (`g8timing-v2`, `run_gem5_timing.sh --model v2`)
refits eight measured RTL kernels on the current RTL (`master c6ce681`,
1 CU × 2 warps, 4-way L2) with a measured instruction-fetch/icache term and a
control-flow term, worst error 7.7%; v1 remains available for snapshot
comparison. The **held-out v1/v2** set (five kernels not used to fit,
`run_gem5_holdout.sh`) gives 4 PASS / 1 WARN / 0 FAIL on the current RTL
(worst −14.2%, `holdout_strided`; MAPE 6.7%), so the ±15% kernel-cycles target
is met on this five-kernel set. **Queued v3 (`g8timing-v3`)** adds configurable
L1/L2 latency, L1/L2 MSHRs, queue depth and DRAM latency/bandwidth/concurrency:
8-kernel fit worst 7.9% / MAPE 3.5%, held-out 4 PASS / 1 WARN / 0 FAIL
(MAPE 7.6%, worst −13.2%). **Breadth v4 (`g8timing-v4-breadth`)** is an
offline analytical/queued model over the recorded master `0f635fb` RTL tables
for 1/2/4/8/16-slice/banked/QoS L2 (fit MAPE 1.35%, held-out 3.15%, worst
−8.5%), bounded memory controller (active-cycle/latency/CAP checks exact),
sector-fill accounting, 64-bit shared-atomic/COPY-FILL traffic (508 cycles and
20/29 line traffic exact), TMU sampling (fit MAPE 0.27%, held-out worst
−4.80%), ROP-wide deltas (1.06x–1.46x with fallback cycle-equal) and the
banked-RF delta (1,714→1,594 cycles); see `docs/10` §5.6 and
`docs/06` §9. **Structural event hierarchy v5 (`g8timing-v5-structural`)** is
offline discrete-event structural modelling over the same recorded tables:
L1/L2-slice/bank/MSHR/controller/DRAM stages with request/response traces,
QoS ordering, L2 burst fit MAPE 0.88% / held-out exact (peak outstanding
exact), memory-controller contract exact and deterministic synthetic hierarchy
scenarios (row-locality RTL cycles retained fixtures); see `docs/10` §5.7. It
is still not a full gem5 cache-event hierarchy/integration and leaves
coherence/write-back DRAM protocol, two-stage MMU timing, per-phase
sector-fill/controller wall cycles, global 64-bit atomic latency split and
graph/ROP-wide cross-job equations open. These results are regression checks
on recorded sets or synthetic structural scenarios, not general or performance
claims; V3 stays open on the broader structural gaps. The RTL/SoC rows are SKIP because the
worktree has no in-tree simulator/SoC build, and the gate rejects project
artifacts from another checkout. A diagnostic execution of the shared stale
MCU image fails on the current 48-stage list, which is the artifact gap already recorded in
[G0 §6.1](15-g0-baseline.md#61-why-the-mcu-row-failed). There is still no
V0–V5 closure, CTS run, FPGA trial or soak, and V3 remains open on the
held-out timing budget. The G4.2c/A3b L2 scale-out adds six registered CTest
rows (117 total: `l2_unit_rtl`, `l2_slice16_rtl`, `l2_pipe_banked_qos_rtl`,
`l2_integration_rtl`, `l2_pipe_slices16_rtl`, `l2_slices16_integration_rtl`,
with skip-77 behavior for the opt-in 16-slice full model), a deterministic
32-round randomized L2 read/write/atomic mix vs a sequential reference model,
and banked/QoS/row-locality directed evidence (docs/06 §9). It is block-level
verification; V1/V2 closure, formal cache/arbiter properties and coverage
remain open.
G8.2–G8.7 remain open.

| # | Work package (ordered) | Deliverable | Done when |
|---|---|---|---|
| G8.1 | Adopt [14-verification-plan.md](14-verification-plan.md) as the gate matrix; map every V0–V5 test to an owner, command and evidence path. | Gate matrix + scripts. | Partial: the release gate and V0–V5 rows exist; every layer has an entry/exit criterion, but V1–V5 closure is not recorded. |
| G8.2 | V0/V1 closure: constrained-random (UVM-style) and formal for caches, coherence, MMU/IOMMU, arbiters and preemption; functional coverage closure. | TBs + properties + coverage reports. | **Partial:** seeded random ISA differential (64×300 integer ALU/SETP/MISC and 32×200 finite FP32, every GPR/predicate word vs emulator; G8.2c adds 32×200 32-bit `LDG`/`STG` with the data window also compared; G2.8 adds the seeded `mem64` 64-bit `LDG.U64`/`STG.U64` corpus, G2.9 the seeded `atom64` 64-bit global atomic corpus and G2.10 the seeded `mem128` 128-bit vector global corpus, all with the data window compared), directed `tests/run_mem128_sim.py`/`tests/run_mem64_sim.py`/`tests/run_atomic64_sim.py`/`tests/run_alu64_sim.py`/`FPUSpec`/`MmuArbiterSpec` benches, and the L2 unit bench's deterministic 32-round randomized read/write/atomic mix vs reference model (`tests/l2/run.sh --random`) exist; formal, coverage reports and wider memory/control/fault random corpora remain (unaligned, shared, MMU, coalescing stress). |
| G8.3 | V2 closure: SoC full-system workloads plus the fault matrix and long soak. | SoC suite + soak logs. | The workload/fault/soak matrix is green. |
| G8.4 | V3 closure: calibrated timing/cycle model, versioned per RTL revision, with held-out benchmarks and an error budget. | Calibration report `model vN ↔ RTL commit`. | Partial: `g8timing-v2` (8 fit kernels on current RTL, worst error 7.7%, `run_gem5_timing.sh --model v2`) and held-out v2 (5 unseen kernels: 4 PASS / 1 WARN / 0 FAIL, MAPE 6.7%, worst −14.2%, `run_gem5_holdout.sh --model v2`) exist; v1 snapshot tables are retained. **v3 (`g8timing-v3`, the queued hierarchy)** adds configurable L1/L2 latency, L1/L2 MSHRs, request-queue depth and DRAM latency/bandwidth/concurrency, with the memory stall derived from outstanding requests instead of the fitted per-instruction adder: 8-kernel fit worst 7.9% / MAPE 3.5% and 5-kernel held-out worst −13.2% / MAPE 7.6% (4 PASS / 1 WARN / 0 FAIL), both on the recorded current-RTL tables (`--model v3`). **v4 breadth (`g8timing-v4-breadth`, offline analytical over recorded master `0f635fb` evidence)** adds sliced/banked/QoS L2 (`tests/l2` table: fit MAPE 1.35%, held-out 3.15% worst −8.5%), bounded memory controller (exact active cycles/latencies/CAP), sector-fill MSHR accounting, 64-bit shared-atomic/COPY-FILL traffic (exact 508 cycles and 20/29 line traffic), TMU sampling (fit MAPE 0.27%, held-out worst −4.80%), ROP-wide deltas (1.06x–1.46x, fallback cycle-equal) and banked-RF delta (1,714→1,594 cycles); `python3 thirdparty/aurora-gem5/tests/timing_v4.py` and `tests/test_timing_v4.py` (21 tests) enforce budgets. **v5 structural event hierarchy (`g8timing-v5-structural`, offline)** adds an event-queue L1/sliced-banked-L2/MSHR/controller/DRAM model with request/response traces, QoS ordering, L2 burst fit MAPE 0.88% / held-out exact, controller contract exact and deterministic synthetic hierarchy scenarios (`timing_baseline_v5.json`, `timing_v5.py`, `fit_timing_v5.py`, `tests/test_timing_v5.py`, 22 tests); row-locality RTL cycle rows remain fixtures and no gem5 event-queue integration is claimed. Remaining: a full gem5 cache event hierarchy/integration, coherence/write-back DRAM protocol, bank-aware shared timing (the RTL bank probe is observational), divergent-branch coverage, direction checks, two-stage MMU/per-phase sector-fill/controller wall-cycle timing, global 64-bit atomic latency split, row-locality FR-FCFS RTL cycle delta and wider benchmark coverage. |
| G8.5 | V4: synthesis + FPGA/emulation trial with frequency/utilization/power estimates and a 24-hour soak. | Bitstream + report. | The design runs real workloads on the board; the report is recorded. |
| G8.6 | V5: tracked dEQP-VK CTS subset, expected-failure list, validation-layer errors as failures; LLM end-to-end workloads. | CTS results + expected-failure file + LLM report. | The tracked subset passes with no unexplained failure. |
| G8.7 | Release gate: re-run every phase gate from a clean tree; release checklist, evidence table, documentation/link check. | Release checklist + evidence bundle. | Every G phase gate is green from clean; no §6.2 toy failure remains on the supported path. |

**Deliverables:** the complete V0–V5 evidence set; calibration reports; CTS
results with an expected-failure list; release checklist. **Exit criteria:**
(a) every phase gate re-runs green from a clean tree; (b) the random ISA
differential has a stated seed/coverage policy; (c) formal properties cover
MMU/IOMMU, coherence, arbiters and preemption; (d) CTS results are tracked with
an expected-failure list; (e) performance reports state workload/config/method;
(f) no toy failure mode from §6 remains on the supported path. **Risks:**
verification effort grows faster than RTL; CTS is unbounded; there is no hosted
CI (mitigation: a fixed local gate matrix, a subset policy and a soak budget).
**Explicitly deferred:** full Vulkan CTS conformance, silicon/tapeout
qualification, power/thermal lab measurement.

### 4.2 Dependencies, critical path and parallel workstreams

```
G0 ──► G1 ──► G3 ──► G4 ──┬──► G5 ──┐
        │      │       ├──► G6 ──┼──► G8
        │      │       └──► G7 ──┘
        └──► G2 ──────────┘
```

G2 depends on the G1 ABI freeze but may start on AISA v1 and feed G5/G6
lowering. G3 and G2 may overlap. G5 and G6 need G2+G3+G4. G7 needs G3+G4.
G8 closes everything.

| Workstream | Phases | Can start | Blocked by | Notes |
|---|---|---|---|---|
| ISA and compiler | G1 → G2 | G0 | G1 freeze for the ABI; G2 skeleton on v1 | Longest tooling lead time |
| Microarchitecture and memory | G3 → G4 | G1 | G1 | Litmus/formal starts with the G3 model |
| Compute/tensor and LLM | G1 numerics, G5 implementation | G1 (numerics/spec) | G3+G4 for RTL; G2 for compiler | INT8/FP16 MMA is the existing foundation |
| Graphics v2 | spec/TB prep, then G6 | G1 (spec) | G3+G4; G2 for VS/FS | Host rasterization is never evidence |
| Front-end and contexts | G7 | G1 (ABI), G4 (MMU) | G3+G4 | The MCU firmware is the existing foundation |
| Verification | docs/14 V0/V1 now; V2 after G3; V3 in G3/G4; V4/V5 in G8 | now | Blocks as they land | V5 needs G2/G5/G6 features |

**Critical path:** G0 → G1 → G3 → G4 → G5 → G8. G7 is a co-critical path
because G8's release gate needs context/preemption evidence; G2 is the longest
parallel stream; its exit criteria now gate G5/G6 *compiler* quality directly
because there is no second compiler.

**Ordering rules.** (1) An ISA-visible change goes spec → emulator golden
vectors → gem5 L0 gate → RTL; no RTL work starts before the gate is green.
(2) A phase is "done" only per the definition at the top of §4. (3) A partial
phase may ship its foundation, but the docs must say partial and the phase
gate stays open.

## 5. gem5 strategy: from functional model to calibrated architecture model

The current gem5 model is a **functional** model with analytical timing (atomic
DMA, fixed per-instruction adders). It is valuable and stays: it is the ISA
gate. It is not an architecture model. The plan has three levels; each level
must beat the previous one on a defined question, and no level may be used to
claim something it cannot observe.

The verification-level mapping is owned by
[verification plan V3](14-verification-plan.md): **L0** is green and
**L1 calibration v2** exists for eight measured kernels on the current RTL
(`g8timing-v2`, worst error 7.7% against RTL `sm__cycles_active`, including the
measured 2-cycle instruction fetch, 10-cycle icache miss and control-flow
terms; [`10-gem5.md` §5.4](10-gem5.md#54-calibration-v2-g8timing-v2-current-rtl)).
A **held-out v2** validation (five kernels not used to fit; [`10-gem5.md`
§5.4](10-gem5.md#54-calibration-v2-g8timing-v2-current-rtl)) gives 4 PASS /
1 WARN / 0 FAIL, MAPE 6.7%, worst −14.2% (`holdout_strided`). The v1 snapshot
tables are retained in §5.2/§5.3 and stay selectable with `--model v1`. **Queued
v3** (`g8timing-v3`) adds the analytical L1/L2/MSHR/queue/DRAM hierarchy
(8-kernel fit worst 7.9%, held-out worst −13.2%). **Breadth v4**
(`g8timing-v4-breadth`, docs/10 §5.6) covers the post-v3 recorded slices
offline: L2 slices/banked/QoS fit MAPE 1.35% / held-out 3.15%, controller and
shared-atomic/COPY traffic exact contracts, TMU sampling held-out worst
−4.80%, ROP-wide and RF-banking cycle deltas; it is deterministic pure Python
and not wired into gem5's event queue. **Structural v5** (`g8timing-v5-structural`,
docs/10 §5.7) adds an offline event-queue L1/sliced-banked-L2/MSHR/controller/
DRAM model with request/response traces (L2 burst fit MAPE 0.88% / held-out
exact, controller exact, synthetic hierarchy trace deterministic/bounded;
row-locality RTL cycles retained fixtures); it is likewise not wired into
gem5's event queue. L1's small-suite kernel-cycle question is answered on
this build, but the model has no full gem5 cache event hierarchy, no
bank-aware shared timing (the RTL bank probe is observational), no
divergent-branch coverage and only per-warp serialisation; L2 is not started
and no performance claim rests on the model.

### L0 — Functional (current; keep forever)

- **Question answered:** does this ISA/launch/ring/memory-map change execute
  correctly against shared UMA memory?
- **Mechanism:** native AISA interpreter inside `AuroraGPU`; atomic DMA; exact
  architectural state; golden-vector byte comparison.
- **Can validate:** ISA semantics, launch/ring behavior, data flow, firmware
  interaction, memory map.
- **Cannot validate:** timing, bandwidth, occupancy, cache behavior.
- **Gate:** `run_arch_gate.sh` (`--strict` on integration branches).

### L1 — Timing (next)

- **Question answered:** how do queueing, outstanding requests, cache hits and
  warp issue interact at the system level?
- **Mechanism:** replace atomic DMA with **timing** DMA (gem5 timing protocol)
  and an explicit outstanding-request/queue model; model L1/L2 with
  configurable latency, bandwidth, MSHRs and hit rates; model warp issue with
  scoreboards/occupancy; keep the functional interpreter as the execution
  engine (or a trace-driven pipeline model).
- **Can validate:** relative effects of occupancy, MSHR count, cache size,
  L2 slice count, DRAM latency/bandwidth, queue depth, coherence traffic.
- **Cannot validate:** exact RTL pipeline hazards, clock frequency, area or
  power.
- **Gate:** compare against RTL on a microbenchmark suite; require a stated
  error budget (start with ±15% on kernel cycles and ±10% on memory
  throughput; tighten as the model matures — these are targets, not claims).

### L2 — Cycle-level calibrated (target)

- **Question answered:** would this microarchitecture change help, and by how
  much, before spending RTL time?
- **Mechanism:** a cycle-level model of the SM pipeline (schedulers,
  scoreboards, collector, RF banks, LSU/coalescer, MSHRs, caches, L2 slices,
  memory controller) with statistics; calibrate parameters against RTL on a
  fixed suite; version the calibration with the RTL revision.
- **Can validate:** issue utilization, stall breakdown, cache/MSHR pressure,
  DRAM traffic, occupancy tradeoffs, divergence overhead, pipeline depth
  choices.
- **Cannot validate:** timing closure, area/power, physical implementation,
  analog/DRAM protocol details; those need synthesis/PDK/FPGA and lab
  measurement.
- **Gate:** calibration report per RTL revision; a change that moves the model
  must move the RTL in the same direction; otherwise the model is wrong and
  must be fixed before it gates anything.

### Calibration method

1. **Fixed microbenchmark suite:** pointer chase (latency), streaming
   copy/triad (bandwidth), strided/coalesced access (sectors/coalescing),
   bank-conflict matrix (shared memory), divergent branch mix (reconvergence),
   occupancy sweep (warps/SM), atomic contention, GEMM/attention tiles.
2. **Measure RTL** with the PMU counters; record cycles, issue slots, stall
   reasons, L1/L2 sectors, DRAM bytes, queue occupancy.
3. **Fit** the model's parameters (latencies, queue depths, MSHR counts,
   bandwidth, bank timing) with a documented procedure; keep a held-out
   benchmark for validation.
4. **Version** the calibration (`model vN` ↔ RTL commit) and re-run on every
   RTL change that affects timing. A stale calibration is a bug.
5. **Report** error per benchmark and per metric; a single aggregate number
   hides the cases where the model is wrong.

### How gem5 gates changes

- **ISA/architecture semantics:** emulator golden vectors → gem5 L0 gate
  (mandatory, existing policy).
- **Memory-map/coherence/MMU:** gem5 L0/L1 first, then RTL; litmus tests in
  both.
- **Microarchitecture/timing:** gem5 L1/L2 study first, then RTL; the RTL
  measurement must confirm the direction and be recorded; a model-only result
  is a hypothesis, not evidence.
- **Performance claims:** RTL + stated workload + PMU counters + documented
  configuration; gem5 may explain, never replace, the measurement.

### What gem5 cannot validate (say it out loud)

- RTL timing closure, clock frequency, area, power, thermal.
- Exact pipeline hazards and bypass behavior below the modeled abstraction.
- Analog/DRAM protocol details, PHY, signal integrity.
- Driver/OS behavior beyond the modeled firmware.
- Vulkan conformance (that is CTS) or graphics pixel correctness (that is the
  RTL/reference differential).

## 6. Non-goals and what would make this a toy

### 6.1 Non-goals for the real-GPU v2 program

- Full Vulkan CTS conformance; the target is a tracked subset. (Full
  conformance is a later program.)
- Windows/display drivers, video decode, ray tracing, mesh shaders, compute
  audio, multi-GPU, chiplet/multi-die.
- Discrete PCIe/VRAM cards: the target is SoC-integrated UMA. PCIe is at most
  a long-term transport note.
- Host/GPU full MESI coherence with coherent L1s; I/O-coherent L2 with
  non-coherent L1 is the chosen model.
- Lossy general memory compression (framebuffer compression is allowed).
- Per-thread-PC independent thread scheduling in v2 (mask stack first).
- TBDR in v2 (IMR first; revisit only on measured bandwidth/power grounds).
- Sparse tensor formats, FP64, and vendor-specific extensions.
- Performance leadership or FLOPS/bandwidth marketing numbers.

### 6.2 What would make it a toy

Any one of these on the *supported* path is a toy signal; several together are
disqualifying:

1. **Scalar-only cooperative matrix** (or one MMA shape advertised as a
   tensor architecture).
2. **No divergence/reconvergence**, or warp-uniform-only shaders presented as
   a general GPU.
3. **No L2 / no MSHRs / one outstanding request per warp** in the
   "performance" configuration.
4. **No coherence story** with shared CPU/GPU buffers, or atomics that are
   best-effort across masters.
5. **No contexts, ASIDs or preemption**, so multi-process and recovery are
   impossible.
6. **Graphics implemented only on the host** behind the ICD, or no top-left
   rule/quads/perspective-correct interpolation.
7. **No texture unit or MSAA** while claiming a graphics GPU.
8. **A functional-only gem5 model** used to justify microarchitecture or
   performance claims.
9. **A hand-written shader emitter** as the only compiler for a real
   workload set.
10. **Conformance/performance claims without CTS/workload/counters**, or
    invented Vulkan extensions.
11. **No verification beyond "tests pass"**: no differential, no formal, no
    coverage for caches/coherence/MMU.
12. **No implementation target** (synthesis/FPGA) while claiming a real GPU.

## 7. Risks and open decisions

| Risk | Impact | Mitigation |
|---|---|---|
| AISA v2 scope/encoding churn | Compiler/RTL rework, gate churn | Spec freeze at G1; dual-decode v1; only gate-verified changes |
| LLVM backend effort | Compiler track slips, blocks LLM/graphics | Start on v1; keep legacy fallback; restrict initial shader set; measure per-stage |
| Microarchitecture area/timing | 4-scheduler/256 KiB SM not feasible | Synthesis/FPGA trial in G3; fallback 2 schedulers/128 KiB with recorded impact |
| Coherence/IOMMU complexity | Correctness bugs, schedule | Litmus suite, formal on protocol, RISC-V IOMMU reuse, staged L2 first |
| gem5 calibration drift | Wrong architecture decisions | Fixed suite, per-revision calibration, held-out benchmarks, RTL confirmation |
| Preemption state explosion | Schedule and correctness | Boundary-first preemption; replay; per-context reset; expand only if needed |
| Graphics feature creep | Never ships | G6 scope fixed to IMR+MSAA+texture; geometry/tessellation staged; TBDR non-goal |
| CTS effort | Unbounded | Tracked subset, expected-failure list, feature-at-a-time |
| No CI/coverage culture | Regressions | Local gate matrix in G8; optional CI; every phase re-runs all gates |
| Overclaiming | Credibility | Evidence policy: no number without workload/config/method; label bring-up |

Open decisions to settle before/at G1:

1. The exact AISA v2 word width (128-bit recommended) and whether a
   64-bit+extension format is cheaper once LLVM's MC layer is prototyped.
2. The uniform datapath split: a separate scalar issue port vs shared issue.
3. L1 write policy after G4: stay write-through or move to write-back with
   acquire/release invalidate.
4. The GPU/CPU coherence fabric: an ACE-Lite/CHI-class AMBA fabric vs the
   native coherent fabric available on the target SoC.
5. Whether the GSP is RV32 or RV64, and whether it shares the application
   CPU's firmware image/toolchain.
6. Preemption granularity required by the target workloads (boundary vs
   instruction-level).
7. Whether graphics tiling is needed in v2; decide from G6 measurements, not
   up front.

## 8. Evidence and documentation rules

- Every phase's exit criteria are commands or checks; a phase is not done
  because code merged.
- Every ISA/architecture change runs the existing gate:
  [`07-roadmap.md` §7](07-roadmap.md), [`10-gem5.md`](10-gem5.md).
- The layered evidence rules (record the revision, config, command, seed and
  artifact path; skips are not passes) are in
  [`14-verification-plan.md`](14-verification-plan.md) §1.
- Every performance statement names workload, configuration, measurement
  method and counters; otherwise it is removed.
- Every document distinguishes *bring-up baseline* from *target*; the current
  bring-up inventory stays in [roadmap §1](07-roadmap.md) and
  [verification](06-verification.md).
- Links and cross-references are checked; stale "planned/done" labels are
  fixed in the same change that changes the state.

## 9. References (technique sources, not marketing)

Internal: [ISA](01-isa.md), [architecture](02-architecture.md),
[memory model](03-memory-model.md), [Vulkan](05-vulkan.md),
[verification](06-verification.md), [gem5](10-gem5.md),
[LLVM compiler](12-llvm-compiler.md), [MMA](mma.md),
[AI kernels](ai-kernels.md), [perf](perf.md), [SoC](soc.md),
[MMU integration](mmu-integration.md), [CP ABI](cp-abi.md),
[layered verification plan](14-verification-plan.md).

External specifications and public architecture descriptions used for the
technique comparisons:

- [Vulkan 1.3 specification](https://docs.vulkan.org/spec/latest/) and the
  Vulkan memory model; the promoted-extension list in the
  [Vulkan 1.3 version appendix](https://docs.vulkan.org/spec/latest/appendices/versions.html#versions-1.3).
- [SPIR-V specification](https://registry.khronos.org/SPIR-V/specs/unified1/SPIRV.html),
  [SPIRV-LLVM-Translator](https://github.com/KhronosGroup/SPIRV-LLVM-Translator)
  and [LLVM's code-generation documentation](https://llvm.org/docs/CodeGenerator.html).
- The [RISC-V IOMMU specification](https://github.com/riscv-non-isa/riscv-iommu).
- [gem5 documentation](https://www.gem5.org/documentation/) (memory system,
  SimObject and timing APIs).
- [VK-GL-CTS / dEQP-VK](https://github.com/KhronosGroup/VK-GL-CTS) for the
  conformance subset, and the
  [`VK_KHR_cooperative_matrix` reference page](https://docs.vulkan.org/refpages/latest/refpages/source/VK_KHR_cooperative_matrix.html).
- Public architecture descriptions of modern GPU shader clusters
  (independent thread scheduling, convergence barriers, TMA/`mbarrier`,
  sectored caches); public wave32/wave64 and scalar-unit architecture
  descriptions; public SIMD8/16/32 sub-partition scheduler descriptions;
  and public descriptions of tile-based deferred rendering for the TBDR
  comparison.

Vendor performance marketing is deliberately not used as evidence. Numbers in
this document are design targets or gate thresholds, not measurements.
