# Aurora GPU — Real-GPU architecture roadmap

Status: **forward-looking architecture plan.** The current tree is a *bring-up
baseline*: it proves the vertical path (AISA kernels, Chisel/Verilator RTL, CP
ring, rasterizer/ROP, Sv39 on the data path, Vulkan compute subset, gem5
functional gate). It is **not** a production GPU architecture. This document
separates the baseline from the production-grade techniques, records the
technique decisions, and defines the phased plan (**G0–G8**) that turns the
baseline into a real GPU. Current work is labelled *bring-up baseline*
throughout; no performance claim is made here.

Normative companions: [vision](00-vision.md), [ISA](01-isa.md),
[architecture](02-architecture.md), [memory model](03-memory-model.md),
[Vulkan subset](05-vulkan.md), [verification](06-verification.md),
[roadmap](07-roadmap.md), [host integration](09-host-integration.md),
[gem5 model](10-gem5.md), [LLVM compiler](12-llvm-compiler.md). The gem5
architecture gate in [roadmap §4](07-roadmap.md) remains mandatory: an
ISA/architecture change is not accepted without emulator golden vectors and a
passing native-gem5 gate.

## 1. How to read this document

- **§2** is the gap analysis: what the bring-up baseline does, what a real GPU
  does instead, and the cost of each shortcut.
- **§3** is the technique selection: one decision per block, with the
  alternatives that were rejected and the conditions that would reopen them.
- **§4** is the phased plan G0–G8: scope, chosen techniques, exit criteria,
  validation gate and dependencies. A phase is "done" only when its gate is
  green; a feature is "real" only when it runs in the RTL path, not only in a
  host reference model.
- **§5** defines how gem5 becomes a credible architecture model and what it
  cannot validate.
- **§6** lists non-goals and the specific failure modes that would make this a
  toy.
- **§7** records risks and the decisions that are still ambiguous.

"Current" below means *this revision of the tree*, not a claim about the target.
The bring-up items are kept in the history and in
[roadmap §1.1](07-roadmap.md); this plan augments them, it does not erase them.

## 2. Gap analysis: bring-up baseline vs production-grade GPU

The baseline is a coherent vertical slice. Its architecture is deliberately
minimal: one instruction in flight per warp, one outstanding memory request,
one ring, no contexts, no texture unit, no L2 in the top, no coherent memory
protocol, no preemption, and a functional gem5 model with analytical timing.
Those choices are correct for bring-up and wrong for a real GPU. The table
names the shortcut, the production technique, and the tradeoff.

### 2.1 ISA, control flow and data types

| Area | Bring-up baseline | Production-grade technique | Tradeoff / consequence |
|---|---|---|---|
| Encoding | AISA v1: fixed 64-bit word, 5-bit register fields (32 GPRs/lane), 18-bit immediate | Fixed 128-bit instruction word (SASS/Xe-class) or a disciplined 64-bit+extension format; 8-bit register fields, 64–128+ registers/thread, 32-bit immediates, compact literal/constant pools | 64-bit v1 cannot address a real shader register file or encode tensor descriptors without prefixes. A wider word costs I-cache density; keeping v1 costs spills and compiler gymnastics |
| Execution model | One 32-lane warp per instruction, warp-uniform control flow only; `BRA.P` on divergence is a fault | Warp/SIMT execution with explicit divergence and reconvergence (`BSSY`/`BSYNC`/`PBREAK`, mask stack), plus subgroup/warp ops | Without divergence, any real shader with a data-dependent `if` or `while` is rejected. A mask stack is cheaper than per-thread PCs but constrains unstructured control flow |
| Uniform datapath | 16 uniform registers, `*_uni` operand bit; mostly a scalar side-channel | Separate uniform/scalar datapath (AMD SALU, NVIDIA uniform registers) with its own issue and register file, so address/loop/descriptor arithmetic does not consume vector RF bandwidth | A uniform side-channel that shares vector issue slots gives back much of the benefit; a real scalar unit is extra area and another scheduler client |
| Predication | 8 predicates/lane, per-instruction predicate enable/invert | Same idea, but with predicate definition/use tracking and predicate register allocation by the compiler | 8 predicates is adequate for shaders; the missing piece is compiler support and divergence correctness, not more predicate bits |
| FP formats | FP32 with FMA fused in spec but not in RTL (`FMUL`+`FADD`); FP16 scalar in the LLM host path; FP16 MMA now in RTL and gem5 (FP32 accumulate); BF16/FP8/TF32 absent | IEEE-754 FP32 with fused FMA, FP16/BF16 storage and math, FP8 (E4M3/E5M2), TF32 for tensor inputs, defined rounding modes, denormal handling, NaN payload rules | Each format is a datapath and a numerics test surface. Emulator-only FP16 is not a GPU feature; FP8 without a defined scale/rounding contract is a correctness trap |
| Integer/tensor | INT8 and FP16 `MMA.M16N8K16` in RTL (INT8 dot tree; FP16 is a 16-step binary32 chain) and in the gem5 model; no packed INT8 destination; no FP8/INT4/TF32, no `ldmatrix`/async copies | Warp-level MMA (`m16n8k16` FP16/BF16, `m16n8k32` INT8/FP8, `m16n8k8` TF32), FP32 accumulate, packed destinations, sparse variants later; `mbarrier` + async copies | One INT8 shape is a demo, not a tensor architecture. More shapes multiply datapath/verification cost and must be driven by compiler/CTS coverage |
| Addressing | 64-bit VA container, Sv39 only (39 translated bits), 40-bit PA; per-lane addresses serialised through the LSU | Flat 64-bit VA, 48-bit PA (4-level radix), global/shared/constant/private spaces, base+offset and descriptor addressing, unaligned access policy, vector 64/128-bit accesses | Sv39-only and no I-fetch translation blocks large allocations and real contexts. 48-bit page tables cost more walker levels and TLB reach |
| Memory model | `MEMBAR` is a no-op; atomics 32-bit and best-effort across the SoC bridge; no acquire/release semantics | Weak memory model with scoped acquire/release (`.cta`/`.gpu`/`.sys`), cache operators (`.ca`/`.cg`/`.cs`/`.cv`/`.wt`), device-scope SC atomics for all widths, litmus-tested ordering | A no-op fence is a correctness bug in any multi-warp program. A real model needs protocol support in L1/L2 and a litmus suite; it cannot be bolted on by the compiler alone |
| ISA identity | Custom AISA, custom assembler/emulator, no external ABI | Keep AISA as a *GPU* ISA but make it RISC-V-adjacent for ELF/ABI, debug and tooling; not a wholesale RVV switch | A fully custom ISA has no upstream compiler/debugger ecosystem. Adopting RVV wholesale imports a CPU vector model that fits warp-SIMT poorly (see D1) |

### 2.2 Microarchitecture

| Area | Bring-up baseline | Production-grade technique | Tradeoff / consequence |
|---|---|---|---|
| Issue | One warp instruction per CU per cycle; round-robin over "ready" warps; one instruction in flight per warp | 4 warp schedulers per SM (one per sub-partition), each issuing one warp instruction per cycle; 16–32 resident warps; GTO/loose-RR with age tracking | One issue slot and 2–4 warps cannot hide memory latency. Four schedulers multiply RF/operand bandwidth and area |
| Dependency tracking | A warp stalls on *any* memory operation; no scoreboard | Per-warp scoreboard (6+ barrier slots) and per-register dependency tracking; fixed-latency ALU bypass, scoreboard for memory/long-latency/MMA; operand collector decouples RF read from issue | Without a scoreboard, one outstanding load per warp makes latency hiding impossible. A scoreboard and collector add CAMs, bypass muxes and verification states |
| Register file | 32 GPRs/lane, one read/write port per operand in the core; no banking analysis | 64–128+ regs/thread, 256 KiB/SM class RF, multiple banks, wide operand reads, broadcast of uniform values, collector queues | A small unbanked RF serialises operands and caps occupancy. Banking is an area/timing/compiler-allocation co-design problem |
| Branch/reconvergence | Warp-uniform only; divergence faults; `BSSY`/`BSYNC` reserved | SIMT reconvergence stack with explicit tokens, or Volta-style independent thread scheduling with per-thread PCs; at minimum a correct mask stack and forward-progress rule | The stack is cheap but needs structured CFG and can deadlock on divergent spin-wait; per-thread PCs cost area but solve unstructured progress. Start with the stack, test the pathological cases |
| LSU/coalescing | Conservative 4-byte-aligned line coalescer; one outstanding request; per-lane fallback; 64-bit loads/stores fault | Full coalescer with sector masks, same-word store merge, 1/2/4/8/16-byte lanes, per-warp multiple outstanding requests, MSHRs per sector | One outstanding request and 4-byte-only lanes leave most of the memory level parallelism unused. MSHRs and sector masks are where the area and correctness work is |
| L1 | 16 KiB direct-mapped, 64 B lines, write-through, no write-allocate, no MSHR, 512-bit transfer | 32–64 KiB per SM, 128 B lines with 32 B sectors, set-associative, MSHRs, write-through or write-back per policy, tag/data banking, hit-under-miss | Direct-mapped, one-outstanding, 64 B-line L1 turns strided/atomics traffic into a serial queue. Sectors reduce over-fetch; MSHRs add replay/merge complexity |
| Shared memory | 32 KiB single-ported 32-bit array, simple barrier; 64/128-bit LDS/STS are split into 32-bit word transactions (no bank parallelism or swizzle) | 32-bank (4 B) SRAM with conflict-free swizzle, 64/128-bit per-lane accesses, broadcast/multicast, named barriers, async-copy landing, bank-conflict counters | A single-ported array serialises every access and makes GEMM/attention kernels impossible to tune. Banking/swizzle constrains the compiler and the load/store layout |
| L2 | Module exists but `AuroraTop` bypasses it; two 512-bit ports | Sliced, hashed L2 (16+ slices), 64 B lines, set-associative, MSHRs, write-back, ECC, sectored, with a memory controller and QoS | A bypassed L2 means every CU miss is a long-latency system access. Slicing/coherence/ECC are a large verification surface |
| Clocks/area | Single clock, no synthesis target, abstract memory latency | Synthesis/FPGA trial, clock-domain plan, power domains, area/timing budget per block, latency/throughput targets from the model | Without an implementation target, "real GPU" is unverifiable. Synthesis is a schedule risk but cannot be skipped forever |

### 2.3 Memory, UMA and IOMMU

| Area | Bring-up baseline | Production-grade technique | Tradeoff / consequence |
|---|---|---|---|
| Memory system | Two 512-bit masters to a flat 256 MiB Verilator array; 4 MiB SRAM SoC; no L2 in top | Sliced L2 + memory controller + DRAM scheduling (FR-FCFS), ECC, refresh, QoS, address hashing; UMA over the SoC interconnect | A flat array with a fixed latency cannot answer bandwidth or contention questions. A real controller is a block with its own verification and calibration |
| Coherence | None; uncached device mappings and explicit fences assumed | GPU L2 as the GPU point of coherence, I/O-coherent with the CPU's LLC over the SoC fabric (an ACE-Lite/CHI-class AMBA fabric or the SoC's native coherent fabric); L1 non-coherent, acquire/release at kernel boundaries; GPU page-table walkers coherent | Full MESI between CPU and GPU L1/L2 is expensive and unnecessary for a UMA device if the programming model is respected. "No coherence at all" makes shared buffers and CPU/GPU handoff fragile |
| MMU | Per-CU Sv39 TLB + walker on `LDG`/`STG` only; no ASIDs, no privilege checks, no A/D updates, no remote shootdown | Shared GPU MMU with per-process page tables, PASID/ASID, two-stage translation, I-fetch translation, hardware A/D, TLB shootdown, 48-bit VA/PA; RISC-V IOMMU on the SoC | Per-CU walkers duplicate state and cannot support contexts or isolation. A shared MMU + IOMMU is the only credible multi-process design |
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
| Rasterization | Edge functions at pixel centers, clamped bbox; no top-left rule, no 2×2 quads, no perspective-correct interpolation, no early-Z | Fixed-point edge setup, top-left fill rule, 2×2 pixel quads, perspective-correct barycentrics, sample coverage, scissor, early-Z/Hi-Z, depth bounds, stencil | Without the fill rule, adjacent triangles double-shade or leave cracks; without quads, derivatives and texture LOD are wrong. Hi-Z is a bandwidth optimization, not optional at scale |
| ROP | Late depth test + blend, 24-bit depth, one fragment stream | 4–8 pixels/cycle ROP, 32-bit depth + 8-bit stencil, MSAA resolve, 64-bit color, sRGB, blend modes, write masks, fast clear, compression | A single late-Z ROP cannot meet bandwidth or MSAA requirements. ROP is also where framebuffer compression and resolve live |
| Textures | `TEX`/`TXL`/`TLD` fault; no sampler, no texture cache | 4 TMUs/SM, texture cache, bilinear/trilinear/anisotropic filtering, LOD/clamp/wrap, sRGB, shadow compare, integer formats, BC/ASTC decompression, format conversion | Texturing is a datapath plus a cache plus a format zoo. There is no shortcut that is both correct and fast |
| MSAA | None | 4×/8× MSAA with sample positions, coverage masks, per-sample shading, resolve, sample-rate shading control | MSAA multiplies raster/ROP/cache state. Post-processing AA is not a substitute for API sample counts |
| Geometry/tessellation | None | Hardware tessellator (hull/domain) or compute-based geometry first; mesh shaders later; well-defined patch/primitive distribution | Geometry/tessellation is a large block. Compute-based geometry is a credible staging step, but Vulkan tessellation features require the real stages |
| Tiling | Immediate-mode only | Immediate-mode raster is the v2 choice; render-pass tiling/binning is introduced only if measured UMA bandwidth requires it; TBDR is deferred | TBDR helps bandwidth/power on mobile-class UMA but changes synchronization, memory layout and the driver. Do not mix it in before the IMR path is correct |

### 2.6 Compute, tensor and the compiler

| Area | Bring-up baseline | Production-grade technique | Tradeoff / consequence |
|---|---|---|---|
| Matrix | INT8 and FP16 `MMA.M16N8K16` in RTL (FP16 is a sequential FP32 chain); MMA stays gated out of the default Verilator system config | Warp MMA with multiple shapes/types, FP32 accumulate, register/shared operands, `ldmatrix`, async pipeline; cooperative matrix lowered to MMA | One shape and one type is a demo. Tensor throughput comes from the pipeline, not the MAC array alone |
| Async data movement | Ordinary loads; no async copy | `cp.async`/TMA-class bulk copies with `mbarrier`, multi-stage shared-memory pipeline, prefetch, async group commit/wait | Synchronous copies serialise memory and math. Async copies need barriers, scoreboards and careful shared-memory lifetime rules |
| Cooperative matrix | Lowered to two MMA ops for both advertised types; FP16/INT8 datapaths and 128/64-bit staging exist in RTL. The RTL `SimBackend` cooperative-matrix execution path is still open | `VK_KHR_cooperative_matrix` lowered to warp MMA, with defined shapes/types and subgroup ops; scalar fallback only for correctness, never advertised as acceleration | A "cooperative matrix" implemented as a scalar loop is the canonical toy. The API must map to hardware MMA to be real |
| Compiler | Hand-written SPIR-V→AISA emitter for a subset | LLVM + SPIRV-LLVM-Translator with an AISA backend; divergence/reconvergence, uniform analysis, register allocation, scheduling, subgroup/cooperative-matrix lowering; hand-written compiler kept as fallback | A hand-written emitter cannot scale to real shaders. An LLVM backend is a multi-quarter investment but is the only path to a credible compiler |
| LLM kernels | Hand-written GEMV/GEMM, INT8/FP16 storage+math, INT8 dot | Cooperative-matrix GEMM/GEMV/attention, quantization (INT8/FP8) with defined scales, async pipeline, tiling chosen by the compiler | Hand-tuned demos do not generalise. Standard Vulkan extensions only; no invented capability bits |

### 2.7 Validation, performance and software

| Area | Bring-up baseline | Production-grade technique | Tradeoff / consequence |
|---|---|---|---|
| gem5 | Functional interpreter + analytical timing, atomic DMA, fixed adders | Functional → timing → cycle-level calibrated model; timing DMA, MSHRs/queues, cache models, DRAM model; stats and calibration against RTL | The current model can validate semantics, not performance. A calibrated model needs a microbenchmark suite, RTL traces and a maintained error budget |
| RTL verification | Verilator system tests, a few module benches, Python models | UVM/constrained-random for blocks, formal for MMU/coherence/arbiters, random ISA differential RTL-vs-emulator, functional coverage, assertion-based verification | System tests alone cannot find corner-case bugs in caches/coherence/preemption. UVM/formal is a large but unavoidable investment |
| Performance | Functional counters and an analyzer | PMU-style counters (issue, stalls, occupancy, sectors, DRAM bytes, queue depth), reproducible workloads, roofline-style analysis with stated assumptions | Counters without workloads are decoration. Never publish a FLOPS/bandwidth number without the workload, configuration and measurement method |
| Vulkan | Compute + headless graphics subset; 17 CTest entries; no CTS | Vulkan 1.3 core subset + standard KHR/EXT extensions; dEQP-VK CTS subset with a tracked expected-failure list; validation layers as failures; no vendor extensions | "Our subset works" is not conformance. A tracked CTS subset is the only honest measure; full CTS remains a non-goal for v2 |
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
wider word. (c) A NVIDIA/AMD binary-compatible ISA: no legal/open path and no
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
area for workloads that are latency- rather than issue-bound; modern NVIDIA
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

**Decision.** Target a 256 KiB/SM register file (64K × 32-bit, the
NVIDIA-A100-class capacity) with multiple banks, wide per-operand reads,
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
preemption, power management or policy changes without RTL revisions. (b) An
x86/ARM application core as the GPU front-end: it drags in a host-class core
and an OS, and duplicates the SoC CPU. (c) Firmware on the main application
CPU: it couples GPU scheduling to the OS and prevents independent reset.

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
early-Z/Hi-Z, stencil, 4× MSAA, ROP with resolve and compression, and a real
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
compiler: SPIR-V → LLVM IR (SPIRV-LLVM-Translator) → LLVM optimization →
AISA backend (TargetMachine/MC layer or a well-isolated IR→AISA emitter) →
AISA binary. The backend implements divergence/reconvergence, uniform-datapath
analysis, register allocation (greedy/linear scan with pressure heuristics),
list scheduling for latency hiding, subgroup/cooperative-matrix lowering and
the AISA ABI. The hand-written compiler remains a fallback until parity.

**Rejected.** (a) Continuing to extend the hand-written emitter: it cannot
scale to real shaders or optimization. (b) GLSLang→SPIR-V→custom codegen
without LLVM: better front-end, same codegen dead end. (c) A vendor compiler:
no open, reproducible path.

**Consequences.** A pinned LLVM/translator toolchain, a new backend and a
long test tail. The ISA must stabilize first (D1), and the backend must be
gated by the same differential/CTS tests as the fallback. **Reopen if** LLVM's
code size/build cost is unacceptable for the project; then keep the
hand-written compiler for a restricted subset, but do not call it a real
shader compiler.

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

## 4. Phased roadmap G0–G8

The old P0–P8 plan in [roadmap §5](07-roadmap.md) is the bring-up-era plan.
It is **not discarded**: P0 (gem5 gate) stays mandatory, P1/P2/P3/P4/P5/P7 map
into the phases below, and P8 (LLVM) becomes G2. The new plan is ordered by
dependency, not calendar time.

A phase exits only when its **validation gate** is green. "gem5 first, then
RTL" means: ISA/architecture semantics are proven in the emulator and the
native gem5 model before RTL work; RTL is the authority for timing and
implementation. Phases G2 and G3 may overlap partially, but G1 must freeze
first.

### G0 — Baseline freeze, measurement and relabelling (bring-up baseline)

**State:** done/ongoing; this is the current tree.

**Scope.** Freeze and label what exists; keep the gem5 functional gate green;
record RTL cycle baselines; keep the Python/CTest/RTL suites green; add the
microbenchmark and stats harness that later calibration needs. No architecture
change in this phase.

**Chosen techniques.** Current AISA v1/RTL/gem5 functional model; existing
CP/ROP/MMU/coalescer; current Vulkan compute subset and LLM demos as
*bring-up baseline*, not product claims.

**Exit criteria.** (a) Every document labels bring-up vs target; (b) gem5
smoke + 8-vector arch gate pass; (c) RTL/SoC/Python/CTest suites pass;
(d) a reproducible baseline table of cycles/issue/stall/cache counters exists;
(e) no document claims conformance or performance.

**Validation gate.** Existing `run_arch_gate.sh`; existing Verilator/SoC
commands in [verification](06-verification.md). No new ISA accepted in G0.

**Dependencies.** None. **Old-plan mapping:** P0 (done), P7 (done/partial),
P5 counters (partial).

### G1 — AISA v2, memory model and reference semantics (new)

**Scope.** Define and freeze AISA v2 (D1, D4, D11 encodings): 128-bit word,
64+ registers, uniform datapath, divergence/reconvergence, FP16/BF16/FP8/
TF32/INT8/INT4, tensor and async-copy encodings, 64-bit flat addressing,
scoped memory model. Update the assembler, reference emulator, golden vectors
and the gem5 AISA interpreter. No RTL implementation in this phase.

**Chosen techniques.** Warp-SIMT with mask stack; explicit reconvergence;
weak memory model with scoped acquire/release; RISC-V-adjacent scalar/ABI
conventions; spec-first workflow.

**Exit criteria.** (a) ISA/spec documents updated with encodings and
semantics; (b) assembler round-trip and emulator implement every new
instruction; (c) divergence and memory-model litmus vectors pass in the
emulator; (d) the gem5 interpreter executes all new vectors; (e) the gate
runs with `--strict`; (f) no RTL change is required to claim G1.

**Validation gate.** Emulator golden vectors + native gem5 gate (extended).
An ISA change without gate evidence is rejected.

**Dependencies.** G0. **Old-plan mapping:** P2's ISA/MMU semantics, P1's MMA
encodings and the LLVM ABI requirements all feed G1.

### G2 — LLVM shader compiler (new; may start on AISA v1)

**Scope.** Bring up LLVM + SPIRV-LLVM-Translator + AISA backend (D12).
Compile compute shaders first (vecadd/SAXPY/GEMV/GEMM/cooperative matrix),
then graphics VS/FS. Add divergence/reconvergence lowering, uniform analysis,
register allocation and scheduling, and the AISA ABI. Keep
`AURORA_VK_COMPILER=legacy` as the fallback.

**Chosen techniques.** LLVM IR pipeline; SPIRV-LLVM-Translator; AISA
TargetMachine/MC layer; greedy/linear-scan RA; list scheduling; subgroup and
cooperative-matrix intrinsics.

**Exit criteria.** (a) LLVM path compiles the documented shader set and passes
the same Vulkan loader/CTest tests as the legacy compiler; (b) differential
outputs match the emulator/reference within the defined tolerance; (c) the
backend handles divergence and at least one cooperative-matrix shader;
(d) build is pinned and reproducible; (e) performance is reported only with
a workload and counters.

**Validation gate.** Compiler differential + emulator tests; gem5 gate for
any new ISA/ABI; Vulkan CTest suite green on both compilers.

**Dependencies.** G1 (ISA/ABI freeze); partial work can start on v1.
**Old-plan mapping:** P8 becomes G2.

### G3 — Microarchitecture v2 (new)

**Scope.** Implement D2/D3/D5's SM: 4 schedulers, GTO, scoreboards, operand
collector, banked 256 KiB/SM RF, uniform datapath, 16–32 warps, mask-stack
reconvergence, MSHR/sectored L1, 64/128-bit LSU, banked/swizzled shared
memory, async-copy landing, PMU counters. Retire the single-issue
one-in-flight FSM.

**Chosen techniques.** Warp-level latency hiding; scoreboard + collector;
sectored caches with MSHRs; shared-memory banking/swizzle; explicit
divergence.

**Exit criteria.** (a) Unit benches for scheduler/RF/scoreboard/LSU/cache;
(b) system kernels (vecadd/SAXPY/reduction/GEMM) run with the new pipeline;
(c) a cycle-level model is calibrated to RTL (§5); (d) occupancy/stall
counters explain the measured cycles; (e) no regression in the gem5 gate or
Vulkan compute tests; (f) an area/timing trial (synthesis or FPGA) is
recorded.

**Validation gate.** RTL system/unit tests + calibrated model; gem5 gate for
ISA-visible changes.

**Dependencies.** G1; can overlap G2. **Old-plan mapping:** P2 coalescer
phase 2 and the scheduling item in [architecture §2.1](02-architecture.md).

### G4 — Memory/UMA, MMU/IOMMU and coherence (new)

**Scope.** Implement D5/D6: sliced write-back L2 + memory controller + ECC +
zero/constant compression; I/O-coherent L2, non-coherent L1 with
acquire/release; shared GPU MMU with per-process page tables, PASID/ASID,
I-fetch translation, hardware A/D, TLB shootdown; RISC-V IOMMU on the SoC;
48-bit VA/PA; UMA memory map and QoS in [host integration](09-host-integration.md).

**Chosen techniques.** Hashed L2 slices; write-back L2; sectored caches;
I/O-coherent fabric; RISC-V IOMMU two-stage translation; scoped memory model.

**Exit criteria.** (a) Coherence/memory-model litmus tests pass on gem5 and
RTL; (b) IOMMU isolation test (one context cannot DMA another's memory);
(c) UMA boot with CPU+GPU and real system memory; (d) I-fetch translation and
ASID shootdown tests; (e) L2/MSHR/ECC error-injection tests; (f) gem5 timing
mode reports queue/bandwidth stats.

**Validation gate.** gem5 first (memory-model/architecture change), then RTL
block/system tests; litmus suite; IOMMU fault-injection.

**Dependencies.** G1, G3. **Old-plan mapping:** P2 (MMU) and P6 (SoC/UMA).

### G5 — Compute/tensor and LLM (new)

**Scope.** Implement D11: FP16/BF16/FP8/TF32/INT8/INT4 MMA, FP32 accumulate,
register/shared operands, `ldmatrix`, TMA-class async copy + `mbarrier`,
multi-stage pipelines; lower `VK_KHR_cooperative_matrix` and the standard
LLM extension set; build GEMM/GEMV/attention kernels with quantization.
Remove the "INT8 MMA gated out of the bring-up configs" caveat for the
target config (still gated in the default Verilator config: the MMA-enabled
full-top C++ build exceeds the current host memory budget).

**Chosen techniques.** Warp MMA; async copy/TMA; cooperative matrix →
MMA; standard Vulkan extensions only; defined quantization scales/rounding.

**Exit criteria.** (a) Numerics suite for every advertised shape/type;
(b) cooperative-matrix CTS subset passes; (c) LLM kernels run on RTL and
gem5 with counters; (d) the compiler (G2) lowers the same shaders;
(e) no scalar fallback is advertised as acceleration; (f) a stated-workload
performance report exists, or no performance claim is made.

**Validation gate.** gem5 ISA gate; RTL unit/system tests; compiler +
Vulkan CTS subset.

**Dependencies.** G1, G2, G3, G4. **Old-plan mapping:** P1 (LLM/matrix).

**Status (partial, FP16 + wide staging landed).** The FP16 half of the
matrix path is now real on both models:

* `MMA.M16N8K16.F16` executes in the native gem5 AISA interpreter
  (binary32 round per k step) and in the RTL `MMAUnit` (16-cycle sequential
  FP32 chain with exact FP16→FP32 conversion); `SIMTCore` accepts both
  class-6 ops.  The gem5-first gate vector
  `thirdparty/aurora-gem5/tests/programs/gemm_mma_f16.s` passes in
  `run_arch_gate.sh` alongside the existing vectors.
* The cooperative-matrix staging widths are implemented: `typ=6/7`
  64/128-bit global/shared/constant accesses (four or two registers per
  lane) are split into aligned 32-bit LSU transactions with the documented
  alignment/window faults, including the dedicated `LDS.64`/`STS.64`
  opcodes; wide accesses fall back to the serialised lane path, so the
  coalescer is unchanged.
* `tests/run_mma_f16_sim.py` is the RTL/emulator differential for the
  cross-lane 128/64-bit shared-memory vector (default build) and the FP16
  GEMM (`--mma`, opt-in MMA-enabled top).  The default-build `smem_wide`
  case and four wide misalignment/window fault cases pass word-exactly
  against the emulator; the MMA-enabled full-top Verilator build exceeds
  the current host memory budget (one g++ TU >15 GB), so the GEMM system
  case is provided but not executed.  The executed FP16 RTL evidence is the
  standalone `MMAUnit` bench.

Still open for G5: FP8/BF16/TF32/INT4 shapes and scaling, `ldmatrix` and
shared-memory swizzle/banking, async copies + `mbarrier`, multi-warp
`MMA.SYNC`, the RTL `SimBackend` cooperative-matrix pipeline, and any
performance claim (the FP16 unit is a correctness model, not a tensor core).

### G6 — Graphics v2 on the RTL path (new)

**Scope.** Implement D9/D10: primitive assembly (lists/strips/fans, culling,
guard-band + near/far clip, provoking vertex), correct rasterization
(top-left, 2×2 quads, perspective-correct, scissor, early-Z/Hi-Z, stencil),
4× MSAA, ROP with resolve/compression, real texture units/samplers/cache,
geometry/tessellation (hardware or a documented compute-based staging step),
and graphics pipelines in `SimBackend`/the ICD on the RTL. Host reference
rasterization is removed from the "supported" claim.

**Chosen techniques.** IMR with hierarchical Z; quads; MSAA; texture
cache/TMUs; standard Vulkan graphics features; pixel-exact differential
testing against reference models.

**Exit criteria.** (a) Triangle/cube/textured/MSAA demos are pixel-exact vs
the reference and run on RTL; (b) top-left/shared-edge coverage tests pass;
(c) texture format/filter/derivative tests pass; (d) graphics CTS subset
passes; (e) depth/blend/MSAA resolve are correct; (f) bandwidth is measured
with counters, not claimed.

**Validation gate.** gem5 functional graphics path + RTL pixel-exact tests +
CTS subset; no host-only graphics claim.

**Dependencies.** G2, G3, G4. **Old-plan mapping:** P3 and P4.

### G7 — Front-end, contexts, preemption and firmware (new)

**Scope.** Implement D7/D8: RISC-V GSP firmware, hardware multi-ring CP,
per-process contexts with ASID/VMID, doorbells, scheduling and priority,
command/draw/dispatch boundary preemption plus warp/triangle boundary
preemption, context save/restore, per-context reset and hang detection,
power/clock gating, and a documented firmware/driver ABI.

**Chosen techniques.** RISC-V GSP; hardware queue engine; per-process
contexts; boundary-first preemption; open firmware.

**Exit criteria.** (a) Multi-context submission and isolation tests;
(b) preemption latency measured and bounded; (c) context save/restore is
correct across compute and graphics; (d) per-context reset recovers a hang;
(e) firmware boot/update path documented; (f) gem5 full-system test drives
contexts and preemption.

**Validation gate.** gem5 full-system first; RTL system tests; fault
injection.

**Dependencies.** G4 (MMU/IOMMU), G3. **Old-plan mapping:** the "front-end"
gap not covered by P0–P8; P6's interrupt/boot work.

### G8 — Validation, performance, conformance and release (new)

**Scope.** Implement D13/D14: UVM/random/formal for the new blocks, random ISA
differential RTL-vs-emulator, coverage, PMU/perf tooling, the tracked
dEQP-VK CTS subset, stress/soak, documentation and release criteria. Define
the "real GPU" release gate and re-run every earlier gate.

**Chosen techniques.** Constrained-random + formal; differential testing;
calibrated gem5; CTS subset; reproducible workloads.

**Exit criteria.** (a) Every phase gate re-runs green from a clean tree;
(b) random ISA differential has a stated coverage/seed policy; (c) formal
properties cover MMU/IOMMU, coherence, arbiters and preemption; (d) CTS
subset results are tracked with an expected-failure list; (e) performance
reports state workload/config/method; (f) no toy failure mode from §6
remains on the supported path.

**Validation gate.** The full gate matrix: emulator, gem5 functional +
timing, RTL system/unit, formal, CTS subset, docs link/consistency check.

**Dependencies.** G0–G7. **Old-plan mapping:** P5 (performance) + the
verification gaps in [verification](06-verification.md).

### Dependency summary

```
G0 ──► G1 ──► G3 ──► G4 ──► G5
        │      │      │
        ├──► G2 ──────┴──► G6
        │             │
        └─────────────┴──► G7 ──► G8
```

G2 can start on AISA v1 and finish on v2; G3 and G2 may overlap. G5 needs
G2+G3+G4. G6 needs G2+G3+G4. G7 needs G4+G3. G8 closes everything. A phase is
not "done" because its RTL compiles; it is done when its gate is green and the
docs say so.

## 5. gem5 strategy: from functional model to calibrated architecture model

The current gem5 model is a **functional** model with analytical timing (atomic
DMA, fixed per-instruction adders). It is valuable and stays: it is the ISA
gate. It is not an architecture model. The plan has three levels; each level
must beat the previous one on a defined question, and no level may be used to
claim something it cannot observe.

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
  [`07-roadmap.md` §4](07-roadmap.md), [`10-gem5.md`](10-gem5.md).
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
[MMU integration](mmu-integration.md), [CP ABI](cp-abi.md).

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
- NVIDIA's public Volta/Ampere/Hopper architecture descriptions
  (independent thread scheduling, convergence barriers, TMA/`mbarrier`,
  sectored caches); AMD's public GCN/RDNA descriptions (scalar unit,
  wave32/wave64, GTO scheduling); Intel's public Xe/EU descriptions
  (SIMD8/16/32, sub-partition scheduling); and public descriptions of
  tile-based deferred rendering for the TBDR comparison.

Vendor performance marketing is deliberately not used as evidence. Numbers in
this document are design targets or gate thresholds, not measurements.
