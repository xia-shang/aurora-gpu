# Aurora architecture alignment with AMD's open GPU documentation

Status: **normative architecture reference for the AMD-aligned evolution**
(2026-12-14). `docs/21-graphics-gpu-plan.md` remains the product/graphics
plan; this document maps Aurora to the publicly documented AMD GPU
architecture and defines the phased alignment work.

## 0. Ground rules, licence and reference material

* **Clean-room, public information only.** We adopt *concepts, block
  decomposition and ABI conventions* that AMD publishes or ships in open
  source. No proprietary RTL, firmware binary, patent-encumbered detail or
  register map is copied. Where public documentation is incomplete, the
  Aurora behaviour is defined by this repository and covered by its own
  differential tests.
* **Licence and provenance rules (normative):**
  * This repository is **Apache-2.0** (`LICENSE`). Every contribution must be
    compatible with that licence. Do not paste code, tables, diagrams or
    documentation text from AMD manuals, firmware, VBIOS, headers or
    vendor-provided blobs into this tree.
  * The AMD RDNA 4 / CDNA 4 ISA manuals and XML specifications are
    **reference specifications**, not source material. We may read them to
    understand semantics and independently write our own encoders, tables and
    hardware; keep any required citation short and factual, and do not
    reproduce large tables, figures or manual prose. Bitfield/encoding
    conventions that are required for interoperability are treated as
    interface facts and noted with a citation to the public document.
  * Do **not** copy Linux kernel `amdgpu` code (GPL-2.0) into this Apache-2.0
    repository. Mesa RADV/RadeonSI (MIT) and LLVM AMDGPU (Apache-2.0 with
    LLVM exception) are open references; if any code is ever adapted from a
    permissively licensed project, preserve its copyright/licence header, add
    the project to `THIRD_PARTY_NOTICES`, and prefer an independent
    reimplementation where practical.
  * Do not import AMD firmware/microcode binaries, signed blobs or vendor
    tools. Aurora firmware is built from this repository's own sources.
  * Do not use AMD trademarks or model names to promote Aurora, and do not
    claim AMD ISA/register/driver compatibility. "AMD-style" here means only
    this document's public architectural decomposition; Aurora's ISA remains
    AISA and its ABI remains the Aurora ABI.
  * Every agent working on an A-phase increment must state the public source
    it consulted and confirm that no restricted material was copied.
* **Public references (latest openly documented generation, as of
  2026-12):**
  * *AMD RDNA 4 ISA Reference Guide* (`gfx1200`/`gfx1201`, wave32) and the AMD
    GPU ISA XML specifications (CDNA 1–4 / RDNA 1–4).
  * *AMD CDNA 4 ISA Reference Guide* (`gfx950`, wave64) for compute-queue and
    memory concepts; CDNA 5 (`gfx1250`) has no published ISA yet.
  * GPUOpen architecture material and the open `amdgpu` Linux driver, Mesa
    RADV/RadeonSI, LLVM `AMDGPU` backend and ROCm user-mode sources for
    queue, memory and memory-mapped packet conventions.
* **Scope retained from docs/21.** Graphics GPU with general Vulkan compute:
  no tensor/matrix cores or matrix instructions (so RDNA WMMA / CDNA MFMA
  are explicitly out of scope), no AI/LLM acceleration. Ray-tracing
  acceleration is a graphics feature but is deferred to a later phase.
* **Evidence rule unchanged.** A feature counts only when an emulator/reference
  model and the RTL (or a documented hardware block bench) agree byte/word
  exactly, with the command run through the real ICD/backend path where the
  feature is user-visible.

## 1. Target AMD-style block decomposition

AMD's current public architecture (RDNA/CDNA family) can be reduced to the
following hardware/firmware blocks. Aurora keeps its own microarchitecture but
adopts the same decomposition and responsibilities.

```
                         host driver / user mode  (Vulkan, UMD/KMD)
                                   │   rings, doors, PM4/AQL packets
  ┌────────────────────────────────▼────────────────────────────────────┐
  │ Front-end / scheduler                                              │
  │  • MES-style firmware scheduler (MCU) on KIQ/HQD queues           │
  │  • CP/PFP graphics ring engine + MEC/ACE compute queue engines    │
  │  • GPUVM/IOMMU (VMID + PASID) for CP, DMA, CU and display/scanout │
  │  • doorbells, fences/timeline, preemption, reset/flush by PASID   │
  └───────┬────────────────────────────────────────────┬───────────────┘
          │ draw / dispatch descriptors                 │ relocations, IBs
  ┌───────▼──────────────────────┐          ┌──────────▼──────────────┐
  │ Shader Engines (SE)          │          │ Cache / memory hierarchy │
  │  ┌────────────────────────┐  │          │  L0/L1 V/I/T + LDS      │
  │  │ WGP = 2 CU             │  │          │  L2 slices / MALL-like  │
  │  │ CU = 4×SIMD32 (wave32) │  │          │  Infinity-Cache analog  │
  │  │ scalar unit + SGPR/VGPR│  │          │  memory controller /    │
  │  │ LDS, TMU, export bus   │  │          │  UMA + SLC/DLC hints    │
  │  └────────────────────────┘  │          └─────────────────────────┘
  └───────┬──────────────────────┘
          │ primitives / fragments
  ┌───────▼───────────────────────────────────────────────────────────┐
  │ Fixed-function graphics                                           │
  │  GE/primitive unit (assembly, clip, cull, instancing, adjacency,  │
  │  optional geometry/tessellation staging) → rasterizer (se) →      │
  │  pixel shader → RB / ROP (MRT, MSAA, blend, depth/stencil,        │
  │  resolves, fast clear)                                            │
  └───────┬───────────────────────────────────────────────────────────┘
          │
  ┌───────▼───────────────────────────────────────────────────────────┐
  │ Platform firmware processors                                      │
  │  SMU-analog (power/clock/thermal), PSP-analog (boot/secure/update),│
  │  MES/RLC-analog (queue/context scheduling, preemption, reset)     │
  │  — on Aurora today: one PicoRV32 GpuMcu + firmware (G7.4)         │
  └───────────────────────────────────────────────────────────────────┘
```

Notes:

* AMD puts the scheduler in **MES firmware** with hardware queue
  descriptors (HQD), a kernel interface queue (KIQ) and user-mode queues;
  the fixed-function CP/PFP and MEC/ACE engines consume packets (PM4) and
  execute draws/dispatches. Aurora currently has hardware ring contexts in
  `CommandProcessor.scala` and a control MCU in `GpuMcu.scala`; the migration
  direction is to move scheduling policy into firmware queues while the
  hardware keeps the packet/descriptor execution datapath.
* AMD's **GPUVM/IOMMU** translates CP packet fetches, descriptor/IB fetches,
  DMA and shader accesses under VMID/PASID; Aurora currently translates only
  CU shader accesses (`per-context page tables`, G7.2b) while CP metadata
  remains physical. Closing that is a prerequisite for the MES/HQD model.

## 2. Block-by-block mapping and gaps

| AMD open block | Aurora today | Gap / target | Phase |
|---|---|---|---|
| Command Processor / PFP (graphics ring), MEC/ACE (compute queues) | `CommandProcessor.scala`: 4 hardware ring contexts, custom 16-byte commands, fences/IRQ/watchdog, priority + WG-boundary preemption | add packet framing compatible in spirit with PM4 (type-3 header: opcode/count/payload), separate graphics vs compute queue engines, indirect buffers inside packets | A1 |
| MES firmware scheduler, KIQ/HQD, user-mode queues, doors | `GpuMcu.scala` + `sw/gpu-fw`: boot/mailbox, CP context setup, nested IRQ, idle/wake, safe-boot, MCU aperture IOMMU self-test; host ABI has context/queue/fence ioctls | firmware scheduler owns context table/HQD/runnable bitmap; hardware ring doorbell -> firmware dispatch; KIQ command ring; multiple hardware queue types; reset/flush by VMID/PASID | A1/A2 |
| GPUVM / IOMMU for all engines (VMID, PASID, TLBI, ATS) | per-context Sv39 page tables on CU MMUs, MCU aperture IOMMU, device IOMMU tests; CP ring/descriptors physical | CP/packet/descriptor/TIMESTAMP/DMA translation, shared GPU MMU/TLB with VMID/PASID, flush-by-PASID across engines, page-fault reporting per context | A1 |
| SMU / PSP / RLC platform firmware | single GpuMcu firmware: power/clock functional counters, idle/wake, safe-boot/update handshake, debug | split roles or at least isolated firmware services: real clock/power-domain gating model, secure firmware load verification, runtime firmware update, autonomous reset/recovery | A2/A5 |
| Shader Engine / WGP / CU / SIMD32 | `SIMTCore.scala`/`ComputeUnit.scala`: 1 CU × 2 warps default, 32 lanes, GTO/round-robin scheduler, VGPR/GPR file, LDS 32 banks, divergence, BLSU | WGP with 2 CUs; each CU with 4 SIMD32 wave32 streams (AMD RDNA 4 default wave32), scalar unit/SGPR, separate VGPR/SGPR allocation, LDS per CU, export path; wave64 as compute-only option | A3 |
| Cache hierarchy: L0/L1 vector+scalar, L1I, L2/Infinity-Cache analog, MALL | L1D 32 KiB 2-way sectored+MSHRs, L1I 32 KiB 2-way+MSHRs, L2 slices 1/2/4 with sectors/ECC/compression, UMA | L0/L1T shared texture/instruction cache, more L2 slices + scalable fabric, cache-policy hints (coherence scopes exist in ISA), GPUVM TLB hierarchy, coherent host/device UMA policy | A3 |
| Graphics fixed-function: geometry/primitive unit, tessellation, rasterizer, RB/ROP | PA/clip/cull/viewport, strip/fan/point/line, restart, instancing (in progress), raster rules, derivatives, 1× early-Z + Hi-Z, MSAA 4×/8×, MRT+MSAA, ROP v2, TMU with BC/mips/LOD/compare/int | geometry staging first then hardware geometry/tessellation decision (G6.7); per-sample shading; line width; ray-tracing accelerators deferred; ROP throughput | A4 |
| Compute execution / queues / memory model | SIMT compute, LDS, atomics, storage images, fences/litmus, timeline semaphores, indirect dispatch, divergence/subgroups; no tensor | AQL-style compute queue packets, multi-queue overlap, async copy/DMA engines, cache policy hints, LDS/GDS extent, workgroup scheduling fairness | A5 |
| Verification / tooling | emulator + RTL differentials, 72 CTest rows, random ISA int/FP/mem 32 seeds, gem5 timing, tracked CTS subset (no real dEQP run) | ISA-level differential against documented public instruction encodings for the implemented subset, real CTS run, performance counters aligned with AMD-style blocks/queues | A6 |

## 3. Phased alignment plan

Each phase is split into bounded increments that land through the existing
review loop: spec/ABI -> RTL + reference model -> targeted CTest -> docs.

### A0 — terminology and invariants (incremental)

* Adopt this document as the architecture reference; keep docs/21 as the
  product plan and map each docs/21 work package to A-phases in the table.
* Add an ADR/register/ABI naming note: queue context = HQD-like descriptor,
  ring = packet buffer, existing commands keep legacy opcodes while new
  packet mode is additive (no silent break of the 0x10000 ABI).
* Acceptance: docs cross-links, board tasks, no behaviour change.

### A1 — front-end engine split + GPUVM coverage

1. **A1a: CP/DMA GPUVM translation.** Translate CP ring fetches, command
   descriptors, TIMESTAMP writes and fault metadata through per-context page
   tables (VMID/PASID aware), with TLB/IOMMU reuse, explicit fault codes and
   flush-by-PASID. Legacy physical mode stays the reset default.
2. **A1b: packet stream (PM4-style).** Define a packet header layout
   (opcode, count, type bits, payload dwords) for new ring mode; port
   DISPATCH/DRAW/TIMESTAMP/FENCE/INDIRECT commands; indirect buffers; version
   and capability register. Add both host and firmware producers.
3. **A1c: queue engines.** Dedicated graphics queue engine and compute queue
   engine with independent doorbells/fences plus KIQ command ring; keep the
   four legacy contexts as fallback.
* Acceptance for A1: ring/descriptor in a remapped VA executes with identical
  results; invalid VA/PASID faults precisely; packet and legacy streams
  produce byte-identical output; compute and graphics queues can be pending
  simultaneously with independent fences.

### A2 — MES/RLC-style firmware scheduler and platform services

1. Firmware-owned context/HQD table and runnable scheduling policy exposed
   through KIQ packets; hardware execution unchanged by scheduler policy
   swap. Measure scheduling/preemption latency.
2. Firmware service split: scheduling vs power/clock (SMU analog) vs
   boot/update (PSP analog) inside the MCU firmware with isolated service
   mailboxes; safe-boot signature/hash verification and update rollback
   policy (honest functional model, not crypto strength claims).
* Acceptance: firmware schedules two contexts with different priorities and
  preemption on a real RTL run; KIQ/HQD state survives reset; boot rejects a
  tampered image; idle/wake counters still exact.

### A3 — WGP/SIMD32 and cache hierarchy

1. Parameterised WGP (2 CUs × 4 SIMD32 wave32) elaboration; keep the current
   1 CU × 2-warp configuration as the fast regression build and add a
   wide-config smoke/throughput test. Preserve all cycle contracts on the
   fast build.
2. Wavefront-size selection (wave32 default, wave64 compute-only), scalar
   unit/SGPR split, VGPR read/write banking, export bus between CU and
   fixed-function.
3. Memory: L0/L1T shared cache, more L2 slices with a pipelined arbiter,
   GPUVM TLB hierarchy and cache policy hints.
* Acceptance: wide config produces the same results as fast config on the
  kernel corpus; scaled slices show expected bandwidth/latency improvements
  in the standalone benches; no regression in gem5 timing checks.

### A4 — graphics fixed-function completeness

Continue the docs/21 G6 series with AMD-style stage boundaries:
geometry staging (G6.7) first, then a decision on hardware GS/tessellation;
per-sample shading, line width, resolve/depth-stencil completeness, ROP
throughput; ray tracing documented as deferred.

### A5 — compute queue/compute breadth (no tensor)

AQL-style compute packets, async copy engine, multiple queue overlap,
workgroup scheduling fairness, cache policy hints and memory model
extensions. Matrix/tensor instructions remain excluded.

### A6 — verification and conformance

ISA differential against public AMD ISA encodings for the implemented
instruction subset, real CTS/dEQP subset run, performance counter model
aligned to AMD block names (per-CU/per-SIMD/L2 slice/queue), and formal
checks for the new scheduler/VM paths.

## 4. Immediate next slice

A1a (CP/DMA GPUVM translation) is the first implementation increment because
every later A1/A2 feature (HQD descriptors, PM4 packets, MES firmware
scheduler) depends on descriptors and rings being translatable per context
and on precise fault isolation.
