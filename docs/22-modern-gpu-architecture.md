# Modern graphics/compute GPU architecture reference

Status: **architecture reference** (non-roadmap). The single live
whole-project roadmap, phase/board status, active/backlog/batch queue is
[`07-roadmap.md`](07-roadmap.md); product scope and v1 gap matrix are in
[`21-graphics-gpu-plan.md`](21-graphics-gpu-plan.md); verification evidence is
in [`06-verification.md`](06-verification.md). This document defines the
generic block decomposition, architecture mapping and A0–A6 subsystem plan for
evolving Aurora toward current desktop/mobile graphics GPU structure, without
referencing any vendor's proprietary material or using vendor-specific names.

## 0. Ground rules and provenance

* **Own design, clean-room.** This document is Aurora's own architecture
  description. It uses generic discipline terms (command processor, firmware
  scheduler, hardware queue descriptor, packet stream, unified virtual
  memory, shader cluster/SIMD engine, cache slice, render backend). It does
  not copy any vendor's register names, packet tables, source code,
  documentation text, figures or firmware.
* **Licence.** The repository is Apache-2.0 (`LICENSE`). Do not copy
  GPL-licensed GPU driver code, vendor firmware/microcode, VBIOS tables or
  vendor headers into this tree. Any adapted permissive-licensed code must
  keep its copyright/license header and be recorded in
  `THIRD_PARTY_NOTICES.md`. All firmware is built from this repository's own
  sources.
* **No compatibility or trademark claim.** Aurora has its own ISA (AISA) and
  ABI; naming in this document is descriptive only, and Aurora makes no
  claim of compatibility with any other GPU's ISA, register layout or driver.
* **Scope retained from docs/21.** Graphics GPU with general Vulkan compute:
  no tensor/matrix cores or matrix instructions, no AI/LLM acceleration.
  Ray-tracing acceleration is deferred to a later phase.
* **Evidence rule.** A feature counts only when the reference model/emulator
  and the RTL (or a documented block bench) agree byte/word exactly, with the
  real ICD/backend path used for user-visible features.

## 1. Target block decomposition

Current-generation unified graphics/compute GPUs converge on the same
high-level blocks. Aurora adopts this decomposition while keeping its own
microarchitecture:

```
                        host driver / user mode  (Vulkan, UMD/KMD)
                                  │  rings, doorbells, packet queues
  ┌───────────────────────────────▼───────────────────────────────────┐
  │ Front-end / scheduler                                             │
  │  • firmware scheduler (MCU firmware) over hardware queue records  │
  │  • kernel command interface ring + user-mode queues/doors         │
  │  • graphics queue engine + compute queue engines (packet streams) │
  │  • unified virtual memory / system MMU (VMID + PASID) for CP,     │
  │    DMA, shader cores, raster/ROP and scanout                      │
  │  • fences/timelines, watchdog, preemption, reset, flush-by-PASID  │
  └───────┬───────────────────────────────────────────┬───────────────┘
          │ draw/dispatch descriptors                 │ indirect buffers
  ┌───────▼─────────────────────────┐       ┌─────────▼───────────────┐
  │ Shader clusters                 │       │ Cache / memory hierarchy│
  │  cluster = 2 shader cores (CU)  │       │  L0/L1 V/I/T + LDS      │
  │  CU = 4× SIMD32 (wave32)        │       │  L2 slices + scalable   │
  │  scalar unit + scalar/vector RF │       │  fabric                 │
  │  LDS, texture unit, export bus  │       │  memory controller, UMA │
  └───────┬─────────────────────────┘       │  + cache-policy hints   │
          │ primitives/fragments             └─────────────────────────┘
  ┌───────▼──────────────────────────────────────────────────────────┐
  │ Fixed-function graphics                                           │
  │  primitive assembly + clip/cull/instancing/adjacency → optional   │
  │  geometry/tessellation staging → rasterizer → pixel shader →     │
  │  render backend/ROP (MRT, MSAA, blend, depth/stencil, resolves,  │
  │  fast clear)                                                      │
  └───────┬──────────────────────────────────────────────────────────┘
          │
  ┌───────▼──────────────────────────────────────────────────────────┐
  │ Platform firmware services                                        │
  │  • scheduling/context/preemption/reset firmware (queue scheduler) │
  │  • power/clock/thermal management firmware                         │
  │  • boot/security/update firmware                                   │
  │  — on Aurora today: one PicoRV32 GpuMcu + firmware (G7.4)         │
  └──────────────────────────────────────────────────────────────────┘
```

Design notes:

* **Scheduler split:** the hardware keeps the packet/descriptor execution
  datapath, fences and context state; scheduling policy (queue selection,
  priorities, preemption decisions) moves to firmware with hardware queue
  descriptors and a kernel command interface ring. The host-facing ring ABI
  remains additive: legacy ring commands stay the reset default while a new
  packet mode is added.
* **Unified virtual memory:** every engine that reads rings, descriptors or
  buffers (command processor, DMA/copy, shaders, rasterizer, ROP) uses the
  same per-context page tables with VMID/PASID tags, so a context's
  descriptors and data share one address space and fault isolation is
  uniform. A1a translates shader accesses, MCU aperture traffic and
  (per-context, opt-in) command-processor rings/descriptors/TIMESTAMP/query/
  predicate metadata; **A4a/A1e** extends the same per-context Sv39 record
  (or the opt-in shared GPU MMU/TLB hierarchy) to the DrawEngine/ROP graphics
  memory path: rasterizer vertex/fragment/count, ROP fragment/colour/depth/
  stencil/resolve/clear/query and primitive-assembler index/vertex/triangle/
  TV/count buffers. The physical `ptEnable=0` / legacy `MMU_ENABLE=0` path is

  the zero-latency reset default. Remaining: independent async DMA/copy
  engine and scanout translation, nested two-stage translation on every engine
  (a bounded `TwoStageMmu` graphics-path VA->GPA->HPA slice with `TS_MMU_*`
  evidence landed in §4), bounded remote/device-TLB invalidation (protocol
  landed, per-device shootdown outside SharedMmu still open) and MCU device-IOMMU
  unification.

## 2. Block-by-block mapping and gaps

| Target block | Aurora today | Gap / target | Phase |
|---|---|---|---|
| Compute execution / memory model | SIMT compute with bounded 2-D/3-D dispatch (grid axes ≤65535, total ≤2^32−1, block axes ≤128/product ≤128, x-fastest order), 3-D invocation builtins, LDS, 32-bit atomics with all selectors plus the bounded 64-bit global atomic subset (`ATOM.ADD/EXCH/CAS.U64`, `RED.ADD/EXCH.U64`, atomic little-endian word-pair RMW), storage images, fences/litmus (G5.xd adds an opt-in bounded `AURORA_WEAK_MEM=1` class-7 scoped decode + two-entry per-warp FIFO store buffer/visibility window with release drain, acquire L1D invalidate and local CTA vs GPU/SYS fence ordering points; default still faults class-7 scoped ops and uses the conservative GPU handshake), timeline semaphores, indirect dispatch, structured divergence, bounded 64-bit integer ALU, aligned scalar 64-bit global memory loads/stores (non-atomic two-word split, 64-bit line coalescing, RTL + narrow-address compiler lowering) and 64-bit shared loads/stores (`LDS.64`/`STS.64`, dynamic index/divergence), wave32 subgroup vote/ballot/shuffle/quad/reduction/scan and subgroup builtins (Vulkan subgroup properties size 32, compute stage; clustered/partitioned/64-bit extended types rejected); G5.4 adds conservative `robustBufferAccess`/nullDescriptor semantics (all-or-nothing scalar/64/128-bit buffer guards, zero/discard null buffer/storage/sampled descriptors) and fixed 2..32 sampled/storage image descriptor arrays with partial/variable/update-after-bind breadth; A5b/A5c add bounded synchronous hardware COPY/FILL commands (legacy and packet opcodes 3/4, 64-byte descriptors, byte-granular addresses/lengths, 64 KiB bound, deterministic overlapping memmove direction, strict no-overlap mode, phase-aligned word/byte FILL, 1..16-entry scatter-gather lists with all-or-nothing validation/stop-at-fault, per-entry CP-VM translation, `COPY_*` evidence and firmware producer jobs) | async multi-queue copy/DMA with independent completion queues (A5d.3 adds two serialized ring/CQ/fence/IRQ/fault queue contexts), simultaneous multi-descriptor overlap, workgroup fairness, cache-policy hints, full production weak/TSO memory-model extensions; no matrix/tensor | A5 |
| Unified virtual memory / system MMU (VMID, PASID, TLBI) | per-context Sv39 page tables on shader-core MMUs, MCU aperture IOMMU, device IOMMU tests; A1a CP ring/descriptor/TIMESTAMP translation; A5b/A5c CP-side COPY/FILL descriptor/list-entry and source/destination line translation through the same CP-VM unit (`0x4a`/`0x5a`/`0x5b` faults); A1d opt-in shared CP+CU TLB/PWC/walker hierarchy with ASID(PASID)/VMID tags and cross-engine flush-all/by-ASID/by-VMID drain + fault attribution (`SH_MMU_*`); A4a/A1e `GfxMemTranslator` graphics rasterizer/ROP/assembler translation; **G4.4 two-stage slice** adds opt-in `TwoStageMmu` VA->GPA->HPA on the per-engine graphics path with separate stage walkers/TLB/PWC, stage-attributed faults (codes 10/11 config/range rejections) and `TS_MMU_*` window `0x1d80..0x1def`; **G4.4 invalidation continuation** adds opt-in `TlbInvalidation` (`DTLB_*` window `0x2100..0x215f`) with four-entry global/VMID/ASID/VA-range scope queue, timeout/retry/stale-epoch/IRQ/completion evidence, exact `SharedMmu` VA-range TLB overlap + conservative PWC invalidation, and device-IOMMU flush ack wired through CP/CU/graphics/shared-MMU/device flushes | full nested PTE-GPA two-stage translation on CP/CU/MCU/graphics; PCIe-class page-request transport; independent async DMA/copy-engine master and scanout translation; unify MCU aperture IOMMU with shared hierarchy; per-dispatch PASID/VMID | A1 |
| Platform firmware services | single GpuMcu firmware: power/clock functional counters, idle/wake, separated service mailboxes, debug; G7.4 adds PM/SEC service ownership/access locks, one-shot auth and isolated state/counter/fault evidence in `G74_*` (`0x2780..0x27df`, same MCU/flat MMIO, open reset default); A2c adds a real SHA-256 update/boot verification gate, persistent-modeled A/B slot flags and monotonic rollback floor with explicit/failed-boot rollback (functional model, no hardware root of trust/signature/flash) | real clock/power-domain gating model; hardware root of trust/signed boot, live flash/NVM update, power-fail atomicity, autonomous reset/recovery | A2/A5 |



| Shader cluster / CU / SIMD32 | `SIMTCore.scala`/`ComputeUnit.scala`: fast sim 1 CU × 2 warps, wide sim 2 CU cluster × 4 wave32 streams (`warpsPerCU=4`, `clusterCUs=2`, `lsuSlots=4`), 32 lanes, GTO/round-robin ready mask, GPR file, 32-bank LDS, divergence; one time-multiplexed SIMD32 datapath per CU; opt-in G3.2/G3.1b index-banked vector RF (`rfBanks=2/4/8`) + bounded operand collector (`operandCollectorEntries=1/2/4`, uniform/R0 bypass, exact conflict/replay evidence); opt-in A3.2 scalar/uniform datapath (`scalarExport`) executing eight 32-bit uniform ALU ops once per warp plus a 16-record ordered scalar export bus (`SCALAR_*` `0x2480..0x24dc`, mode/disabled-bus rejection, exact evidence); opt-in A3.4a bounded multi-scheduler warp shell (`schedulers=2|4`, default 1) partitioning resident warps across 2/4 scheduler contexts with deterministic local round-robin/GTO and fair top-level round-robin/oldest-priority arbitration into the existing single shared issue slot, per-scheduler eligible/grant/issue/stall evidence in the opt-in top debug port + `aurora.perf.v1` (no new MMIO window); opt-in A3.4b bounded 64-GPR/lane physical RF and wave64 execution profile (`gprs=64`, `rfWave64=true`, `lanes=64`, banked RF/collector; AISA v2-L 128-bit fetch/decode for `R0..R63`/`V0..V15` scalar+vector register ops, 64-bit lane/predicate masks, `%laneid`/`%tid.x`/`%warpid`, barriers, deterministic 6-bit bank roles and per-bank vector-group write commits, optional top debug-port + `register_file` perf JSON evidence, no new MMIO window) | per-SIMD32 physical datapaths, full independent scalar scheduler/uniform file, production 256 KiB/SM RF timing/area, full v2-L memory/texture/MMA + compiler lowering, per-lane fragment export path, wave64 texture/MMA/checkpoint (loudly rejected), physical four-scheduler SM; shared cluster resource beyond CU grouping | A3 |

| Cache hierarchy | L1D 32 KiB 2-way sectored + MSHRs with **G4.2g.4 opt-in 128 B line mode** (`AURORA_L1_LINE=128`: four 32 B sectors / two ordered 64 B fill beats over the unchanged 512-bit beat ABI, clean write-through per-sector valid/poison, MSHR merge/upgrade, hit-under-miss, backpressure, flush epochs, coexistence with sector-fill or L2 128 B lines, loud rejection of unsupported L2/controller combinations), L1I 32 KiB 2-way + MSHRs, L2 slices 1/2/4/8/16 with sectors/ECC/compression, opt-in G4.2g bounded external memory controller (4-entry queue, 4 banks/open rows, deterministic row timing, refresh/deferral, priority/row/aging, `MEMCTL_*` counters; 64 B line ABI with 128 B controller mode loud-rejected), **G4.2g.2** opt-in serial 128 B L2 line/write-back over two 64 B beats (coherent ECC/compression/atomic/coherence), 8-entry compressed backing sidecar (`CompressedBacking`, zero/constant write absorption/read elision/expand/drain, `L2X_*` counters) and per-request `AuroraMemReq.cachePolicy` sideband (inherit/default/evict-first/no-allocate, reserved loud fault), G4.2f ECC scrub-on-read and bounded global cache-policy hints (default/evict-first/no-allocate), opt-in A3b pipelined multi-outstanding L1D/arbiter/L2 fabric, opt-in banked slice storage and FR-FCFS-like external scheduler, opt-in G3.5d sector-fill L1D/L2 MSHRs, opt-in G6.6q shared 16 KiB 2-way 128-set 64 B-line read-only L1T service, opt-in G6.6s four-slice texture requester front-end over that cache, UMA | private-L1I-plus-shared-L0I hierarchy, physical four-TMU/SM sampler replication, write-back L1D/tag-data banking (128 B lines landed opt-in G4.2g.4), in-instruction policy sideband emission, general/framebuffer compressed backing, full multi-outstanding memory controller with multiple open banks/DRAM protocol, coherent host/device policy | A3 |
| Fixed-function graphics | primitive assembly (list/strip/fan/point/line, restart, instancing, adjacency), clipping/culling/viewport, raster rules, derivatives, 1×/4×/8× per-sample stencil-aware early-Z + conservative multi-level (8×8/16×16/32×32) Hi-Z with inclusive bounds/constant bias/clamp, 4×/8× MSAA with per-sample D24S8/D32S8 stencil, non-RGBA8 colour breadth (RGB10A2/sRGB8_ALPHA8/RGBA16, mixed-format MRT), depth/stencil resolve (sample-zero/average/min/max depth, sample-zero/min/max stencil), dynamic-rendering all-or-none AVERAGE colour resolves and combined D24S8/D32S8 depth/stencil attach/resolve, fast clear, fractional sample-rate shading (minSampleShading in (0,1], lowest N covered sample ids shaded/replicated), alpha-to-coverage (4×/8× ordered target-0 alpha threshold mask) and alpha-to-one (format-max source alpha before blend/store), centroid/`Sample` interpolation qualifiers at the lowest covered sample with SampleID/SamplePosition/SampleMask builtins, MRT+MSAA, ROP v2 (opt-in G6.5j bounded dual-lane/quad 1× profiles with local line buffers and exact collision ordering, plus G6.5j.3 opt-in 2/4-lane wide early-Z pairing with exact survivor compaction, G6.5j.4a 4× MSAA early-Z/Hi-Z grouping, G6.5j.4c bounded 8× MSAA normal-fragment pair/quad grouping with unique line loads, owner-line per-sample forwarding and strict serial fallback, and batch-13/15 opt-in `ROP_FULL_*` breadth: 8× MSAA MRT 1..4 targets, oct-lane 4×/8× MSAA normal/MRT (selector 3) and 1× normal/early-Z/Hi-Z grouping, extended per-target blend/logic matrix in wide paths, stencil-shadow early-Z/Hi-Z write-through (serial fallback for grouped mutation), arbitrary 2D partial clear/resolve with sample-mask/zero-base skip and attachment alias rejection; atomics add R16_UINT/R16_SINT/R32_SINT and RGBA16F exact binary16 ADD/MIN/MAX + raw EXCH/CAS with loud rejection of unsupported attachment combinations), TMU (BC/ASTC/mips/LOD/compare/integer; all 14 standard 2D ASTC LDR footprints plus G6.6r.2 1..3 partitions, 8 non-standard footprints (descriptor IDs 44..59), opt-in bounded HDR-profile-to-UNORM8 (flag bit31; not RGBA16F), and block-aligned partial BC1..BC5/ASTC copies (padded row/height strides and edge blocks); bounded 2D arrays up to 64 layers, cube/cube arrays up to 60 face layers and 3D volumes up to depth 256 with z-slice mips and trilinear U/V/W, slice-local 2D/3D filtering and seamless cross-face cube filtering within the same cube (square faces; non-square cube descriptors reject code 1), bounded rotated elliptical anisotropy (1/2/4/8-tap budget, derivative-covariance eigenvector axis and minor-axis LOD) implicit-LOD cube/cube-array shadow compare and G6.6r patched-SPIR-V 3D shadow compare on host/RTL) | geometry staging landed (compute path); hardware geometry/tessellation decision pending; centroid/MSAA derivatives and averaged-centroid subsets; full 8-fragment-lane 4×/8× early-Z/Hi-Z grouping, grouped stencil-shadow mutation and a guaranteed 8 px/cycle throughput claim remain open (bounded opt-in 1× dual-lane/quad, 4×/8× MSAA normal/MRT 2/4/oct-lane, 4×/8× early-Z/Hi-Z 2/4-lane and 1× oct early-Z/Hi-Z profiles landed); ray tracing deferred | A4 |
| Graphics/compute command engines | `CommandProcessor.scala`: 4 hardware ring contexts, legacy 16-byte commands plus additive packet-stream mode (type-3-style opcode/count/payload header), fences/IRQ/watchdog, priority + workgroup-boundary preemption; A1c adds per-context shared/graphics/compute engine classes, fair per-class arbitration, cross-engine `WAIT_OTHER` and engine evidence; A5d.2 adds runtime-opt-in braided graphics fixed-function + compute overlap on a second physical `DrawEngine` with independent queue heads/fences/IRQs, a bounded same-line write hazard fault and `A5D2_*` window (`0x2360..0x23bf`, default off) | broader physical execution pipelines and default multi-queue overlap; indirect buffers inside packets | A1 |
| Firmware scheduler, hardware queue descriptors, kernel command interface ring, user-mode queues/doors | `GpuMcu.scala` + `sw/gpu-fw`: boot/mailbox, CP context setup, nested IRQ, idle/wake, MCU aperture IOMMU self-test; host ABI has context/queue/fence ioctls; A1c adds a firmware-owned kernel command-interface control ring and per-engine-class queue dispatch with owner/state/VM validation; A2b adds bounded time-slice quantum (workgroup-boundary compute preempt, command-boundary fallback) and firmware-serviced host/user doorbell MMIO with validation/fault evidence; A2c adds a bounded firmware packet producer (builds type-3 packet streams and DISPATCH/DRAW descriptors in GPU memory, executes real compute/draw through the CP) and SHA-256 verified A/B boot/update/rollback metadata in the `A2C_*` window; A2d adds bounded queue/scheduler-state persistence across MCU reset/reload in MCU-surviving model registers with boot validation/restore/fault handling and explicit firmware/host wipe, plus firmware-written device-memory completion records (32/64-byte stride, configurable via mailbox/kernel ring, completion/fault/preempt/reset, invalid-config fault evidence) in the `A2D_*` window; A2e adds a bounded hardware completion-queue writer/DMA with masked completion/fault IRQ evidence in `HWCQ_*` (`0x1a00..0x1a7f`); A2g adds a bounded 8-entry pending-event FIFO with strict in-order atomic record commits, precise full backpressure/error evidence, firmware batched submission/drain, opt-in completion-IRQ threshold/cycle-timer coalescing with W1C, abort/wipe metadata and opt-in warm-reset config persistence in `EVQ_*` (`0x1a80..0x1aff`); opt-in A2f adds bounded mid-workgroup compute checkpoint/restore with a real per-CU spill master in `0x1f80..0x1fff`; A2h adds the top-level `ProtectedDoorbell` engine in `0x24e0..0x253f` with an eight-slot hardware-validated owner/generation queue doorbell table, isolated fault evidence and a single-vector message-signalled interrupt that issues a real 4-byte device-memory write with pending/mask/W1C-ack semantics; A2h.2 adds the disjoint `A2H_MV_*` multi-vector table (`0x26c0..0x271f`) with eight validated target/data vectors, per-vector enable/mask/pending/W1C-ack/delivered counters, ten routed sources (eight per-queue doorbells, fault, external IRQ edge including A2g EVQ IRQ), lowest-vector delivery arbitration sharing the legacy master and loud config/busy/bad-address faults | full scatter/gather or multi-ring hardware completion queue, full per-process protected multi-vector message-interrupt and MMIO-permission-protected doorbell ecosystem (A2h/A2h.2 are bounded tables); chip-power-loss persistence; reset/flush by VMID/PASID; deeper per-queue preemption (mid-WG compute checkpoint/restore landed opt-in; mid-DRAW still open); indirect buffers/general packet encoder | A1/A2 |

## 3. Phased plan

Each phase lands as bounded increments through the normal loop: spec/ABI →
RTL + reference model → targeted CTest → docs.

### A0 — terminology and invariants

* Use this document as the generic architecture reference; keep docs/21 as
  the product plan and map its work packages to A-phases.
* ABI naming note: queue context ≈ hardware queue descriptor; ring = packet
  buffer; existing opcodes stay legacy while packet mode is additive (no
  silent break of the 0x10000 ABI).
* Acceptance: docs cross-links, board tasks, no behaviour change.

### A1 — front-end engines and unified virtual memory

1. **A1a: command-processor virtual memory.** Translate CP ring fetches,
   command descriptors/payload address reads, TIMESTAMP writes and fault
   metadata through per-context page tables (VMID/PASID aware) with a small
   TLB and precise fault codes; flush by ASID on context switch or page-table
   change. Legacy physical mode stays the reset default.
2. **A1b: packet stream.** Define a packet header (type-3-style: opcode,
   count, payload) for an additive ring mode; port DISPATCH/DRAW/TIMESTAMP/
   FENCE/INDIRECT commands; indirect buffers; capability/version register.
   Host and firmware producers.
3. **A1c: queue engines.** Separate graphics queue engine and compute queue
   engines with independent doorbells/fences, plus a kernel command
   interface ring; legacy four-context ring remains fallback.
* Acceptance: ring/descriptor in a remapped VA executes with identical
  results; invalid VA/PASID faults precisely; packet and legacy streams are
  byte-identical; graphics and compute queues can be pending simultaneously
  with independent fences.

### A2 — firmware scheduler and platform services

1. Firmware-owned queue-descriptor table and runnable scheduling policy
   driven through the kernel command interface ring; hardware execution
   datapath unchanged by scheduler policy. Measure schedule/preempt latency.
2. Service split inside the MCU firmware: scheduling vs power/clock vs
   boot/update with isolated mailboxes; boot image verification and update
   rollback policy (functional model, honest strength claims).
* Acceptance: firmware schedules two contexts with different priorities and
  preemption on a real RTL run; queue state survives reset; boot rejects a
  tampered image; idle/wake counters remain exact.

### A3 — shader clusters, SIMD32 and cache hierarchy

1. Parameterised cluster of 2 CUs × 4 SIMD32 wave32; keep the current fast
   1 CU × 2-warp configuration for regression and add a wide-config
   smoke/throughput test. Preserve cycle contracts on the fast build.
   **First increment landed:** `AuroraConfig.clusterCUs` groups complete CUs
   into shader clusters; `AURORA_WIDE_SIM=1 scripts/build_sim.sh` builds
   2 CUs × 4 warps (`lsuSlots=4`) into separate `rtl-wide`/`rtl-blocks-wide`/
   `obj_dir_wide` outputs while the default stays 1 CU × 2 warps. The four
   resident wave32 streams per CU are time-multiplexed on one 32-lane SIMD
   datapath (one issue per cycle), not four physical SIMD32 pipelines; all
   four can be issue-ready and have up to four LSU slots outstanding. Evidence:
   `tests/run_cluster_sim.py` (corpus and grid byte-exact vs emulator, wide
   config/perf sums/CU distribution checked, measured cycles in
   [docs/06](06-verification.md) §9: `cluster_grid` grid 8 x block 32 fast
   10,055 vs wide 5,052 grid cycles = 1.99x; `cluster_warps` grid 2 x block 128
   wide 440 grid cycles, both CUs 4 warp streams active, `max_pending=4`;
   all 27 checked aggregate counters equal the sum of both CU windows). The
   bounded opt-in A3.4a multi-scheduler warp shell (2/4 scheduler contexts over
   the single shared issue slot) landed separately; **remaining A3.1/A3.4:**
   true per-SIMD32 datapaths, full scalar/uniform split, 64+ GPR/thread
   physical RF, shared cluster-level LDS/cache/export resources and a physical
   four-scheduler SM; **A3.2:** wave64 compute-only option remains
   unimplemented (wave32 only).
2. Wavefront-size selection (wave32 default, wave64 compute-only), scalar
   unit/SGPR split, vector RF banking, export bus.
3. Shared L0/instruction cache (the read-only L1T texture-cache sharing
   increment landed opt-in in G6.6q, the bounded shared read-only L0 texture
   line cache over shared L1T landed opt-in in G6.6q.3, and the four-slice
   texture requester front-end landed opt-in in G6.6s), more L2 slices with a pipelined arbiter,
   MMU/TLB hierarchy and cache-policy hints (bounded global hints landed in
   G4.2f; opt-in per-request sideband at the L2 boundary landed in G4.2g.2,
   bounded CP COPY/FILL + async DMA request hint emission landed in G4.2g.3,
  while shader/compiler in-instruction sideband emission remains open).
  **G4.2g.2 landed (opt-in):** `AuroraConfig.l2LineBytes=128`
  (`AURORA_L2_LINE=128`) makes the L2 line 128 B (four 32 B sectors/two 64 B
  external beats) with coherent ECC/scrub/compression/atomic/coherence
  behavior; `l2CompBacking` adds the 8-entry `CompressedBacking` sidecar
  (zero/constant write absorption/read elision/expand/drain);
  `l2PolicySideband` adds `AuroraMemReq.cachePolicy`
  (inherit/default/evict-first/no-allocate, reserved loud fault); the disjoint
  `L2X_*` window is at `0x2420..0x247f`, unsupported combinations fail
  elaboration loudly, and defaults/cycle contracts are unchanged.
  **G4.2g.3 landed (opt-in):** CP COPY/FILL line reads/writes and async DMA
  COPY/FILL data lines emit per-direction policy hints through
  `AuroraMemReq.cachePolicy`; the disjoint `MEMHINT_*` window
  (`0x28a0..0x28c3`) exposes capability, validated controls, sticky control
  faults and exact emitted-request counters, with reserved 4..7 loud-faulted
  by the L2 and byte-exact fallback; ring/descriptor/page-walk/CQ traffic stays
  0 and default builds/cycle contracts are unchanged.
  **G4.2g.4 landed (opt-in):** `AuroraConfig.l1LineBytes=128`
  (`AURORA_L1_LINE=128`) gives the L1D 128 B lines (four 32 B sectors) over
  two ordered low/high 64 B beats on the unchanged 512-bit L1/L2 ABI, with
  per-sector valid/clean write-through invalidation/poisoning, MSHR same-line
  merge/upgrade and bounded follow-up beats, hit-under-miss, request-queue
  backpressure, flush-epoch poisoning, eviction/atomic handling, and coherent
  coexistence with sector-fill (64 B L2) or L2 128 B lines; existing L1_V2 and
  SECTOR windows report 128 B geometry with no new MMIO, unsupported L2
  slices/pipe/banked/QoS/memCtl and 128 B L2 + sector fill reject loudly, and
  the default 64 B L1D/A cycles/ABI are unchanged. No write-back L1D or
  sector-granular DRAM protocol is claimed.
* Acceptance: wide config matches the fast config on the kernel corpus;
  scaled slices show expected bandwidth/latency improvements in standalone
  benches; no gem5 timing regressions.
* **V3 breadth timing v4 (`g8timing-v4-breadth`) — landed offline over recorded
  RTL evidence.** `thirdparty/aurora-gem5/tests/timing_baseline_v4.json`
  + `timing_v4.py` + `fit_timing_v4.py` + `tests/test_timing_v4.py` model the
  post-v3 slices only from checked-in master `0f635fb` RTL tables: L2
  1/2/4/8/16-slice/banked/QoS burst/random/row-locality (fit MAPE 1.35%,
  held-out 3.15% worst −8.5%, peak-outstanding checks exact), bounded memory
  controller (`active=3·hits+7·misses` exact for standalone 1126 and full-RTL
  44/548/59; 4/8-cycle latencies; CAP `0x40424441`; refresh-active 40), sector
  fill (`installs+replays=22=fill_sectors`, 48/600 and 79/1,615 fixtures),
  64-bit shared atomics + COPY traffic (508 cycles and 20/29 line traffic
  exact), TMU sampling (`10.5156·line+0.9861·texel+3086.03`; held-out worst
  −4.80%), ROP-wide (1.06x–1.46x, fallback cycle-equal, held-out clear
  +3.81%) and banked RF (1,714→1,594). No gem5/RTL build or source change was
  needed; defaults are unchanged and the gem5 functional/queued paths are not
  altered. Remaining gaps: v4 is offline (not wired into gem5's event queue),
  has no coherence/DRAM protocol, no per-phase sector-fill/controller
  wall-cycle predictor, no global 64-bit atomic latency split, no cross-job
  ROP-wide speedup equation and no two-stage MMU timing model.
* **V3 structural cache/event-level timing hierarchy v5 (`g8timing-v5-structural`,
  G8.4.2) — landed offline over recorded RTL evidence.** New
  `thirdparty/aurora-gem5/tests/timing_baseline_v5.json`, `timing_v5.py`,
  `fit_timing_v5.py` and `tests/test_timing_v5.py` add a deterministic
  discrete-event model with request/response traces across L1 slots/MSHRs,
  hashed sliced/banked L2 slots/MSHRs/wrapper ids, FR-FCFS-like QoS ordering,
  a bounded memory controller (queue/banks/open rows/refresh) and a
  latency/bandwidth/concurrency DRAM stage.  The L2 cold-burst event sub-model
  is fitted only on the declared recorded master `0f635fb` fit rows
  (`lookup=1, issue=5, fill_response=1, hit_response=3, mshr_release=12`):
  fit MAPE **0.88%** worst −2.17%, held-out slices 8/16 and serial 2/4 exact
  (MAPE 0.00%), peak outstanding 4/8/15/15/15 and serial 1 exact.  The
  recorded memory-controller contract is exact (CAP `0x40424441`, 4/8-cycle
  event latencies, active 1126/44/548/59, refresh-active 40, max queue 4);
  L1 MSHR-merge, bank parallel/conflict tracking, same-line ordering, MSHR
  backpressure direction and a deterministic 24-request synthetic
  L1→L2→controller→DRAM trace (537 cycles; L2 MSHRs=2 647 cycles) pass.
  Recorded row-locality cycles remain fixtures (the simplified event model
  does not reproduce the RTL FR-FCFS slot-priority cycle delta); QoS policy
  ordering is checked directly and on a synthetic trace.  No RTL/gem5 source
  or default contract changed and **this is not a gem5 event-queue
  integration**; the model stays offline and does not claim coherence,
  write-back, DRAM protocol or performance results.

### A4 — graphics fixed-function completeness

Continue docs/21 G6: geometry staging (G6.7) first, then decide on hardware
geometry/tessellation; arbitrary implementation-chosen fractional sample
subsets, full depth/stencil resolve mode breadth beyond the bounded
sample-zero/average/min/max contract, unmatched/aliased resolve attachments,
ROP throughput; ray tracing documented as deferred. Averaged centroid
interpolation (G6.5i, rounded Q16.16 average of covered sample positions) and
bounded 4×/8× MSAA derivatives (G6.5i, unqualified interpolation plane at the
pixel-centre/selected-sample anchor) are part of the bounded MSAA contract.
G6.2e's four RTL-interpolated smooth/noperspective varying locations keep the
derivative line bounded to the first two non-flat locations (third/fourth
derivative requests reject loudly at draw validation), use a final 64-byte
extension line with backward-compatible ≤2-block records, and reject 5+
non-flat locations or unsupported precision at pipeline creation.
Alpha-to-coverage/alpha-to-one are part of the same bounded 4×/8× MSAA
contract (ordered target-0 alpha threshold masks and format-max source alpha
before blend/store). Per-sample 4×/8× early-Z and conservative multi-level
Hi-Z are part of the same bounded MSAA contract (sample-covered
stencil/depth/bounds decisions, invariant-stencil compare and read masks,
per-sample tile bounds, and G6.3f bounded per-tile masked stencil min/max so
a tile rejects only when no covered sample can pass both depth and stencil).
G6.3f also tests all eight depth compares exactly per fragment/sample in
early-Z; Hi-Z stays limited to monotone LESS/LEQUAL/GREATER/GEQUAL (plus
trivially monotone ALWAYS, which never depth-rejects). Stencil-mutating
early-Z shadow state supports the exact serial path for 1×/4×/8× (writing
mutated stencil values in stream order while preserving depth/colour and
compaction), shadow Hi-Z requires sfail/zfail KEEP (only zpass mutates) with
stencil tile rejection disabled, and unsupported combinations still fault
loudly; wide/oct grouped shadow mutation remains deferred to the serial
fallback path.

### A5 — compute queue/breadth (no tensor)

Packet compute queues, async copy engine and bounded hardware COPY/FILL
commands, multi-queue overlap, workgroup fairness, cache-policy hints,
memory-model extensions. Matrix/tensor instructions remain excluded. The
opt-in A5d.2 increment lands bounded physical graphics/compute overlap on two
CP `DrawEngine` instances and independent queue heads/fences/IRQs.
Remaining: simultaneous multi-descriptor/multi-queue async compute/DMA breadth (A5d.3 adds two serialized DMA queues), broader hazard/
coherence model and default-line overlap.

### A6 — verification and conformance

ISA differential for the implemented subset, a real CTS/dEQP subset run,
performance counters grouped by the blocks/queues above, and formal checks
for scheduler/VM paths.

## 4. Architecture implementation notes

This section records subsystem-level architecture implementation detail and
evidence pointers; it is not the live roadmap/board (see
[`07-roadmap.md`](07-roadmap.md) and [`06-verification.md`](06-verification.md)).

* **A1a — landed (`f7b5a3d`).** The command processor now translates ring,
  descriptor and TIMESTAMP traffic through per-context Sv39 page tables when
  `ptEnable=1`, with a 32-entry ASID/global TLB, 8-entry PWC, flush-by-ASID
  and explicit flush controls, precise faults `0x49/0x4a/0x4b`, and counters
  at `0x1600..0x1630`. Physical contexts keep zero added latency. Evidence:
  `tests/cp/run_vm.sh`, `cp_vm_rtl`, legacy CP/preempt/MCU/smoke/L1/L2/random
  memory regressions. Remaining: dedicated queue engines (A1c), shared TLB
  hierarchy/cross-engine shootdown, ATS/two-stage, DMA and scanout
  translation; the rasterizer/ROP/primitive-assembler path is covered by the
  A4a/A1e increment below.
* **A1b — landed (additive packet-stream ring).** Each context has a framing
  mode bit (`CP_CTX_RING_MODE`, reset 0 = legacy ring) selecting Aurora's own
  type-3-style packet header (`type`/`count`/`opcode`) plus payload dwords.
  NOP/DISPATCH/DRAW/FENCE/WAIT/TIMESTAMP/WRITE_REG reuse the legacy
  descriptor/execution paths; packet validation faults (`0x4c..0x51`) carry
  header/offset/opcode evidence and preserve the head; packet header/payload
  line fetches reuse the A1a CP-VM translation when `ptEnable=1`; capability,
  mode and counters live at `0x1640..0x165c`. Evidence: `tests/cp/run_pkt.sh`
  (legacy 131-cycle regression, legacy/packet output equivalence, line
  crossing, wrap, translated ring, mixed contexts, negative matrix) and
  `packet_ring_rtl` (`tests/run_packet_sim.py`: physical + translated vecadd
  packet rings, bad-type fault/evidence/clearFault recovery). A1c (below) adds
  the bounded engine-class split and kernel command-interface ring; remaining
  for A1: true overlapping graphics/compute execution, indirect command
  buffers inside packets, MCU firmware packet producer/mailbox, and shared TLB
  hierarchy/cross-engine shootdown.
  Descriptor formats remain the legacy 64/128-byte DISPATCH/DRAW layouts.
  **Bounded graphics query primitive (G6.9b):** the CP adds per-context
  occlusion-query range commands (`QUERY_BEGIN` zeroes a little-endian u64
  result and arms the context for following DRAWs, `QUERY_END` clears it) and
  the ROP final job performs a 64-bit device-memory increment with carry for
  passed fragments/samples; the test-only early-Z/Hi-Z pass (including the 4×/8× per-sample path) never
  touches the counter. **Conditional skip (G6.9c):** `COND_BEGIN` reads a
  32-bit device-memory predicate through the CP memory master (CP-VM
  translated when enabled) with optional invert, and skips following
  `DISPATCH`/`DRAW` units without descriptor fetch or engine launch until
  `COND_END` while fences, head retirement and query commands still execute;
  `CP_CTX_COND` exposes active/skip/invert/predicate state and predicate
  address faults report `0x53` (CP-VM) / `0x54` (misaligned/out-of-range).
  SimBackend maps Vulkan `VK_EXT_conditional_rendering` begin/end onto these
  CP commands and RefBackend evaluates the same device-memory word; skipped
  draws never launch the RTL rasterizer/FS/ROP or increment an occlusion query.
  This remains an immediate-mode query/conditional primitive, not a general
  statistics engine.
* **A2 first increment — landed (firmware queue scheduler + service split).**
  The MCU firmware now owns an eight-slot hardware queue-descriptor table in
  SRAM and dispatches the highest-priority ready queue to a free CP hardware
  context from its scheduler loop. The scheduler service mailbox
  (`0x40..0x47`) supports descriptor configure/update (ring base/size, legacy
  or packet framing, priority, VMID/page-table root, fence, owner), queue
  doorbell, workgroup-boundary preempt/resume through the existing G7.7 CP
  mechanism, status query and queue reset; fault isolation and
  doorbell-to-completion/fence-IRQ counters are exposed in the
  `MCU_SCHED_*` host window `0x1680..0x16af`. Power/idle (`0x50..0x52`) and
  boot/update (`0x60..0x61`) have isolated service opcode spaces (same MCU,
  functional-model boundaries; A2c upgrades update validation to a real
  SHA-256 digest plus A/B slot/rollback metadata, still a functional model
  with no hardware root of trust). Legacy direct CP programming and `LAUNCH`
  remain the reset default and stay green. Evidence: extended `--mcu-test`
  stages (priority-ordered two-queue vecadd, packet-mode queue, mid-grid
  preempt/resume of real compute grids, fault isolation/reset, legacy direct
  ring, service aliases) and the RTL build/Python suite. A1c (below) adds the
  bounded graphics/compute queue classes and kernel command-interface ring;
  **A2b** adds the bounded time-slice quantum (compute DISPATCH preempts at
  workgroup boundaries; DRAW/unsupported commands fall back to
  command-boundary completion) and a host/user doorbell MMIO window
  (`0x1760..0x178f`) serviced by firmware with validation/fault evidence;
  **A2c** (below) adds the firmware packet producer and verified
  boot/update/rollback model. Remaining for A2/A1: true overlapping
  execution, hardware completion queues, a general/indirect packet encoder,
  shared TLB hierarchy, hardware root of trust/signed live flash update, and
  queue-state persistence across MCU reset.
* **A1c first increment — landed (bounded queue-engine split + kernel command
  interface ring).** Hardware ring contexts gain a 2-bit engine class
  (`CP_CTX_ENGINE`, reset 0 = shared/legacy): class 1 dedicated graphics
  accepts DRAW/query/FENCE/TIMESTAMP and rejects DISPATCH with fault `0x55`;
  class 2 dedicated compute accepts DISPATCH/FENCE/TIMESTAMP and rejects
  DRAW/query with `0x55`; class 3 faults `0x56`. The CP runs two logical
  per-class schedulers (priority/RR) with a fair command-boundary arbiter and
  exposes per-engine pending/retired/switch/serial-block counters at
  `0x16e0..0x1704`; `WAIT_OTHER` (legacy and packet opcode 13; current packet
  bitmap `0x3fff` including A5b COPY/FILL) yields a context until the opposite
  engine class retires a fence
  sequence. Ring heads/fences/IRQs/faults/preempt/reset remain independent,
  but a single shared `DrawEngine`/raster/ROP/CU execution path still executes
  one command at a time, so this is honest independent pending/progress plus
  serialization at the execution resource, not simultaneous graphics+compute
  execution. The MCU firmware adds a kernel command-interface control ring
  (mailbox service `0x70..0x73`, 16-byte records over the same queue table,
  host evidence `0x1710..0x173f`) supporting queue configure (ring/mode/
  priority/VM/engine/owner), enable/disable, doorbell, preempt, reset, query,
  precise fault/recovery and independent active graphics/compute queues on
  distinct CP contexts. The legacy four-context CSR/ring ABI and A2 mailbox
  scheduler remain green. Evidence: `tests/cp/run_ctx.sh` A1c phases,
  `tests/run_a1c_engine_sim.py` (`a1c_engines_rtl`: real triangle DRAW on
  graphics + real vecadd on compute in both submission orders, cross-engine
  waits, mid-grid compute preempt/graphics reset isolation, engine faults,
  legacy shared ring), and the A2b extension; remaining A1c/A1 work:
  true overlapping execution on separate physical engines, hardware completion
  queues, full per-process MMIO-protected per-user doorbells and multi-vector
  message interrupts (A2h lands a bounded owner/generation table and single
  message vector; A2h.2 adds a bounded eight-vector/ten-source table), deeper per-queue preemption
  (mid-workgroup/mid-DRAW), firmware packet builder, indirect command buffers
  inside packets, shared GPU MMU/TLB hierarchy/cross-engine shootdown, and
  PCIe-class page-request transport, per-device shootdown outside the opt-in invalidation protocol, nested two-stage/DMA translation across engines (bounded graphics two-stage, opt-in nested stage-1 PTE GPA->HPA and invalidation protocol slices landed).
* **A3 first increment — landed (parameterised shader cluster / wide build).**
  `AuroraConfig.clusterCUs` groups contiguous complete CUs into a shader
  cluster (`numCU` must be a multiple); the architectural default is 2 CUs per
  cluster and the fast simulation model is 1 CU per cluster. The wide model
  (`AURORA_WIDE_SIM=1`) configures 2 CUs in one cluster with `warpsPerCU=4`
  and `lsuSlots=4` in separate `build/rtl-wide`, `build/rtl-blocks-wide` and
  `build/obj_dir_wide/aurora_sim` outputs; the default fast build and cycle
  contracts are unchanged. Each CU has one 32-lane SIMD datapath, so its four
  resident wave32 streams are time-multiplexed (one issue/cycle) and can all
  be issue-ready; they are not four independent SIMD32 pipelines. Per-CU
  counters/telemetry sum across both CUs (checked by `tests/run_cluster_sim.py`)
  and `CLUSTER_INFO` (`0x143c`) plus perf-trace `cluster_cus`/`num_clusters`
  report the grouping. Remaining A3 gaps: true per-SIMD32 datapaths,
  vector-GPR/scalar-SGPR split, vector RF banking, export bus, per-CU LDS
  remains private (no cluster-shared LDS), physical 4 TMUs/SM (G6.6s adds an
  opt-in four-slice requester front-end over one sampler/cache and G6.6q.3
  adds a bounded shared L0 line cache over shared L1T), cache-policy
  hints, and
  the wave64 compute-only mode (the read-only shared L1T texture-cache
  increment landed opt-in in G6.6q; the shared instruction-cache half of L0 landed opt-in in G6.6q.4a
  (the opt-in profile replaces the per-CU L1I with the shared service, so a
  private-L1I-plus-shared-L0I hierarchy remains open); L2 slice/fabric and
  shared-MMU increments follow below). See docs/06 §9 for measured corpus/cycle evidence
  (cluster_grid 10,055 fast vs 5,052 wide grid cycles = 1.99x; mixed two-grid
  script 836 vs 452 grid cycles = 1.85x; block-128 `cluster_warps` 440 cycles
  with `warp_issued=[16,16,16,16]` and `max_pending=4` on each CU).
* **A3b first increment — landed (opt-in pipelined multi-slice L2 fabric).**
  `AuroraConfig.l2Pipe` (`AURORA_L2_PIPE=1`, depth 2/4, default off) enables
  bounded multiple outstanding requests through the SIMT LSU global queue,
  per-CU L1D/L1I and `CuMemArbiter`, top `MemArbiter`, and per-slice L2
  external transaction tables/response queues; the sliced wrapper tags and
  routes pipelined requests/responses across hashed slices while the default
  serial fast build keeps all checked-in cycle contracts. Same-line
  read/write/atomic order, MSHR merge/hit-under-miss semantics, ECC/sector/
  compression state, and fence/flush/coherence drains are preserved; evidence
  and measured scaling are in docs/06 §9 and `tests/l2/`, `tests/run_l2_sim.py`,
  `tests/run_l2_pipe_sim.py`.
  **A3b scale-out increment — landed.** Hashed slices now extend to **8 and
  16** (`AURORA_L2_SLICES=2|4|8|16`, power-of-two), elaborated as 16 private
  `L2Slice` cores when selected; the wrapper uses a 16-entry 4-bit external-id
  table (cap `min(16, slices x depth)`) with per-entry slice + core-tag routing
  and exposes all 16 per-slice counters in the extended `0x1b00..0x1cff`
  window (the old `0x1460` windows remain a slices-0..3 ABI alias; `L2_SLICES`
  reads 1/2/4/8/16 and `L2_PIPE_CFG[12:8]` holds the 5-bit count). Two opt-in
  features layer on the pipelined path: **banked slice storage**
  (`AURORA_L2_BANKED=1`, requires `l2Pipe`; even/odd set banks with independent
  state/data/compression ports, `L2_BANKS=2`, overlap of fill install with
  opposite-bank slot actions, and bank parallel/conflict counters) and a
  **bounded FR-FCFS-like external-port scheduler** (`AURORA_L2_QOS=1` or
  `L2_QOS_CTL.bit0`: 1 KiB row hit > atomic/read/write class > wait age > RR,
  across slice heads; per-slice same-line/atomic interlocks and flush/fence
  drains preserved; counters at `0x1d00..0x1d27`). Directed evidence:
  1/2/4/8/16-slice serial/pipe unit benches, same-line/atomic/fence/flush and
  ECC/compression checks, randomized read/write/atomic mix vs a reference
  model (`--random`), banked overlap, and a row-locality A/B (15 requests, 1
  KiB row penalty 16: round-robin vs scheduler **76/35, 53/25, 50/22, 48/21
  cycles** for 2/4/8/16 slices; 15-request cold burst 138/75/46/46/46 cycles
  with peak external outstanding 4/8/15/15/15; exact matrix in docs/06 §9). Full-model ABI/build for 16-slice
  pipelined+banked+QoS: `L2 239 / GpuMcu 215 / CP 362 / ROP 98 / CU 173`
  (G4.2f adds 12 L2 ports -> `L2 251`)
  ports, `L2.sv` 26.0 s / `CU.sv` 185.8 s, Verilator 303.8 MB sources, 82
  modules, 430 C++ files, 474.1 s, 2.8 GB alloc. Remaining gaps: the serial
  default still has one in-flight line and the scheduler is a bounded 16-id
  wrapper arbiter over slice heads (single-slice pipe builds stay FIFO; no
  refresh/DRAM-bank timing or per-request QoS sideband), a lone fast CU is
  capped by its two resident warps, and shared L0/L1T, 128 B L2 lines,
  shader/compiler in-instruction policy sideband, a full multi-outstanding
  memory controller and wave64 remain open (opt-in bounded G3.5d sector-fill
  MSHRs landed; G4.2g.2 per-request L2 sideband and G4.2g.3 CP/DMA request
  hint emission landed).
  **G4.2g landed:** an opt-in bounded external memory controller
  (`AuroraConfig.memCtl`, `AURORA_MEMCTL=1`, default off) adds a 4-entry
  request table, 4 banks with 1 KiB open rows, deterministic 2-cycle hit /
  6-cycle miss service, 64-cycle refresh / 4-cycle busy with bounded deferral,
  priority (atomic > read > write) + row-hit + 8-cycle aging arbitration and
  same-line ordering, with a validated `MEMCTL_*` window (`0x19b0..0x19ff`).
  The 64 B external line ABI is preserved; line mode 1 (128 B), modes 2/3 and
  reserved control bits are rejected loudly with sticky fault/count/last.
  Default builds remain bypassed and every cycle contract is unchanged. This
  is still a bounded single-outstanding line model, not a multi-outstanding
  bank-parallel DRAM protocol.
  **G4.2f landed:** ECC scrub-on-read now
  repairs raw codewords and schedules bounded full-line scrub writebacks with
  `L2_SCRUB_*` busy/fault/completion control and evidence (ordered with
  concurrent writes/atomics/flush/eviction/coherence; double-bit still drops
  the line; injected scrub fault reports sticky), and `L2_POLICY_CTL` provides
  validated bounded global policy hints: 0 default, 1 streaming/evict-first,
  2 no-allocate/write-through; value 3/reserved bits reject loudly with sticky
  fault/count/last evidence. Default non-error behavior/timing is unchanged;
  standalone scrub/policy evidence is `tests/l2/run.sh --policy --scrub
  --scrub-random` plus `tests/run_l2_policy_sim.py`.
* **A5b/A5c bounded hardware COPY/FILL command engine — landed.** Legacy
  opcodes `COPY (3)`/`FILL (4)` and the same type-3 packet opcodes are
  implemented through `CopyEngine.scala` integrated into the CP over the
  existing CP memory master and per-context CP-VM path. The 64-byte
  descriptor carries source/destination, byte-granular length up to 64 KiB,
  FILL pattern, mode bits and optional list fields. A5c adds deterministic
  overlapping memmove COPY direction (high-to-low when `dst > src` overlaps,
  low-to-high otherwise), exact byte strobes for arbitrary byte addresses and
  lengths, destination-phase-aligned word/byte FILL, explicit strict
  no-overlap mode (`0x59`), and scatter-gather/batch lists of 1..16 64-byte
  entries with all-or-nothing validation, sequential stop-at-fault execution,
  per-entry CP-VM translation, firmware packet-producer COPY/FILL/list jobs
  and extended `0x1e00..0x1e73` evidence (`COPY_LIST_*` head/tail/count/
  status/bytes). Reserved/mode/alignment/size/range/list faults
  (`0x57`/`0x58`/`0x59`) fault loudly, zero length is a validated no-op, and
  CP-VM faults report `0x4a` (descriptor/list fetch) and `0x5a`/`0x5b` (data)
  with detailed walker code and logical address/access evidence. Completion
  retires through normal CP status/fence/IRQ semantics (`flags.fence-after`/
  `irq-on-complete`, explicit `FENCE`/`WAIT`/`WAIT_OTHER`). Evidence: directed
  CP bench `tests/cp/run_copy.sh` (25,146 cycles, expanded A5c matrix),
  full-RTL `copy_ring_rtl` (`tests/run_copy_sim.py`, 5,499 cycles),
  `copy_sg_rtl` (`tests/run_copy_sg_sim.py`, 20,167 cycles), firmware
  producer `copy_fw_rtl` (`tests/run_copy_fw_sim.py`, 78,510 cycles, 3
  firmware jobs / 6 packets), and Python reference tests
  `tests/test_copy_engine.py` (suite 576 tests / 5 skipped); default
  non-COPY/FILL legacy/packet cycle contracts are unchanged. Honest boundary: one bounded
  synchronous command/list entry at a time (one line outstanding), list
  execution stops at a data-translation/engine fault after earlier entries
  commit, and there is still no async multi-queue overlap, independent
  DMA/device-IOMMU master, per-descriptor cache-policy field (the opt-in
  G4.2g.3 master request hints are window-selected), or general packet encoder.
* **A5d bounded asynchronous COPY/FILL/list DMA engine — landed (host-doorbell
  ring, independent physical master, opt-in).** `DmaEngine.scala` is
  instantiated in `AuroraTop` with a dedicated 64-byte-line master appended to
  the shared memory arbiter/L2 path. The host programs a physical 64-byte-slot
  descriptor ring and 32-byte-aligned completion ring, enables `DMA_CTL` and
  rings `DMA_DOORBELL`; the engine fetches descriptors through its own master,
  executes byte-exact COPY/FILL/list descriptors (same descriptor fields as
  CP §5.1 plus `mode[9:8]` DMA COPY/FILL opcode selection), writes 32-byte
  little-endian completion records before advancing head/sequence/fence/IRQ,
  and exposes independent status/counters/fault/last-completion evidence in
  the disjoint `0x2200..0x22cf` window (also wired to `io.irq` through a mask).
  One descriptor executes at a time in strict FIFO order; data writes and the
  completion record use the same master, and compute overlap is real and
  measured by `DMA_OVERLAP_COMPUTE_CYCLES`/`DMA_OVERLAP_GRAPHICS_CYCLES` while
  CUs/CP/raster/ROP/assembler work. Translation is not implemented: steering
  `DMA_CTL.bit1` is rejected loudly (`0x5d`), and descriptor/list faults use
  the CP-compatible `0x57`/`0x58`/`0x59` codes with precise address/access/
  list-index evidence; config/doorbell faults use `0x5e`. Abort/disable,
  runtime wipe, soft reset and post-reset recovery are bounded and tested.
  Default builds keep the engine disabled with zero arbitration/memory traffic
  and unchanged cycle contracts. Evidence: PASS dma_async_rtl cycles=13,231, overlap_compute=422, active=3,132, completions=6, copied=0x20fd, filled=0xc9, line_reads=137, line_writes=142, list_entries=3, c1_fault=0x57/c2_fault=0x59/c4_fault=0x5d plus `tests/test_dma_async.py`,
  `tests/test_host_regs.py` and the revision CTest/Python/default-contract
  reports in docs/06 §9. Honest boundary: physical-only, single ring/queue,
  one active descriptor, no scanout/Vulkan-async-queue wiring, no cache-policy
  sideband, no hardware race detector for same-range concurrent CU/DMA access
  (use submission fences/coherent host writes; overlapping concurrent live
  accesses are unsupported), and no MSI/multi-engine DMA arbitration beyond
  the shared arbiter round-robin.
* **A5d.3 two-queue bounded asynchronous DMA breadth — branch increment.**
  `DmaEngine` now instantiates two independent `DmaQueueEngine` contexts over
  its single serialized 64-byte-line master. Queue 0 retains the legacy
  `DMA_*` window (`0x2200..0x22cf`) unchanged; queue 1 uses a compact
  `DMAQ_*` window (`0x27e0..0x283f`) with independent ring geometry,
  completion ring/records/sequence, fence ack, IRQ status/mask/clear, fault
  latch and doorbell/reject evidence. A fair descriptor-level round-robin
  scheduler alternates startable queues while each ring executes strict FIFO;
  only one descriptor is active globally, so lines never interleave between
  queues. A fault in one queue latches and halts only that queue while the
  other continues; clearing and repairing recovers it. Queue 1 shares the
  byte-exact COPY/FILL/memmove/list semantics and loud fault matrix, with
  physical-only translation still rejected `0x5d`; the compact window exposes
  completion count via `CQ_TAIL/32` and full per-descriptor/fault-address
  evidence in device-memory completion records. The legacy active/overlap
  counters remain engine-wide. Default disabled state emits no added traffic
  and preserves every cycle contract. Honest boundary: serialized single active
  descriptor, no queue-vs-queue hazard detector (serialization prevents same-
  line races), no queue-1 counter mirror, no cache-policy sideband, translation
  or simultaneous two-descriptor overlap. Evidence: `tests/dma_queues.py`,
  `tests/test_dma_queues.py` and full-RTL `tests/run_dma_mq_sim.py` (CTest
  `dma_mq_rtl`); see docs/06 §9.
* **A5d.2 opt-in physical graphics/compute overlap — branch increment
  (default off).** `CommandProcessor` elaborates a second physical
  `DrawEngine` for compute-class commands (held idle/aborted when disabled).
  With `A5D2_CTL.bit0` set, a graphics `DRAW` parks once its graphics engine
  reaches the autonomous rasterizer/early-Z/ROP stages, and the CP schedules
  dedicated compute-class queue contexts on the second engine with independent
  heads, fence acks, IRQs and fault evidence; compute commands can retire
  while the graphics command is parked (braided progress), and the parked
  DRAW finalizes through the normal DRAW fence path without advancing its head
  early. `A5D2_*` (`0x2360..0x23bf`) exposes capability/enable/status,
  reject/fault detail, parked/overlap/both-busy/braid counters and
  hazard/park evidence. A bounded `AuroraTop` same-line write monitor tracks
  the last four 64-byte lines written by CU data masters and raster/ROP
  masters during the parked window; a collision faults both overlapping
  contexts with `0x5f`, preserves both heads and aborts both engines when a
  compute command is active (a compute command already retired before the
  collision is not retroactively faulted).
  Reserved control bits, writes while busy and writes to read-only A5D2
  registers reject loudly. The two engines share the top's single launch/
  wgDone stream (one outstanding workgroup launch; on the default single CU
  the demonstrated overlap is compute CU work with graphics fixed-function
  work, not two simultaneous CU workgroups). Honest boundary: one parked
  graphics command at a time, shared/legacy contexts wait during a park,
  parked commands leave the per-context hang-watchdog counter until
  finalization, and the hazard detector covers only write/write same-line
  activity in its four-line window (no DMA, read/write or cache ownership
  tracking). Default serial behavior and every checked-in cycle contract stay
  unchanged. Evidence: `tests/cp/run_overlap.sh`, `tests/overlap.py` /
  `tests/test_overlap.py`, and full-RTL `tests/run_a5d2_overlap_sim.py`
  (CTest `a5d2_overlap_rtl`); see docs/06 §9.
* **A5 compute dispatch-shape increment — landed.** Bounded 2-D/3-D compute
  dispatch runs through the same AISA/CP/host/CU path: per-axis grid/block
  fields (`gx,gy,gz,bx,by,bz`) extend the descriptor and `KernelLaunch`
  additively while legacy 1-D totals remain unchanged; workgroups schedule
  once each in x-fastest order and the SIMT core derives 3-D workgroup/local/
  global IDs and `LocalInvocationIndex`/`WorkgroupSize` from the existing
  special registers. The CP preemption cursor stays the linear next-WG index,
  so a paused grid resumes in the same 3-D order; the compiler, reference
  emulator, RefBackend and RTL SimBackend share the exact limits (grid axes
  1..65535 with total 1..2^32-1, block axes 1..128 with product 1..128).
  Evidence: `dispatch3d_host`/`dispatch3d_rtl` (CPU-verified word-exact
  direct/indirect 1-D/2-D/3-D plus negative shape/limit cases) and the
  unchanged 1-D cycle contracts.
* **A2b first increment — landed (bounded time-slice quantum + host/user doorbell MMIO).** The MCU firmware scheduler (`MCU_CMD_SCHED_QUANTUM`, mailbox `0x48`) accepts a configurable quantum in MCU clock cycles (`0` reset default disables time-slicing). Priority remains strict within each engine class: higher-priority READY work preempts at the next safe point, and equal-priority READY peers round-robin after quantum expiry. Compute DISPATCH preempts at workgroup boundaries through the existing CP G7.7 save/restore; DRAW and unsupported commands fall back honestly to command-boundary completion (deferred/unsupported status, next ring head preserved), counted separately. A host/user doorbell MMIO trigger (`A2B_DOORBELL_RING` at `0x178c`, queue bitmask + engine class + owner token) latches into RTL pending bits and is serviced by firmware, which validates existence/state/enable/owner/engine and reports accepted/invalid/fault/last evidence in the `0x1760..0x178f` window; existing mailbox doorbell and A1c kernel command-interface ring remain functional over the same queue table. No true overlap, default mid-workgroup or mid-DRAW preemption, or hardware-protected per-user doorbells are claimed (the separate opt-in A2f profile adds bounded mid-workgroup compute checkpoint/restore without changing this default path). Evidence: extended `--mcu-test` stages (two equal-priority compute queues armed via MMIO doorbells, real multi-WG DISPATCHes time-sliced with word-exact outputs and bounded slice/preempt cycle evidence; real triangle DRAW command-boundary fallback; unmapped/owner/engine/disabled/state/malformed doorbell rejection and fault evidence), RTL regressions, and the Python/host suites.
* **A2d bound increment — landed (queue-state persistence + device-memory completion records).** The MCU firmware now saves each of the eight queue descriptors/state slots into MCU-surviving RTL registers on descriptor/state mutation (ring base/size/tail, fence, VM root, state/enabled/owner/priority/mode/engine/VMID, fault code/dispatch sequence, valid bit) plus persisted scheduler enabled/quantum globals. Boot restore validates each persisted descriptor (state, ring geometry/alignment, tail, VM mode, enabled/resume consistency), restores clean CONFIGURED/READY/DONE/FAULT queues (re-enabling a restored READY queue to run real work when persisted scheduler enable is set), clears invalid records, and marks in-flight RUNNING/PAUSED/auto-requeued slots FAULT with `MCU_QUEUE_FAULT_RESTORE=0x60`, restore counters and last-fault code/qid/state evidence. Explicit firmware `SCHED_PERSIST` (`0x4a` bit0) and host `A2D_PERSIST_CTL` W1P paths wipe persisted state; MCU reset alone preserves it, while A2c boot/rollback metadata compatibility is retained. Separately, firmware configures a completion ring in GPU memory via `CQ_CONFIG` (`0x4b`) or kernel-ring `KCMD_OP_CQ_CONFIG=8` (base/size/entry 32 or 64, strict validation; bad address/size/entry fault loudly with `MCU_CQ_ERR_*`/`KCMD_ERR_CQ`, `CQ_FAULTS`/`CQ_STATUS`/`CQ_LAST_FAULT` evidence) and writes exact little-endian 32-byte completion records through the MCU aperture for completion/fault/preempt/reset (queue id, engine class, status/flags, record sequence, 64-bit queue fence, queue head index, status-specific payload/tag), advancing tail/count/sequence/last-record evidence in the `A2D_*` window `0x1900..0x197f`. Honest boundary: persistence is modeled in RTL registers across MCU reset/reload, not chip power loss or flash/NVM; completion records are firmware-written log entries in host-configured memory, not a hardware DMA completion ring/interrupt; active rings are expected clean and in-flight/preempted state is faulted rather than resumed mid-command/mid-WG; protected user doorbells, live update, and true graphics/compute overlap remain future work. Evidence: extended `--mcu-test` (202 stages), new `a2d_qpersist_rtl` directed script (`tests/run_a2d_qpersist_sim.py`) covering compute DISPATCH + triangle DRAW work, warm reset/reload re-arm and in-flight fault, exact device-memory completion/fault/preempt/reset records, invalid completion-ring config faults, explicit firmware/host wipes, and legacy mailbox/kernel-ring/A2b/A2c paths; RTL/Python/host regressions.
* **A2e bound increment — landed (hardware completion-queue writer/DMA).** `GpuMcu` now contains a bounded hardware completion-queue writer with its own DMA FSM on the existing MCU aperture master/device-IOMMU path. The disjoint `HWCQ_*` host window at `0x1a00..0x1a7f` provides host-writable staging/active base/size/entry configuration, enable/apply/wipe/reset commands, validation with precise code/source/field/address/data fault evidence, tail/count/sequence/last-record and cumulative DMA/commit/abort diagnostics, sticky completion/fault IRQ status/mask/clear and the masked IRQ-line evidence; raw pending is also `MCU_IRQ_STATUS` bit5 and masked pending drives the top-level host `io.irq` line. When enabled, the firmware scheduler's existing `cq_write_record` path stages completion/fault/preempt/reset events through a new MCU mirror/event block at `0x5000..0x50ff`; the RTL validates event fields, builds the same 32/64-byte little-endian records (64-byte entries zero-pad words 8..15) and commits them only after all 8/16 dword aperture writes succeed, raising completion IRQ status and updating ring evidence. Reconfig/wipe/disable/reset cleanly abort an in-flight record (counting `HWCQ_ABORTS`, leaving tail/count/seq unadvanced; partial bytes may remain); a valid apply/wipe/reset clears the relevant state and MCU reset clears every HWCQ register. Legacy A2d firmware-written records remain the default whenever the new window is not enabled, preserving existing tests and default cycle contracts. Honest boundary (at A2e; superseded in part by A2g below): one outstanding event at a time (no multi-entry queue/scatter-gather), no MSI/message-signalled interrupt or protected consumer doorbell, no separate top-level DMA master or per-event address translation beyond the existing device IOMMU, and no persistence across MCU/chip reset. Evidence: new directed RTL row `a2e_hwcq_rtl` (`tests/run_a2e_hwcq_sim.py`) passed 207,187 RTL cycles / 677.52 s direct (`records=6+1+1+1 writes=89 faults=5 aborts=1`), and the existing A2d row reran PASS at 259,629 cycles / 850.01 s; see docs/06 §9 and docs/11 §3.1g/§4.15.
* **A2g bound increment — landed (multi-entry event queue + interrupt coalescing).** `GpuMcu` extends the A2e hardware completion writer with a bounded 8-entry pending-event FIFO plus one active DMA record: firmware (and the host validation staging in the new disjoint `EVQ_*` window at `0x1a80..0x1aff`) snapshots events at submit, the RTL drains them strictly in FIFO order and commits each record's tail/count/sequence/last-record/IRQ state atomically only after all 8 or 16 dwords complete. Full FIFO submissions reject loudly with code `7`/source `1`/field `4` plus `EVQ_FULL_REJECTS`/`EVQ_EV_RESULT`, accepted in-flight events continue draining, and firmware `hw_cq_write_record` waits on the full status bit rather than per-record completion, batching scheduler/kernel-ring events and synchronizing once before host-visible publication. Completion IRQ coalescing is opt-in (`EVQ_CTL` with clamped 1..16 threshold and 32-bit cycle timer): default disabled preserves A2e immediate completion IRQ and fault IRQ is always immediate; enabled batches completions by count or deterministic cycle expiry with sticky pending/event/raise/threshold/timer/last-latency counters, `HWCQ_IRQ_CLEAR`/`EVQ_IRQ_CLEAR` W1C aliases, and existing mask/line/MCU bit5 semantics. Apply/wipe/disable/reset/DMA-fault abort active and queued events with exact `HWCQ_ABORTS` active + `EVQ_DISCARDED` queued metadata and no metadata advance. Opt-in `EVQ_PERSIST_CTL` preserves only HWCQ/EVQ configuration across warm MCU reset (runtime state/counters always clear; default remains reset-clears). Legacy A2d firmware-written records remain the default while HWCQ is disabled. Honest boundary: still one MCU aperture/device-IOMMU DMA channel and one ring, no scatter/gather descriptors, MSI/message-signalled interrupts, protected consumer doorbell, separate fabric DMA master, or chip-power-loss persistence. Evidence: new directed RTL row `a2g_evq_rtl` (`tests/run_a2g_evq_sim.py`) covering host FIFO fill/drain order/full/backpressure, firmware burst/backpressure, coalescing/W1C/mask/clear, abort/wipe/disable/reset, opt-in persistence and legacy fallback; see docs/06 §9 and docs/11 §3.1h/§4.16.

* **A2h bound increment — landed (protected queue doorbell + message-signalled interrupt).** `ProtectedDoorbell.scala` (top-only in `AuroraTop`, same pattern as A5d, no block ABI change) adds an eight-slot hardware-validated queue doorbell table and one validated 32-bit target/data message vector in the disjoint `A2H_*` window `0x24e0..0x253f`. Each queue slot stores a 40-bit 64-byte-aligned ring base, power-of-two 64 B..64 KiB size, engine class, write-only owner key, armed latch, 4-bit generation and last accepted tail/last reason. Config writes are locked while armed; arm validates base/size/owner/engine and rotates generation, and malformed config/selector/engine/arm bits reject loudly `0x67`. Doorbell writes validate enabled engine, queue index, armed state, generation, owner key and aligned in-range tail; rejects update global fault evidence (`0x61`..`0x66`, qid/detail/target base/raw word) and only the addressed queue's last-reason byte, without touching other queues or blocking valid doorbells. The message side validates address (4-byte aligned, nonzero, `< 0x1000_0000`, high word must be zero), supports per-source sticky pending bits (bit0 accepted protected doorbell; bit1 fault or rising edge of the existing device IRQ line), mask and W1C ack, busy rejection for target/data/ack writes, delivered count, and issues a real 64-byte line write with a single 4-byte strobe through a dedicated master appended after the DMA slot; unmasked pending also drives the top-level `io.irq` level view. Reset state is disabled/masked, so legacy A2b firmware doorbell, mailbox/ring, HWCQ/EVQ, DMA and all checked-in cycle contracts are unchanged. Honest boundary: flat host MMIO has no per-process page-permission boundary, one message vector only, and the protected doorbell commits queue tail/notification state without executing the referenced ring itself. Evidence: model tests `tests/test_protected_doorbell.py` and full-RTL differential `tests/run_a2h_protdoor_sim.py` (CTest `a2h_protdoor_rtl`) checking every register/dump against `tests/protected_doorbell.py`, including firmware IRQ -> message write and legacy A2b isolation; see docs/06 §9, docs/11 §3.1i/§4.17 and docs/cp-abi.md §9.16.
* **A2h.2 bounded multi-vector message-interrupt table — landed (opt-in runtime, no ABI change).** The same top-level `ProtectedDoorbell` engine gains the disjoint `A2H_MV_*` window `0x26c0..0x271f` (24 registers) sharing its legacy-priority 64-byte-line master: eight vectors with validated 32-bit target/data, per-vector enable/mask, sticky pending/W1C ack, selected delivered counter and state; ten fixed sources (eight accepted per-queue protected doorbells, any legacy/multi-vector fault pulse and rising edge of the existing device IRQ line including A2g HWCQ/EVQ completion IRQ paths) routed by packed 3-bit source routes with a per-source mask; lowest-index eligible-vector delivery arbitration, per-vector/total delivered counters and last-vector/last-source evidence; loud fault code `0x69`/source 3 for reserved bits, bad target/high word, busy vector writes, invalid selector and enable-without-target. Reset disabled/masked (`MV_CTL=0`, `VEC_ENABLE=0`, `VEC_MASK=0xff`, `SRC_MASK=0x3ff`) so the legacy single-vector `A2H_*` window, A2b firmware doorbell and all default cycles are unchanged. Honest boundary: bounded eight fixed vectors/ten fixed sources, no per-process MMIO/IOMMU permissions, no interrupt remapping, no per-vector coalescing counter beyond sticky pending/sent. Evidence: independent model `tests/multi_vector_irq.py`, model tests `tests/test_multi_vector_irq.py`, full-RTL differential `tests/run_a2h2_mvec_sim.py` (CTest `a2h2_mvec_rtl`) PASS 34,115 cycles / 152 checks / 4 dumps including firmware/A2g EVQ IRQ -> vector writes and byte-exact MMIO/dumps; see docs/06 §9, docs/11 §3.1j/§4.18 and docs/cp-abi.md §9.18.
* **A2f bounded mid-workgroup compute preemption checkpoint/restore — landed (opt-in profile).** The per-context `CP_CTX_PREEMPT` request can now checkpoint an in-flight compute workgroup when the host enables the disjoint `A2F_*` window (`0x1f80..0x1fff`) for the context and provides a 64-byte-aligned spill base/budget. The CP asks the active CU to quiesce at a safe instruction boundary; the CU drains all LSU/TEX/fence/response state (completed stores persist, no partial instruction/store, no new instruction issues), rejects active atomics/barriers/textures/texture-gradients/multi-cycle fragment-unit state and out-of-budget state/warp or touched-LDS windows with precise codes, and otherwise spills the complete SIMT architectural state (per-lane GPRs, predicates, active/exited masks, PC, mask/reconvergence stack, workgroup/thread metadata) plus the touched shared-memory words through a real per-CU 64-byte-line spill master joined to the top arbiter/L2 path. Header/state/LDS content, magic/version/context/wg metadata, counters, cycles and fault/rejection evidence are latched in `A2F_*`. The CP records the in-flight WG index with `CP_CTX_PREEMPT_STATUS.bit4`, keeps the DISPATCH head, and resumes by re-launching the same workgroup with `checkpointRestore`; the CU restores every field and active LDS before issuing the first fetch, so a mid-WG preemption produces byte-identical outputs to an uninterrupted run, including repeated preempt/resume and two independently checkpointed contexts. The default profile is off: G7.7 WG-boundary preemption, DRAW command-boundary fallback and every default cycle contract (smoke 1,018/6,138/3,066, G3 297/`max_pending=2`, L1D 410, L1I 306, L2 1,064) are unchanged. Honest boundary: single-CU bounded state (32 KiB LDS high-water plus fixed state), no mid-DRAW/graphics checkpointing, and restore requires the original spill window/header to remain intact. Evidence: `tests/run_preempt_ckpt_sim.py` (`a2f_wg_preempt_rtl`) with directed and repeated real multi-warp/multi-context RTL runs, spill-dump and evidence checks, and the state/barrier/atomic/budget rejection matrix; extended `tests/cp/cp_preempt_tb.cpp`; docs/03/11/cp-abi/perf updates.
* **G3.2/G3.1b bounded banked RF / operand collector — landed (opt-in).**
  `AuroraConfig.rfBanks` (default 1) and `operandCollectorEntries` (default 0)
  add the bounded vector-RF banking/collector mechanism described in A3.1
  above. `RfBankReadScheduler`/`RfCollectorUnit` live in `RegisterFile.scala`;
  `SIMTCore` uses the same scheduler for response-batch and replay grants,
  captures unbuffered operands into bounded entries, and uses banked
  even/odd write ports to skip `sAluHi` for 64-bit pairs. `RF_CTL` bit0 is a
  runtime collector enable (reset on when configured), bit1 W1P clears
  evidence; `RF_CFG` reports banks/entries/enable and `0x20a0..0x20d4` holds
  the read/conflict/collection/issue/stall/discard/banked-write counters and
  packed last-entry evidence. Negative configuration (`rfBanks=3`,
  `operandCollectorEntries=3`, collector without banks or with `useMmu`) is
  rejected by configuration `require`; default configuration elaborates no
  collector state and preserves all checked-in default cycle contracts.
  Evidence: standalone Verilator bench `tests/rf/run.sh` (`rf_bank_unit_rtl`),
  full-RTL differential `tests/run_rf_sim.py` (`rf_bank_sim_rtl`), Chisel
  `RfSpec`, and `tests/test_host_regs.py` (disjointness/sim constants); see
  docs/06 §9 for measured cycle/conflict evidence.
* **A3.4a bounded opt-in multi-scheduler warp shell — landed (default
  unchanged).** `AuroraConfig.schedulers` (default `1`; `AURORA_SCHEDULERS=2|4`,
  `AURORA_WARPS` must be >= schedulers and divisible, separate
  `build/rtl-sched*`/`build/obj_dir_sched*` directories; optionally combined
  with the banked RF/operand-collector profile; other profiles reject loudly)
  wraps the existing single shared issue slot in 2 or 4 scheduler contexts.
  Resident warp `w` is owned by scheduler `w % schedulers`; each context runs
  the local ready-mask `RoundRobin`/`Gto` picker over its own scoreboard/
  barrier/LSU/TEX/active-lane eligibility mask, and a deterministic top-level
  arbiter selects one candidate per cycle (fair round-robin across ready
  contexts, or greedy-then-oldest priority by local candidate age, ties lowest
  scheduler index). `schedulers=1` is cycle- and counter-equivalent to the
  legacy `WarpScheduler` and keeps the default CU/top ABI, elaboration and all
  checked-in cycle contracts unchanged. The shell exposes per-scheduler
  `eligible`/`grant`/`issue`/`stall` counters alongside the legacy aggregate
  counters via an optional opt-in top-level debug port captured as the
  `scheduler_shell` object in `aurora.perf.v1` (no new MMIO window); it adds no
  issue bandwidth, second SIMD32 datapath or memory port, so scoreboard,
  operand-collector prefetch and banked-RF role constraints still bound every
  issue. Unsupported configs (`schedulers` not 1/2/4, non-divisible or too few
  resident warps, `scalarExport` combination, build-profile conflicts) reject
  loudly. Evidence: `SchedulerShellSpec` (config negative matrix, exact S=1
  legacy equivalence for RR/GTO, 2/4-scheduler fairness/GTO/counters,
  scoreboard-blocked ready-mask interaction), Python reference model and
  randomized invariant tests `tests/test_scheduler_shell.py`, standalone
  Verilator reference-model bench `tests/sched/run.sh` (2/4 schedulers,
  RR/GTO, 1,200 seeded cycles each), and opt-in full-RTL corpus differential
  `tests/run_sched_shell_sim.py` (word-exact emulator outputs, exact geometry
  and per-scheduler counters, single shared issue slot, default legacy report
  unchanged, optional combined RF/collector counters); see docs/06 §9 for
  measured results. Honest limits: this is 2/4 scheduler contexts/time-
  multiplexed over the existing single 32-lane SIMT execution pipeline and one
  issue slot, not four physical SIMD32 datapaths or a full four-scheduler SM;
  64+ GPR/thread physical RF and wave64 compute-only remained separate
  backlog at A3.4a; the bounded A3.4b profile below adds those opt-in.
* **A3.4b bounded opt-in 64-GPR/lane physical RF and wave64 execution —
  landed (default unchanged, no new MMIO window).** `AuroraConfig.gprs=64`
  (requires `rfBanks>1`) and `rfWave64=true` (`lanes=64`, `gprs=64`, banked
  RF; `AURORA_RF_GPRS=64`, `AURORA_RF_WAVE64=1`, separate
  `*rf-g64w64b2e2` profile directories; optional combination with
  `AURORA_SCHEDULERS=2|4`) extend the banked RF/collector and A3.4a shell.
  The core stores 64 physical GPRs/lane × 64 lanes per warp, keeps R0
  hardwired zero, fetches 16-byte-aligned AISA v2-L 128-bit instructions as
  two sequential L1I words and executes the bounded v2-L scalar
  (`IADD/ISUB/IMUL/MOV.S32`) and vector (`VMOV/VADD/VSUB/VAND/VOR/VXOR`,
  `V0..V15` alias `R4n..R4n+3`) subset with 64-bit predicate masks and
  `%laneid` 0..63 / `%tid.x` / `%warpid` metadata. Collector/scheduler role
  addressing widens to 6 bits (`addr % rfBanks` deterministic lowest-role
  grant, same-bank replay/conflict evidence, uniform/R0 bypass, two-half
  long-instruction prefetch); scalar writes, banked pair writes and
  deterministic per-bank four-word vector-group write-port commits (one word
  per bank per cycle) cover R0..R63. `RF_CFG` extends bits 9/10
  (`gpr64`/`wave64`); optional opt-in top debug ports feed additional
  `register_file` fields in `aurora.perf.v1` (`gprs`, `lanes`, `wave64`,
  `long_insts`, `high_reads`, `high_writes`, `vec_groups`, `vec_wb_cycles`,
  ...); default CU/top ABI, 32-GPR x 2-warp behavior and every checked-in
  cycle contract are unchanged. Unsupported combinations reject loudly:
  `gprs`/`lanes` outside 32/64, unbaked 64-GPR, any `useMmu`, `useMMA`,
  `scalarExport`, wave64 checkpoint code 7, texture fault 1 and unsupported
  v2-L classes fault 1. Evidence: `RfWaveSpec` config/negative/6-bit bank
  tests, independent model `tests/rf/rfwave_model.py` +
  `tests/rf/test_rfwave.py`, standalone 64x64 Verilator bench
  `tests/rf/run_wave.sh`, and full-RTL differential
  `tests/run_rfwave_sim.py` (word-exact vs independent model at block 64/128,
  CE evidence and default v2-L rejection); see docs/06 §9 for measured
  results. Honest limits: bounded v2-L scalar/vector register subset (no v2-L
  memory/texture/MMA classes, no compiler lowering; wave64 texture faults),
  no full 256 KiB/SM physical timing/area or four physical SIMD32 datapaths,
  `%lanemask`/ballot retain 32-bit destination width, and A2f checkpoint/
  restore is rejected in wave64 mode (the deeper multi-slice/wave64 spill
  layout remains deferred).
* **A3.4c bounded opt-in scale-out completion (64/128-GPR RF, wave64
  memory/uniform, 4-scheduler physical SIMD slices, dedicated scalar/uniform
  scheduler) — landed (default unchanged, no new MMIO window).** Extends the
  A3.4a/A3.4b opt-in profiles without altering the default 32-GPR x 2-warp
  wave32 ABI/cycles/contracts. `gprs` accepts 64 or 128 with banked RF
  (`rfBanks>1`, optional collector); 8-bit v2-L fields reach `R0..R127` and
  vector groups `V0..V31`, with loud fault 1 for invalid indices/windows.
  v2-L `VLD.128`/`VST.128` execute on the real bounded 128-bit global LSU path
  and the opt-in v2-L UNIFORM class (`UMOV/UADD/USUB/UAND/UOR/UXOR/USHL/USHR/
  USAR/UCOPY`, `UR0..UR127`, `UR0` zero) executes once per warp; unsupported
  v2-L classes still fault 1. `AURORA_SCHED_SIMD=1` (`schedulers=2|4`,
  `warpsPerCU` a positive multiple of schedulers; warps interleaved
  `slice=warp%schedulers`) builds `MultiSimtCore`: one physical `SIMTCore`
  slice per scheduler (independent fetch/decode/issue/local warp scheduler/
  scoreboard/RF/collector/SIMD), with round-robin owner-tagged shared-port
  routers (I-cache, D-cache, LDS, TEX), broadcast launches/control, cross-slice
  barrier coordination, global fault abort and per-scheduler/aggregated perf
  counters. Build directories append `-w<warps>` for multi-warp-per-slice
  profiles. With two active warps per slice the collector prefetches and
  collects normally; a single active warp per slice uses the bypass path.
  The standalone 128-GPR x 64-lane RF/collector Verilator bench
  (`AURORA_RF_GPRS=128`, `tests/rf/run_wave.sh`, 7-bit role addressing and
  R0..R127 storage) and `scaleout_uniform128.s` (UR126/127) complete the
  128-GPR/128-uniform model and unit-RTL coverage; the full-system 128-GPR
  wave64 simulator remains deferred. Dedicated
  `AURORA_UNIFORM_SCHED=1` (`uregs=64|128`, separate from legacy
  `scalarExport`) adds `UniformScheduler` with one dedicated scalar/uniform
  issue port, RR/GTO arbitration across up to four slices, one outstanding
  request per slice, conflict/reject counters, 64/128-entry uniform file,
  ordered export handshake (disabled fault 8, malformed fault 1) and existing
  `SCALAR_*` evidence. Python/model support: emulator `lanes`/`gprs`/
  `uniform_regs`, independent `SimdSchedulerModel` and `UniformSchedulerModel`
  (`tests/scaleout_model.py`), extended wave64 RF model, `CompileOptions.wave64`
  compiler target (v1 64-lane metadata; wide subgroup mask primitives loudly
  rejected), and RefBackend 64-lane v1 execution (v2-L loud reject). Builds
  are separate profile directories with `-DAURORA_SCALE_OUT`/`_UNIFORM_SCHED`/
  `_SCHED_SIMD`/`_SCHED_SHELL`/`_RF_WAVE` perf evidence in `aurora.perf.v1`
  (`scale_out` schema `aurora.scale_out.v1` with explicit schedulers /
  warps-per-scheduler / scheduler-SIMD / lanes / GPR / wave64 / uniform-regs
  geometry, `scheduler_shell`, `register_file`); `RF_*`/`SCALAR_*` windows are
  reused with no new MMIO words. Evidence: `ScaleOutSpec` config/RF128/uniform
  scheduler checks, `tests/test_scaleout.py` (18 tests including multi-warp
  SIMD model, 128-GPR/128-uniform and 128-GPR vector-group emulator/model
  checks), standalone 128-GPR x 64-lane RF Verilator bench, opt-in full-RTL
  `tests/run_scaleout_sim.py` (existing corpus exact, multi-warp per-slice
  corpus and collector evidence, per-scheduler counter sums, uniform 64/128
  export corpus, wave64/v2-L corpus and default rejection per built profile),
  fresh default build and default-contract checks. Honest gaps: bounded
  functional/structural profile (no synthesis area/timing/FPGA claim, no
  MMU/weak-memory combination, no wave64 texture/MMA, RefBackend lacks v2-L
  memory/uniform, compiler lacks v2-L lowering and 64-bit-mask subgroup ops,
  `%lanemask`/ballot remain 32-bit, checkpoint remains slice-0 only and is
  deferred for scale-out/wave64, full-system 128-GPR profile deferred).
* **A3.2 bounded scalar/uniform datapath and scalar export bus — branch slice
  (opt-in).** `AuroraConfig.scalarExport` (default false;
  `AURORA_SCALAR_EXPORT=1` profile into `build/rtl-scalar`,
  `build/rtl-blocks-scalar`, `build/obj_dir_scalar/aurora_sim_scalar`; rejects
  `useMmu`, `rfBanks>1` and operand-collector combinations) adds a dedicated
  single-lane 32-bit `ScalarUniformUnit` executing class-4 uniform
  `UADD/USUB/UAND/UOR/UXOR/USHL/USHR/USAR` once per warp on the existing
  16-word uniform file (`UR0` hardwired zero), and `UEXP` exporting one
  uniform word plus 16-bit tag through a round-robin top-level
  `ScalarExportBus` into a bounded 16-record ring. Back-pressure stalls the
  warp with exact counters; unsupported host modes/malformed writes reject
  loudly; a disabled bus faults code 8 (`EXPORT_FAULT`) rather than dropping
  data. The disjoint `SCALAR_*` window `0x2480..0x24dc` reports
  geometry/CTL/status, per-CU scalar instruction/read/export/stall/reject
  counters, ring head/tail and selected meta/value with W1P pop/clear.
  Default profile elaborates none of the bus, decodes these words as illegal
  instructions and keeps all checked-in cycle contracts; this is a bounded
  scalar observability/ALU slice, not a separate scalar issue port,
  64-register file, per-lane fragment export bus or compiler lowering.
  Evidence: `ScalarSpec`, `tests/test_scalar_uniform.py` and full-RTL
  `tests/run_scalar_export_sim.py` (`scalar_export_sim_rtl`); docs/06 §9.
* **G2.8 bounded scalar 64-bit global memory — landed.** The narrow-address path now accepts naturally aligned scalar `LDG.U64`/`STG.U64` and generic `LD.U64`/`ST.U64` global loads/stores (and the existing 64-bit shared staging path) in the assembler/emulator, RTL SIMT LSU/L1/L2, LLVM compiler and Vulkan `SimBackend`. Each lane access is split/merged as two little-endian 32-bit word transactions (low word at the lower address) into aligned even GPR pairs; there is no per-instruction atomicity (documented non-atomic split-store boundary, no 128-bit atomicity). The RTL validates base/destination/source pairs, uniform pair ranges and per-active-lane 8-byte alignment before issuing any word request (codes 1/2), supports predication and divergent BSSY/BSYNC paths, and extends the conservative L1D line coalescer to naturally aligned 64-bit global accesses (two adjacent word strobes per lane; same-start store groups still serialise; `COALESCE_L1_REQ/LINE/MEM` counters). 64-bit atomics, 128-bit vector memory and 64-bit shared compiler lowering are rejected/fault loudly. Evidence: `tests/run_mem64_sim.py` (direct/dynamic/predicated/divergent, sector/line boundary offsets, misaligned and raw illegal vectors), `tests/random_isa/run_random_isa.py --kind mem64`, `tests/run_coalesce_sim.py` 64-bit kernels, `tests/test_mem64.py`, `int64_mem.comp` on RefBackend/SimBackend and CTest rows `mem64_rtl`/`random_isa_mem64_rtl`; details and measured cycles are in docs/06 §9. Remaining gaps: 64-bit atomics and 64-bit shared compiler lowering, 128-bit vector memory in the narrow/SimBackend path, cross-instruction/warp coalescing, and non-atomic split-store semantics (no 128-bit atomicity).
* **G2.9 bounded 64-bit shared lowering + 64-bit global atomics — landed.** The LLVM narrow-address compiler now lowers scalar `int64_t`/`uint64_t` shared loads/stores to dedicated `LDS.64`/`STS.64` with dynamic shared index GEPs, predication/divergence and little-endian pair semantics; statically misaligned constant shared offsets reject at compile time and runtime misalignment faults code 2 in RefBackend/RTL. The 64-bit global/shared atomic set is now complete for all eight selectors (`ADD/MIN/MAX/AND/OR/XOR/EXCH/CAS`) on global `ATOM`/`RED` and shared `ATOMS`, including signed `.S64` MIN/MAX and `RED.CAS.U64`, full `AtomicALU64`/SharedMem 8-byte serialized RMW with bank-select alignment, SIMTCore/L1/L2/AXI same-line ordering and L1 invalidation/MSHR poisoning, and LLVM/RefBackend/SimBackend lowering. Misaligned 8-byte atomics fault code 2; malformed pairs, 16-byte atomics and unsupported encodings reject/fault code 1; `shaderInt64` is advertised for the completed scalar surface from G5.x (16-byte atomics/scoped forms remain unsupported). Evidence: `tests/run_atomic64_sim.py` (CTest `atomic64_rtl`), `tests/random_isa/run_random_isa.py --kind atom64` (`random_isa_atomic64_rtl`), `tests/test_mem64.py`, `int64_shared.comp`/`atomic64.comp` on RefBackend and RTL `SimBackend`, plus `llvm_compiler`/`sim_backend_unit` directed checks. Remaining gaps: 16-byte/128-bit atomics and vector memory in the narrow path, weak/scoped ordering beyond the device-scope serialised model, gem5 interpreter coverage (scalar breadth and `shaderInt64` advertisement landed later in G5.x).
* **G5.xd opt-in bounded scoped-memory ordering/visibility slice — landed (default unchanged).** `AuroraConfig.weakMemory` (`AURORA_WEAK_MEM=1`, separate `build/rtl-weakmem` / `rtl-blocks-weakmem` / `obj_dir_weakmem/aurora_sim`, 1 CU × 4 warps, physical global addresses, default serial 64 B L2, no new MMIO) decodes the class-7 scoped `LDG`/`STG` (32-bit) and `ATOM`/`RED`/`ATOMS` (existing 32/64-bit atomic widths) forms and maps them to the existing LSU/L1/L2 execution path. A bounded two-entry per-warp FIFO store buffer holds whole relaxed global store instructions (per-lane address/data/type/scope/lane mask); relaxed stores retire into the FIFO, same-word own-store loads drain overlapping entries, full FIFOs park and drain the oldest entry through a normal LSU slot, release stores/atomics/fences drain the issuing warp FIFO, acquire loads/atomics/fences pulse a local L1D visibility invalidate and wait a fixed window, and kernel end drains all buffers before done. `MEMBAR` order bits are real in this profile (`RELAXED` no-op, one-sided `ACQ`/`REL`, `ACQ_REL` both); CTA fences complete at the local CU drain+local-L1D ordering point without the top-level handshake, while GPU/SYS fences keep the top-level L2 drain/writeback + all-L1D invalidate handshake (`smsp__membar_gpu_ops`/`wait_cycles` distinguish them). All atomics remain on the serialized device-scope SC RMW path. Unsupported scope 3, reserved fields, invalid load/store orders, scoped 8/16/64/128-bit load/store widths, 8/16/128-bit atomics and non-zero atomic offsets fault code 1; the default profile still faults all class-7 scoped words and keeps its conservative CTA handshake and exact cycle/ABI contracts. Evidence: independent bounded store-buffer model `tests/litmus/weak_model.py` (exhaustive MP/SB/IRIW and seeded random permitted/forbidden sets), canonical/random AISA emitter `tests/litmus/weak_cases.py`, full-RTL differential `tests/run_weakmem_sim.py` (3×3×3 canonical litmus, directed spin MP, CTA-vs-GPU fence counter/cost distinction, class-7 32/64-bit atomics byte-exact vs emulator, 12 seeded random cases, illegal code-1 matrix, relaxed-fence legal control), extended `tests/test_litmus.py`; docs/03 §3.4b, docs/06 §9. Honest gaps: not a production weak/TSO model; single-CU single-L1/L2 point of coherence forbids classical IRIW disagreement even relaxed; per-warp FIFO keeps store-store order so MP's relaxed weak-only outcome is not produced (SB `(0,0)` is the weak-only witness); no scoped 64-bit load/store or sub-word/128-bit atomics, no multi-CU visibility protocol, `SYS == GPU`; reference emulator remains SC.
* **G7/Vulkan 1.3 `copy_commands2` copy/blit/resolve — landed.** `VK_KHR_copy_commands2` (spec version 1) and the Vulkan 1.3 core + KHR entry points are advertised: `vkCmdCopyBuffer2`, `vkCmdCopyImage2`, `vkCmdCopyBufferToImage2`, `vkCmdCopyImageToBuffer2`, `vkCmdBlitImage2`, `vkCmdResolveImage2` plus core `vkCmdCopyImage`/`vkCmdBlitImage`.  Bounded real semantics: multi-region buffer copy2; buffer↔image copy2 with 2D/array/3D mip/layer/z-slice subresources, non-negative offsets/extents, validated/padded `bufferRowLength`/`bufferImageHeight`, texel-block alignment, overflow-safe bounds and overlap checks, bounded block-aligned partial compressed copies for BC1..BC5 4x4 blocks (8/16-byte blocks, UNORM/sRGB exact-format) and ASTC plus full-mip compressed copies; image↔image copy2 subregions across mips/layers/3D depth slices and partial compressed subrects; nearest blit for 4-byte RGBA8 UNORM/SRGB/UINT/SINT and Q16.16 clamped bilinear blit for RGBA8_UNORM; the existing full-image 4×/8×→1× colour resolve contract executed through the real RTL ROP resolve job on `AURORA_VK_BACKEND=sim`.  Any non-null pNext chain (copy transform/extension structs), `sType` mismatch, wrong aspect/plane, unsupported format/filter, sample-count violation, layout/usage error, bad offsets/strides/extents, overlap, non-block-aligned/misaligned/out-of-range compressed partial copy or compressed 3D BC volume (at that slice; Batch 14 X1 adds bounded BC1..BC5 2D-slice volumes) is rejected loudly at record time with no partial mutation; no format conversion/transcoding, 2D↔3D mixing, depth/stencil copy/resolve or multisampled copy is claimed.  Copy/blit moves execute in the ICD UMA memory glue on both backends (same as prior copy commands) while the RTL row proves interop with a real storage-image compute dispatch and two RTL ROP resolve jobs: 6,464-byte RefBackend/RTL dump (including the BC1..BC5 partial-copy matrix) with 0 differences, 3,049 compute cycles and 913/1,937-cycle resolve jobs.  Evidence: `copy_commands2_host`, `copy_commands2_negative_host`, `copy_commands2_rtl`, `texture_bcpartial_host`; docs/05 §5.8, docs/06 §9, docs/vulkan-rtl-backend §5.10.
* **G5.x scalar 64-bit integer breadth + shaderInt64 — landed.** The LLVM front-end and backend complete the bounded scalar SPIR-V 64-bit surface on the existing AISA v2 ALU/memory words and 32-bit `POPC`/`CLZ`/`BREV`: bitfield insert/extract, bit-reverse/count, carry/borrow and extended multiply, GLSL min/max/clamp/abs/sign and find-bit builtins, rotate idioms, exact integer<->binary32 conversions (round-to-nearest-even for integer->float, saturating truncation and NaN-to-zero for float->integer), 64-bit push-constant members, scalarised `u64vec2` std430 layout (16-byte stride), 64-bit graphics stage arithmetic and `instcombine` LLVM-intrinsic recognition. The class-0 `SETP` unsigned-selector encoding is corrected for 32-bit signed/unsigned compares. `VkPhysicalDeviceFeatures::shaderInt64` is now advertised and checked by the extension feature test; `int64_ops`, `int64_vec`, `int64_extended` and `int64_push.vert/frag` run directed/random compute and vertex/fragment staging on RefBackend and the RTL `SimBackend`, while 64-bit graphics stage I/O and `Float64` conversions reject loudly. Evidence: `llvm_compiler` (`int64_ops` 722 AISA words, directed + 4 random batches; `int64_extended` 241 words; `int64_vec` 57 words; `int64_push.vert/frag` 64/64 records/fragments), `sim_backend_unit` RTL runs, the extension feature test, docs/06 §9 and G5.x roadmap row. Remaining gaps: 16-byte atomics, 128-bit/saturating results, 64-bit stage I/O, `Float64`, vector `OpPhi`, scoped class-7 RTL forms, v2-L 64-bit classes and gem5 coverage of the new class-7 ops (128-bit vector global memory landed by G2.10).
* **A2c bound increment — landed (firmware packet producer + verified boot/update rollback).** The MCU firmware (`MCU_CMD_PKT_JOB`, `0x49`) builds bounded type-3 packet streams and complete DISPATCH/DRAW/control descriptors in GPU memory from compact job specs (NOP/TIMESTAMP/FENCE, DISPATCH/FENCE, DRAW/FENCE; explicit FENCE, zero flags, 4-byte packet ring offsets, 64-byte-aligned ring base, 32-byte-aligned descriptors) and arms a packet-mode queue; the CP executes firmware-produced packets with word-exact vecadd/triangle outputs and fences identical to the legacy/direct path, while `A2C_PKT_*` and `CP_PKT_*` counters plus ring base/tail/head evidence record the job. Boot/update is upgraded from checksum/header only to a real SHA-256 digest gate over the 16-word-header payload, a re-hash at boot time for a pending slot, persistent-modeled A/B slot flags/version/length/address/digest in RTL registers surviving MCU reboot, and a monotonic anti-rollback version floor. Update-check rejects bad magic/length/header/checksum/hash/version (downgrade) with precise status/version/fault evidence; boot rejects a corrupted pending payload and rolls back to the prior active slot; `SVC_BOOT_ROLLBACK` (`0x62`) explicitly reverts to a valid known-good slot without lowering the floor; recovery with a fresh valid update is tested across real firmware reboots. Evidence lives in the `A2C_*` host window `0x17a0..0x184f`; the firmware is built as RV32IC (`COMPRESSED_ISA=1`) to keep full SHA-256/A2c metadata inside the 16 KiB SRAM. Honest boundary: this is a functional integrity/slot model, not a hardware root of trust, signature chain, live SRAM update, flash/NVM store or power-fail atomic update; indirect packet buffers and multi-job firmware packet chaining remain future work (COPY/FILL job emission is covered by the A5c firmware producer). Evidence: extended `--mcu-test` (177 stages), new `a2c_fw_rtl` directed script (`tests/run_a2c_fw_sim.py`) using Python `hashlib` for independent SHA-256, RTL/Python/host regressions.
* **A1c first increment — landed (opt-in second physical engine added by A5d.2 below).** Hardware ring contexts gain shared/graphics/compute engine classes, fair per-class arbitration, cross-engine `WAIT_OTHER`, and per-engine evidence; the MCU firmware adds a kernel command-interface control ring over the queue-descriptor table (queue configure/enable/disable/doorbell/preempt/reset/query, precise fault/recovery). In the default path the shared execution path still serializes commands; A5d.2 (below) makes overlap an explicit runtime opt-in with a second physical `DrawEngine` and bounded hazard detection. Remaining A1c/A2/A1 work: full default/multi-queue async overlap breadth on every engine, hardware completion queues, hardware-protected per-user doorbells, per-queue preemption beyond bounded workgroup/command boundaries, firmware packet builder, indirect command buffers inside packets, and verified boot/update rollback.
* **A1d shared GPU MMU/TLB hierarchy first increment — landed (opt-in, `sharedMmu=true`/`AURORA_SHARED_MMU=1`).** `SharedMmu.scala` adds one top-level 64-entry TLB / 16-entry PWC / Sv39 walker service shared by the CP and all CUs through per-engine Decoupled ports; entries are tagged by ASID(PASID)+VMID (and store provenance engine/context) with shared cross-engine hits, while global leaves match every tag. Flush-all, flush-by-ASID/PASID and flush-by-VMID pause new requests, drain the accepted request, invalidate matching TLB/PWC entries across all engines, advance the epoch and emit applied flush pulses that drop CU L1I/sticky-fault state; counters expose shootdowns, invalidated entries and drain cycles, and the last-fault record plus CP/CU-data/CU-fetch counters give VMID/ASID/context/VA/access attribution. The `0x1880..0x18e7` host window exposes evidence and explicit controls; the CP's `CP_CTX_PT_VMID` now feeds the shared tag, and A1a `CP_VM_*` counters reflect the shared CP port. Default `sharedMmu=false` builds remain per-engine and preserve all checked-in cycle contracts. Evidence: `tests/shared_mmu/run_shared_mmu.py` (3-port directed: CP/CU sharing+PWC, ASID/VMID isolation, global, flush-all/asid/vmid, concurrent drain, faults), `tests/run_shared_mmu_sim.py` (full RTL: two contexts same-VA private roots, CU+CP translation, remap+flush-by-ASID, fault/recovery, legacy physical bypass), `tests/mmu/run_mmu.py`, CP/RTL regressions and host-register checks. Remaining: PCIe-class page-request transport and exact per-device shootdown outside the bounded invalidation protocol, nested two-stage translation across all engines, independent DMA/copy-engine and scanout translation, unifying the MCU aperture device IOMMU/PASID table with the shared hierarchy, hardware A/D, and multiple walkers/outstanding requests. **G4.4 bounded two-stage slice — landed:** `TwoStageMmu.scala` chains two Sv39 units (stage 1 VA->GPA via the graphics `satp`; stage 2 GPA->HPA via `s2Satp` with supervisor device permissions) on the per-engine graphics data path (`GfxMemTranslator`), adding a second walker master appended to the existing arbiter/L2 stream, stage-attributed faults (`stage=1/2`, codes 0..8 plus 10 unsupported stage-2 config and 11 GPA bit39 range), flush-all / flush-by-ASID / stage-2-only flush with epochs, and the disjoint `TS_MMU_*` host capability/control/fault/counter window `0x1d80..0x1def`. Stage 1 PTE fetches remain physical and permission checks are independent per stage; ATS/PRI, remote TLB invalidation, CP/CU/MCU two-stage and stage-1-table GPA walks remain open. Evidence: `tests/two_stage/run_two_stage.py` (22 requests/371 cycles), `tests/test_two_stage_mmu_model.py` (10 tests), `tests/run_two_stage_sim.py` (full-RTL graphics raw job byte-exact physical vs VA->GPA->HPA, stage-2 remap+flush), default `tests/gfx_vm/run_gfx_vm.py` unchanged and default smoke/G3/L1/L1I/L2 contracts rechecked.
* **G6.6q opt-in shared read-only L1T texture cache — landed (default unchanged).** `SharedTextureCache.scala` provides a bounded tagged service shared by all CU TMUs: default 16 KiB, 2-way, 128 sets (64-byte lines), exact LRU and 4 MSHRs (`AuroraConfig.sharedL1tBytes/sharedL1tWays/sharedL1tMshrEntries`; `AURORA_SHARED_L1T=1`, optional `_BYTES`/`_WAYS`/`_MSHRS`), 8-bit explicit request tags echoed with the `src` requester index, round-robin arbitration across up to 16 tagged ports (integrated for the 1-CU fast and 2-CU wide models), per-port 8-entry response FIFOs with request backpressure instead of drops, cross-port hits/merges/hit-under-miss, exact LRU, fill poisoning for invalidated in-flight lines, coherent line invalidation on host coherent-write apertures and snooped device writes leaving the merged arbiter (STG/COPY/FILL/ROP), and global invalidation on `TMU_CTL`/`L2_CTL`/`L1T_SHARED_CTL`. The disjoint host window `0x1e80..0x1ed7` (aggregate/geometry) and `0x1f40..0x1f7f` (four per-port counters) is verified disjoint by `tests/test_host_regs.py`; the default per-CU 4 KiB cache and all checked-in cycle contracts remain unchanged. Evidence: standalone 78-check directed+randomized shared-cache bench (6,659 cycles; 4 tagged requester ports), raw full-RTL fast tests (host-write invalidation, launch-retained descriptor hits with only the invalidated texel refilled, `TMU_CTL` and `L1T_SHARED_CTL` global refills, STG+MEMBAR device-write snoop coherence; 32.23 s), wide 2-CU block/top elaboration + ABI `CU 188 ports, 2 instances` (full wide Verilator/raw run not completed in the bounded build window), `tests/tmu` default sampling 21,731 cycles and cache 91 cycles unchanged, 7/7 targeted host texture rows, Python 584 tests / 5 skipped; details in docs/06 §9. Four TMUs/SM remain open at that slice; shared L0 texture-cache breadth landed in G6.6q.3, the shared read-only L0 instruction-line cache landed opt-in in G6.6q.4a, and the Batch-15 residual above composes physical 4-TMU with the shared L0/L1T/L0I hierarchy and arbitration window.
* **G6.6s opt-in four-slice texture requester contexts — landed (default unchanged).** The default `tmuSlices=1` path remains the single-TMU core/TMUE/CU ABI and all checked-in cycle contracts. `AURORA_TMU_SLICES=2|4` (or `AURORA_TMU4=1`) maintains 2 or 4 requester context slots per CU and assigns each texture instruction round-robin to the next free slot (up to `min(warps, slots)` outstanding concurrently; the default 2-warp fast CU rotates through all four slots). `TmuSliceScheduler` buffers one request per slot before round-robin issue into the existing `TextureUnit` sampler/cache (private per-CU 4 KiB or shared L1T), tags responses by owner slot with backpressure to the sampler, never drops requests and drives the exact same decoded operands, so texel/LOD/format/fault results match the single-TMU contract. A single-slot fault response aborts the kernel cleanly; drained in-flight responses are discarded. The opt-in `TMU_SLICE_*` host window (`0x2160..0x21bf`, reserved free range, disjoint from ATS/RF/MEMCTL/TS_MMU/ROP_WIDE) exposes enabled/slices/CU geometry, aggregate reqs/resps/texels/faults/stalls and per-slot reqs/resps/texels/faults. This is four requester contexts over one sampler datapath, not physical four-sampler replication; physical four TMUs/SM remain open (shared L0 texture-cache breadth landed in G6.6q.3; the shared read-only L0 instruction-line cache landed opt-in in G6.6q.4a). Evidence: Scala `TmuSliceSpec` negative config rejection; Python cycle-model scheduler tests `tests/test_tmu_slices.py` (directed backpressure/fault/counters, six-request slot rotation, 25 seeded randomized rounds); standalone `tests/tmu/slice_tb.cpp` (263 checks / 2,789 cycles: four concurrent contexts, deterministic issue/response order, backpressure, per-slot counters, fault isolation, 240 seeded random TEX/TLD/TXL requests); full-RTL `tests/run_tex_slices_sim.py` (three 0x2800-byte outputs word-exact vs emulator, 10,171 cycles, slots `[2,2,1,1]`, per-slot texels/stalls and fault code 1; CTest `texture_tmu_slices_rtl` 50.95 s); default fresh build keeps `CU 236` ports (opt-in `CU 255`) and smoke/G3 contracts; details in docs/06 §9. Shared L0 texture-cache breadth landed in G6.6q.3; the shared read-only L0 instruction-line cache landed opt-in in G6.6q.4a; physical four-TMU/SM sampler replication remains open.
* **G6.6q.4a opt-in shared read-only L0 instruction-line cache — landed (default unchanged).** `SharedL0InstructionCache.scala` adds a bounded top-level tagged read-only instruction-line cache shared by CU instruction fetch requesters (`AuroraConfig.sharedL0i`/`AURORA_SHARED_L0I=1`, separate profile; default 2 KiB, 2-way, 16 sets of 64 B lines, exact LRU, 2 MSHRs, optional bounded `_BYTES`/`_WAYS`/`_MSHRS`). The opt-in CU adapter maps the core's `ICacheReq` to a tagged line lookup and extracts the requested 64-bit instruction pair from the returned line; cross-port hits/MSHR merges/hit-under-miss, per-port 8-entry response FIFOs/outstanding backpressure, single tagged downstream line lookup (bridged to one read-only memory master), fill poisoning, host/device line invalidation, global `L2_CTL`/`L0I_SHARED_CTL` bit1 invalidate and L0-only `L0I_SHARED_CTL` bit0 invalidate are implemented. The disjoint `L0I_SHARED_*` window (`0x2840..0x289f`; docs/perf.md §3.18c) exposes geometry and aggregate evidence; default `sharedL0i=false` elaborates none of it, preserves the per-CU L1I path and all checked-in cycle contracts, and reads the window as zero. Unsupported combinations are rejected loudly at config/build. Evidence: `SharedL0ISpec` (3 tests), `tests/test_l0i.py` (9 tests), standalone four-port `tests/l0i/l0i_tb.cpp` **95 checks / 6,789 cycles** (seeded 6,000-round random phase), full-RTL `tests/run_l0i_sim.py` **PASS 14,810 cycles** (exact vecadd 1,001 / saxpy 6,121 outputs, host-coherent instruction-line patch refill, global/L0-only/L2 invalidation, device STG snoop patch), default-window zero check, and Python suite 815 tests / 5 skipped; opt-in build ABI `CU 251` ports vs default `CU 238`, default contracts unchanged. Honest limits: the opt-in profile replaces the per-CU L1I with the shared service rather than forming a private-L1I+L0I hierarchy; one downstream line port; fixed 64 B lines; no physical 4-TMU/sampler replication; no MMU-translated texture addresses; wide 2-CU opt-in build not run.
* **G6.6q.4c opt-in private-L1I plus shared-L0I coherence hierarchy — landed (default unchanged).** `AuroraConfig.sharedL0iHier` (`AURORA_SHARED_L0I_HIER=1`, implies `sharedL0i`; separate `rtl-shared-l0i-hier`/`obj_dir_shared_l0i_hier` profile) keeps each CU's coherent 32 KiB/2-way/64 B/4-MSHR private L1I and routes L1I line misses through a single-outstanding tagged `L1ISharedL0IAdapter` into the shared read-only L0I service. Host coherent-write and snooped device-write line invalidations hit both levels and poison matching in-flight fills; `L2_CTL`/`L0I_SHARED_CTL` bit1 globally flush both; `L0I_SHARED_CTL` bit0 invalidates L0I only (preserving private L1I hits and replaying dropped L1I fills); bit2 invalidates L1I only (refilling from warm L0I); CTL read bit8 reports the hierarchy. No new MMIO window/word is added (`L1I_V2_*` reports private L1I counters, `L0I_SHARED_*` the shared L0I service). Default/flat L1I/L0I behavior, block ABIs and cycle contracts stay unchanged; unsupported combinations reject loudly. Evidence: `SharedL0ISpec` hierarchy negative matrix, `tests/test_l0i.py` independent two-level model (fills/eviction/backpressure/merges/tags/replay/L0-only/L1I-only/global/line snoop/random invariants), extended standalone four-port `tests/l0i/l0i_tb.cpp` (round-robin fairness/tags + global in-flight drain), and full-RTL `tests/run_l0i_sim.py --mode hier` (exact vecadd/saxpy outputs, host code patch, L0-only/L1I-only/global/L2 invalidation, device STG snoop, illegal-instruction fault). Honest limits: full-RTL fast build exercises one CU; no physical 4-TMU/sampler replication, wave64 or wide 2-CU hierarchy build claim; fixed 64 B lines and one downstream line port remain.
* **G6.6q.3 opt-in shared read-only L0 texture line cache — landed (default unchanged).** `SharedL0TextureCache.scala` layers a bounded tagged 2 KiB/2-way/16-set/64 B-line exact-LRU cache with 2 MSHRs (`AURORA_SHARED_L0T=1` implies `AURORA_SHARED_L1T=1`; optional bounded bytes/ways/MSHRs) in front of the shared L1T service, serving each CU's texture requester port (and its four requester contexts under `AURORA_TMU_SLICES=2|4`). Cross-port hits/MSHR merges/hit-under-miss, per-port 8-entry response FIFOs/outstanding backpressure, single tagged downstream L1T lookup, fill poisoning, host/device line invalidation, global two-level invalidates (`TMU_CTL`/`L2_CTL`/`L1T_SHARED_CTL`), L0-only `L0T_SHARED_CTL` invalidate (draining/discarding an in-flight downstream fill without leak/install), and aggregate evidence in the disjoint `L0T_SHARED_*` window (`0x2600..0x265f`; docs/perf.md §3.18b) are implemented. Default `sharedL0t=false` elaborates none of it and keeps private-cache/shared-L1T-only paths and all checked-in cycle contracts. Evidence: Scala `SharedL0Spec` negative config rejection; Python model `tests/test_tmu_l0.py` (9 tests, directed + 8-seed random invariants); standalone `tests/tmu/l0_cache_tb.cpp` (95 checks / 6,789 cycles, 4 tagged ports); full-RTL `tests/run_tex_l0_sim.py` (20,342 cycles): exact four-slice 0x2800-byte dumps, 64x64 eviction scan, host-write/TMU_CTL/L1T_SHARED_CTL/L0T_SHARED_CTL invalidation hierarchy, STG+MEMBAR snoop coherence, matching invalid-descriptor code-1 fault; fresh opt-in build ABI `CU 270` (top-only L0 module, no block port change), default build ABI `CU 238`, default contracts smoke 1,018/6,138/3,066, G3 297/`max_pending=2`, L1D 410/L1I 306/L2 1,064, TMU sampling 30,643/cache 91/shared 6,659 unchanged; Python 733 tests/5 skipped, CTest 192 rows/116 skip properties. Honest limits: shared L0 line cache over one shared sampler per CU (not physical four-TMU/SM replication or a shared instruction cache), single downstream L0→L1T port, wide 2-CU shared-L0 profile unbuilt.

* **G4.4 continuation bounded remote/device-TLB invalidation protocol — landed (opt-in, `tlbInvalidation=true`/`AURORA_TLB_INV=1`).** `TlbInvalidation.scala` owns a four-entry invalidation FIFO (`global`/`VMID`/`ASID`/bounded `VA-range` scopes with descriptor validation), deterministic completion sequencing (`QUEUE_TAIL`/`QUEUE_ACK`/`LAST_COMPLETION`), stale-epoch suppression of descriptors covered by an applied global invalidation, drain-busy deferral, programmable timeout/retry with terminal fault code 5 and status/IRQ mask/W1C pending semantics, and the disjoint `DTLB_*` window `0x2100..0x215f`. Its broadcasts are wired into the existing CP-VM/CU/graphics/`SharedMmu` and `DeviceIommu` flush paths: non-shared per-engine MMUs conservatively map VMID to flush-all and VA-range to flush-by-ASID, `SharedMmu` adds exact VA-range TLB span matching with conservative matching-ASID/VMID PWC drop (`flushVa`/`appliedFlushVa*`/`flushVa` stat), and `DeviceIommu`/`GpuMcuIO` add a one-cycle flush acknowledge (`flushAck`/`iommuInvAck`) that protocol completion waits for (alongside shared drain applied pulses). Default `tlbInvalidation=false` builds instantiate nothing and read zero; the opt-in build resets `DTLB_CTL=0`. Evidence: `tests/tlb_inv/run_tlb_inv.py` (92 checks/178 cycles), `tests/test_tlb_invalidation_model.py` (9 tests), extended `tests/shared_mmu/run_shared_mmu.py` (VA-range phase; 40 requests, `flushVa=2`), `tests/run_tlb_inv_sim.py` (full-RTL window/scopes/negative/timeout/retry/stale/IRQ, two-stage graphics raw byte-exact baseline, stage-2 remap via DTLB invalidation, concurrent CP two-stage DRAW), and `tests/test_host_regs.py` window disjointness. Remaining gaps: PCIe transport, page-request messages, exact VA-range on per-engine MMUs/PWC, per-device independent acknowledges, multi-outstanding invalidations, and nested two-stage across CP/CU/MCU.
* **G4.4.3 bounded nested stage-1 PTE GPA->HPA continuation — landed (opt-in, `TS_MMU_CTL` bit1).** `NestedStageMmu` (a nested-capable `MMU` core) exposes stage-1 PTE line fetches as guest-physical addresses through `TwoStageMmu`/`GfxMemTranslator`; each PTE fetch is translated GPA->HPA through the stage-2 Sv39 walker/TLB/PWC (supervisor read, `SUM=1`, `MXR=0`, `D=0` not required) and read at the resulting HPA on the stage-1 walker master. Stage-1 root/table pointers/leaves are GPAs with bit-39 loud range rejection (code 11); PTE-fetch stage-2 faults abort the stage-1 walk and are attributed to stage 2 with the faulting PTE GPA in `TS_MMU_LAST_FAULT_GPA_*`; nested without stage-2 is rejected loudly with code 12, bad stage-2 MODE/root stays code 10, and `sharedMmu=true` rejects nested graphics requests with code 12. Existing `TS_MMU_*` window words carry capability bit5 (`0x0027_193f`), CTL bit1, status bit4 and `TS_MMU_REJECTS`; no new window or block port is added. Both-stage `TS_MMU_FLUSH`/`FLUSH_ASID` clear nested PTE caches and in-flight pre-flush walks cannot refill stale entries; s2-only flush preserves stage-1 entries. Evidence: extended `tests/two_stage/run_two_stage.py` directed bench (translated `memS1` HPA beats, stage-2 TLB/PWC and stage-1 PWC reuse, PTE-fetch faults code 2/3/7/11 and data faults, alternate-HPA table remap+flush, s2-only and ASID flush, in-flight flush epoch, negative config matrix), `tests/test_two_stage_mmu_model.py` nested model tests, and `tests/run_two_stage_sim.py` full-RTL nested raw graphics differential (byte-exact baseline, stage-1 table-page remap+flush, code-12 CP graphics rejection). Default `TS_MMU_CTL=0` and bit0-only paths, all block ABIs and checked-in cycle contracts are unchanged.

* **G6.6p bounded 3D/volume anisotropy + shadow-compare anisotropy — landed.** The shared clean-room Q16.16 contract extends G6.6o to 3D volumes and depth-compare sampling across the RTL TMU, Python emulator, RefBackend, ICD, compiler and TMU bench. `TEX.GRAD` on a volume descriptor reads optional `rc` as the first of two F32 registers holding the raw W derivatives `(ddx_w, ddy_w)`; the TMU scales them by the descriptor depth. The UV covariance/eigenvector ellipse and minor-axis LOD are unchanged; the W footprint `max(|ddx_w*depth|,|ddy_w*depth|)` selects 1/2/4/8 W taps from its ratio to the in-plane minor length (capped by the sampler maximum), the implicit-LOD minor length is `min(uvMinor,wLen)` when `wLen!=0`, and a bounded total sub-sample budget caps `uvTaps*wTaps` to 4 for linear filtering (8 raw fetches per 3D sample, at most 32 raw taps) or 8 for nearest filtering; W taps use the centred `(2*s+1-N)*32768` Q16.16 offsets and all sub-samples average with round-to-nearest. Fixed-axis `TEX`/`TXL` volumes use `min(maxAnisotropy,budget)` UV taps with one W slice. Compare+anisotropy is enabled for depth formats on 2D, 2D-array, cube/cube-array (`TEX`, `TEX.GRAD`, `TEX.CUBE`) and volumes: each ellipse/W tap is a nearest or 2x2 compare/PCF lookup and the resulting 0/255 samples average with the same exact equal-tap weights, separate from colour filtering. ICD accepts `compareEnable`+`anisotropyEnable` and volume anisotropy (still rejects `maxAnisotropy` outside [1,8] and unsupported integer/BC/ASTC anisotropy), descriptors reject compare on non-depth, depth without compare, compare with TLD/TXL, anisotropy on integer/compressed/TLD, legacy `TEX.GRAD` cube compare without `rc`, and non-cube `TEX.CUBE` code 1; the compiler propagates smooth W gradients (zero when W has no derivable gradient) and lowers `sampler3D` implicit LOD to `TEX.GRAD` with the W-gradient `rc` pair. GLSL 450 has no `sampler3DShadow`, so there is no GLSL source surface for 3D shadow compare; the SPIR-V `OpImageSampleDref*` 3D lowering, raw AISA and TMU/RTL contracts implement and test it, and that GLSL spelling gap is the remaining surface limitation. Evidence: `tests/tmu` 21,731 cycles / 62 faults / 1,105 line reads / 7,127 texel fetches (cache unchanged 91 cycles/12 checks), raw `tests/run_tex_sim.py` differential 169 positive / 70 fault cases, 374,542 counted cycles, 0 mismatched words (new 3D/compare section 26,558 cycles), host `texture_volume_host` (three smooth-W anisotropy draws 256/256 pixels each), `texture_sampling` (D16 shadow-compare anisotropy 4096/4096 exact), `texture_cube_host` (cube implicit compare anisotropy), `texture_anisotropy_host` (compare+anisotropy accepted), `llvm_compiler` 2.17 s (`volume_aniso.frag` W gradients in `rc`), host-only CTest 55 rows (53 pass + 2 skip), Python 573 tests / 5 skipped, CTest JSON 135 rows / 78 skip, docs/06 §9.
* **G6.9g bounded render-pass secondary command buffers — landed.** `sw/vulkan` allocates secondary command buffers for the existing single-subpass render-pass path and validates `VkCommandBufferInheritanceInfo` (same-device render pass, subpass 0, matching framebuffer or null resolved at execution, no pNext/query inheritance). Secondary recording is bounded to graphics-state binds plus draws for the inherited render pass; the primary must use `VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS` and `vkCmdExecuteCommands` validates the whole list atomically before execution (same pass/subpass, active or null framebuffer, ended/executable secondary, draw-only contents). Executed draws reuse the identical RefBackend/RTL rasterizer/shader/ROP path with inline vs secondary byte-identical 1× colour/depth and 4× MSAA colour/depth/resolve output, and RefBackend-vs-RTL colour/resolve 0 byte differences with depth within one 24-bit step (`secondary_commands_host` 0.11 s, `secondary_commands_rtl` 711.16 s, 8 RTL draws, 10 dumps). Multi-subpass/input attachments, dynamic-rendering secondary execution, direct queue submission, nested execution, active query/conditional contexts and unsupported commands inside secondaries reject loudly with no partial mutation. Configured CTest rows 182 / 110 `SKIP_RETURN_CODE` properties.
* **G6.6r.2 bounded ASTC 3-partition/non-standard-footprint/HDR-profile and partial-copy breadth — landed.** `AstcDecode.scala`, `astc.py` and `astc_decode.h` add generic 1/2/3-partition configuration and endpoint offsets, eight non-standard 2D footprints (descriptor IDs 44..59; 60..63 and 4 partitions loud), descriptor flag bit31 HDR profile (modes 2/3/7/11/14/15 and HDR void-extent with exact integer LNS->FP16->saturating UNORM8 — explicitly not RGBA16F — on even ASTC descriptors only; HDR blocks without bit31 fault code 1), and ICD bounded block-aligned partial ASTC buffer/image copies with padded row/height and edge blocks (BC copies remained full-mip at G6.6r.2; G6.6r.5 below extends the same contract to BC1..BC5; misaligned/invalid copies and compressed 3D volumes reject loudly). No new MMIO/perf window; defaults unchanged.
* **G6.6r.5 bounded BC1..BC5 block-aligned partial copies — landed.** The bounded compressed-copy contract now covers BC1/BC4 8-byte and BC2/BC3/BC5 16-byte 4x4 blocks exactly like ASTC: buffer↔image and image↔image partial subrects require block-aligned offsets, extents that are a block multiple or end at the mip edge (padded edge blocks copy whole blocks), optional block-aligned `bufferRowLength`/`bufferImageHeight` ≥ extent with padded row/slice strides, 8/16-byte `bufferOffset` alignment, exact matching UNORM/sRGB/BC format/type/layerCount (no conversion/transcoding), and layer-major array slices; full-mip copies and the ASTC partial path are unchanged. Non-block-aligned/misaligned/out-of-range/overlapping copies, UNORM↔sRGB or cross-BC-format image copies, compressed layer mismatches and compressed 3D BC volumes reject loudly with no partial mutation at G6.6r.5 (Batch 14 X1 below supersedes the 3D BC rejection with bounded BC1..BC5 2D-slice volumes). No descriptor/flag/MMIO/perf word or default cycle contract changes; no BC atomics/transcoding or compressed 3D BC volumes are claimed at this slice. Evidence: `texture_bcpartial_host` (8-format positive/negative matrix with deterministic dump), `copy_commands2_host`/`copy_commands2_negative_host`, and `copy_commands2_rtl` 6,464-byte byte-exact dump including BC1..BC5 partial copies on RefBackend and SimBackend.
* **G6.6r bounded 3D Grad/Lod surface + all-14 ASTC LDR footprints — landed.** The SPIR-V front-end now lowers `OpImageSampleExplicitLod` Grad operands (`textureGrad`) to the existing `TEX.GRAD` intrinsics for 2D/array/cube/3D colour and compare forms (volume explicit W gradients go through the optional `rc` W-gradient pair; integer images reject Grad) and lowers nonzero/dynamic float explicit Lod (`textureLod`) to new `@aurora.texture_sample_lod[_array|_3d|_cube|_cube_array]` intrinsics executed as class-5 `TXL` (`ra+2` Lod, `ra+7` layer/W, `ra+6` cube z; constant +0 Lod keeps the historical `TEX` encoding). Dref explicit accepts Lod 0 or Grad; nonzero/dynamic Dref Lod is rejected loudly because compare+TXL is unsupported. 3D shadow compare is exercised on the ICD RefBackend and RTL SimBackend through a patched-SPIR-V fixture (`OpTypeImage` Dim=2D->3D with Depth=1 and the Dref operand redirected to the 0.5 constant) for implicit and explicit Lod 0; GLSL 450 still has no `sampler3DShadow` spelling. ASTC LDR breadth extends the shared exact integer contract (`AstcDecode.scala`, `astc.py`, `astc_decode.h`) and descriptor format word (16..43) to all 14 standard 2D footprints (4x4,5x4,5x5,6x5,6x6,8x5,8x6,8x8,10x5,10x6,10x8,10x10,12x10,12x12) in UNORM (even) and sRGB (odd) variants, with per-footprint block dimensions and separate `Dw`/`Dh` bilinear weight infill scales. Partial-footprint image edges use the padded `ceil(w/bw) x ceil(h/bh)` block grid: full-level compressed copies include padded edge blocks, sampling clamps only at image edges and indexes `(x%bw, y%bh)`, and non-full/non-aligned copies remain rejected. At G6.6r ASTC HDR formats (`*_SFLOAT_BLOCK`) and non-standard footprints are rejected loudly by the ICD (Batch 14 X1 below supersedes the SFLOAT token rejection with the bounded 2D nearest surface); HDR endpoint modes 2/3/7/11/14/15, HDR void-extent, 3/4 partitions and illegal encodings fault code 1 in the RTL/emulator/RefBackend decoder. Descriptor validation remains format 0..43 with 16-byte ASTC alignment and compressed volumes still rejected; default TMU/driver contracts are unchanged. Evidence: `tests/tmu` (all-14 footprint blocks and HDR negative matrix), bounded raw `tests/run_volsurf_sim.py` (3D TXL colour + ASTC 5x4/partial-footprint TEX/TLD differential), host `texture_volume_host` (textureGrad, nonzero textureLod with W repeat, and patched-SPIR-V 3D shadow compare implicit/Lod0 draws), `texture_astc_host` (all footprints, partial-edge nearest/linear, HDR model reject), `llvm_compiler` (volume Grad/Lod and patched 3D Dref lowering), `texture_volume_rtl`/`texture_astc_rtl` byte-exact RefBackend/RTL rows, Python 613 tests / 5 skipped, CTest JSON 162 rows / 96 skip, docs/06 §9.
* **Bounded non-cube compare TXL — landed.** Native compare-enabled `TXL` (explicit F32 Lod in `ra+2`, compare reference in `ra+3`, descriptor in separate `rb`) executes for non-cube 1D/2D/2D-array/3D R8/R16/D16/D32 descriptors across RefBackend, Python emulator and RTL TMU, preserving nearest/2x2 linear PCF, all eight compare ops, packed mip/trilinear selection, border depth and negative/NaN/inf Lod normalization; raw cube compare+TXL remains a loud code-1 reject and cube explicit-Lod compare keeps the synthesized `TEX.CUBE` path. The compiler lowers `OpImageSampleDrefExplicitLod` non-cube forms without Offset/MinLod to `@aurora.texture_sample_dref_lod[_array|_3d]` -> `TXL`, while cube and Offset/MinLod forms keep synthesized compare `TEX.CUBE`/`TEX.GRAD` (constant Lod 0 keeps legacy compare `TEX`); this supersedes the earlier G6.6r note that nonzero Dref Lod was uniformly rejected. Evidence in `docs/06` §121: host `llvm_compiler`/`textures`/`conformance`/`extensions`, Python `test_tld_lod`, standalone TMU bench (`cycles=78440`, 1,488 instructions, 816 TLD/68 TXL, 605 faults), fresh isolated default RTL build Verilator wall 658.726 s with ABI/contracts exact; full RTL graphics differential not rerun.
* **G6.6o bounded rotated elliptical anisotropy + implicit-LOD cube shadow compare — landed.** The TMU/emulator/RefBackend/ICD/TMU bench share one exact clean-room Q16.16 integer contract: signed derivative-scaled components form a 2x2 covariance, the major eigenvector rotates the filter taps, the minor footprint length selects implicit LOD, and squared-eigenvalue ratio tiers select 1/2/4/8 taps capped by the descriptor maximum (`maxSamplerAnisotropy` and `maxAnisotropy` 1..8; codes 0..3 = 1/2/4/8; linear at most 8 sub-samples x 4 bilinear fetches = 32 raw taps per mip). `TEX.GRAD` covers 2D/array/cube/cube-array with seamless cross-face taps; `TEX`/`TXL` retain the fixed U axis extended to odd-sixteenth offsets for 8 taps; non-anisotropic `TEX.GRAD` keeps its historical L-infinity LOD and single tap. At the G6.6o increment volume anisotropy, compare+anisotropy, integer/BC anisotropy, TLD anisotropy and non-cube `TEX.CUBE` were rejected loudly code 1; G6.6p above supersedes the volume and compare+anisotropy rejections. Implicit-LOD cube/cube-array shadow compare uses class-5 `TEX.CUBE` (opcode 9; x/y/z, gradients, layer/index, compare reference in `rc`) with the same seamless cube/cube-array tap mapping; legacy `TEX.GRAD` cube compare without `rc` stays rejected code 1. Evidence: `tests/tmu` 20,047 cycles/67 faults, raw `tests/run_tex_sim.py` differential including `tex_cube_shadow.s`, host/RTL `texture_anisotropy_*` and `texture_cube_*`, compiler `dref_grad_cube[_array]` lowering, docs/06 §9.

* **G6.5j opt-in bounded dual-lane 1× ROP profile — landed (default
  unchanged).** `AuroraConfig.ropWide` (`AURORA_ROP_WIDE=1`, separate
  `build/rtl-rop-wide*`/`build/obj_dir_rop_wide*` directories) and the
  `ROP_WIDE_CTL` profile selector add a deterministic two-fragment pair path
  for normal 1× single-target jobs. Pair-local depth/optional-stencil/colour
  64-byte line buffers read each unique line once and write each dirty line
  once with combined byte strobes; lane 1 consumes lane 0's updated buffer so
  same-pixel/same-sample blends, depth writes and packed/separate stencil ops
  preserve exact serial ordering. Out-of-range pairs and odd tails fall back to
  the serial path at the same index; clear, early-Z/Hi-Z, MSAA/resolve and
  MRT jobs stay on the exact serial path with a zero-write-mask colour-RMW
  skip. The disjoint `0x1ed8..0x1efc` host window exposes CFG/CTL and per-job
  pairs/fast-frags/fallback/hazard/collision/colour-skip evidence; mode 0 and
  default builds keep every checked-in ROP/graphics cycle and pixel contract.
  G6.5j.3 adds 1× non-Hi-Z early-Z pairing (`ROP_WIDE3_*`), G6.5j.4a adds
  bounded 4× MSAA early-Z/Hi-Z pair/quad grouping and G6.5j.4c adds bounded
  8× MSAA single-target normal pair/quad grouping (`ROP_WIDE4_*` CTL [1:0] /
  [3:2], unique
  depth/optional-stencil line reads, exact per-sample survivor compaction and
  strict serial fallback for clear/resolve/MRT/tails/unsupported modes).
  G6.5j.4b/batch-15 adds a separate opt-in bounded per-fragment atomic colour
  RMW slice (`AURORA_ROP_ATOM=1`, `ROP_ATOM_*` `0x2540..0x258c`): RGBA8_UINT/
  R32_UINT/R16_UINT/R32_SINT/R16_SINT ADD/MIN/MAX/AND/OR/XOR/EXCH/CAS and
  RGBA16F exact binary16 ADD/MIN/MAX plus raw EXCH/CAS over the existing
  64-byte record (word 6 source, word 4 compare; RGBA16F words 7/8 source,
  word5/word4 compare), 4-fragment line-buffered group forwarding and exact
  serial atomic fallback for tails/depth-stencil/out-of-range groups, strict
  existing serial fallback for unsupported job combinations and loud reserved
  mode/format/op/bit fault-3 rejects. The opt-in profile keeps the default ROP
  block at 134 ports and all default contracts unchanged; it is a hardware
  ROP-atomic primitive, not a claimed Vulkan fragment-shader attachment-atomic
  API. Evidence: `tests/test_rop_wide.py`, `tests/test_rop_model.py`,
  `tests/rop/run_wide.py`/`run_atom.py` (`rop_wide_bench_rtl`/
  `rop_atom_bench_rtl`), default host raw `tests/graphics/run_rop_wide.py`/
  `run_rop_atom.py`; see docs/06 §9 and docs/perf §3.19. G6.5j.4c/batch-15
  adds bounded 2/4-lane and oct-lane 8-fragment 4×/8× MSAA normal/MRT
  grouping (shared wide4/full counters, unique line loads, owner-line
  per-sample forwarding, union-strobe writes, strict serial fallback for
  clear/resolve/alpha/early-Z/Hi-Z/tails/out-of-range, reserved/conflict fault
  3), 8× MSAA early-Z/Hi-Z pair/quad grouping, and executes the extended
  blend/logic matrix in wide pair/quad/oct/4×-8× MRT paths.
  Full 8-fragment-lane 4×/8× early-Z/Hi-Z grouping, grouped stencil-shadow
  mutation and a guaranteed 8 px/cycle throughput claim remain open. Batch 13
  extends the same opt-in profiles with the disjoint `ROP_FULL_*` window
  (`0x2a00..0x2a3c`, 16 registers, default zero/inert): 8× MSAA MRT grouping,
  oct-lane 1× normal/early-Z/Hi-Z and selector-3 4×/8× MSAA normal/MRT
  grouping, extended blend/logic matrix, stencil-shadow early-Z/Hi-Z,
  arbitrary 2D partial clear/resolve + sample masks, zero-base skip and alias
  rejection; atomics add R16_UINT/R16_SINT/R32_SINT and RGBA16F binary16
  arithmetic/EXCH/CAS with loud fault-3 rejection for unsupported formats/
  MSAA/MRT/clear/resolve/alpha. Default ROP block ABI stays 134 ports.

* **G5.4 conservative robust access/null descriptors + image descriptor-array breadth — landed.** Core `robustBufferAccess` and `VK_EXT_robustness2::nullDescriptor` guard storage-buffer scalar/64/128-bit loads, stores and atomics with an all-or-nothing descriptor-range check using existing predicated `LDG`/`STG`/`ATOM` words and two published scratch pointers (zero-load/discard-store), so out-of-range/null reads return zero and writes/atomics are discarded (atomic results zero). Null storage/sampled image descriptors return zero/discard with `imageSize=(0,0)` and a valid 1x1 zero-page sampled descriptor matching sampled type/array/cube/volume shape; Batch 14 P3 additionally advertises and executes `robustBufferAccess2` (per-component 32-bit vector guards), `robustImageAccess2` and core Vulkan 1.3 `robustImageAccess` (always-guarded storage-image OOB clamp/predicate in compute and fragment stages). `VK_EXT_descriptor_indexing` breadth extends to fixed 2..32 sampled/storage image arrays with warp-uniform dynamic sampled TEX descriptor selection (non-uniform sampled indexing remains false), per-lane non-uniform storage-image selection, partial binding, variable descriptor count, update-after-bind and `dstArrayElement` updates, with a trailing null slot for out-of-range indices; runtime arrays, separate-sampler arrays, 1-element image arrays, dynamic descriptor offsets and unsupported descriptor classes reject loudly. No new ISA word, MMIO window or RTL module is added; one SIMTCore fix latches the uniform TEX/TXL/TLD descriptor address from the active lane when the instruction issues (avoiding an inactive-lane read when the block has fewer lanes than the descriptor register index), and default compiler output plus all checked-in cycle contracts remain unchanged. Evidence: `robust_descriptor_host`/`robust_descriptor_rtl` (CTest 223.24 s, byte-identical 464-word dump, exact uint words and normalized image bytes, update-after-bind/variable/null cases; eight 5,097-cycle robust dispatches and one 8,169-cycle image-array dispatch on RTL), `spirv_compiler`, `llm_extensions`, `llvm_compiler`, fresh-build default contracts (smoke 1,018/6,138/3,066, G3 297/`max_pending=2`, L1D/L1I/L2 410/306/1,064), configured CTest 189 rows / 115 skip properties with `AURORA_SIM`; details in docs/06 §9 and docs/05 §5.4.

## 5. Roadmap and execution order pointer

The live scenario→architecture execution order, active/review task queue,
backlog and next-batch plan are maintained only in
[`07-roadmap.md`](07-roadmap.md) §5–§6. This document is the architecture
reference (blocks, gaps, A0–A6 subsystem plan and implementation notes).

* **Bounded R8_UNORM/R8G8_UNORM 1× colour attachments — landed (`docs/06` §39).** The default 134-port ROP adds format codes 5/6 with byte-addressed clear/replace/write-mask and present-channel masks for R8 (1 byte/pixel) and R8G8 (2 bytes/pixel); host RefBackend, ICD validation/format queries, SimBackend memory mapping and MRT/large-point paths share the bounded 1× contract while preserving R8_UNORM's separate shadow-sampled/transfer role. Blend/logic/MSAA/resolve/mips/arrays/cubes and mixed attachment+sampled/storage/input usage reject loudly; default ABI/smoke/G3/cache contracts remain exact.
* **RTL attachment formats, RGBA32F and inheritedQueries wave — landed (default ABI/cycles unchanged).** The ROP `depthFormat` field widens to 3 bits with serial 1× `D16_UNORM` (u16/pixel), `X8_D24_UNORM_PACK32` (low-24 depth, preserved top byte) and `S8_UINT` (stencil-only u8/pixel at `stencilBase`), with loud fault-3 aspect/MSAA/resolve/wide/atomic rejection and fault-1 D16 alignment rejection; the 128-bit RGBA32F colour target (`colorFormat=4`, 1× replace/write-mask, raw IEEE-754 words 12..15/fast clear/masks) and `colorCount=0` zero-colour depth/stencil-only jobs plus late-Z `gl_FragDepth` fragment-record depth packing land on the same RTL ROP path. `inheritedQueries` is advertised with secondary query/timestamp/reset/copy inheritance and direct compute dispatch in non-rendering secondaries, spanning queries where the spec permits; query inheritance reuses the existing CP/RTL query engines without a new hardware command or MMIO window. Measured evidence, exact probes and honest gaps are in `docs/06-verification.md` §36-§37; default ABI remains `L2 275 / GpuMcu 240 / CP 439 / ROP 134 / CU 238` and smoke/G3/L1 contracts remain exact.
* **Default RTL logicOp/generic/dual-source blend — landed (`docs/06` §38).** Without adding ports, the 134-port default ROP widens per-target blend wires to 64 bits and adds the disjoint `ROP_BLEND_*` window (`0x2900..0x291c`) for constant colour/alpha, per-target Vulkan factors/ops, all 16 logic ops and dual-source `SRC1_*` source words (fragment words 12/13); SimBackend tokens 82..88 carry it on the default simulator. RGBA8/RGB10A2/sRGB/RGBA16 and MRT per-target state run in the serial default path, malformed/unsupported combinations fault 3 loudly, and the default smoke/G3/cache/ABI contracts stay exact (fresh build `docs/06` §38).
* **Batch-15 G6.6q.4 residual closure — 4-TMU/shared-L0 scale-out, combined shared hierarchy top build and arbitration evidence (opt-in; default unchanged).** Extends the Batch-13 S3.4/S3.5 profile set: `physicalTmus=4` now composes with `sharedL1t`/`sharedL0t`/`sharedHier` (four tagged physical-TMU ports per CU, `numCU*physicalTmus <= 16`), with the combined `AURORA_PHYS_TMU=4 AURORA_SHARED_HIER=1` profile built and full-RTL differentially tested against the same emulator outputs while also exercising the shared L0I instruction hierarchy in the same top. The read-only disjoint `TMU_ARB_*` window (`0x2a40..0x2a7f`, docs/perf.md §3.18d) exposes per-TMU grants/waits plus aggregate grant/contention/starvation/max-wait-age evidence for both private-cache and shared-port physical profiles (default/non-physical builds read zero; host-reg disjointness and writes-ignored tests added). 16-requester `SharedTextureCache16`/`SharedL0TextureCache16`/`SharedL0InstructionCache16` wrappers are Scala-defined in `TmuGen` for the bounded maximum-port scale-out contract (source/model checked; separate 16-port elaboration/Verilator compile not rerun). Unsupported combinations (`textureMmu`, `sharedL0iHier`, >16 shared ports, physicalTmus not 1/4, tmuSlices != 4) reject loudly in config/build; wide 2-CU physical/shared top builds, 16-port Verilator compiles and production timing/area claims remain explicit honest gaps in docs/06. Evidence, default-contract proof and per-slice owned files are recorded in `docs/06-verification.md` (Batch-15 residual rows); no working-tree merge/push of master or docs/07/board edit is made by the slice.
* **Batch-13 rptmux render-pass + ASTC HDR/volume + TMU/cache scale-out (S3.1–S3.5) — landed (opt-in scale-out profiles; default unchanged).** **S3.1** adds bounded core dynamic `VIEWPORT`/`SCISSOR` state (`vkCmdSetViewport`/`vkCmdSetScissor`; all other dynamic state stays rejected), partial render areas clipped for draws (CLEAR/resolve with a partial render area loud-rejected), inherited render-area/viewport/scissor state in secondary command buffers, and 1..8 subpasses, with exact RefBackend/RTL dumps in `test_inherited_state_and_render_area` (`dynamic_rendering_secondary_host`/`_rtl`, 20 dumps) and updated >8-subpass negative tests. **S3.2** adds 1..16 non-overlapping partial 2D colour resolve rectangles (exact per-format host averages and real RTL ROP resolve to a scratch destination with exact rectangle copyback), deterministic attacker/multi-rectangle tests in `copy_commands2_host`/`_negative_host`/`_rtl` (7,744-byte dump), and loud framebuffer/dynamic-rendering attachment and resolve image aliasing rejection at creation/begin with negative tests. **S3.3** adds additive internal ASTC HDR RGBA16F descriptor IDs `64..77` (14 standard 2D footprints) and `78..91` (2D-slice volumes) across the Python emulator, RefBackend, Scala/Chisel TMU and RTL ASTC decoder with exact integer-LNS→binary16 conversion/readback, nearest-only 2D/volume `TEX`/`TLD` restrictions, and loud rejection of reserved IDs, out-of-subset BC6H/BC7 IDs `92..95` and true 3D ASTC blocks; shared Python/C++ differential, model and raw RTL/emulator `run_volsurf_sim.py` cases cover the contract. **S3.4** adds `TmuPhysicalUnit` (`AURORA_PHYS_TMU=4`): four independent `TextureUnit` samplers with private caches drive four requester slots through a deterministic round-robin single-outstanding memory arbiter, reusing the existing `TMU_SLICE_*` per-slot counters (`slot i == physical TMU i`) with optional `physTmuStats` arbiter evidence; standalone bench passes 267 checks/816 cycles, Python cycle model 4 tests, and the opt-in full-RTL `run_tex_slices_sim.py` differential uses the same emulator outputs. **S3.5** adds `AuroraConfig.sharedHier`/`AURORA_SHARED_HIER=1` for the combined shared L0T/L1T + L0I hierarchy (separate-profile cross-combination rejection preserved when false) and 8-requester `SharedTextureCache8`/`SharedL0TextureCache8`/`SharedL0InstructionCache8` wrappers; standalone 8-port Verilator benches pass 11 checks each for L1T/L0T/L0I with merge/backpressure/invalidation/fill-poisoning/random exact-counter coverage, and Python 8/16-requester models cover capacity, FIFO order, coherence and fetch ordering. No new MMIO window is allocated (free `0x2a40..0x2a7f` untouched); default profile/ABI/contracts (smoke 1,018/6,138/3,066, G3 297/`max_pending=2`, L1D 410/L1I 306/L2 1,064) stay exact. See docs/06 §9 for per-slice owned files, exact contracts, default-contract proof and honest gaps.

## Batch 15 residual graphics pipeline state breadth and geometry decision closure

Status: **bounded residual closure on merged post-batch-14 master
(`bb11b05`); no new RTL/Scala/ISA/MMIO/block-ABI change.**  The bounded
IPC/ROB and TMU/cache residuals remain in their own Batch-15 slices; this
slice closes the remaining fixed-function pipeline state breadth using the
existing per-draw `Cmd::graphics` snapshot consumed by RefBackend and RTL
SimBackend, plus the explicit hardware geometry/tessellation decision.

| Slice | Functional contract / owned modules | Positive + negative evidence | Honest gaps |
|---|---|---|---|
| **S1 dynamic stencil** | `sw/vulkan/src/icd/icd.cpp`: accept `STENCIL_TEST_ENABLE`, `STENCIL_OP`, `STENCIL_COMPARE_MASK`, `STENCIL_WRITE_MASK`, `STENCIL_REFERENCE`; face mask bounded to `FRONT_AND_BACK` (one shared front/back ROP state), enum/mask/ref validated; snapshot applied to host + RTL ROP/early-Z paths. | `test_dynamic_state` (RefBackend and RTL SimBackend): REPLACE/writeMask/reference sequence changes cleared stencil 0x05→0xA5, EQUAL/ref/mask second draw overwrites color, compare-fail gating leaves clear, missing/duplicate/invalid setters rejected loudly. | No split front/back stencil ops; masks/reference use the existing 8-bit stencil state; no stencil on depth-only D24/D32 formats. |
| **S2 dynamic depth bounds/bias** | `icd.cpp`: accept `DEPTH_BOUNDS_TEST_ENABLE`, `DEPTH_BOUNDS`, `DEPTH_BIAS_ENABLE`, `DEPTH_BIAS`; bounds finite with `0 <= min <= max <= 1`; bias bounded constant-only (finite int32 raw factor, slope/clamp must be 0); draw-time depth-attachment validation for bounds. | `test_dynamic_state`: bounds pass/reject pixels on D32; constant negative bias flips LESS comparison on D24S8 and disable restores reject; invalid bounds/bias ignored; missing values/missing enable/missing depth attachment reject loudly. | No depth-bias slope or clamp, no dynamic depth clamp, no depth bounds on depth-only D24 (D24S8/D32/D32S8 surface only as existing subset). |
| **S3 dynamic topology/restart** | `icd.cpp`: accept `PRIMITIVE_TOPOLOGY` (ten list/strip/fan/point/line/adjacency topologies; patch list rejected loudly as geometry/tessellation boundary) and `PRIMITIVE_RESTART_ENABLE` (strip-only at draw; runtime non-triangle cull/MSAA checks). | `test_dynamic_state`: dynamic POINT_LIST exact three pixel centers; indexed TRIANGLE_STRIP with 0xFFFF restart draws the full quad twice; restart-on-list and patch-list rejected leaving clear; missing restart setter rejected. | No arbitrary sample-shape/geometry/tessellation topology; MSAA point/line and wide-line MSAA remain open as documented in G6.1/G6.11. |
| **S4 dynamic vertex stride + count forms** | `icd.cpp`: accept `VERTEX_INPUT_BINDING_STRIDE` through `vkCmdBindVertexBuffers2` (`pStrides` only, `pSizes` loudly rejected, stride 1..2048 and attribute-range checked) and `VIEWPORT_WITH_COUNT`/`SCISSOR_WITH_COUNT` through `vkCmdSetViewportWithCount`/`vkCmdSetScissorWithCount` (exactly one slot). | `test_dynamic_state`: static stride 32 overridden to packed 24 with null static viewport/scissor arrays renders full green quad; missing stride, too-small stride, zero stride, pSizes, missing viewport-count and invalid count/array/extent setters rejected loudly without state corruption. | No `vkCmdSetVertexInputEXT` general dynamic attribute layout, no multiple viewports/scissors, no robust `pSizes` vertex fetch. |
| **S5 geometry/tessellation decision closure** | `docs/geometry-staging.md` §8, `docs/05-vulkan.md`, `docs/13-real-gpu-roadmap.md`, `icd.cpp` patch-topology loud boundary: keep `geometryShader`/`tessellationShader` false, no GS/TS RTL/ISA/MMIO/module, plain adjacency accepted without stage, compute-staging retained. | `geometry_staging_host` PASS (0.17 s) on merged tree; `test_dynamic_state` geometry boundary marker PASS; Batch-14 X3 fresh default-RTL measurement retained (11,241 dispatch / 65,231 staged vs 53,990 direct, 0 byte differences). | Hardware GS/TS remains explicitly deferred (one 32×32/32-triangle microbenchmark; no representative-scene sweep); Batch-15 did not rerun `geometry_staging_rtl` (no RTL change). |
