# Aurora GPU — Project Roadmap

Status: **single live project roadmap** (last updated 2026-12-21, batch 11
verified; batch 12 active). This is the only document that carries the current
whole-project phase status, board state, active/review queue, backlog and
next-batch plan. Detailed measured evidence stays in
[`06-verification.md`](06-verification.md) §9; verification levels and evidence
rules stay in [`14-verification-plan.md`](14-verification-plan.md); product
scope and the v1 gap matrix stay in
[`21-graphics-gpu-plan.md`](21-graphics-gpu-plan.md); the architecture
reference stays in [`22-modern-gpu-architecture.md`](22-modern-gpu-architecture.md);
technique decisions and the historical G0–G8 work-package archive stay in
[`13-real-gpu-roadmap.md`](13-real-gpu-roadmap.md).

**Maintenance rule:** incremental additions are welcome, but they stay
centralized here (current snapshot/status sections, scenario map, board/queue
and a concise batch history when useful) plus measured evidence rows in
[`06-verification.md`](06-verification.md). Do not scatter duplicate live
roadmap/status snapshots across other documents.

## 1. Current project snapshot

- **Target:** clean-room, vendor-neutral, SoC-integrated UMA **graphics GPU
  with general Vulkan 1.3 compute** (headless first; OpenGL/Vulkan graphics,
  shader/compute breadth, real memory hierarchy and firmware/OS integration).
- **Verified pushed baseline:** combined batch 11 merged/verified on code state
  `68925ab` (8 slices: G6.5j.4b per-fragment atomic colour RMW, G6.6q.4b
  MMU-translated texture addresses, G6.6r.5 BC1–BC5 block-aligned partial
  copies, G4.4.4b MCU aperture/IOMMU shared-MMU unification, G5.xb bounded RTL
  narrow-address BDA path, G7.5b firmware live-update/power-fail atomicity,
  G8.3a bounded SoC V2 integration matrix, A3.4a multi-scheduler warp shell).
  Prior baseline: batch 10 at `2e9c270` (code state `8ad6487`); batch 9 at
  `5fc8694`; batch 8 at `6b2cd79`.
- **Board:** Backlog 9 / Ready 18 / In progress 8 / Review 5 / Done 102
  (batch 12 active with 8 in progress + 5 ready for merge review; batch 13–15
  coarse tasks pre-created Ready; batch-11 tasks archived Done).
- **Verification snapshot:** Python **941 tests / 5 skipped** (non-legacy
  release-gate denominator 912 PASS); configured Vulkan CTest **219 rows / 134
  `SKIP_RETURN_CODE` properties**; clean host CTest `-E 'sim|rtl'` **79 rows
  (74 passed + 5 skipped)**; default build ABI `L2 275 / GpuMcu 240 / CP 439 /
  ROP 134 / CU 238`.
- **Checked-in default contracts:** smoke vecadd **1,018** / saxpy **6,138** /
  shared_reduce **3,066** cycles; G3 `g3_dual_mem` **297 grid cycles /
  `max_pending=2`**; L1D **410** / L1I **306** / L2 **1,064** cycles.
- **External blockers:** real dEQP-VK CTS requires operator-pinned
  `DEQP_VK_BIN` (harness reports SKIP until supplied); FPGA/trial and full
  timing/coherency flows remain later-stage work.

## 2. Product scope and definition of done

### 2.1 In scope

- Vulkan 1.3 graphics pipeline on the RTL path: primitive assembly/clip/cull,
  top-left rasterization, early-Z/Hi-Z, stencil/depth, ROP blend/MRT/MSAA,
  resolve, render passes/composition, rich TMU/texture/compression breadth.
- General Vulkan compute (non-accelerator): storage buffer/image arrays and
  atomics, descriptors/robustness, shared memory/barriers, scalar 64-bit and
  bounded 128-bit vector memory, subgroup operations, compiler lowering and
  real RTL execution.
- Real GPU infrastructure: command processor/queue engines, firmware
  scheduler/services, contexts/VMID/ASID, GPU MMU/TLB/PWC, IOMMU and
  invalidation, protected doorbells/MSI, asynchronous DMA and overlap,
  preemption/checkpoint, UMA SoC integration.
- Reproducible verification: exact model/emulator/RefBackend/RTL
  differentials, standalone benches, targeted/full suites, calibration timing
  models, release gate and tracked conformance evidence.

### 2.2 Out of scope (non-legacy statement)

- No vendor code, tables, blobs, names or incompatible register layouts;
  Apache-2.0 clean-room implementation only.
- No graph/accelerator matrix-core or AI feature development; historical
  accelerator assets remain unmaintained regression history only.
- No discrete PCIe/VRAM, Windows display driver, ray tracing or mesh-shader
  product commitment in the current target (SoC/UMA is the integration path).
- Unsupported feature combinations must reject/fault loudly, never silently
  fall back or rely on host-only claims.

### 2.3 Definition of done — "a real graphics GPU"

A release-ready milestone requires all of the following together:

1. Real graphics work executes through CP/DrawEngine/rasterizer/ROP/TMU and the
   Vulkan ICD on RTL, not only host reference paths, with byte-exact
   RefBackend/RTL evidence on the supported matrix.
2. General compute and graphics share correct memory, cache, MMU/IOMMU and
   synchronization semantics with default contracts preserved.
3. Front-end/context/firmware/queue/interrupt/VM isolation is hardware-validated
   with bounded fault and recovery behavior.
4. The whole-project roadmap has no unacknowledged gaps: every remaining item
   is implemented with evidence, explicitly deferred in product scope, or
   external-blocked with a named dependency.
5. A clean-tree release gate reproduces builds/tests/manifests; conformance is
   tracked honestly once a pinned CTS binary is available.

## 3. Architecture pillars and current status

| Pillar | Verified foundation | Batch 12 active | Remaining roadmap / backlog |
|---|---|---|---|
| Front-end, queues, overlap, firmware | CP rings/contexts, A1c engine classes/WAIT_OTHER, firmware scheduler/kernel ring, A2c–A2h queue/completion/doorbell/MSI, A5b/A5c COPY/FILL, A5d async DMA, A5d.2 braided graphics/compute overlap, G7.5b firmware live-update/power-fail atomicity | G7.5c memory-object/VM ioctl ABI + shim extension (`drvmem`) | Kernel/DRM transport, hardware NVM/live-flash/root-of-trust, full multi-queue/protected MSI ecosystem; hardware completion-ring breadth |
| Shader cluster / CU / RF | Banked RF/operand collector, A3.2 opt-in scalar/uniform ALU + 16-record export bus, A3.4a multi-scheduler warp shell, scalar 64-bit, bounded 128-bit global memory, wave32 subgroup, divergence/scoreboard/scheduler benches | A3.4b 64+ GPR/thread physical RF + wave64 opt-in (`rfwave`); G5.xd bounded RTL scoped memory ordering/visibility (`mmorder`) | Full 4-scheduler SM/per-CU SIMD datapaths, full scalar/uniform scheduler split, physical RF timing/area characterization |
| Memory/cache/controller | L1D/L1I v2 32 KiB 2-way + MSHR/sectors, L2 1/2/4/8/16 slices, banked/pipelined/QoS, ECC scrub, compression, MEMCTL controller, opt-in 128 B L2/compressed backing/policy sideband | G4.2g.4 opt-in 128 B L1D line over two 64 B L2 beats (`l1line128`) | Coherent I/O fabric, full multi-outstanding DRAM protocol, in-instruction policy breadth, write-back L1D option |
| MMU / IOMMU / virtualization | Per-CU Sv39, CP-VM, shared GPU MMU/TLB/PWC, device IOMMU, graphics two-stage `TS_MMU_*`, bounded DTLB invalidation `DTLB_*`, G4.4.4b MCU aperture/IOMMU shared-MMU unification, G6.6q.4b MMU-translated texture addresses | G4.4.4c bounded ATS/PRI page-request and invalidation queue (`atspr`) | Scanout translation, hardware A/D, 48-bit VA/four-level containers, nested two-stage across every engine, PCIe-class page-request transport |
| Graphics fixed-function / ROP / render pass | PA/clip/cull, top-left/quads, interpolated varyings, early-Z/Hi-Z, 4×/8× MSAA, depth/stencil resolves, dynamic rendering, G6.9g secondary buffers, G6.5j opt-in pair/quad 1× ROP, G6.5j.4b per-fragment atomic colour RMW | G6.5j.4c wide ROP 8× MSAA/MRT pairing continuation (`rop8`); G6.9g.4 subpass dependency/attachment breadth (`rpdep`) | Full 4–8 px/cycle throughput/non-integer atomics, geometry/tessellation decision only after measurement |
| Textures / TMU / compression | RGBA8/BC1–BC5, all-14 standard ASTC LDR, G6.6r.2 1..3 partitions/8 non-standard footprints/HDR-profile-to-UNORM8/partial copies, G6.6r.5 BC1–BC5 block-aligned partial copies, arrays/cube/3D, anisotropy/shadow compare, shared cross-CU L1T, four-slice requester contexts | G6.6q.4c private-L1I + shared-L0I coherence hierarchy (`l0ihier`); G6.6r.6 ASTC HDR RGBA16F float surface breadth (`astchdr`) | Physical 4 TMUs/SM, compressed-volume/remaining HDR breadth, 3D ASTC block footprints |
| Vulkan compiler / ICD / general compute | LLVM SPIR-V→AISA pipeline, graphics+compute ICD, dynamic rendering/query/sync2/timeline, copy_commands2, G6.9g, G5.4 robust access/null descriptors + fixed image arrays, scalar64, subgroup, storage images, G5.xb bounded RTL narrow-address BDA path | G5.xc R32_SINT/RGBA16F storage-image format breadth (`storfmt`); G5.xd scoped memory ordering (`mmorder`); G6.9g.4 subpass dependencies (`rpdep`) | Broader storage-image/atomic/compiler/shader breadth, generic BDA pointer graphs, full weak/TSO ordering model |
| Timing / verification / release | Offline analytical v3/v4 + structural event hierarchy v5, timing coherence model, host/configured CTest/Python, standalone benches, release gate, tracked CTS harness, G8.3a bounded SoC V2 integration matrix | G8.3b bounded SoC fault-injection/recovery matrix (`socfault`); G8.6b release manifest clean-tree/reproducible bundle (`relclean`); G8.4.2b full event-queue/coherence timing model (`timingv6`) | Full gem5 integration, external-blocked dEQP-VK CTS subset, SoC board/24h matrix, FPGA trial |

## 4. Whole-project phase plan

These phases are the single project-level plan; subsystem detail is in the
architecture reference, not a second roadmap.

| Phase | Goal | Current state | Exit criteria / next gate |
|---|---|---|---|
| **P0 Scope & documentation freeze** | Freeze graphics+general-compute product scope, clean-room rules, de-legacy product docs | Done | Product scope stable; no vendor or accelerator product claims |
| **P1 Foundation: memory, MMU, SM, CPU/SoC** | Real cache hierarchy, controller, MMU/IOMMU, banked RF, dispatch, SoC/UMA | Landed through batch 11; batch 12 active A3.4b/G4.2g.4/G5.xd/G4.4.4c | Nested translation breadth, 128 B L1D lines, ATS/PRI, coherent fabric/scanout backlog |
| **P2 Fixed-function graphics v2** | RTL PA/raster/early-Z/Hi-Z/ROP/MSAA/render-pass/TMU/compression breadth | Landed through batch 11; batch 12 active G6.5j.4c/G6.9g.4/G6.6q.4c/G6.6r.6 | Wide early-Z/throughput/atomics, subpass dependencies, ASTC HDR/3D, geometry decision |
| **P3 Front-end, contexts, firmware, driver** | Real queues/engines/firmware services/interrupts/DMA/preemption/OS ABI | Landed A1/A2/A5 layers through batch 11; batch 12 active G7.5c | Memory-object/VM ioctl ABI, kernel/DRM transport, NVM/update and root-of-trust boundaries |
| **P4 Vulkan 1.3 graphics+compute conformance** | Feature-complete supported subset, validation/negative matrices, descriptor/shader breadth, tracked CTS | Broad bounded subset through batch 11; batch 12 active G5.xc/G5.xd/G6.9g.4; no CTS result | Close bounded gaps, verify every advertised feature on the real RTL/ICD path, run pinned CTS subset |
| **P5 Verification, timing, release** | Reproducible release gate, structural timing/cycle model, SoC/FPGA flow, honest conformance | v3/v4/v5 offline models + coherence model, release manifest gate; batch 11 SoC matrix landed; batch 12 active G8.3b/G8.6b/G8.4.2b | Full event/coherence timing integration, clean-tree release bundle, SoC/FPGA evidence where available |

## 5. Scenario-driven workstreams and current queue

| Scenario | Representative workloads | Batch 12 active | Verified foundation | Backlog / next split |
|---|---|---|---|---|
| Real-time 3D rendering | Engine frames, materials, shadows, MSAA, UI compositing | G6.5j.4c wide ROP 8× MSAA/MRT pairing (`rop8`); G6.9g.4 subpass dependencies (`rpdep`) | G6.9g secondary buffers, G6.5j pair/quad 1× ROP + wide 4× MSAA, G6.5j.4b atomic colour RMW, A3.2 scalar/export, MSAA/early-Z/Hi-Z/varying/resolve breadth | Full 4–8 px/cycle throughput/non-integer atomics; geometry/state breadth |
| Textures, materials, shadowed scenes | Mip/trilinear/anisotropy, cube/array/3D shadows, compressed assets, alpha-to-coverage | G6.6q.4c private-L1I+shared-L0I coherence (`l0ihier`); G6.6r.6 ASTC HDR RGBA16F (`astchdr`) | G6.6r.2/r.5 ASTC/BC partial copies, G6.6q.4b MMU-translated texels, all-14 LDR, shared L1T/L0I, four-slice requesters, volume/cube/anisotropy/shadow compare | Physical 4 TMUs/SM; remaining HDR/compressed-volume/3D ASTC breadth |
| General Vulkan compute | Post-processing, blur/tonemap, particle/physics, storage-image/atomic workloads | G5.xc R32_SINT/RGBA16F storage images (`storfmt`); G5.xd scoped memory ordering (`mmorder`); A3.4b RF/wave64 (`rfwave`) | G5.4 robust access/null + fixed image arrays, G5.xb RTL BDA, scalar64/`shaderInt64`, 128-bit vectors, subgroup, storage images, A5d.2 overlap | Broader storage-image/atomic/compiler breadth, weak/TSO ordering, A3.4 scale-out |
| Asset streaming & memory-bound | Uploads/mip copies, staging, cache/DRAM-bound kernels | G4.2g.4 128 B L1D line (`l1line128`); G4.4.4c ATS/PRI queue (`atspr`) | G4.2g.2 128 B L2/backing/sideband, MEMCTL, ECC/policy, G4.4.4b MCU shared-MMU, A5d DMA, two-stage/DTLB | Coherent fabric/scanout/hardware A/D/48-bit VA; full DRAM protocol |
| Multi-process, virtualization, OS | Multiple contexts/apps, isolation, doorbells/interrupts, preemption | G7.5c memory-object/VM ioctl ABI (`drvmem`) | A2h doorbell/MSI, DTLB invalidation, CP/GPU VM, shared MMU/PWC, G7.5b firmware update/power-fail atomicity, A5d.2 overlap | Kernel/DRM transport, hardware NVM/root-of-trust, full protected MSI-X/fabric ecosystem |
| Architecture prediction & release | Regression prediction, calibration, conformance/release evidence | G8.3b SoC fault-injection/recovery (`socfault`); G8.6b release clean-tree/bundle (`relclean`); G8.4.2b timing event-queue (`timingv6`) | Offline v3/v4/v5 models, timing coherence, G8.3a SoC V2 matrix, release gate, tracked CTS harness SKIP, host/configured suites | Full gem5 integration, pinned CTS subset (external), SoC board/24h/FPGA |

## 6. Board state, active batch and next batch

### 6.1 Board columns

| Column | Count | Meaning |
|---|---|---|
| Backlog | 9 | Umbrella/follow-up/external-blocked work; split before launch |
| Ready | 18 | Coarse batch 13/14/15 tasks pre-created (5 slices each) awaiting launch |
| In progress | 8 | Active batch-12 worktrees |
| Review | 5 | Batch-12 branches committed/clean and awaiting integration |
| Done | 102 | Merged, combined-verified, documented and pushed |

### 6.2 Batch 9 completed queue

| Task | Branch / worktree | Status | MMIO reservation |
|---|---|---|---|
| G5.4.2 descriptor-indexing/robustness breadth | `feature/g542desc` / `g542desc` | Done (verified/pushed) | none |
| G4.4.3 nested two-stage stage-1 PTE GPA walks | `feature/nestedmmu` / `nestedmmu` | Done (verified/pushed) | none |
| G6.6q.3 shared read-only L0 texture cache | `feature/tmult0` / `tmult0` | Done (verified/pushed) | `0x2600..0x265f` |
| G6.5j.3 wide ROP early-Z/Hi-Z continuation | `feature/ropez2` / `ropez2` | Done (verified/pushed) | `0x2660..0x26bf` |
| G8.4.2 structural cache/event timing v5 | `feature/timingv5` / `timingv5` | Done (verified/pushed) | none |
| A2h.2 multi-vector message-interrupt table | `feature/msix2` / `msix2` | Done (verified/pushed) | `0x26c0..0x271f` (if needed) |
| G6.9g.2 multi-subpass and input attachments | `feature/rpsub2` / `rpsub2` | Done (verified/pushed) | `0x2720..0x277f` (if needed) |
| G7.4 firmware service split breadth | `feature/fwsvc` / `fwsvc` | Done (verified/pushed) | `0x2780..0x27df` |
| A5d.3 two-queue async DMA breadth | `feature/dmaq2` / `dmaq2` | Done (verified/pushed) | `0x27e0..0x283f` |
| G6.6r.3 ASTC 4-partition/float-surface breadth | `feature/astc3` / `astc3` | Done (verified/pushed) | none |
| G4.2g.3 cache-policy hint emission breadth | `feature/policyhints` / `policyhints` | Done (verified/pushed) | `0x28a0..0x28c3` |

### 6.2b Batch 10 completed queue

| Task | Branch / worktree | Status | MMIO reservation |
|---|---|---|---|
| G6.5j.4a wide ROP MSAA/Hi-Z pairing continuation | `feature/ropwide4` / `ropwide4` | Done (verified/pushed) | `0x2720..0x277f` |
| G6.9g.3 dynamic-rendering secondary command buffers | `feature/g693` / `g693` | Done (verified/pushed) | none |
| G6.6q.4a shared read-only L0 instruction cache | `feature/l0i` / `l0i` | Done (verified/pushed) | `0x2840..0x289f` |
| G6.6r.4 compressed 3D ASTC volume sampling | `feature/astcvol` / `astcvol` | Done (verified/pushed) | none |
| G5.xa R32 storage-image load/store + image atomics | `feature/storimg` / `storimg` | Done (verified/pushed) | none |
| G7.5a kernel/driver ioctl ABI + submission shim | `feature/drvabi` / `drvabi` | Done (verified/pushed) | none |
| G4.4.4a cross-engine coherent I/O invalidation/fence broadcast | `feature/cohio` / `cohio` | Done (verified/pushed) | `0x25a0..0x25ff` |
| G8.4.2a timing coherence/write-back + event-queue model | `feature/timingcoh` / `timingcoh` | Done (verified/pushed) | none |
| G8.6a clean-tree release bundle and manifest hardening | `feature/relgate` / `relgate` | Done (verified/pushed) | none |

### 6.2c Batch 11 completed queue

| Task | Branch / worktree | Status | MMIO reservation |
|---|---|---|---|
| G6.5j.4b per-fragment atomic colour RMW | `feature/ropatom` / `ropatom` | Done (verified/pushed) | `0x2540..0x258c` (`ROP_ATOM_*`) |
| G6.6q.4b MMU-translated texture addresses | `feature/texmmu` / `texmmu` | Done (verified/pushed) | `0x268c..0x26bc` (`TEX_MMU_*`) |
| G6.6r.5 BC1–BC5 block-aligned partial copies | `feature/bcpartial` / `bcpartial` | Done (verified/pushed) | none |
| G4.4.4b MCU aperture IOMMU shared-MMU unification | `feature/mcuio` / `mcuio` | Done (verified/pushed) | `0x18e8` (`SH_MMU_FAULT_MCU`, existing SH_MMU window) |
| G5.xb bounded RTL narrow-address BDA path | `feature/rtlbda` / `rtlbda` | Done (verified/pushed) | none |
| G7.5b firmware live-update/power-fail atomicity | `feature/fwpwr` / `fwpwr` | Done (verified/pushed) | none |
| G8.3a bounded SoC V2 integration matrix | `feature/socv2` / `socv2` | Done (verified/pushed) | none |
| A3.4a opt-in multi-scheduler warp shell | `feature/msched` / `msched` | Done (verified/pushed) | none |

### 6.2d Batch 12 active queue

| Task | Branch / worktree | Status | MMIO reservation |
|---|---|---|---|
| G6.5j.4c wide ROP 8× MSAA/MRT pairing continuation | `feature/rop8` / `rop8` | In progress | none preferred (free `0x2590..0x259f` if needed) |
| G6.9g.4 bounded subpass dependency/attachment breadth | `feature/rpdep` / `rpdep` | In progress | none |
| G6.6q.4c private-L1I + shared-L0I coherence hierarchy | `feature/l0ihier` / `l0ihier` | In progress | none |
| G6.6r.6 bounded ASTC HDR RGBA16F float surface | `feature/astchdr` / `astchdr` | Review (commit `706cef5`) | none |
| G4.4.4c bounded ATS/PRI page-request and invalidation queue | `feature/atspr` / `atspr` | In progress | none preferred (free `0x28c4..0x28ff` if needed) |
| G5.xc R32_SINT/RGBA16F storage-image format breadth | `feature/storfmt` / `storfmt` | In progress | none |
| G7.5c memory-object/VM ioctl ABI + shim extension | `feature/drvmem` / `drvmem` | Review (commit `01ec987`) | none |
| G8.3b bounded SoC fault-injection and recovery matrix | `feature/socfault` / `socfault` | Review (commit `a2613af`) | none |
| A3.4b 64+ GPR/thread physical RF and wave64 opt-in | `feature/rfwave` / `rfwave` | In progress | none preferred (free `0x2900..0x293f` if needed) |
| G4.2g.4 opt-in 128 B L1D line over two 64 B L2 beats | `feature/l1line128` / `l1line128` | In progress | none preferred (free `0x2940..0x297f` if needed) |
| G5.xd bounded RTL scoped memory ordering/visibility | `feature/mmorder` / `mmorder` | In progress | none preferred (free `0x2980..0x29bf` if needed) |
| G8.6b release manifest clean-tree and reproducible bundle | `feature/relclean` / `relclean` | Review (commit `1ee78a0`) | none |
| G8.4.2b full event-queue/coherence timing model integration | `feature/timingv6` / `timingv6` | Review (commit `341e84d`) | none |

### 6.2e Batch 13 coarse Ready queue (pre-created, 8 tasks × ~5 slices)

| Task | Branch / worktree | Status | MMIO reservation |
|---|---|---|---|
| A3.4c scale-out completion (64+ GPR RF, wave64, 4-scheduler SIMD) | `feature/rfscale` / `rfscale` | Ready | none preferred (0x29c0..0x29ff if needed) |
| G6 full-width ROP/MSAA/MRT/atomics and resolve breadth | `feature/ropfull` / `ropfull` | Ready | reuse ROP windows (0x2a00..0x2a3f if needed) |
| G6 render-pass + texture/TMU scale-out completion | `feature/rptmux` / `rptmux` | Ready | reuse L0T/L0I/MEMHINT (0x2a40..0x2a7f if needed) |
| G4.4.4d 48-bit VA, scanout, hardware A/D, nested two-stage and full ATS/PRI | `feature/vaiommu` / `vaiommu` | Ready | reuse MMU windows (0x2a80..0x2abf if needed) |
| G4 memory/coherence/DRAM fabric completion | `feature/memfabric` / `memfabric` | Ready | reuse L2X/MEMCTL/COH_IO (0x2ac0..0x2aff if needed) |
| G5 compute/compiler/memory-model completion | `feature/compiler5` / `compiler5` | Ready | none preferred (0x2b00..0x2b3f if needed) |
| G7 driver/firmware/front-end completion | `feature/drvcomplete` / `drvcomplete` | Ready | reuse driver/firmware windows (0x2b40..0x2b7f if needed) |
| G8 SoC/verification/timing/release completion | `feature/socrel` / `socrel` | Ready | none preferred (0x2b80..0x2bbf if needed) |

### 6.2f Batch 14 coarse Ready queue (pre-created, 7 tasks × ~5 slices)

| Task | Branch / worktree | Status | MMIO reservation |
|---|---|---|---|
| G6 texture/format/filter breadth and geometry/tessellation decision | `feature/texbreadth` / `texbreadth` | Ready | reuse texture/TMU (0x2bc0..0x2bff if needed) |
| G6.9g render-pass, robustness and validation matrix closure | `feature/rprobst` / `rprobst` | Ready | reuse render windows (0x2c00..0x2c3f if needed) |
| G4 memory/MMU/ATS hardening and DRAM/coherence race closure | `feature/memclose` / `memclose` | Ready | reuse MMU/L2 windows (0x2c40..0x2c7f if needed) |
| G7 driver/firmware/VM closure and OS protection matrix | `feature/drvclose` / `drvclose` | Ready | reuse driver/firmware windows (0x2c80..0x2cbf if needed) |
| G5 compiler/conformance/shader breadth closure | `feature/compclose` / `compclose` | Ready | none preferred (0x2cc0..0x2cff if needed) |
| G8 timing/gem5/SoC breadth and calibration closure | `feature/timing7` / `timing7` | Ready | none preferred (0x2d00..0x2d3f if needed) |
| G8 cross-subsystem integration and validation closure | `feature/xval` / `xval` | Ready | none preferred (0x2d40..0x2d7f if needed) |

### 6.2g Batch 15 contingency coarse Ready queue (pre-created, 3 tasks × ~5 slices)

| Task | Branch / worktree | Status | MMIO reservation |
|---|---|---|---|
| Release-candidate verification and full-subsystem regression | `feature/rcverify` / `rcverify` | Ready (contingency) | none |
| Release-candidate hardening and bugfix burst | `feature/rcfix` / `rcfix` | Ready (contingency) | none |
| External blockers, CTS/FPGA and deferred closure | `feature/extclose` / `extclose` | Ready (contingency) | none |

### 6.3 Backlog (9 items)

| Backlog item | Type / current mapping | Promotion trigger |
|---|---|---|
| A3.4 4-scheduler SM, 64+ GPR/thread RF and multi-scheduler shell | Scale-out follow-up; batch 12 `rfwave` In progress → batch 13 `feature/rfscale` (5 slices) | Close after `rfscale` merged/verified or residual timing/area gaps deferred |
| G6.2/G6 graphics-v2 umbrella | Umbrella; batch 12 `astchdr` Review, `rop8`/`l0ihier`/`rpdep` In progress → batch 13 `feature/ropfull`, `feature/rptmux`; batch 14 `feature/texbreadth`, `feature/rprobst` | Close when coarse graphics tasks are verified and geometry/tessellation/remaining breadth are resolved or explicitly deferred |
| G7.5 kernel/driver ABI, live NVM/update and remaining firmware services | Follow-up; batch 12 `drvmem` Review → batch 13 `feature/drvcomplete`; batch 14 `feature/drvclose` | Close after driver/firmware/NVM coarse tasks merged/verified |
| G5 general-compute breadth without accelerator cores | Umbrella; batch 12 `storfmt`/`mmorder` In progress → batch 13 `feature/compiler5`; batch 14 `feature/compclose` | Close after compute/compiler/memory-model coarse tasks verified |
| G8.3–G8.7 SoC V2 matrix, FPGA trial, CTS subset and release gate | Release umbrella; batch 12 `socfault`/`relclean`/`timingv6` Review → batch 13 `feature/socrel`; batch 14 `feature/timing7`, `feature/xval`; batch 15 `feature/rcverify`/`rcfix`/`extclose` | Close after coarse verification/release wave; CTS requires pinned `DEQP_VK_BIN` |
| G6.6q.4 production 4 TMUs/SM and shared L0 instruction cache | Follow-up; batch 12 `l0ihier` In progress → batch 13 `feature/rptmux` S3.3–S3.5 | Close after physical multi-TMU and shared-cache scale-out evidence |
| G4.3/G4.4.4 coherent I/O fabric, ATS/PRI across engines and scanout translation | Follow-up; batch 12 `atspr` In progress / `l1line128` Review → batch 13 `feature/vaiommu`, `feature/memfabric`; batch 14 `feature/memclose` | Close after VA/IOMMU/fabric/DRAM coarse tasks verified |
| G6.5j.4 full 4–8 px/cycle ROP throughput and per-fragment atomics | Follow-up; batch 12 `rop8` In progress → batch 13 `feature/ropfull`; batch 14 `feature/rprobst` | Close after full-width ROP/MSAA/MRT/atomic breadth verified or explicitly deferred |
| G6.8/G8 tracked dEQP-VK CTS subset on RTL | External-blocked; batch 13 `feature/socrel` S8.5 / batch 15 `feature/extclose` E1 | Operator supplies pinned `DEQP_VK_BIN`; no completion claim without actual CTS results |

### 6.4 Batch 13–15 coarse execution plan

The coarse tasks for batch 13 (8), batch 14 (7) and contingency batch 15 (3)
are pre-created in Ready (tables §6.2e–§6.2g). Every task description enumerates
its five concrete slices with explicit functional requirements, owned
files/modules, positive/negative tests, unsupported-combination rejection and
acceptance evidence. Batch agents do not start until their sessions are
launched; batch 14/15 tasks stay queued while earlier coarse waves run.

Target: finish the current plan in **2–4 coarse batches after batch 12**
(baseline batch 13 + batch 14 + batch 15 closure; batch 16 reserved only if
full hardware geometry/tessellation, CTS fixes or FPGA/board evidence expand
beyond the baseline). Default contracts and clean-room/evidence rules remain
unchanged; `DEQP_VK_BIN` and FPGA hardware remain named external triggers.

## 7. Verification, build and delivery discipline

- **Evidence:** every feature is verified through exact model/emulator/
  RefBackend/RTL differentials plus negative/loud-rejection matrices; detailed
  runtime tables live in [`06-verification.md`](06-verification.md) §9 and
  [`perf.md`](perf.md). A SKIP is not a pass.
- **Default contracts:** the fast default profile (1 CU × 2 warps, serial ROP,
  legacy RF/physical pass-through unless opted in) must keep smoke
  `1,018 / 6,138 / 3,066`, G3 `297 / max_pending=2`, L1D `410` / L1I `306` /
  L2 `1,064`; every new feature is opt-in or loudly rejected when unsupported.
- **Build safety:** all heavy elaboration/Verilator builds use
  `JOBS=2 scripts/build_sim.sh` under the shared lock
  `/tmp/opencode/aurora-build.lock`; never run raw concurrent high-job builds.
- **Branch/board workflow:** from batch 13 each branch/worktree is a coarse
  task bundling about five concrete slices, each slice having an explicit
  functional contract, owned files, tests and acceptance; agents commit with
  the required trailer, never merge/push master and leave branches clean. The
  integrator merges sequentially, resolves MMIO/document conflicts, runs one
  combined rebuild + targeted regression, updates `06-verification.md` and this
  roadmap, pushes master and archives Done tasks.
- **MMIO ownership:** all host windows remain disjoint; active/reserved ranges
  are assigned before launch and checked by `tests/test_host_regs.py`.
- **Clean-room/legal:** Apache-2.0-only files; no vendor names, code, tables,
  blobs or incompatible layouts; unsupported combinations fail loudly, no
  host-only claims.
- **gem5 gate:** new ISA/architecture changes must pass the native gem5
  architecture gate before RTL (`docs/10-gem5.md`); the gate remains mandatory.

## 8. Document map and maintenance boundaries

| Document | Role | Update rule |
|---|---|---|
| [`07-roadmap.md`](07-roadmap.md) (this file) | Single live whole-project roadmap, board state, active/backlog/batch queue | Replace current sections coherently per batch; no parallel roadmap copies |
| [`06-verification.md`](06-verification.md) | Measured verification evidence, per-feature rows and exact counts | Append per-feature evidence rows; update summary counts |
| [`14-verification-plan.md`](14-verification-plan.md) | V0–V5 verification levels, evidence rules, current-stage outline | Update for verification-process changes |
| [`21-graphics-gpu-plan.md`](21-graphics-gpu-plan.md) | Product scope, target architecture, workstreams, v1 gap matrix, conflict rules | Update for product-scope/gap-matrix changes only; no live status |
| [`22-modern-gpu-architecture.md`](22-modern-gpu-architecture.md) | Architecture decomposition, block mapping, A0–A6 architecture reference and implementation notes | Update for architectural/subsystem detail; no board/roadmap snapshot |
| [`13-real-gpu-roadmap.md`](13-real-gpu-roadmap.md) | Technique decisions D1–D14 and historical G0–G8 work-package/evidence archive | Historical reference only; do not update live status |
| `01`–`05`, `09`–`12`, `17`–`20`, subsystem docs (`cp-abi.md`, `perf.md`, `mmu-integration.md`, etc.) | Specifications, ABIs, implementation detail, measurements | Update when the corresponding subsystem/interface changes |

## 9. Centralized batch history (concise)

Batch-level increments are recorded here only; detailed measured evidence stays
in [`06-verification.md`](06-verification.md).

| Batch | Status | Increment summary |
|---|---|---|
| Batch 12 | In progress | Active: G6.5j.4c (`rop8`), G6.6q.4c (`l0ihier`), G6.6r.6 (`astchdr`), G4.4.4c (`atspr`), G5.xc (`storfmt`), G7.5c (`drvmem`), G8.3b (`socfault`), G6.9g.4 (`rpdep`), A3.4b (`rfwave`), G4.2g.4 (`l1line128`), G5.xd (`mmorder`), G8.6b (`relclean`), G8.4.2b (`timingv6`) |
| Batch 11 | Done, merged/verified/pushed (code state `68925ab`) | G6.5j.4b per-fragment atomic colour RMW, G6.6q.4b MMU-translated texture addresses, G6.6r.5 BC1–BC5 block-aligned partial copies, G4.4.4b MCU aperture/IOMMU shared-MMU unification, G5.xb bounded RTL narrow-address BDA path, G7.5b firmware live-update/power-fail atomicity, G8.3a bounded SoC V2 integration matrix, A3.4a multi-scheduler warp shell; fresh default build + Python 941 + configured CTest 219/134 + targeted host/RTL/bench/standalone/fwpwr PASS (docs/06 §9) |
| Batch 10 | Done, merged/verified/pushed (`2e9c270`, code state `8ad6487`) | G6.5j.4a wide ROP MSAA/Hi-Z pairing, G6.9g.3 dynamic-rendering secondary command buffers, G6.6q.4a shared L0 instruction cache, G6.6r.4 compressed 3D ASTC volumes, G5.xa R32_UINT storage images + atomics, G7.5a kernel/driver ioctl ABI + shim, G4.4.4a cross-engine coherent I/O invalidation/fence broadcast, G8.4.2a timing coherence/write-back model, G8.6a release bundle/manifest hardening; unified default build + 7 targeted RTL rows + host/Python/CTest/benches PASS (docs/06 §9) |
| Batch 9 | Done, merged/verified/pushed (`5fc8694`, code state `c3146e0`) | G8.4.2 timing v5, A2h.2 multi-vector interrupt table, G6.9g.2 multi-subpass/input attachments, A5d.3 two-queue async DMA, G6.5j.3 wide early-Z pairing, G7.4 firmware service split, G4.2g.3 cache-policy hint emission, G5.4.2 runtime descriptor arrays + dynamic offsets, G6.6r.3 four-partition ASTC decode, G4.4.3 nested stage-1 PTE GPA walks, G6.6q.3 shared read-only L0 texture cache; unified default build + 14 targeted RTL rows + host/Python/CTest/benches PASS (docs/06 §9) |
| Batch 8 | Done, merged/verified/pushed at `6b2cd79` | A2h protected doorbell/MSI, A3.2 scalar/uniform ALU+export bus, A5d.2 braided graphics/compute overlap, G4.2g.2 128 B L2/compressed backing/policy sideband, G6.6r.2 ASTC breadth |

## Legacy, out of product scope

The bring-up accelerator path (legacy matrix instructions, legacy AI kernels,
legacy cooperative-matrix validation) is retained as unmaintained regression
history only. It does not gate this roadmap, is not advertised, and is not
extended. See the historical archive in
[`13-real-gpu-roadmap.md`](13-real-gpu-roadmap.md) for the preserved material.
