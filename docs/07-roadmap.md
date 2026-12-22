# Aurora GPU — Project Roadmap

Status: **single live project roadmap** (last updated 2026-12-23, batch 12
verified; batch 13 active). This is the only document that carries the current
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
- **Verified pushed baseline:** combined batch 12 merged/verified on code state
  `0fd8481` (13 slices: G6.5j.4c wide 8× MSAA normal-fragment grouping,
  G6.6q.4c private-L1I+shared-L0I hierarchy, G6.6r.6 ASTC HDR RGBA16F surface,
  G4.4.4c ATS/PRI queue, G4.2g.4 opt-in 128 B L1D line, G5.xc R32_SINT/RGBA16F
  storage images, G5.xd scoped weak-memory ordering slice, G7.5c BO/VM ioctl
  ABI v2, G8.3b SoC fault matrix, G8.6b release clean-tree/bundle hardening,
  G8.4.2b v6 timing model, G6.9g.4 subpass dependency breadth, A3.4b
  64-GPR/wave64 RF). Prior baseline: batch 11 at `b5740c7` (code state
  `68925ab`); batch 10 at `2e9c270` (code state `8ad6487`); batch 9 at
  `5fc8694`; batch 8 at `6b2cd79`.
- **Board:** Backlog 9 / Ready 10 / In progress 8 / Review 0 / Done 115
  (batch 13 coarse wave active with 8 tasks; batch 12 tasks archived Done;
  batch 14/15 coarse tasks queued Ready).
- **Verification snapshot:** Python **1047 tests / 5 skipped** (non-legacy
  release-gate denominator 1018 PASS); configured Vulkan CTest **227 rows / 139
  `SKIP_RETURN_CODE` properties**; targeted host rows **18/18 PASS** plus
  `rfwave_config` PASS (full 83-row host sweep not rerun under shared-lock
  contention); default build ABI `L2 275 / GpuMcu 240 / CP 439 / ROP 134 / CU
  238`.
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

| Pillar | Verified foundation | Batch 13 active | Remaining roadmap / backlog |
|---|---|---|---|
| Front-end, queues, overlap, firmware | CP rings/contexts, engines/WAIT_OTHER, firmware scheduler/kernel ring, A2c–A2h queue/completion/doorbell/MSI, A5b/A5c COPY/FILL, A5d async DMA/overlap, G7.5b firmware update/power-fail atomicity, G7.5c BO/VM ioctl ABI v2 | G7 coarse `feature/drvcomplete` | Kernel/DRM transport, hardware NVM/root-of-trust, protected multi-queue MSI-X |
| Shader cluster / CU / RF | Banked RF/operand collector, A3.2 scalar/uniform ALU+export, A3.4a multi-scheduler shell, A3.4b opt-in 64-GPR RF + wave64, scalar64, 128-bit global memory, wave32 subgroup, scheduler benches | A3.4c coarse `feature/rfscale`; G5.xd extension in `feature/compiler5` | Full 4-scheduler per-CU SIMD datapaths, physical RF timing/area |
| Memory/cache/controller | L1D/L1I v2 MSHR/sectors, L2 1/2/4/8/16 slices, banked/pipelined/QoS, ECC/scrub/compression, MEMCTL, 128 B L2/backing/policy sideband, G4.2g.4 opt-in 128 B L1D line | G4 coarse `feature/memfabric` | Multi-outstanding DRAM protocol, coherent I/O fabric, write-back L1D, general compression |
| MMU / IOMMU / virtualization | Per-CU Sv39, CP-VM, shared GPU MMU/TLB/PWC, device IOMMU, two-stage `TS_MMU_*`, DTLB invalidation, G4.4.4b MCU shared-MMU, G6.6q.4b texture MMU, G4.4.4c ATS/PRI queue | G4.4.4d in `feature/vaiommu`; memory hardening in `feature/memclose` (batch 14) | 48-bit VA/four-level, scanout translation, hardware A/D, nested all-engine, PCIe-class transport |
| Graphics fixed-function / ROP / render pass | PA/clip/cull, top-left/quads, variings, early-Z/Hi-Z, 4×/8× MSAA, depth/stencil resolve, dynamic rendering, G6.9g secondary/subpasses, G6.9g.4 dependency chains, G6.5j 1×/4×/8× wide ROP profiles, G6.5j.4b atomic RMW | G6 `feature/ropfull`; render-pass breadth in `feature/rprobst` (batch 14) | Full 4–8 px/cycle throughput, non-integer atomics, blend/format matrix, geometry decision |
| Textures / TMU / compression | RGBA8/BC1–BC5, ASTC LDR breadth, partial copies, arrays/cube/3D, anisotropy/shadow compare, shared L1T/L0T/L0I, four-slice requesters, G6.6q.4c private-L1I+shared-L0I hierarchy, G6.6r.6 ASTC HDR RGBA16F | G6 `feature/rptmux`; breadth in `feature/texbreadth` (batch 14) | Physical 4 TMUs/SM, BC6–BC7/3D ASTC, remaining HDR/compressed volumes |
| Vulkan compiler / ICD / general compute | LLVM SPIR-V→AISA, graphics+compute ICD, dynamic rendering/queries/sync2/timeline/copy2, robust access/null descriptors, scalar64, subgroup, R32/RGBA16F storage images, bounded RTL BDA, weak-memory slice | G5 coarse `feature/compiler5`; closure in `feature/compclose` (batch 14) | Full weak/TSO model, generic BDA graphs, robustness2, broader shader/format/state matrix |
| Timing / verification / release | Offline v3/v4/v5/v6 models, timing coherence, fresh default build + Python/CTest/standalone/SoC V2/fault matrix, release-gate counts 1018, deterministic bundle | G8 coarse `feature/socrel`; full matrix in `feature/timing7`/`feature/xval` (batch 14) | Full gem5 integration, external CTS binary, FPGA/board, release closure |

## 4. Whole-project phase plan

These phases are the single project-level plan; subsystem detail is in the
architecture reference, not a second roadmap.

| Phase | Goal | Current state | Exit criteria / next gate |
|---|---|---|---|
| **P0 Scope & documentation freeze** | Freeze graphics+general-compute product scope, clean-room rules | Done | Product scope stable |
| **P1 Foundation: memory, MMU, SM, CPU/SoC** | Cache hierarchy, controller, MMU/IOMMU, RF, dispatch, SoC | Landed through batch 12; batch 13 active A3.4c/G4/MMU pieces | Close coarse scale-out/VA/fabric slices; defer/record residual gaps |
| **P2 Fixed-function graphics v2** | PA/raster/early-Z/Hi-Z/ROP/MSAA/render-pass/TMU/compression | Landed through batch 12; batch 13 active G6 ROP/render-texture tasks | Close full-width ROP and 4-TMU/TMU-cache scale-out; batch 14 breadth/geometry decision |
| **P3 Front-end, contexts, firmware, driver** | Queues/engines/firmware/interrupts/DMA/preemption/OS ABI | Landed through batch 12; batch 13 active G7 `drvcomplete` | Close driver/firmware/NVM coarse task; batch 14 isolation/closure |
| **P4 Vulkan 1.3 graphics+compute conformance** | Supported subset, validation/negative matrices, descriptor/shader breadth, CTS | Broad bounded subset through batch 12; batch 13 active G5 `compiler5` | Close coarse compute/compiler slice; CTS only when pinned binary supplied |
| **P5 Verification, timing, release** | Reproducible release gate, timing model, SoC/FPGA, conformance | v3–v6 models, SoC fault matrix, CTest/Python gates landed; batch 13 active G8 `socrel` | Close coarse verification/release task; batch 14 matrix/integration; batch 15 closure |

## 5. Scenario-driven workstreams and current queue

| Scenario | Representative workloads | Batch 13 active | Verified foundation | Backlog / next split |
|---|---|---|---|---|
| Real-time 3D rendering | Engine frames, materials, shadows, MSAA, UI | `ropfull`, `rptmux` | G6.9g secondary/subpasses/dependencies, wide 4×/8× ROP, atomic RMW, resolve breadth | `rprobst`/`texbreadth` (batch 14), geometry decision, full throughput |
| Textures, materials, shadows | Mip/trilinear/anisotropy, cube/array/3D, compressed assets | `rptmux` | ASTC HDR RGBA16F/LDR, BC partial copies, shared L1T/L0T/L0I, texture MMU | Physical 4-TMU/SM, 3D ASTC/BC breadth, cache stress |
| General Vulkan compute | Post-processing, tonemap, particles, storage-image/atomic | `compiler5` | G5.xc storage images, G5.xd weak ordering, G5.xb BDA, scalar64/128-bit/subgroup | Full memory model/BDA graphs/robustness (compclose batch 14) |
| Asset streaming & memory-bound | Uploads/mip copies, staging, cache/DRAM-bound kernels | `vaiommu`, `memfabric` | 128 B L2/L1D, MEMCTL/QoS, ECC/compression, ATS/PRI, nested MMU | Coherent fabric/full DRAM/scanout/A-D/48-bit VA |
| Multi-process, virtualization, OS | Contexts/apps, isolation, doorbells/interrupts, preemption | `drvcomplete` | BO/VM ioctl ABI v2, protected doorbell/MSI, shared MMU/PWC, firmware update atomicity | Kernel/DRM/NVM, per-process protection, MSI-X |
| Architecture prediction & release | Prediction, calibration, conformance/release | `socrel` | v3–v6 timing, SoC V2/fault matrices, deterministic release manifest | `timing7`/`xval`/`rcverify`/`extclose`, external CTS/FPGA |

## 6. Board state, active batch and next batch

### 6.1 Board columns

| Column | Count | Meaning |
|---|---|---|
| Backlog | 9 | Umbrella/follow-up/external-blocked work; split before launch |
| Ready | 10 | Coarse batch 14/15 tasks queued (5 slices each) |
| In progress | 8 | Active batch-13 coarse worktrees |
| Review | 0 | No batch-13 branch completed yet |
| Done | 115 | Merged, combined-verified, documented and pushed |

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

### 6.2d Batch 12 completed queue

| Task | Branch / worktree | Status | MMIO reservation |
|---|---|---|---|
| G6.5j.4c wide ROP 8× MSAA/MRT pairing continuation | `feature/rop8` / `rop8` | Done (verified/pushed) | none preferred (free `0x2590..0x259f` if needed) |
| G6.9g.4 bounded subpass dependency/attachment breadth | `feature/rpdep` / `rpdep` | Done (verified/pushed) | none |
| G6.6q.4c private-L1I + shared-L0I coherence hierarchy | `feature/l0ihier` / `l0ihier` | Done (verified/pushed) | none |
| G6.6r.6 bounded ASTC HDR RGBA16F float surface | `feature/astchdr` / `astchdr` | Done (verified/pushed) | none |
| G4.4.4c bounded ATS/PRI page-request and invalidation queue | `feature/atspr` / `atspr` | Done (verified/pushed) | none preferred (free `0x28c4..0x28ff` if needed) |
| G5.xc R32_SINT/RGBA16F storage-image format breadth | `feature/storfmt` / `storfmt` | Done (verified/pushed) | none |
| G7.5c memory-object/VM ioctl ABI + shim extension | `feature/drvmem` / `drvmem` | Done (verified/pushed) | none |
| G8.3b bounded SoC fault-injection and recovery matrix | `feature/socfault` / `socfault` | Done (verified/pushed) | none |
| A3.4b 64+ GPR/thread physical RF and wave64 opt-in | `feature/rfwave` / `rfwave` | Done (verified/pushed) | none preferred (free `0x2900..0x293f` if needed) |
| G4.2g.4 opt-in 128 B L1D line over two 64 B L2 beats | `feature/l1line128` / `l1line128` | Done (verified/pushed) | none preferred (free `0x2940..0x297f` if needed) |
| G5.xd bounded RTL scoped memory ordering/visibility | `feature/mmorder` / `mmorder` | Done (verified/pushed) | none preferred (free `0x2980..0x29bf` if needed) |
| G8.6b release manifest clean-tree and reproducible bundle | `feature/relclean` / `relclean` | Done (verified/pushed) | none |
| G8.4.2b full event-queue/coherence timing model integration | `feature/timingv6` / `timingv6` | Done (verified/pushed) | none |

### 6.2e Batch 13 coarse active queue (automation-started, 8 tasks × ~5 slices)

| Task | Branch / worktree | Status | MMIO reservation |
|---|---|---|---|
| A3.4c scale-out completion (64+ GPR RF, wave64, 4-scheduler SIMD) | `feature/rfscale` / `rfscale` | In progress | none preferred (0x29c0..0x29ff if needed) |
| G6 full-width ROP/MSAA/MRT/atomics and resolve breadth | `feature/ropfull` / `ropfull` | In progress | reuse ROP windows (0x2a00..0x2a3f if needed) |
| G6 render-pass + texture/TMU scale-out completion | `feature/rptmux` / `rptmux` | In progress | reuse L0T/L0I/MEMHINT (0x2a40..0x2a7f if needed) |
| G4.4.4d 48-bit VA, scanout, hardware A/D, nested two-stage and full ATS/PRI | `feature/vaiommu` / `vaiommu` | In progress | reuse MMU windows (0x2a80..0x2abf if needed) |
| G4 memory/coherence/DRAM fabric completion | `feature/memfabric` / `memfabric` | In progress | reuse L2X/MEMCTL/COH_IO (0x2ac0..0x2aff if needed) |
| G5 compute/compiler/memory-model completion | `feature/compiler5` / `compiler5` | In progress | none preferred (0x2b00..0x2b3f if needed) |
| G7 driver/firmware/front-end completion | `feature/drvcomplete` / `drvcomplete` | In progress | reuse driver/firmware windows (0x2b40..0x2b7f if needed) |
| G8 SoC/verification/timing/release completion | `feature/socrel` / `socrel` | In progress | none preferred (0x2b80..0x2bbf if needed) |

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
| A3.4 4-scheduler SM, 64+ GPR/thread RF and multi-scheduler shell | Batch 12 `rfwave` Done → batch 13 active `feature/rfscale` | Close after `rfscale` verified or residual timing/area gaps deferred |
| G6.2/G6 graphics-v2 umbrella | Batch 12 `astchdr`/`rop8`/`l0ihier`/`rpdep` Done → batch 13 active `feature/ropfull`, `feature/rptmux`; batch 14 `feature/texbreadth`, `feature/rprobst` | Close after coarse tasks verified and geometry/residual breadth resolved or deferred |
| G7.5 kernel/driver ABI, live NVM/update and remaining firmware services | Batch 12 `drvmem` Done → batch 13 active `feature/drvcomplete`; batch 14 `feature/drvclose` | Close after driver/firmware/NVM coarse tasks verified |
| G5 general-compute breadth without accelerator cores | Batch 12 `storfmt`/`mmorder` Done → batch 13 active `feature/compiler5`; batch 14 `feature/compclose` | Close after compute/compiler/memory-model coarse tasks verified |
| G8.3–G8.7 SoC V2 matrix, FPGA trial, CTS subset and release gate | Batch 12 `socfault`/`relclean`/`timingv6` Done → batch 13 active `feature/socrel`; batch 14 `feature/timing7`, `feature/xval`; batch 15 `feature/rcverify`/`rcfix`/`extclose` | Close after coarse verification/release wave; CTS requires pinned `DEQP_VK_BIN` |
| G6.6q.4 production 4 TMUs/SM and shared L0 instruction cache | Batch 12 `l0ihier` Done → batch 13 active `feature/rptmux` S3.3–S3.5 | Close after multi-TMU/shared-cache scale-out evidence |
| G4.3/G4.4.4 coherent I/O fabric, ATS/PRI across engines and scanout translation | Batch 12 `atspr`/`l1line128` Done → batch 13 active `feature/vaiommu`, `feature/memfabric`; batch 14 `feature/memclose` | Close after VA/IOMMU/fabric/DRAM coarse tasks verified |
| G6.5j.4 full 4–8 px/cycle ROP throughput and per-fragment atomics | Batch 12 `rop8` Done → batch 13 active `feature/ropfull`; batch 14 `feature/rprobst` | Close after full-width ROP/MSAA/MRT/atomic breadth verified or deferred |
| G6.8/G8 tracked dEQP-VK CTS subset on RTL | External-blocked; batch 13 active `feature/socrel` S8.5 / batch 15 `feature/extclose` E1 | Operator supplies pinned `DEQP_VK_BIN`; no completion claim without results |

### 6.4 Batch 13–15 coarse execution plan

Batch 13 is active with eight coarse tasks (table §6.2e), each bundling five
explicitly-contracted slices; batch 14 (7 tasks) and contingency batch 15 (3
tasks) remain queued Ready (tables §6.2f–§6.2g). The automation
`auto-open-next-batch` starts batch 14 when every batch-13 task is Review/Done
and batch 15 when every batch-14 task is Review/Done.

Target: finish the current plan in **2–4 coarse batches after batch 12**
(baseline batch 13 + batch 14 + batch 15 closure, with batch 16 only if full
hardware geometry/tessellation, CTS fixes or FPGA/board evidence expand).
Default contracts and clean-room/evidence rules remain unchanged; `DEQP_VK_BIN`
and FPGA hardware remain named external triggers.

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
| Batch 13 | In progress | Coarse active: A3.4c (`rfscale`), G6 ROP full-width (`ropfull`), G6 render-pass+texture/TMU (`rptmux`), G4.4.4d (`vaiommu`), G4 memory/coherence/DRAM (`memfabric`), G5 compute/compiler/memory-model (`compiler5`), G7 driver/firmware/front-end (`drvcomplete`), G8 SoC/verification/release (`socrel`); batch 14/15 queued Ready |
| Batch 12 | Done, merged/verified/pushed (code state `0fd8481`) | G6.5j.4c wide 8× MSAA normal-fragment grouping, G6.6q.4c private-L1I+shared-L0I hierarchy, G6.6r.6 ASTC HDR RGBA16F surface, G4.4.4c ATS/PRI queue, G4.2g.4 128 B L1D line, G5.xc R32_SINT/RGBA16F storage images, G5.xd weak-memory slice, G7.5c BO/VM ioctl ABI v2, G8.3b SoC fault matrix, G8.6b release manifest clean-tree/bundle, G8.4.2b v6 timing model, G6.9g.4 subpass dependency breadth, A3.4b 64-GPR/wave64 RF; fresh default build + Python 1047 + configured CTest 227/139 + targeted host 18/18 + targeted RTL 13 PASS/3 opt-in SKIPs + contracts PASS (docs/06 §9) |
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
