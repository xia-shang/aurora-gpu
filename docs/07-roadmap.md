# Aurora GPU — Project Roadmap

Status: **single live project roadmap** (last updated 2026-12-23, batch 13
verified; batch 14 active). This is the only document that carries the current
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
- **Verified pushed baseline:** combined batch 13 merged/verified on code state
  `d6b45e5` (8 coarse tasks: A3.4c scale-out completion, G6 full-width
  ROP/MSAA/MRT/atomics and resolve breadth, G6 render-pass + texture/TMU
  scale-out, G4.4.4d 48-bit VA/scanout/A-D/nested/ATS-PRI, G4 memory/coherence/
  DRAM fabric completion, G5 compute/compiler/memory-model closure, G7 driver/
  firmware/front-end completion, G8 SoC/verification/timing/release completion).
  Prior baseline: batch 12 at `3292fbc` (code state `0fd8481`); batch 11 at
  `b5740c7` (code state `68925ab`); batch 10 at `2e9c270` (code state
  `8ad6487`); batch 9 at `5fc8694`; batch 8 at `6b2cd79`.
- **Board:** Backlog 9 / Ready 3 / In progress 7 / Review 0 / Done 123
  (batch 13 eight tasks archived Done; batch 14 seven coarse tasks active;
  batch 15 three contingency tasks queued Ready).
- **Verification snapshot:** Python **1134 tests / 5 skipped** (non-legacy
  release-gate denominator **1105** PASS 38.17 s); configured Vulkan CTest **249
  rows / 151 `SKIP_RETURN_CODE` properties**; host subset **86/92 rows executed
  before the bounded shared-lock cutoff: 81 PASS + 5 documented SKIP** (six
  long unit benches remained queued behind the shared build lock; branch-level
  evidence retained; `msaa_breadth_host` expectation aligned and PASS); targeted
  RTL **9 PASS + 1 documented opt-in SKIP in 1,746.01 s** (incl.
  `storage_images_rtl`/`storage_images_r32_rtl`, `copy_commands2_rtl`, `g72_iso_rtl`,
  `g73_nvm_rtl`, `cq_sg_rtl`, `preempt_gfx_rtl`, `vaiommu_rtl`,
  `memfabric_probe_rtl`); fresh default build ABI `L2 275 / GpuMcu 240 / CP 439
  / ROP 134 / CU 238` (Verilator 545.478 s); prebuilt unchanged-source
  L1D/L1I/L2 benches **410/306/1,064** PASS; ASTC differential **10,955 cases /
  0 mismatches**; default ROP raw checks PASS.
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

| Pillar | Verified foundation | Batch 14 active | Remaining roadmap / backlog |
|---|---|---|---|
| Front-end, queues, overlap, firmware | CP rings/contexts, engines/WAIT_OTHER, firmware scheduler/kernel ring, A2c–A2h queue/completion/doorbell/MSI, A5b/A5c COPY/FILL, A5d async DMA/overlap, G7.5b firmware update/power-fail atomicity, G7.5c BO/VM ioctl ABI v2, batch-13 ioctl ABI v3 transport, per-process domain/IOMMU isolation + protected multi-queue MSI-X, NVM/live-flash/power-loss model, scatter-gather CQ writer, firmware service split and mid-DRAW preemption | G7 closure in `feature/drvclose` | OS/DRM protection matrix, full firmware service closure, NVM hardware |
| Shader cluster / CU / RF | Banked RF/operand collector, A3.2 scalar/uniform ALU+export, A3.4a multi-scheduler shell, A3.4b opt-in 64-GPR RF + wave64, scalar64, 128-bit global memory, wave32 subgroup, scheduler benches, batch-13 A3.4c 64/128-GPR banked RF + wave64 + physical 4-scheduler SIMD + scalar/uniform scheduler, six-format storage images | breadth closure in `feature/compclose` | Full 4-scheduler timing/area, physical RF timing/area |
| Memory/cache/controller | L1D/L1I v2 MSHR/sectors, L2 1/2/4/8/16 slices, banked/pipelined/QoS, ECC/scrub/compression, MEMCTL, 128 B L2/backing/policy sideband, 128 B L1D line, batch-13 multi-entry MEMCTL/bank wait, fabric snoop coherence, write-back L1D dirty-sector merge/flush, general compressed backing + metadata fault, cache-policy sideband | hardening/race closure in `feature/memclose` | Multi-outstanding DRAM protocol, full MESI/directory, general compression |
| MMU / IOMMU / virtualization | Per-CU Sv39, CP-VM, shared GPU MMU/TLB/PWC, device IOMMU, two-stage `TS_MMU_*`, DTLB invalidation, G4.4.4b MCU shared-MMU, G6.6q.4b texture MMU, G4.4.4c ATS/PRI queue, batch-13 48-bit VA/four-level container, scanout translation, hardware A/D, nested two-stage all-engine tags, full ATS/PRI transport queue | hardening in `feature/memclose` | Real host IOMMU/PCIe TLP/PASID walk, per-engine integration closure |
| Graphics fixed-function / ROP / render pass | PA/clip/cull, top-left/quads, varyings, early-Z/Hi-Z, 4×/8× MSAA, depth/stencil resolve, dynamic rendering, G6.9g secondary/subpasses, dependencies, G6.5j 1×/4×/8× wide ROP profiles, atomic RMW, batch-13 full-width ROP grouping formats/blends/shadow/partial-resolve breadth, dynamic secondary/multi-subpass/render-area breadth | robustness/validation closure in `feature/rprobst` | Full 4–8 px/cycle throughput, non-integer atomics, geometry decision |
| Textures / TMU / compression | RGBA8/BC1–BC5, ASTC LDR/HDR RGBA16F, partial copies, arrays/cube/3D, anisotropy/shadow compare, shared L1T/L0T/L0I, four-slice requesters, private-L1I+shared-L0I hierarchy, batch-13 physical 4-TMU/SM sampler replication, shared hierarchy scale-out, partial/multi-rect resolve breadth, ASTC HDR/volume scope | texture/format/filter breadth in `feature/texbreadth` | BC6–BC7/3D ASTC, remaining compressed volumes |
| Vulkan compiler / ICD / general compute | LLVM SPIR-V→AISA, graphics+compute ICD, dynamic rendering/queries/sync2/timeline/copy2, robust access/null descriptors, scalar64, subgroup, storage-image breadth, bounded RTL BDA, weak-memory slice, batch-13 six-format storage images/atomics, generic BDA pointer graphs, robustness2/null descriptors, dynamic viewport/scissor + `VK_EXT_multi_draw`, bounded weak/TSO model, bounded dynamic state | conformance/breadth closure in `feature/compclose` | Broader shader/format/state matrix, full weak-memory model, external CTS |
| Timing / verification / release | Offline v3/v4/v5/v6 models, timing coherence, fresh default build + Python/CTest/standalone/SoC V2/fault matrix, release-gate counts 1105, deterministic bundle, batch-13 SoC board/fault/soak-proxy matrix + deterministic soak, recorded RTL replay/seed sweep, FPGA/CTS explicit external-blocked records | full matrix in `feature/timing7`/`feature/xval` | Full gem5 integration, external CTS binary, FPGA/board, release closure |

## 4. Whole-project phase plan

These phases are the single project-level plan; subsystem detail is in the
architecture reference, not a second roadmap.

| Phase | Goal | Current state | Exit criteria / next gate |
|---|---|---|---|
| **P0 Scope & documentation freeze** | Freeze graphics+general-compute product scope, clean-room rules | Done | Product scope stable |
| **P1 Foundation: memory, MMU, SM, CPU/SoC** | Cache hierarchy, controller, MMU/IOMMU, RF, dispatch, SoC | Landed through batch 13; batch 14 active memory/MMU hardening closure | Close coarse memory/MMU/ATS closure; defer/record residual gaps |
| **P2 Fixed-function graphics v2** | PA/raster/early-Z/Hi-Z/ROP/MSAA/render-pass/TMU/compression | Landed through batch 13; batch 14 active texture breadth and render robustness closure | Close texture/format breadth and geometry/tessellation decision |
| **P3 Front-end, contexts, firmware, driver** | Queues/engines/firmware/interrupts/DMA/preemption/OS ABI | Landed through batch 13; batch 14 active `drvclose` | Close driver/firmware/VM protection and OS protection matrix |
| **P4 Vulkan 1.3 graphics+compute conformance** | Supported subset, validation/negative matrices, descriptor/shader breadth, CTS | Broad bounded subset through batch 13; batch 14 active `compclose` | Close shader/format/state breadth; CTS only when pinned binary supplied |
| **P5 Verification, timing, release** | Reproducible release gate, timing model, SoC/FPGA, conformance | v3–v6 models, SoC fault/soak matrix, CTest/Python gates landed through batch 13; batch 14 active `timing7`/`xval` | Close timing/calibration and cross-subsystem closure; batch 15 release-candidate closure |

## 5. Scenario-driven workstreams and current queue

| Scenario | Representative workloads | Batch 14 active | Verified foundation | Backlog / next split |
|---|---|---|---|---|
| Real-time 3D rendering | Engine frames, materials, shadows, MSAA, UI | `rprobst`, `texbreadth` | G6.9g secondary/subpasses/dependencies, wide 4×/8× ROP grouping formats/blends/shadow/partial resolves, atomic RMW, resolve breadth | Geometry/tessellation decision, full 4–8 px/cycle throughput |
| Textures, materials, shadows | Mip/trilinear/anisotropy, cube/array/3D, compressed assets | `texbreadth` | ASTC HDR RGBA16F/LDR, BC partial copies, shared L1T/L0T/L0I, texture MMU, physical 4-TMU/SM replication, shared hierarchy scale-out | 3D ASTC/BC breadth, cache stress |
| General Vulkan compute | Post-processing, tonemap, particles, storage-image/atomic | `compclose` | Six-format storage images/atomics, weak/TSO model slice, generic BDA graphs, robust2/null descriptors, dynamic state + multi-draw, scalar64/128-bit/subgroup | Full memory model/BDA/robustness closure |
| Asset streaming & memory-bound | Uploads/mip copies, staging, cache/DRAM-bound kernels | `memclose` | 128 B L2/L1D, multi-entry MEMCTL/QoS, ECC/compression, fabric snoop, ATS/PRI, 48-bit VA/scanout/A-D/nested MMU | DRAM/coherence race closure, full DRAM protocol |
| Multi-process, virtualization, OS | Contexts/apps, isolation, doorbells/interrupts, preemption | `drvclose` | BO/VM ioctl ABI v3, per-process isolation + protected multi-queue MSI-X, shared MMU/PWC, NVM/power-loss model, scatter-gather CQ, firmware service split/preemption | OS protection matrix, DRM/VM/NVM hardware closure |
| Architecture prediction & release | Prediction, calibration, conformance/release | `timing7`, `xval` | v3–v6 timing, SoC fault/board/soak matrix, deterministic release manifest, explicit FPGA/CTS blockers | `rcverify`/`rcfix`/`extclose`, external CTS/FPGA |

## 6. Board state, active batch and next batch

### 6.1 Board columns

| Column | Count | Meaning |
|---|---|---|
| Backlog | 9 | Umbrella/follow-up/external-blocked work; split before launch |
| Ready | 3 | Coarse batch 15 contingency tasks queued (5 slices each) |
| In progress | 7 | Active batch-14 coarse worktrees |
| Review | 0 | Batch 13 archived Done; no batch-14 branch completed yet |
| Done | 123 | Merged, combined-verified, documented and pushed |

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

### 6.2e Batch 13 completed queue (8 coarse tasks × ~5 slices)

| Task | Branch / worktree | Status | MMIO reservation |
|---|---|---|---|
| A3.4c scale-out completion (64+ GPR RF, wave64, 4-scheduler SIMD) | `feature/rfscale` / `rfscale` | Done (verified/pushed) | none preferred (0x29c0..0x29ff if needed) |
| G6 full-width ROP/MSAA/MRT/atomics and resolve breadth | `feature/ropfull` / `ropfull` | Done (verified/pushed) | reuse ROP windows (0x2a00..0x2a3f if needed) |
| G6 render-pass + texture/TMU scale-out completion | `feature/rptmux` / `rptmux` | Done (verified/pushed) | reuse L0T/L0I/MEMHINT (0x2a40..0x2a7f if needed) |
| G4.4.4d 48-bit VA, scanout, hardware A/D, nested two-stage and full ATS/PRI | `feature/vaiommu` / `vaiommu` | Done (verified/pushed) | reuse MMU windows (0x2a80..0x2abf if needed) |
| G4 memory/coherence/DRAM fabric completion | `feature/memfabric` / `memfabric` | Done (verified/pushed) | reuse L2X/MEMCTL/COH_IO (0x2ac0..0x2aff if needed) |
| G5 compute/compiler/memory-model completion | `feature/compiler5` / `compiler5` | Done (verified/pushed) | none preferred (0x2b00..0x2b3f if needed) |
| G7 driver/firmware/front-end completion | `feature/drvcomplete` / `drvcomplete` | Done (verified/pushed) | reuse driver/firmware windows (0x2b40..0x2b7f if needed) |
| G8 SoC/verification/timing/release completion | `feature/socrel` / `socrel` | Done (verified/pushed) | none preferred (0x2b80..0x2bbf if needed) |

### 6.2f Batch 14 coarse active queue (7 tasks × ~5 slices)

| Task | Branch / worktree | Status | MMIO reservation |
|---|---|---|---|
| G6 texture/format/filter breadth and geometry/tessellation decision | `feature/texbreadth` / `texbreadth` | In progress | reuse texture/TMU (0x2bc0..0x2bff if needed) |
| G6.9g render-pass, robustness and validation matrix closure | `feature/rprobst` / `rprobst` | In progress | reuse render windows (0x2c00..0x2c3f if needed) |
| G4 memory/MMU/ATS hardening and DRAM/coherence race closure | `feature/memclose` / `memclose` | In progress | reuse MMU/L2 windows (0x2c40..0x2c7f if needed) |
| G7 driver/firmware/VM closure and OS protection matrix | `feature/drvclose` / `drvclose` | In progress | reuse driver/firmware windows (0x2c80..0x2cbf if needed) |
| G5 compiler/conformance/shader breadth closure | `feature/compclose` / `compclose` | In progress | none preferred (0x2cc0..0x2cff if needed) |
| G8 timing/gem5/SoC breadth and calibration closure | `feature/timing7` / `timing7` | In progress | none preferred (0x2d00..0x2d3f if needed) |
| G8 cross-subsystem integration and validation closure | `feature/xval` / `xval` | In progress | none preferred (0x2d40..0x2d7f if needed) |

### 6.2g Batch 15 contingency coarse Ready queue (pre-created, 3 tasks × ~5 slices)

| Task | Branch / worktree | Status | MMIO reservation |
|---|---|---|---|
| Release-candidate verification and full-subsystem regression | `feature/rcverify` / `rcverify` | Ready (contingency) | none |
| Release-candidate hardening and bugfix burst | `feature/rcfix` / `rcfix` | Ready (contingency) | none |
| External blockers, CTS/FPGA and deferred closure | `feature/extclose` / `extclose` | Ready (contingency) | none |

### 6.3 Backlog (9 items)

| Backlog item | Type / current mapping | Promotion trigger |
|---|---|---|
| A3.4 4-scheduler SM, 64+ GPR/thread RF and multi-scheduler shell | Batch 12 `rfwave` Done → batch 13 `rfscale` Done → batch 14 active `feature/compclose` | Close after residual timing/area gaps verified or deferred |
| G6.2/G6 graphics-v2 umbrella | Batch 13 `ropfull`/`rptmux` Done → batch 14 active `feature/texbreadth`, `feature/rprobst` | Close after texture/render breadth verified and geometry decision resolved or deferred |
| G7.5 kernel/driver ABI, live NVM/update and remaining firmware services | Batch 13 `drvcomplete` Done → batch 14 active `feature/drvclose` | Close after driver/firmware/VM protection closure |
| G5 general-compute breadth without accelerator cores | Batch 13 `compiler5` Done → batch 14 active `feature/compclose` | Close after compute/compiler/memory-model closure |
| G8.3–G8.7 SoC V2 matrix, FPGA trial, CTS subset and release gate | Batch 13 `socrel` Done → batch 14 active `feature/timing7`, `feature/xval`; batch 15 `feature/rcverify`/`rcfix`/`extclose` | Close after timing/integration and release-candidate wave; CTS requires pinned `DEQP_VK_BIN` |
| G6.6q.4 production 4 TMUs/SM and shared L0 instruction cache | Batch 13 `rptmux` S3.3–S3.5 Done → batch 14 active `feature/texbreadth` | Close after residual texture breadth/cache stress evidence |
| G4.3/G4.4.4 coherent I/O fabric, ATS/PRI across engines and scanout translation | Batch 13 `vaiommu`/`memfabric` Done → batch 14 active `feature/memclose` | Close after VA/IOMMU/fabric/DRAM hardening closure |
| G6.5j.4 full 4–8 px/cycle ROP throughput and per-fragment atomics | Batch 13 `ropfull` Done → batch 14 active `feature/rprobst` | Close after full-width ROP/MSAA/MRT/atomic breadth verified or deferred |
| G6.8/G8 tracked dEQP-VK CTS subset on RTL | External-blocked; batch 13 `socrel` S8.5 recorded explicit SKIP; batch 14 `xval` / batch 15 `feature/extclose` E1 | Operator supplies pinned `DEQP_VK_BIN`; no completion claim without results |

### 6.4 Batch 13–15 coarse execution plan

Batch 13 is complete and archived Done (table §6.2e); batch 14 is active
with seven coarse tasks, each bundling five explicitly-contracted slices;
contingency batch 15 (3 tasks) remains queued Ready (tables §6.2f–§6.2g).
The automation `auto-open-next-batch` starts batch 15 when every batch-14 task
is Review/Done.

Target: finish the current plan in **2–4 coarse batches after batch 12**
(batch 13 complete + batch 14 active + batch 15 contingency closure, with
batch 16 only if full hardware geometry/tessellation, CTS fixes or FPGA/board
evidence expand).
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
| Batch 14 | In progress | Coarse active: texture/format/filter breadth (`texbreadth`), render-pass/robustness/validation (`rprobst`), memory/MMU/ATS hardening (`memclose`), driver/firmware/VM closure (`drvclose`), compiler/conformance breadth (`compclose`), timing/gem5/SoC breadth (`timing7`), cross-subsystem integration (`xval`); batch 15 contingency queued Ready |
| Batch 13 | Done, merged/verified/pushed (code state `d6b45e5`) | A3.4c scale-out completion (`rfscale`), G6 full-width ROP/MSAA/MRT/atomics and resolve breadth (`ropfull`), G6 render-pass + texture/TMU scale-out (`rptmux`), G4.4.4d 48-bit VA/scanout/A-D/nested/ATS-PRI (`vaiommu`), G4 memory/coherence/DRAM fabric (`memfabric`), G5 compute/compiler/memory-model closure (`compiler5`), G7 driver/firmware/front-end completion (`drvcomplete`), G8 SoC/verification/timing/release completion (`socrel`); fresh default build + Python 1134 + configured CTest 249/151 + targeted host/RTL + contracts PASS (docs/06 §9) |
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
