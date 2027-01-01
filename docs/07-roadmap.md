# Aurora GPU — Project Roadmap

Status: **single live project roadmap** (last updated 2026-12-25, batch 15
merged/verified; local board backlog cleared; future development tracked in
GitHub Issues at <https://github.com/xia-shang/aurora-gpu/issues>). This is the
only document that carries the current whole-project phase status, archived
board/batch history, and the issue-tracker policy; detailed measured evidence stays in
[`06-verification.md`](06-verification.md) §9; verification levels and evidence
rules stay in [`14-verification-plan.md`](14-verification-plan.md); product
scope and the v1 gap matrix stay in
[`21-graphics-gpu-plan.md`](21-graphics-gpu-plan.md); the architecture
reference stays in [`22-modern-gpu-architecture.md`](22-modern-gpu-architecture.md);
technique decisions and the historical G0–G8 work-package archive stay in
[`13-real-gpu-roadmap.md`](13-real-gpu-roadmap.md).

**Maintenance rule:** incremental additions are welcome, but they stay
centralized here (current snapshot/status sections, scenario map, archived
board/batch history and the issue-tracker policy) plus measured evidence rows in
[`06-verification.md`](06-verification.md). **All new development is tracked as
GitHub Issues** in <https://github.com/xia-shang/aurora-gpu/issues>; the local
Rune board is retained as the completed Batch 8-15 archive only. Do not scatter
duplicate live roadmap/status snapshots across other documents.

## 1. Current project snapshot

- **Target:** clean-room, vendor-neutral, SoC-integrated UMA **graphics GPU
  with general Vulkan 1.3 compute** (headless first; OpenGL/Vulkan graphics,
  shader/compute breadth, real memory hierarchy and firmware/OS integration).
- **Project nature:** a **pure-AI-written graphics GPU hardware project** — no
  line of RTL, software or documentation was traditionally hand-coded; agents
  are explicitly welcome to participate in development and verification, with
  human maintainer review for merges and public communications.
- **Verified baseline:** combined batch 15 merged/verified on code state
  `0bad7b8` (11 tasks: release-candidate verification/hardening/external
  closure plus 8 promoted backlog residual closures `a3res`, `g6res`,
  `drvres`, `compres`, `socres`, `texres`, `memres`, `ropres`). Prior baseline:
  batch 14 at `bb11b05` (code state `2cf9723`); batch 13 at `632fc00` (code
  state `d6b45e5`); batch 12 at `3292fbc` (code state `0fd8481`); batch 11 at
  `b5740c7` (code state `68925ab`); batch 10 at `2e9c270` (code state
  `8ad6487`); batch 9 at `5fc8694`; batch 8 at `6b2cd79`.
- **Board:** Backlog 0 / Ready 0 / In progress 0 / Review 0 / Done 142
  (batch 14 seven tasks, batch 15 eleven tasks and the CTS closure task
  archived Done; no open backlog items remain).
- **Verification snapshot:** Python **1,376 tests / 5 skipped** (non-legacy
  release-gate denominator **1,347**); configured Vulkan CTest **366 rows /
  210 `SKIP_RETURN_CODE` properties**; Vulkan 1.1 feature-completion swarm
  merged with host/RTL differentials and fresh default contracts
  (`docs/06` §72-§77); fresh unified default RTL build ABI
  **`L2 275 / GpuMcu 240 / CP 439 / ROP 134 / CU 238`** and exact
  smoke/G3/L1D/L1I/L2 contracts; per-slice RTL/TMU/MMU/SoC/model evidence is in
  `docs/06` §22-§75. Local ignored dEQP 1.3.9.2 compatibility runs pass the
  tracked Vulkan 1.1 host subset **729/729** (archived Vulkan 1.3 list 796/817;
  expanded API/object/copy/blit, entry points, image/render-pass/format/D16/
  RGBA32F/BGRA8 breadth, descriptor indexing, RowMajor BDA,
  draw/raster/culling/scissor, dynamic rendering/state,
  sync/timeline/event/query, compute/SSBO, limits/features, graphics UBO and
  `inheritedQueries` secondary query/compute breadth) and fast RTL sim subset
  **21/21** (API/object/copy/empty-compute/event/semaphore); official
  Vulkan 1.1.6.3 diagnostic probes pass depth/stencil-resolve 830/876 (0 fail,
  46 NotSupported), subgroup 1,314 (0 fail, 93 NotSupported), multiview 228
  (0 fail, 32 NotSupported), and 411/412 available tracked leaves (only the
  environment loader/version check fails). Full 256x256 graphics-draw CTS on
  RTL is deferred by `-O0` simulator throughput and validation layers are
  absent; no conformance claim is made (`docs/06` §72-§75).
- **Checked-in default contracts:** smoke vecadd **1,018** / saxpy **6,138** /
  shared_reduce **3,066** cycles; G3 `g3_dual_mem` **297 grid cycles /
  `max_pending=2`**; L1D **410** / L1I **306** / L2 **1,064** cycles.
- **External blockers:** real dEQP-VK CTS requires operator-pinned
  `DEQP_VK_BIN` and still fails honestly on the tracked subset (crash/feature
  gaps above); FPGA/board trial and full gem5/timing/coherency integration
  remain external-blocked/later-stage work.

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

| Pillar | Verified foundation | Batch 15 closure | Remaining roadmap / backlog |
|---|---|---|---|
| Front-end, queues, overlap, firmware | CP rings/contexts, engines/WAIT_OTHER, firmware scheduler/kernel ring, A2c–A2h queue/completion/doorbell/MSI, A5b/A5c COPY/FILL, A5d async DMA/overlap, G7.5b firmware update/power-fail atomicity, G7.5c BO/VM ioctl ABI v2, batch-13 ioctl ABI v3 transport, per-process domain/IOMMU isolation + protected multi-queue MSI-X, NVM/live-flash/power-loss model, scatter-gather CQ writer, firmware service split and mid-DRAW preemption | Merged/closed (`drvres`, `rcverify`, `rcfix`, `extclose`) | OS/DRM protection matrix, full firmware service closure, NVM hardware |
| Shader cluster / CU / RF | Banked RF/operand collector, A3.2 scalar/uniform ALU+export, A3.4a multi-scheduler shell, A3.4b opt-in 64-GPR RF + wave64, scalar64, 128-bit global memory, wave32 subgroup, scheduler benches, batch-13 A3.4c 64/128-GPR banked RF + wave64 + physical 4-scheduler SIMD + scalar/uniform scheduler, six-format storage images | Merged/closed (`compres`, `a3res`) | Full 4-scheduler timing/area, physical RF timing/area |
| Memory/cache/controller | L1D/L1I v2 MSHR/sectors, L2 1/2/4/8/16 slices, banked/pipelined/QoS, ECC/scrub/compression, MEMCTL, 128 B L2/backing/policy sideband, 128 B L1D line, batch-13 multi-entry MEMCTL/bank wait, fabric snoop coherence, write-back L1D dirty-sector merge/flush, general compressed backing + metadata fault, cache-policy sideband | Merged/closed (`memres`) | Multi-outstanding DRAM protocol, full MESI/directory, general compression |
| MMU / IOMMU / virtualization | Per-CU Sv39, CP-VM, shared GPU MMU/TLB/PWC, device IOMMU, two-stage `TS_MMU_*`, DTLB invalidation, G4.4.4b MCU shared-MMU, G6.6q.4b texture MMU, G4.4.4c ATS/PRI queue, batch-13 48-bit VA/four-level container, scanout translation, hardware A/D, nested two-stage all-engine tags, full ATS/PRI transport queue | Merged/closed (`memres`, `extclose`) | Real host IOMMU/PCIe TLP/PASID walk, per-engine integration closure |
| Graphics fixed-function / ROP / render pass | PA/clip/cull, top-left/quads, varyings, early-Z/Hi-Z, 4×/8× MSAA, depth/stencil resolve, dynamic rendering, G6.9g secondary/subpasses, dependencies, G6.5j 1×/4×/8× wide ROP profiles, atomic RMW, batch-13 full-width ROP grouping formats/blends/shadow/partial-resolve breadth, dynamic secondary/multi-subpass/render-area breadth | Merged/closed (`ropres`, `g6res`) | Full 4–8 px/cycle throughput, non-integer atomics, geometry decision |
| Textures / TMU / compression | RGBA8/BC1–BC5, ASTC LDR/HDR RGBA16F, partial copies, arrays/cube/3D, anisotropy/shadow compare, shared L1T/L0T/L0I, four-slice requesters, private-L1I+shared-L0I hierarchy, batch-13 physical 4-TMU/SM sampler replication, shared hierarchy scale-out, partial/multi-rect resolve breadth, ASTC HDR/volume scope | Merged/closed (`texres`) | BC6–BC7/3D ASTC, remaining compressed volumes |
| Vulkan compiler / ICD / general compute | LLVM SPIR-V→AISA, graphics+compute ICD, dynamic rendering/queries/sync2/timeline/copy2, robust access/null descriptors, scalar64, subgroup, storage-image breadth, bounded RTL BDA, weak-memory slice, batch-13 six-format storage images/atomics, generic BDA pointer graphs, robustness2/null descriptors, dynamic viewport/scissor + `VK_EXT_multi_draw`, bounded weak/TSO model, bounded dynamic state | Merged/closed (`compres`) | Broader shader/format/state matrix, full weak-memory model, external CTS |
| Timing / verification / release | Offline v3/v4/v5/v6 models, timing coherence, fresh default build + Python/CTest/standalone/SoC V2/fault matrix, release-gate counts 1223, deterministic bundle, batch-13 SoC board/fault/soak-proxy matrix + deterministic soak, recorded RTL replay/seed sweep, FPGA/CTS explicit external-blocked records | Merged/closed (`socres`, `rcverify`, `extclose`) | Full gem5 integration, external CTS binary, FPGA/board, release closure |

## 4. Whole-project phase plan

These phases are the single project-level plan; subsystem detail is in the
architecture reference, not a second roadmap.

| Phase | Goal | Current state | Exit criteria / next gate |
|---|---|---|---|
| **P0 Scope & documentation freeze** | Freeze graphics+general-compute product scope, clean-room rules | Done | Product scope stable |
| **P1 Foundation: memory, MMU, SM, CPU/SoC** | Cache hierarchy, controller, MMU/IOMMU, RF, dispatch, SoC | Landed through batch 15; closed | Maintain contracts; next batch only on named external/CTS triggers |
| **P2 Fixed-function graphics v2** | PA/raster/early-Z/Hi-Z/ROP/MSAA/render-pass/TMU/compression | Landed through batch 15; closed | Maintain contracts; geometry/tessellation hardware only if scope expands |
| **P3 Front-end, contexts, firmware, driver** | Queues/engines/firmware/interrupts/DMA/preemption/OS ABI | Landed through batch 15; closed | OS/DRM and hardware NVM remain deferred/out of current product scope |
| **P4 Vulkan 1.3 graphics+compute conformance** | Supported subset, validation/negative matrices, descriptor/shader breadth, CTS | Broad bounded subset through batch 15; closed | CTS backlog stays open until a pinned binary passes the tracked subset |
| **P5 Verification, timing, release** | Reproducible release gate, timing model, SoC/FPGA, conformance | v3–v7 models, SoC fault/soak matrix, CTest/Python gates and release closure landed through batch 15 | Keep honest external blockers; full gem5/FPGA/24 h soak when supplied |

## 5. Scenario-driven workstreams and current queue

| Scenario | Representative workloads | Batch 15 closure | Verified foundation | Backlog / next split |
|---|---|---|---|---|
| Real-time 3D rendering | Engine frames, materials, shadows, MSAA, UI | `ropres`, `g6res`, `rcfix` | G6.9g secondary/subpasses/dependencies, wide 4×/8× ROP grouping formats/blends/shadow/partial resolves, atomic RMW, resolve breadth, P1–P5 closure | Geometry/tessellation deferred decision, full 4–8 px/cycle throughput residual |
| Textures, materials, shadows | Mip/trilinear/anisotropy, cube/array/3D, compressed assets | `texres`, `texbreadth` closure | ASTC HDR SFLOAT/LDR, BC volumes, shared L1T/L0T/L0I, texture MMU, physical 4-TMU/SM replication, hierarchy scale-out | Remaining BC6/7/3D ASTC/HDR volume breadth deferred; cache stress residual |
| General Vulkan compute | Post-processing, tonemap, particles, storage-image/atomic | `compres` | Nine-format storage-image matrix, scoped barriers, generic BDA pointer graphs, robust2/null, dynamic state + multi-draw, shaderInt16, subgroup breadth | Full memory model/BDA residual closure |
| Asset streaming & memory-bound | Uploads/mip copies, staging, cache/DRAM-bound kernels | `memres` | 128 B L2/L1D, multi-entry MEMCTL/QoS, ECC/compression, fabric snoop, ATS/PRI, 48-bit VA/scanout/A-D/nested MMU, H1–H5 race matrices | Real host IOMMU/PCIe TLP residual deferred |
| Multi-process, virtualization, OS | Contexts/apps, isolation, doorbells/interrupts, preemption | `drvres`, `rcfix` | BO/VM ioctl ABI v3, per-process isolation + protected multi-queue MSI-X, shared MMU/PWC, NVM/power-loss model, scatter-gather CQ, firmware service split/preemption | Linux DRM/kernel module and real hardware NVM residual deferred |
| Architecture prediction & release | Prediction, calibration, conformance/release | `socres`, `rcverify`, `rcfix`, `extclose` | v3–v7 timing, SoC fault/board/soak matrix, release-gate orchestration, clean bundle, explicit FPGA/CTS blockers | Release-candidate verification and external CTS/FPGA closure |

## 6. Board state, active batch and next batch

### 6.1 Board columns

| Column | Count | Meaning |
|---|---|---|
| Backlog | 0 | No open backlog items |
| Ready | 0 | No queued coarse tasks |
| In progress | 0 | No active tasks |
| Review | 0 | No tasks awaiting review |
| Done | 142 | Merged, combined-verified, documented and pushed |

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

### 6.2f Batch 14 completed queue (7 tasks × ~5 slices)

| Task | Branch / worktree | Status | MMIO reservation |
|---|---|---|---|
| G6 texture/format/filter breadth and geometry/tessellation decision | `feature/texbreadth` / `texbreadth` | Done (verified/pushed) | reuse texture/TMU (0x2bc0..0x2bff if needed) |
| G6.9g render-pass, robustness and validation matrix closure | `feature/rprobst` / `rprobst` | Done (verified/pushed) | reuse render windows (0x2c00..0x2c3f if needed) |
| G4 memory/MMU/ATS hardening and DRAM/coherence race closure | `feature/memclose` / `memclose` | Done (verified/pushed) | reuse MMU/L2 windows (0x2c40..0x2c7f if needed) |
| G7 driver/firmware/VM closure and OS protection matrix | `feature/drvclose` / `drvclose` | Done (verified/pushed) | reuse driver/firmware windows (0x2c80..0x2cbf if needed) |
| G5 compiler/conformance/shader breadth closure | `feature/compclose` / `compclose` | Done (verified/pushed) | none preferred (0x2cc0..0x2cff if needed) |
| G8 timing/gem5/SoC breadth and calibration closure | `feature/timing7` / `timing7` | Done (verified/pushed) | none preferred (0x2d00..0x2d3f if needed) |
| G8 cross-subsystem integration and validation closure | `feature/xval` / `xval` | Done (verified/pushed) | none preferred (0x2d40..0x2d7f if needed) |

### 6.2g Batch 15 completed queue (3 contingency + 8 promoted residual tasks)

| Task | Branch / worktree | Status | MMIO reservation |
|---|---|---|---|
| Release-candidate verification and full-subsystem regression | `feature/rcverify` / `rcverify` | Done (verified/pushed) | none |
| Release-candidate hardening and bugfix burst | `feature/rcfix` / `rcfix` | Done (verified/pushed) | none |
| External blockers, CTS/FPGA and deferred closure | `feature/extclose` / `extclose` | Done (verified/pushed) | none |
| A3.4 scale-out residual closure | `feature/a3res` / `a3res` | Done (verified/pushed) | none |
| G6 graphics-v2 residual closure | `feature/g6res` / `g6res` | Done (verified/pushed) | none |
| G7.5 driver/firmware residual closure | `feature/drvres` / `drvres` | Done (verified/pushed) | none |
| G5 compute residual closure | `feature/compres` / `compres` | Done (verified/pushed) | none |
| G8 SoC/release residual closure | `feature/socres` / `socres` | Done (verified/pushed) | none |
| G6.6q.4 texture cache scale-out residual | `feature/texres` / `texres` | Done (verified/pushed) | none |
| G4.3/G4.4.4 memory/IOMMU residual | `feature/memres` / `memres` | Done (verified/pushed) | none |
| G6.5j.4 ROP throughput/atomic residual | `feature/ropres` / `ropres` | Done (verified/pushed) | none |

### 6.3 Backlog (0 local board items; future work in GitHub Issues)

No open local board backlog items remain. The bounded CTS closure (host 729/729 1.1 profile; archived 1.3 796/796
including expanded API/copy/sync/compute, entry-point, dynamic-state, render-pass, format/image, BDA and graphics breadth; fast RTL sim 21/21; `cts_deqp_api` PASS) is
recorded in `docs/06` §22-§39; the explicitly deferred residual gap (full 256x256
graphics-draw CTS on the default `-O0` RTL simulator, validation-layer-clean
runs, unpatched upstream pin) is documented in `docs/17-conformance.md` with no
conformance claim.

**Issue tracker (live):** <https://github.com/xia-shang/aurora-gpu/issues>;
project showcase/open discussion is in
<https://github.com/xia-shang/aurora-gpu/discussions>.
Issues, reproduction results and newly discovered problems are welcome as
first-class contributions even without code changes. Every new feature, bug,
residual gap or deferred item must be filed as a GitHub Issue with the relevant
labels (`cts`, `rtl`, `verification`, `graphics`,
`vulkan`, `driver`, `memory`, `timing`, `hardware`, `external`, `deferred`,
`ci`, `roadmap`) before work starts; see [`../CONTRIBUTING.md`](../CONTRIBUTING.md).
Initial post-Batch-15 issues (all in
<https://github.com/xia-shang/aurora-gpu/issues>):

- [#1](https://github.com/xia-shang/aurora-gpu/issues/1) CTS: full dEQP-VK
  graphics-draw subset on RTL with an optimized/faster simulator.
- [#2](https://github.com/xia-shang/aurora-gpu/issues/2) CTS:
  validation-layer-clean runs and unpatched upstream pinned binary.
- [#3](https://github.com/xia-shang/aurora-gpu/issues/3) FPGA
  synthesis/place-and-route, bitstream and 24h board soak.
- [#4](https://github.com/xia-shang/aurora-gpu/issues/4) gem5 full
  cache/event-hierarchy, coherence/DRAM protocol and timing calibration closure.
- [#5](https://github.com/xia-shang/aurora-gpu/issues/5) Hardware geometry and
  tessellation pipeline support.
- [#6](https://github.com/xia-shang/aurora-gpu/issues/6) Driver/firmware: Linux
  DRM/kernel module, real `/dev/aurora` ioctl path, NVM and hardware root of trust.
- [#7](https://github.com/xia-shang/aurora-gpu/issues/7) Vulkan broader
  format/shader/state breadth, weak-memory model and generic BDA pointer graphs.
- [#8](https://github.com/xia-shang/aurora-gpu/issues/8) Memory/MMU host
  IOMMU/PCIe TLP, per-engine nested two-stage, display tiling/YUV and full coherent fabric.
- [#9](https://github.com/xia-shang/aurora-gpu/issues/9) Timing/area
  characterization for scale-out profiles and wide combined shared hierarchies.
- [#10](https://github.com/xia-shang/aurora-gpu/issues/10) CI/release: automated
  GitHub Actions checks and reproducible release artifacts.

### 6.4 Batch 13–15 coarse execution plan

Batch 13, batch 14 and batch 15 are complete and archived Done (tables
§6.2e–§6.2g); batch 15 closed the three contingency/closure tasks plus eight
promoted backlog residual tasks on the merged post-batch-14 master. The
automation `auto-open-next-batch` has consumed its final step
(started15=true); no queued Ready batch remains.

Next development is issue-driven rather than batch-board driven: track
priorities, milestones and assignees in GitHub Issues; batch 16+ work opens only
from accepted issues. Default contracts and clean-room/evidence rules remain
unchanged; `DEQP_VK_BIN` (pinned, passing tracked subset) and FPGA hardware
remain named external triggers.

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
| [`07-roadmap.md`](07-roadmap.md) (this file) | Single live whole-project roadmap, archived board/batch history and GitHub Issues policy | Replace current sections coherently; all new work tracked in GitHub Issues; no parallel roadmap copies |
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
| Batch 15 | Done, merged/verified/pushed (code state `0bad7b8`; CTS follow-up `1de7acd`) | Release-candidate verification (`rcverify`), hardening/bugfix (`rcfix`), external CTS/FPGA/deferred closure (`extclose`) plus 8 promoted backlog residual closure tasks (`a3res`, `g6res`, `drvres`, `compres`, `socres`, `texres`, `memres`, `ropres`); Python 1300 / 5 skipped (1271 non-legacy), configured CTest 275/165, fresh default build ABI exact, smoke/G3/L1D/L1I/L2 contracts exact, host sweep 98 PASS/4 SKIP, release gate python-suite+release-bundle PASS; post-batch15 CTS closure: host 22/22 (6 basic-draw cases), fast RTL sim 21/21, `cts_deqp_api` PASS; full RTL graphics-draw CTS deferred in docs/17-conformance (docs/06 §22) |
| Batch 14 | Done, merged/verified/pushed (code state `2cf9723`) | G6.9g render-pass/robustness/validation closure (`rprobst`), G6 texture/format/filter breadth + geometry decision (`texbreadth`), G4 memory/MMU/ATS/DRAM race closure (`memclose`), G5 compiler/conformance/shader closure (`compclose`), G8 timing/gem5/SoC breadth (`timing7`), G8 cross-subsystem integration (`xval`), G7 driver closure (`drvclose`, pre-batch13 ABI-v3 duplicate superseded by batch13); Python 1252 / 5 skipped, release gate 1223 PASS, configured CTest 270/161, targeted host 20/20, branch-level fresh default builds + merged Python/CTest/host 20/20 PASS; unified post-batch-14 default rebuild later succeeded (wall 4358 s, ABI exact) |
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
