# Aurora GPU — Project Roadmap

Status: **single live project roadmap** (last updated 2026-12-20, batch 8
verified; batch 9 active). This is the only document that carries the current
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
- **Verified pushed baseline:** combined batch 10 pushed on origin master `2e9c270`
  (verified on merged code state `8ad6487`; 9 slices: G6.5j.4a wide ROP 4× MSAA early-Z/Hi-Z
  pairing, G6.9g.3 dynamic-rendering secondary command buffers, G6.6q.4a shared
  read-only L0 instruction cache, G6.6r.4 compressed 3D ASTC volume sampling,
  G5.xa R32_UINT storage-image load/store + atomics, G7.5a kernel/driver ioctl
  ABI + submission shim, G4.4.4a cross-engine coherent I/O invalidation/fence
  broadcast, G8.4.2a timing coherence/write-back model, G8.6a release-bundle
  manifest hardening). Prior baseline: batch 9 at `5fc8694`; batch 8 at `6b2cd79`.
- **Board:** Backlog 9 / Ready 0 / In progress 8 / Review 0 / Done 94 (batch 11
  active; batch-10 tasks archived Done).
- **Verification snapshot:** Python **880 tests / 5 skipped**; configured
  Vulkan CTest **210 rows / 129 `SKIP_RETURN_CODE` properties**; clean host
  CTest `-E 'sim|rtl'` **75 rows (70 passed + 5 skipped)**; default build ABI
  `L2 275 / GpuMcu 240 / CP 439 / ROP 134 / CU 238`.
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

| Pillar | Verified foundation | Batch 11 active | Remaining roadmap / backlog |
|---|---|---|---|
| Front-end, queues, overlap, firmware | CP rings/contexts, A1c engine classes/WAIT_OTHER, firmware scheduler/kernel ring, A2c–A2h queue/completion/doorbell/MSI, A5b/A5c COPY/FILL, A5d async DMA, A5d.2 braided graphics/compute overlap | G7.5b firmware live-update/power-fail atomicity (`fwpwr`) | G7.5 kernel/driver ABI, live NVM/update boundaries, full multi-queue/protected MSI ecosystem; hardware completion-ring breadth |
| Shader cluster / CU / RF | Banked RF/operand collector, A3.2 opt-in scalar/uniform ALU + 16-record export bus, scalar 64-bit, bounded 128-bit global memory, wave32 subgroup, divergence/scoreboard/scheduler benches | A3.4a opt-in multi-scheduler warp shell (`msched`) | A3.4 4-scheduler SM, 64+ GPR/thread RF, wave64 and full scalar/uniform scheduler split |
| Memory/cache/controller | L1D/L1I v2 32 KiB 2-way + MSHR/sectors, L2 1/2/4/8/16 slices, banked/pipelined/QoS, ECC scrub, compression, MEMCTL controller, opt-in 128 B L2/compressed backing/policy sideband | — (G4.4.4b shared-MMU/IOMMU unification tracked in MMU pillar) | Coherent I/O fabric, full multi-outstanding DRAM protocol, L1 128 B lines, in-instruction policy breadth |
| MMU / IOMMU / virtualization | Per-CU Sv39, CP-VM, shared GPU MMU/TLB/PWC, device IOMMU, graphics two-stage `TS_MMU_*`, bounded DTLB invalidation `DTLB_*` | G4.4.4b MCU aperture IOMMU shared-MMU unification (`mcuio`) | G4.3/G4.4.4 coherent fabric/ATS-PRI across engines, scanout translation, MCU IOMMU unification, hardware A/D, PCIe-class page-request path |
| Graphics fixed-function / ROP / render pass | PA/clip/cull, top-left/quads, interpolated varyings, early-Z/Hi-Z, 4×/8× MSAA, depth/stencil resolves, dynamic rendering, G6.9g secondary buffers, G6.5j opt-in pair/quad 1× ROP | G6.5j.4b bounded per-fragment atomic colour RMW (`ropatom`) | G6.5j.4 full 4–8 px/cycle throughput/per-fragment atomics, dependency/attachment breadth, geometry/tessellation decision only after measurement |
| Textures / TMU / compression | RGBA8/BC1–BC5, all-14 standard ASTC LDR, G6.6r.2 1..3 partitions/8 non-standard footprints/HDR-profile-to-UNORM8/partial copies, arrays/cube/3D, anisotropy/shadow compare, shared cross-CU L1T, four-slice requester contexts | G6.6q.4b MMU-translated texture addresses (`texmmu`); G6.6r.5 BC1–BC5 partial copies (`bcpartial`) | G6.6q.4 physical 4 TMUs/SM + shared L0 instruction cache, MMU-translated texture addresses, compressed-volume/remaining HDR breadth |
| Vulkan compiler / ICD / general compute | LLVM SPIR-V→AISA pipeline, graphics+compute ICD, dynamic rendering/query/sync2/timeline, copy_commands2, G6.9g, G5.4 robust access/null descriptors + fixed image arrays, scalar64, subgroup, storage images | G5.xb bounded RTL narrow-address buffer device address path (`rtlbda`) | G5 umbrella storage-image format/atomic breadth, RTL BDA path, memory-model scope semantics, broader shader/conformance breadth |
| Timing / verification / release | Offline analytical v3/v4 + structural event hierarchy v5, host/configured CTest/Python, standalone benches, release gate, tracked CTS harness | G8.3a bounded SoC V2 integration matrix and fault/reset breadth (`socv2`) | Full gem5 event-queue/coherence integration, external-blocked dEQP-VK CTS subset, SoC V2 matrix, FPGA trial, release bundle hardening |

## 4. Whole-project phase plan

These phases are the single project-level plan; subsystem detail is in the
architecture reference, not a second roadmap.

| Phase | Goal | Current state | Exit criteria / next gate |
|---|---|---|---|
| **P0 Scope & documentation freeze** | Freeze graphics+general-compute product scope, clean-room rules, de-legacy product docs | Done | Product scope stable; no vendor or accelerator product claims |
| **P1 Foundation: memory, MMU, SM, CPU/SoC** | Real cache hierarchy, controller, MMU/IOMMU, banked RF, dispatch, SoC/UMA | Largely landed through batch 8; review G4.2g.3/G4.4.3/G5.4.2/G6.6q.3 | Nested translation, policy hints, descriptor breadth, coherent fabric/ATS-PRI/scanout backlog |
| **P2 Fixed-function graphics v2** | RTL PA/raster/early-Z/Hi-Z/ROP/MSAA/render-pass/TMU/compression breadth | Landed through batch 10; batch 11 active G6.5j.4b/G6.6r.5 | Multi-subpass/input attachments, wide early-Z/throughput/atomics, ASTC continuation, geometry decision |
| **P3 Front-end, contexts, firmware, driver** | Real queues/engines/firmware services/interrupts/DMA/preemption/OS ABI | Landed A1/A2/A5 layers through batch 10; batch 11 active G7.5b | Firmware service split, multi-vector interrupts, multi-ring DMA, kernel/driver ABI and NVM boundaries |
| **P4 Vulkan 1.3 graphics+compute conformance** | Feature-complete supported subset, validation/negative matrices, descriptor/shader breadth, tracked CTS | Broad bounded subset through batch 10; batch 11 active G5.xb/G6.6q.4b/G6.6r.5; no CTS result | Close bounded gaps, verify every advertised feature on the real RTL/ICD path, run pinned CTS subset |
| **P5 Verification, timing, release** | Reproducible release gate, structural timing/cycle model, SoC/FPGA flow, honest conformance | v3/v4/v5 offline models + coherence model, release manifest gate; batch 11 active G8.3a | Full event/coherence timing integration, clean-tree release bundle, SoC/FPGA evidence where available |

## 5. Scenario-driven workstreams and current queue

| Scenario | Representative workloads | Batch 11 active | Verified foundation | Backlog / next split |
|---|---|---|---|---|
| Real-time 3D rendering | Engine frames, materials, shadows, MSAA, UI compositing | G6.5j.4b bounded per-fragment atomic colour RMW (`ropatom`) | G6.9g secondary buffers, G6.5j pair/quad 1× ROP, A3.2 scalar/export, MSAA/early-Z/Hi-Z/varying/resolve breadth | G6.5j.4 full 4–8 px/cycle throughput/atomics; A3.4 scale-out; geometry/state breadth |
| Textures, materials, shadowed scenes | Mip/trilinear/anisotropy, cube/array/3D shadows, compressed assets, alpha-to-coverage | G6.6q.4b MMU-translated texture addresses (`texmmu`); G6.6r.5 BC1–BC5 partial copies (`bcpartial`) | G6.6r.2 ASTC breadth/partial copies, all-14 LDR, shared L1T, four-slice requesters, volume/cube/anisotropy/shadow compare | G6.6q.4 physical 4 TMUs/SM + shared L0 instruction cache; remaining HDR/compressed-volume breadth |
| General Vulkan compute | Post-processing, blur/tonemap, particle/physics, storage-image/atomic workloads | G5.xb bounded RTL narrow-address BDA path (`rtlbda`) | G5.4 robust access/null + fixed image arrays, scalar64/`shaderInt64`, 128-bit vectors, subgroup, storage images, A5d.2 overlap | G5 umbrella storage-image/atomic breadth, RTL BDA, memory-model scopes; A3.4 scale-out |
| Asset streaming & memory-bound | Uploads/mip copies, staging, cache/DRAM-bound kernels | — (G4.4.4b shared-MMU/IOMMU unification tracked in MMU pillar) | G4.2g.2 128 B L2/backing/sideband, MEMCTL, ECC/policy, A5d DMA, two-stage/DTLB | G4.3/G4.4.4 coherent fabric/ATS-PRI/scanout/MCU IOMMU; full DRAM protocol |
| Multi-process, virtualization, OS | Multiple contexts/apps, isolation, doorbells/interrupts, preemption | G7.5b firmware live-update/power-fail atomicity (`fwpwr`) | A2h doorbell/MSI, DTLB invalidation, CP/GPU VM, shared MMU/PWC, firmware scheduler/kernel ring, A5d.2 overlap | G7.5 kernel/driver ABI, NVM/live-update, full protected MSI-X/fabric ecosystem |
| Architecture prediction & release | Regression prediction, calibration, conformance/release evidence | G8.3a bounded SoC V2 integration matrix and fault/reset breadth (`socv2`) | Offline v3/v4/v5 models, release gate, tracked CTS harness SKIP, host/configured suites | Full gem5 event-queue/coherence integration, pinned CTS subset (external), SoC V2/FPGA/release bundle |

## 6. Board state, active batch and next batch

### 6.1 Board columns

| Column | Count | Meaning |
|---|---|---|
| Backlog | 9 | Umbrella/follow-up/external-blocked work; split before launch |
| Ready | 0 | No unlaunched bounded slice; batch 11 wave active |
| In progress | 8 | Active batch-11 worktrees |
| Review | 0 | No batch-11 branch completed yet |
| Done | 94 | Merged, combined-verified, documented and pushed |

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

### 6.2c Batch 11 active queue

| Task | Branch / worktree | Status | MMIO reservation |
|---|---|---|---|
| G6.5j.4b per-fragment atomic colour RMW | `feature/ropatom` / `ropatom` | In progress | `0x2540..0x259f` (if needed) |
| G6.6q.4b MMU-translated texture addresses | `feature/texmmu` / `texmmu` | In progress | none preferred (if needed `0x268c..0x26bf`) |
| G6.6r.5 BC1–BC5 block-aligned partial copies | `feature/bcpartial` / `bcpartial` | In progress | none |
| G4.4.4b MCU aperture IOMMU shared-MMU unification | `feature/mcuio` / `mcuio` | In progress | none |
| G5.xb bounded RTL narrow-address BDA path | `feature/rtlbda` / `rtlbda` | In progress | none |
| G7.5b firmware live-update/power-fail atomicity | `feature/fwpwr` / `fwpwr` | In progress | none preferred (if needed `0x268c..0x26bf`) |
| G8.3a bounded SoC V2 integration matrix | `feature/socv2` / `socv2` | In progress | none |
| A3.4a opt-in multi-scheduler warp shell | `feature/msched` / `msched` | In progress | none |

### 6.3 Backlog (9 items)

| Backlog item | Type | Promotion trigger |
|---|---|---|
| A3.4 4-scheduler SM, 64+ GPR/thread RF and multi-scheduler shell | Scale-out follow-up | Bounded opt-in scheduler/RF slice with default-cycle proof and exact corpus |
| G6.2/G6 graphics-v2 umbrella | Umbrella | Split by concrete real-scenario gap; hardware geometry/tessellation decision only after measurement |
| G7.5 kernel/driver ABI, live NVM/update and remaining firmware services | Follow-up after G7.4 | Bounded kernel ABI or NVM/update slice with firmware/RTL/driver tests |
| G5 general-compute breadth without accelerator cores | Umbrella | Concrete storage-image/atomic, RTL BDA or memory-model slice after G5.4.2 |
| G8.3–G8.7 SoC V2 matrix, FPGA trial, CTS subset and release gate | Release umbrella (part external/flow-blocked) | Long-budget SoC/fault/FPGA or clean-tree release slice; CTS requires pinned binary |
| G6.6q.4 production 4 TMUs/SM and shared L0 instruction cache | Follow-up after G6.6q.3 | L0 texture-cache slice merged locally; remaining gap bounded |
| G4.3/G4.4.4 coherent I/O fabric, ATS/PRI across engines and scanout translation | Follow-up after G4.4.3 | Nested PTE walk merged locally; remaining fabric/engine path bounded |
| G6.5j.4 full 4–8 px/cycle ROP throughput and per-fragment atomics | Follow-up after G6.5j.3 | Active wide early-Z/Hi-Z slice lands with measured headroom |
| G6.8/G8 tracked dEQP-VK CTS subset on RTL | External-blocked | Operator supplies pinned `DEQP_VK_BIN` and validation setup |

### 6.4 Batch 12+ Ready-queue promotion pipeline

Batch 11 is active (table §6.2c); when it closes, promote the next bounded
Ready wave from §6.3. Seed candidates:

| Candidate slice | Scenario | Acceptance focus |
|---|---|---|
| A3.4b 64+ GPR/thread physical RF, wave64 or full 4-scheduler SIMD datapaths | Compute scale-out | Bounded opt-in profile with default-cycle proof, exact corpus, loud combinations |
| G6.6q.4c physical four-TMU/SM sampler replication or private-L1I+shared-L0I hierarchy | Textures/materials | Exact cache/requester semantics, contention/coherence evidence, default contracts unchanged |
| G6.6r.6 ASTC HDR RGBA16F float surface or 3D ASTC block footprints | Textures/compressed assets | Byte-exact decoder/RefBackend/RTL differentials, loud unsupported modes |
| G6.2f geometry/tessellation measurement decision or render-pass dependency breadth | Real-time 3D | Concrete bounded RTL/ICD slice after measurement, strict validation + pixels |
| G4.4.4c ATS/PRI page-request transport, scanout translation or hardware A/D | MMU/IO/OS | Fault/ordering matrix, RTL/model evidence, honest unsupported scope |
| G5.xc memory-model scope/ordering semantics or broader storage-image formats | General compute | RefBackend/RTL differentials, negative/loud matrix, no accelerator scope |
| G7.5c kernel-module/DRM transport, BO/VM ioctls or hardware NVM/live-flash model | OS/firmware | Driver/firmware/RTL tests, fault/power-fail matrix, legacy paths unchanged |
| G8.3b SoC fault-injection/board matrix, FPGA feasibility or full gem5 event queue/CTS | Release/architecture | Reproducible clean-tree evidence, honest external/blocker status |

Ready tasks are created only after the previous batch combined verification; each carries
scenario, owned files, acceptance and a free MMIO reservation. Batch agents
run in parallel worktrees with the same no-merge/push, clean-branch and evidence
rules. Batches 11+ repeat until every backlog item is implemented with evidence
or explicitly external-blocked/archived.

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
- **Branch/board workflow:** one branch/worktree per bounded slice; agents
  commit with the required trailer, never merge/push master and leave branches
  clean. The integrator merges sequentially, resolves MMIO/document conflicts,
  runs one combined rebuild + targeted regression, updates `06-verification.md`
  and this roadmap, pushes master and archives Done tasks.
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
| Batch 8 | Done, merged/verified/pushed at `6b2cd79` | A2h protected doorbell/MSI, A3.2 scalar/uniform ALU+export bus, A5d.2 braided graphics/compute overlap, G4.2g.2 128 B L2/compressed backing/policy sideband, G6.6r.2 ASTC breadth |
| Batch 11 | In progress | Active: G6.5j.4b (`ropatom`), G6.6q.4b (`texmmu`), G6.6r.5 (`bcpartial`), G4.4.4b (`mcuio`), G5.xb (`rtlbda`), G7.5b (`fwpwr`), G8.3a (`socv2`), A3.4a (`msched`) |
| Batch 10 | Done, merged/verified/pushed (`2e9c270`, code state `8ad6487`) | G6.5j.4a wide ROP MSAA/Hi-Z pairing, G6.9g.3 dynamic-rendering secondary command buffers, G6.6q.4a shared L0 instruction cache, G6.6r.4 compressed 3D ASTC volumes, G5.xa R32_UINT storage images + atomics, G7.5a kernel/driver ioctl ABI + shim, G4.4.4a cross-engine coherent I/O invalidation/fence broadcast, G8.4.2a timing coherence/write-back model, G8.6a release bundle/manifest hardening; unified default build + 7 targeted RTL rows + host/Python/CTest/benches PASS (docs/06 §9) |
| Batch 9 | Done, merged/verified/pushed (`5fc8694`, code state `c3146e0`) | G8.4.2 timing v5, A2h.2 multi-vector interrupt table, G6.9g.2 multi-subpass/input attachments, A5d.3 two-queue async DMA, G6.5j.3 wide early-Z pairing, G7.4 firmware service split, G4.2g.3 cache-policy hint emission, G5.4.2 runtime descriptor arrays + dynamic offsets, G6.6r.3 four-partition ASTC decode, G4.4.3 nested stage-1 PTE GPA walks, G6.6q.3 shared read-only L0 texture cache; unified default build + 14 targeted RTL rows + host/Python/CTest/benches PASS (docs/06 §9) |

## Legacy, out of product scope

The bring-up accelerator path (legacy matrix instructions, legacy AI kernels,
legacy cooperative-matrix validation) is retained as unmaintained regression
history only. It does not gate this roadmap, is not advertised, and is not
extended. See the historical archive in
[`13-real-gpu-roadmap.md`](13-real-gpu-roadmap.md) for the preserved material.
