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
- **Verified pushed baseline:** combined batch 8 on origin master `6b2cd79`
  (A2h doorbell/MSI, A3.2 scalar/uniform ALU + export bus, A5d.2 braided
  graphics/compute overlap, G4.2g.2 128 B L2/compressed backing/policy
  sideband, G6.6r.2 ASTC breadth). Local master also contains batch-9 merges
  `G8.4.2 timing v5` (`46f93e2`), `A2h.2 multi-vector interrupt table`
  (`8eafe16`), `G6.9g.2 multi-subpass/input attachments` (`f253629`),
  `A5d.3 two-queue async DMA` (`7a31968`), `G6.5j.3 wide early-Z pairing`
  (`59c9080`), `G7.4 firmware service split` (`168a7be`) and
  `G4.2g.3 cache-policy hint emission` (`00cf2a4`) and
  `G5.4.2 descriptor-indexing/robustness breadth` (`9544910`) and
  `G6.6r.3 four-partition ASTC decode` (`d9ca9fb`) and
  `G4.4.3 nested stage-1 PTE GPA walks` (`1033a59`), pending combined batch-9
  verification and push.
- **Board:** Backlog 9 / Ready 0 / In progress 1 / Review 10 / Done 74.
- **Verification snapshot:** Python **795 tests / 5 skipped**; configured
  Vulkan CTest **195 rows / 120 `SKIP_RETURN_CODE` properties**; clean host
  CTest `-E 'sim|rtl'` **68 rows (67 passed + `cts_deqp_api` skipped)**;
  merged-local default build ABI `L2 275 / GpuMcu 240 / CP 439 / ROP 134 / CU 238`.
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

| Pillar | Verified foundation | Active/review batch 9 | Remaining roadmap / backlog |
|---|---|---|---|
| Front-end, queues, overlap, firmware | CP rings/contexts, A1c engine classes/WAIT_OTHER, firmware scheduler/kernel ring, A2c–A2h queue/completion/doorbell/MSI, A5b/A5c COPY/FILL, A5d async DMA, A5d.2 braided graphics/compute overlap | Review: G7.4 firmware service split (`fwsvc`), A2h.2 multi-vector interrupt table (`msix2`), A5d.3 two-queue async DMA (`dmaq2`) (merged local) | G7.5 kernel/driver ABI, live NVM/update boundaries, full multi-queue/protected MSI ecosystem; hardware completion-ring breadth |
| Shader cluster / CU / RF | Banked RF/operand collector, A3.2 opt-in scalar/uniform ALU + 16-record export bus, scalar 64-bit, bounded 128-bit global memory, wave32 subgroup, divergence/scoreboard/scheduler benches | — (A3.4 backlog) | A3.4 4-scheduler SM, 64+ GPR/thread RF, wave64 and full scalar/uniform scheduler split |
| Memory/cache/controller | L1D/L1I v2 32 KiB 2-way + MSHR/sectors, L2 1/2/4/8/16 slices, banked/pipelined/QoS, ECC scrub, compression, MEMCTL controller, opt-in 128 B L2/compressed backing/policy sideband | Review: G4.2g.3 cache-policy hint emission (`policyhints`, merged local) | Coherent I/O fabric, full multi-outstanding DRAM protocol, L1 128 B lines, in-instruction policy breadth |
| MMU / IOMMU / virtualization | Per-CU Sv39, CP-VM, shared GPU MMU/TLB/PWC, device IOMMU, graphics two-stage `TS_MMU_*`, bounded DTLB invalidation `DTLB_*` | Review: G4.4.3 nested stage-1 PTE GPA walks (`nestedmmu`, merged local) | G4.3/G4.4.4 coherent fabric/ATS-PRI across engines, scanout translation, MCU IOMMU unification, hardware A/D, PCIe-class page-request path |
| Graphics fixed-function / ROP / render pass | PA/clip/cull, top-left/quads, interpolated varyings, early-Z/Hi-Z, 4×/8× MSAA, depth/stencil resolves, dynamic rendering, G6.9g secondary buffers, G6.5j opt-in pair/quad 1× ROP | Review: G6.9g.2 multi-subpass/preserve/input attachments (`rpsub2`); G6.5j.3 wide ROP early-Z/Hi-Z continuation (`ropez2`) (both merged local) | G6.5j.4 full 4–8 px/cycle throughput/per-fragment atomics, dependency/attachment breadth, geometry/tessellation decision only after measurement |
| Textures / TMU / compression | RGBA8/BC1–BC5, all-14 standard ASTC LDR, G6.6r.2 1..3 partitions/8 non-standard footprints/HDR-profile-to-UNORM8/partial copies, arrays/cube/3D, anisotropy/shadow compare, shared cross-CU L1T, four-slice requester contexts | Active: G6.6q.3 shared read-only L0 texture cache (`tmult0`); Review: G6.6r.3 four-partition ASTC decode (`astc3`, merged local) | G6.6q.4 physical 4 TMUs/SM + shared L0 instruction cache, MMU-translated texture addresses, compressed-volume/remaining HDR breadth |
| Vulkan compiler / ICD / general compute | LLVM SPIR-V→AISA pipeline, graphics+compute ICD, dynamic rendering/query/sync2/timeline, copy_commands2, G6.9g, G5.4 robust access/null descriptors + fixed image arrays, scalar64, subgroup, storage images | Review: G5.4.2 descriptor-indexing/robustness breadth (`g542desc`, merged local) | G5 umbrella storage-image format/atomic breadth, RTL BDA path, memory-model scope semantics, broader shader/conformance breadth |
| Timing / verification / release | Offline analytical v3/v4 + structural event hierarchy v5 (`G8.4.2` merged local/review), host/configured CTest/Python, standalone benches, release gate, tracked CTS harness | Review: G8.4.2 timing v5 (`timingv5`) | Full gem5 event-queue/coherence integration, external-blocked dEQP-VK CTS subset, SoC V2 matrix, FPGA trial, release bundle hardening |

## 4. Whole-project phase plan

These phases are the single project-level plan; subsystem detail is in the
architecture reference, not a second roadmap.

| Phase | Goal | Current state | Exit criteria / next gate |
|---|---|---|---|
| **P0 Scope & documentation freeze** | Freeze graphics+general-compute product scope, clean-room rules, de-legacy product docs | Done | Product scope stable; no vendor or accelerator product claims |
| **P1 Foundation: memory, MMU, SM, CPU/SoC** | Real cache hierarchy, controller, MMU/IOMMU, banked RF, dispatch, SoC/UMA | Largely landed through batch 8; active G6.6q.3, review G4.2g.3/G4.4.3/G5.4.2 | Nested translation, policy hints, descriptor breadth, coherent fabric/ATS-PRI/scanout backlog |
| **P2 Fixed-function graphics v2** | RTL PA/raster/early-Z/Hi-Z/ROP/MSAA/render-pass/TMU/compression breadth | Landed core through batch 8; review G6.9g.2/G6.5j.3/G6.6r.3 | Multi-subpass/input attachments, wide early-Z/throughput/atomics, ASTC continuation, geometry decision |
| **P3 Front-end, contexts, firmware, driver** | Real queues/engines/firmware services/interrupts/DMA/preemption/OS ABI | Landed A1/A2/A5 layers; review G7.4/A2h.2/A5d.3 | Firmware service split, multi-vector interrupts, multi-ring DMA, kernel/driver ABI and NVM boundaries |
| **P4 Vulkan 1.3 graphics+compute conformance** | Feature-complete supported subset, validation/negative matrices, descriptor/shader breadth, tracked CTS | Broad bounded subset, no CTS result; review G5.4.2/G6.9g.2/G6.6r.3 | Close bounded gaps, verify every advertised feature on the real RTL/ICD path, run pinned CTS subset |
| **P5 Verification, timing, release** | Reproducible release gate, structural timing/cycle model, SoC/FPGA flow, honest conformance | v3/v4/v5 offline models and release gate; G8.4.2 in review | Full event/coherence timing integration, clean-tree release bundle, SoC/FPGA evidence where available |

## 5. Scenario-driven workstreams and current queue

| Scenario | Representative workloads | Active/review batch 9 | Verified foundation | Backlog / next split |
|---|---|---|---|---|
| Real-time 3D rendering | Engine frames, materials, shadows, MSAA, UI compositing | Review: G6.9g.2 multi-subpass/input attachments (`rpsub2`); G6.5j.3 wide ROP early-Z/Hi-Z (`ropez2`) (both merged local) | G6.9g secondary buffers, G6.5j pair/quad 1× ROP, A3.2 scalar/export, MSAA/early-Z/Hi-Z/varying/resolve breadth | G6.5j.4 full 4–8 px/cycle throughput/atomics; A3.4 scale-out; geometry/state breadth |
| Textures, materials, shadowed scenes | Mip/trilinear/anisotropy, cube/array/3D shadows, compressed assets, alpha-to-coverage | Active: G6.6q.3 shared read-only L0 texture cache (`tmult0`); Review: G6.6r.3 ASTC continuation (`astc3`, merged local) | G6.6r.2 ASTC breadth/partial copies, all-14 LDR, shared L1T, four-slice requesters, volume/cube/anisotropy/shadow compare | G6.6q.4 physical 4 TMUs/SM + shared L0 instruction cache; remaining HDR/compressed-volume breadth |
| General Vulkan compute | Post-processing, blur/tonemap, particle/physics, storage-image/atomic workloads | Review: G5.4.2 descriptor-indexing/robustness (`g542desc`, merged local) | G5.4 robust access/null + fixed image arrays, scalar64/`shaderInt64`, 128-bit vectors, subgroup, storage images, A5d.2 overlap | G5 umbrella storage-image/atomic breadth, RTL BDA, memory-model scopes; A3.4 scale-out |
| Asset streaming & memory-bound | Uploads/mip copies, staging, cache/DRAM-bound kernels | Review: A5d.3 two-queue async DMA (`dmaq2`), G4.2g.3 policy-hint emission (`policyhints`), G4.4.3 nested PTE walks (`nestedmmu`) (merged local) | G4.2g.2 128 B L2/backing/sideband, MEMCTL, ECC/policy, A5d DMA, two-stage/DTLB | G4.3/G4.4.4 coherent fabric/ATS-PRI/scanout/MCU IOMMU; full DRAM protocol |
| Multi-process, virtualization, OS | Multiple contexts/apps, isolation, doorbells/interrupts, preemption | Review: A2h.2 multi-vector interrupt table (`msix2`), G7.4 firmware service split (`fwsvc`) (merged local) | A2h doorbell/MSI, DTLB invalidation, CP/GPU VM, shared MMU/PWC, firmware scheduler/kernel ring, A5d.2 overlap | G7.5 kernel/driver ABI, NVM/live-update, full protected MSI-X/fabric ecosystem |
| Architecture prediction & release | Regression prediction, calibration, conformance/release evidence | Review: G8.4.2 structural event-hierarchy timing v5 (`timingv5`, merged local) | Offline v3/v4/v5 models, release gate, tracked CTS harness SKIP, host/configured suites | Full gem5 event-queue/coherence integration, pinned CTS subset (external), SoC V2/FPGA/release bundle |

## 6. Board state, active batch and next batch

### 6.1 Board columns

| Column | Count | Meaning |
|---|---|---|
| Backlog | 9 | Umbrella/follow-up/external-blocked work; split before launch |
| Ready | 0 | No unlaunched bounded slice; batch 9 wave is in progress/review |
| In progress | 1 | Active batch-9 worktree |
| Review | 10 | G8.4.2 timing v5, A2h.2 multi-vector interrupt table, G6.9g.2 multi-subpass/input attachments, A5d.3 two-queue async DMA, G6.5j.3 wide early-Z pairing, G7.4 firmware service split, G4.2g.3 cache-policy hint emission, G5.4.2 descriptor-indexing/robustness breadth, G6.6r.3 four-partition ASTC decode and G4.4.3 nested stage-1 PTE GPA walks merged locally, awaiting batch-9 combined verification/push |
| Done | 74 | Merged, combined-verified, documented and pushed |

### 6.2 Batch 9 active/review queue

| Task | Branch / worktree | Status | MMIO reservation |
|---|---|---|---|
| G5.4.2 descriptor-indexing/robustness breadth | `feature/g542desc` / `g542desc` | Review (merged local) | none |
| G4.4.3 nested two-stage stage-1 PTE GPA walks | `feature/nestedmmu` / `nestedmmu` | Review (merged local) | none |
| G6.6q.3 shared read-only L0 texture cache | `feature/tmult0` / `tmult0` | In progress | `0x2600..0x265f` (if needed) |
| G6.5j.3 wide ROP early-Z/Hi-Z continuation | `feature/ropez2` / `ropez2` | Review (merged local) | `0x2660..0x26bf` |
| G8.4.2 structural cache/event timing v5 | `feature/timingv5` / `timingv5` | Review (merged local) | none |
| A2h.2 multi-vector message-interrupt table | `feature/msix2` / `msix2` | Review (merged local) | `0x26c0..0x271f` (if needed) |
| G6.9g.2 multi-subpass and input attachments | `feature/rpsub2` / `rpsub2` | Review (merged local) | `0x2720..0x277f` (if needed) |
| G7.4 firmware service split breadth | `feature/fwsvc` / `fwsvc` | Review (merged local) | `0x2780..0x27df` |
| A5d.3 two-queue async DMA breadth | `feature/dmaq2` / `dmaq2` | Review (merged local) | `0x27e0..0x283f` |
| G6.6r.3 ASTC 4-partition/float-surface breadth | `feature/astc3` / `astc3` | Review (merged local) | none |
| G4.2g.3 cache-policy hint emission breadth | `feature/policyhints` / `policyhints` | Review (merged local) | `0x28a0..0x28c3` |

### 6.3 Backlog (9 items)

| Backlog item | Type | Promotion trigger |
|---|---|---|
| A3.4 4-scheduler SM, 64+ GPR/thread RF and multi-scheduler shell | Scale-out follow-up | Bounded opt-in scheduler/RF slice with default-cycle proof and exact corpus |
| G6.2/G6 graphics-v2 umbrella | Umbrella | Split by concrete real-scenario gap; hardware geometry/tessellation decision only after measurement |
| G7.5 kernel/driver ABI, live NVM/update and remaining firmware services | Follow-up after G7.4 | Bounded kernel ABI or NVM/update slice with firmware/RTL/driver tests |
| G5 general-compute breadth without accelerator cores | Umbrella | Concrete storage-image/atomic, RTL BDA or memory-model slice after G5.4.2 |
| G8.3–G8.7 SoC V2 matrix, FPGA trial, CTS subset and release gate | Release umbrella (part external/flow-blocked) | Long-budget SoC/fault/FPGA or clean-tree release slice; CTS requires pinned binary |
| G6.6q.4 production 4 TMUs/SM and shared L0 instruction cache | Follow-up after G6.6q.3 | Active L0 texture-cache slice lands and remaining gap is bounded |
| G4.3/G4.4.4 coherent I/O fabric, ATS/PRI across engines and scanout translation | Follow-up after G4.4.3 | Nested PTE walk merged locally; remaining fabric/engine path bounded |
| G6.5j.4 full 4–8 px/cycle ROP throughput and per-fragment atomics | Follow-up after G6.5j.3 | Active wide early-Z/Hi-Z slice lands with measured headroom |
| G6.8/G8 tracked dEQP-VK CTS subset on RTL | External-blocked | Operator supplies pinned `DEQP_VK_BIN` and validation setup |

### 6.4 Batch 10 Ready-queue promotion pipeline

When batch 9 closes (all 11 slices merged, one unified rebuild/targeted
regression, docs/06 evidence and push complete), promote the next bounded Ready
wave from §6.3. Seed candidates:

| Candidate slice | Scenario | Acceptance focus |
|---|---|---|
| G6.6q.4a physical four-TMU/SM or coherent shared L0 instruction-cache increment | Textures/materials | Exact cache/requester semantics, measured contention/coherence, loud unsupported modes, default contracts unchanged |
| G6.5j.4a bounded per-fragment atomics or wide MSAA/MRT pairing | Real-time 3D | Byte-exact serial equivalence, hazard/ordering matrix, measured speedup and fallback |
| G5.xa storage-image format/atomic breadth or RTL BDA path | General compute | Feature/query/validation matrix, RefBackend/RTL differentials, explicit loud gaps |
| G7.5a kernel/driver ioctl ABI or live NVM/update boundary | Multi-process/OS | Firmware/driver/RTL tests, fault/power-fail matrix, legacy paths/cycles unchanged |
| G8.4.2a partial gem5 event-queue/coherence integration or release-bundle hardening | Architecture/release | Reproducible structural validation, clean-tree manifest, honest non-full-engine scope |
| G6.9g.3 render-pass dependency/attachment breadth or bounded geometry/state slice | Real-time 3D | Strict Vulkan validation + RefBackend/RTL pixels, unsupported forms loud |

Ready tasks are created only after batch-9 combined verification; each carries
scenario, owned files, acceptance and a free MMIO reservation. Batch-10 agents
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
| Batch 9 | In progress (merged locally, combined verification pending) | Local merges: G8.4.2 timing v5 (`46f93e2`), A2h.2 multi-vector interrupt table (`8eafe16`), G6.9g.2 multi-subpass/input attachments (`f253629`), A5d.3 two-queue async DMA (`7a31968`), G6.5j.3 wide early-Z pairing (`59c9080`), G7.4 firmware service split (`168a7be`), G4.2g.3 cache-policy hint emission (`00cf2a4`), G5.4.2 descriptor-indexing/robustness breadth (`9544910`), G6.6r.3 four-partition ASTC decode (`d9ca9fb`), G4.4.3 nested stage-1 PTE GPA walks (`1033a59`); active branch: G6.6q.3 |

## Legacy, out of product scope

The bring-up accelerator path (legacy matrix instructions, legacy AI kernels,
legacy cooperative-matrix validation) is retained as unmaintained regression
history only. It does not gate this roadmap, is not advertised, and is not
extended. See the historical archive in
[`13-real-gpu-roadmap.md`](13-real-gpu-roadmap.md) for the preserved material.
