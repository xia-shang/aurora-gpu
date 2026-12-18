# Aurora graphics GPU — re-scoped development plan

Status: **normative plan revision (2026-12-12).** This revision narrows the
product from a GPGPU/tensor/LLM target to a **full-featured graphics GPU** in
the desktop-class sense. Vulkan **graphics and general compute** are
in scope; tensor cores/MMA/cooperative matrix and AI/LLM acceleration are not.
The older G0–G8 text in [`13-real-gpu-roadmap.md`](13-real-gpu-roadmap.md)
remains the technique/verification reference; where it conflicts with this
document on product scope, this document wins. The generic modern GPU block
decomposition, gap table and A0–A6 evolution phases are in
[`22-modern-gpu-architecture.md`](22-modern-gpu-architecture.md).

**Snapshot (2026-12-14).** P0 (scope freeze, docs de-tensor, release-gate/CTS
de-tensor) is complete. Merged and verified on master: RTL TMU (RGBA8/sRGB,
BC1-BC5, AISA integer fetch, mips/trilinear, mirror/border, R8/R16/D16/D32
shadow compare with 2x2 PCF, implicit LOD from fragment UV derivatives with
sampler bias and minLod/maxLod clamp, bounded derivative-ratio major-axis
1/2/4-tap anisotropy for `TEX.GRAD` at that LOD), ROP v2
formats/stencil/blend/fast-clear, 1-4 colour attachments (MRT), RTL primitive
assembly/clipping/culling/viewport with strip/fan primitive restart, 2x2 quads,
perspective depth + two varying blocks, bounded fragment derivatives, 1x
early-Z with conservative 8x8 Hi-Z and depth bounds/constant bias/clamp,
fixed-pattern 4x/8x MSAA with exact resolve, dynamic rendering, timestamp
query pools, host buffer device address + bounded storage-buffer descriptor
indexing, indirect draw/indexed-draw/dispatch (bounded count), timeline
semaphores with real CP FENCE acknowledgement, per-context page tables, the
G7.4 MCU nested-IRQ/idle/safe-boot increment, G7.7 compute workgroup-boundary
preemption/restore, L1D v2 (32 KiB, 2-way, sectors, MSHRs), queued gem5
L1/L2/MSHR/DRAM timing v3, and seeded int/FP/memory random differentials.

A tracked dEQP-VK CTS harness exists but has no real run. The two-slot LSU has
flow-through queues (shared_reduce back to 3,066 cycles). In progress:
instanced draws/per-instance vertex fetch and L1I v2. Next: line/point
topologies, geometry staging or a hardware geometry stage, per-sample Hi-Z, dynamic-render resolve/stencil attachments, MSAA derivatives and
full rotated elliptical anisotropy, true multi-queue overlap, RF/shared-memory save and
mid-DRAW preemption, adjacency topologies, a real CTS subset, and P1
SM/memory scale-out. The checked-in default remains 1 CU x 2 warps.

## 1. Product scope

**Target:** an SoC-integrated, UMA, open graphics GPU that runs real Vulkan 1.3
graphics applications, with multi-process contexts and preemption, and that also
executes general Vulkan compute (buffer/image/SSBO/atomic work). Headless first;
a display/DDX driver remains out of scope.

**In scope (v1 graphics GPU):**

- Full immediate-mode graphics pipeline in RTL: primitive assembly
  (lists/strips/fans, index fetch), culling, guard-band + near/far clipping,
  provoking-vertex rules, perspective divide/viewport transform.
- Vulkan raster rules: top-left fill, 2×2 quads, perspective-correct
  interpolation, scissor, sample coverage.
- Depth/stencil: early-Z, Hi-Z, depth bounds, stencil ops.
- ROP: 32-bit depth + 8-bit stencil, 64-bit color targets, sRGB, blend modes,
  write masks, fast clear, 4×/8× MSAA and resolve.
- Texture: mipmaps/LOD/trilinear, clamp/repeat/mirror/border, sRGB, integer and
  depth formats, shadow compare, bounded anisotropy, BC/ASTC decompression, texture
  cache.
- Vulkan 1.3 core subset: dynamic rendering/render passes, synchronization2,
  timeline semaphores, descriptor indexing, buffer device address,
  maintenance4, copy-commands2, shader integer dot product only where used by
  general compute/graphics (not tensor paths).
- General Vulkan compute: storage buffers/images, atomics, shared memory,
  barriers, 64-bit integer/float where required, compute/graphics interop.
- Front-end: RISC-V GSP-class firmware, multi-ring CP, per-process
  contexts/ASID/VMID, context save/restore, boundary-first preemption,
  per-context reset/fault records, driver/kernel-shim ABI.
- Memory/UMA: L2 with sets/sectors/ECC, memory controller model, I/O-coherent
  handoff, shared GPU MMU/PASID, UMA boot.
- Verification: V0–V5, calibrated timing, tracked dEQP-VK **graphics+compute**
  subset, FPGA/emulation trial, release gate.

**Explicit non-goals (this program):**

- Tensor cores, `MMA.*`, `VK_KHR_cooperative_matrix`, FP8/TF32/INT4 tensor
  formats and AI/LLM kernels as product features or roadmap drivers.
- Ray tracing, mesh/task shaders, video encode/decode, machine-learning
  acceleration libraries.
- Discrete PCIe/VRAM cards, multi-GPU, chiplets, Windows display drivers.
- Full Vulkan CTS conformance; a tracked graphics+compute subset is the target.

**Legacy policy.** The tree already contains MMA/cooperative-matrix/LLM code,
tests and docs. They may remain as **legacy/unmaintained regression assets** and
must not be advertised, must not gate the graphics roadmap, and must not appear
as required product features. New work does not extend them. A later cleanup
may delete the dead paths; until then, docs label them "legacy, out of scope".

## 2. Target architecture (v1)

| Block | Target |
|---|---|
| SMs/CUs | 4 CUs, 4 sub-partition schedulers each, 16 resident warps/SM, 32 lanes |
| Register file | 64+ regs/thread, banked 256 KiB/SM class, uniform file, operand collector |
| Issue/scoreboard | GTO/loose-RR, per-warp scoreboard, multiple outstanding memory, mask-stack divergence |
| L1 | 32–64 KiB, 128 B lines/32 B sectors, set-associative, MSHRs, hit-under-miss; L1I |
| L2 | sliced/hashed, 64 B lines, set-associative, MSHRs, write-back, ECC, zero/constant compression, memory controller |
| MMU/IOMMU | shared GPU MMU, per-process page tables, PASID/ASID, I-fetch, shootdown; RISC-V IOMMU for device engines |
| Graphics | full PA/clip/cull; top-left/quads; early-Z/Hi-Z; stencil; ROP v2; 4×/8× MSAA; 4 TMUs/SM |
| Front-end | GSP firmware, 4+ rings, contexts, preemption, per-context reset, power/clock gating |
| Software | LLVM-only AISA compiler; Vulkan 1.3 graphics+compute ICD; libaurora contexts/VM/queues/fences |

## 3. Workstreams and file ownership

Parallel work is organized by ownership so agents do not edit the same files:

| Workstream | Owner files | Scope |
|---|---|---|
| **W1 SM** | `SIMTCore.scala`, `Scheduler.scala`, `ALU/FPU`, `ComputeUnit.scala`, `Config.scala` | RF/schedulers/collector, LSU/L1, divergence, PMU |
| **W2 Memory** | `L2.scala`, `MMU.scala`, `MmuArbiter.scala`, `Memory.scala`, `AuroraTop.scala` memory paths, `SoC.scala` | slices/ECC/controller, MMU/PASID, UMA, coherence handoff |
| **W3 Fixed-function graphics** | `DrawEngine.scala`, `Rasterizer.scala`, `ROP.scala`, graphics MMIO | PA/clip/cull, raster rules/quads, early-Z, ROP/MSAA |
| **W4 Texture** | `TextureUnit.scala`, `TmuGen.scala`, TMU CSRs, `tests/tmu`, `tests/run_tex_sim.py` | mips/LOD/sRGB/formats/filters/4 TMUs |
| **W5 Vulkan/compiler** | `sw/vulkan/llvm`, `src/aisa.cpp`, `src/icd`, `tests`, `sw/aurora_asm` | Vulkan 1.3 graphics+compute subset, CTS harness, general compute, no tensor |
| **W6 Front-end/driver** | `CommandProcessor.scala`, `GpuMcu.scala`, `sw/gpu-fw`, `sw/soc`, `sw/libaurora` | contexts, preemption, reset, firmware, driver ABI |
| **W7 Verification** | `tests/`, `scripts/`, `thirdparty/aurora-gem5`, docs/14 | V0–V5, litmus, random differentials, timing, CTS, FPGA, release |

Cross-cutting edits to `AuroraTop.scala`, `BlockIO.scala`, `Host.scala` and
`docs/13` are serialized by the integrator (main session) and merged after the
owning workstream lands.

## 4. Phases and gates

### P0 — Scope freeze and de-tensor (now)

- Re-scope docs (`00`, `07`, `13`, `14`, README, `05`, `12`) and the board:
  remove tensor/LLM/MMA from goals and required phases; label legacy code.
- Ensure unsupported tensor/cooperative-matrix API features fail loudly.
- Gate: a claim-word grep shows no product claim for tensor/LLM; board reflects
  the graphics plan.

### P1 — Memory and SM foundations (critical path)

- W1: RF/4-scheduler/collector, LSU v2/MSHR, L1 v2.
- W2: L2 compression/slices/controller (32 B sectors + SECDED ECC landed);
  shared MMU/PASID; UMA.
- Gate: compute/graphics regression on RTL, litmus on gem5+RTL, timing model
  direction check; no host-only shortcuts.

### P2 — Fixed-function graphics v2

- W3: PA/clip/cull/provoking vertex; top-left/quads/perspective/scissor;
  early-Z/Hi-Z/stencil; ROP v2; 4×/8× MSAA + resolve.
- W4: mips/LOD/trilinear/sRGB/formats/anisotropy/BC-ASTC.
- Gate: pixel-exact triangle/cube/textured/MSAA/stencil demos on RTL across
  formats/blends/sample counts; CTS graphics subset grows.

### P3 — Front-end, contexts, preemption, driver

- W6: GSP firmware, multi-ring contexts/ASID/VMID, save/restore, preemption
  latency, per-context reset, driver/VM/queue/fence ABI.
- Gate: multi-process isolation, bounded preemption, reset recovery, gem5
  full-system context test.

### P4 — Vulkan 1.3 graphics+compute conformance

- W5: dynamic rendering, sync2, timeline semaphores, descriptor indexing, BDA,
  compute/SSBO/atomics, robust feature validation; tracked dEQP-VK graphics+
  compute subset with expected-failure list.
- Gate: tracked subset passes; validation errors are failures; unsupported
  features fail loudly; no host-only graphics/compute claim.

### P5 — Verification, FPGA, release

- W7: V0/V1 closure (formal/constrained-random/coverage), V2 SoC workload/fault/
  soak matrix, V3 calibrated timing (L2/MSHR/DRAM), V4 FPGA trial, V5 CTS/LLM
  removed, release gate from a clean tree.
- Gate: every P0–P4 gate re-runs green; no toy failure in §6 of docs/13 for the
  supported graphics path; evidence bundle.

## 5. Parallel execution map

```
P0 scope/docs ──┬─► W1 SM ───────┐
                ├─► W2 memory ───┼─► P2 graphics ──► P4 Vulkan ──► P5 release
                └─► W6 front-end ┘        ▲
W3 graphics ──────────────────────────────┤
W4 texture ───────────────────────────────┘
W5 compiler/general compute ──────────────────────────────►
W7 verification runs beside every phase; V5 closes after P4.
```

Safe parallel bundles:

1. **W1 + W2** can overlap if W1 owns `SIMTCore/ComputeUnit` and W2 owns
   `L2/MMU/Memory`; both touch `AuroraTop`, so the integrator merges.
2. **W3 + W4** can overlap (PA/raster/ROP vs TMU/tests/tmu).
3. **W5 + W6** can overlap (Vulkan/compiler vs CP/firmware/libaurora).
4. **W7** runs continuously; do not block on feature phases.

## 6. Current baseline vs target (graphics-relevant)

- RTL triangle/cube and a real RTL TMU (LOD 0 RGBA8, nearest/bilinear,
  clamp/repeat) run through the ICD; no top-left rule, 2×2 quads,
  perspective-correct interpolation, culling, far/near clip, early-Z, RTL MSAA,
  geometry, stencil, sRGB or mipmaps yet.
- Vulkan ICD: compute + headless graphics subset, dynamic rendering/sync2,
  timeline semaphores (host + CP-fence RTL signal path), descriptor indexing
  and BDA partly shipped; no CTS result.  **G6.7 geometry staging** is the
  documented compute-based path ([`geometry-staging.md`](geometry-staging.md)):
  a compute shader expands control data into device vertex/index buffers and a
  normal draw consumes them; there is no hardware GS/TS and
  `geometryShader`/`tessellationShader` remain false/unadvertised.
- 1 CU × 2 warps in the checked-in model; target 4 CUs × 4 schedulers × 16
  warps; RF/L1/L2/MSHR/slices/ECC/UMA/contexts remain.
- Tensor/MMA/cooperative-matrix/LLM paths exist as legacy; out of scope.

## 7. Immediate board slices

- G6.1 primitive assembly/clipping; G6.2 rasterizer v2; G6.4 ROP v2; G6.5 RTL
  MSAA; G6.6c TMU mips/formats; G6.6d 4 TMUs; G6.7 compute-based geometry
  staging (`geometry_staging_host`/`geometry_staging_rtl`, contract in
  [`geometry-staging.md`](geometry-staging.md); no hardware GS/TS, features
  stay false); G6.8 Vulkan graphics subset.
- G3.2 4-scheduler/RF/collector; G3.4/G3.5 LSU/L1 v2.
- G4.2b L2 ECC/sectors/controller; G4.3 coherence; G4.4c shared MMU/PASID;
  G4.6 UMA.
- G7.2/G7.3 contexts/preemption; G7.5 driver ABI (running).
- G8.3 V2 matrix; G8.4 timing; G8.5 FPGA; G8.6 CTS; G8.7 release.

## 8. Evidence rules

The evidence rules in [`14-verification-plan.md`](14-verification-plan.md) and
docs/13 §8 still apply: revision, configuration, exact command, seed/iterations,
pass criterion, artifact path; a skip is not a pass. Graphics claims must name
an RTL command and a pixel/reference comparison. General-compute claims must
name a workload and counters. Tensor/LLM results are not product evidence.

## 9. v1 graphics gap matrix (must-have)

| # | Area | Current | Acceptance evidence |
|---|---|---|---|
| M1 | Indexed primitive assembly, lists/strips/fans, culling, guard-band + near/far clip, provoking vertex, perspective/viewport in RTL | RTL lists/strips/fans/points/lines + four adjacency topologies + UINT16/UINT32 `vkCmdDrawIndexed`, indexed strip/fan/adjacency-strip primitive restart; adjacency without a geometry/tessellation stage | `assembler_rtl` list/strip/fan/point/line/adjacency/indexed/restart differential + `indexed_rtl`/`primitives_rtl`/`adjacency_rtl` byte-exact pixel tests + negative index/type/range/restart/cull/MSAA matrix |
| M2 | Top-left fill, 2×2 quads, perspective-correct barycentrics, scissor in RTL | Edge functions at pixel centres only | Shared-edge owned-once test, random corpus vs reference, quad/derivative tests |
| M3 | Early-Z/Hi-Z, depth bounds/bias/clamp | 1× stencil-aware early-Z (invariant stencil) + multi-level 8×8/16×16/32×32 Hi-Z + inclusive bounds/constant bias/clamp landed; per-sample MSAA Hi-Z and EQUAL/NOTEQUAL/NEVER depth early-Z open | `earlyz_rtl`/`hiz_rtl`/`earlyz_stencil_rtl`/`hiz_multi_rtl` byte-exact colour+depth; conservative tile differential; loud rejection matrix |
| M4 | Stencil + D24S8/D32S8 and stencil ops | No stencil; D32 only | Per-op TB + stencil CTS subset |
| M5 | ROP v2: 64-bit colour, sRGB, full blend factors, logic op, MRT, write masks, fast clear | 24-bit depth, RGBA8 replace, 3 blends | Format × blend matrix exact vs reference |
| M6 | 4× MSAA on RTL + resolve; 8× important | Host 4× only; RTL rejects 4× | RTL 4× sample/coverage/depth/resolve pixel tests |
| M7 | Mips/LOD/trilinear, sRGB, wrap mirror/border, format matrix, cube/array/3D, BC1–BC7, ASTC, 4 TMUs/SM | RGBA8/BC1–BC5 + bounded ASTC LDR 4x4/6x6/8x8, mips/LOD/trilinear, sRGB, shadow/compare/integer, 1 TMU/CU | TMU format/filter/LOD matrix, mip-chain, BC and ASTC decode differentials, ASTC copy/transfer/negative matrix; 4 TMUs/SM open |
| M8 | Render pass + dynamic rendering, MRT/subpasses, input attachments, maintenance4, copyCommands2 | 1–4 colour + optional depth on render pass and dynamic rendering (MRT + 4×/8× RGBA8 MSAA MRT); one subpass; dynamic resolve/stencil/combined depth-stencil open | `vkCmdBeginRendering`/MRT/subpass tests |
| M9 | Descriptor indexing: arrays, update-after-bind, dynamic offsets, partially bound | `descriptorCount==1` | CTS descriptor-indexing subset |
| M10 | Buffer device address | Not advertised | CTS BDA subset |
| M11 | Multiple queues/contexts, async compute/transfer, queue ownership | One queue, synchronous submit | Multi-queue + context-isolation tests |
| M12 | Robust access, null descriptors, image robustness | Core feature false; backend bounds-checks | CTS robustness subset + feature query |
| M13 | Query/timestamp/occlusion/pipeline-statistics pools | 64-bit timestamps (CP `TIMESTAMP`/host clock) and bounded occlusion queries (CP `QUERY_BEGIN`/`QUERY_END` + ROP 64-bit counter, exact fragment/sample counts); pipeline-statistics rejected | Query pool tests, timestamp monotonicity, occlusion counts and validation |
| M14 | Real synchronization/memory model/barriers | Host-synchronous; RTL `MEMBAR` no-op | Litmus on RTL, barrier/event tests |
| M15 | Shader breadth: `FragCoord`, `FrontFacing`, flat/integer varyings, matrices, GLSL.std.450, `OpSwitch`, functions, storage images, atomics, 64-bit ALU, specialization constants, `discard` | Rejected by compiler | Per-feature compile+execute + CTS shader subset |
| M16 | Instancing, multiple vertex bindings, integer formats, dynamic state | No instancing; float only; static | Instanced draw + dynamic-state tests |
| M17 | Indirect draw/dispatch, multi-draw indirect, instancing | Core `vkCmdDrawIndirect`/`vkCmdDrawIndexedIndirect`/`vkCmdDispatchIndirect` + bounded `VK_KHR_draw_indirect_count`; maxDrawIndirectCount=64; instanceCount/firstInstance with divisor 1..32 and gl_InstanceIndex (backend cap 64 instances) | `indirect_host`/`indirect_compute_host` direct-vs-indirect differential, negative matrix, `indirect_rtl` and `instancing_rtl` RefBackend/RTL byte-exact |
| M18 | Correct format/limit feature queries | Partial; core features false | Format-property matrix test |
| M19 | Multi-process contexts/ASID/VMID, preemption, reset | Partial CP contexts/watchdog + compute workgroup-boundary preempt/restore (G7.7); no RF/mid-DRAW save/restore | Isolation, bounded preemption, reset recovery |
| M20 | Graphics/ROP/TMU calibrated timing and counters | Functional counters only | V3 report per RTL revision |

## 10. Parallel conflict rules

- **W3 graphics and W4 texture are disjoint**: Rasterizer/ROP/PA vs
  `TextureUnit`/`tests/tmu`.
- **W1 SM and W2 memory both touch `AuroraTop`**: keep the owners separate and
  let the integrator merge; never run two agents on `SIMTCore` at once.
- **W5 Vulkan and W6 front-end are disjoint** (ICD/compiler vs CP/firmware),
  except `icd.cpp`: one W5 agent owns it at a time.
- **W7 owns scripts/tests except `tests/tmu`**, which stays with W4.
- Cross-cutting `AuroraTop`, `BlockIO`, `Host`, `Config` and the product docs
  are integrator-owned.
- Every slice must name its owned files and run the existing graphics +
  compute regression before merge; no host-only graphics/compute claim.

