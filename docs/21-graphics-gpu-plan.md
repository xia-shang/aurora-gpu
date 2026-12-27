# Aurora GPU — Graphics product scope and gap matrix

Status: **product-scope specification** (non-roadmap). The single live
whole-project roadmap, phase status, board state, active/review queue, backlog
and batch plan are maintained only in
[`07-roadmap.md`](07-roadmap.md). Verification evidence is in
[`06-verification.md`](06-verification.md) and
[`14-verification-plan.md`](14-verification-plan.md); the architecture
reference is [`22-modern-gpu-architecture.md`](22-modern-gpu-architecture.md);
the historical technique/G0–G8 archive is
[`13-real-gpu-roadmap.md`](13-real-gpu-roadmap.md).

This document defines product scope, target architecture, workstreams, product
gates, baseline-vs-target gap matrix, evidence rules and parallel conflict
rules. Do not duplicate live roadmap/board snapshots here.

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
| L1 | 32–64 KiB, 128 B lines/32 B sectors, set-associative, MSHRs, hit-under-miss; opt-in bounded 64 B-ABI sector-fill MSHRs landed (G3.5d); L1I |
| L2 | sliced/hashed, 64 B lines by default, set-associative, MSHRs, write-back, ECC, zero/constant compression, memory controller (G4.2g opt-in bounded open-row/refresh/aging profile landed; opt-in serial 128 B line/write-back over two 64 B beats, 8-entry compressed backing sidecar and per-request cache-policy sideband landed in G4.2g.2 with unsupported combinations loudly rejected; full multi-outstanding DRAM protocol/unbounded reorder and L1 128 B lines open) |
| MMU/IOMMU | shared GPU MMU, per-process page tables, PASID/ASID, I-fetch, shootdown; RISC-V IOMMU for device engines |
| Graphics | full PA/clip/cull; top-left/quads; early-Z/Hi-Z; stencil; ROP v2; 4×/8× MSAA; 4 TMUs/SM |
| Front-end | GSP firmware, 4+ rings, contexts, preemption, per-context reset, power/clock gating |
| Software | LLVM-only AISA compiler; Vulkan 1.3 graphics+compute ICD; libaurora contexts/VM/queues/fences |

## 3. Workstreams and file ownership

Parallel work is organized by ownership so agents do not edit the same files:

| Workstream | Owner files | Scope |
|---|---|---|
| **W1 SM** | `SIMTCore.scala`, `Scheduler.scala`, `ALU/FPU`, `ComputeUnit.scala`, `Config.scala` | RF/schedulers/collector, LSU/L1, divergence, PMU |
| **W2 Memory** | `L2.scala`, `MemController.scala`, `MMU.scala`, `MmuArbiter.scala`, `Memory.scala`, `AuroraTop.scala` memory paths, `SoC.scala` | slices/ECC/controller, MMU/PASID, UMA, coherence handoff |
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

- W1: RF/4-scheduler/collector (bounded opt-in banked vector RF/collector
  landed; 4-scheduler shell and 64+ regs remain), LSU v2/MSHR, L1 v2.
- W2: L2 compression/slices/controller (32 B sectors + SECDED ECC + G4.2f
  scrub-on-read and bounded cache-policy hints landed); shared MMU/PASID; UMA.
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

- RTL graphics covers the immediate-mode pipeline from primitive assembly
  through rasterization, early-Z/Hi-Z, fragment shading, bounded texture
  sampling and ROP/MSAA resolve; the Vulkan ICD exercises it headlessly with
  pixel/reference differentials. Remaining product gaps are concentrated in
  throughput/scale-out (SIMD datapaths, RF/export, 4 TMUs/SM, L0 and shared
  instruction cache, ROP
  rate), hardware geometry/tessellation, anisotropy beyond the bounded
  rotated-ellipse/3D contract (no GLSL `sampler3DShadow` spelling; SPIR-V /
  patched-SPIR-V ICD draws/raw/TMU covered),
  per-sample MSAA early-Z/Hi-Z, centroid/MSAA derivatives,
  opt-in bounded graphics/compute fixed-function/compute overlap (A5d.2
  `feature/a5d2overlap` branch, two CP `DrawEngine` instances/independent
  fences), full default-line overlap across all queues, mid-DRAW preemption (A2f covers bounded
  mid-workgroup compute checkpoint/restore), full nested two-stage/ATS/PRI on
  all engines and independent DMA/scanout MMU (bounded device-TLB
  invalidation protocol landed), wider L2/memory-controller features and a real CTS
  subset run.
- Vulkan ICD: graphics + general-compute subset with dynamic
  rendering/sync2, timeline semaphores (host + CP-fence RTL signal path),
  descriptor indexing and host-side BDA bounded; **G6.9g render-pass secondary
  command buffers** (single-subpass draw-only inheritance/execution with
  `VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS` + `vkCmdExecuteCommands`,
  byte-exact inline/secondary and RefBackend/RTL pixels; multi-subpass/input
  attachments and dynamic-rendering secondary execution remain loudly
  rejected); RTL BDA remains loudly
  rejected by the narrow-address compiler path. **G6.7 geometry staging** is
  the documented compute-based path ([`geometry-staging.md`](geometry-staging.md)):
  a compute shader expands control data into device vertex/index buffers and a
  normal draw consumes them; there is no hardware GS/TS and
  `geometryShader`/`tessellationShader` remain false/unadvertised. The tracked
  dEQP-VK harness (`tests/cts/run_cts.py`, 43 exact cases) has not been run
  against a real binary and reports SKIP when `DEQP_VK_BIN` is absent.
- The checked-in default is 1 CU x 2 warps with one time-multiplexed SIMD32
  datapath; the opt-in wide build is a 2-CU cluster x 4 wave32 streams. Target
  scale (4 CUs × 4 schedulers × 16 warps, per-SIMD32 datapaths, scalar/uniform
  split (bounded scalar/export slice in branch), RF banking, 4 TMUs/SM,
  wave64 compute-only) remains future
  work (the read-only shared L1T texture cache across CU TMUs landed opt-in in
  G6.6q and the four-slice requester front-end landed opt-in in G6.6s;
  physical four-sampler replication and shared L0/instruction caches remain
  open). Memory/front-end foundations landed incrementally: L1D/L1I v2,
  L2 1/2/4/8/16 hashed slices with pipelined/banked/QoS opt-ins, ECC
  scrub-on-read and bounded global cache-policy hints, shared GPU
  MMU/TLB/PWC opt-in, multi-ring CP/contexts, firmware scheduler/time-slice/
  doorbell, verified boot/rollback model, persistence/completion records,
  opt-in bounded external memory controller (G4.2g: 4-entry queue, 4 banks/
  open rows, refresh, priority/aging and `MEMCTL_*` counters; 64 B line ABI),
  opt-in bounded 128 B L2 line/write-back over two 64 B beats, 8-entry
  compressed backing sidecar and per-request L2 policy sideband (G4.2g.2,
  branch `feature/l2line128`) and UMA; full hardware persistence/NVM, DMA
  completion ring, full multi-outstanding DRAM controller, in-instruction
  sideband emission, L1 128 B lines/write-back and true overlap remain open
  (128 B controller control modes are rejected loudly, not silently
  selected).
- Tensor/MMA/cooperative-matrix/LLM paths exist only as legacy/unmaintained
  regression assets; they are out of scope and not extended.

## 7. Delivery roadmap pointer

Live phase status, real-world scenario mapping, board task queue, active/review
batches, backlog and batch cadence are maintained in
[`07-roadmap.md`](07-roadmap.md). This document remains the product-scope and
v1 gap-matrix specification.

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
| M2 | Top-left fill, 2×2 quads, perspective-correct barycentrics, scissor in RTL | Top-left owner rule, 2×2 quads, perspective/noperspective varyings (up to four non-flat RTL-interpolated locations, G6.2e), bounded derivatives, scissor and shared-edge exactness landed; G6.5i adds averaged centroid and bounded 4×/8× MSAA derivatives (unqualified plane at the pixel-centre/selected-sample anchor, including centroid-qualified inputs; flat/third/point/line derivatives rejected loudly) | `raster_rules_rtl`, `perspective_rtl`/`perspective2_rtl`, `derivatives_rtl`, `msaa_centroid_deriv_*`, assembler random corpus; loud derivative negative matrix |
| M3 | Early-Z/Hi-Z, depth bounds/bias/clamp | 1× and per-sample 4×/8× stencil-aware early-Z (invariant stencil) + multi-level 8×8/16×16/32×32 depth/stencil Hi-Z + inclusive bounds/constant bias/clamp + all eight exact depth compares (EQUAL/NOTEQUAL/NEVER/ALWAYS per fragment/sample; NOTEQUAL same-draw depth writes deferred loudly) landed; stencil-mutating early-Z shadow state landed on 1×/4×/8× serial paths with zpass-only shadow Hi-Z, while grouped/oct shadow mutation remains deferred to serial fallback | `earlyz_rtl`/`hiz_rtl`/`earlyz_stencil_rtl`/`hiz_multi_rtl`/`earlyz_msaa_rtl` byte-exact colour+depth/stencil; conservative depth/stencil tile differential; loud rejection matrix |
| M4 | Stencil + D24S8/D32S8 and stencil ops | D24S8/D32S8 stencil ops, write masks, fast clear, per-sample MSAA stencil, stencil-aware early-Z and bounded per-tile stencil metadata for invariant-stencil Hi-Z landed; mutating-stencil early-Z shadow state landed on serial 1×/4×/8× paths and full CTS subset remains open | ROP v2 format/stencil TB, `msaa_stencil_rtl`, `earlyz_stencil_rtl`; CTS subset |


| M5 | ROP v2: 64-bit colour, sRGB, full blend factors, logic op, MRT, write masks, fast clear | ROP v2 RGBA8/RGB10A2/sRGB8_ALPHA8/RGBA16 formats, nine blend modes, write masks, fast clear, D24/D32 depth/stencil and 1-4 MRT landed; default serial one fragment/iteration plus opt-in G6.5j bounded dual-lane 1x profile landed (pair-local line buffers, exact collision ordering, serialized MSAA/MRT/early-Z/resolve fallback), G6.5j.3 1x wide early-Z pairing and G6.5j.4a 4x MSAA early-Z/Hi-Z grouping landed (unique line reads, exact per-sample survivor compaction, serial fallback for clear/resolve/MRT/tails); G6.5j.4b opt-in bounded per-fragment atomic colour RMW landed (RGBA8_UINT/R32_UINT/R16_UINT/R32_SINT/R16_SINT ADD/MIN/MAX/AND/OR/XOR/EXCH/CAS and RGBA16F exact binary16 ADD/MIN/MAX + raw EXCH/CAS, group line buffering/forwarding, strict serial atomic tails/depth-stencil and serial fallback for unsupported formats/jobs, reserved fault-3 matrix; not a Vulkan attachment-atomic API); G6.5j.4c/batch-15 extends 8×/4× MSAA normal/MRT grouping to 2/4 lanes and selector-3 oct-lane 8-fragment grouping, supports 8× MSAA early-Z/Hi-Z pair/quad grouping, executes extended blend/logic in wide paths, and supports arbitrary 2D partial clear/resolve rectangles; full 8-fragment-lane 4×/8× early-Z/Hi-Z grouping, grouped stencil-shadow mutation, guaranteed 8 px/cycle throughput and full CTS subset open | ROP v2 TB/random model, `rop_v2_rtl`/`mrt_rtl`, `rop_wide_bench_rtl`/`rop_wide_raw_rtl`, `rop_atom_bench_rtl`/`rop_atom_raw_rtl`, format × blend matrix vs reference |
| M6 | 4× MSAA on RTL + resolve; 8× important | 4×/8× RTL fixed-pattern MSAA, exact resolve, per-sample D24S8/D32S8 stencil, fast clear, non-RGBA8 colour/depth-stencil resolve breadth, per-sample/fractional/centroid shading, alpha-to-coverage ordered target-0 threshold masks and alpha-to-one format-max alpha landed; per-sample stencil-aware early-Z/Hi-Z, MSAA derivatives, averaged-centroid and bounded dynamic render-pass colour/combined depth-stencil resolves landed; full CTS subset open | `msaa_rtl`, `msaa_stencil_rtl`, `msaa_breadth_rtl`, `sample_shading_rtl`, `centroid_fractional_rtl` byte-exact differentials; negative matrix |
| M7 | Mips/LOD/trilinear, sRGB, wrap mirror/border, format matrix, cube/array/3D, BC1–BC7, ASTC, 4 TMUs/SM | RGBA8/BC1–BC5 + all 14 standard 2D ASTC LDR footprints (4x4..12x12 UNORM/SRGB, padded edge blocks), mips/LOD/trilinear/TXL/explicit Grad, sRGB, shadow/compare/integer, 2D arrays, cube/cube-arrays, 3D volumes with bounded U/V/W anisotropy, seamless cross-face cube filtering, bounded rotated elliptical anisotropy, compare+anisotropy, implicit-LOD cube shadow compare, G6.6r patched-SPIR-V 3D shadow compare, opt-in shared cross-CU L1T cache and G6.6s opt-in four-slice texture requester contexts landed; one shared sampler/cache datapath, anisotropy beyond the bounded 1/2/4/8-tap ellipse/3D budget, GLSL 3D-shadow spelling, ASTC HDR/3-4-partition modes, compressed volumes and physical 4 TMUs/SM + shared L0/instruction cache open | TMU format/filter/LOD/array/cube/volume differentials, raw `texture_tmu_diff_sim`, four-slice raw differential and Vulkan texture rows; physical 4 TMUs/SM open |
| M8 | Render pass + dynamic rendering, MRT/subpasses, input attachments, maintenance4, copyCommands2 | 1–4 colour + optional depth on render pass and dynamic rendering (MRT + 4×/8× MSAA MRT), non-RGBA8 colour/depth-stencil resolve breadth, per-attachment partial AVERAGE/NONE dynamic colour resolves, partial render areas and combined D24S8/D32S8 dynamic depth/stencil attachments/resolve modes landed; generic render-pass attachment timelines/order, 1..16 subpasses, per-subpass resolves, input/preserve/unused roles, imageless usage checks, RenderPass2 KHR aliases and bounded depth/stencil resolve modes landed in the Vulkan 1.1 wave; **G6.9g bounded render-pass secondary command buffers** and bounded `VK_KHR_copy_commands2` copy2/blit2/resolve2 landed; multiview view-broadcast and per-view input attachments landed; geometry/tessellation-dependent cases remain NotSupported and full CTS subset remains open | `multi_subpass_host`/`multi_subpass_rtl`, `multiview_host`/`multiview_rtl`, `imageless_framebuffer_host`/`_rtl`, `sample_shading_host`/`_rtl`, `render_breadth_host`, `secondary_commands_host`/`_rtl`, `copy_commands2_*`, attributed depth/stencil-resolve CTS probe (830 pass / 0 fail / 46 NotSupported); negative matrix |
| M9 | Descriptor indexing: arrays, update-after-bind, dynamic offsets, partially bound | Fixed 1..32 storage-buffer and 2..32 sampled/storage image descriptor arrays with dynamic push-constant indexing, uniform sampled / non-uniform storage-image indexing, partial binding, variable count, update-after-bind and `dstArrayElement` landed on RefBackend+RTL; Vulkan 1.1 descriptor slice added immutable samplers, push descriptors (spec version 2), descriptor update templates, layout support/flags queries, pool accounting and descriptor-indexing consistency. Runtime/separate-sampler/image-array/non-uniform-sampled breadth and the full CTS subset remain bounded open | `llm_extensions`, `sim_backend_unit`, `descriptors11_host`/RTL shader differential, descriptor-indexing and `robust_descriptor` shaders; negative matrix |
| M10 | Buffer device address | Host-side BDA validation and `buffer_reference` execution on RefBackend landed; compile/advertisement is bounded and RTL narrow-address BDA is loudly rejected | BDA positive/negative tests, CTS BDA subset |
| M11 | Multiple queues/contexts, async compute/transfer, queue ownership | CP ring contexts, graphics/compute queue classes, cross-engine `WAIT_OTHER`, firmware scheduler/time-slice, kernel command ring, persistence/completion records, timeline fences and  A2g multi-entry hardware completion-event queue/IRQ coalescing landed; opt-in A5d.2 adds braided graphics fixed-function + compute overlap on two physical CP engines with independent queue heads/fences/IRQs and a bounded same-line write hazard fault (`A5D2_*` `0x2360..0x23bf`, default off); default execution still serializes and full ownership/overlap breadth remains open | CP context/engine/preempt/firmware directed and RTL tests, `a2d_qpersist_rtl`, timeline/queue negative matrix |
| M12 | Robust access, null descriptors, image robustness | Core `robustBufferAccess` and `VK_EXT_robustness2` `nullDescriptor`/`robustBufferAccess2`/`robustImageAccess2` plus core Vulkan 1.3 `robustImageAccess` landed with scalar/64/128-bit guards, per-component 32-bit vector guards under `*2`, zero/discard null buffer/storage/sampled descriptors and always-guarded storage-image OOB compute/fragment paths | CTS robustness subset + feature query, `robustness2_host`/`robustness2_rtl`, `robust_descriptor_host`/`robust_descriptor_rtl` |
| M13 | Query/timestamp/occlusion/pipeline-statistics pools | 64-bit timestamps (CP `TIMESTAMP`/host clock) and bounded occlusion queries (CP `QUERY_BEGIN`/`QUERY_END` + ROP 64-bit counter, exact fragment/sample counts); pipeline-statistics rejected | Query pool tests, timestamp monotonicity, occlusion counts and validation |
| M14 | Real synchronization/memory model/barriers | RTL `MEMBAR`/`FENCE`, atomics/coalescing, multi-warp litmus, timeline semaphores and conditional/query ordering landed; the execution path remains largely host-synchronous and full Vulkan scope/memory-model semantics, async copy and wide litmus remain open | RTL MEMBAR/fence litmus, atomics/fence benches, timeline/conditional RTL rows + negative matrix |
| M15 | Shader breadth: `FragCoord`, `FrontFacing`, flat/integer varyings, matrices, GLSL.std.450, `OpSwitch`, functions, storage images, atomics, 64-bit ALU, specialization constants, `discard` | Supported on host and/or RTL as covered in docs/06: FragCoord/FrontFacing/flat/integer varyings, matrices/helpers, GLSL.std.450, OpSwitch, discard, storage images, atomics, bounded 64-bit integer ALU/control flow, scalar 64-bit SPIR-V with `shaderInt64`, bounded 128-bit vector global memory, specialization constants, structured divergence, wave32 subgroup operations (including 8/16-bit extended result types and 16-bit storage/stage-I/O semantics), variable-pointer compute graphs and SPIR-V 1.3 validation; FP64, R32..R63, 16-byte atomics, graphics-stage variable pointers, arbitrary coverage subsets and 1× alpha flags remain rejected/open; centroid/MSAA derivatives and averaged centroid landed and up to four non-flat RTL-interpolated locations are supported | Per-feature compile+execute rows, `sim_backend_unit`, `llvm_compiler`, subgroup/storage-image/64-bit RTL tests, `draw_parameters_host`, `variable_pointers_host`, `io16_host`, `formats_layout_compiler`; loud rejection matrix |
| M16 | Instancing, multiple vertex bindings, integer formats, dynamic state | Instancing/divisors 1..32 with `gl_InstanceIndex`, indexed/instanced/indirect draws, point/line/wide lines, vertex-format subset and bounded core dynamic state (viewport/scissor/count forms, line width, cull/front face, depth test/write/compare/bounds/bias, stencil test/op/masks/reference, primitive topology/restart, vertex binding stride) landed; multiple vertex bindings, broader integer/vertex formats and blend/extended-dynamic-state3 states remain partial/open | `instancing_rtl`, `indirect_rtl`, `wide_lines_rtl`, `primitives_rtl`; negative matrix |
| M17 | Indirect draw/dispatch, multi-draw indirect, instancing | Core `vkCmdDrawIndirect`/`vkCmdDrawIndexedIndirect`/`vkCmdDispatchIndirect` + bounded `VK_KHR_draw_indirect_count` landed (maxDrawIndirectCount=65535; instanceCount/firstInstance with divisor 1..65535 and gl_InstanceIndex, backend cap 64 instances); multi-draw indirect and full CTS coverage remain open | `indirect_host`/`indirect_compute_host` direct-vs-indirect differential, negative matrix, `indirect_rtl` and `instancing_rtl` RefBackend/RTL byte-exact |
| M18 | Correct format/limit feature queries | Partial but broadened by the Vulkan 1.1 wave: mandatory format matrix, depth/stencil formats, spec-minimum limits, `maxImageArrayLayers=256`, Vulkan 1.1 feature structures (`multiview`, `protectedMemory`, `samplerYcbcrConversion`, `shaderDrawParameters`, `variablePointers*`, `storageInputOutput16`, 16-bit storage, `subgroup extended types`), descriptor-indexing bits, robustness2/null-descriptor bits and bounded promoted 1.2/1.3 features are reported consistently across Features/Features2/Properties2; geometry/tessellation/transform-feedback/Float64/Int16-shader edge bits remain false with loud negative matrices | `llm_extensions`/`info_metadata`, `core11_api_host`, `validation_matrix_host`, `formats_layout_host`, `depth_formats_host`, `conformance_host` |
| M19 | Multi-process contexts/ASID/VMID, preemption, reset | Per-context CP Sv39 VM, shared opt-in GPU MMU/TLB/PWC hierarchy, engine classes, firmware scheduler/time-slice/doorbell, packet producer/verified boot-rollback model, queue persistence/completion records, workgroup-boundary compute preempt/restore, opt-in A2f bounded mid-workgroup SIMT+LDS checkpoint/restore via real spill master, A2g multi-entry completion queue/IRQ coalescing, command-boundary graphics fallback and A2h bounded hardware-validated queue doorbell table + single-vector message-signalled interrupt landed; true graphics/compute overlap, mid-DRAW/graphics save/restore, live update/NVM and scatter/gather hardware completion ring remain open | CP/MMU/firmware directed and RTL rows, `a1c_engines_rtl`, `shared_mmu_rtl`, `a2d_qpersist_rtl`, preemption/reset negative matrix |
| M20 | Graphics/ROP/TMU calibrated timing and counters | Functional counters, queued gem5 timing v3, offline `g8timing-v4-breadth` and offline structural discrete-event `g8timing-v5-structural` over recorded master `0f635fb` tables (v4: L2 fit 1.35% / held-out 3.15%, controller/atomic/COPY exact, TMU worst −4.80%, ROP-wide 1.06x–1.46x, RF 1,714→1,594; v5: L2 burst fit 0.88% / held-out exact, peak outstanding exact, controller contract exact, synthetic hierarchy deterministic/bounded, row-locality retained fixtures); not wired into gem5 event queue/coherence or a full cache-event model yet | V3 report per RTL revision |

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
