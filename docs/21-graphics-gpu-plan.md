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

**Snapshot (2026-12-20).** P0 (scope freeze, docs de-tensor, release-gate/CTS
de-tensor) is complete. Latest combined-verified batch-8 increments: A2h
protected queue doorbell + single-vector message-signalled interrupt
(`A2H_*`), A3.2 opt-in scalar/uniform ALU + 16-record ordered export bus
(`SCALAR_*`), A5d.2 opt-in braided graphics/compute physical overlap
(`A5D2_*`), G4.2g.2 opt-in serial 128 B L2 lines + 8-entry compressed backing
+ per-request cache-policy sideband (`L2X_*`), and G6.6r.2 ASTC 1..3 partition
/ eight non-standard footprints / opt-in bounded HDR-profile-to-UNORM8 /
partial ASTC copies. Batch-7 also landed: G4.4 two-stage graphics SV39
(`TS_MMU_*`) + DTLB invalidation (`DTLB_*`), G6.5j opt-in dual-lane/quad 1x
ROP (`ROP_WIDE_*`/`ROP_WIDE2_*`), G3.2/G3.1b banked RF/collector, G4.2g
memory controller, G6.6r 3D Grad/Lod + all-14 standard 2D ASTC LDR, G6.6q
shared cross-CU L1T, G6.6s four-slice texture requester contexts, G6.9g
bounded secondary command buffers, G5.4 robust access/null descriptors + fixed
image descriptor arrays, A5d async physical DMA, G8.4 offline analytical
timing v4 breadth. Combined batch-8 evidence is in
[`06-verification.md`](06-verification.md) §9: fresh default build ABI
`L2 275 / GpuMcu 240 / CP 437 / ROP 125 / CU 238` OK; 189 CTest entries / 115
`SKIP_RETURN_CODE` properties with `AURORA_SIM` configured, host CTest
`-E 'sim|rtl'` 67 rows (66 passed + `cts_deqp_api` skipped in 190.37 s),
Python 745 tests / 5 skipped (timing v5 merged), combined batch-8 targeted RTL 6 passed + 2 opt-in skips
in 244.22 s; default contracts unchanged (vecadd 1,018 / saxpy 6,138 /
shared_reduce 3,066 cycles; G3 `g3_dual_mem` 297 grid cycles /
`max_pending=2`; L1D 410; L1I 306; L2 1,064). Batch 9 has 11 slices: G8.4.2 structural cache/event timing v5 is merged
locally (review, awaiting combined batch-9 verification/push), and 10 slices
remain active — G5.4.2 descriptor-indexing/robustness breadth, G4.4.3 nested
stage-1 PTE GPA walks, G6.6q.3 shared read-only L0 texture cache, G6.5j.3 wide
ROP early-Z/Hi-Z continuation, A2h.2 multi-vector message-interrupt table,
G6.9g.2 multi-subpass/input attachments, G7.4 firmware service split, A5d.3
multi-ring async DMA, G6.6r.3 ASTC continuation and G4.2g.3 cache-policy hint
emission.
Merged on master:
- **Graphics RTL:** primitive assembly (lists/strips/fans/points/lines,
  indexed draw, restart, adjacency, instancing/divisors, wide lines 1..8),
  clipping/culling/viewport, top-left/quads, perspective/noperspective
  varyings, bounded derivatives, 1x/4x/8x per-sample stencil-aware early-Z
  (all eight exact depth compares; NOTEQUAL same-draw depth writes deferred
  loudly) + stencil-aware conservative multi-level 8x8/16x16/32x32 Hi-Z with
  bounds/bias/clamp; ROP
  v2 formats/stencil/blend/fast-clear, 1-4 colour attachments, 4x/8x MSAA with
  per-sample D24S8/D32S8 stencil, non-RGBA8 colour/depth-resolve breadth,
  fractional/centroid/alpha-to-coverage/alpha-to-one shading and averaged
  covered-sample centroid; TMU RGBA8/sRGB, BC1-BC5, bounded ASTC LDR
  all 14 standard 2D ASTC LDR footprints, mips/trilinear/TXL, explicit Grad,
  mirror/border, R8/R16/D16/D32 shadow compare,
  2x2 PCF, implicit LOD, bounded rotated elliptical 1/2/4/8-tap anisotropy for
  2D/cube/volume and shadow compare, 2D arrays up to 64 layers, cube/arrays up
  to 60 face layers with seamless cross-face filtering, 3D volumes up to depth
  256, bounded 4x/8x MSAA derivatives; compute-based geometry staging (no
  hardware GS/TS); `GfxMemTranslator` per-context/shared Sv39 translation of
  rasterizer/ROP/primitive-assembler buffers with `GFX_VM_*`/fault `0x5c`

  evidence, plus the opt-in bounded two-stage `TwoStageMmu` graphics path
  (stage-1 VA->GPA / stage-2 GPA->HPA with `TS_MMU_*` capability/control/
  stage-attributed fault/counter window `0x1d80..0x1def`, default off) and the
  opt-in bounded remote/device-TLB invalidation protocol (`TlbInvalidation`,
  `DTLB_*` window `0x2100..0x215f`: four-entry global/VMID/ASID/VA-range
  queue, timeout/retry/stale-epoch/IRQ/completion evidence, exact shared
  hierarchy VA-range TLB match and device-IOMMU flush ack, default off);
  G6.5j adds an opt-in bounded dual-lane/quad 1x ROP profile
  (`AuroraConfig.ropWide`, `AURORA_ROP_WIDE=1`, `ROP_WIDE_*`/`ROP_WIDE2_*`
  host windows) with pair-/quad-local depth/stencil/colour line buffers,
  exact same-pixel/same-line ordering and serialized fallback for
  MSAA/MRT/early-Z/clear/resolve, while the default remains serial and full
  4–8 px/cycle throughput stays open.
- **Vulkan 1.3 graphics + general compute ICD:** dynamic rendering/render
  passes (MRT/shared depth, 4x/8x MSAA), descriptor indexing/BDA subsets
  (host-only BDA; RTL narrow-address rejected), indirect draw/dispatch and
  bounded count, query/occlusion/conditional rendering, timeline semaphores
  with real CP FENCE, 2D/3D dispatch/builtins, bounded 64-bit integer ALU,
  scalar 64-bit global/shared loads/stores, all-selector 64-bit global and
  shared atomics, structured divergence and wave32 subgroup operations;
  bounded `VK_KHR_copy_commands2` copy/blit/resolve (buffer/image/buffer-image
  copy2 with subregions, mips, layers, 3D slices and padded pitches, compressed
  full-mip image copy2, nearest/linear RGBA8 blit, full-image 4x/8x colour
  resolve2 through the RTL ROP on SimBackend; pNext/transform chains and
  unsupported formats/overlaps rejected loudly). Unsupported combinations
  reject loudly; no real dEQP-VK CTS run yet.
- **Front-end, memory and SoC:** CP Sv39 VM, packet ring, queue classes with
  `WAIT_OTHER` and firmware kernel command ring; A2 scheduler/services,
  time-slice/doorbell, A2c packet producer + SHA-256 verified A/B boot/update
  rollback, A2d persistence/completion records, A2e hardware completion DMA +
  masked IRQ; A5b/A5c bounded synchronous COPY/FILL with byte-granular
  memmove, strict no-overlap, 1..16-entry scatter-gather lists, per-entry
  CP-VM translation, firmware packet-producer jobs and `COPY_*` evidence; A5d independent host-doorbell async DMA ring engine with
  a dedicated physical line master, 32-byte completion records, fence/IRQ and
  counter evidence, real compute-overlap cycles, and loud rejection of
  translation/config/descriptor faults; opt-in shared GPU MMU/TLB/PWC hierarchy; opt-in A2f mid-workgroup compute
  checkpoint/restore (GPR/predicate/mask/divergence/PC + touched LDS spill via
  a real CU memory master, repeated/multi-context resume, loud rejection
  matrix, default WG-boundary path unchanged); L1D/L1I v2 32 KiB 2-way caches +
  MSHRs; L2 1/2/4/8/16 hashed slices, banked storage, pipelined fabric, QoS,
  ECC scrub-on-read + bounded global cache-policy hints; opt-in G3.5d
  sector-fill MSHRs for L1D/L2; UMA/DRAM SoC path;
  opt-in 2-CU wide cluster, bounded opt-in banked vector-RF/operand-collector
  (`AURORA_RF_BANKS=2|4|8`, `AURORA_OP_COLLECTOR_ENTRIES=1|2|4`), queued gem5
  timing v3 and the offline `g8timing-v4-breadth` analytical/queued model over
  recorded slices (L2 1/2/4/8/16/banked/QoS, memory controller, sector-fill
  accounting, 64-bit shared-atomic/COPY-FILL traffic, TMU sampling, ROP-wide
  and RF-banking deltas; docs/10 §5.6).


Still open: real CTS/dEQP subset, true per-SIMD32 datapaths, full
scalar/SGPR split (A3.2 bounded opt-in scalar/uniform ALU + 16-record scalar
export bus combined-verified; full uniform scheduler split and per-lane fragment
export remain open), 64+/256 KiB-class physical RF banking beyond the bounded
index-banked vector-RF/collector increment, wave64, physical four-TMU/SM
sampler replication and a shared L0/instruction cache (the opt-in G6.6s
four-slice requester front-end adds four requester context slots per CU over
one shared sampler/cache), true
graphics/compute overlap on separate physical pipelines, async multi-queue
DMA/copy and scanout translation, mid-DRAW/graphics state save/restore and a
general multi-workgroup checkpoint scheduler beyond the opt-in single-CU A2f
profile, PCIe-class page-request transport, exact per-device remote shootdown
outside `SharedMmu`, nested two-stage across engines (the bounded
graphics-path two-stage slice and bounded invalidation protocol landed) and
MCU IOMMU unification, hardware geometry/tessellation, anisotropy beyond the bounded
ellipse and 3D GLSL shadow surface, L1 128 B lines/in-instruction policy
sideband/multi-outstanding DRAM-protocol controller (opt-in bounded
sector-fill MSHRs landed in G3.5d, the bounded opt-in open-row/refresh/
aging controller landed in G4.2g, and the bounded opt-in 128 B L2 line/
compressed-backing/per-request-sideband increment landed in G4.2g.2 on
feature/l2line128; 128 B controller control modes reject loudly), 8/16-bit/FP64/R32..R63, 16-byte atomics and shared/constant 128-bit
vector memory, scatter/gather hardware completion ring/MSI/protected
doorbells, real CTS/FPGA/timing updates.
The checked-in default remains 1 CU x 2 warps.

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

## 7. Immediate board slices

The board uses four actionable states: **Ready** = bounded, scenario-driven next
slices with explicit acceptance and disjoint ownership; **In progress / Review**
= active feature branches accumulated for one combined rebuild/regression batch
(agents commit on their own worktrees and never merge/push); **Backlog** =
umbrella programs, follow-ups after active slices, or external-blocked work;
**Done** = merged, verified and documented. Combined batch-8 verification now
covers the five batch-8 slices (A2h protected doorbell/MSI, A3.2 opt-in
scalar/uniform ALU + export bus, A5d.2 opt-in braided graphics/compute
overlap, G4.2g.2 opt-in 128 B L2/compressed backing/policy sideband, and
G6.6r.2 bounded ASTC breadth). The Ready queue is currently empty; batch 9 has G8.4.2 merged locally
(pending combined verification) and 10 slices active in parallel worktrees
(G5.4.2, G4.4.3, G6.6q.3, G6.5j.3, A2h.2, G6.9g.2, G7.4, A5d.3, G6.6r.3 and
G4.2g.3). See
**§11** for the real-world scenario mapping, active slice tracking, backlog
structure and acceptance blueprint.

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
| M3 | Early-Z/Hi-Z, depth bounds/bias/clamp | 1× and per-sample 4×/8× stencil-aware early-Z (invariant stencil) + multi-level 8×8/16×16/32×32 depth/stencil Hi-Z + inclusive bounds/constant bias/clamp + all eight exact depth compares (EQUAL/NOTEQUAL/NEVER/ALWAYS per fragment/sample; NOTEQUAL same-draw depth writes deferred loudly) landed; stencil-mutating shadow state remains open | `earlyz_rtl`/`hiz_rtl`/`earlyz_stencil_rtl`/`hiz_multi_rtl`/`earlyz_msaa_rtl` byte-exact colour+depth/stencil; conservative depth/stencil tile differential; loud rejection matrix |
| M4 | Stencil + D24S8/D32S8 and stencil ops | D24S8/D32S8 stencil ops, write masks, fast clear, per-sample MSAA stencil, stencil-aware early-Z and bounded per-tile stencil metadata for invariant-stencil Hi-Z landed; mutating-stencil early-Z shadow state and full CTS subset remain open | ROP v2 format/stencil TB, `msaa_stencil_rtl`, `earlyz_stencil_rtl`; CTS subset |


| M5 | ROP v2: 64-bit colour, sRGB, full blend factors, logic op, MRT, write masks, fast clear | ROP v2 RGBA8/RGB10A2/sRGB8_ALPHA8/RGBA16 formats, nine blend modes, write masks, fast clear, D24/D32 depth/stencil and 1-4 MRT landed; default serial one fragment/iteration plus opt-in G6.5j bounded dual-lane 1x profile landed (pair-local line buffers, exact collision ordering, serialized MSAA/MRT/early-Z/resolve fallback); wide MSAA/early-Z pairing, full 4–8 px/cycle throughput, blend factor/op pairs outside the nine modes and full CTS subset open | ROP v2 TB/random model, `rop_v2_rtl`/`mrt_rtl`, `rop_wide_bench_rtl`/`rop_wide_raw_rtl`, format × blend matrix vs reference |
| M6 | 4× MSAA on RTL + resolve; 8× important | 4×/8× RTL fixed-pattern MSAA, exact resolve, per-sample D24S8/D32S8 stencil, fast clear, non-RGBA8 colour/depth-stencil resolve breadth, per-sample/fractional/centroid shading, alpha-to-coverage ordered target-0 threshold masks and alpha-to-one format-max alpha landed; per-sample stencil-aware early-Z/Hi-Z, MSAA derivatives, averaged-centroid and bounded dynamic render-pass colour/combined depth-stencil resolves landed; full CTS subset open | `msaa_rtl`, `msaa_stencil_rtl`, `msaa_breadth_rtl`, `sample_shading_rtl`, `centroid_fractional_rtl` byte-exact differentials; negative matrix |
| M7 | Mips/LOD/trilinear, sRGB, wrap mirror/border, format matrix, cube/array/3D, BC1–BC7, ASTC, 4 TMUs/SM | RGBA8/BC1–BC5 + all 14 standard 2D ASTC LDR footprints (4x4..12x12 UNORM/SRGB, padded edge blocks), mips/LOD/trilinear/TXL/explicit Grad, sRGB, shadow/compare/integer, 2D arrays, cube/cube-arrays, 3D volumes with bounded U/V/W anisotropy, seamless cross-face cube filtering, bounded rotated elliptical anisotropy, compare+anisotropy, implicit-LOD cube shadow compare, G6.6r patched-SPIR-V 3D shadow compare, opt-in shared cross-CU L1T cache and G6.6s opt-in four-slice texture requester contexts landed; one shared sampler/cache datapath, anisotropy beyond the bounded 1/2/4/8-tap ellipse/3D budget, GLSL 3D-shadow spelling, ASTC HDR/3-4-partition modes, compressed volumes and physical 4 TMUs/SM + shared L0/instruction cache open | TMU format/filter/LOD/array/cube/volume differentials, raw `texture_tmu_diff_sim`, four-slice raw differential and Vulkan texture rows; physical 4 TMUs/SM open |
| M8 | Render pass + dynamic rendering, MRT/subpasses, input attachments, maintenance4, copyCommands2 | 1–4 colour + optional depth on render pass and dynamic rendering (MRT + 4×/8× MSAA MRT), non-RGBA8 colour/depth-stencil resolve breadth, all-or-none AVERAGE dynamic colour resolves and combined D24S8/D32S8 dynamic depth/stencil attachments/resolve modes landed; one subpass; **G6.9g bounded render-pass secondary command buffers** (allocation, inheritance validation for render pass/subpass 0/optional matching framebuffer or null, draw-only recording, `VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS` + `vkCmdExecuteCommands`, inline/secondary byte-exact 1× colour/depth and 4× MSAA resolve, atomic loud negative matrix) landed; bounded `VK_KHR_copy_commands2` core+KHR copy2/blit2/resolve2 landed (buffer/image/buffer-image copy2 with mips/layers/3D slices/padded pitches/compressed full-mip image copy, nearest/linear RGBA8 blit2, existing full-image 4×/8× colour resolve2 with real RTL ROP resolve; pNext transform chains, format conversion, depth/stencil copies, multisampled copies and other blit formats rejected loudly); partial/unmatched resolves, colour resolve modes other than AVERAGE, stencil AVERAGE, separate stencil-only formats, input attachments, subpasses beyond one, dynamic-rendering secondary execution and full CTS subset open | `vkCmdBeginRendering`/MRT/subpass tests, `secondary_commands_host`/`secondary_commands_rtl` (10 dumps; 0 colour/resolve RefBackend-vs-RTL diffs, 1× depth <=1 step), `dynamic_rendering_mrt_rtl`, `copy_commands2_host`, `copy_commands2_negative_host`, `copy_commands2_rtl` byte-exact differential (2,336 B, 0 diffs); negative matrix |
| M9 | Descriptor indexing: arrays, update-after-bind, dynamic offsets, partially bound | Fixed 1..32 storage-buffer and 2..32 sampled/storage image descriptor arrays with dynamic push-constant indexing, uniform sampled / non-uniform storage-image indexing, partial binding, variable count, update-after-bind and `dstArrayElement` landed on RefBackend+RTL; runtime arrays, separate-sampler arrays, image arrays outside 2..32, dynamic descriptor offsets and non-uniform sampled indexing remain rejected loudly, and the full CTS subset remains open | `llm_extensions`, `sim_backend_unit`, descriptor-indexing and `robust_descriptor` shaders; negative matrix |
| M10 | Buffer device address | Host-side BDA validation and `buffer_reference` execution on RefBackend landed; compile/advertisement is bounded and RTL narrow-address BDA is loudly rejected | BDA positive/negative tests, CTS BDA subset |
| M11 | Multiple queues/contexts, async compute/transfer, queue ownership | CP ring contexts, graphics/compute queue classes, cross-engine `WAIT_OTHER`, firmware scheduler/time-slice, kernel command ring, persistence/completion records, timeline fences and  A2g multi-entry hardware completion-event queue/IRQ coalescing landed; opt-in A5d.2 adds braided graphics fixed-function + compute overlap on two physical CP engines with independent queue heads/fences/IRQs and a bounded same-line write hazard fault (`A5D2_*` `0x2360..0x23bf`, default off); default execution still serializes and full ownership/overlap breadth remains open | CP context/engine/preempt/firmware directed and RTL tests, `a2d_qpersist_rtl`, timeline/queue negative matrix |
| M12 | Robust access, null descriptors, image robustness | Core `robustBufferAccess` and `VK_EXT_robustness2::nullDescriptor` landed with all-or-nothing scalar/64/128-bit buffer guards, zero/discard null buffer/storage/sampled descriptors and null page fallback; `robustBufferAccess2`/`robustImageAccess2`/core `robustImageAccess` remain false and image-format/attachment robustness breadth remains open | CTS robustness subset + feature query, `robust_descriptor_host`/`robust_descriptor_rtl` |
| M13 | Query/timestamp/occlusion/pipeline-statistics pools | 64-bit timestamps (CP `TIMESTAMP`/host clock) and bounded occlusion queries (CP `QUERY_BEGIN`/`QUERY_END` + ROP 64-bit counter, exact fragment/sample counts); pipeline-statistics rejected | Query pool tests, timestamp monotonicity, occlusion counts and validation |
| M14 | Real synchronization/memory model/barriers | RTL `MEMBAR`/`FENCE`, atomics/coalescing, multi-warp litmus, timeline semaphores and conditional/query ordering landed; the execution path remains largely host-synchronous and full Vulkan scope/memory-model semantics, async copy and wide litmus remain open | RTL MEMBAR/fence litmus, atomics/fence benches, timeline/conditional RTL rows + negative matrix |
| M15 | Shader breadth: `FragCoord`, `FrontFacing`, flat/integer varyings, matrices, GLSL.std.450, `OpSwitch`, functions, storage images, atomics, 64-bit ALU, specialization constants, `discard` | Supported on host and/or RTL as covered in docs/06: FragCoord/FrontFacing/flat/integer varyings, matrices/helpers, GLSL.std.450, OpSwitch, discard, storage images, atomics, bounded 64-bit integer ALU/control flow plus complete scalar 64-bit SPIR-V breadth with `shaderInt64` advertised (G5.x), bounded 128-bit vector global memory (G2.10), specialization constants, structured divergence and wave32 subgroup ops; 8/16-bit, FP64, R32..R63, extended/64-bit subgroup types, 16-byte atomics, arbitrary coverage subsets and 1× alpha flags remain rejected/open; centroid/MSAA derivatives and averaged centroid landed (G6.5i) and up to four non-flat RTL-interpolated locations with 5+ rejected loudly (G6.2e) | Per-feature compile+execute rows, `sim_backend_unit`, `llvm_compiler`, subgroup/storage-image/64-bit RTL tests; loud rejection matrix |
| M16 | Instancing, multiple vertex bindings, integer formats, dynamic state | Instancing/divisors 1..32 with `gl_InstanceIndex`, indexed/instanced/indirect draws, point/line/wide lines and vertex-format subset landed; multiple vertex bindings, broader integer/vertex formats and full dynamic state remain partial/open | `instancing_rtl`, `indirect_rtl`, `wide_lines_rtl`, `primitives_rtl`; negative matrix |
| M17 | Indirect draw/dispatch, multi-draw indirect, instancing | Core `vkCmdDrawIndirect`/`vkCmdDrawIndexedIndirect`/`vkCmdDispatchIndirect` + bounded `VK_KHR_draw_indirect_count` landed (maxDrawIndirectCount=64; instanceCount/firstInstance with divisor 1..32 and gl_InstanceIndex, backend cap 64 instances); multi-draw indirect and full CTS coverage remain open | `indirect_host`/`indirect_compute_host` direct-vs-indirect differential, negative matrix, `indirect_rtl` and `instancing_rtl` RefBackend/RTL byte-exact |
| M18 | Correct format/limit feature queries | Partial; optional core features advertised only for implemented subsets (`robustBufferAccess`, descriptor array dynamic indexing, `occlusionQueryPrecise`, `sampleRateShading`, `shaderInt64`) and `VK_EXT_robustness2::nullDescriptor`; Float64/Int16/geometry/tessellation/`robustImageAccess`/robustness2 `*2` remain false | Format-property and `vkGetPhysicalDeviceFeatures`/`Features2` matrix tests |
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

## 11. Real-world workload blueprint and board task queue

This section ties the board to real graphics/compute usage rather than to
feature names alone. It is the working bridge between the product plan
(§§1–6), the generic architecture reference in
[`22-modern-gpu-architecture.md`](22-modern-gpu-architecture.md) and the task
queue. A task is only Ready if a real workload motivates it, its scope is a
bounded increment, it names its default-contract invariant and it has a
concrete model/emulator/RTL acceptance test. Large scale-out programs stay in
Backlog as umbrellas or post-wave follow-ups; external prerequisites are named
rather than hidden.

### 11.1 Task-state rules

| State | Meaning | Entry / exit gate |
|---|---|---|
| **Ready** | A single bounded slice a worktree agent can complete with scenario, owned files, acceptance and disjoint MMIO/build resources | Entry: no dependency on an unverified or external blocker; exit: branch committed clean with focused evidence and docs |
| **In progress / Review** | Feature branches currently being developed or queued for the next combined batch | One worktree/branch per slice; agents never merge/push master; integrator relocates any colliding MMIO and resolves shared-file/doc conflicts |
| **Backlog** | Umbrella programs (whole pipeline/conformance breadth), follow-ups that depend on an active wave, or external-blocked work (pinned CTS binary, FPGA/host flow) | Re-enter Ready only after being split into a bounded slice with a named scenario and acceptance |
| **Done** | Merged into master through a single combined rebuild + targeted regression, evidence documented in docs/06/perf and pushed to GitHub | No "done" claim from a branch-only test, host-only shortcut or a SKIP; default cycle contracts must be re-confirmed |

Every Ready task also carries a real-workload sentence in its board
description. The default checked-in fast model (1 CU × 2 warps, serial ROP,
legacy single-bank path, physical pass-through unless opted in) remains the
regression contract; performance breadth must be opt-in and measured, with a
loud rejection for unsupported combinations.

### 11.2 Real-world GPU scenarios and task mapping

| Scenario | Representative workload | Required GPU capability | Active/review batch-9 slices | Verified foundation | Backlog / next split |
|---|---|---|---|---|---|
| **Real-time 3D rendering** | Headless game/engine frames: indexed/instanced meshes, textured materials, depth/shadow layers, MSAA, UI-over-scene blends | Fast fixed-function pipeline: raster/early-Z/Hi-Z, ROP fill rate, texture pipes, render-pass composition, predictable shader execution | G6.9g.2 multi-subpass/preserve/input attachments (`rpsub2`); G6.5j.3 wide ROP early-Z/Hi-Z continuation (`ropez2`) | G6.9g single-subpass secondary buffers; G6.5j opt-in pair/quad 1x ROP; A3.2 opt-in scalar/uniform ALU + export bus; 1x/4x/8x MSAA, stencil-aware Hi-Z + all-eight early-Z, 4 varying blocks, dynamic colour/depth-stencil resolves; banked RF/collector | G6.5j.4 full 4–8 px/cycle ROP throughput + per-fragment atomics; A3.4 4-scheduler SM / 64+ GPR RF / wave64; G6 umbrella hardware geometry/tessellation decision only after measurement |
| **Textures, materials and shadowed scenes** | Dense material sets, mip/trilinear/anisotropic sampling, cube/array/3D shadow maps, compressed assets, alpha-tested/alpha-to-coverage foliage | 4 TMUs/SM throughput, shared L0/L1T/instruction caching, full LOD/Grad/anisotropy/shadow breadth, exact compressed decode and partial-edge/copy behavior | G6.6q.3 shared read-only L0 texture cache breadth (`tmult0`); G6.6r.3 ASTC 4-partition/float-surface continuation (`astc3`) | G6.6r.2 ASTC 1..3 partitions/non-standard footprints/HDR-profile/partial copies; G6.6r all-14 standard LDR; G6.6q shared cross-CU L1T; G6.6s four-slice requester contexts; G6.6o/p/l/cube/volume breadth | G6.6q.4 physical 4-TMU/SM replication + coherent shared L0 instruction cache; compressed-volume/remaining HDR/format breadth |
| **General Vulkan compute (non-tensor)** | Post-processing/tonemap/blur chains, image-processing kernels, physics/particle simulation, storage-image and atomic-heavy workloads | Broad storage-buffer/image and descriptor-indexing semantics, robust access/null descriptors, subgroup/shared-memory/barrier/atomic breadth, scalar/SGPR efficiency, queue overlap | G5.4.2 descriptor-indexing/robustness breadth (`g542desc`) | G5.4 robustBufferAccess/nullDescriptor + fixed 2..32 image arrays; scalar 64-bit/`shaderInt64`; 128-bit vector memory; wave32 subgroup; G5.x compute breadth; A5d.2 braided graphics/compute overlap | G5 umbrella storage-image format/atomic breadth, RTL BDA path, memory-model scope semantics; A3.4 multi-scheduler/RF scale-out |
| **Asset streaming, transfers and memory-bound work** | Async buffer/image uploads, mip generation/copies, vertex/index staging, compute kernels bottlenecked by cache/DRAM behavior | Efficient copy/fill DMA independent of shader/CP execution, cache/line/sector policy, controller timing/fairness, bandwidth/occupancy evidence | A5d.3 multi-ring/multi-outstanding async DMA breadth (`dmaq2`); G4.2g.3 cache-policy hint emission (`policyhints`); G4.4.3 nested stage-1 PTE GPA walks (`nestedmmu`) | G4.2g.2 opt-in 128 B L2/compressed backing/request sideband; G4.2g controller; G4.2f ECC scrub/policy; A5d async DMA; two-stage graphics translation + DTLB invalidation | G4.3/G4.4.4 coherent I/O fabric, ATS/PRI across engines, scanout translation, MCU IOMMU unification; full multi-outstanding DRAM protocol |
| **Multi-process, virtualization and OS integration** | Multiple applications/contexts submitting queues, process isolation, fault containment/reset, user-mode doorbells and interrupt delivery | Per-context VMID/ASID, shared MMU/TLB/PWC, coherent I/O fabric, ATS/PRI/device-TLB shootdown, protected doorbells/MSI, preemption/reset, firmware services, kernel/driver ABI | A2h.2 multi-vector message-interrupt table (`msix2`); G7.4 firmware service split (`fwsvc`) | A2h protected queue doorbell + single-vector MSI; DTLB invalidation protocol; shared GPU TLB/PWC; CP four-ring contexts/VM; firmware scheduler/time-slice/kernel ring; A5d.2 overlap | G7.5 kernel/driver ABI, live NVM/update and remaining firmware services; G4.3/G4.4.4 coherent fabric/ATS PRI/scanout; full per-process MMIO-protected/MSI-X ecosystem |
| **Architecture prediction and release readiness** | Predicting regressions across memory/slices/controller/shader/fixed-function changes; validating a release candidate through conformance and clean-tree gates | Reproducible analytical/gem5 timing model, calibrated error budgets, real CTS subset with expected-failure tracking, SoC/fault/soak matrix, FPGA feasibility, reproducible release bundle | G8.4.2 structural cache/event timing v5 (`timingv5`, merged local/review) | Offline analytical v3/v4 + structural event hierarchy v5; host/configured CTest/Python/standalone benches; tracked CTS harness SKIPs without binary; per-task docs/06 evidence and default contracts | G8.4.2 residual full gem5 event-queue/coherence integration; G6.8/G8 real dEQP-VK CTS subset (blocked-external: pinned `DEQP_VK_BIN`); G8.3–G8.7 SoC V2 matrix, FPGA trial, clean-tree release gate |

### 11.3 Ready queue detail and sequencing

| Priority / status | Slice | Why now (scenario) | Acceptance focus |
|---|---|---|---|
| Done (batch 7) | **G6.9g** render-pass secondary command buffers (bounded), multi-subpass/input attachments | Closes a major real-application gap after dynamic rendering/MRT/resolve: deferred/UI-over-scene composition without host fallbacks. Bounded single-subpass draw-only secondary command buffers with inheritance/execution landed; multi-subpass/input attachments are active in batch 9 as rpsub2 | Strict validation + RefBackend/RTL byte-exact pixels; unsupported combinations loud; existing defaults unchanged |
| Done (batch 8) | **A5d.2** true graphics/compute physical pipeline overlap | The async DMA/master slice shows real overlap is possible; next step is separating physical graphics/compute progress and independent fences/ordering | Braided timeline/overlap evidence, hazard negative matrix, default serial cycle contracts unchanged |
| Done (batch 7) | **G5.4** robust access/null descriptors + image-array/update-after-bind descriptor breadth | Real compute/graphics shaders index image/sampler arrays with partially bound/update-after-bind descriptors; needed for dEQP breadth. Bounded robustBufferAccess/nullDescriptor and 2..32 image descriptor arrays landed; dynamic descriptor offsets and remaining image robustness formats open (active batch-9 follow-up G5.4.2) | Feature query/validation matrix, RefBackend+RTL differentials, explicit loud unsupported forms |
| Done (batch 8) | **G6.6r.2** ASTC HDR/3-partition/nonstandard footprint + partial compressed-copy breadth | Extends the landed all-14 LDR ASTC contract toward content-pipeline asset breadth. Bounded 1..3 partitions, 8 non-standard footprints, opt-in HDR-profile-to-UNORM8 and partial ASTC copies landed; batch-9 astc3 extends 4-partition/float breadth | Shared exact integer decoder/RTL/RefBackend bytes, edge/copy negative matrix, no silent overclaim |
| Done (batch 8) | **G4.2g.2** 128 B L2 line/write-back + compressed backing + per-request policy sideband | Memory-bound workloads need bigger line/policy options beyond the bounded 64 B controller profile | Exact coherence/ECC/compression/atomic behavior, opt-in bandwidth/cycles, default 64 B contract unchanged |
| Done (batch 8) | **A3.2** scalar/SGPR uniform datapath and export bus | Real shaders/compute spend issue/read bandwidth on uniform/address math; build on landed banked RF/collector | Chisel/Verilator/RTL exact corpus, measured issue/cycle/bank evidence, disjoint host window if needed |
| Done (batch 8) | **A2h** protected queue doorbell and message-signalled interrupt | Multi-process OS integration needs isolated doorbells and efficient notification rather than shared polling. Batch-9 A2h.2 extends multi-vector message-interrupt table breadth | Firmware/RTL fault/IRQ tests, owner/queue validation, legacy path/cycle contracts unchanged |
| Review (batch 9, merged local) | **G8.4.2** structural cache/event hierarchy timing v5 | Offline structural event model over recorded RTL tables; active in batch 9 (`timingv5` merged locally, pending combined verification) | L2 burst fit 0.88% / held-out exact, controller contract exact, synthetic hierarchy deterministic/bounded, row-locality fixtures; no gem5 event-queue integration claim |

**Batch-8 verified foundation and current wave:** A2h protected doorbell/MSI,
A3.2 opt-in scalar/uniform ALU + export bus, A5d.2 opt-in braided
graphics/compute overlap, G4.2g.2 opt-in 128 B L2/compressed backing/policy
sideband, and G6.6r.2 bounded ASTC breadth are combined-verified and recorded
in docs/06 batch-8 evidence. Batch-9 has 11 slices: G8.4.2 timing v5 is merged locally (review,
awaiting combined batch-9 verification/push) and 10 slices remain active in
parallel worktrees; the wave merges only through the next combined batch
rebuild and targeted regression. Backlog items remain umbrellas, follow-ups or external-blocked
work until split into bounded Ready slices.

### 11.3a Active batch-9 queue (board In progress / Review)

| Task | Branch / worktree | Status | Scenario | MMIO reservation |
|---|---|---|---|---|
| G5.4.2 descriptor-indexing/robustness breadth | `feature/g542desc` / `g542desc` | In progress | General Vulkan compute | `0x2540..0x259f` (if needed) |
| G4.4.3 nested two-stage stage-1 PTE GPA walks | `feature/nestedmmu` / `nestedmmu` | In progress | VM / asset translation | `0x25a0..0x25ff` (if needed) |
| G6.6q.3 shared read-only L0 texture cache breadth | `feature/tmult0` / `tmult0` | In progress | Textures/materials | `0x2600..0x265f` (if needed) |
| G6.5j.3 wide ROP early-Z/Hi-Z continuation | `feature/ropez2` / `ropez2` | In progress | Real-time 3D | `0x2660..0x26bf` (if needed) |
| G8.4.2 structural cache/event timing v5 | `feature/timingv5` / `timingv5` | Review (merged local) | Architecture prediction | none (no RTL/MMIO) |
| A2h.2 multi-vector message-interrupt table | `feature/msix2` / `msix2` | In progress | Multi-process/OS | `0x26c0..0x271f` (if needed) |
| G6.9g.2 multi-subpass and input attachments | `feature/rpsub2` / `rpsub2` | In progress | Real-time 3D | `0x2720..0x277f` (if needed) |
| G7.4 firmware service split breadth | `feature/fwsvc` / `fwsvc` | In progress | Multi-process/OS | `0x2780..0x27df` (if needed) |
| A5d.3 multi-ring/multi-outstanding async DMA | `feature/dmaq2` / `dmaq2` | In progress | Asset streaming/memory | `0x27e0..0x283f` (if needed) |
| G6.6r.3 ASTC 4-partition/float surface breadth | `feature/astc3` / `astc3` | In progress | Textures/materials | `0x2840..0x289f` (if needed) |
| G4.2g.3 cache-policy hint emission breadth | `feature/policyhints` / `policyhints` | In progress | Asset streaming/memory | `0x28a0..0x28ff` (if needed) |

### 11.4 Backlog structure

| Backlog item | Type | Trigger to promote to Ready |
|---|---|---|
| **A3.4** 4-scheduler SM, 64+ GPR/thread RF and multi-scheduler shell | Scale-out follow-up after banked RF/collector | A bounded opt-in scheduler/RF slice with default-cycle proof and exact corpus |
| **G6.2/G6** graphics-v2 umbrella (pipeline/conformance breadth, hardware geometry decision) | Umbrella | Split by concrete real-scenario gap (multi-subpass breadth, geometry/state breadth); hardware GS/TS only after measurement |
| **G7.5** kernel/driver ABI, live NVM/update and remaining firmware services | Follow-up after active batch-9 G7.4 split | Bounded kernel ABI or NVM/update slice with firmware/RTL/driver-path tests |
| **G5** general-compute breadth without tensor cores | Umbrella | Concrete workload slice (storage-image format/atomic breadth, RTL BDA, memory-model scopes) after G5.4.2 lands |
| **G8.3-G8.7** SoC V2 matrix, FPGA trial, CTS subset and release gate | Release umbrella (external/flow-blocked in part) | Long-budget SoC/fault/FPGA flow or clean-tree release slice; CTS remains blocked on pinned `DEQP_VK_BIN` |
| **G6.6q.4** production 4 TMUs/SM and shared L0 instruction cache | Follow-up after active batch-9 G6.6q.3 | Active L0 texture-cache slice lands and remaining gap is bounded with measured need |
| **G4.3/G4.4.4** coherent I/O fabric, ATS/PRI across engines and scanout translation | Follow-up after active batch-9 G4.4.3 and prior two-stage/ATS slices | Active nested PTE walk slice lands; remaining fabric/engine path bounded with acceptance |
| **G6.5j.4** full 4–8 px/cycle ROP throughput and per-fragment atomics | Follow-up after active batch-9 G6.5j.3 | Active wide early-Z/Hi-Z slice lands and remaining throughput gap has measured headroom |
| **G6.8/G8** tracked dEQP-VK graphics+general-compute CTS subset on RTL | **External-blocked** | Operator supplies pinned `DEQP_VK_BIN` and validation setup; harness already reports SKIP until then |

### 11.5 Batch cadence and evidence discipline

Parallel agents work on one branch/worktree each, commit with the required
trailer and leave branches clean; the integrator merges sequentially, resolves
MMIO conflicts by documented relocation plus disjointness tests, and performs
one rebuild and one combined targeted regression per batch. Every batch then
updates docs/06 (§9 evidence row and exact CTest/Python counts), the relevant
architecture/roadmap/ABI/docs, pushes master and moves completed board tasks to
Done. Host-only shortcuts, silent serialization, unadvertised-but-claimed
features, vendor names/acronyms or vendor tables/blobs are not accepted.
Tensor/MMA/cooperative-matrix/AI acceleration remains explicitly out of product
scope; legacy regression assets are not extended.

### 11.6 Batch-10 Ready-queue promotion pipeline

When batch 9 closes (all 11 slices merged, unified rebuild/targeted regression
and docs/06 evidence complete), promote a new bounded Ready wave from the
remaining Backlog using these scenario-first candidates:

| Candidate slice | Scenario | Why after batch 9 | Acceptance focus |
|---|---|---|---|
| **G6.6q.4a** physical four-TMU/SM or coherent shared L0 instruction-cache increment | Textures/materials | Builds on G6.6q.3 L0 texture cache and G6.6s requester contexts | Exact cache/requester semantics, measured contention/coherence evidence, loud unsupported combinations, default contracts unchanged |
| **G6.5j.4a** bounded per-fragment atomics or wide MSAA/MRT pairing | Real-time 3D | Extends G6.5j.3 early-Z/Hi-Z continuation toward real fill-rate breadth | Byte-exact serial equivalence, hazard/ordering matrix, measured speedup + fallback |
| **G5.xa** storage-image format/atomic breadth or RTL BDA path | General compute | Follows G5.4.2 descriptor/robustness breadth | Feature/query/validation matrix, RefBackend/RTL differentials, explicit loud gaps |
| **G7.5a** kernel/driver ioctl ABI or live NVM/update boundary | Multi-process/OS | Follows G7.4 firmware service split | Firmware/driver/RTL tests, fault/power-fail matrix, legacy paths/cycles unchanged |
| **G8.4.2a** partial gem5 event-queue/coherence integration or release-bundle hardening | Architecture/release | Follows timing v5 and release gate | Reproducible offline/structural validation, clean-tree manifest, honest non-full-engine scope |
| **G6.9g.3 / G6 scope** render-pass dependency/attachment breadth or geometry/state slice | Real-time 3D | Follows G6.9g.2 multi-subpass/input-attachment work | Strict Vulkan validation + RefBackend/RTL pixels, unsupported forms loud |

Ready tasks are only created after batch-9 combined verification; each carries
scenario, owned files, acceptance and a free MMIO reservation. Batch-10 agents
work in parallel worktrees with the same no-merge/push, clean-branch and
evidence rules; batch 11+ cycles repeat until all backlog items are either
implemented with evidence or explicitly external-blocked/archived.
