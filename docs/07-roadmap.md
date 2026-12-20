# Aurora GPU — Roadmap

Status: **bring-up baseline + production plan.** This document is the concise
execution summary. The **normative product plan for the current graphics-GPU
program** is [`21-graphics-gpu-plan.md`](21-graphics-gpu-plan.md) (P0–P5
phases, W1–W7 workstreams, graphics gap matrix). The broader technique/history
reference is [`13-real-gpu-roadmap.md`](13-real-gpu-roadmap.md) (gap analysis,
technique decisions D1–D14, G0–G8 work packages); the **verification** plan is
[`14-verification-plan.md`](14-verification-plan.md) (levels V0–V5, evidence
rules, current-stage table). The older M0–M6 and P0–P8 milestones are kept only
as clearly-labelled bring-up history and mapping.

**G0 is complete on revision `73bf4e2`** (strict gate 14/14 PASS, manifest
`build/g0/20261203T160702Z/manifest.json`). G1 is in progress, G2 is done for
the shipped shader set, G3 has a first partial slice (G3.1/G3.3/G3.6/G3.7, including
RTL divergence/reconvergence), and G8 has its first
increment (release gate + conformance plan); G4–G7 have bring-up foundations
only (Sv39 data-path MMU, general compute, raster/ROP, four-context MCU
firmware) and none meets its exit gate. "Implemented" below means the
documented bring-up workload runs at a fixed configuration; it is not a
production claim. The normative G8 status is
[roadmap §G8](13-real-gpu-roadmap.md#g8--validation-performance-conformance-and-release).

Counts on this revision: **391 Python tests (5 skipped)**, **31 CTest entries**
(8 skip without `aurora_sim`), plus the Verilator
system/unit tests recorded in [verification §9](06-verification.md#9-measured-bring-up-results-simulator).
Dates are deliberately absent: the plan is ordered by dependency and by the
architecture gate in §4, not by calendar time.

## 1. What exists today (bring-up baseline)

- **RTL (`AuroraTop`):** 1–2 CUs × 2–4 warps × 32 lanes, L1I/L1D, 32 KiB
  shared memory, lane coalescer, 32-bit atomics, per-CU Sv39 MMU on global data
  accesses, command processor + DrawEngine, rasterizer, ROP, and the `GpuMcu`
  PicoRV32 firmware processor (RTL-verified control path).
- **RTL (`AuroraSoC`):** RV32I core, 4 MiB on-chip SRAM, AXI4-Lite CSR path,
  two AXI4 memory masters, bare-metal firmware for MMIO and ring launches.
- **Software:** AISA assembler/emulator, `libaurora` (mock + simulator
  backends), Vulkan ICD with an LLVM-based SPIR-V→AISA compiler, host
  reference backend and compute `SimBackend`, `aurora-prof` counter analyzer.
- **Verification:** Python suite, CTest entries, Verilator system tests
  (vecadd/atomics/coalescer/triangle/cube/MMU/CP/SoC/MCU), standalone module
  benches for `SharedMem`, MMU, ROP and the CP, and the native gem5 L0 gate.
  Coverage, formal and CI are absent.

The precise per-workload numbers, limits and caveats are in
[verification §9](06-verification.md#9-measured-bring-up-results-simulator) and
[verification plan §5](14-verification-plan.md#5-current-stage-what-is-verified-today).
Do not read this inventory as a feature-complete GPU.

## 2. G0–G8 execution summary

This table is the index; [roadmap §4](13-real-gpu-roadmap.md#4-phased-roadmap-g0g8--execution-plan)
is normative and defines work packages, deliverables, exit criteria, risks and
explicit deferrals for every phase.

| Phase | Status | Focus | Exit gate | V-levels |
|---|---|---|---|---|
| **G0** Baseline freeze, measurement, relabelling | **done** | Freeze the bring-up baseline: manifest, gate re-run, counter baseline, relabel; **no architecture change** | Manifest + evidence table; reproducible counters; no unsupported claim | V0/V1 current + gem5 L0 |
| **G1** AISA v2, memory model, reference semantics | in progress | 128-bit warp-SIMT ISA, 64+ registers, uniform datapath, divergence/reconvergence, FP16/BF16/INT8 numerics, 64-bit flat addressing, scoped memory model; assembler, emulator, gem5 interpreter | Spec frozen; assembler round-trip; divergence + litmus vectors; gem5 L0 gate `--strict`; no RTL change needed | V0 + L0 |
| **G2** LLVM shader compiler | done for the shipped shader set | SPIR-V → LLVM IR → AISA backend; liveness RA, uniform-branch policy; legacy compiler removed | All loader/CTest entries run on LLVM; differential evidence recorded before legacy removal; pinned LLVM 18 toolchain | V0 + V5 CTest |
| **G3** Microarchitecture v2 | partial (G3.1/G3.3/G3.6/G3.7 first slice) | 4 schedulers/SM, GTO, scoreboards, operand collector, banked 256 KiB/SM RF, 16–32 warps, mask-stack reconvergence, MSHR/sectored L1, 64/128-bit LSU, banked shared memory, PMU | Unit/subsystem/system tests; calibrated model; occupancy/stall counters explain cycles; area/timing trial | V0/V1/V2 + V3 L1 |
| **G4** Memory/UMA, MMU/IOMMU, coherence | partial | Sliced write-back L2 + controller + ECC + zero/constant compression; I/O-coherent L2, non-coherent L1; shared GPU MMU + PASID/ASID + I-fetch translation (32-bit code VA, shared per-CU port) + shootdown; RISC-V IOMMU; 48-bit VA/PA | Litmus on gem5+RTL; IOMMU isolation; UMA boot; I-fetch/shootdown; ECC injection | V1/V2 + formal + V3 L1 |
| **G5** General Vulkan compute | partial | Storage buffers/images, atomics, shared memory, barriers, 64-bit integer/float where required, compute/graphics interop and robust feature validation; no matrix or AI accelerator | General-compute workloads on RTL and gem5 with counters; validation errors are failures; no host-only compute claim | V0/V1/V2 + V5 |
| **G6** Graphics v2 on the RTL path | partial (G6.1 assembly, G6.4 ROP v2, G6.6b/c TMU landed; raster/ROP/MSAA/geometry open) | Primitive assembly/clip/cull, top-left + 2×2 quads + perspective-correct, early-Z/Hi-Z, 4× MSAA, ROP resolve/compression, real TMUs/texture cache, geometry staging; graphics on the RTL ICD | Pixel-exact triangle/cube/textured/MSAA on RTL; graphics CTS subset; no host-only graphics claim | V1/V2 + V5 |
| **G7** Front-end, contexts, preemption, firmware | partial | RISC-V GSP firmware, multi-ring CP, per-process contexts/ASID/VMID, doorbells, boundary-first + compute workgroup-boundary preemption/restore (G7.7), per-context reset, power/clock gating; no RF/mid-DRAW save/restore | Multi-context isolation; bounded preemption latency; save/restore correct; reset recovers a hang; gem5 full-system context test | V1/V2 + V3 L1 |
| **G8** Validation, performance, conformance, release | partial (G8.1 release gate + conformance plan) | UVM/random/formal, random ISA differential RTL-vs-emulator, coverage, PMU/perf tooling, tracked dEQP-VK CTS subset, stress/soak, release criteria; **consumes [`14-verification-plan.md`](14-verification-plan.md)** | V0–V5 green for the release config; every earlier gate re-runs from clean; CTS expected-failure list; release evidence bundle | V0–V5 + release gate |

G0 now has a runnable evidence harness: `scripts/run_g0_gate.sh` writes a
manifest with revision, tool versions, artifact hashes and per-step results.
The current no-rebuild run is **partial** (the MCU row fails on a stale
prebuilt simulator and gem5 L0 is not built); see
[`15-g0-baseline.md`](15-g0-baseline.md). G0 is complete for the frozen
baseline; the frozen-SHA rebuild run is green.

G8.1 adds a release gate: `scripts/run_release_gate.sh` reuses the G0 matrix,
adds the Vulkan/LLVM/litmus/G3/L2/gem5 rows, checks expected counts and
artifact provenance, and writes a V0–V5 manifest with explicit SKIPs for stale
or missing evidence. See [`17-release-gate.md`](17-release-gate.md) and the
Vulkan subset plan [`17-conformance.md`](17-conformance.md). No CTS result or
calibrated timing number exists.

Ordering: G1 freezes the ISA before RTL/compiler ABI work; G2 may start on
AISA v1 and finish on v2; G3 may overlap G2; G5 and G6 need G2+G3+G4; G7 needs
G3+G4; G8 closes the program. The critical path is
**G0 → G1 → G3 → G4 → G5 → G8**, with **G7** co-critical at release and **G2**
the longest parallel tooling stream. The full workstream table is
[roadmap §4.2](13-real-gpu-roadmap.md#42-dependencies-critical-path-and-parallel-workstreams).

All Vulkan work uses only the standard extensions selected in
[roadmap D14](13-real-gpu-roadmap.md#d14--software-vulkan-13-core-subset--standard-extensions-cts-subset);
an extension is advertised only when the RTL path executes it. No vendor or
invented extension.

## 3. Bring-up history: M0–M6 (not the plan)

These milestones are **history**. They record what the bring-up baseline
delivered; a ✅ means the documented bring-up workload runs at a fixed
configuration, not that the production phase is complete. The production plan
continues the work in G0–G8.

| Milestone | State | What was delivered |
|---|---|---|
| M0 Skeleton | ✅ bring-up | Specs and subsystem docs, rootless toolchain bootstrap, Chisel elaboration, Verilator harness, assembler/emulator, Python suite |
| M1 SIMT core | ✅ bring-up | ALU/FP/MEM/CTRL/MISC subset matches the emulator for the tested kernels; vecadd and branch_loop complete with `STATUS.done` |
| M2 Compute | ✅ bring-up (bounded 2-D/3-D dispatch) | Workgroup dispatch with bounded 2-D/3-D grids/blocks and 3-D invocation builtins, 32 KiB shared memory, `BAR.SYNC`, 32-bit atomics, conservative coalescer; vecadd/SAXPY/reduction/atomics pass in RTL |
| M3 Graphics | ✅ bring-up core path | VS → rasterizer → FS → ROP with depth/blend, triangle and depth/cube demos, 32×32 SoC triangle; rasterizer gaps in §5 |
| M4 Vulkan | ✅ bring-up subset | ICD through the system loader, compute + headless graphics, `SimBackend` compute on RTL, FP16/INT8 storage and arithmetic, timeline/sync2, tracing |
| M6 Host / SoC | 🟡 partial | RV32I + GPU SoC (4 MiB SRAM) passes vecadd, triangle, CP ring and Sv39 MMU; in-GPU PicoRV32 firmware processor RTL-verified (contexts, CP ownership, command-boundary preemption). Target: UMA system memory; PCIe/DRM are not planned |

Milestone tags (`m1-compute`, `m2-compute`, `m3-graphics`, `m3-rop`, `m4-*`,
`m5-*`, `m6-*`, `m7-*`) mark checkpoints, not completion claims.

## 4. Validation policy and gem5 gate

Aurora has a **native gem5 model of the GPU for full-system simulation**: a
RISC-V CPU plus an `AuroraGPU` SimObject on shared UMA memory. It is a
**functional** model with analytical timing (atomic DMA, fixed per-instruction
adders), not a substitute for RTL and not a performance model. The authoritative
document is [`10-gem5.md`](10-gem5.md); the layered plan is
[`14-verification-plan.md`](14-verification-plan.md).

### 4.1 Required flow for every new instruction or architecture change

1. **Specify + golden vectors.** Update the ISA/architecture text, the
   assembler/emulator (`sw/aurora_asm/`) and the golden vectors first. The
   emulator is the functional reference.
2. **Pass the gem5 L0 architecture gate.** Run
   `thirdparty/aurora-gem5/tests/run_arch_gate.sh` against the native gem5
   model. Current vectors: vecadd, saxpy_f32, relu, shared_reduce, atomic_sum,
   isa_alu, isa_fp, isa_misc. The gate is pinned to
   `thirdparty/gem5` (`fed0e07`); evidence is in [`10-gem5.md`](10-gem5.md) §10.
3. **Then change and test the RTL/SoC.** RTL implementation, Verilator system
   tests, standalone module benches where they exist, and an SoC run if the
   change crosses the host interface.

A change without gem5-gate evidence is **not accepted**, even if the emulator
and RTL tests pass. Docs-only corrections are exempt. The gate applies to new
ISA instructions, MMU/coalescer/cache protocol changes, memory-model changes,
SoC-bus/UMA/memory-map changes, and new blocks (texture, DMA). Pure bug fixes that restore documented behaviour still
need the existing test commands but not a new gate run.

The functional gate (P0) stays mandatory in G0/G1. The calibrated timing model
(V3) is added on top; it does not replace the gate and is **not started**.

### 4.2 Bring-up-era plan (P0–P8): mapping and history only

The P-phase table is kept because its completed work is the baseline the G
phases build on. It is not the forward plan; use §2 for that.

| Phase | Work | State (bring-up) | Continues as |
|---|---|---|---|
| P0. gem5 architecture gate | Pinned gem5 submodule + native `AuroraGPU` SimObject, config, firmware, `run_arch_gate.sh` | ✅ implemented; still mandatory | G0/G1 gate; V3 calibration added by G8 |
| P1. Legacy accelerator path | Retained as unmaintained regression assets | 🟡 legacy only | none (out of product scope; see §8) |
| P2. Memory and MMU | I-fetch translation (32-bit code VA, shared per-CU port), ASIDs/privilege, hardware A/D, wide/unaligned coalescing | 🟡 partial (Sv39 on global data + fetch; wide accesses serialised; no shared MMU/fetch uTLB) | G1 (semantics), G3/G4 (implementation) |
| P3. Vulkan graphics on RTL | Graphics in `SimBackend`; top-left, perspective-correct, culling, far clip, early-Z | 🟡 partial (RTL ICD path with G6.1 assembly/clip/cull; top-left/perspective-correct/early-Z open) | G6 |
| P4. Textures / MSAA | Texture unit, samplers, texture cache, MSAA resolve, format expansion | 🟡 partial (RTL TMU: `TEX`/`TXL`/`TLD`/`TEX.GRAD`, mips/LOD/bias, trilinear, sRGB, BC1–BC5, bounded ASTC LDR all 14 standard 2D footprints, address modes, depth compare, bounded rotated elliptical derivative-covariance 1/2/4/8-tap anisotropy for `TEX.GRAD` (fixed U-axis maximum 1/2/4/8 for `TEX`/`TXL`), bounded 3D/volume U/V/W anisotropy, shadow-compare anisotropy and implicit-LOD cube shadow compare, 4 KiB 2-way cache; host RefBackend; anisotropy beyond the bounded 1/2/4/8-tap rotated ellipse/3D budget, ASTC HDR/non-standard footprints, GLSL 3D-shadow surface, 4 TMUs and RTL MSAA open) | G6 |
| P5. Performance | Complete counter set, trace, reproducible `aurora-prof` reports | 🟡 partial (functional counters) | G8 |
| P6. SoC / UMA integration | General-purpose system memory, memory map/coherence policy, interrupt controller, gem5 full-system | 🟡 partial (4 MiB SRAM SoC; UMA target) | G4 + G7 |
| P7. Build system | Additive Bazel path for host software | ✅ implemented (additive) | G0 (kept; not a G gate) |
| P8. LLVM shader compiler | SPIR-V → LLVM IR → AISA backend, legacy fallback | ⏳ not started / planned | G2 |

Historical rationale (still true for P0): the gate came before architecture
work, P1 was the nearest product-facing gap, P2 removed memory-model limits,
P3/P4 were meant to make RTL graphics real, P6 changed the memory map, and P7
was deliberately additive. The G plan reorders the *production* work: ISA and
compiler first (G1/G2), then microarchitecture and memory (G3/G4), then
general compute/graphics/front-end (G5–G7), with verification closing each phase.

## 5. Bring-up gaps (current state, not the full production gap list)

These are the concrete gaps in today's vertical slice. The production gap
analysis (what a real GPU does instead, and the tradeoffs) is
[`13-real-gpu-roadmap.md` §2](13-real-gpu-roadmap.md#2-gap-analysis-bring-up-baseline-vs-production-grade-gpu).

| # | Gap | State / consequence |
|---|---|---|
| 1 | Divergence/reconvergence | **G3.3/G3.3b RTL slice landed:** `BSSY`/`BSYNC`/`PBREAK` with a per-warp mask stack (depth 8), a bounded continuation list, `BALLOT.SYNC`/`MATCH.ANY`/all six `REDUX` selectors over the active/path mask, and per-lane `EXIT` codes via `S2R %exitcode`. **G2.4 compiler slice landed:** the LLVM pipeline lowers structured non-uniform branches and loops to those regions. Missing: per-thread PCs (deferred), unstructured/irreducible CFG, and compiler lowering of the subgroup ops |
| 2 | I-fetch MMU | **G4.4b RTL slice landed:** global `LDG`/`STG` and instruction fetch translate under `useMmu` when `MMU_ENABLE=1`; the L1I is PA-indexed/tagged, fetch faults map to ISA code 3 and `MMU_FAULT[17]` is `exec`. Code VA is 32-bit; shared/constant accesses stay physical and there is no fetch uTLB or shared GPU MMU yet |
| 3 | MMU details | 1 GiB/2 MiB/4 KiB leaves work; the G4.4 first increment adds ASIDs, global entries, flush-by-ASID and U/S+SUM/MXR checks. Hardware A/D updates and remote/device shootdown remain; Sv39 only (39 translated bits of the 48-bit container) (G4) |
| 4 | Coalescer phase 2 | Only 4-byte-aligned global 32-bit accesses group; same-word stores, >4-byte widths, unaligned lanes, atomics and shared/constant use the serialised fallback; one outstanding request (G3) |
| 5 | 64-bit/128-bit memory | `LDG`/`STG`/`LDS`/`STS`/`LDC` with `typ=6/7` are aligned 32-bit word transactions on the serialised lane path (no line coalescing). `LDGSTS`, `LDL`, `STL`, `LDSM` remain unimplemented (G3/G5) |
| 6 | Textures / MSAA | **RTL TMU increments 1–8 (G6.6b–i):** class-5 `TEX`/`TXL`/`TLD`/`TEX.GRAD` execute on a per-CU TMU with a 4 KiB 2-way read-only cache (2 MSHRs), RGBA8/BC1–BC5/bounded ASTC LDR all 14 standard 2D footprints nearest/bilinear/trilinear, mips/LOD/bias, sRGB, address modes, depth compare (all ops, R8/R16/D16/D32, 2×2 linear PCF) and bounded anisotropic filtering (derivative-ratio U/V major-axis selection and 1/2/4 taps for `TEX.GRAD`; fixed U-axis maximum for `TEX`/`TXL`), all on the exact Q16.16/integer contract; raw, TB and ICD tests compare against the fixed-point model. Full rotated elliptical anisotropy (arbitrary eigenvector direction/minor-axis filtering), ASTC HDR/non-standard footprints, 4 TMUs/SM and RTL MSAA remain open |
| 7 | Vulkan graphics on RTL | **Landed for the triangle/cube subset (G6):** `vkCmdDraw` on `AURORA_VK_BACKEND=sim` drives the A20 rasterizer, AISA VS/FS and RTL ROP (64×64 demos, pixel-checked). Textures, MSAA, geometry and early-Z remain; the non-ICD `tests/graphics/` demos still exercise the raw stage scripts |
| 8 | Rasterizer features | G6.1 assembly/clip/cull landed in front of the rasterizer; the rasterizer itself has no top-left fill rule, perspective-correct interpolation or early-Z, and depth is copied from v0 and tested in the ROP (G6) |
| 9 | Legacy matrix acceleration | Out of product scope; retained as unmaintained regression only, not a roadmap driver |
| 10 | Legacy matrix API path | Out of product scope; not advertised or developed |
| 11 | Atomics/fences | 32-bit only in RTL; the SoC AXI bridge does a best-effort RMW, so device-scope atomicity across masters is phase 2; `MEMBAR` is a no-op (G4) |
| 12 | L2 integration | Shared 256 KiB **4-way set-associative** write-back L2 integrated in `AuroraTop` (G4.2): exact LRU, four MSHR fill entries (merge + hit-under-miss), all device masters merge into one stream, atomics are forwarded, MMU/CP/raster/ROP traffic passes through, dirty lines flush at host-visible boundaries, `L2_*`/MSHR counters; hashed slices/banks, ECC, sectors and a memory controller remain G4.2 |
| 13 | Host platform / UMA | The SoC shares 4 MiB on-chip SRAM; general-purpose system memory (DRAM/UMA), its coherence policy and the SoC interrupt controller are not implemented (G4/G7) |
| 14 | Verification depth | No Chisel module unit tests, no random ISA differential RTL-vs-emulator, no functional coverage, no formal, no CI (per project direction) (G8) |
| 15 | Product claims | No Vulkan CTS, benchmark or hardware-FLOPS claim; the perf counters are a functional snapshot, not a PMU (G8) |
| 16 | Launch geometry | Bounded 2-D/3-D dispatch landed across the AISA/CP/host/CU path (per-axis grid/block fields, x-fastest order, 3-D invocation builtins, `dispatch3d_host`/`dispatch3d_rtl`); larger limits remain future work (G7) |
| 17 | GPU firmware processor | Implemented and RTL-verified for the bring-up scope: PicoRV32, four contexts, mailbox, CP ownership, command-boundary preemption, context restore (`--mcu-test`, 26 stages). Production gaps: MCU I-cache/MPU/ECC, hardware multi-ring contexts, mid-command preemption, IOMMU on the aperture, interrupt-driven mailbox, power/clock gating — see [docs/11-gpu-mcu.md](11-gpu-mcu.md) (G7) |

## 6. Non-goals

### 6.1 Bring-up baseline

- Full Vulkan conformance or a CTS pass (no CTS run).
- Windows/display drivers, ray tracing, video decode.
- Host cache coherence, ECC and IOMMU are **not implemented**; they are G4
  requirements, not permanent non-goals. The v1 UMA assumption is explicit
  fences/uncached mappings.
- Performance targets or hardware FLOPS numbers.
- Discrete PCIe/VRAM cards, MSI-X and Linux DRM: not part of this roadmap. A
  PCIe transport is at most an optional long-term note in
  [`09-host-integration.md`](09-host-integration.md).

### 6.2 Deferred in the production plan

Full CTS conformance (a tracked subset is the target), ray tracing, mesh
shaders, video, multi-GPU, chiplets, per-thread-PC independent thread
scheduling, TBDR, sparse matrix formats, FP64 and vendor-specific extensions.
The full list is
[`13-real-gpu-roadmap.md` §6.1](13-real-gpu-roadmap.md#61-non-goals-for-the-real-gpu-v2-program).

### 6.3 What would make it a toy

The explicit failure-mode list is
[`13-real-gpu-roadmap.md` §6.2](13-real-gpu-roadmap.md#62-what-would-make-it-a-toy):
a scalar-only matrix API, no divergence, no L2/MSHRs, no coherence story,
no contexts/preemption, host-only graphics, no texture/MSAA, a functional-only
gem5 model used for performance claims, an LLVM-based shader compiler as the
only compiler, claims without CTS/workload/counters, and no implementation
target.

## 7. Where to start

- Production plan and technique decisions: [`13-real-gpu-roadmap.md`](13-real-gpu-roadmap.md).
- Verification levels, evidence rules and current coverage:
  [`14-verification-plan.md`](14-verification-plan.md).
- Exact bring-up commands: [`06-verification.md`](06-verification.md).
- gem5 model and L0 gate: [`10-gem5.md`](10-gem5.md).
- Current vs target architecture: [`02-architecture.md`](02-architecture.md).
- SoC/UMA contract: [`09-host-integration.md`](09-host-integration.md).
- Why gem5 gates ISA changes: §4 above.

## 8. Legacy, out of product scope

The bring-up accelerator path is retained as unmaintained regression history.
It does not gate this roadmap, is not advertised and is not developed further.

- **M5 AI (legacy):** INT8 + FP16 `MMA.M16N8K16` in assembler/emulator/gem5/RTL;
  tiled GEMM kernels; numerics and RTL/emulator differentials; 64/128-bit
  shared staging. Open legacy items: BF16/FP8/TF32/INT4, `ldmatrix`/swizzle,
  async copies, RTL cooperative matrix, multi-warp MMA.
- **MMA gap (legacy):** INT8 and FP16 `M16N8K16` in RTL and gem5 (FP16 is a
  16-cycle FP32 chain); TF32/`MMA.SYNC`/`WMMA.LOAD`/`WMMA.STORE` reserved; no
  packed INT8 destination; the unit stays gated out of the default Verilator
  config.
- **Cooperative matrix (legacy):** `VK_KHR_cooperative_matrix` is advertised
  for 16×16×16 Subgroup tiles and lowered to two `MMA.M16N8K16` ops; the Vulkan
  runtime executes the lowering on the RefBackend. The RTL `SimBackend` path,
  packed-fragment staging (`LDSM`/`WMMA.LOAD`) and wider-K encodings remain
  open and are not planned.
- **gem5 gate (legacy):** the `mma_f16` vector is a legacy regression vector and
  is not part of the product gate list in §4.1.
