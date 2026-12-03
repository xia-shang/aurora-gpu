# Aurora GPU — Roadmap

Status: M0–M6 describe the **bring-up baseline**. M0–M3 are complete; M4 is
complete for the documented compute subset and the headless graphics subset;
M5 is complete for INT8 MMA and in progress for FP16/larger shapes; M6's host
target is now an SoC-integrated GPU sharing general-purpose system memory with
the CPU (UMA), not a discrete PCIe card. The RV32I `AuroraSoC` is the current
vehicle; PCIe/DRM are not near-term items. This document's forward plan is the
**G0–G8 production roadmap** in
[`docs/13-real-gpu-roadmap.md`](13-real-gpu-roadmap.md); the older P0–P8 plan
is preserved in §5.2 and mapped into G phases. Counts below are verified on
this revision:
205 Python tests (3 skipped), 17 CTest entries (3 skip without `aurora_sim`),
212 `libaurora` mock checks and the simulator integration.

Dates are deliberately absent. The forward plan is ordered by dependency and by
the architecture gate in §4, not by calendar months.

## 1. Milestones

| Milestone | State | What is actually done |
|---|---|---|
| M0 Skeleton | ✅ Implemented | Specs and subsystem docs, rootless toolchain bootstrap (`scripts/bootstrap-toolchain.sh`), Chisel elaboration, Verilator harness, assembler/emulator, Python suite |
| M1 SIMT core | ✅ Implemented | ALU/FP/MEM/CTRL/MISC subset matches the emulator for the tested kernels; vecadd and branch_loop complete with `STATUS.done` |
| M2 Compute | ✅ Implemented (1-D dispatch) | Workgroup dispatch, 32 KiB shared memory, `BAR.SYNC`, 32-bit global/shared atomics, conservative 32-lane coalescer; vecadd/SAXPY/shared reduction/atomics/coalescer pass in RTL |
| M3 Graphics | ✅ Core path | VS → rasterizer → FS → ROP with depth test/blending, triangle and depth/cube demos, 32×32 SoC triangle; see the rasterizer gaps in §3 |
| M4 Vulkan | ✅ Documented subset | ICD through the system loader, compute + headless graphics (triangle, depth-tested cube), `SimBackend` compute on the RTL, LLM extensions (FP16/INT8 storage+math, INT8 dot), `VK_KHR_cooperative_matrix` lowered to AISA MMA (INT8→INT32 and FP16→FP32), timeline/sync2, tracing/profiler |
| M5 AI | 🟡 INT8 + FP16 MMA done, pipeline open | `MMA.M16N8K16` INT8 and FP16 in assembler/emulator/gem5/RTL, tiled GEMM kernels (`gemm_mma.s`, `gemm_mma_f16.s`), numerics + RTL/emulator differentials, Vulkan cooperative matrix lowered onto both MMA paths and 128/64-bit staging widths in the LSU. Open: FP8/BF16/TF32/INT4, `ldmatrix`/swizzle, async copies, RTL `SimBackend` cooperative matrix, multi-warp MMA |
| M6 Host / SoC | 🟡 UMA target, SRAM today | RV32I + GPU SoC (`AuroraSoC`) with AXI4-Lite/AXI4 passes vecadd, triangle, CP ring and Sv39 MMU; the target is a GPU on the SoC interconnect sharing general-purpose system memory with the CPU; PCIe/DRM are not in the plan |

### 1.1 Implemented inventory (short)

- **RTL (`AuroraTop`):** 1–2 CUs × 2–4 warps × 32 lanes, L1I/L1D, 32 KiB
  shared memory, lane coalescer, 32-bit atomics, per-CU Sv39 MMU on global data
  accesses, command processor + DrawEngine, rasterizer, ROP.
- **RTL (`AuroraSoC`):** RV32I core, 4 MiB SRAM, AXI4-Lite CSR path, two AXI4
  memory masters, bare-metal firmware for MMIO and ring launches.
- **RTL (`GpuMcu`, WIP):** pinned PicoRV32 firmware/front-end processor with a
  16 KiB SRAM, four GPU contexts, CP ring ownership/doorbell/fence/status, a
  256 MiB UMA aperture, and host boot/mailbox/context/preemption registers.
- **Verification:** 205 Python tests; 17 CTest entries; Verilator system tests
  for vecadd/atomics/coalescer/triangle/cube/MMU/CP/SoC; standalone Verilator
  benches for `SharedMem` atomics, MMU, ROP and the CP.
- **Software:** AISA assembler/emulator, `libaurora` (mock + simulator
  backends), Vulkan ICD with SPIR-V→AISA compiler, host reference backend and
  compute `SimBackend`, `aurora-prof` perf analyzer.

## 2. What "complete" means for the bring-up baseline

A milestone is complete when its documented workload runs and is checked by a
command in [`docs/06-verification.md`](06-verification.md). It does **not** mean
the target architecture is complete, and it is not a production-GPU claim. In
particular, the RTL rasterizer is a bring-up implementation (no top-left rule,
no perspective-correct interpolation, no back-face culling, no far-plane clip,
no early-Z), and the Vulkan graphics path runs on the host reference
rasterizer, not on the RTL. The production requirements are in
[`docs/13-real-gpu-roadmap.md` §2](13-real-gpu-roadmap.md#2-gap-analysis-bring-up-baseline-vs-production-grade-gpu).

## 3. Bring-up gaps

These are the gaps in the current vertical slice. They are the *starting
state*, not the production gap list: the production gap analysis (what a real
GPU does instead, and the tradeoffs) is
[`docs/13-real-gpu-roadmap.md` §2](13-real-gpu-roadmap.md#2-gap-analysis-bring-up-baseline-vs-production-grade-gpu).

| # | Gap | State / consequence |
|---|---|---|
| 1 | Divergence/reconvergence | `BRA.P` faults on divergence; `BSSY`/`BSYNC` reserved. Shaders must be warp-uniform |
| 2 | I-fetch MMU | Global `LDG`/`STG` translate under `useMmu`; instruction fetch, shared and constant accesses stay physical. No ASIDs or privilege checks (all requests supervisor) |
| 3 | MMU details | 1 GiB/2 MiB/4 KiB leaves work, but there are no ASIDs, no privilege checks, no hardware A/D updates and no remote shootdown; Sv39 only (39 translated bits of the 48-bit container) |
| 4 | Coalescer phase 2 | Only 4-byte-aligned global 32-bit accesses group; same-word store groups, >4-byte widths, unaligned lanes, atomics and shared/constant accesses use the serialised fallback; one outstanding request |
| 5 | 64-bit/128-bit memory | `LDG`/`STG`/`LDS`/`STS`/`LDC` with `typ=6/7` are implemented as aligned 32-bit word transactions on the serialised lane path (no line coalescing for wide accesses). `LDGSTS`, `LDL`, `STL`, `LDSM` remain unimplemented |
| 6 | Textures / MSAA | `TEX`/`TXL`/`TLD` fault with illegal instruction; no sampler, texture cache or multisampling |
| 7 | Vulkan graphics on RTL | `SimBackend` is compute-only; graphics pipelines are rejected. The RTL rasterizer/ROP is exercised by the non-ICD `tests/graphics/` demos |
| 8 | Rasterizer features | Current RTL: no top-left fill rule, no back-face culling, no perspective-correct interpolation, no far-plane clip, no early-Z; depth is copied from v0 and tested in the ROP |
| 9 | MMA | INT8 and FP16 `M16N8K16` are implemented in RTL and gem5 (FP16 is a 16-cycle FP32 accumulation chain); TF32/`MMA.SYNC`/`WMMA.LOAD`/`WMMA.STORE` reserved; no packed INT8 destination; no FP8/BF16/INT4; MMA stays gated out of the default Verilator system config (standalone bench + opt-in build) |
| 10 | Cooperative matrix | `VK_KHR_cooperative_matrix` is advertised for 16×16×16 Subgroup tiles: INT8→INT32 and FP16→FP32 lower to two `MMA.M16N8K16` ops, both implemented in the RTL `MMAUnit` and gem5, and the Vulkan staging widths (128-bit `LDS`/`STS`, gemm_mma_f16.s) now work in RTL. The Vulkan runtime still executes the lowering on the RefBackend; the RTL `SimBackend` cooperative-matrix path, packed-fragment staging (`LDSM`/`WMMA.LOAD`) and wider-K encodings remain open |
| 11 | Atomics/fences | 32-bit only in RTL; the SoC AXI bridge does a best-effort RMW, so device-scope atomicity across masters is phase 2; `MEMBAR` is a no-op |
| 12 | L2 integration | `L2` exists in `Memory.scala` but `AuroraTop` bypasses it and exposes two 512-bit memory masters |
| 13 | Host platform / UMA | The SoC shares 4 MiB on-chip SRAM today; general-purpose system memory (DRAM/UMA), its cache/coherence policy and the SoC interrupt controller are not implemented. There is no PCIe/VRAM path in the plan |
| 14 | Verification depth | No Chisel module unit tests, no ISA differential RTL-vs-emulator random suite, no functional coverage, no CI (per project direction) |
| 15 | Product claims | No Vulkan CTS, benchmark or hardware-FLOPS claim is made; the perf counters are a functional snapshot |
| 16 | Launch geometry | The RTL launch registers and `SimBackend` are 1-D (`GRID`/`BLOCK` scalars); 2-D/3-D dispatch descriptors are target (`docs/cp-abi.md` reserves the fields) |
| 17 | GPU firmware processor | WIP: source for the PicoRV32 `GpuMcu`, firmware scheduler, host mailbox/context window and gem5 functional model is committed; build/elaborate/Verilator/gem5 verification is pending. Production gaps: MCU I-cache/MPU/ECC, hardware multi-ring contexts, mid-command preemption, IOMMU on the aperture, interrupt-driven mailbox — see [docs/11-gpu-mcu.md](11-gpu-mcu.md) |

## 4. Validation policy: gem5 is the pre-RTL architecture gate

Aurora has a **native gem5 model of the GPU itself for full-system
simulation**: a RISC-V CPU plus an `AuroraGPU` SimObject in gem5, where the GPU
executes AISA kernels against gem5's shared system memory (UMA). It is a
functional model with analytical timing, not a substitute for the RTL. The
authoritative document is [`10-gem5.md`](10-gem5.md).

**Required flow for every new instruction or architecture change:**

1. **Specify + golden vectors.** Update the ISA/architecture text, the
   assembler/emulator (`sw/aurora_asm/`) and the emulator golden vectors first.
   The emulator is the functional reference.
2. **Pass the gem5 architecture gate.** Run
   `thirdparty/aurora-gem5/tests/run_arch_gate.sh` against the native gem5
   model: the same AISA kernels must execute correctly on the gem5 GPU
   SimObject and its memory system. Verified vectors: vecadd, saxpy_f32,
   relu, shared_reduce, atomic_sum, isa_alu, isa_fp, isa_misc. See
   [`10-gem5.md`](10-gem5.md) §8. gem5 is a git submodule pinned at
   `thirdparty/gem5/` (commit `fed0e07`), so the gate builds from
   `thirdparty/aurora-gem5/`.
3. **Then change and test the RTL/SoC.** Only after step 2 is green: RTL
   implementation, Verilator system tests, standalone module benches where they
   exist, and an SoC run if the change crosses the host interface.

A change without gem5 gate evidence is **not accepted**, even if the emulator
and RTL tests pass. Docs-only corrections are exempt. The gate applies to new
ISA instructions, MMU/coalescer/cache protocol changes, memory-model changes,
SoC-bus/UMA/memory-map changes, and new accelerator blocks (MMA/cooperative
matrix, texture, DMA); pure bug fixes that restore documented behaviour still
need the existing test commands but not a new gate run.

This functional gate (P0) stays mandatory in the production roadmap (G0/G1).
[`docs/13-real-gpu-roadmap.md` §5](13-real-gpu-roadmap.md#5-gem5-strategy-from-functional-model-to-calibrated-architecture-model)
adds the timing/cycle-level calibration levels on top of it; it does not
replace the gate.

## 5. Forward plan


The production plan is defined in full in
[`docs/13-real-gpu-roadmap.md` §4](13-real-gpu-roadmap.md#4-phased-roadmap-g0g8):
scope, chosen techniques, exit criteria, validation gate and dependencies for
each phase. This table is the index; the other document is normative.

| Phase | Focus | Exit gate | State |
|---|---|---|---|
| G0. Baseline freeze, measurement and relabelling | Freeze/label the bring-up baseline; keep the gem5 functional gate and RTL suites green; add the microbenchmark/stats harness; no architecture change | Existing `run_arch_gate.sh` + Verilator/SoC/Python/CTest suites; documented baseline counters | Done/ongoing (this tree) |
| G1. AISA v2, memory model, reference semantics | 128-bit warp-SIMT ISA, 64+ registers, uniform datapath, divergence/reconvergence, FP16/BF16/FP8/TF32/INT8/INT4, 64-bit flat addressing, scoped memory model; assembler/emulator/gem5 interpreter | Emulator golden vectors + native gem5 gate (extended); divergence and memory-model litmus vectors | New |
| G2. LLVM shader compiler | SPIR-V → LLVM IR (SPIRV-LLVM-Translator) → AISA backend; divergence, uniform analysis, RA/scheduling, cooperative-matrix lowering; legacy compiler fallback | Compiler differential + same Vulkan CTest suite on both compilers; gem5 gate for new ISA/ABI | New (was P8) |
| G3. Microarchitecture v2 | 4 schedulers/SM, GTO, scoreboards, operand collector, banked 256 KiB/SM RF, 16–32 warps, mask-stack reconvergence, MSHR/sectored L1, 64/128-bit LSU, banked shared memory, PMU counters | RTL unit/system tests + calibrated cycle model + area/timing trial | New |
| G4. Memory/UMA, MMU/IOMMU, coherence | Sliced write-back L2 + memory controller + ECC + zero/constant compression; I/O-coherent L2, non-coherent L1; shared GPU MMU + PASID/ASID + I-fetch translation + shootdown; RISC-V IOMMU; 48-bit VA/PA | gem5 first, then RTL litmus/IOMMU/ECC tests; UMA boot | New (was P2/P6) |
| G5. Compute/tensor + LLM | FP16/BF16/FP8/TF32/INT8/INT4 MMA, FP32 accumulate, `ldmatrix`, TMA-class async copy + `mbarrier`, cooperative matrix → MMA, standard LLM Vulkan extensions | gem5 ISA gate + RTL numerics/system tests + compiler + CTS subset; stated-workload perf report or no claim | New (was P1) |
| G6. Graphics v2 on the RTL path | Primitive assembly/clip/cull, top-left + 2×2 quads + perspective-correct, early-Z/Hi-Z, 4× MSAA, ROP resolve/compression, real TMUs/texture cache, geometry/tessellation staging; graphics on the RTL ICD | RTL pixel-exact tests + graphics CTS subset; no host-only graphics claim | New (was P3/P4) |
| G7. Front-end, contexts, preemption, firmware | RISC-V GSP firmware, multi-ring hardware CP, per-process contexts/ASID/VMID, doorbells, boundary-first preemption, save/restore, per-context reset, power/clock gating | gem5 full-system + RTL context/preemption/fault-injection tests | New |
| G8. Validation, performance, conformance, release | UVM/random/formal, random ISA differential RTL-vs-emulator, coverage, PMU/perf tooling, tracked dEQP-VK CTS subset, stress/soak, release criteria | Full gate matrix re-run; CTS expected-failure list; no toy failure mode on the supported path | New (was P5) |

Ordering: G1 freezes the ISA before RTL/compiler work. G2 and G3 may overlap
after G1. G5 and G6 depend on G2+G3+G4. G7 depends on G4+G3. G8 closes the
program. The G-phase details, risks and the gem5 functional → timing →
cycle-level strategy are in
[`13-real-gpu-roadmap.md`](13-real-gpu-roadmap.md) §3–§5.

### 5.2 Bring-up-era plan (P0–P8) — preserved and mapped

The P-phase table is kept because its completed work is the baseline the G
phases build on. Completed items are labelled *bring-up baseline*; the
right-hand column shows where each item continues.

| Phase | Work | State | Continues as |
|---|---|---|---|
| P0. gem5 architecture gate | Pinned `thirdparty/gem5` submodule + `thirdparty/aurora-gem5` native `AuroraGPU` SimObject, config, firmware and tests; `run_arch_gate.sh` | ✅ Implemented (bring-up baseline; still mandatory) | G0/G1 gate; timing/calibration added by G8 |
| P1. LLM / matrix | `VK_KHR_cooperative_matrix` lowering and advertising; FP16 `MMA.M16N8K16.F16` RTL; wider-K encodings; tiled kernels and numerics coverage | 🟡 Partial (INT8+FP16 MMA in RTL/gem5; wider-K, FP8 and RTL coopmat pipeline open) | G1 (encodings) + G2 (lowering) + G5 (implementation) |
| P2. Memory and MMU | I-fetch translation, ASIDs/privilege, hardware A/D updates, 64-bit `LDG`/`STG`, same-word store coalescing, >4-byte and unaligned lane groups | 🟡 Partial (Sv39 on global data; wide accesses land as serialised word transactions) | G1 (semantics) + G3/G4 (implementation) |
| P3. Vulkan graphics on RTL | Graphics support in `SimBackend`; ICD graphics pipelines on the RTL; top-left fill rule, perspective-correct interpolation, back-face culling, far-plane clip, early-Z | 🟡 Partial (RTL demo path; ICD graphics on host) | G6 |
| P4. Textures / MSAA | Texture unit and samplers, texture cache, MSAA resolve, format expansion | ⏳ Not started | G6 |
| P5. Performance | Extend the counter set and trace where it changes observable behaviour; keep `aurora-prof` reports reproducible | 🟡 Partial (functional counters) | G8 |
| P6. SoC / UMA integration | General-purpose system memory behind the SoC interconnect; memory map and cache/coherence policy; interrupt controller and boot firmware; gem5 full-system model | 🟡 Partial (4 MiB SRAM SoC; UMA target) | G4 + G7 |
| P7. Build system | Additive Bazel path for host software: `libaurora`, `aurora-prof`, Vulkan core libraries/tests, `manual` gem5 wrappers; sbt/Verilator/CMake/SCons stay canonical for RTL/simulation | ✅ Implemented (additive; bring-up baseline) | G0 (kept; not a G gate) |
| P8. LLVM shader compiler | Replace the hand-written SPIR-V→AISA lowering with an **LLVM-based compiler**: SPIR-V → LLVM IR (SPIRV-LLVM-Translator) → LLVM optimization → Aurora AISA backend/target; use it for Vulkan compute/graphics shaders including LLM kernels, with the current compiler kept as a fallback | ⏳ Planned | G2 |

Historical rationale (still true for P0): P0 established the validation gate
before architecture work, P1 was the nearest product-facing gap, P2 removed
memory-model limitations that LLM and graphics depend on, P3/P4 were intended
to make the RTL graphics path real, P6 changed the memory map and validation
model, and P7 was deliberately additive. The G plan reorders the *production*
work: ISA and compiler first (G1/G2), then microarchitecture and memory
(G3/G4), then tensor/graphics/front-end (G5–G7), with validation closing each
phase.

## 6. Non-goals

### 6.1 Bring-up baseline

- Full Vulkan conformance or a CTS pass (the bring-up path has no CTS run).
- Windows/display drivers, ray tracing, video decode.
- Host cache coherence, ECC and IOMMU are **not implemented in the bring-up
  path**; they are G4 requirements of the production plan, not permanent
  non-goals. The v1 UMA assumption is explicit fences/uncached mappings.
- Performance targets or hardware FLOPS numbers.
- Discrete PCIe/VRAM cards, MSI-X and Linux DRM: not part of this roadmap. A
  PCIe transport is at most an optional long-term note in
  [`docs/09-host-integration.md`](09-host-integration.md) §8.

### 6.2 Deferred in the production plan

Full CTS conformance (a tracked subset is the target), ray tracing, mesh
shaders, video, multi-GPU, chiplets, per-thread-PC independent thread
scheduling, tile-based deferred rendering, sparse tensor formats, FP64 and
vendor-specific extensions. The full non-goal list is
[`13-real-gpu-roadmap.md` §6.1](13-real-gpu-roadmap.md#61-non-goals-for-the-real-gpu-v2-program).

### 6.3 What would make it a toy

The explicit failure-mode list is
[`13-real-gpu-roadmap.md` §6.2](13-real-gpu-roadmap.md#62-what-would-make-it-a-toy):
scalar-only cooperative matrix, no divergence, no L2/MSHRs, no coherence
story, no contexts/preemption, host-only graphics, no texture/MSAA, a
functional-only gem5 model used for performance claims, a hand-written shader
emitter as the only compiler, claims without CTS/workload/counters, and no
implementation target.

See [`docs/13-real-gpu-roadmap.md`](13-real-gpu-roadmap.md) for the production
gap analysis, technique decisions and G0–G8 plan;
[`docs/06-verification.md`](06-verification.md) for the commands that gate each
area; [`docs/02-architecture.md`](02-architecture.md) for the current vs target
architecture; [`docs/09-host-integration.md`](09-host-integration.md) for the
SoC/UMA contract; and [`docs/10-gem5.md`](10-gem5.md) for the gem5 model and
architecture gate.
