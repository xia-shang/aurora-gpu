# Aurora GPU — Roadmap

Status: M0–M3 are complete; M4 is complete for the documented compute subset and
the headless graphics subset; M5 is complete for INT8 MMA and in progress for
FP16/larger shapes; M6's host target is now an SoC-integrated GPU sharing
general-purpose system memory with the CPU (UMA), not a discrete PCIe card.
The RV32I `AuroraSoC` is the current vehicle; PCIe/DRM are not near-term items.
Counts below are verified on this revision:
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
| M4 Vulkan | ✅ Documented subset | ICD through the system loader, compute + headless graphics (triangle, depth-tested cube), `SimBackend` compute on the RTL, LLM extensions (FP16/INT8 storage+math, INT8 dot), timeline/sync2, tracing/profiler; cooperative matrix remains open |
| M5 AI | 🟡 INT8 done, FP16 open | `MMA.M16N8K16` INT8 in assembler/emulator/RTL, tiled GEMM kernel and numerics tests; FP16 MMA is emulator-only; no FP16 RTL path |
| M6 Host / SoC | 🟡 UMA target, SRAM today | RV32I + GPU SoC (`AuroraSoC`) with AXI4-Lite/AXI4 passes vecadd, triangle, CP ring and Sv39 MMU; the target is a GPU on the SoC interconnect sharing general-purpose system memory with the CPU; PCIe/DRM are not in the plan |

### 1.1 Implemented inventory (short)

- **RTL (`AuroraTop`):** 1–2 CUs × 2–4 warps × 32 lanes, L1I/L1D, 32 KiB
  shared memory, lane coalescer, 32-bit atomics, per-CU Sv39 MMU on global data
  accesses, command processor + DrawEngine, rasterizer, ROP.
- **RTL (`AuroraSoC`):** RV32I core, 4 MiB SRAM, AXI4-Lite CSR path, two AXI4
  memory masters, bare-metal firmware for MMIO and ring launches.
- **Verification:** 205 Python tests; 17 CTest entries; Verilator system tests
  for vecadd/atomics/coalescer/triangle/cube/MMU/CP/SoC; standalone Verilator
  benches for `SharedMem` atomics, MMU, ROP and the CP.
- **Software:** AISA assembler/emulator, `libaurora` (mock + simulator
  backends), Vulkan ICD with SPIR-V→AISA compiler, host reference backend and
  compute `SimBackend`, `aurora-prof` perf analyzer.

## 2. What "complete" means here

A milestone is complete when its documented workload runs and is checked by a
command in [`docs/06-verification.md`](06-verification.md). It does **not** mean
the target architecture is complete. In particular, the RTL rasterizer is a
bring-up implementation (no top-left rule, no perspective-correct interpolation,
no back-face culling, no far-plane clip, no early-Z), and the Vulkan graphics
path runs on the host reference rasterizer, not on the RTL.

## 3. Current gaps

| # | Gap | State / consequence |
|---|---|---|
| 1 | Divergence/reconvergence | `BRA.P` faults on divergence; `BSSY`/`BSYNC` reserved. Shaders must be warp-uniform |
| 2 | I-fetch MMU | Global `LDG`/`STG` translate under `useMmu`; instruction fetch, shared and constant accesses stay physical. No ASIDs or privilege checks (all requests supervisor) |
| 3 | MMU details | 1 GiB/2 MiB/4 KiB leaves work, but there are no ASIDs, no privilege checks, no hardware A/D updates and no remote shootdown; Sv39 only (39 translated bits of the 48-bit container) |
| 4 | Coalescer phase 2 | Only 4-byte-aligned global 32-bit accesses group; same-word store groups, >4-byte widths, unaligned lanes, atomics and shared/constant accesses use the serialised fallback; one outstanding request |
| 5 | 64-bit memory | RTL faults on `LDG.64`/`STG.64`; `LDGSTS`, `LDL`, `STL`, `LDSM` are unimplemented. The Vulkan `SimBackend` avoids 64-bit ALU ops with narrow addressing |
| 6 | Textures / MSAA | `TEX`/`TXL`/`TLD` fault with illegal instruction; no sampler, texture cache or multisampling |
| 7 | Vulkan graphics on RTL | `SimBackend` is compute-only; graphics pipelines are rejected. The RTL rasterizer/ROP is exercised by the non-ICD `tests/graphics/` demos |
| 8 | Rasterizer features | Current RTL: no top-left fill rule, no back-face culling, no perspective-correct interpolation, no far-plane clip, no early-Z; depth is copied from v0 and tested in the ROP |
| 9 | MMA | INT8 `M16N8K16` only. FP16 decodes and faults; TF32/`MMA.SYNC`/`WMMA.LOAD`/`WMMA.STORE` reserved; no packed INT8 destination; INT8 MMA is gated out of the Verilator bring-up configs |
| 10 | Cooperative matrix | `VK_KHR_cooperative_matrix` is not advertised; the software backend has no cooperative matrix load/store/mul-add lowering |
| 11 | Atomics/fences | 32-bit only in RTL; the SoC AXI bridge does a best-effort RMW, so device-scope atomicity across masters is phase 2; `MEMBAR` is a no-op |
| 12 | L2 integration | `L2` exists in `Memory.scala` but `AuroraTop` bypasses it and exposes two 512-bit memory masters |
| 13 | Host platform / UMA | The SoC shares 4 MiB on-chip SRAM today; general-purpose system memory (DRAM/UMA), its cache/coherence policy and the SoC interrupt controller are not implemented. There is no PCIe/VRAM path in the plan |
| 14 | Verification depth | No Chisel module unit tests, no ISA differential RTL-vs-emulator random suite, no functional coverage, no CI (per project direction) |
| 15 | Product claims | No Vulkan CTS, benchmark or hardware-FLOPS claim is made; the perf counters are a functional snapshot |
| 16 | Launch geometry | The RTL launch registers and `SimBackend` are 1-D (`GRID`/`BLOCK` scalars); 2-D/3-D dispatch descriptors are target (`docs/cp-abi.md` reserves the fields) |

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

## 5. Forward plan

| Phase | Work | Exit / gate |
|---|---|---|
| P0. gem5 architecture gate | Pinned `thirdparty/gem5` submodule + `thirdparty/aurora-gem5` native `AuroraGPU` SimObject, config, firmware and tests; `run_arch_gate.sh` | Implemented and passing: smoke (vecadd/SAXPY/ring) + 8 ISA/kernel gate vectors; this is the gate used by P1–P6, including SoC/UMA changes |
| P1. LLM / matrix | `VK_KHR_cooperative_matrix` lowering and advertising; FP16 `MMA.M16N8K16.F16` RTL; wider-K encodings; tiled kernels and numerics coverage | Emulator golden vectors + gem5 gate for every new MMA encoding, then RTL unit/system tests; cooperative matrix feature tests |
| P2. Memory and MMU | I-fetch translation, ASIDs/privilege, hardware A/D updates, 64-bit `LDG`/`STG`, same-word store coalescing, >4-byte and unaligned lane groups | Emulator differential + gem5 gate (memory-model change), then RTL system tests and coalescer A/B counts |
| P3. Vulkan graphics on RTL | Graphics support in `SimBackend`; ICD graphics pipelines on the RTL; top-left fill rule, perspective-correct interpolation, back-face culling, far-plane clip, early-Z | gem5 gate for pipeline/ISA-visible changes; pixel-exact triangle/cube runs on RTL vs the models |
| P4. Textures / MSAA | Texture unit and samplers, texture cache, MSAA resolve, format expansion | gem5 gate (new block/ISA), then RTL tests and Vulkan format/sample tests |
| P5. Performance | Extend the counter set and trace where it changes observable behaviour; keep `aurora-prof` reports reproducible | Perf tests; no marketed performance claim without a stated workload |
| P6. SoC / UMA integration | General-purpose system memory behind the SoC interconnect; memory map and cache/coherence policy; interrupt controller and boot firmware; gem5 full-system model | gem5 SoC/UMA gate first, then SoC RTL tests; `docs/09-host-integration.md` is the contract. PCIe/DRM are not in this phase |
| P7. Build system | Additive Bazel path for host software: `libaurora`, `aurora-prof`, Vulkan core libraries/tests, `manual` gem5 wrappers; sbt/Verilator/CMake/SCons stay canonical for RTL/simulation | `bazel build //...` and `bazel test //...` pass as recorded in [`bazel.md`](bazel.md); no CI, no RTL/gem5 migration |
| P8. LLVM shader compiler | Replace the hand-written SPIR-V→AISA lowering with an **LLVM-based compiler**: SPIR-V → LLVM IR (SPIRV-LLVM-Translator) → LLVM optimization → Aurora AISA backend/target; use it for Vulkan compute/graphics shaders including LLM kernels, with the current compiler kept as a fallback | Build LLVM/Clang + translator (local/Bazel), compile vecadd/GEMV/cooperative-matrix shaders through LLVM, run the same Vulkan loader tests and gem5/ISA gate; document target ABI and unsupported LLVM features |

Order rationale: P8 is a compiler-infrastructure track that can proceed in parallel with P1 after the gate; it must not change ISA semantics without the gem5 gate. P0 establishes the validation gate before any architecture
work. P1 is the nearest product-facing gap and reuses the existing MMA path.
P2 removes the memory-model limitations that both LLM and graphics work depend
on. P3 and P4 make the RTL graphics path real rather than host-emulated. P6 is
the host-platform direction (SoC/UMA) and follows the architecture work because
it changes the memory map and validation model. P7 is deliberately last and
additive: Bazel is a convenience/incremental-build path for the host software,
not a replacement for the sbt/Verilator/SCons toolchains.

## 6. Non-goals for the current plan

- Full Vulkan conformance or a CTS pass.
- Windows/display drivers, ray tracing, video decode.
- Multi-GPU, host cache coherence, ECC or IOMMU (explicit fences/uncached
  mappings are the v1 UMA assumption).
- Performance targets or hardware FLOPS numbers.
- Discrete PCIe/VRAM cards, MSI-X and Linux DRM: not part of this roadmap. A
  PCIe transport is at most an optional long-term note in
  [`docs/09-host-integration.md`](09-host-integration.md) §8.

See [`docs/06-verification.md`](06-verification.md) for the commands that gate
each area, [`docs/02-architecture.md`](02-architecture.md) for the current vs
target architecture, [`docs/09-host-integration.md`](09-host-integration.md) for
the SoC/UMA contract, and `docs/10-gem5.md` for the gem5 model and architecture
gate ([`10-gem5.md`](10-gem5.md)).
