# Aurora GPU — Vision and Scope

Aurora is a clean-sheet, fully open-source GPU built with open tooling:

- **RTL**: Chisel (Scala), emitted as Verilog, simulated with Verilator.
- **ISA**: AISA v1, a SIMT ISA designed for graphics, compute and AI workloads.
- **Software**: assembler, ELF/command-stream tooling, user-space driver, Vulkan ICD.
- **Host**: architecture-neutral; validated with an x86-64 build host and
  designed as an SoC-integrated GPU sharing general-purpose system memory with
  a RISC-V CPU (e.g. a XiangShan-class core), not as a discrete PCIe card with
  VRAM (see `docs/09-host-integration.md`).

The project is deliberately structured so that every layer is inspectable and
reproducible: no vendor blobs, no opaque compilers, no hidden firmware.

**Current state.** The tree is a **bring-up baseline with partial
verification**: a vertical slice (AISA v1, SIMT RTL, CP ring, raster/ROP,
functional gem5, Vulkan subset) that proves the path, not a finished GPU. The
production target is a **real GPGPU/GPU**: GPU firmware and contexts, a real
memory hierarchy over UMA, an LLVM shader compiler, tensor/LLM compute,
graphics v2 and full-system verification. The normative plan is
[`13-real-gpu-roadmap.md`](13-real-gpu-roadmap.md) (G0–G8); the verification
plan is [`14-verification-plan.md`](14-verification-plan.md) (V0–V5). **No G
phase is complete in this revision.**

## Goals (production target, G0–G8)

1. **Full graphics pipeline** — primitive assembly with clipping/culling,
   top-left rasterization in 2×2 quads, perspective-correct interpolation,
   early/Hi-Z, fragment shading, blending, texture units and MSAA — on the RTL
   path, not behind a host rasterizer.
2. **General-purpose GPU compute** — many resident warps, scoreboards and
   occupancy, a real L1/L2/memory hierarchy over UMA, scoped memory-model
   ordering, atomics, and a tensor/MMA pipeline for AI kernels.
3. **Vulkan** — a real ICD (`libvulkan_aurora.so`) that speaks the Vulkan 1.3
   loader interface and lowers a defined subset to AISA + Aurora command streams.
   Unsupported features fail loudly (`VK_ERROR_FEATURE_NOT_PRESENT`), never silently.
   Only standard extensions selected in
   [D14](13-real-gpu-roadmap.md#d14--software-vulkan-13-core-subset--standard-extensions-cts-subset)
   are used.
4. **Real GPU front-end** — open RISC-V GSP-class firmware, multiple hardware
   command rings, per-process contexts with ASID/VMID, and bounded preemption.
5. **A compiler, not an emitter** — LLVM + SPIRV-LLVM-Translator with an AISA
   backend. The shader compiler is LLVM-only; there is no hand-written fallback.
6. **Verification** — layered V0–V5 evidence: block TBs and formal, subsystem
   and SoC RTL, a calibrated gem5 model, FPGA/emulation and a tracked Vulkan
   CTS subset. No performance or conformance claim without that evidence.
7. **Clarity** — one specification per layer, executable tests for every claim,
   and a design that a new contributor can read end-to-end in a week.

## Non-goals (v1.0 and the production v2 plan)

- Bit-exact conformance with any existing ISA or GPU.
- Winning performance benchmarks; correctness and clarity come first.
- Windows/DDX display driver, video decode, ray tracing and mesh shaders in
  v1/v2; full Vulkan CTS conformance (a tracked subset is the target).
- Discrete PCIe/VRAM, multi-GPU and chiplets. The target is SoC-integrated UMA.

## Bring-up milestones (history, not the plan)

These checkpoints record what the bring-up baseline delivered. A ✅ means the
documented bring-up workload runs at a fixed configuration; it is **not** a
production-completion claim for the matching G phase. The forward plan is
G0–G8 in [`13-real-gpu-roadmap.md`](13-real-gpu-roadmap.md).

| Bring-up milestone | Checkpoint met |
|---|---|
| M0 Skeleton | ✅ Toolchain bootstrap, specs, Chisel elaboration, Verilator harness |
| M1 SIMT core | ✅ AISA core executes ALU/FP/load-store/branch programs in Verilator |
| M2 Compute | ✅ Workgroup dispatch, shared memory, barriers, 32-bit atomics; vector-add, SAXPY and atomic_sum pass |
| M3 Graphics | ✅ Triangle pipeline in RTL produces a PPM/PNG framebuffer in Verilator, with depth test and blending (bring-up rasterizer limitations remain in [`07-roadmap.md` §5](07-roadmap.md#5-bring-up-gaps-current-state-not-the-full-production-gap-list)) |
| M4 Vulkan | ✅ Bring-up compute + headless graphics subset runs through the real Vulkan loader (triangle and depth-tested cube); compute also runs on the RTL backend. `VK_KHR_cooperative_matrix` runs on the RefBackend (INT8 on the MMA tensor path, FP16 functional emulation); the RTL cooperative-matrix path remains open |
| M5 AI | 🟡 INT8 and FP16 `MMA.M16N8K16` are implemented in assembler/emulator/gem5/RTL with tiled GEMM kernels and numerics tests; wider shapes/types, `ldmatrix`/async copies and the RTL cooperative-matrix path remain |
| M6 Host / SoC | 🟡 RV32I + GPU SoC delivered (AXI4-Lite/AXI4, MMIO and CP ring, 4 MiB SRAM), and the in-GPU PicoRV32 firmware processor is RTL-verified for four-context, command-boundary preemption. Target is SoC/UMA system memory; PCIe/DRM are not near-term items |

Milestones are tagged on the current history (`m1-compute`, `m2-compute`,
`m3-graphics`, `m3-rop`, `m4-*`, `m5-*`, `m6-*`, `m7-*`); a tag marks a
checkpoint, not a claim that every target feature is complete. The production
architecture and G0–G8 plan are in
[`13-real-gpu-roadmap.md`](13-real-gpu-roadmap.md); what is and is not verified
today is in [`14-verification-plan.md`](14-verification-plan.md) §5.

New ISA instructions and architecture changes must pass the native gem5
architecture gate (RISC-V CPU + `AuroraGPU` SimObject) before RTL; see
[`docs/07-roadmap.md` §4](07-roadmap.md) and [`docs/10-gem5.md`](10-gem5.md).
