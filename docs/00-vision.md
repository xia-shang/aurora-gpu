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

## Goals

1. **Full graphics pipeline** — vertex fetch, vertex shading, clipping, triangle
   setup, rasterization, early/late depth, fragment shading, blending, textures,
   MSAA — expressed as a hardware pipeline with programmable shader cores.
2. **General-purpose GPU compute** — workgroups, shared memory, barriers, atomics,
   grid-stride loops, and a cooperative matrix unit for AI kernels.
3. **Vulkan** — a real ICD (`libvulkan_aurora.so`) that speaks the Vulkan 1.3
   loader interface and lowers a defined subset to AISA + Aurora command streams.
   Unsupported features fail loudly (`VK_ERROR_FEATURE_NOT_PRESENT`), never silently.
4. **Clarity** — one specification per layer, executable tests for every claim,
   and a design that a new contributor can read end-to-end in a week.

## Non-goals (for v1.0)

- Bit-exact conformance with any existing ISA or GPU.
- Winning performance benchmarks; correctness and clarity come first.
- Windows/DDX display driver, video decode, ray tracing in the first milestone.
  (Ray tracing is a roadmap item built on the compute path.)

## Milestones

| Milestone | Definition of done |
|---|---|
| M0 Skeleton | ✅ Toolchain bootstrap, specs, Chisel elaboration, Verilator harness |
| M1 SIMT core | ✅ AISA core executes ALU/FP/load-store/branch programs in Verilator |
| M2 Compute | ✅ Workgroup dispatch, shared memory, barriers, 32-bit atomics; vector-add, SAXPY and atomic_sum pass |
| M3 Graphics | ✅ Triangle pipeline in RTL produces a PPM/PNG framebuffer in Verilator, with depth test and blending (bring-up rasterizer limitations remain in `docs/07-roadmap.md` §3) |
| M4 Vulkan | ✅ Compute + headless graphics subset runs through the real Vulkan loader (triangle and depth-tested cube); compute also runs on the RTL backend. `VK_KHR_cooperative_matrix` runs on the RefBackend (INT8 on the MMA tensor path, FP16 emulated); the RTL cooperative-matrix path remains open |
| M5 AI | 🟡 INT8 `MMA.M16N8K16` unit, tiled GEMM kernel and numerics tests are done; FP16 RTL and wider shapes remain |
| M6 Host / SoC | 🟡 RV32I + GPU SoC delivered (AXI4-Lite/AXI4, MMIO and CP ring, 4 MiB SRAM); target is SoC/UMA system memory. PCIe/DRM are not near-term items |

Milestones are tagged on the current history (`m1-compute`, `m2-compute`,
`m3-graphics`, `m3-rop`, `m4-*`, `m5-vulkan-cube`); a tag marks a checkpoint,
not a claim that every target feature is complete.

The milestones above are the **bring-up baseline**. The production-grade
architecture, the technique decisions behind it (ISA, microarchitecture,
memory/UMA/IOMMU, front-end/contexts, graphics, tensor, compiler, validation
and Vulkan) and the phased G0–G8 plan are in
[`13-real-gpu-roadmap.md`](13-real-gpu-roadmap.md).

New ISA instructions and architecture changes must pass the native gem5
architecture gate (RISC-V CPU + `AuroraGPU` SimObject) before RTL; see
[`docs/07-roadmap.md` §4](07-roadmap.md) and [`docs/10-gem5.md`](10-gem5.md).
