# Aurora GPU — Vision and Scope

Aurora is a clean-sheet, fully open-source GPU built with open tooling:

- **RTL**: Chisel (Scala), emitted as Verilog, simulated with Verilator.
- **ISA**: AISA v1, a SIMT ISA designed for graphics, compute and AI workloads.
- **Software**: assembler, ELF/command-stream tooling, user-space driver, Vulkan ICD.
- **Host**: architecture-neutral; validated with an x86-64 host and designed to sit
  behind a RISC-V host such as XiangShan over PCIe/CXL (see `docs/09-host-integration.md`).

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
| M0 Skeleton | Toolchain bootstrap, specs, Chisel elaboration, Verilator harness |
| M1 SIMT core | ✅ AISA core executes ALU/FP/load-store/branch programs in Verilator |
| M2 Compute | ✅ Workgroup dispatch, shared memory, barriers, 32-bit atomics; vector-add, SAXPY and atomic_sum pass |
| M3 Graphics | ✅ Triangle pipeline in RTL produces a PPM/PNG framebuffer in Verilator (flat shading) |
| M4 Vulkan | 🟡 Compute subset runs through the real Vulkan loader; graphics pipeline pending |
| M5 AI | INT8/FP16 matrix unit, tiled GEMM kernel, numerics tests |
| M6 Host | XiangShan/RISC-V PCIe endpoint model, Linux driver skeleton |

Milestones will be tagged `m0`…`m6`; no such tags exist in this revision yet.
