# LLVM-based Vulkan shader compiler

Status: **planned** (roadmap **G2**, formerly P8; see
[`13-real-gpu-roadmap.md`](13-real-gpu-roadmap.md) §3 D12 and §4). The
hand-written SPIR-V→AISA compiler in
`sw/vulkan/src/compiler/spirv2aisa.cpp` remains the reference and fallback until
the LLVM path passes the same tests.

This is **not started**: no LLVM dependency, backend or build path exists in
the tree. The exit gate and evidence (compiler differential, V5 CTest) are in
[`14-verification-plan.md`](14-verification-plan.md) and
[roadmap §4](13-real-gpu-roadmap.md#4-phased-roadmap-g0g8--execution-plan).

## Goal

Use LLVM as the shader compilation infrastructure for Vulkan:

```
SPIR-V --SPIRV-LLVM-Translator--> LLVM IR --opt--> Aurora AISA backend --> AISA binary
```

The backend can be either an LLVM target (AISA `TargetMachine`/MC layer) or a
well-isolated LLVM-IR→AISA emitter. The former is the long-term direction; the
latter is the bring-up step. The compiler must handle the same shader subset as
the current Vulkan path (compute, graphics VS/FS, LLM GEMV/cooperative matrix)
before it becomes the default.

## Phases

1. **Bring-up**: build LLVM + SPIRV-LLVM-Translator locally (pinned versions),
   translate a trivial SPIR-V kernel to LLVM IR, emit AISA through a new
   backend, and run vecadd through the Vulkan loader.
2. **Coverage**: FP32/FP16/INT8 arithmetic, 8/16-bit storage, integer dot
   product, cooperative matrix lowering, barriers, subgroup ops; differential
   tests against the current compiler/emulator.
3. **Graphics**: VS/FS compilation for the triangle/cube; rasterizer ABI and
   interpolation inputs; pixel-exact comparison.
4. **LLM**: compile the GEMV/GEMM/attention kernels through LLVM; keep the
   existing hand-written path as `AURORA_VK_COMPILER=legacy`.
5. **Build**: add a reproducible LLVM build (Bazel `llvm-project` overlay or a
   pinned local toolchain) and integrate with `sw/vulkan` CMake/Bazel; no
   GitHub CI.

## Gates

- Existing Vulkan loader/CTest suite stays green.
- Every new ISA instruction or ABI change introduced for the backend must first
  pass `thirdparty/aurora-gem5/tests/run_arch_gate.sh` (see
  [`10-gem5.md`](10-gem5.md)).
- Performance claims only with a stated workload and the `aurora-prof` counters.

## Non-goals (for now)

- Full LLVM Vulkan/SPIR-V conformance or all shader stages.
- Replacing the RTL Chisel build; LLVM compiles shaders, not the GPU RTL.
