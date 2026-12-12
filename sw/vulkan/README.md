# `sw/vulkan` — Aurora Vulkan 1.3 compute + graphics subset ICD

A from-scratch, loader-visible Vulkan ICD for Aurora that lowers a defined
SPIR-V compute and graphics subset to AISA v1 and executes it on the host
reference backend.  The graphics path adds a software rasterizer for the
fixed-function stages, a depth-testing ROP, a sampled-image texture unit and a
small set of GLSL demos (`triangle`, `cube`, `textured_cube`).

```
Vulkan app
   │  Vulkan 1.3 API (system loader, libvulkan.so.1)
   ▼
libvulkan_aurora.so        ← this directory: ICD interface + object model
   │  SPIR-V → LLVM IR → AISA (llvm/)
   │  AISA → workgroups/lanes (src/backend/ref_backend.cpp)
   │  triangles → fragments (src/backend/rasterizer.cpp, graphics only)
   │  TEX/TLD → texels (src/backend/ref_backend.cpp, texture unit)
   │  AISA → RTL (src/backend/sim_backend.cpp, compute + G6 graphics, opt-in)
   ▼
AISA RefBackend            ← host interpreter for the emitted subset (default)
AISA SimBackend            ← Verilator `aurora_sim`, via AURORA_VK_BACKEND=sim
```

The shader compiler is LLVM-only: a SPIR-V→LLVM IR front-end, an external
LLVM 18 `opt`, and an LLVM-IR→AISA emitter (`llvm/`).  There is no
`AURORA_VK_COMPILER` switch and no hand-written fallback; every shipped shader
category (compute, graphics, LLM fp16/int8/dot, cooperative matrix) compiles
through this pipeline.  LLVM 18 is required: `scripts/fetch-llvm.sh` installs
the pinned toolchain under `.tools/llvm`, and configure/runtime fail loudly
when `opt` is missing.  See
[docs/12-llvm-compiler.md](../../docs/12-llvm-compiler.md) for the covered
IR/ops matrix, register allocation and the remaining gaps.

**Status: a real, working compute subset plus a headless graphics subset with
depth testing and one sampled RGBA8 texture unit (the `cube` demo renders a
depth-tested 3D cube and `textured_cube` samples a procedural checkerboard
through the loader), and a 64×64 RTL graphics slice
(`AURORA_VK_BACKEND=sim`) — not a conformant Vulkan driver.**  The demos and
tests run through
`/usr/bin`'s Vulkan loader with
`VK_ICD_FILENAMES`.  On top of the original compute subset it now provides
LLM-oriented shader features (FP16 arithmetic, 16/8-bit storage, packed INT8
dot products, and `VK_KHR_cooperative_matrix` lowered onto the existing AISA
MMA path), a quantized GEMV demo and a tiled cooperative-matrix GEMM demo,
sampled 2D images with nearest/linear filtering and clamp/repeat addressing
(the G6 software texture increment and the G6.6b RTL TMU increment), timeline semaphores and
`synchronization2`, and an Nsight-Systems-style API/GPU trace
(`AURORA_VK_TRACE`).  Everything outside the documented subset fails loudly
(`VK_ERROR_FEATURE_NOT_PRESENT` / `VK_ERROR_INITIALIZATION_FAILED` + a log
line); nothing is silently ignored.  There is no Vulkan conformance claim and
none of the emulated FP16/INT8/cooperative features imply one.

## What works (verified by `ctest`)

| Layer | Verified behaviour |
|---|---|
| Loader/ICD interface | ICD interface version 5 (`vk_icdGetInstanceProcAddr`, `vk_icdGetPhysicalDeviceProcAddr`, `vk_icdNegotiateLoaderICDInterfaceVersion`); instance/device enumeration through `libvulkan.so.1` |
| Device | 1 physical device ("Aurora GPU (AISA RefBackend)"), Vulkan 1.3, one compute+transfer queue, one 256 MiB host-visible/coherent memory type |
| Buffers/memory | create/bind/destroy, `vkAllocateMemory`/map/unmap/flush/invalidate, device addresses are the backend's host addresses |
| Descriptors | storage/uniform buffer, combined/sampled image and sampler bindings (one descriptor each), pipeline layouts, pools/sets, `vkUpdateDescriptorSets`, `vkCmdBindDescriptorSets` |
| Pipelines | `vkCreateComputePipelines` compiles SPIR-V at pipeline creation; push constants (≤256 B); one entry point per module |
| Commands | `vkCmdDispatch`, `vkCmdCopyBuffer`, `vkCmdFillBuffer`, `vkCmdUpdateBuffer`, `vkCmdPipelineBarrier`, `vkCmdPushConstants` |
| Synchronisation | fences signal synchronously on submit; timeline semaphores with value waits/signals and `vkWaitSemaphores` timeouts; `vkQueueSubmit2` + `vkCmdPipelineBarrier2`; binary semaphores and events |
| Device extensions | 9 implemented extensions (see the [extension matrix](#llm-extensions-and-feature-matrix)); `VK_EXT_descriptor_indexing` and `VK_KHR_buffer_device_address` are deliberately not advertised |
| LLM shader features | FP16 arithmetic + conversions, 16/8-bit storage-buffer access, INT8 arithmetic, `OpSDot`/`OpUDot`/`OpSUDot`/`Op*AccSat` (packed 4x8 and i8-vector), and `VK_KHR_cooperative_matrix` (16x16x16, Subgroup scope; INT8→INT32 on the AISA MMA path, FP16→FP32 functional emulation), 10-binding mix tested on RefBackend |
| API tracing | `AURORA_VK_TRACE=<path.json>` Chrome Trace of host API calls + GPU-timeline spans; `tools/perf/aurora_api_trace.py` summary and self-contained HTML report |
| Backend | AISA ALU/FP/MEM/CTRL/MISC interpreter plus the class-5 `TEX`/`TLD` texture unit and the class-6 `MMA.M16N8K16` (INT8) and `MMA.M16N8K16.F16` units, warp-synchronous scheduling, shared memory, workgroup barriers, bounds-checked device memory |
| Images | 2D linear `VK_FORMAT_R8G8B8A8_UNORM` colour/sampled and `VK_FORMAT_D32_SFLOAT` depth images at 1×, plus 1×/fixed-pattern 4× colour and depth render-pass attachments (sample-contiguous linear storage), memory binding, views, `VK_IMAGE_USAGE_SAMPLED_BIT`, `vkCmdClearColorImage`, `vkCmdClearDepthStencilImage`, validated no-op layout transitions (including `SHADER_READ_ONLY_OPTIMAL`) |
| Render passes | one colour attachment plus an optional D32 depth attachment and an optional 1× colour resolve attachment (clear/load, store/dont-care, single subpass), framebuffers with colour/depth/resolve views, begin/end, clear at pass start, automatic 4×→1× resolve at pass end |
| Graphics pipelines | vertex + fragment SPIR-V → AISA, vertex input (float 1–4 components, per-vertex bindings), viewport/scissor, triangle list, cull front/back/none, depth test/write (all 8 compare ops on the host backend; `LESS`/`LESS_OR_EQUAL`/`ALWAYS`/`NEVER` on the RTL), replace-blend color write mask, push constants, combined image sampler descriptors |
| Graphics draw | `vkCmdBindVertexBuffers`, `vkCmdDraw`; host path: software rasterizer (near-plane clip, perspective divide, edge functions, perspective-correct varying interpolation, perspective-correct NDC-z depth, fixed-pattern 4× coverage and per-sample depth) + host ROP; fragment `sampler2D` sampling through the `TEX` texture unit; RTL path: A20 rasterizer + AISA VS/FS + RTL TMU + RTL ROP via `AURORA_VK_BACKEND=sim` (64×64 triangle/cube/textured-cube subset; RGBA8 UNORM/sRGB TEX/TXL/TLD with packed mips, nearest/bilinear/trilinear, clamp/repeat; no MSAA or derivative LOD) |
| Readback | `vkCmdCopyImageToBuffer`, `vkCmdCopyBufferToImage`, `vkCmdResolveImage` (4×→1× colour), or mapped image memory (all memory is host visible/coherent); 4× images are not directly copyable |
| Demos | `vecadd` (SSBO + push constants), `saxpy` (4-iteration loop), `matmul` (plain 16×16×16 FP32 GEMM, no cooperative matrix), `triangle` (256×256 RGBA8, per-vertex colors, PNG output), `cube` (512×512 depth-tested 3D cube, per-face colors, depth buffer + CPU reference verification, PNG/PPM), `textured_cube` (512×512 depth-tested cube with a 64×64 procedural checker sampled through a combined image sampler; CPU reference reproduces the TEX math exactly), `msaa_triangle` (256×256 1× vs 4× resolve comparison, edge pixel counts, PNGs), `llm` (INT8 + FP16 GEMV, M=1 decode shape, CPU reference and latency) and `gemm` (INT8 and FP16 cooperative-matrix 64×64×64 GEMM, CPU reference, latency and Gop/s) compiled from GLSL with `glslangValidator`, executed through the loader |
| RTL backend | `AURORA_VK_BACKEND=sim` maps device memory into the Verilator model's 256 MiB image and runs the same `vecadd`/`saxpy` pipelines plus the G6 64×64 triangle/cube graphics path on `build/obj_dir/aurora_sim` (see [docs/vulkan-rtl-backend.md](../../docs/vulkan-rtl-backend.md)); the A20 has no TMU, so a graphics pipeline that binds a sampled image is rejected loudly |

## Build (no root required)

```sh
cd /path/to/aurora-gpu            # repository root
sw/vulkan/scripts/fetch-vulkan.sh # pinned Vulkan-Headers + glslang + spirv-tools
cmake -S sw/vulkan -B build/vulkan
cmake --build build/vulkan -j"$(nproc)"
```

`fetch-vulkan.sh` downloads the pinned Khronos **Vulkan-Headers v1.3.296**
into `.tools/vulkan/include` (git-ignored).  If GitHub is unreachable it falls
back to `apt-get download libvulkan-dev` + `dpkg-deb -x`.  It also installs
`glslangValidator` (needed for the demos/tests) and optional `spirv-tools` for
disassembly/`spirv-opt`.  No root privileges are used.

A CMake wrapper is available too:

```sh
make -C sw/vulkan          # configure + build
make -C sw/vulkan test     # ctest
make -C sw/vulkan sim      # build + run the RTL simulator tests (SIM=<path>)
```

The Verilator/RTL backend is compiled in by default
(`-DAURORA_VK_SIM_BACKEND=ON`); it is only *used* when
`AURORA_VK_BACKEND=sim`.  The RTL model itself is built separately:

```sh
make sim                                    # scripts/build_sim.sh → build/obj_dir/aurora_sim
cmake --build build/vulkan --target aurora_sim_rtl   # equivalent CMake target
```

The `aurora_sim_rtl` target shells out to `scripts/build_sim.sh` and needs the
`.tools` sbt/verilator toolchain.  A clean Vulkan build without the RTL still
works: the RTL-simulator tests skip themselves (CTest `SKIP_RETURN_CODE 77`).

## Test

```sh
ctest --test-dir build/vulkan --output-on-failure
```

Expected (28 tests):

```
1/28 Test  #1: aisa_encoding                    Passed
2/28 Test  #2: spirv_compiler                   Passed
3/28 Test  #3: spirv2aisa_cli                   Passed
4/28 Test  #4: spirv2aisa_rejects_unsupported   Passed
5/28 Test  #5: llvm_compiler                    Passed
6/28 Test  #6: icd_lifetime                     Passed
7/28 Test  #7: llm_extensions                   Passed
8/28 Test  #8: loader_enumeration               Passed
9/28 Test  #9: graphics_pipeline                Passed
10/28 Test  #10: msaa_pipeline                  Passed
11/28 Test  #11: texture_sampling               Passed
12/28 Test  #12: coopmat_lowering               Passed
13/28 Test  #13: demo_vecadd                    Passed
14/28 Test  #14: demo_saxpy                     Passed
15/28 Test  #15: demo_matmul                    Passed
16/28 Test  #16: demo_llm                       Passed
17/28 Test  #17: demo_coopmat                   Passed
18/28 Test  #18: demo_triangle                  Passed
19/28 Test  #19: demo_vecadd_sim                Passed   (Skipped without aurora_sim)
20/28 Test  #20: demo_saxpy_sim                 Passed   (Skipped without aurora_sim)
21/28 Test  #21: demo_matmul_sim                Passed   (Skipped without aurora_sim)
22/28 Test  #22: sim_backend_unit               Passed   (Skipped without aurora_sim)
23/28 Test  #23: api_trace                      Passed
24/28 Test  #24: demo_cube                      Passed
25/28 Test  #25: demo_textured_cube             Passed
26/28 Test  #26: demo_msaa                      Passed
27/28 Test  #27: demo_triangle_rtl              Passed   (Skipped without aurora_sim)
28/28 Test  #28: demo_cube_rtl                  Passed   (Skipped without aurora_sim)
```

- `aisa_encoding` — C++ encoder words cross-checked against
  `sw/aurora_asm/isa.py` (the single source of truth).
- `spirv_compiler` — compiles the demo shaders plus a shared-memory/barrier
  kernel and the `llm_features` kernel, executes them on the RefBackend,
  compares against the CPU; also runs a `spirv-opt -O` variant to exercise
  `OpPhi`.  The LLM case checks packed INT8 dot products, FP16 add/mul plus
  F16↔F32 conversion, and INT8 storage/arithmetic (`tests/shaders/llm_features.comp`).
- `spirv2aisa_rejects_unsupported` — non-zero explicit-LOD (mipmapped)
  sampling, integer division, non-uniform branches, garbage SPIR-V and
  unsupported cooperative-matrix shapes are rejected with diagnostics.
- `icd_lifetime` — links the ICD directly, checks all objects are released
  (`aurora_icd_live_objects()` test hook) and that unsupported features return
  the documented errors.
- `llm_extensions` — links the ICD directly: checks the advertised device
  extension list, every `VkPhysicalDevice*Features`/properties query behind it
  (including FP16/INT8/dot/timeline/sync2 and the cooperative-matrix
  feature/properties table), `vkCreateDevice` with the extensions and feature
  chain enabled, timeline wait/signal values, `vkQueueSubmit2` and
  `vkCmdPipelineBarrier2`.
- `coopmat_lowering` — links the compiler and RefBackend: compiles the
  64×64×64 INT8 and FP16 cooperative-matrix GEMM kernels, executes them on the
  RefBackend and compares every element against a CPU GEMM; also executes
  `MMA.M16N8K16` and `MMA.M16N8K16.F16` directly against the documented
  fragment golden model, and checks that 32×32 shapes, non-Subgroup workgroup
  sizes, FP32 components and over-large strides are rejected with diagnostics.
- `loader_enumeration`, `demo_vecadd`, `demo_saxpy`, `demo_matmul`, `demo_llm`,
  `demo_coopmat` — run through
  the **system Vulkan loader** with `VK_ICD_FILENAMES=build/vulkan/aurora_icd.x86_64.json`.
  `demo_matmul` is ordinary SPIR-V compute: it multiplies two 16×16 FP32
  matrices and checks all 256 outputs, with no cooperative-matrix extension.
- `graphics_pipeline` — links the ICD directly: linear RGBA8 image creation /
  binding / view, `vkCmdClearColorImage`, render-pass clear, a full graphics
  pipeline + rasterizer + `vkCmdDraw` + `vkCmdCopyImageToBuffer` readback with
  per-vertex color checks, validated no-op image barriers, loud rejection of
  unsupported graphics features (optimal tiling, 2x/8x samples, extra
  attachments, geometry stage), and no leaked ICD objects.
- `msaa_pipeline` — links the ICD directly and exercises fixed-pattern 4×:
  capability advertisement; a vertical edge at screen x=32.5 that covers
  exactly samples 0 and 2 of the edge pixel (fixed sample positions); interior
  (all four samples) and exterior (none) coverage; the depth-tested 4× depth
  attachment holding near depth in samples 0/2 and far depth in 1/3; every
  resolved texel equal to `round((s0+s1+s2+s3)/4)`; byte-identical output from
  a render-pass resolve attachment and `vkCmdResolveImage`; an unchanged 1×
  hard-edge path; and loud rejection of 2×/8×, 4× sampled/transfer usage,
  sample-count mismatches and sample shading.
- `texture_sampling` — links the ICD directly: creates an 8×8 sampled RGBA8
  image, uploads it with `vkCmdCopyBufferToImage`, transitions it to
  `SHADER_READ_ONLY_OPTIMAL`, binds a combined image sampler and draws a
  full-screen quad with four fragment shaders.  Verifies nearest/clamp,
  linear/clamp and linear/repeat (bilinear), out-of-range UV with REPEAT and
  CLAMP_TO_EDGE, and `texelFetch`/`OpImageFetch` against a CPU reference that
  reproduces the RefBackend TEX math (all 4096 pixels exact; linear differs
  from nearest over the image; REPEAT differs from CLAMP).  Also checks sampler validation
  (anisotropy, MIRRORED_REPEAT, mismatched filters) and that sampling an image
  left in `UNDEFINED` layout, or a combined sampler with no sampler, fails
  loudly at submit time.
- `demo_triangle` — runs `aurora_vk_triangle` through the loader; it draws a
  256×256 per-vertex-colored triangle, checks coverage/vertex colors and writes
  `build/vulkan/triangle.png`.
- `demo_cube` — runs `aurora_vk_cube` through the loader; it renders a 512×512
  3D cube with a D32 depth attachment and `depthCompareOp = LESS`, draws the
  hidden faces *after* the visible ones, verifies the image against a CPU
  reference rasterizer, checks the depth buffer (clear value, interpolated
  depth) and writes `build/vulkan/cube.png` / `cube.ppm`.  `tests/test_cube.py`
  re-parses the PNG (signature/IHDR/IDAT/CRC), checks the 512×512 RGBA8
  dimensions, coverage and that only the three camera-facing face colours
  appear (a hidden-face colour anywhere fails the test).
- `demo_textured_cube` / `demo_textured_cube_rtl` — runs `aurora_vk_textured_cube` through the loader (host RefBackend and, at 64×64, the RTL TMU); it
  builds a 64×64 procedural checkerboard, uploads it with
  `vkCmdCopyBufferToImage`, binds it as a linear/CLAMP_TO_EDGE combined image
  sampler and renders a 512×512 depth-tested cube with per-face UVs.  The CPU
  reference rasterizer uses the same MVP, z-buffer, perspective-correct UV
  interpolation and float TEX math: 106414/106414 covered pixels match
  exactly, both checker tones appear, and `tests/test_textured_cube.py`
  re-parses the PNG to check dimensions, coverage, opacity, both tones and the
  presence of bilinear-filtered pixels.
- `demo_msaa` — runs `aurora_vk_msaa_triangle` through the loader; it renders
  the same 256×256 flat triangle at 1× and 4× (render-pass resolve
  attachment), writes `msaa_triangle_1x.png`, `msaa_triangle_4x.png` and a
  side-by-side `msaa_triangle_compare.png`, verifies the exact sample average,
  checks that fully covered 4× pixels equal the 1× image (shading once per
  pixel), and counts intermediate edge pixels (409 at 4×, 0 at 1×).
  `tests/test_msaa_demo.py` re-parses all three PNGs and checks those
  properties independently.
- `demo_llm` — runs `aurora_vk_llm` through the loader with all eight LLM
  GEMV extensions enabled.  It computes a 1024×128 INT8 GEMV (decode M=1) and an
  FP16 GEMV, verifies both against CPU references, uses `vkQueueSubmit2` with a
  timeline semaphore for the FP16 path, and prints median latency.
- `demo_coopmat` — runs `aurora_vk_gemm` through the loader with all nine
  extensions and `cooperativeMatrix` enabled.  It queries the cooperative
  matrix properties through the loader, runs a 64×64×64 INT8→INT32 GEMM and a
  64×64×64 FP16→FP32 GEMM (16 workgroups, 4 K-steps, two MMA instructions per
  16×16×16 tile), verifies both against CPU GEMMs and prints median latency,
  effective Gop/s and the properties table.
- `api_trace` — runs the vecadd demo with `AURORA_VK_TRACE`, validates the
  Chrome Trace Event JSON structure and runs the perf summariser, asserting a
  nonzero dispatch duration, nonzero timeline gaps and the expected command
  counts.
- `demo_vecadd_sim`, `demo_saxpy_sim`, `demo_matmul_sim` — run the same demos
  through the loader with `AURORA_VK_BACKEND=sim` on the Verilator RTL model,
  verify every element (1024, 1024 and 256 respectively) and report the RTL
  cycle count.  Skipped when `AURORA_SIM`/the
  default `build/obj_dir/aurora_sim` is absent.
- `sim_backend_unit` — links the backend directly, compiles `vecadd.spv`,
  dispatches twice through `SimBackend` (host-visible updates and new push
  constants), verifies 1024/1024 results and the rejection of oversized
  blocks / 2-D grids.  Also skipped without a simulator.
- `demo_triangle_rtl`, `demo_cube_rtl` — run the triangle and cube at 64×64
  through the loader twice (`AURORA_VK_BACKEND=ref`, then `sim`), require the
  SimBackend and one RTL raster/shade/ROP stage run per draw, and compare the
  PNGs pixel for pixel (`tests/run_graphics_rtl.py`).  The set size comes from
  `AURORA_VK_GRAPHICS_SIZE`.  Both skip without a simulator.

The generated manifest is `build/vulkan/aurora_icd.x86_64.json`; it contains
the absolute path of the built `libvulkan_aurora.so`.

## Run the demo manually

```sh
VK_ICD_FILENAMES=$PWD/build/vulkan/aurora_icd.x86_64.json \
  build/vulkan/aurora_vk_demo build/vulkan/shaders/vecadd.spv

VK_ICD_FILENAMES=$PWD/build/vulkan/aurora_icd.x86_64.json \
  build/vulkan/aurora_vk_demo build/vulkan/shaders/saxpy.spv saxpy

VK_ICD_FILENAMES=$PWD/build/vulkan/aurora_icd.x86_64.json \
  build/vulkan/aurora_vk_triangle build/vulkan/triangle.png

VK_ICD_FILENAMES=$PWD/build/vulkan/aurora_icd.x86_64.json \
  build/vulkan/aurora_vk_cube build/vulkan/cube.png build/vulkan/cube.ppm

VK_ICD_FILENAMES=$PWD/build/vulkan/aurora_icd.x86_64.json \
  build/vulkan/aurora_vk_textured_cube build/vulkan/textured_cube.png \
  build/vulkan/textured_cube.ppm

VK_ICD_FILENAMES=$PWD/build/vulkan/aurora_icd.x86_64.json \
  build/vulkan/aurora_vk_msaa_triangle build/vulkan
```

or `sw/vulkan/run.sh` (builds if needed, runs both).  Demo output:

```
physical device: Aurora GPU (AISA RefBackend)
apiVersion: 1.3.0, driverVersion: 0x00000001
queue families: 1 (first: 1 queue(s), flags 0x6)
phase 1 vecadd: PASS (1024 elements, C = 2*A + B)
phase 2 fill/update/copy: PASS (1024 elements)
demo: PASS
```

The triangle demo writes a real PNG (no external image library):

```
physical device: Aurora GPU (AISA RefBackend)
apiVersion: 1.3.0
triangle: 20808 non-black pixels
vertex 0 (41,36): 228,13,14,255 -> red
vertex 1 (215,36): 12,230,14,255 -> green
vertex 2 (128,210): 12,13,230,255 -> blue
wrote build/vulkan/triangle.png
triangle: PASS
```

The cube demo renders a depth-tested 512×512 cube (three camera-facing faces
in red/green/blue, three hidden faces in cyan/magenta/yellow):

```
physical device: Aurora GPU (AISA RefBackend)
apiVersion: 1.3.0
cube: 512x512, 36 vertices / 12 triangles, depth VK_FORMAT_D32_SFLOAT
cube: camera-facing faces: +X +Y +Z (drawn first; hidden faces drawn last so depth testing is observable)
cube: coverage gpu=106414 cpu=106414 (40.6% of 262144 pixels), background 155730
cube: reference mismatches 0 / 106414 covered (0.000%)
cube: hidden-face colour pixels: 0
cube: face +X sample (363,292) = 255,38,38 (want 255,38,38) ok
cube: face +Y sample (256,134) = 38,230,51 (want 38,230,51) ok
cube: face +Z sample (167,303) = 51,77,255 (want 51,77,255) ok
cube: depth buffer 512x512, centre z=0.804451, corner z=1.000000, written=106414, sampled=2171 mismatches=0
wrote build/vulkan/cube.png (512x512 PNG)
wrote build/vulkan/cube.ppm (P6 PPM)
cube: PASS
```

![Vulkan depth-tested cube](../../docs/images/cube.png)

The textured cube demo samples a 64×64 procedurally generated checkerboard
through a combined image sampler (linear filtering, CLAMP_TO_EDGE) on the same
depth-tested 512×512 cube:

```
physical device: Aurora GPU (AISA RefBackend)
apiVersion: 1.3.0
textured_cube: 512x512, 36 vertices / 12 triangles, 64x64 RGBA8 checker (linear, CLAMP_TO_EDGE), depth VK_FORMAT_D32_SFLOAT
textured_cube: coverage gpu=106414 cpu=106414 (40.6% of 262144 pixels)
textured_cube: reference mismatches 0 / 106414 covered (0.000%)
textured_cube: checker tones light=53399 dark=46776 pixels
wrote build/vulkan/textured_cube.png (512x512 PNG)
wrote build/vulkan/textured_cube.ppm (P6 PPM)
textured_cube: PASS
```

![Vulkan textured cube](../../docs/images/textured-cube.png)

The CPU reference rasterizes the same triangles and reproduces the RefBackend
TEX unit's float bilinear math, so every covered pixel matches exactly (the
UV is perspective-corrected by the software rasterizer, not by the CPU
reference's own approximation).

The same cube is also rendered **without the ICD** on the A20 Verilator
graphics pipeline (VS → hardware rasterizer → FS → ROP) as an optional RTL
cross-check:

```sh
PYTHONPATH=sw python3 tests/graphics/run_cube.py --sim build/obj_dir/aurora_sim
```

It writes `build/rtl_cube.ppm` / `build/rtl_cube.png` (128×128), verifies the
packed VS output and every pixel against `tests/test_rasterizer_model.py` +
`tests/test_rop_model.py`, and reports the measured cycles:

```
ok   visible face +X: colour (255, 38, 38) appears 2174 times
ok   visible face +Y: colour (38, 230, 51) appears 1285 times
ok   visible face +Z: colour (51, 77, 255) appears 3191 times
ok   hidden faces: no hidden-face colour wins a pixel (0)
info cube: VS 1003 cycles, raster 71667 cycles, FS 325618 cycles, ROP 159721 cycles, 13300 fragments
rtl_cube: PASS
```

The A20 rasterizer forwards only the first vertex's 24-bit depth for a
triangle (no per-fragment depth interpolation, see
`hw/src/main/scala/aurora/Rasterizer.scala`), so this cross-check submits the
three hidden faces first and the three camera-facing faces last with the ROP
depth test disabled (painter's ordering, exactly correct for a convex cube).
The **depth-tested** cube is the Vulkan ICD path above (`demo_cube`).

![RTL cube, 128x128](../../docs/images/rtl-cube.png)

The LLM demo enables the eight advertised LLM extensions and runs a
quantized INT8 GEMV plus an FP16 GEMV through the loader:

```sh
VK_ICD_FILENAMES=$PWD/build/vulkan/aurora_icd.x86_64.json \
  build/vulkan/aurora_vk_llm build/vulkan/shaders/gemv_int8.spv \
                              build/vulkan/shaders/gemv_fp16.spv
```

```
physical device: Aurora GPU (AISA RefBackend)
device extensions enabled: 8
int8 GEMV: rows=1024 K=128 M=1  PASS (max abs err 0)
int8 latency: median 20240.0 us, min 20022.4 us  (7 iters)
fp16 GEMV: rows=1024 K=128 M=1  PASS (max abs err 0)
fp16 latency: median 53607.5 us, min 53553.9 us  (7 iters)
int8 throughput: 0.01 Gop/s (2 MACs/output)
llm demo: PASS
```

`gemv_int8.comp` packs four INT8 weights per 32-bit word and uses
`dotPacked4x8EXT`; `gemv_fp16.comp` stores FP16 weights/activations and
accumulates in FP32.  Both are verified against the CPU and are deliberately
small enough to run in a CTest on the interpreter; the 0.01 Gop/s figure is an
honest measure of the RefBackend, not a hardware projection.

The cooperative-matrix GEMM demo enables all nine extensions plus the
`cooperativeMatrix` feature and runs two tiled GEMMs through the loader:

```sh
VK_ICD_FILENAMES=$PWD/build/vulkan/aurora_icd.x86_64.json \
  build/vulkan/aurora_vk_gemm build/vulkan/shaders/coopmat_gemm_int8.spv \
                               build/vulkan/shaders/coopmat_gemm_fp16.spv
```

```
physical device: Aurora GPU (AISA RefBackend)
cooperative matrix properties: 2
  M=16 N=16 K=16 A=SINT8 B=SINT8 C=SINT32 Result=SINT32 scope=3 saturating=0
  M=16 N=16 K=16 A=FLOAT16 B=FLOAT16 C=FLOAT32 Result=FLOAT32 scope=3 saturating=0
device extensions enabled: 9
int8 coopmat GEMM: M=64 N=64 K=64 tile=16  PASS
int8 latency: median 11345.7 us, min 11094.8 us  (7 iters)
fp16 coopmat GEMM: M=64 N=64 K=64 tile=16  PASS (max abs err 0)
fp16 latency: median 12905.3 us, min 12789.5 us  (7 iters)
int8 throughput: 0.046 Gop/s (0.524 M MACs/dispatch)
fp16 throughput: 0.041 Gop/s
gemm demo: PASS
```

The 64×64×64 GEMM runs as 16 workgroups (one 16×16 output tile each) with
four K-steps.  Each `OpCooperativeMatrixMulAddKHR` packs the shared-memory
staging tile into the lane-linear `MMA.M16N8K16` fragments and issues **two**
MMA instructions (the N=8 tile width), so the whole 16×16×16 product is 2
MMA instructions instead of ~384 scalar MAC/load instructions.  The INT8 form
is the same tensor path the RTL MMAUnit implements; the FP16 form executes on
the RefBackend's `MMA.M16N8K16.F16` model and is explicitly *functional
emulation* (see the extension matrix).  See [§MMA lowering](#mma-lowering-vk_khr_cooperative_matrix).

The demos do not link the ICD: they use the normal loader entry points, and
the loader discovers the ICD through the manifest.

The same compute demos (and the 64×64 graphics demos) run on the Verilator RTL model:

```sh
AURORA_VK_BACKEND=sim \
AURORA_SIM=$PWD/build/obj_dir/aurora_sim \
VK_ICD_FILENAMES=$PWD/build/vulkan/aurora_icd.x86_64.json \
  build/vulkan/aurora_vk_demo build/vulkan/shaders/vecadd.spv
```

```
aurora-icd: info: using the Verilator RTL simulator backend
aurora-sim: kernel 'main': 16 workgroup(s) x 64 thread(s), cycles=19437, image=2109440 bytes
physical device: Aurora GPU (AISA SimBackend)
phase 1 vecadd: PASS (1024 elements, C = 2*A + B)
demo: PASS
```

See [`docs/vulkan-rtl-backend.md`](../../docs/vulkan-rtl-backend.md) for the
memory mapping, exact RTL limits and performance expectations.

## API tracing (Nsight-Systems-style)

Set `AURORA_VK_TRACE=<path.json>` to make the ICD write a Chrome Trace Event
JSON file (`traceEvents`, complete `ph:"X"` events with `ts`/`dur` in µs).
Tracing is off by default and the disabled path only checks a cached flag.

Two timelines are recorded:

| `cat` | `pid`/`tid` | Contents |
|---|---|---|
| `api` | `1` / real OS thread id | instance/device creation, buffer/image creation, command-buffer begin/end, bind pipeline/descriptor sets, dispatch/draw, copy/fill/update, pipeline barriers, queue submits (with batch size), fence/timeline waits |
| `gpu` | `2` / `1` | device-timeline spans around dispatch, draw, copy, fill, update and barrier execution |

Dispatch events carry `kernel`, `gridX/Y/Z`, `blockX/Y/Z`, `workgroups` and the
`pipeline` handle, so the API and device timelines can be overlaid.  A
summariser and a self-contained HTML report are provided:

```sh
AURORA_VK_TRACE=$PWD/build/vulkan/trace.json \
VK_ICD_FILENAMES=$PWD/build/vulkan/aurora_icd.x86_64.json \
  build/vulkan/aurora_vk_demo build/vulkan/shaders/vecadd.spv

python3 sw/vulkan/tools/perf/aurora_api_trace.py \
  build/vulkan/trace.json --top 10 \
  --json build/vulkan/summary.json --html build/vulkan/report.html
```

The summary reports total wall time, API call time, GPU busy time
(union of dispatch/draw spans), utilisation, timeline holes/gaps, queue
bubbles between device spans, per-kernel totals, the longest dispatches and
command counts.  The HTML report renders the API/GPU timeline in a single
self-contained page.  `tests/test_api_trace.py` (CTest `api_trace`) runs the
vecadd demo through the loader and checks the JSON structure, a nonzero
dispatch duration and nonzero gaps.

## Compiler CLI

```sh
build/vulkan/spirv2aisa shader.spv -o shader.aisa \
  --listing shader.lst --meta shader.json [--const shader.const] \
  [--binding SET:BINDING:OFFSET ...] [--reject-divergent-branches] \
  [--narrow-addresses]
```

The binary output is raw little-endian AISA words (8 bytes each, entry at 0).
`--meta` reports local size, shared-memory bytes, register count and the
descriptor-slot offsets.  In the ICD the same compiler library is invoked at
`vkCreateComputePipelines` with the slot map derived from `VkPipelineLayout`.

### Aurora constant bank ABI

The ICD fills a 64 KiB constant bank per dispatch; the compiler emits `LDC`
loads against fixed offsets.

| Offset | Contents |
|---|---|
| `0x00` | `u32 grid[3]` |
| `0x0c` | `u32 block[3]` |
| `0x18` | `u64 args` (unused by Vulkan) |
| `0x20` | `u32 smem_bytes` |
| `0x100 + 16*i` | descriptor slot `i`: `{u64 device_address; u64 range}` |
| `0x700` | graphics staging ABI (vertex/fragment `IN/OUT` base + stride) |
| `0x800` | push-constant bytes (≤256) |
| `0x900 + 48*i` | TEX descriptor for descriptor slot `i` (see [textures](#textures-and-samplers-g6-software-increment)) |

Slots are assigned to `(set, binding)` pairs in ascending order by the
pipeline layout; shaders with bindings the layout does not declare are
rejected at pipeline creation.

For a `combined image sampler` binding the ICD fills the texture descriptor at
`0x900 + 48*i`; the shader moves that constant-bank offset into `rb` and emits
one `TEX`/`TLD` per requested component (the compiler scalarises the `vec4`
result into four component intrinsics, so a shader-level `texture()` is four
TEX instructions).

## Supported SPIR-V subset

C++17 compiler, no external runtime dependency; the AISA encoder is a port of
`sw/aurora_asm/isa.py`.

| Category | Supported | Rejected (with diagnostic) |
|---|---|---|
| Versions | SPIR-V 1.0–1.6, `Logical` memory model | physical addressing, unknown capabilities/extensions |
| Capabilities/extensions | `Shader`, `Float16`, `Int16`, `Int8`, the 16/8-bit storage capabilities, `DotProduct*`, `CooperativeMatrixKHR`, `VulkanMemoryModel`; `SPV_KHR_shader_float16_int8`, `SPV_KHR_16bit_storage`, `SPV_KHR_8bit_storage`, `SPV_KHR_storage_buffer_storage_class`, `SPV_KHR_integer_dot_product`, `SPV_KHR_cooperative_matrix`, `SPV_KHR_vulkan_memory_model` | everything else (named in the diagnostic) |
| Types | `void`, `bool`, 8/16/32-bit int, 16/32-bit float, vectors 2–4, arrays, runtime arrays, structs, pointers, cooperative matrix (16×16, Subgroup, INT8/FP16 A/B and INT32/FP32 accumulator), `OpTypeImage`/`Sampler`/`SampledImage` (2D, non-array, non-MS, sampled=1, RGBA8) | matrices, 64-bit int/float, storage images, cube/3D/array/MS images; cooperative matrix shapes other than 16×16×16, non-Subgroup scope, 32-bit A/B components |
| Storage | StorageBuffer, Uniform (std430/std140 offsets, including packed 8/16-bit elements), PushConstant (32-bit), Workgroup (32-bit), Private/Function locals, compute Input builtins, UniformConstant sampled images/samplers | Output, cross-workgroup, generic pointers; 8/16-bit push constants, workgroup memory and graphics stage records |
| Memory | `OpLoad`, `OpStore`, `OpAccessChain`/`OpInBoundsAccessChain`, dynamic array indices, constant struct/vector indices; `LDG`/`STG` with U8/S8/U16/S16 element widths; `OpCooperativeMatrixLoadKHR`/`StoreKHR` (RowMajor/ColumnMajor, constant stride); `OpImageSampleImplicitLod`/`ExplicitLod` (Lod 0)/`OpImageFetch`/`OpImage` → `TEX`/`TLD` | pointer phi/select, local arrays, `OpArrayLength`, `OpCopyMemory`; Volatile/MakePointerAvailable memory operands, vector-typed cooperative matrix pointers; explicit LOD ≠ 0, bias/gradients/offsets |
| Integer | 8/16/32-bit add/sub/mul, shifts, and/or/xor/not, signed/unsigned compares, `OpSNegate`, `OpSConvert`/`OpUConvert`; `OpSDot`/`OpUDot`/`OpSUDot` and `Op*AccSat` for packed 4×8-bit and i8 vectors | div/mod/rem, 64-bit ops, `OpSUDotAccSat` beyond 32-bit accumulation, bitfield ops |
| Float | 32-bit add/sub/mul/div/negate, F2I/I2F, ordered `< <= > >= ==`, unordered `!=`; **FP16** add/sub/mul/div (widened to FP32, rounded back), F16↔F32 `OpFConvert`, FP16 compares | remainder, unordered `< > <= >=`, `OpFOrdNotEqual`, numerics beyond GLSL.std.450 list |
| GLSL.std.450 | `FAbs`, `Fsqrt`, `FMax`, `FMin`, `Fma`, `FClamp` | floor/ceil/round/trunc/fract/pow/exp/log/trig |
| Control flow | structured branches/loops/`OpPhi`, constant folding of branch conditions | `OpSwitch`, `OpKill`, function calls, multiple entry functions |
| Builtins | `GlobalInvocationId`, `LocalInvocationId`, `WorkgroupId`, `NumWorkGroups`, `SubgroupSize` (32) | `LocalInvocationIndex`, subgroup ops, all graphics builtins |
| Composite | construct/extract/shuffle/copy-object (32-bit lanes) | insert, dynamic vector indexing, matrices |
| Cooperative matrix | 16×16×16 Subgroup tiles; `OpTypeCooperativeMatrixKHR`, `LoadKHR`, `StoreKHR`, `MulAddKHR` (non-saturating), `LengthKHR`; `OpCompositeConstruct` splat | `OpPhi`/`OpSelect` on cooperative matrix values, saturating accumulation, `OpCooperativeMatrixLoadTensorKHR`/`NV` variants, cooperative matrix2 |
| Barriers | `OpControlBarrier` / `OpMemoryBarrier` → `MEMBAR.GPU` + `BAR.SYNC` | atomics (not emitted) |

**Uniform control flow is an AISA v1 hard requirement.**  The compiler emits
real branches and warns when a branch condition is derived from per-thread
values (`GlobalInvocationId`, `LocalInvocationId`); the backend raises
`DIVERGENT_BRANCH` if a warp actually diverges.  The demo guard is uniform at
run time (n = 1024 = 16×64).  `--reject-divergent-branches` turns the warning
into an error.  If-conversion of single-block `if` bodies is a TODO.

Other compiler limits: one entry point per module (the module's `OpEntryPoint`
is used, `pName` is recorded but not matched); no specialization constants;
live SSA registers must fit in R1–R23 (R1–R15 for kernels that use
cooperative matrices, which reserve R16–R25 for MMA fragments; clear
diagnostic otherwise); dynamic push-constant indexing is rejected.  FP16
values live in the low 16 bits of a
32-bit AISA register; int8/int16 values are kept sign- or zero-extended in a
32-bit register and truncated/sign-extended after each arithmetic result, so
the observable semantics match the declared SPIR-V integer width.  INT8 dot
products are emulated with shifts/`IMAD` (see the extension matrix); there is
no separate tensor-core ISA for `OpSDot`, but cooperative matrix mul-add does
lower to the class-6 `MMA.M16N8K16` path (see [MMA lowering](#mma-lowering-vk_khr_cooperative_matrix)).

### LLM extensions and feature matrix

The ICD advertises only extensions whose behaviour it executes.  Feature
queries (`vkGetPhysicalDeviceFeatures2`, `vkGetPhysicalDeviceProperties2`) fill
the matching structures; `vkCreateDevice` accepts exactly this extension list
and rejects a request for unsupported features.  Nothing here is a conformance
claim.

| Extension | Advertised | Implemented behaviour | Honest limits |
|---|---|---|---|
| `VK_KHR_shader_float16_int8` | yes (`shaderFloat16`, `shaderInt8`) | FP16 add/sub/mul/div, negate, compares, F16↔F32 conversion; INT8 storage, arithmetic and conversions | FP16 arithmetic is emulated by widening to FP32 and rounding back (F2F.F16/F2F.F32); INT8 arithmetic runs on 32-bit ALU with truncation. `shaderInt16` is not advertised |
| `VK_KHR_16bit_storage` | yes (`storageBuffer16BitAccess`, `uniformAndStorageBuffer16BitAccess`) | packed `f16`/`i16`/`u16` scalars and vectors in storage/uniform buffers (std430 `ArrayStride` honoured) | `storagePushConstant16` and `storageInputOutput16` are false; no 16-bit workgroup memory |
| `VK_KHR_8bit_storage` | yes (`storageBuffer8BitAccess`, `uniformAndStorageBuffer8BitAccess`) | packed `i8`/`u8` scalars and vectors in storage/uniform buffers | `storagePushConstant8` is false; no 8-bit workgroup memory |
| `VK_KHR_storage_buffer_storage_class` | yes | the StorageBuffer storage class is what the compiler already uses; extension is a compatibility alias | none |
| `VK_KHR_shader_float_controls` | yes | properties report the host IEEE-754 default: RTE rounding, denormals preserved, independence `NONE` | no execution-mode control (`DenormPreserve` etc. are not lowered); only the default mode is guaranteed |
| `VK_KHR_shader_integer_dot_product` | yes (`shaderIntegerDotProduct`) | `OpSDot`/`OpUDot`/`OpSUDot` and the AccSat variants for packed `PackedVectorFormat4x8Bit` operands and 2–4-component i8 vectors, with saturating accumulator clamping | all `*_accelerated` property flags are false; dot is emulated with shifts and `IMAD`, not a tensor unit |
| `VK_KHR_cooperative_matrix` | yes (`cooperativeMatrix`, `cooperativeMatrixRobustBufferAccess`; spec version 2) | 16×16×16 Subgroup-scope tiles; A/B `SINT8` with `SINT32` C/Result, or A/B `FLOAT16` with `FLOAT32` C/Result; `OpTypeCooperativeMatrixKHR`, `OpCooperativeMatrixLoadKHR`/`StoreKHR` (RowMajor/ColumnMajor with constant stride) and `OpCooperativeMatrixMulAddKHR` (2× `MMA.M16N8K16[.F16]` per tile); `OpCooperativeMatrixLengthKHR`; properties table with exactly those two entries, `saturatingAccumulation = VK_FALSE` | only M=N=K=16, Subgroup scope and a 32-invocation workgroup; compute-only stage; no cooperative matrix2, tensor-load, broadcast/reduce/transpose or conversion ops; no `OpPhi`/`OpSelect` on cooperative matrix values; FP16 uses the RefBackend `MMA.M16N8K16.F16` model and is functional emulation (the current RTL MMAUnit faults on FP16) |
| `VK_KHR_timeline_semaphore` | yes (`timelineSemaphore`) | timeline semaphore type, host signal, queue wait/signal values from `VkTimelineSemaphoreSubmitInfo`/`VkSemaphoreSubmitInfo`, `vkWaitSemaphores` with timeout and ANY/ALL | queue-side waits block the submitting thread (10 s cap, then `VK_ERROR_DEVICE_LOST`); binary semaphore waits are treated as already satisfied because submission is synchronous |
| `VK_KHR_synchronization2` | yes (`synchronization2`) | `vkQueueSubmit2`, `vkCmdPipelineBarrier2` (memory/buffer/image barriers, image layout tracking) | stage/access masks are accepted but ignored because execution is synchronous; `vkCmdWriteTimestamp2`/`vkCmdWaitEvents2` and queue-family ownership transfers are not implemented |

Deliberately **not advertised**, with feature queries reporting false and
extension enablement failing:

| Feature | Why not | Status / next |
|---|---|---|
| `VK_EXT_descriptor_indexing` | descriptor sets hold one descriptor per binding; runtime arrays, partially bound and update-after-bind descriptors are not implemented | not started |
| `VK_KHR_buffer_device_address` | no `PhysicalStorageBuffer` pointers / `OpConvertUToPtr` in the compiler, so advertising the address space would be dishonest | not started (the flat host-address memory model would make the address query itself easy) |
| `VK_KHR_shader_float_controls` execution modes, `VK_EXT_shader_atomic_float`, subgroup ops | not implemented | not claimed |

### MMA lowering (`VK_KHR_cooperative_matrix`)

The cooperative-matrix path is **not** a scalar checkbox: the inner loop
executes real AISA class-6 matrix instructions.

| Step | Implementation |
|---|---|
| Value storage | each cooperative matrix value is a 1 KiB per-workgroup shared-memory tile (row-major, one 32-bit slot per element; INT8 bytes are staged zero-extended) |
| Staging | `OpCooperativeMatrixLoadKHR`/`StoreKHR` move the 256 elements between global memory and the tile: each of the 32 lanes owns 8 elements, computes the `(row,col)` address from the RowMajor/ColumnMajor layout and constant stride, and uses scalar `LDG`/`STG` plus `LDS`/`STS` |
| Inner loop | `OpCooperativeMatrixMulAddKHR` packs the lane's tile elements into the lane-linear fragment ABI of [`docs/mma.md`](../../docs/mma.md) (lane `l` owns row `l/2`; 8 INT8 bytes or 8 FP16 halves of A, 4 values of each B/C 8-wide N tile), issues **two** `MMA.M16N8K16` (INT8) or two `MMA.M16N8K16.F16` (FP16) instructions, and writes the 16×8 D fragments back to the staging tile |
| Shapes | A is 16×16, B is 16×16, C/result are 16×16; the two MMAs cover the N=8 sub-tiles. K=16 is the AISA MMA reduction width |
| Encoding | no new opcode: the existing class-6 `MMA.M16N8K16`/`.F16` encodings from `sw/aurora_asm/mma.py` are emitted; `make_mma()` and the class-6 decoder were added to the C++ encoder and cross-checked against `isa.py` in `test_aisa`, and the RefBackend gained the execution units |

**Silicon status.**  INT8 `MMA.M16N8K16` is the same tensor path implemented by
the synthesizable RTL `MMAUnit` (`docs/mma.md` §7), so the INT8 cooperative
matrix lowering maps onto a real hardware block.  FP16 `MMA.M16N8K16.F16` is
assembler/emulator-only today: the RTL decodes it and raises a clean
illegal-instruction fault.  The FP16 cooperative matrix entry is therefore
**functional emulation** on the RefBackend, not a silicon claim.  The tensor
core work still needed for FP16 is an RTL FP16 MMA datapath (FP16 multiply +
FP32 accumulate), wider-K encodings (`M16N8K32/K64` INT8, `K32` FP16) and the
hardware fragment-load path (`LDSM`/`WMMA.LOAD`) that would remove the
software packing.

**Measured cost.**  For the 64×64×64 demo (16 workgroups, 4 K-steps, 8 MMA
instructions per workgroup, 0.524 M MACs per dispatch) the MMA lowering
retires **18384** RefBackend instructions and takes **~11.3 ms** median on
the interpreter; the scalar MAC expansion this replaced retired **40336**
instructions and took **~22.1 ms**.  The remaining time is dominated by the
interpreter's scalar global staging and the per-instruction fetch/decode, not
by the two MMA instructions per tile; these are interpreter measurements, not
hardware projections.

### Graphics stages (vertex / fragment)

The same compiler accepts `OpEntryPoint Vertex` and `OpEntryPoint Fragment`
modules.  Graphics shaders are straight-line (or uniformly branched) SPIR-V
from `glslangValidator`; the compute builtins are replaced by a canonical
staging ABI:

```
vertex input record    vec4 attribute at 16 * location
vertex output record   gl_Position at 0, vec4 at 16 + 16 * location
fragment input record  x/y at 0/4, vec4 varying at 16 + 16 * location
fragment output record vec4 colour at 0
```

| Graphics feature | Supported | Rejected (with diagnostic) |
|---|---|---|
| Vertex inputs | `Location`-decorated float vectors 1–4, locations 0–15, `VertexIndex` builtin | integer/normalized attributes, `FragCoord`, other builtins |
| Vertex outputs | `gl_Position` (vec4), `Location`-decorated float vectors 1–4, locations 0–15 | clip/cull distance, point size, multiple position outputs |
| Fragment inputs | `Location`-decorated float vectors 1–4 (perspective-correct interpolation), locations 0–15 | integer/flat varyings, other builtins |
| Fragment outputs | one `vec4` at location 0 | multiple outputs, non-vec4 outputs |
| Storage | `Input`, `Output`, `PushConstant`, `Private`, `Function`, `UniformConstant` combined image samplers | storage buffers, shared memory, storage images, separate samplers |
| Images | `sampler2D` (combined image sampler) with `texture()`/`texelFetch()`, linear/nearest, clamp/repeat, packed mips with fixed LOD/bias and trilinear, sRGB decode | derivative/explicit-LOD shader ops, gradients/offsets, integer formats, cube/array/MS images, depth compare, swizzle, sRGB targets |

The ICD launches each stage as a 1-D block of 64 invocations.  The software
rasterizer performs near-plane clipping (other clip planes are handled by the
scissor/bounding-box clamp), perspective divide, viewport transform, backface
culling, edge-function coverage, perspective-correct varying interpolation and
perspective-correct depth interpolation.  There is no blending or top-left
rule (MSAA is described below): triangles use replace semantics, so shared edges may be
generated twice; with a depth attachment the strict compare rejects the
duplicate write, and without one the duplicate write is identical for the
single supported colour attachment.

### Textures and samplers (G6 software increment)

One sampled RGBA8 2D image can be bound through a combined image sampler and
sampled from a fragment or compute shader on the host `RefBackend`.  This is
the "texture unit": the fragment stage supplies a perspective-correct UV from
the rasterizer's varying interpolation, and the class-5 `TEX`/`TLD`
instructions perform nearest/linear lookup in device memory.  On
`AURORA_VK_BACKEND=sim` the same `TEX`/`TXL`/`TLD` ops execute in the per-CU
RTL TMU (G6.6b/c).

| Piece | Implemented subset |
|---|---|
| Image | 2D, linear, 1..13 packed mip levels, array layer 0, `VK_FORMAT_R8G8B8A8_UNORM` or `_SRGB`, sampled/transfer usage; per-level `vkCmdCopyBufferToImage`; barriers track the layout |
| View | `VK_IMAGE_VIEW_TYPE_2D`, base mip 0, up to all image mips, layer 0, no swizzle |
| Sampler | `VK_FILTER_NEAREST`/`VK_FILTER_LINEAR` (mag == min), `CLAMP_TO_EDGE`/`REPEAT` on U/V/W, `VK_SAMPLER_MIPMAP_MODE_NEAREST`/`LINEAR`, fixed `mipLodBias` in `[-8, 8]`, no anisotropy, no compare, no unnormalized coordinates |
| Descriptor | `VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER` (GLSL `sampler2D`), `SAMPLED_IMAGE`; `SAMPLER` alone is accepted but separate `texture2D`+`sampler` lowering is rejected |
| SPIR-V | `OpTypeImage`/`OpTypeSampler`/`OpTypeSampledImage` (2D, non-array, non-MS, sampled=1), `OpLoad` of `UniformConstant`, `OpImageSampleImplicitLod`, `OpImageSampleExplicitLod` with Lod 0 (how `glslang` lowers `texture()` in compute), `OpImageFetch` (+ `OpImage` extraction), `OpVectorTimesScalar`; gradient/explicit-LOD shaders are still rejected at pipeline creation |
| AISA | `TEX` (filtered 2D sample, implicit LOD = bias), `TXL` (explicit F32 LOD in `ra+2`), `TLD` (unfiltered mip-0 fetch); `ra/ra+1` = (u,v) or (x,y), `rb` = constant-bank TEX descriptor offset, `rd..rd+3` = RGBA F32 |

The TEX descriptor (48 bytes) is filled by the ICD for every
`combined image sampler` binding at
`0x900 + 48*slot`, where `slot = (const_bank_offset - 0x100)/16`:

| Offset | Field |
|---|---|
| `0x00` | `u64` device address of texel (0,0) |
| `0x08` | `u32` width (1..4096) |
| `0x0c` | `u32` height (1..4096) |
| `0x10` | `u32` row pitch in bytes |
| `0x14` | `u32` filter (0 nearest, 1 linear) |
| `0x18` | `u32` address mode U (0 clamp-to-edge, 1 repeat) |
| `0x1c` | `u32` address mode V |
| `0x20` | `u32` format (0 = `R8G8B8A8_UNORM`, 1 = `R8G8B8A8_SRGB`; integer values are rejected loudly) |
| `0x24` | `u32` mip count (0/1 = one level, up to 13) |
| `0x28` | `u32` bytes between mip levels (0 = packed ladder, else level i = base + i*stride) |
| `0x2c` | `u32` flags: bit0 sRGB decode, bit1 trilinear, bits 8..15 signed Q4.4 LOD bias |

The `samplerAnisotropy` feature stays false, `vkGetPhysicalDeviceFormatProperties`
advertises `SAMPLED_IMAGE_BIT | SAMPLED_IMAGE_FILTER_LINEAR_BIT` for
`R8G8B8A8_UNORM` and `R8G8B8A8_SRGB`, and format properties still report only
what executes (sRGB has no colour-attachment bit).

**Layout validation.** Sampling requires the image to be in
`VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL` (or `GENERAL`); the ICD validates
the tracked layout at draw/dispatch time and returns
`VK_ERROR_INITIALIZATION_FAILED` rather than reading stale memory.
`vkCmdCopyBufferToImage` requires a `TRANSFER_DST_OPTIMAL`/`GENERAL`
destination and `VK_IMAGE_USAGE_TRANSFER_DST_BIT`;
`vkCmdCopyImageToBuffer` requires a `TRANSFER_SRC_OPTIMAL`/`GENERAL` source and
`VK_IMAGE_USAGE_TRANSFER_SRC_BIT`.

**Limits.** No derivative-based LOD (the shader path has no derivative source;
implicit LOD is the descriptor/sampler bias), no integer formats, no
cube/3D/array/multisample images, no separate samplers, no depth compare, no
anisotropy.  sRGB is sampled/transfer only (no ROP encode) and is decoded
after 8-bit filtering, so bilinear sRGB edges are a documented approximation.
The fragment shader receives the rasterizer's perspective-correct UV; TEX only
does the lookup.  A `vec4` `texture()` becomes four TEX instructions (the
compiler scalarises components), so the interpreter cost is one lookup per
component.

The texture path itself samples only 1× images; 4× MSAA attachments are a
separate G6.5 increment described below and cannot be bound to a sampler.

Verified by the `texture_sampling` CTest (nearest/linear, clamp/repeat,
texel fetch, descriptor and layout validation, all 4096 pixels exact) and
`demo_textured_cube` (512×512, 106414/106414 covered pixels exact against the
CPU reference).  Exact commands:

```sh
ctest --test-dir build/vulkan -R 'texture_sampling|demo_textured_cube' -V
VK_ICD_FILENAMES=$PWD/build/vulkan/aurora_icd.x86_64.json \
  build/vulkan/aurora_vk_textured_cube build/vulkan/textured_cube.png
```

### Multisample anti-aliasing (G6.5)

The host `RefBackend`/ICD implements fixed-pattern **4× MSAA** for render-pass
colour and depth attachments.  `VkImageCreateInfo.samples` /
`VkAttachmentDescription.samples` accept 1× or 4×; `samples=2`/`8×` and any
other count are rejected with `VK_ERROR_FEATURE_NOT_PRESENT`.  A 4× image is
attachment-only (no sampled/transfer usage).  The pipeline's
`rasterizationSamples` must match the render pass; `sampleShadingEnable`,
`alphaToCoverageEnable` and `alphaToOneEnable` must be `VK_FALSE`
(`sampleRateShading` stays false).  `pSampleMask`, when supplied, masks the
fixed coverage bits.

| Piece | Implemented subset |
|---|---|
| Sample positions | Four fixed positions per pixel, top-left origin: `(3/8,1/8)`, `(7/8,3/8)`, `(1/8,5/8)`, `(5/8,7/8)` (`aurora::kRasterSamplePositions4`) |
| Image layout | Linear, sample-contiguous: sample `s` of pixel `(x,y)` at `y*rowPitch + (x*4+s)*4`; `rowPitch = width*4*4`.  The 4× colour image is 4 bytes × 4 samples per pixel and the 4× depth image 4 float bytes × 4 samples |
| Raster/FS | One edge test per sample, one fragment per pixel with ≥1 covered sample, shaded once at the pixel centre (no sample shading); per-sample perspective-correct depth, per-sample ROP depth test/write and colour writes |
| Resolve | `VkSubpassDescription::pResolveAttachments` (1×, same RGBA8 format, after the colour/depth attachments) resolves at `vkCmdEndRenderPass`; `vkCmdResolveImage` performs the same full-image colour resolve.  Every 1× texel is `round((s0+s1+s2+s3)/4)`; uncovered samples keep the clear/load value, so edges blend with the background |
| Validation | Colour/depth sample counts must match, a resolve attachment requires a 4× colour attachment, framebuffer views must match the render-pass samples, and 4× pipelines are rejected on the RTL backend |

The 1× path is unchanged (one fragment per covered pixel centre, no resolve).
Limits: no 8×/2×, no sample shading/centroid interpolation, no
alpha-to-coverage, no multisampled sampling or copies, no depth resolve (core
Vulkan has no depth resolve command; the test reads the 4× depth attachment
directly), no RTL MSAA, and no top-left fill rule.  See
[`docs/05-vulkan.md` §5.2](../../docs/05-vulkan.md#52-4-msaa-g65) and
[`docs/13-real-gpu-roadmap.md` G6](../../docs/13-real-gpu-roadmap.md#g6--graphics-v2-on-the-rtl-path).

Exact commands and results:

```sh
ctest --test-dir build/vulkan -R 'msaa_pipeline|demo_msaa' -V
VK_ICD_FILENAMES=$PWD/build/vulkan/aurora_icd.x86_64.json \
  build/vulkan/aurora_vk_msaa_triangle build/vulkan
```

```
msaa: caps: colour/depth 4x advertised, sampleRateShading false
msaa: edge: interior=2048 exterior=1984 partial=64, pixel(32,32) samples=G,0,G,0 resolve=(0,128,0,255)
msaa: 1x comparison: green=2112 intermediate=0
msaa: depth-resolve: edge depth samples = 0.250,0.750,0.250,0.750; resolved = 128,128,0; interior near=0.25 far=0.75
msaa: explicit vkCmdResolveImage matches the resolve attachment (16384 bytes)
msaa: validation: 2x/8x, 4x sampled/transfer, sample mismatch and sample shading rejected loudly
test_msaa: PASS

msaa_triangle: 256x256 flat triangle, 1x vs 4x resolve attachment
msaa_triangle: 1x covered=20808 intermediate=0
msaa_triangle: 4x covered=21217 interior=20808 intermediate(edge)=409
msaa_triangle: sample-average mismatches=0, interior mismatches vs 1x=0
msaa_triangle: wrote build/vulkan/msaa_triangle_1x.png, build/vulkan/msaa_triangle_4x.png and build/vulkan/msaa_triangle_compare.png (1x | 4x)
msaa_triangle: PASS
```

![1x vs 4x MSAA triangle](../../docs/images/msaa-triangle.png)

### Depth attachment (`VK_FORMAT_D32_SFLOAT`)

The graphics path supports one optional depth attachment:

- a linear 2D `VK_FORMAT_D32_SFLOAT` image (usage
  `DEPTH_STENCIL_ATTACHMENT_BIT`, aspect `DEPTH_BIT`), bound to framebuffer
  attachment index 1 with
  `VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL`;
- render-pass attachment 1 with `loadOp` `CLEAR` (clear value is
  `pClearValues[1].depthStencil.depth`), `LOAD` or `DONT_CARE`, and `storeOp`
  `STORE`/`DONT_CARE`;
- `VkPipelineDepthStencilStateCreateInfo` with `depthTestEnable`,
  `depthWriteEnable` and any of the eight `VkCompareOp` values (the demo uses
  `LESS`).  `depthBoundsTestEnable` and `stencilTestEnable` are rejected with
  `VK_ERROR_FEATURE_NOT_PRESENT`; D16/D24S8/D32FS8 formats are rejected with
  `VK_ERROR_FORMAT_NOT_SUPPORTED`;
- `vkCmdClearDepthStencilImage` (depth aspect only) in addition to the
  render-pass clear.

Depth convention: the vertex shader writes Vulkan clip-space z (visible range
`0 <= z <= w`).  The rasterizer divides by `w` (`z_ndc = z_clip / w`, in
`[0, 1]`), interpolates `z_ndc` linearly in screen space (valid for a
perspective projection) and maps it through the viewport depth range:
`z_f = minDepth + (maxDepth - minDepth) * z_ndc`.  The ROP compares `z_f`
against the stored D32 value and writes it when the compare passes and
`depthWriteEnable` is set.

Limitations: depth attachments may be 1× or 4× but there is no depth resolve;
no far-plane clipping, so a fragment
whose `z_f` falls outside `[0, 1]` is rejected when a depth attachment exists
(rather than clipped); no depth bias/clamp/bounds; no stencil; early-Z is not
performed (the fragment shader runs before the depth test); depth images have
no transfer usage (read the attachment through mapped memory instead); image
layouts including the depth layouts remain validated no-ops over the same
linear host memory.  Graphics push constants must be covered by a range that
starts at offset 0.

## RefBackend

`src/backend/ref_backend.cpp` is a compact AISA interpreter for the instructions
the compiler emits:

- per-lane 32-bit GPRs, 8 predicates, 16 uniform registers for 2–4 warps;
- round-robin warp scheduling, `BAR.SYNC` release when all live warps arrive,
  deadlock detection, `DIVERGENT_BRANCH` detection;
- per-workgroup shared memory (≤32 KiB), bounds/size/alignment-checked global
  and constant memory;
- device memory is host memory behind a checked allocation registry, so
  `vkMapMemory` and the interpreter see the same bytes;
- FP16 support for the ISA-defined `F2F.F16` (F32→F16, round-to-nearest-even),
  `F2F.F32` (F16→F32), `FADD.F16` and `FMUL.F16` operations, which back the
  emulated `shaderFloat16` path; the compiler lowers FP16 sub/div to those
  primitives plus FP32;
- executes the class-6 `MMA.M16N8K16` (INT8→INT32) and
  `MMA.M16N8K16.F16` (FP16→FP32) instructions, which back the cooperative
  matrix lowering; the fragment layouts and arithmetic follow
  `sw/aurora_asm/mma.py` (the ISA golden model);
- not a cycle model: no caches, coalescing, latency, atomics, MMIO or real
  tensor-unit timing.  The Python emulator (`sw/aurora_asm/emu.py`) remains the
  ISA golden model.

## SimBackend (Verilator RTL)

`src/backend/sim_backend.cpp` executes the same AISA kernels on the RTL model.
It is selected with `AURORA_VK_BACKEND=sim` (the default remains `RefBackend`)
and shells out to `aurora_sim` once per dispatch:

```
device memory ──relocate──▶ 256 MiB image.bin ──aurora_sim──▶ device.bin ──▶ device memory
                             (+ code + constant bank)       (full 256 MiB)
```

- Allocations are copied into the image at 2 MiB and up (sorted, 64-byte
  aligned — the A20 rasterizer/ROP address 64-byte lines); the kernel is
  placed at 1 MiB and the 64 KiB constant bank at 1.5 MiB.  Descriptor-table
  entries and the graphics staging bases are rewritten to image addresses,
  push constants and the staging strides are copied verbatim.
- The RTL AISA subset has no 64-bit ALU ops, so kernels compiled for this
  backend set `CompileOptions::narrow_addresses`: dynamically indexed storage
  accesses and the vertex/fragment staging pointers use 32-bit arithmetic
  instead of `IMAD.WIDE`.  All simulator addresses fit in 32 bits, so this is
  exact for the image.
- Graphics (G6): `vkCmdDraw` for the triangle/cube subset runs the vertex
  shader, A20 rasterizer, fragment shader and ROP on the RTL (four simulator
  passes).  The host does only the fixed-function work the A20 lacks (input
  assembly, clip→screen, culling, scissor, varying interpolation, float→RGBA8,
  D32↔24-bit depth).  Supported: one RGB8A8 colour attachment, `D32_SFLOAT`
  depth with `LESS`/`LESS_OR_EQUAL`/`ALWAYS`/`NEVER`, replace blend, write
  mask, static viewport/scissor, cull, 1..128 × 1..128 framebuffers.  Anything
  outside that fails loudly — there is no host-rasterizer fallback.  See
  [`docs/vulkan-rtl-backend.md §5`](../../docs/vulkan-rtl-backend.md#5-graphics-on-the-rtl-g6).
- Sampled images (`TEX`/`TLD`) are **host-RefBackend only**: the A20 has no
  TMU, so `vkCreateGraphicsPipelines` rejects a graphics pipeline whose shader
  binds a sampled image when `AURORA_VK_BACKEND=sim` is selected.
- 1-D dispatch only (`grid = gx × 1 × 1`, `block = n × 1 × 1`), n ≤ 128
  threads, ≤65535 workgroups, ≤32 KiB shared memory, no 64/128-bit memory
  accesses and no per-access bounds checking.
- Slow by design: ≈1.5–2 × 10^3 RTL cycles/s on the reference `-O0` build
  plus a 256 MiB image round trip per pass (vecadd ≈19.4k cycles / ≈13 s,
  saxpy ≈46k cycles / ≈28 s, 64×64 triangle ≈80k cycles over 4 passes / ≈164 s,
  64×64 cube ≈394 s in one CTest run).  The wall time is build-dependent.
- The LLM extensions are **not** validated on this backend: the RTL build has
  no `F2F.F16`/`FADD.F16`/`FMUL.F16` units, so the FP16 GEMV path is
  RefBackend-only.  The INT8 dot path lowers to shifts/`IMAD` and may run, but
  it is not part of the RTL test matrix.  Use the default RefBackend for the
  LLM feature tests.

Exact mapping, environment variables, build targets, cycle measurements and
failure diagnostics are in
[`docs/vulkan-rtl-backend.md`](../../docs/vulkan-rtl-backend.md).

## ICD coverage and known gaps

Implemented Vulkan 1.3 core commands: instance/device creation and queries,
Vulkan 1.1+ `*Properties2`/`*Features2` queries, memory/buffer objects,
descriptor set layouts/pools/sets and updates, pipeline layouts, compute
pipelines, pipeline cache (empty), command pools/buffers and the compute
command path, fences, semaphores, events, `vkDeviceWaitIdle`, plus the graphics
subset: 2D linear RGBA8 images/image views, render passes/framebuffers with one
colour attachment, an optional depth attachment and an optional 1× resolve
attachment (1× or fixed-pattern 4× samples), graphics pipelines (vertex + fragment SPIR-V, static
viewport/scissor, triangle list), combined image samplers and a sampled RGBA8
texture unit (`TEX`/`TLD`), `vkCmdClearColorImage`,
`vkCmdBindVertexBuffers`, `vkCmdDraw`, `vkCmdCopyImageToBuffer`,
`vkCmdCopyBufferToImage`, `vkCmdResolveImage` (4×→1× colour) and validated
no-op image layout transitions.

Deliberately unsupported (returns an error + log): derivative/explicit-LOD
shader sampling (raw `TXL` exists but the compiler does not emit it),
cube/array/3D images, 2×/8× MSAA, multisampled sampling/copies, separate
image+sampler objects, multiple
samplers per shader, buffer views, optimal/mutable images, image formats other than
R8G8B8A8_UNORM/SRGB and D32_SFLOAT, more than one colour attachment or more than
one depth attachment, multiple subpasses, stencil (and D24S8/D32FS8), depth
bounds/bias/clamp, blending, dynamic state, instancing, indexed draws,
geometry/tessellation stages, storage images,
`vkCmdDispatchIndirect`, sparse binding, specialization constants, descriptor
arrays, dynamic descriptor offsets, uniform/storage texel buffers, query
pools/timestamps, dynamic rendering, `vkCmdWriteTimestamp2`/`vkCmdWaitEvents2`,
and queue-family ownership transfers.  The two LLM extensions that are *not*
advertised (`VK_EXT_descriptor_indexing`, `VK_KHR_buffer_device_address`) fail
extension enablement with `VK_ERROR_EXTENSION_NOT_PRESENT`; their feature
queries report false.

Other gaps:

- `vkQueueSubmit` executes synchronously on the calling thread.  An unsignaled
  fence can therefore never become signaled; `vkWaitForFences` returns
  `VK_TIMEOUT` rather than blocking forever.
- No Vulkan validation; invalid API usage may be rejected inconsistently.
- The instance accepts API versions ≤1.3.  Tooling that requests 1.4 (the
  system `vulkaninfo` does) is correctly refused with
  `VK_ERROR_INCOMPATIBLE_DRIVER`; use the loader-level tests instead.
- No external-synchronisation or queue-family transfer semantics beyond the
  single compute+transfer family.  Timeline waits are host-side: a queue wait
  blocks the submitting thread until the value is reached (host signals wake
  it) with a 10 s safety cap.
- No performance work: every dispatch is interpreted workgroup by workgroup.
  The API/GPU trace measures this honestly; nothing is cached or reordered.
- Graphics has one depth attachment (`D32_SFLOAT`), fixed-pattern 4× MSAA on
  the host backend and one sampled texture but no 8× MSAA, blending, top-left
  fill rule, instancing or indexed draws; every draw synchronously
  runs vertex fetch, a RefBackend vertex stage, the host rasterizer, a
  RefBackend fragment stage (with `TEX` lookups) and a host depth+colour ROP.
- Image layout transitions are validated and tracked but are no-ops: all
  supported layouts address the same linear host-visible memory.
- The ICD links with `-Wl,-Bsymbolic` so its internal `vk*` table references
  bind to itself rather than the loader's exported entry points.

## Files

| Path | Purpose |
|---|---|
| `include/aurora/aisa.hpp`, `src/aisa.cpp` | AISA encoder/decoder/branch builder (C++ port of `isa.py`) |
| `include/aurora/backend.hpp`, `src/backend/ref_backend.cpp` | device memory + backend interface + RefBackend |
| `src/backend/sim_backend.cpp` | Verilator/RTL SimBackend: image relocation, script generation, `aurora_sim` process, copy-back |
| `include/aurora/rasterizer.hpp`, `src/backend/rasterizer.cpp` | software rasterizer: clip, perspective divide, edge functions, interpolation |
| `include/aurora/compiler.hpp`, `include/aurora/compiler_llvm.hpp` | compiler ABI (LLVM pipeline) |
| `llvm/spirv_to_llvm.cpp`, `llvm/llvm_ir_to_aisa.cpp`, `llvm/compile_llvm.cpp` | SPIR-V→LLVM IR front-end, `opt` driver, LLVM-IR→AISA backend |
| `tools/spirv2aisa_main.cpp` | compiler CLI |
| `src/icd/icd.cpp` | Vulkan ICD entry points, object model, extensions, timeline/sync2 |
| `include/aurora/trace.hpp`, `src/trace.cpp` | `AURORA_VK_TRACE` Chrome Trace Event writer (API + GPU timelines) |
| `tools/perf/aurora_api_trace.py` | trace summariser and self-contained HTML report |
| `demos/*.comp`, `demos/host.c` | GLSL compute kernels and C host demo |
| `demos/triangle/` | triangle vertex/fragment GLSL and C host demo + PNG writer |
| `demos/cube/` | depth-tested 3D cube GLSL + C host demo, CPU reference rasterizer, PNG/PPM writer |
| `demos/textured_cube/` | textured 3D cube GLSL + C host demo: procedural checker upload, sampler/descriptor setup, CPU reference TEX math, PNG/PPM writer |
| `demos/msaa_triangle/` | 1× vs fixed-pattern 4× MSAA triangle demo: 4× colour/depth + 1× resolve attachment, sample-average and edge-pixel checks, three PNGs |
| `demos/llm/` | INT8 and FP16 GEMV shaders + demo, and the cooperative-matrix INT8/FP16 64×64×64 GEMM shaders + demo (`gemm_demo.cpp`) with CPU reference, latency and Gop/s report |
| `demos/aurora_icd.x86_64.json.in` | ICD manifest template (paths substituted by CMake) |
| `tests/` | C++ tests (including `test_graphics.cpp`, `test_msaa.cpp`, `test_textures.cpp`, `test_extensions.cpp`, `test_sim_backend.cpp`), shared-memory/LLM/texture shaders, `test_api_trace.py`, `test_textured_cube.py`, `test_msaa_demo.py`, `run_graphics_rtl.py`, negative-case script, `run_sim.sh` RTL driver |
| `scripts/fetch-vulkan.sh` | pinned toolchain acquisition |
| `../../docs/vulkan-rtl-backend.md` | RTL backend mapping, limits, performance and tests |
