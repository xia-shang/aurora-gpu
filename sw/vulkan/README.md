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
category (compute, graphics) compiles through this pipeline.  LLVM 18 is
required: `scripts/fetch-llvm.sh` installs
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
general-compute shader features (FP16 arithmetic, 16/8-bit storage, packed INT8
dot products, scalar 64-bit integer `shaderInt64`), sampled 2D images with nearest/linear filtering and clamp/repeat
addressing (the G6 software texture increment and the G6.6b RTL TMU increment),
timeline semaphores and `synchronization2`, bounded `VK_KHR_copy_commands2`
copy/blit/resolve commands, and an Nsight-Systems-style API/GPU trace
(`AURORA_VK_TRACE`).  Everything outside the documented subset fails loudly
(`VK_ERROR_FEATURE_NOT_PRESENT` / `VK_ERROR_INITIALIZATION_FAILED` + a log
line); nothing is silently ignored.  There is no Vulkan conformance claim and
none of the emulated FP16/INT8 features imply one.  The retained matrix
accelerator path is legacy and out of product scope (see
[Legacy, out of product scope](#legacy-out-of-product-scope)).

## What works (verified by `ctest`)

| Layer | Verified behaviour |
|---|---|
| Loader/ICD interface | ICD interface version 5 (`vk_icdGetInstanceProcAddr`, `vk_icdGetPhysicalDeviceProcAddr`, `vk_icdNegotiateLoaderICDInterfaceVersion`); instance/device enumeration through `libvulkan.so.1` |
| Device | 1 physical device ("Aurora GPU (AISA RefBackend)"), Vulkan 1.3, one compute+transfer queue, one 256 MiB host-visible/coherent memory type |
| Buffers/memory | create/bind/destroy, `vkAllocateMemory`/map/unmap/flush/invalidate, buffer device addresses on RefBackend and bounded RTL SimBackend compute (16-byte aligned, feature-gated), `VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT` |
| Descriptors | storage/uniform buffer, combined/sampled image, **storage image**, **input attachment** (`VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT`, 1× RGBA8_UNORM colour attachments in `SHADER_READ_ONLY_OPTIMAL`) and sampler bindings; **storage-buffer and sampled/storage-image descriptor arrays** (1..32 buffers, 2..32 images), fixed or runtime-sized (`OpTypeRuntimeArray` bounded by layout `descriptorCount`), variable count, partially bound/update-after-bind, `dstArrayElement` updates; **non-zero dynamic storage/uniform-buffer descriptor offsets** (fixed-count scalar or array bindings, 16-byte alignment); conservative **robustBufferAccess**/**nullDescriptor** zero/discard semantics; `VK_EXT_mutable_descriptor_type` mutable layout bindings/pools with active concrete-type tracking, writes/copies and runtime consuming-type validation on both backends; pipeline layouts, pools/sets, `vkUpdateDescriptorSets`, `vkCmdBindDescriptorSets` |
| Pipelines | `vkCreateComputePipelines` compiles SPIR-V at pipeline creation; push constants (≤256 B); one entry point per module |
| Commands | `vkCmdDispatch`, `vkCmdCopyBuffer`/`vkCmdCopyBuffer2` (+KHR aliases), `vkCmdCopyImage`/`vkCmdCopyImage2`, `vkCmdCopyBufferToImage`/`vkCmdCopyBufferToImage2`, `vkCmdCopyImageToBuffer`/`vkCmdCopyImageToBuffer2`, `vkCmdBlitImage`/`vkCmdBlitImage2`, `vkCmdResolveImage`/`vkCmdResolveImage2`, `vkCmdFillBuffer`, `vkCmdUpdateBuffer`, `vkCmdPipelineBarrier`, `vkCmdPushConstants` |
| Synchronisation | fences signal synchronously on submit; timeline semaphores with feature-gated creation, monotonic host/queue signals, host `vkWaitSemaphores` (ALL/ANY, timeout, threaded wake), and a real CP `FENCE` acknowledgement on the RTL path; `vkQueueSubmit2` + `vkCmdPipelineBarrier2`; binary semaphores and events |
| Device extensions | 124 device extensions at the default Vulkan 1.3 profile on both the host RefBackend and the RTL SimBackend (fewer at 1.1 because post-1.1 extensions are hidden; including the bounded G5.xb BDA path, Batch-15 bounded subgroup extended types, spec-version-2 `VK_KHR_shader_subgroup_rotate` and `VK_EXT_primitive_topology_list_restart`), see the [extension matrix](#extension-and-feature-matrix); the legacy out-of-scope extension path is not advertised and is quarantined in [Legacy](#legacy-out-of-product-scope) |
| Compute shader features | FP16 arithmetic + conversions, 16/8-bit storage-buffer access and **8/16-bit storage push constants** (`storagePushConstant16/8`), INT16/INT8 arithmetic (`shaderInt16`, `shaderInt8`; Int8 capability requires the enabled `shaderInt8` feature at pipeline creation and 8-bit Input/Output stage variables are rejected per VUID-RuntimeSpirv-None-10980), `OpSDot`/`OpUDot`/`OpSUDot`/`Op*AccSat` (packed 4x8 and i8-vector), **read-only uniform buffer blocks** (std140/std430, dynamic offsets, robust guards), **bounded scalar 32/64-bit integer/boolean `OpSpecConstantOp` folding**, bounded 8/16-bit `VK_KHR_shader_subgroup_extended_types`, bounded wave32 `VK_KHR_shader_subgroup_rotate` (`shaderSubgroupRotate`/`shaderSubgroupRotateClustered`) and compute-entry `SPV_KHR_subgroup_uniform_control_flow` (`SubgroupUniformControlFlowKHR`) declaration/feature gating; **seventeen-format storage images** (`RGBA8_UNORM/UINT/SINT`, `R32_UINT/SINT/SFLOAT`, `RGBA16F/UINT/SINT`, and narrow `R8/R16/RG16_UINT/SINT/SFLOAT`, fixed/runtime descriptor arrays, R32_UINT unsigned and R32_SINT signed integer image atomics; bounded single-mip 3D `image3D`/`uimage3D`/`iimage3D` read/write/querySize/queryLevels with `ivec3` coordinates and depth in the existing descriptor's upper flags word); **bounded BDA pointer graphs/atomics/barriers**; **robustBufferAccess/nullDescriptor** guarded scalar/64/128-bit buffer accesses and null buffer/image reads-zero/discard; 10-binding mix tested on RefBackend |
| API tracing | `AURORA_VK_TRACE=<path.json>` Chrome Trace of host API calls + GPU-timeline spans; `tools/perf/aurora_api_trace.py` summary and self-contained HTML report |
| Backend | AISA ALU/FP/MEM/CTRL/MISC interpreter plus the class-5 `TEX`/`TLD` texture unit (including bounded 2D/array/cube image-gather lowering to TLD, cube TLD gather taps and raw-depth R8/R16/D16/D32 compare TLD on both RefBackend and RTL), warp-synchronous scheduling, shared memory, workgroup barriers, bounds-checked device memory; the legacy matrix units are documented in [Legacy](#legacy-out-of-product-scope) |
| Images | 2D linear `VK_FORMAT_R8G8B8A8_UNORM` colour/sampled/**storage**, storage-only `R32_UINT/SINT/SFLOAT`, `R8G8B8A8_UINT/SINT`, `R16G16B16A16_SFLOAT/UINT/SINT` and `VK_FORMAT_D32_SFLOAT` depth images at 1×, plus 1×/fixed-pattern 4× colour and depth render-pass attachments (sample-contiguous linear storage), memory binding, views, `VK_IMAGE_USAGE_SAMPLED_BIT`, `VK_IMAGE_USAGE_STORAGE_BIT`, `vkCmdClearColorImage`, `vkCmdClearDepthStencilImage`, validated no-op layout transitions (including `SHADER_READ_ONLY_OPTIMAL` and `GENERAL`; storage-only formats limited to `UNDEFINED`/`GENERAL`/transfer layouts and GENERAL storage descriptors with bounded alias rules) |
| Render passes | 1–4 colour attachments plus an optional shared D32/D24S8/D32S8 depth/stencil attachment, optional 1× colour resolves (all-or-none) and optional 1× depth/stencil resolve (clear/load/store ops), framebuffers with colour/depth/resolve views, begin/end, clear at pass start, automatic 4×/8×→1× resolves at pass end; G6.9g.2 1–4 subpasses with `vkCmdNextSubpass`/`vkCmdNextSubpass2`, per-subpass colour/depth references, preserve attachment lists, bounded ordered subpass dependencies and 1× RGBA8_UNORM colour plus bounded depth/stencil aspect input-attachment sampling (`subpassInput`/`subpassLoad` -> exact `TLD` reads; D16/D32/X8D24/D24S8/D32S8/S8 aspects on RefBackend and RTL via additive TMU IDs 120..127; read-only layout descriptor must match the active subpass view); G6.9g.4 multi-dependency chains (`vkCreateRenderPass`/`2`, `VK_SUBPASS_EXTERNAL` source/destination, `NONE`/`BY_REGION`, validated graphics stage/access masks and self-dependency rules), LOAD/CLEAR/DONT_CARE and STORE/DONT_CARE multi-subpass combinations, preserve lists across subpasses and loud rejection of invalid dependency/attachment forms and aliased framebuffer attachment storage; LOAD/STORE `NONE_EXT` attachment ops with API/extension gating and the bounded direct-write contract (`VK_EXT_load_store_op_none`); G6.9g secondary command buffers with per-subpass inheritance/execution (`VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS` + `vkCmdExecuteCommands`; draw-only, matching/optional null framebuffer, inline/secondary byte-exact); G6.9g.3 dynamic-rendering secondary command buffers (`VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT` + `VkCommandBufferInheritanceRenderingInfo` format/sample inheritance, atomic execute validation, 1× and 2-target MRT/4× MSAA resolve, inline/secondary byte-exact) |
| Graphics pipelines | vertex + fragment SPIR-V → AISA, vertex input (float 1–4 components, per-vertex bindings), viewport/scissor, triangle list, cull front/back/none, depth test/write (all 8 compare ops on the host backend; `LESS`/`LESS_OR_EQUAL`/`ALWAYS`/`NEVER` on the RTL), replace-blend color write mask, push constants, combined image sampler descriptors |
| Graphics draw | `vkCmdBindVertexBuffers`, `vkCmdBindIndexBuffer`, `vkCmdDraw`, `vkCmdDrawIndexed`, `vkCmdDrawIndirect`, `vkCmdDrawIndexedIndirect`, and the bounded `vkCmdDraw*IndirectCount` forms; host path: software rasterizer (near-plane clip, perspective divide, edge functions, perspective-correct varying interpolation, perspective-correct NDC-z depth, fixed-pattern 4× coverage and per-sample depth) + host ROP; fragment `sampler2D` sampling through the `TEX`/`TEX.GRAD` texture unit; RTL path: A20 rasterizer + AISA VS/FS + RTL TMU + RTL ROP via `AURORA_VK_BACKEND=sim` (64×64 triangle/cube/textured-cube subset; RGBA8 UNORM/sRGB TEX/TXL/TLD/TEX.GRAD with packed mips, derivative-based implicit LOD with sampler bias and min/max clamp, nearest/bilinear/trilinear, clamp/repeat; bounded 4×/8× MSAA derivatives and averaged centroid supported; G6.2e up to four RTL-interpolated non-flat smooth/noperspective varying locations) |
| Readback/transfer | `vkCmdCopyImageToBuffer`/`2`, `vkCmdCopyBufferToImage`/`2`, `vkCmdCopyImage`/`2`, `vkCmdBlitImage`/`2`, `vkCmdResolveImage`/`2` (4×/8×→1× colour), or mapped image memory (all memory is host visible/coherent); buffer copy2, 2D/array/3D mip/layer/z-slice copies with padded row/height pitches, block-aligned partial compressed BC1..BC5/ASTC copies plus full-mip compressed copies, bounded nearest/linear RGBA8 blits and the existing full-image colour resolves; 4×/8× images are not directly copyable, and non-null copy pNext chains/format conversion/2D↔3D copy mixing/depth-stencil copies are rejected loudly (see docs/05 §5.8) |
| Demos | `vecadd` (SSBO + push constants), `saxpy` (4-iteration loop), `matmul` (plain 16×16×16 FP32 matrix multiply), `triangle` (256×256 RGBA8, per-vertex colors, PNG output), `cube` (512×512 depth-tested 3D cube, per-face colors, depth buffer + CPU reference verification, PNG/PPM), `textured_cube` (512×512 depth-tested cube with a 64×64 procedural checker sampled through a combined image sampler; CPU reference reproduces the TEX math exactly), `msaa_triangle` (256×256 1× vs 4× resolve comparison, edge pixel counts, PNGs) compiled from GLSL with `glslangValidator`, executed through the loader |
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


Expected: **211 entries**; 129 carry `SKIP_RETURN_CODE 77` (the RTL-simulator,
special-model and CTS rows) and skip when their prerequisites (`aurora_sim`,
special L2 build, `DEQP_VK_BIN`) are absent.  List the configured set and skip
properties with `ctest --test-dir build/vulkan -N` or
`ctest --test-dir build/vulkan --show-only=json-v1`.  The copy-command and
dynamic-rendering secondary rows are:

```
copy_commands2_host            copy_commands2_negative_host
copy_commands2_rtl             dynamic_rendering_secondary_host
dynamic_rendering_secondary_rtl
```

Legacy matrix entries are listed under
[Legacy, out of product scope](#legacy-out-of-product-scope).

- `aisa_encoding` — C++ encoder words cross-checked against
  `sw/aurora_asm/isa.py` (the single source of truth).
- `copy_commands2_host` — links the ICD directly: checks
  `VK_KHR_copy_commands2` advertisement and all 12 core/KHR entry points,
  then exercises every supported copy2/blit2/resolve2 path against CPU
  references: multi-region buffer copy2, padded buffer↔image mip/layer/3D
  subresource copies, image copy2 subregions and BC1 full-mip copy, the
  G6.6r.5 BC1..BC5 (UNORM/sRGB) block-aligned partial-copy matrix (padded
  two-layer uploads/readbacks, partial edge blocks ending at non-multiple-of-4
  mip extents and image-to-image subrects), nearest and Q16.16 linear RGBA8
  blits, 4×/8× resolve2 exact averages, and a `CopyBufferToImage2` →
  storage-image compute dispatch → `CopyImageToBuffer2` round trip.  Prints a
  deterministic 6,464-byte dump (`AURORA_VK_COPY2_OUT`) for the RTL
  differential.
- `render_breadth_host` / `render_breadth_rtl` — partial render areas,
  per-attachment partial/unmatched resolves, colour/depth-stencil load/store
  operations, attachment alias rejection and secondary query/conditional
  inheritance (24 byte-exact RefBackend/RTL dumps).
- `robustness2_host` / `robustness2_rtl` — `robustBufferAccess2` per-component
  vector guards, core `robustImageAccess`/`robustImageAccess2` and
  `nullDescriptor` in compute and fragment paths, plus feature gating.
- `dynamic_state_host` / `dynamic_state_rtl` — bounded core dynamic state
  (viewport/scissor and count forms, line width, cull/front face, depth
  test/write/compare/bounds/bias, stencil test/op/masks/reference, primitive
  topology/restart, vertex binding stride) across inline/secondary paths with
  loud rejection of unsupported/missing/invalid state and host/RTL draws.
- `validation_matrix_host` — pipeline/layout/descriptor/format/feature-query
  loud negative matrix (including transform feedback/unsupported dynamic
  state rejection).
- `texture_bcpartial_host` — bounded BC1..BC5 partial-copy texture-side host
  matrix: padded bufferRowLength/bufferImageHeight across two-layer arrays,
  buffer↔image and image↔image subrects, edge-block padding, UNORM/sRGB exact
  format rules and a loud negative matrix (non-block-aligned offsets/extents,
  misaligned or small pitches, 8/16-byte block-offset misalignment, overlap,
  out-of-range, compressed layer/format mismatches and compressed 3D BC
  volume rejection); writes an optional deterministic dump
  (`AURORA_VK_BCPARTIAL_OUT`).
- `copy_commands2_negative_host` — the loud rejection matrix (malformed
  sType/pNext chains, sType/pNext on every info and region struct, bounds,
  usage, overlap, aspect/plane, mip/layer/3D shape, row/height pitch,
  alignment, BC partial-copy alignment/extent/stride/offset/overlap/format/
  layer/3D-volume cases, format/filter/3D/mirrored blit and non-full/multi-
  region resolve cases); all targets stay byte-identical.
- `copy_commands2_rtl` — runs the positive suite on `ref` and `sim`, requires
  a byte-exact 6,464-byte dump (0 differences, including BC1..BC5 partial
  copies), a real 64-thread `storage_image_rtl` RTL compute dispatch (3,049
  cycles) and two real RTL ROP resolve jobs (4×/8× 8×8, 913/1,937 cycles).
  Skips (77) without a simulator.
- `multi_subpass_host` — G6.9g.2 bounded two-subpass composition (colour
  attachments 0/1/2 + shared D32 depth, subpass 0 MRT {0,2}+depth, subpass 1
  colour 1 + `VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT` sampling of attachment 0 via
  `subpassInput`/`subpassLoad` -> exact per-pixel `TLD`, preserve [2], ordered
  subpass dependencies) plus G6.9g.4 three-subpass/4-colour chain (v2 render
  pass; external source -> 0 -> 1/2 -> external plus 0->2 and a BY_REGION
  self-dependency; LOAD-preserved seeded left half, CLEAR/DONT_CARE loads,
  STORE/DONT_CARE store acceptance, preserve [2]/[0,2] and chained
  `subpassInput` reads). Inline vs per-subpass secondary command buffers
  produce byte-identical 8×128 B colour/resolve-path dumps (2 depth dumps) and
  the validation matrix rejects unsupported subpass/input/preserve/dependency
  flags/stages/accesses/indices/resolve ops/aliasing/pipeline/descriptor forms
  loudly (0.42 s).
- `multi_subpass_rtl` — runs `multi_subpass_host`'s positive scenes on `ref`
  and `sim`: 16 dumps/2,048 B with inline==secondary byte-identical for all 8
  pairs on each backend, 0 RefBackend-vs-RTL byte differences on all 14 colour
  dumps (including the G6.9g.4 chain) and only 256 depth bytes (max 1 24-bit
  step on the 2 original depth dumps), 10 RTL draws at 32 fragments each
  (6 new chain draws, 4 original; 875.11 s; skips 77 without a simulator).
- `dynamic_rendering_secondary_host` — G6.9g.3 dynamic-rendering secondary
  command buffers on the bounded 8×4 target: `vkCmdBeginRendering` with
  `VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT` +
  `VkCommandBufferInheritanceRenderingInfo` (1× two-secondary RGBA8+D32,
  1× 2-target RGBA8/RGB10A2 MRT+D32 with a static left-half scissor, 4× MSAA
  RGBA8+D32+1× resolve) must match inline output byte-for-byte; the negative
  matrix validates inheritance structures/formats/samples/query/conditional/
  flags/viewMask/framebuffer/subpass, pipeline/record-time mismatches,
  execute-time format/depth/sample/count/render-pass/cross-device/active-query
  rejection, inline draws under secondary contents, atomic list rejection and
  execution-time re-record prevalidation.
- `dynamic_rendering_secondary_rtl` — runs that suite on `ref` and `sim`:
  16 dumps with inline==secondary byte-identical on each backend and
  RefBackend-vs-RTL colour/resolve dumps byte-identical with depth within one
  24-bit step; skips 77 without a simulator.
- `spirv_compiler` — compiles the demo shaders plus a shared-memory/barrier
  kernel, executes them on the RefBackend, compares against the CPU; also runs
  a `spirv-opt -O` variant to exercise `OpPhi`.
- `spirv2aisa_rejects_unsupported` — non-zero explicit-LOD (mipmapped)
  sampling, integer division, non-uniform branches and garbage SPIR-V are
  rejected with diagnostics.
- `icd_lifetime` — links the ICD directly, checks all objects are released
  (`aurora_icd_live_objects()` test hook) and that unsupported features return
  the documented errors.
- `loader_enumeration`, `demo_vecadd`, `demo_saxpy`, `demo_matmul` — run through
  the **system Vulkan loader** with `VK_ICD_FILENAMES=build/vulkan/aurora_icd.x86_64.json`.
  `demo_matmul` is ordinary SPIR-V compute: it multiplies two 16×16 FP32
  matrices and checks all 256 outputs.
- `graphics_pipeline` — links the ICD directly: linear RGBA8 image creation /
  binding / view, `vkCmdClearColorImage`, render-pass clear, a full graphics
  pipeline + rasterizer + `vkCmdDraw` + `vkCmdCopyImageToBuffer` readback with
  per-vertex color checks, validated no-op image barriers, loud rejection of
  unsupported graphics features (optimal tiling, 2x/16x samples, extra
  attachments, geometry stage), and no leaked ICD objects.
- `msaa_pipeline` — links the ICD directly and exercises fixed-pattern 4×/8×:
  capability advertisement; a vertical edge at screen x=32.5 that splits the
  edge pixel deterministically at each count (4× samples 0/2, 8× samples
  1/3/4/5 are near); interior (all samples) and exterior (none) coverage; the
  depth-tested 4×/8× depth attachment holding near/far depth per sample; every
  resolved texel equal to `round((sum of N samples)/N)`; byte-identical output
  from a render-pass resolve attachment and `vkCmdResolveImage`; an unchanged
  1× hard-edge path; and loud rejection of 2×/16×, 4×/8× sampled/transfer
  usage, sample-count mismatches and sample shading.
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
- The legacy accelerator demos are described under
  [Legacy, out of product scope](#legacy-out-of-product-scope).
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

The retained accelerator demos are not part of the product demo set; their
commands and measured outputs are recorded under
[Legacy, out of product scope](#legacy-out-of-product-scope).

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
| Capabilities/extensions | `Shader`, `Float16`, `Int16`, `Int8`, the 16/8-bit storage capabilities, `DotProduct*`, `VulkanMemoryModel`, `GroupNonUniform`, `GroupNonUniformVote/Arithmetic/Ballot/Shuffle/ShuffleRelative/Quad`, `GroupNonUniformRotateKHR`, `DenormPreserve`/`RoundingModeRTE`/`SignedZeroInfNanPreserve` (IEEE-default modes); `SPV_KHR_shader_float16_int8`, `SPV_KHR_16bit_storage`, `SPV_KHR_8bit_storage`, `SPV_KHR_storage_buffer_storage_class`, `SPV_KHR_integer_dot_product`, `SPV_KHR_vulkan_memory_model`, `SPV_KHR_subgroup_rotate`, `SPV_KHR_subgroup_uniform_control_flow`, `SPV_KHR_non_semantic_info`, `SPV_KHR_float_controls2`; `NonSemantic.*` and `OpenCL.DebugInfo.100` `OpExtInstImport` sets (ignored); bounded 8/16-bit and rotate subgroup result types | everything else (named in the diagnostic), including `GroupNonUniformClustered`/partitioned subgroup capabilities, `Float64` subgroup results, non-constant/non-power-of-two rotate `ClusterSize`, `DenormFlushToZero`/`RoundingModeRTZ`, non-GLSL semantic extended-instruction sets and semantic use of a dropped non-semantic result |
| Types | `void`, `bool`, 8/16/32-bit int, 16/32-bit float, vectors 2–4, arrays, runtime arrays, structs, pointers, `OpTypeImage`/`Sampler`/`SampledImage` (2D, non-array, non-MS, sampled=1 for `sampler2D`/`texture2D`, sampled=2 for `image2D` with RGBA8/R32/RGBA16/R8/R16/RG16 bounded formats) | matrices, 64-bit int/float, other storage-image formats, cube/3D/array/MS images |
| Storage | StorageBuffer, Uniform (read-only `Block` uniform buffers and std430/std140 offsets including packed 8/16-bit elements), PushConstant (32-bit plus 8/16-bit fields), Workgroup (32-bit), Private/Function locals, compute Input builtins, UniformConstant sampled images/samplers and **storage images** | Output, cross-workgroup, generic pointers; 16-bit workgroup memory, graphics stage records and uniform-block writes |
| Memory | `OpLoad`, `OpStore`, `OpAccessChain`/`OpInBoundsAccessChain`, dynamic array indices, constant struct/vector indices; `LDG`/`STG` with U8/S8/U16/S16 element widths; `OpImageSampleImplicitLod`/`ExplicitLod` (Lod 0)/`OpImageFetch`/`OpImage` → `TEX`/`TLD`; `OpImageRead`/`OpImageWrite`/`OpImageQuerySize` → guarded `LDG`/`STG`/`LDC` (narrow stores via guarded 32-bit `ATOM` AND/OR RMW) | pointer phi/select, local arrays, `OpArrayLength`, `OpCopyMemory`, `OpImageTexelPointer`; Volatile/MakePointerAvailable memory operands; explicit LOD ≠ 0, bias/gradients/offsets |
| Integer | 8/16/32-bit add/sub/mul, shifts, and/or/xor/not, signed/unsigned compares, `OpSNegate`, `OpSConvert`/`OpUConvert`; `OpSDot`/`OpUDot`/`OpSUDot` and `Op*AccSat` for packed 4×8-bit and i8 vectors | div/mod/rem, 64-bit ops, `OpSUDotAccSat` beyond 32-bit accumulation, bitfield ops |
| Float | 32-bit add/sub/mul/div/negate, F2I/I2F, ordered `< <= > >= ==`, unordered `!=`; **FP16** add/sub/mul/div (widened to FP32, rounded back), F16↔F32 `OpFConvert`, FP16 compares | remainder, unordered `< > <= >=`, `OpFOrdNotEqual`, numerics beyond GLSL.std.450 list |
| GLSL.std.450 | `FAbs`, `Sqrt`, `FMax`, `FMin`, `FClamp`, `Floor`, `Ceil`, `Trunc`, `Fract`, `SAbs`, signed/unsigned `Min`/`Max`/`Clamp` | `Fma`, transcendentals, rounding modes, mix/step, pack/unpack |
| Control flow | structured branches/loops/`OpPhi`, uniform `OpSwitch`, constant folding of branch conditions | lane-varying `OpSwitch`, helper functions, multiple entry functions |
| Fragment control | `OpKill`/`discard`, `OpDemoteToHelperInvocation` (approximated as kill); `FragCoord`, `FrontFacing`; `dFdx`/`dFdy`/`fwidth` on the first two non-flat inputs (blocks 0/1) at 1× and 4×/8× MSAA (unqualified plane at the pixel-centre/selected-sample anchor; centroid-qualified allowed); up to four non-flat smooth/noperspective locations interpolate in the RTL rasterizer | derivatives of computed expressions, flat inputs, third/fourth non-flat locations (rejected at draw validation), point/line derivatives, early-Z discard interaction |
| Builtins | `GlobalInvocationId`, `LocalInvocationId`, `WorkgroupId`, `NumWorkGroups`, `WorkgroupSize`, `LocalInvocationIndex`, `SubgroupSize`/`SubgroupMaxSize` (32), `NumSubgroups`, `SubgroupId`, `SubgroupLocalInvocationId`, `SubgroupEq/Ge/Gt/Le/LtMask` | subgroup builtins/operations in graphics stages; clustered/partitioned subgroup reductions and non-constant/invalid rotate `ClusterSize`; remaining builtins |
| Composite | construct/extract/shuffle/copy-object (32-bit lanes) | insert, dynamic vector indexing, matrices |
| Barriers | `OpControlBarrier` / `OpMemoryBarrier` scope/order validated and lowered to `MEMBAR.{CTA,GPU,SYS}.{ACQ,REL,ACQ_REL,RELAXED}` plus `BAR.SYNC` for control barriers; QueueFamily/Volatile/MakeAvailable/MakeVisible and illegal order bits reject loudly | non-constant barrier scopes/semantics, full weak/TSO model |

**Uniform control flow is an AISA v1 hard requirement.**  The compiler emits
real branches and warns when a branch condition is derived from per-thread
values (`GlobalInvocationId`, `LocalInvocationId`); the backend raises
`DIVERGENT_BRANCH` if a warp actually diverges.  The demo guard is uniform at
run time (n = 1024 = 16×64).  `--reject-divergent-branches` turns the warning
into an error.  If-conversion of single-block `if` bodies is a TODO.

Other compiler limits: one entry point per module (the module's `OpEntryPoint`
is used, `pName` is recorded but not matched); specialization constants use
their declared defaults (no specialization-info override map) and scalar
32/64-bit integer/boolean `OpSpecConstantOp` folding is supported; float/
vector/composite `OpSpecConstantOp` remains rejected;
live SSA registers must fit in R1–R23 (the legacy matrix path has a narrower
window; see [Legacy](#legacy-out-of-product-scope)); clear diagnostic
otherwise; dynamic push-constant indexing is rejected.  FP16
values live in the low 16 bits of a
32-bit AISA register; int8/int16 values are kept sign- or zero-extended in a
32-bit register and truncated/sign-extended after each arithmetic result, so
the observable semantics match the declared SPIR-V integer width.  INT8 dot
products are emulated with shifts/`IMAD` (see the extension matrix); there is
no separate matrix ISA for `OpSDot`.

### Extension and feature matrix

The ICD advertises only extensions whose behaviour it executes.  Feature
queries (`vkGetPhysicalDeviceFeatures2`, `vkGetPhysicalDeviceProperties2`) fill
the matching structures; `vkCreateDevice` accepts exactly this extension list
and rejects a request for unsupported features.  Nothing here is a conformance
claim.

| Extension | Advertised | Implemented behaviour | Honest limits |
|---|---|---|---|
| core `VkPhysicalDeviceFeatures::shaderInt16` | yes | bounded 16-bit signed/unsigned integer arithmetic, shifts, compares and conversions (widened to 32-bit AISA with per-op truncate/sign- or zero-extension), explicit 16/8-bit storage loads/stores and 8/16-bit storage push constants, RefBackend and RTL | 16-bit workgroup memory and 16-bit graphics stage I/O are rejected loudly; subgroup 8/16-bit result types are advertised separately via `VK_KHR_shader_subgroup_extended_types` |
| core `VkPhysicalDeviceFeatures::shaderOutputLayer` | yes | vertex-stage SPIR-V `BuiltIn Layer` output (32-bit signed scalar, written, standalone, `ShaderLayer`/`ShaderViewportIndexLayerEXT`) selects the relative layer in layered render-pass and inline dynamic-rendering framebuffers on RefBackend and RTL SimBackend; fragment `BuiltIn Layer` reads the per-primitive selected layer; out-of-range layers deterministically discard primitives; preserves existing vertex record layouts (optional 16-byte Layer slot after Position/PointSize/ViewportIndex) | geometry/tessellation/mesh Layer forms, declaration-only/unwritten outputs, Layer output with multiview viewMask/subpass masks, and RTL `EarlyFragmentTests`+shader Layer+D32 scratch depth combinations reject loudly; layered dynamic and render-pass secondary command buffers are supported (primary layerCount governs routing/discard/gl_Layer/per-layer RTL ROP jobs; secondary multiview and mismatched inherited framebuffer layer counts reject); no full CTS claim |
| `VK_EXT_shader_viewport_index_layer` | yes | enabling the extension sets both `shaderOutputViewportIndex` and `shaderOutputLayer`; vertex `BuiltIn ViewportIndex`/`Layer` select viewport/scissor slot and relative framebuffer layer per primitive, reflected in pipeline metadata and both backends | same bounded restrictions as `shaderOutputViewportIndex`/`shaderOutputLayer`; no geometry/tessellation shader stages; no full CTS claim |
| core `VkPhysicalDeviceFeatures::imageCubeArray` | yes | bounded cube-array sampled views (`VK_IMAGE_VIEW_TYPE_CUBE_ARRAY`) and cube-array shader pipelines for the existing cube/cube-array formats; captured through legacy `pEnabledFeatures` and `VkPhysicalDeviceFeatures2`, compiler metadata `uses_image_cube_array`, feature-off views/pipelines reject loudly; RefBackend and RTL TMU | cube/cube-array attachments/storage/MSAA, partial-mip sampled views, and unsupported cube-array sampling forms outside the bounded slice reject loudly; no full CTS claim |
| core `VkPhysicalDeviceFeatures::shaderImageGatherExtended` | yes | bounded `OpImageGather`/`OpImageDrefGather` for 2D/2D-array/Cube/CubeArray sampled images: float colour, integer and R8/R16/D16/D32 shadow DrefGather lowered to four existing TLD fetches (format queried via additive LDC-only `@aurora.texture_format`, UNORM reference quantised in the stored integer domain, D32 ordered IEEE compare, format-specific border depth, scalar result swizzle after raw-depth taps); 2D/2D-array use compiler-side linear-footprint math, wrap modes, border synthesis, view swizzle, constant component 0..3 and `ConstOffset`/`Offset`/`ConstOffsets` (`[-32,31]` constant validation); Cube/CubeArray use the cube TLD encoding (direction x/y/z, tap selector 0..3 in `ra+2`, signed cube index in `ra+7`, descriptor in `ra+3`) with TMU face mapping/seamless taps and no offsets; RefBackend and RTL TMU (raw-depth R8/R16/D16/D32 cube/2D/array TLD B1 path, swizzle bypass evaluated by compiler); pipeline creation gates capability 25 / Offset / ConstOffsets on the enabled feature | 1D/3D/Rect/MS gather, Cube/CubeArray offsets, dynamic sampled-image arrays, sparse and AMD gather-bias/LOD extensions reject loudly/are not advertised; non-legacy single-mip integer multi-mip use rejects loudly; synthesized border taps ignore mutable-format BGRA/RGBA alias R/B swap |
| core `VkPhysicalDeviceFeatures::shaderResourceMinLod` | yes | `MinLod` (0x80) constant/dynamic float operand on sampling forms, folded into the existing per-selected-mip `TXL`/compare `TEX.GRAD`/`TEX.CUBE` shader arithmetic (no new ISA/TMU/ABI/RTL); also `ConstOffset`/`Offset`, `OpImageSampleProj*` with RTL-compatible software reciprocal, nonzero/dynamic Dref explicit Lod via native compare `TXL` for non-cube 1D/2D/2D-array/3D forms without Offset/MinLod (explicit Lod in `ra+2`, reference in `ra+3`), while Offset/MinLod and Cube/CubeArray keep compare `TEX.GRAD`/`TEX.CUBE` synthesized footprints, and shader-clamped normalized array/cube-array layers; pipeline creation gates `MinLod` on the enabled feature | texel-buffer/multisampled `OpImageFetch` Lod, integer multi-mip fetch Lod, ConstOffsets/Sample operands, cube offsets and arrayed/cube projection reject loudly; bounded non-integer `OpImageFetch` constant/dynamic Lod is supported on 1D/1D-array/2D/2D-array/3D via TLD mip selection (`imm18=0x20|GPR`, signed per-lane i32 Lod, out-of-range code-3 fault); single-mip integer MinLod clamps to level 0; full CTS not claimed |
| core `VkPhysicalDeviceFeatures::shaderInt64` | yes | scalar 64-bit integer SPIR-V (`int64_t`/`uint64_t`): add/sub/mul/div/rem, bitwise/shifts, compares/select, negate/not, extend/trunc, bitfield insert/extract, bitreverse/bitcount, carry/borrow, extended multiply, rotates, GLSL min/max/clamp/abs/sign and find-bit builtins, exact i64↔f32 conversions, 64-bit push constants, scalar/`u64vec2` storage and shared layout, atomics, compute + vertex/fragment staging | 64-bit graphics stage inputs/outputs and `Float64` conversions are rejected loudly; 16-byte atomics, 128-bit/saturating results, shared/constant 128-bit vector memory, vector `OpPhi` and scoped class-7 forms remain outside the contract (bounded global 128-bit vector memory landed separately in G2.10). `VK_KHR_shader_atomic_int64` (promoted to Vulkan 1.2) is advertised with `shaderBufferInt64Atomics`/`shaderSharedInt64Atomics`; 64-bit atomics execute through the existing `ATOM`/`RED`/`ATOMS` lowering and pipelines are gated on the enabled feature; 64-bit image atomics and 16-byte atomics stay rejected |
| `VK_KHR_shader_float16_int8` | yes (`shaderFloat16`, `shaderInt8`) | FP16 add/sub/mul/div, negate, compares, F16↔F32 conversion; INT8 storage, arithmetic and conversions; compiler records `uses_int8_capability` from the SPIR-V `Int8` capability and compute/graphics pipeline creation gates it on the device `shaderInt8` feature captured from both `VkPhysicalDeviceShaderFloat16Int8Features` and `VkPhysicalDeviceVulkan12Features` | FP16 arithmetic is emulated by widening to FP32 and rounding back (F2F.F16/F2F.F32); INT8 arithmetic runs on 32-bit ALU with truncation; 8-bit integer (and floating-point) elements in SPIR-V Input/Output storage classes are unconditionally forbidden by Vulkan VUID-RuntimeSpirv-None-10980 and rejected loudly with that diagnostic even when Int8/shaderInt8 and 8-bit storage are enabled (no 8-bit vertex/fragment stage interface is accepted); `shaderInt16` is advertised separately with bounded 16-bit arithmetic |
| separate `SAMPLED_IMAGE` + `SAMPLER` descriptors | yes (core Vulkan 1.0 descriptor types) | compiler accepts non-arrayed `OpTypeSampler` `UniformConstant` bindings and lowers `OpSampledImage` to a compiler-allocated merged 48-byte TEX descriptor slot; distinct `(image,sampler)` pairs get distinct TEX table slots (multiple samplers per image within 32 slots); ICD merges image geometry with sampler state at dispatch, including immutable samplers, push descriptors, update templates and descriptor copies; RefBackend and RTL SimBackend sample identically | separate-sampler descriptor arrays, descriptor-array pairings, TEX-slot exhaustion and YCbCr separate-sampler combinations reject loudly; no RTL/ISA/descriptor layout change; no full CTS claim |
| `VK_EXT_ycbcr_2plane_444_formats` | yes (spec 1; depends on `VK_KHR_sampler_ycbcr_conversion` or Vulkan 1.1; `VkPhysicalDeviceYcbcr2Plane444FormatsFeaturesEXT::ycbcr2plane444Formats = TRUE`) | the four 2-plane 4:4:4 YCbCr formats (8-bit `G8_B8R8`, 10X6/12X4 3PACK16 and `G16_B16R16`) across format/query/layout/memory/plane views/copies/conversion/descriptor binding, RefBackend sampling and RTL TMU; API 1.0–1.2 require enabled extension+feature with dependency validation, API 1.3 exposes the optional core formats (VUID 12279 gating) | disjoint images, explicit chroma reconstruction, arrays/mips/cube/volume/attachments and companion single-plane sampling on RTL reject loudly; no full CTS claim |
| Bounded cube/cube-array integer `OpImageFetch` | project extension (not a Vulkan/SPIR-V standard form) | bounded integer `ivec3(layer,u,v)` flattened face/layer fetch with explicit constant/dynamic i32 Lod on Cube/CubeArray sampled images; lowered through class-5 TLD selector 4 (signed u/v in `ra+0/1`, layer in `ra+6`, descriptor in `ra+3`, optional Lod via `imm18=0x20|GPR`), executed by RefBackend, emulator and RTL TMU for float mips, cube arrays, integer raw words, BC1 and D32 raw depth | cube offsets, Sample operands, malformed coordinates and selector/coordinate/layer/Lod bounds reject or fault loudly (code 1 selector/offset/rejects, code 3 bounds); standard cube direction fetch remains rejected; no full CTS claim |
| SFLOAT/RGBA32F blend + wide secondary MRT | bounded 1× (no new port/MMIO) | binary32 blend factors 0..14 with ADD/SUBTRACT/REVERSE_SUBTRACT/MIN/MAX on RGBA32F and SFLOAT colour targets (R16F/R16G16F/RGBA16F/R32F/R32G32F), exact 0/1/UNORM-constant handling and RNE binary16 encode; two-line 128-byte 1× fragment record with per-target 16-byte source slots for 1× mixed-width secondary 8/16-byte MRT targets | MSAA float blend, dual-source SRC1 float factors, MSAA secondary wide MRT targets, batched multi-target wide clears, RGBA32F logicOp and wide/atomic/early-Z combinations fault 3/reject loudly; standalone ROP bench 214/214 pass; no full CTS claim |
| RTL generic-format texture parity | bounded additive internal IDs 128..166 (167..174 are packed YCbCr) | packed/UNORM/SNORM/UINT/SINT/SFLOAT/packed-UFLOAT generic decode on RefBackend, emulator and RTL TMU for bounded nearest single-mip 2D/2D-array/cube/cube-array TEX/TLD sampling/fetch (exact layer-major indexing, layer-stride mode and generic cube edge taps) plus 4x/8x `sampler2DMS` sample-index fetch beyond legacy RGBA8 and raw block-texel views (`R16G16B16A16*`, `R32G32*`, `R32G32B32A32*` 8/16-byte texel views over compressed images); IDs 154..163 add R8_SNORM, R8G8_UNORM/SNORM, R8G8B8A8_SNORM/A8B8G8R8_SNORM, non-compare R16_UNORM, R16_SNORM, R16G16_UNORM/SNORM and R16G16B16A16_UNORM/SNORM; IDs 164/165 add exact packed B10G11R11_UFLOAT_PACK32/E5B9G9R9_UFLOAT_PACK32 decode (zero/subnormal/inf/NaN/alpha=1); ID 166 adds packed R10X6G10X6B10X6A10X6_UNORM_4PACK16 for VK_EXT_rgba10x6_formats; legacy IDs 0..127, 4444 magic and compare-enabled R16_UNORM shadow ID 13 unchanged | generic RTL forms outside nearest single-mip 2D/2D-array/cube/cube-array/MSAA/block-texel reject loudly (linear/aniso/trilinear, multi-mip, volume, compare/min-max reduction); host RefBackend keeps its wider generic 2D linear/packed-mip path while array/cube use the bounded nearest single-mip contract; IDs above 174 and unmapped formats stay RefBackend-only; no full CTS claim |
| `VK_EXT_rgba10x6_formats` | yes (spec 1; `formatRgba10x6WithoutYCbCrSampler=TRUE`; depends on `VK_KHR_sampler_ycbcr_conversion` or Vulkan 1.1) | `VK_FORMAT_R10X6G10X6B10X6A10X6_UNORM_4PACK16` bounded 2D/2D-array/cube single-mip sampled/transfer/blit-source format (8-byte packed four-10-bit UNORM at offsets 6/22/38/54, exact decode/encode and linear pitch/memory requirements); feature/extension query and direct/nested device gating; sampled use without YCbCr conversion requires the feature and executes nearest/linear on RefBackend and additive generic TMU ID 166 (nearest 2D/2D-array/cube/cube-array TEX/TLD and 2D 4x/8x sampler2DMS) on RTL | attachment/storage/vertex/texel-buffer/blit-destination roles, mips/volume shapes, malformed copies, disabled-feature sampling and RTL generic linear/aniso/trilinear/multi-mip forms reject loudly; 2D-array/cube single-sampled only; no full CTS claim |
| `VK_EXT_4444_formats` | yes (spec 1; `formatA4R4G4B4`, `formatA4B4G4R4`; depends on `VK_KHR_get_physical_device_properties2` or Vulkan 1.1) | `VK_FORMAT_A4R4G4B4_UNORM_PACK16` and `VK_FORMAT_A4B4G4R4_UNORM_PACK16` in the shared format table with packed nibble offsets and UNORM decode/encode; per-format feature gating at device and image/view creation; sampled nearest/linear, transfer source/destination and blit-source roles execute on RefBackend and RTL TMU bounded generic-magic decode | attachment/storage/vertex roles, disabled feature/extension use, unknown magic formats and sRGB/compare descriptor flags reject loudly; no full CTS claim |
| `VK_KHR_sampler_ycbcr_conversion` | yes (Vulkan 1.1 core `samplerYcbcrConversion`) | core 1.1 8-bit 2/3-plane 420/422/444 plus 15 core 1.1 10/12/16-bit planar formats (2-plane 420/422, 3-plane 420/422/444; 10X6/12X4 residual masking), all eight single-plane packed 4:2:2 formats (8/10/12/16-bit G/B variants; additive internal TMU IDs 167..174; 2x1 block layout, 4/8-byte blocks, COLOR-aspect block copies/views), conversion objects, plane views/copies, full/narrow RGB/BT.601/709/2020 fixed-point sampling with nearest/linear chroma and cosited/midpoint alignment, companion single-plane plane formats (`R10X6*`, `R12X4*`, `R16G16_UNORM`); Q16.16 fractional high-bit filtering preserves the pinned 8-bit round-to-integer path; high-bit, 2-plane 444 and packed 4:2:2 sampling run on RefBackend and RTL TMU; optional 2-plane 444 formats via `VK_EXT_ycbcr_2plane_444_formats` | disjoint multi-planar images, `YCBCR_IDENTITY`/explicit-forced chroma reconstruction, arrays/mips/cube/volumes/storage/attachment roles, blits/clears, TLD/TEX.CUBE and packed-4:2:2 unsupported shapes/usage reject loudly (packed formats are 2D single-mip/single-layer 1x sampled/transfer with CLAMP_TO_EDGE-only samplers); companion single-plane high-bit plane-view sampling is RefBackend-only and transfer-only/loudly rejected on the RTL backend; no full CTS claim |
| `VK_KHR_16bit_storage` | yes (`storageBuffer16BitAccess`, `uniformAndStorageBuffer16BitAccess`, `storagePushConstant16`) | packed `f16`/`i16`/`u16` scalars and vectors in storage/uniform buffers (std430 `ArrayStride` honoured) and 16-bit compute push constants (half bit-pattern exact) | `storageInputOutput16` is false; no 16-bit workgroup memory or graphics stage I/O |
| `VK_KHR_8bit_storage` | yes (`storageBuffer8BitAccess`, `uniformAndStorageBuffer8BitAccess`, `storagePushConstant8`) | packed `i8`/`u8` scalars and vectors in storage/uniform buffers and 8-bit compute push constants | no 8-bit workgroup memory or graphics stage I/O |
| `VK_KHR_shader_subgroup_extended_types` | yes (bounded 8/16-bit result types; flat and Vulkan 1.2 `shaderSubgroupExtendedTypes`) | wave32 compute subgroup reductions/scans/broadcasts/shuffles/quad forms over signed/unsigned 8/16-bit values | clustered/partitioned reductions, `Float64` subgroup forms and non-compute subgroup use reject loudly; fixed-32 subgroup size control is advertised separately (`VK_EXT_subgroup_size_control`) |
| `VK_KHR_shader_subgroup_uniform_control_flow` | yes (spec 1; `shaderSubgroupUniformControlFlow=TRUE`; depends on Vulkan 1.1) | direct/nested device gating with extension/boolean validation; SPIR-V front end accepts `SPV_KHR_subgroup_uniform_control_flow` and `SubgroupUniformControlFlowKHR` (4421) on compute entry points with SPIR-V 1.3+, Shader capability, extension-declaration and operand/duplicate/non-entry/`OpExecutionModeId` validation; records `CompileResult::uses_subgroup_uniform_control_flow` and gates compute pipeline creation on the enabled feature (`VK_ERROR_FEATURE_NOT_PRESENT` when disabled); AISA words remain byte-identical to the same shader without the mode and no runtime reconvergence enforcement or new ISA/MMIO/ABI is added | compute stage only (subgroupSupportedStages=COMPUTE_BIT; vertex/fragment reject per VUID 06379); SPIR-V below 1.3 rejected; extension declaration alone in older modules accepted without setting feature metadata; bounded support relies on existing wave32 structured-control-flow lowering; no full CTS claim |
| `VK_KHR_shader_subgroup_rotate` | yes (spec version 2; `shaderSubgroupRotate` and `shaderSubgroupRotateClustered`) | wave32 compute `OpGroupNonUniformRotateKHR` / GLSL `subgroupRotate` / `subgroupClusteredRotate` over scalar/vector signed/unsigned 8/16/32/64-bit integers, 16/32-bit floats and bool, lowered to the existing `SHFL.IDX` register form on RefBackend and RTL; unclustered rotation and compile-time-constant non-zero power-of-two `ClusterSize` (values above wave32 are SPIR-V undefined behavior but compile over the full subgroup); `VK_SUBGROUP_FEATURE_ROTATE_BIT_KHR` and `VK_SUBGROUP_FEATURE_ROTATE_CLUSTERED_BIT_KHR` reported with subgroup size 32 / compute stage only; pipeline creation gates on the enabled rotate/rotate-clustered features | non-constant or non-power-of-two `ClusterSize`, `Float64` rotate results, non-compute stages and non-Subgroup scopes reject loudly; `OpGroupNonUniformClustered` reductions and partitioned subgroup ops remain unsupported; variable subgroup size is not advertised |
| `VK_KHR_storage_buffer_storage_class` | yes | the StorageBuffer storage class is what the compiler already uses; extension is a compatibility alias | none |
| `VK_KHR_shader_float_controls` | yes | properties report the host/RTL IEEE-754 defaults: RTE rounding, denormals preserved, signed zero/Inf/NaN preserved, independence `NONE`; `DenormPreserve` and `RoundingModeRTE` SPIR-V execution modes for 16/32-bit floats are accepted because they match that default and need no lowering | no mode switching: `DenormFlushToZero` and `RoundingModeRTZ` capabilities/modes are rejected loudly; `Float64` is unsupported |
| `VK_KHR_shader_float_controls2` | yes (spec 1; `shaderFloatControls2=TRUE`; depends on Vulkan 1.1 and `VK_KHR_shader_float_controls`; hidden below Vulkan 1.1) | standalone `shaderFloatControls2` feature query and direct/nested device gating with extension/dependency/boolean validation and extension-only devices; SPIR-V front end accepts `SPV_KHR_float_controls2`, capability `FloatControls2` (6029), `OpExecutionModeId FPFastMathDefault` (6028) and `FPFastMathMode` decoration (40) on SPIR-V 1.2+ with scalar 16/32-bit float target and constant 32-bit integer mode rules, exact bitmask/`AllowTransform` coupling, duplicate rejection and `NoContraction`/`SignedZeroInfNanPreserve`/`Fast` interaction validation, pipeline extension/feature gating, and AISA byte-identical strict IEEE lowering | fast-math bits are validated permissions only and do not enable algebraic contraction/reassociation/reciprocal transforms; Vulkan 1.4 core promotion not claimed; no RTL/ISA/TMU/MMIO/ABI change; no full CTS claim |
| `VK_KHR_shader_non_semantic_info` | yes (Vulkan 1.3 core and extension alias) | accepts `SPV_KHR_non_semantic_info`; `OpExtInstImport`/`OpExtInst` from `NonSemantic.*` (for example `NonSemantic.Shader.DebugInfo.100`) and `OpenCL.DebugInfo.100` sets are ignored at global and function scope, with results discarded and no emitted code | metadata only: no debug-info fidelity, `DebugPrintf` output or side effects are claimed; using a discarded non-semantic result in a semantic instruction rejects loudly; unknown semantic extended-instruction sets stay rejected |
| `VK_KHR_shader_integer_dot_product` | yes (`shaderIntegerDotProduct`) | `OpSDot`/`OpUDot`/`OpSUDot` and the AccSat variants for packed `PackedVectorFormat4x8Bit` operands and 2–4-component i8 vectors, with saturating accumulator clamping | all `*_accelerated` property flags are false; dot is emulated with shifts and `IMAD`, not a matrix unit |
| `VK_KHR_timeline_semaphore` | yes (`timelineSemaphore`; feature must be enabled at `vkCreateDevice`) | timeline semaphore type/initial value, host signal and counter query, queue wait/signal values from `VkTimelineSemaphoreSubmitInfo`/`VkSemaphoreSubmitInfo`, `vkWaitSemaphores` with timeout and ANY/ALL, strict monotonicity, no signal on a failed submission, binary/timeline mixing where Vulkan allows it | queue-side waits block the submitting thread (10 s cap, then `VK_ERROR_DEVICE_LOST`); binary semaphore waits are treated as already satisfied because submission is synchronous; on `AURORA_VK_BACKEND=sim` a timeline signal runs a CP `FENCE` and waits for `CP_FENCE_ACK >= value` before publishing |
| `VK_KHR_synchronization2` | yes (`synchronization2`) | `vkQueueSubmit2`, `vkCmdPipelineBarrier2` (memory/buffer/image barriers, image layout tracking) | stage/access masks are accepted but ignored because execution is synchronous; `vkCmdWriteTimestamp2`/`vkCmdWaitEvents2` and queue-family ownership transfers are not implemented |
| `VK_KHR_copy_commands2` | yes (no feature struct; promoted to Vulkan 1.3 core) | Vulkan 1.3 core + KHR aliases for `vkCmdCopyBuffer2`, `vkCmdCopyImage2`, `vkCmdCopyBufferToImage2`, `vkCmdCopyImageToBuffer2`, `vkCmdBlitImage2`, `vkCmdResolveImage2` (plus core `vkCmdCopyImage`/`vkCmdBlitImage`): multi-region buffer copy, 2D/array/3D mip/layer/z-slice buffer↔image and image↔image copies with padded row/height pitches, block-aligned partial compressed BC1..BC5/ASTC copies and full-mip compressed copies, nearest RGBA8 UNORM/SRGB/UINT/SINT blits, linear RGBA8_UNORM Q16.16 bilinear blit, full-image 4×/8×→1× colour resolve (real RTL ROP resolve on `AURORA_VK_BACKEND=sim`), full offset/stride/aspect/usage/sample/overlap/sType validation | non-null pNext chains (copy transforms/extensions), format conversion, 2D↔3D copy mixing, depth/stencil copies or resolves, multisampled copies, non-block-aligned/misaligned/out-of-range/overlapping compressed copies, compressed 3D BC volumes, and blits outside 2D 4-byte RGBA8 are rejected loudly at record time. Copy/blit moves execute in the ICD UMA memory glue on both backends; `copy_commands2_rtl` proves interop with a real RTL storage-image dispatch and two RTL ROP resolve jobs |
| `VK_EXT_vertex_attribute_divisor` | yes (`vertexAttributeInstanceRateDivisor`; `maxVertexAttribDivisor = 65535`) | `VkPipelineVertexInputDivisorStateCreateInfoEXT`/KHR per binding, divisor 1..65535, `floor((firstInstance + i) / divisor) * stride` fetch, `gl_InstanceIndex` in the vertex stage, instanceCount/firstInstance on direct and indirect draws | divisor 0 on an INSTANCE-rate binding, vertex-rate bindings with a divisor, divisor > 65535, 64 instances per draw, and 1,048,576 staged instance-vertex records; `vertexAttributeInstanceRateZeroDivisor` is false. Executes on RefBackend and RTL |
| `VK_KHR_shader_atomic_int64` | yes (Vulkan 1.2 core too; `shaderBufferInt64Atomics`, `shaderSharedInt64Atomics`) | 64-bit buffer/shared integer atomics via the existing AISA `ATOM`/`ATOMS` lowering; pipeline creation gates on the matching enabled feature and SPIR-V `Int64Atomics` metadata | 64-bit image atomics and 16-byte atomics are rejected; Vulkan memory model is not advertised |
| `VK_EXT_shader_atomic_float` | yes (`shaderBufferFloat32Atomics`, `shaderBufferFloat32AtomicAdd`, `shaderSharedFloat32Atomics`, `shaderSharedFloat32AtomicAdd`, `shaderImageFloat32Atomics`, `shaderImageFloat32AtomicAdd`) | bounded scalar float32 `OpAtomicExchange`/`OpAtomicLoad`/`OpAtomicStore` and `OpAtomicFAddEXT` on storage buffers, Workgroup memory and R32_SFLOAT storage images/texel buffers; add uses a bitwise-compare CAS loop over the existing 32-bit integer `ATOM`/`ATOMS` with FPU `FADD`; exchange uses `ATOM.EXCH`; load/store use existing guarded 32-bit paths; pipeline creation gates each storage class on the enabled feature and compiler metadata; RefBackend and RTL execute identical AISA | float16/float64/sparse/vector atomics and float atomics on other storage-image formats or uniform blocks remain unadvertised/rejected loudly; `OpAtomicFExchangeEXT` does not exist in the pinned SPIR-V headers (float exchange is `OpAtomicExchange`); there is no conformance claim |
| `VK_EXT_shader_atomic_float2` | yes (`shaderBufferFloat32AtomicMinMax`, `shaderSharedFloat32AtomicMinMax`, `shaderImageFloat32AtomicMinMax`; depends on `VK_EXT_shader_atomic_float`) | scalar float32 `OpAtomicFMinEXT`/`OpAtomicFMaxEXT` on storage buffers, Workgroup memory and R32_SFLOAT storage images/texel buffers lowered through the bounded CAS loop with FPU `FMIN`/`FMAX`; IEEE minimum/maximum NaN and signed-zero behavior preserved; gates on the enabled min/max feature per storage class on both backends | float16/float64/sparse min/max and vector float atomics are rejected loudly; extension dependency on `VK_EXT_shader_atomic_float` is validated at device creation |
| `VK_KHR_spirv_1_4` | yes (Vulkan 1.2 core too) | accepts SPIR-V 1.4 on Vulkan 1.1 when the extension is enabled; 1.5 at 1.2 and 1.6 at 1.3, with pipeline version validation | SPIR-V 1.6 on a 1.2 device and 1.4/1.5 on a 1.1 device without the extension reject at module creation |
| `VK_KHR_driver_properties` | yes (Vulkan 1.2 core too) | fills `VkPhysicalDeviceDriverProperties`/Vulkan12 driver fields consistently; `conformanceVersion` is zero because no conformance claim is made | `dEQP-VK.api.driver_properties.conformance_version` is intentionally not claimed until a pinned full CTS result exists |
| `VK_EXT_descriptor_indexing` | yes, storage-buffer + fixed/runtime sampled/storage-image slice (`runtimeDescriptorArray`, `descriptorBindingPartiallyBound`, `descriptorBindingVariableDescriptorCount`, `descriptorBindingStorageBufferUpdateAfterBind`, `descriptorBindingSampledImageUpdateAfterBind`, `descriptorBindingStorageImageUpdateAfterBind`, `shaderStorageBufferArrayNonUniformIndexing`, `shaderStorageImageArrayNonUniformIndexing`; core `shaderSampledImageArrayDynamicIndexing`/`shaderStorageImageArrayDynamicIndexing`) | fixed/runtime 1..32 storage/uniform-buffer and 2..32 sampled/storage image descriptor arrays in consecutive constant-bank slots (runtime `OpTypeRuntimeArray` length comes from the pipeline-layout `descriptorCount`, 1..32 buffers / 2..32 images); dynamic buffer/storage-image indices lower to bounded `LDC`+`SETP`+predicated `MOV`; sampled-image arrays use a warp-uniform dynamic TEX descriptor offset with a trailing null slot; variable count allocated 1..layoutCount and unwritten slots stay zero/null; `dstArrayElement` updates and update-after-bind observed at submit; fixed-count `STORAGE_BUFFER_DYNAMIC`/`UNIFORM_BUFFER_DYNAMIC` scalar or array bindings consume aligned `pDynamicOffsets` and apply them to base+range with submit-time bounds validation | separate-sampler arrays, 1-element image arrays, image/texel-buffer update-unused-while-pending, non-uniform sampled-image arrays, variable-count dynamic buffers, missing layout runtime bound, wrong/misaligned/out-of-range dynamic offsets; all rejected loudly; compute uniform block shaders are supported read-only (Batch-15 R1) |
| `VK_EXT_mutable_descriptor_type` | yes (spec 1; `mutableDescriptorType=TRUE`; depends on `VK_KHR_maintenance3` or Vulkan 1.1) | direct/nested device gating with extension/boolean validation; `VkMutableDescriptorTypeCreateInfoEXT` on descriptor-set layouts and pools validates explicit/unique/allowed concrete type lists (layout mutable bindings require a non-empty explicit list; non-mutable bindings require empty/absent lists; pool mutable sizes accept explicit or no-list universal entries with subset matching, disjoint/equal overlap validation and mixed/partial-overlap rejection), rejects nested `MUTABLE_EXT`, dynamic buffers, inline uniform blocks, unsupported enums, bad pointers/counts, duplicate structs and unknown pNext; active descriptor type tracked across `vkUpdateDescriptorSets` concrete writes (including type changes, null descriptors and typed/untyped writes), copies between mutable/typed with VUID 04612/04613/04614 validation and per-element type propagation, descriptor arrays/variable counts, pool charge/return on free/reset and consecutive binding update spans; runtime consuming-type validation for compute and graphics on RefBackend and RTL SimBackend; per-spec mutable-layout update templates (VUID 04615) and push-descriptor mutable layouts (VUID 04591) reject loudly; no RTL/ISA/TMU/MMIO/ABI change | `VK_DESCRIPTOR_POOL_CREATE_HOST_ONLY_BIT_EXT` and descriptor-buffer mutable paths unsupported; concrete types outside Aurora's bounded descriptor set reject in mutable lists; per-type descriptor byte-size modeling not implemented (host-side typed entries/constant-bank slots; pool accounting by descriptor count/type-list compatibility); speculative/unsupported host-only/descriptor-buffer forms rejected; no full CTS claim |
| core `robustBufferAccess` + `VK_EXT_robustness2` + core `robustImageAccess` | yes (`robustBufferAccess`; `VK_EXT_robustness2` spec 1 with `nullDescriptor=TRUE`, `robustBufferAccess2=TRUE`, `robustImageAccess2=TRUE`; Vulkan 1.3 `robustImageAccess=TRUE`) | core buffer guards check `offset <= range && range-offset >= size` all-or-nothing; `robustBufferAccess2` guards 32-bit vector components independently (partial vec4 load/stores zero/discard only OOB components; scalar 64-bit/atomic widths stay natural-width); storage-image OOB guards clamp/predicate reads zero and discard stores/atomics in compute and fragment stages; null buffer/storage-image/sampled-image descriptors read zero/discard, storage `imageSize=(0,0)`, sampled uses a valid 1x1 zero device page descriptor matching sampled type and array/cube/volume shape | unsupported image formats/multisample and misaligned 128-bit references remain rejected loudly; null sampled volume/layer out-of-range coordinates retain the deterministic code-3 fault; nullDescriptor/robustness2 request without the extension rejected loudly |
| Graphics dynamic state (core + EXT dynamic states) | yes (`VK_DYNAMIC_STATE_VIEWPORT`, `SCISSOR`, `VIEWPORT_WITH_COUNT`, `SCISSOR_WITH_COUNT`, `LINE_WIDTH`, `CULL_MODE`, `FRONT_FACE`, `DEPTH_TEST_ENABLE`, `DEPTH_WRITE_ENABLE`, `DEPTH_COMPARE_OP`, `DEPTH_BOUNDS_TEST_ENABLE`, `DEPTH_BOUNDS`, `DEPTH_BIAS_ENABLE`, `DEPTH_BIAS`, `STENCIL_TEST_ENABLE`, `STENCIL_OP`, `STENCIL_COMPARE_MASK`, `STENCIL_WRITE_MASK`, `STENCIL_REFERENCE`, `PRIMITIVE_TOPOLOGY`, `PRIMITIVE_RESTART_ENABLE`, `VERTEX_INPUT_BINDING_STRIDE`, `BLEND_CONSTANTS`, `LOGIC_OP`, `COLOR_WRITE_MASK`/`COLOR_WRITE_ENABLE`, `DEPTH_CLIP_ENABLE_EXT`, `DEPTH_CLIP_NEGATIVE_ONE_TO_ONE_EXT`, bounded EDS2/EDS3 states, `VERTEX_INPUT_EXT`) | bounded setters validate arguments, store per-command snapshots and work across inline/secondary paths on RefBackend and RTL; depth bias supports constant/slope/clamp within bounded rules, stencil face mask is `FRONT_AND_BACK`, topology is restricted to the ten list/strip/fan/point/line/adjacency topologies (patch list rejects), vertex stride comes from `vkCmdBindVertexBuffers2::pStrides`/`vkCmdSetVertexInputEXT` (`pSizes` rejects), missing/invalid state rejects loudly | unsupported EDS3/line-rasterization/sample-location/patch-control-points forms, multiple viewports/scissors beyond the bounded count state, transform feedback and geometry/tessellation stages remain rejected loudly |
| `VK_EXT_vertex_input_dynamic_state` | yes (spec 2; `vertexInputDynamicState`; depends on `VK_KHR_get_physical_device_properties2`) | `vkCmdSetVertexInputEXT` with spec-first atomic validation (bindings/attributes counts and ranges, rates/divisors, strides, locations/uniqueness, format and offset bounds); pipeline `VK_DYNAMIC_STATE_VERTEX_INPUT_EXT` with optional/null static vertex-input state and deferred shader-input coverage checks; per-command snapshots reset on reset/begin/pool reset and consumed by RefBackend and RTL SimBackend existing vertex fetch | bounded 32-bit vertex format subset/16 bindings/16 attributes; `pSizes`/robust vertex fetch and out-of-bounds vertex attribute fetch reject loudly; no full CTS claim |

| `VK_KHR_buffer_device_address` | yes on both RefBackend and RTL SimBackend (`bufferDeviceAddress`, Vulkan 1.2 aggregate too; G5.xb bounded path) | `vkGetBufferDeviceAddress` (16-byte aligned, feature-gated), `VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT`, SPIR-V `PhysicalStorageBuffer`/`buffer_reference` compute scalar/vector loads/stores via `OpConvertUToPtr`/`OpConvertPtrToU`/`OpBitcast` (`inttoptr`/`ptrtoint`), 64-bit `LDG`/`STG`/`LDG.128`/`STG.128`/`IMAD.WIDE`/`IADD64` lowering, pointer load/store, natural-alignment + live-allocation-window guard (`BDA_VALID_BASE`/`BDA_VALID_LIMIT` constant-bank offsets, no MMIO), RTL image-address allocation when enabled | capture replay and multi-device false; graphics BDA, `OpPtrAccessChain`/`OpInBoundsPtrAccessChain` and pointer compare/diff, pointer phis, `PhysicalStorageBuffer` atomics, misaligned constant offsets, and query/pipeline use without the enabled `bufferDeviceAddress` feature are rejected loudly; no full generic BDA pointer graph/loop/barrier/atomic or `robustBufferAccess2` claim |
| `VK_EXT_conditional_rendering` | yes (`conditionalRendering=TRUE`, `inheritedConditionalRendering=TRUE`) | 32-bit device-memory predicate from a buffer/offset, nonzero runs / zero skips, `VK_CONDITIONAL_RENDERING_INVERTED_BIT_EXT` flips, skips draws/dispatches/copies/clears/fills/updates while queries/barriers/fences still execute; inherited conditional state in secondary command buffers gated by the primary predicate with strict match validation; CP `COND_BEGIN`/`COND_END` on RTL and RefBackend memory-image evaluation | only the 32-bit EXT predicate (no 64-bit/compare-op); nested/end-without-begin/cross-render-pass/dynamic-rendering/secondary-record cases rejected; predicates are sampled at `vkCmdBeginConditionalRenderingEXT` execution; `vkCmdCopyQueryPoolResults` supports bounded 32/64-bit result copies |
| `VK_EXT_depth_clip_control` | yes (spec 1; `depthClipControl=TRUE`; depends on `VK_KHR_get_physical_device_properties2` or Vulkan 1.1) | static `VkPipelineViewportDepthClipControlCreateInfoEXT::negativeOneToOne` plus EDS3 dynamic `VK_DYNAMIC_STATE_DEPTH_CLIP_NEGATIVE_ONE_TO_ONE_EXT` / `vkCmdSetDepthClipNegativeOneToOneEXT` with feature/extension pNext validation on both host RefBackend and RTL SimBackend: clip-space near plane `z >= -w` and far plane `z <= w`, NDC z `[-1,1]` mapped to viewport `[0,1]` before `minDepth`/`maxDepth` for point/line/triangle clipping, depth test/write/clear and 4x MSAA depth resolve; RTL reuses `ASM_DEPTH_CLAMP` bit1 and script depth-word bit1 with no new MMIO/port/ABI | geometry/tessellation stages remain loudly rejected; no full CTS claim |
| `VK_EXT_depth_clip_enable` | yes (spec 1; `depthClipEnable=TRUE`; depends on `VK_KHR_get_physical_device_properties2` or Vulkan 1.1) | feature query and direct/nested device gating; static `VkPipelineRasterizationDepthClipStateCreateInfoEXT` on the rasterization-state pNext (flags/boolean/duplicate/unknown/extension/feature validation) with explicit `depthClipEnable` mapped onto the shared host/RTL depth-clamp path; EDS3 `VK_DYNAMIC_STATE_DEPTH_CLIP_ENABLE_EXT` / `vkCmdSetDepthClipEnableEXT` supported with snapshots and reset/secondary handling; composes with `negativeOneToOne`/viewport depth mapping; no RTL change | geometry/tessellation stages and remaining unsupported EDS3 dynamic states reject loudly; no full CTS claim |
| `VK_EXT_depth_bias_control` | yes (spec 1; `depthBiasControl=TRUE`, `leastRepresentableValueForceUnormRepresentation=TRUE`, `floatRepresentation=TRUE`, `depthBiasExact=TRUE`; depends on `VK_KHR_get_physical_device_properties2` or Vulkan 1.1) | feature/extension query and direct/nested device gating; static `VkDepthBiasRepresentationInfoEXT` on the rasterization pNext and dynamic `vkCmdSetDepthBias2EXT` with sType/duplicate/unknown/boolean/enum/feature validation; `FORMAT_EXT`/`FORCE_UNORM_EXT`/`FLOAT_EXT` + `depthBiasExact` scale the shared host/RTL ICD depth-bias staging (no new RTL source/MMIO/ABI/register), preserving absent-structure/core behavior; snapshots/reset/secondary handling; slope/clamp bounded by existing triangle/slope and `depthBiasClamp` support | malformed/unsupported pNext structures, non-boolean/out-of-range enums, missing feature/extension gating and unsupported depth-bias combinations reject loudly; full RTL dump differential not completed; no full CTS claim |
| `VK_EXT_image_robustness` | yes (spec 1; `robustImageAccess=TRUE` via `VkPhysicalDeviceImageRobustnessFeatures`/EXT alias; depends on `VK_KHR_get_physical_device_properties2` or Vulkan 1.1) | advertised on default 1.3 and forced 1.1 profiles; `vkGetPhysicalDeviceFeatures2` reports `robustImageAccess=TRUE` through the standalone/EXT feature struct on both core 1.3 and extension paths (forced 1.1 profile core aggregate remains false while extension feature is true); direct/nested device creation gates on Vulkan 1.3 core or enabled extension, validates booleans, accepts extension-only devices and rejects feature-without-extension/non-boolean values; existing always-guarded storage-image OOB zero/discard path (reads zero, writes/atomics discarded) satisfies enabled semantics on RefBackend and RTL SimBackend; no RTL/ISA/TMU/MMIO/ABI change | feature-off behavior is spec-undefined/poison and remains guarded; forced-1.1 coverage is feature/gating and device creation, not separate 1.1 runtime dispatch; no full CTS claim |
| `VK_EXT_pipeline_robustness` | yes (spec 1; `pipelineRobustness=TRUE`; depends on `VK_KHR_get_physical_device_properties2` or Vulkan 1.1) | direct/nested device gating with extension/boolean validation; truthful `VkPhysicalDevicePipelineRobustnessPropertiesEXT` defaults (storage/uniform/vertex-input `DISABLED`, images `ROBUST_IMAGE_ACCESS_EXT`); `VkPipelineRobustnessCreateInfoEXT` on graphics/compute pipeline create pNext validated for sType/duplicate/enum/feature/pNext and honored for storage/uniform buffers via additive per-class compiler options (`DEVICE_DEFAULT`/`DISABLED`/`ROBUST_BUFFER_ACCESS_EXT`/`ROBUST_BUFFER_ACCESS_2_EXT`) on RefBackend and RTL; no new RTL/ISA/MMIO/ABI | vertex-input robustness is `DISABLED`-only and robust requests reject; image robustness accepts only `DEVICE_DEFAULT`/`ROBUST_IMAGE_ACCESS_EXT` (guards always on; `DISABLED`/`ROBUST_IMAGE_ACCESS_2_EXT` reject); stage-level robustness structs unsupported; per-pipeline `ROBUST_BUFFER_ACCESS_2_EXT` relies on device robust2 support without requiring the device-level feature bit; no full CTS claim |
| `VK_EXT_image_sliced_view_of_3d` | yes (spec 1; `imageSlicedViewOf3D=TRUE`; depends on `(VK_KHR_maintenance1 & VK_KHR_get_physical_device_properties2)` or Vulkan 1.1) | direct/nested device gating with extension/boolean validation; `VkImageViewSlicedCreateInfoEXT` validation (3D image and `VK_IMAGE_VIEW_TYPE_3D` only, exactly one mip level, `sliceOffset <` baseMip-adjusted effective depth, non-zero/`VK_REMAINING_3D_SLICES_EXT` `sliceCount`, overflow-safe range, duplicate/unknown pNext); resolved slice fields affect only `VK_DESCRIPTOR_TYPE_STORAGE_IMAGE` descriptors (base shifted by `sliceOffset*sliceSize`, descriptor depth=`sliceCount`) and are ignored for sampled/other descriptors. Enables bounded 3D storage images (`image3D`/`uimage3D`/`iimage3D`) for the existing seventeen storage formats with `ivec3` coordinates, `OpImageRead`/`Write`/`QuerySize` (3 components)/`QueryLevels`, depth in the upper 32 bits of the 32-byte descriptor's flags word (`0x1c`, layout unchanged), and Z guards on RefBackend and RTL SimBackend | 3D storage descriptor arrays, 3D `OpImageTexelPointer`/atomics, multi-mip/arrayed 3D storage and non-storage slice effects reject or are ignored per spec; no new RTL/ISA/MMIO/ABI port; only R32_UINT/RGBA8_UINT individually RTL-executed among 3D formats; no full CTS claim |
| `VK_EXT_pipeline_creation_feedback` | yes (spec 1; no feature struct or dependency metadata) | advertised on default Vulkan 1.3 and 1.1/1.0 profiles; core 1.3 `VkPipelineCreationFeedbackCreateInfo` accepted unconditionally, while below 1.3 the pNext requires the enabled extension (otherwise `VK_ERROR_FEATURE_NOT_PRESENT`); existing null/duplicate/excess-stage/unknown-pNext validation preserved; successful compute/graphics creations report `VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT_EXT` with host `steady_clock` nanosecond pipeline duration and per-stage SPIR-V→AISA compile/lower durations (zero stage count and multiple pipelines per call handled; failed creations leave feedback untouched) | cache-hit and base-pipeline acceleration feedback flags are never set (the bounded pipeline cache stores no serialized blobs and always recompiles); timings cover host pipeline creation / stage compile-lower, not full driver validation; no RTL/ISA/TMU/MMIO/ABI change; no full CTS claim |
| `VK_EXT_image_2d_view_of_3d` | yes (spec 1; `image2DViewOf3D=TRUE`, `sampler2DViewOf3D=TRUE`; depends on `(VK_KHR_maintenance1 & VK_KHR_get_physical_device_properties2)` or Vulkan 1.1) | direct/nested device gating with extension/boolean validation for both feature bits; `VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT` accepted only on 3D images with extension + `image2DViewOf3D` (1D/2D images, attachment usage without `2D_ARRAY_COMPATIBLE`, feature/extension-off reject); single-mip 2D views (2D_ARRAY only with `2D_ARRAY_COMPATIBLE`) reuse existing maintenance1 slice geometry with mip/slice/format/aspect/swizzle/usage validation and matching image-format query paths including `vkGetPhysicalDeviceImageFormatProperties2`; sampled/combined descriptors of flagged 2D views require `sampler2DViewOf3D` while storage is gated on `image2DViewOf3D`; legacy maintenance1 and sliced-view behavior preserved; no RTL/ISA/descriptor/MMIO/ABI change | bounded to single-mip 2D views (and 2D_ARRAY only with `2D_ARRAY_COMPATIBLE`); color/depth/input attachment usage rejected for the new flag alone; multi-mip views reject per VUID 04970; no full CTS claim |
| `VK_EXT_load_store_op_none` | yes (spec 1; no feature struct and no extension dependencies; store NONE promoted to core Vulkan 1.3) | render-pass (`vkCreateRenderPass`/`2`) and dynamic-rendering color/depth/stencil attachment fields accept `VK_ATTACHMENT_LOAD_OP_NONE_EXT` and `VK_ATTACHMENT_STORE_OP_NONE_EXT` with API/extension gating (load NONE requires extension; store NONE allowed on Vulkan 1.3 core or with extension), preserving existing CLEAR/LOAD/layout/resolve/aspect validation and rejecting invalid enums/gating loudly; direct-write synchronous contract: NONE load performs no clear/load access (existing backing bytes serve as deterministic poison inside the pass), untouched NONE-store attachments remain byte-identical, and attachments written by draws/clears/resolves retain rendered values as a permitted DONT_CARE outcome; no new RTL/ISA/descriptor/MMIO/ABI change | no deferred store pass/snapshot/restore or write suppression hardware is added; bounded symmetric dynamic-rendering/8x8 render-pass subset; no full test_graphics suite or full CTest/RTL matrix rerun; no full CTS claim |
| `VK_EXT_shader_module_identifier` | yes (spec 1; `shaderModuleIdentifier=TRUE`; dependency metadata `((VK_KHR_get_physical_device_properties2 OR VK_VERSION_1_1) AND VK_EXT_pipeline_creation_cache_control) OR VK_VERSION_1_3`) | advertised on default 1.3 (all dependencies core) and visible on forced 1.1 when `VK_EXT_pipeline_creation_cache_control` is enabled alongside it; standalone/EXT feature query and direct/nested device gating with extension/boolean validation and extension-only devices; `VkPhysicalDeviceShaderModuleIdentifierPropertiesEXT::shaderModuleIdentifierAlgorithmUUID` exposes a deterministic 16-byte clean-room algorithm UUID; `vkGetShaderModuleIdentifierEXT` and `vkGetShaderModuleCreateInfoIdentifierEXT` resolve through device/loader dispatch and return a deterministic 32-byte SHA-256 identifier over algorithm UUID, flags, codeSize and code bytes (unused bytes zero; module/create-info equivalence; invalid handles/create info reject and clear output); `VkPipelineShaderStageModuleIdentifierCreateInfoEXT` in compute/graphics stage pNext validates extension/feature gating, size/pointer bounds, `module == VK_NULL_HANDLE`, no combined `VkShaderModuleCreateInfo`, duplicate/unknown pNext, `FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT` requirement and specialization info; no serialized pipeline cache exists, so valid identifier-only stages with the flag return `VK_PIPELINE_COMPILE_REQUIRED` with null pipeline and no cache-hit claim, and without the flag reject loudly; zero-size identifier remains a no-op on the normal module path; no new RTL/ISA/MMIO/ABI change | no serialized/cross-process pipeline cache or identifier cache-hit path; create-info identifier queries reject non-null pNext/flags; no full CTS claim |
| `VK_KHR_shader_maximal_reconvergence` | yes (spec 1; `shaderMaximalReconvergence=TRUE`; depends on Vulkan 1.1, hidden below 1.1) | standalone feature query (`VK_KHR_shader_maximal_reconvergence` was not promoted into Vulkan 1.3, so no core aggregate field), direct/nested device gating with extension/boolean validation and extension-only devices; SPIR-V front end accepts `SPV_KHR_maximal_reconvergence` and `MaximallyReconvergesKHR` (6023) on compute entry points with `Shader` capability, extension-declaration, operand, duplicate, non-entry and `OpExecutionModeId` validation plus duplicate-branch-label and multiple-unique-predecessor structured-CFG checks; records `uses_maximal_reconvergence` and gates compute pipeline creation on the enabled feature; AISA words stay byte-identical to the same shader without the mode; existing structured divergence lowering (`BSSY`/`BSYNC`/`PBREAK`, wave32 active-mask stack) provides the bounded reconvergence behavior (divergent compute shader with the mode produces the full-wave subgroup result on both RefBackend and RTL) | compute stage only; unsupported divergent `OpSwitch`, unsupported divergent loop/continue shapes, unstructured/irreducible CFG and >8 nested regions reject loudly; no new ISA/RTL/MMIO/ABI change; no full CTS claim |
| `VK_EXT_subpass_merge_feedback` | yes (spec 2; `subpassMergeFeedback=TRUE`; depends on `VK_KHR_get_physical_device_properties2` or Vulkan 1.1) | standalone feature query and direct/nested device gating with extension/boolean validation and extension-only devices; `VkRenderPassCreationControlEXT` accepted on `VkRenderPassCreateInfo2` or `VkSubpassDescription2` pNext, `VkRenderPassCreationFeedbackCreateInfoEXT` only on render-pass-2 pNext and `VkRenderPassSubpassFeedbackCreateInfoEXT` only on subpass pNext when extension/feature are enabled, with duplicate/unknown/cyclic/null-pointer/non-boolean rejection and legacy `vkCreateRenderPass` rejection of these structures; truthful unmerged feedback reports the actual `postMergeSubpassCount` and original `postMergeIndex`, `DISALLOWED_EXT` for render-pass/subpass disallow control, `NOT_MERGED_SINGLE_SUBPASS_EXT` for one subpass and `NOT_MERGED_UNSPECIFIED_EXT` otherwise, never claiming `MERGED_EXT`; existing render-pass execution and preserve lists unchanged; no RTL/ISA/MMIO/ABI change | subpasses are still executed separately and never merged; feedback reports truthful unmerged status rather than merge optimization; no full CTS claim |
| `VK_KHR_shader_expect_assume` | yes (spec 1; `shaderExpectAssume=TRUE`; depends on `VK_KHR_get_physical_device_properties2` or Vulkan 1.1) | standalone feature query and direct/nested device gating with extension/boolean validation and extension-only devices; SPIR-V front end accepts `SPV_KHR_expect_assume`, capability `ExpectAssumeKHR` (5629), `OpAssumeTrueKHR` (5630) and `OpExpectKHR` (5631) with extension/capability, scalar/vector integer/Boolean result-type, operand-type/arity and placement validation; lowers `OpExpectKHR` to an identity copy of `Value` and ignores `OpAssumeTrueKHR` as a non-observable hint so AISA matches the baseline byte-for-byte; records capability/extension metadata and gates pipeline creation on the enabled extension/feature | optimization hints are intentionally not consumed (no `llvm.expect`/`llvm.assume` optimization); Vulkan 1.4 core aggregate not present in this bounded 1.3 ICD; no full CTS claim |
| `VK_EXT_image_view_min_lod` | yes (spec 1; `minLod=TRUE`; depends on `VK_KHR_get_physical_device_properties2` or Vulkan 1.1) | standalone feature query and direct/nested device gating with extension/boolean validation and extension-only devices; `VkImageViewMinLodCreateInfoEXT` on image views validates finite/non-negative values, extension/feature gating for non-zero minLod (zero remains the core no-op), duplicate/unknown pNext, last-accessible-mip range (`baseMipLevel + levelCount - 1`) and VUID 06450 input-attachment descriptor writes; stores per-view minLod and folds the view-relative clamp into the existing shared TEX descriptor Q8.8 `[minLod,maxLod]` fields (raising both bounds so view minLod wins over sampler maxLod) for RefBackend and RTL sampling with effective mip selection matching `max(base + clamp(lambda,0,levelCount-1), minLod_view)`; OpImageFetch/gather bindings with `minLodInteger > baseMipLevel` reject loudly, and fractional minLod inherits existing 1/256-mip quantization; no ISA/MMIO/ABI/RTL change | OpImageQueryLod inherits existing integer-flags-only clamp limitation for fractional values; OpImageFetch/gather with minLodInteger above baseMipLevel are rejected rather than emulated; negative minLod rejected as bounded finite/non-negative domain; no full CTS claim |
| `VK_KHR_workgroup_memory_explicit_layout` | yes (spec 1; `workgroupMemoryExplicitLayout=TRUE`, `workgroupMemoryExplicitLayoutScalarBlockLayout=TRUE`; 8/16-bit bits FALSE; depends on `VK_KHR_get_physical_device_properties2` or Vulkan 1.1) | standalone feature query and direct/nested device gating with extension/boolean validation and extension-only devices, rejecting 8/16-bit feature requests; SPIR-V 1.4+ `SPV_KHR_workgroup_memory_explicit_layout` with capabilities `WorkgroupMemoryExplicitLayoutKHR` (4428), 8/16-bit (4429/4430 parsed/rejected); validates explicit Workgroup Block `Offset`/`ArrayStride`/`MatrixStride`, alignment, stride minimums, no-overlap/tail-padding, scalar-vs-relaxed rules, all-or-none Block interface variables and multi-Block `Aliased`; aliases explicit Workgroup Blocks at shared-memory offset 0 with max-block sizing and executes through existing AISA LDS/STS on both backends; legacy Workgroup AISA unchanged; 8/16-bit members, runtime arrays, arrays of Blocks and `OpPtrAccessChain` on Workgroup reject loudly | only bounded 32/64-bit scalar/vector/array/struct/matrix explicit layouts; 8/16-bit access features false; runtime arrays and `OpPtrAccessChain` on Workgroup pointers unsupported; no new ISA/RTL/MMIO/ABI; no full CTS claim |
| `VK_KHR_line_rasterization` / `VK_EXT_line_rasterization` | yes (both spec 1 aliases; `rectangularLines=TRUE`, `lineSubPixelPrecisionBits=4`; `bresenhamLines`, `smoothLines` and all stippled bits FALSE; depends on `VK_KHR_get_physical_device_properties2` or Vulkan 1.1) | direct/nested device gating for all six feature bits with extension/boolean validation, unsupported-feature rejection and extension-only devices; `VkPipelineRasterizationLineStateCreateInfoKHR/EXT` validated on rasterization pNext with feature/extension gating, duplicate/unknown/boolean/enum/factor checks, `DEFAULT` and `RECTANGULAR` mapped to existing RefBackend/RTL width-1 diamond-exit and 1..8 butt-capped rectangular line coverage, and loud rejects for `BRESENHAM`/`RECTANGULAR_SMOOTH`/`stippledLineEnable`/`VK_DYNAMIC_STATE_LINE_STIPPLE`; `vkCmdSetLineStippleKHR/EXT` registered in dispatch/metadata with recording, extension and factor `[1,256]` validation and non-observable reset state | explicit `RECTANGULAR` width-1 retains the existing width-1 diamond-exit contract rather than a new width-1 rectangle primitive; bresenham/smooth/stipple features unimplemented and false; stipple command validates/stores state but is non-observable; width-1 contract for DEFAULT and RECTANGULAR otherwise shares existing behavior; no full CTS claim |
| `VK_KHR_global_priority` / `VK_EXT_global_priority` / `VK_EXT_global_priority_query` | yes (`VK_KHR_global_priority` spec 1, `VK_EXT_global_priority_query` spec 1, `VK_EXT_global_priority` spec 2; `globalPriorityQuery=TRUE`; exact dependency DNF metadata) | advertises KHR spec 1 (properties2/1.1 dependency), EXT query spec 1 (`VK_EXT_global_priority` AND (properties2 OR 1.1)) and featureless EXT spec 2; standalone `globalPriorityQuery` query and direct/nested device gating with extension/boolean validation and extension-only devices; `vkGetPhysicalDeviceQueueFamilyProperties2`/KHR fills `VkQueueFamilyGlobalPriorityPropertiesKHR/EXT` with a truthful continuous MEDIUM-only priority list (`priorityCount=1`, MEDIUM, unused slots zero) and rejects duplicate/unknown pNext; `VkDeviceQueueGlobalPriorityCreateInfoKHR/EXT` on queue create pNext validates sType/duplicate/unknown/cyclic chains, enum, extension gating, same-family queue priority consistency, unreported priority (`VK_ERROR_INITIALIZATION_FAILED` under enabled query feature) and above-default denial (`VK_ERROR_NOT_PERMITTED_KHR`); stores priority as a scheduling hint only; no RTL/ISA/TMU/MMIO/ABI change | single-UMA-queue implementation reports only `MEDIUM` and does not alter scheduling or claim higher-priority QoS; `VkDeviceQueueInfo2::pNext` remains null-only; no full CTS claim |
| `VK_EXT_pipeline_properties` | yes (spec 1; `pipelinePropertiesIdentifier=TRUE`; depends on `VK_KHR_get_physical_device_properties2` or Vulkan 1.1) | standalone feature query and direct/nested device gating with extension/boolean validation and extension-only devices; `vkGetPipelinePropertiesEXT` registered in dispatch/function tables/metadata and resolves through loader; validates feature/extension gating, `VkPipelineInfoEXT` sType/pNext-null/valid owned pipeline, output `pPipelineProperties` pointer and `VkPipelinePropertiesIdentifierEXT` sType with null pNext (no validation-only null mode per VUID-06739), writing output only on success; returns a process-local 16-byte identifier derived from a domain-separated SHA-256 over the pipeline monotonic object ID, kind/flags, layout bindings, compiled kernel code/metadata and captured fixed-function state, stable for the pipeline lifetime and distinct per pipeline object including identical create infos; no RTL/ISA/TMU/MMIO/ABI change | identifiers are process/object-sequence scoped and intentionally not cross-process stable; no serialized pipeline cache or offline identifier matching; no full CTS claim |
| `VK_EXT_subgroup_size_control` | yes (spec 2; `subgroupSizeControl=TRUE`, `computeFullSubgroups=TRUE`; depends on Vulkan 1.1, hidden below 1.1; Vulkan 1.3 core aggregate matches) | standalone and Vulkan 1.3 feature/property truthfulness (`minSubgroupSize=maxSubgroupSize=32`, `maxComputeWorkgroupSubgroups=4`, `requiredSubgroupSizeStages=COMPUTE_BIT`), direct/nested gating with extension/boolean validation and extension-only devices; `VkPipelineShaderStageRequiredSubgroupSizeCreateInfo` validated for sType/duplicate/unknown/cyclic pNext, feature/compute-stage gating, power-of-two/range (only 32), conflict with `ALLOW_VARYING_SUBGROUP_SIZE`, and `REQUIRE_FULL_SUBGROUPS` compute-only full-subgroup local-X multiple/bound rules; stores pipeline subgroup metadata while AISA and execution stay identical; no RTL/ISA/TMU/MMIO/ABI change | subgroup size is fixed at 32 (only 32 accepted); no variable subgroup sizing, clustered/partitioned ops or non-compute subgroup use; no full CTS claim |
| `VK_KHR_pipeline_executable_properties` | yes (spec 1; `pipelineExecutableInfo=TRUE`; depends on `VK_KHR_get_physical_device_properties2` or Vulkan 1.1) | standalone feature query and direct/nested device gating with extension/boolean validation and extension-only devices; three commands (`vkGetPipelineExecutablePropertiesKHR`, `vkGetPipelineExecutableStatisticsKHR`, `vkGetPipelineExecutableInternalRepresentationsKHR`) registered in dispatch/function tables/metadata and resolved through loader; validates feature/extension gating, pipeline device ownership, capture create flags (`CAPTURE_STATISTICS`, `CAPTURE_INTERNAL_REPRESENTATIONS`), executable index bounds, input/output sType/pNext rules, count-only/partial/full array semantics (`VK_INCOMPLETE`) and two-pass IR `pData` handling without writes on failure; truthfully reports one executable per compiled stage (compute or vertex/fragment), bounded NUL-terminated stage/entry-point names, `subgroupSize=32`, five real compile-time stats (AISA instruction words, code size, GPRs/lane, shared bytes, subgroup size) as UINT64, and one opaque `AISA binary` internal representation containing actual compiled AISA words; no fabricated optimization metrics or IR; no RTL/ISA/TMU/MMIO/ABI change | no optimization-pass/specialization executable splitting, no human-readable disassembly IR, no ray-tracing pipeline kinds, statistics are compile-time metadata rather than runtime/perf counters; no full CTS claim |
| `VK_EXT_astc_decode_mode` | yes (spec 1; `decodeModeSharedExponent=FALSE`; depends on `VK_KHR_get_physical_device_properties2` or Vulkan 1.1) | standalone feature query/direct/nested gating with extension/boolean validation and extension-only devices; `VkImageViewASTCDecodeModeEXT` on `VkImageViewCreateInfo` validates extension gating, duplicate/unknown pNext, enum values (`R16G16B16A16_SFLOAT`, `R8G8B8A8_UNORM`, optional `E5B9G9R9_UFLOAT_PACK32`), E5B9G9R9 feature rejection, ASTC-only view formats and HDR SFLOAT with `R8G8B8A8_UNORM` rejection; existing RefBackend/RTL TMU ASTC decode paths are reused unchanged for LDR unorm/sRGB and HDR SFLOAT views (with R8G8B8A8 LDR CPU-matching decode and HDR RGBA16F draw cases); no RTL/ISA/descriptor/MMIO/ABI change | `decodeModeSharedExponent` is false and E5B9G9R9 shared-exponent decode rejected loudly; explicit LDR `R16G16B16A16_SFLOAT` reuses the existing bounded LDR path rather than a new FP16 LDR decoder; no full CTS claim |
| `VK_KHR_maintenance6` | yes (spec 1; `maintenance6=TRUE`; depends on Vulkan 1.1, hidden below 1.1; properties `blockTexelViewCompatibleMultipleLayers=FALSE`, `maxCombinedImageSamplerDescriptorCount=1`, `fragmentShadingRateClampCombinerInputs=FALSE`) | feature/properties query and direct/nested device gating with extension/boolean validation and extension-only devices; `VkBindMemoryStatusKHR` supported on bind-buffer/image-memory-info chains with sType/duplicate/unknown/cycle/pResult validation, feature+extension gating and continue-all-binds per-bind result reporting; `vkCmdBindDescriptorSets2KHR` and `vkCmdPushConstants2KHR` registered and validated (sType/pNext/layout/stage/pointer/firstSet/count/dynamic offsets, push-constant overlap rule) sharing existing bounded state paths with legacy commands; optional `vkCmdPushDescriptorSet2KHR`/`WithTemplate2KHR` implemented and AND-gated on `VK_KHR_push_descriptor`; unadvertised `VK_EXT_descriptor_buffer` *2 commands unavailable and direct calls reject; maintenance6 null index buffer binding/zero-index draws handled on RefBackend and RTL ICD glue; no RTL/ISA/TMU/MMIO/ABI change | `VK_EXT_descriptor_buffer` not advertised, so its maintenance6 *2 commands reject loudly; `dynamicPipelineLayout` not advertised so layout pNext/null layouts reject; multi-layer block-texel views and fragment-shading-rate combiner clamping unimplemented and reported false; no full CTS claim |
| `VK_EXT_memory_priority` | yes (spec 1; `memoryPriority=TRUE`; depends on `VK_KHR_get_physical_device_properties2` or Vulkan 1.1) | standalone feature query and direct/nested device gating with extension/boolean validation and extension-only devices; `VkMemoryPriorityAllocateInfoEXT` on `VkMemoryAllocateInfo` validates sType/duplicate/unknown/cyclic pNext, extension/feature gating and finite `[0,1]` priority (NaN/±inf/out-of-range reject per VUID 02602) and stores the hint on memory (default 0.5) without changing allocator eviction/budget semantics; existing import/export/dedicated/protected/budget paths preserved; `VK_EXT_pageable_device_local_memory` intentionally not advertised because the single host-backed UMA heap has no separate host-local paging/migration mechanism; no RTL/ISA/TMU/MMIO/ABI change | priority is stored as a hint only; no eviction/priority scheduling change; `VK_EXT_pageable_device_local_memory` and `vkSetDeviceMemoryPriorityEXT` deliberately absent (no fake paging); no full CTS claim |
| `VK_EXT_image_compression_control` | yes (spec 1; `imageCompressionControl=TRUE`; depends on `VK_KHR_get_physical_device_properties2` or Vulkan 1.1) | standalone feature query and direct/nested device gating with extension/boolean validation and extension-only devices; `VkImageCompressionControlEXT` on image create validates sType/duplicate/unknown/cyclic pNext, flags (VUID 06747), `FIXED_RATE_EXPLICIT` pointer/plane counts (06748/06743/06744) and fixed-rate bits, accepting `DEFAULT`/`DISABLED` and all-`NONE` explicit rates while rejecting fixed-rate default or non-NONE explicit rates loudly with `VK_ERROR_COMPRESSION_EXHAUSTED_EXT` on the uncompressed UMA backing; `vkGetPhysicalDeviceImageFormatProperties2` handles compression-control input/properties output as `DEFAULT/NONE`; `vkGetImageSubresourceLayout2EXT` (hidden KHR/core aliases) validates structure/pNext/feature/ownership/aspects/mips/layers and reports `DISABLED/NONE` compression properties with the same layout fields as legacy `vkGetImageSubresourceLayout`; no RTL/ISA/TMU/MMIO/ABI change | no lossless or fixed-rate compressed layouts exist; fixed-rate requests fail loudly; `VK_EXT_image_compression_control_swapchain` and `VkSubresourceHostMemcpySizeEXT`/host-image-copy not advertised; KHR layout2 alias requires unadvertised `VK_KHR_maintenance5`; no full CTS claim |
| `VK_KHR_map_memory2` | yes (spec 1; no dependencies, no feature struct; promoted to Vulkan 1.4) | advertised on all supported profiles; `vkMapMemory2KHR`/`vkUnmapMemory2KHR` registered in dispatch/function tables/metadata and resolved through device proc addresses/loader; `VkMemoryMapInfoKHR`/`VkMemoryUnmapInfoKHR` validation covers sType/duplicate/unknown/cyclic pNext, flags, ownership, host-visible/non-protected memory, offset/size/VK_WHOLE_SIZE/range, already-mapped/not-mapped state, placed-memory flags/pNext rejection and no-write/state-corruption on failure; shares mapping state with legacy `vkMapMemory`/`vkUnmapMemory`, tracks mapped range for flush/invalidate containment, cleans up on `vkFreeMemory`; map_memory_placed feature bits report false and extension is absent; no RTL/ISA/TMU/MMIO/ABI change | `VK_EXT_map_memory_placed` not advertised so placed flags/structs and unmap-reserve flags reject loudly; core Vulkan 1.4 aliases not exposed in this 1.3 ICD; no full CTS claim |
| `VK_EXT_separate_stencil_usage` | yes (spec 1; promoted to Vulkan 1.2; no feature struct/commands/dependencies) | visible on all profiles; `VkImageStencilUsageCreateInfo`/EXT on `VkImageCreateInfo` and `VkPhysicalDeviceImageFormatInfo2` pNext accepted natively on Vulkan 1.2+ and below 1.2 only when the extension is enabled, with duplicate/unknown/cyclic rejection, flag/02539 validation, combined depth+stencil format restriction (D24_UNORM_S8_UINT/D32_SFLOAT_S8_UINT), 02795-02798 usage/stencilUsage agreement and format usage checks; stores separate stencil usage on images and applies aspect-aware view usage/overrides, descriptor/attachment/input-attachment aspect checks (01976), copy/clear/barrier aspect usage validation and imageless-framebuffer inherited usage; supported bits DS_ATTACHMENT/TRANSFER_SRC/DST/INPUT_ATTACHMENT/TRANSIENT_ATTACHMENT; non-separate image behavior unchanged; no RTL/ISA/TMU/MMIO/ABI change | only combined D24S8/D32S8 formats over supported usage bits; sampled/storage/color and depth-only/stencil-only/color formats with the struct reject loudly; pre-existing non-separate usage-enforcement gaps unchanged; no full CTS claim |
| `VK_EXT_depth_range_unrestricted` | yes (spec 1; no feature struct/commands/dependencies; visible on all profiles) | removes the `[0,1]` restriction on viewport `minDepth`/`maxDepth`, depth bounds `minDepthBounds`/`maxDepthBounds` and clear depth when enabled, keeping finite/min<=max bounds rules, rejecting out-of-range D32 viewport depth/clear loudly and preserving core rejection without the extension; viewport inverted min/maxDepth is accepted with sorted depthClamp range; host RefBackend and RTL PrimitiveAssembler clamp to sorted viewport depth range and saturate out-of-[0,1] fixed-point fragment depth consistently into the bounded 24-bit storage domain; Python primitive-assembler model mirrors the RTL clamp; no new RTL port/MMIO/ISA/ABI | floating-point D32 out-of-[0,1] fragment depth and clear values are rejected rather than preserved (bounded 24-bit depth pipeline); fixed-point D16/D24S8/X8_D24 support bounded subset; no full CTS claim |
| `VK_KHR_shader_relaxed_extended_instruction` | yes (spec 1; `shaderRelaxedExtendedInstruction=TRUE`; depends on `VK_KHR_get_physical_device_properties2` or Vulkan 1.1) | standalone feature query and direct/nested device gating with extension/boolean validation and extension-only devices; SPIR-V front end accepts `SPV_KHR_relaxed_extended_instruction`/`OpExtInstWithForwardRefsKHR` (4433, no capability, SPIR-V 1.0+, requires non-semantic info environment) with layout/result-type/bounds, non-semantic-set membership, at-least-one-forward-reference, duplicate/self/dangling/out-of-range and normal non-semantic OpExtInst forward-ref rejection; validates and eliminates relaxed non-semantic instructions before LLVM translation with no observable semantic effect and AISA byte-identical; pipeline creation requires the enabled extension for the SPIR-V declaration, the feature for opcode use (VUID 10773), and non-semantic info gating on Vulkan 1.3 or `VK_KHR_shader_non_semantic_info` | non-semantic debug-info instruction sets remain opaque payloads (generic SPIR-V layout/set/ID/reference/type/count validation is enforced, but exact per-opcode arity/grammar for every `NonSemantic.Shader.DebugInfo.100` instruction is not reimplemented); LLVM SPIR-V-to-LLVM path does not natively support opcode 4433 (bounded front-end elimination); no full CTS claim |
| `VK_EXT_shader_replicated_composites` | yes (spec 1; `shaderReplicatedComposites=TRUE`; depends on `VK_KHR_get_physical_device_properties2` or Vulkan 1.1) | standalone feature query and direct/nested device gating with extension/boolean validation and extension-only devices; SPIR-V front end accepts `SPV_EXT_replicated_composites` capability `ReplicatedCompositesEXT` (6024) and `OpConstantCompositeReplicateEXT` (4461)/`OpSpecConstantCompositeReplicateEXT` (4462)/`OpCompositeConstructReplicateEXT` (4463) with Result Type/Result/Value validation, homogeneous composite top-level constituent type identity, constant-class rules (non-spec constant/OpUndef vs spec constant/constant/OpUndef vs runtime matching value), duplicate/bounds/type rejection and pipeline feature/extension gating; lowers supported forms by expansion to existing ordinary composite/constant operations with AISA byte-identical to equivalent ordinary shader and executes on RefBackend/RTL compute+graphics | empty structs, zero-length arrays, non-basic matrix result types and replicated expansions >4096 scalar components reject loudly; composite specialization constants decorated `SpecId` remain rejected per existing policy (scalar Value overrides and spec-constant array lengths supported); no RTL/ISA/MMIO/ABI change; no full CTS claim |
| `VK_EXT_shader_stencil_export` | yes (spec 1; featureless, no extension dependencies, visible on all profiles) | accepts `SPV_EXT_shader_stencil_export`/`StencilExportEXT` (5013), `FragStencilRefEXT` BuiltIn (5014) and `StencilRefReplacingEXT` execution mode (5027) in fragment shaders with fragment-only Output scalar-integer, write/initialize-or-discard (VUID 06686) and 8-bit stage-interface VUID validation plus pipeline extension gating; lowers the low-8-bit reference through a trailing 16-byte fragment output slot (`has_stencil_ref`/`stencil_ref_offset`) and replaces late-Z stencil test/write reference on RefBackend 1x/MSAA/D24S8/D32S8/S8 and the RTL SimBackend path; shaders not using it keep unchanged layout/AISA and RTL transports the reference via fragment record word 4 plus an existing unused non-clear clear-colour pair with no new RTL port/MMIO/ISA/reported-ABI change | unsupported stage/type/storage/duplicate/partial-write forms reject loudly; RTL wide/atomic grouping falls back to serial ROP and late early-Z is disabled when replacement is active; no full CTS claim |
| `VK_EXT_depth_clamp_zero_one` / `VK_KHR_depth_clamp_zero_one` | yes (spec 1 alias; `depthClampZeroOne=TRUE`; depends on `VK_KHR_get_physical_device_properties2` or Vulkan 1.1) | advertises both registry 422 EXT and promoted 605 KHR names with the shared feature sType/structure; standalone `depthClampZeroOne` query and direct/nested device gating with extension/boolean/dependency validation and extension-only devices; clamps `FragDepth` to `[0,1]` for supported fixed-point and non-unrestricted floating-point depth formats on RefBackend and RTL SimBackend staging, composes `depthClampEnable` sorted viewport clamp before the zero-one clamp, omits depth bias on late `FragDepth` replacement when enabled, and preserves feature-off legacy drop/clamp behavior | floating-point depth + `VK_EXT_depth_range_unrestricted`, active bias with unrestricted fixed-point depth, `depthClipEnable=false` without `depthClampEnable`, and multi-viewport `FragDepth` viewport clamping reject loudly; bounded ICD staging with no RTL/ISA/MMIO/ABI change; no full CTS claim |
| `VK_EXT_depth_clamp_control` | yes (spec 1; `depthClampControl=TRUE`; depends on `VK_KHR_get_physical_device_properties2` or Vulkan 1.1; no VK_KHR alias) | standalone `depthClampControl` query and direct/nested device gating with extension/boolean validation and extension-only devices; pipeline `VkPipelineViewportDepthClampControlCreateInfoEXT` and dynamic `VK_DYNAMIC_STATE_DEPTH_CLAMP_RANGE_EXT`/`vkCmdSetDepthClampRangeEXT` validation and dispatch (VUIDs 00999/09646/09647/09648/09649/09650); static/dynamic `USER_DEFINED_RANGE_EXT` and `VIEWPORT_RANGE_EXT` depth clamp ranges implemented on RefBackend and RTL SimBackend staging, composed with `depthClampEnable` and zero-one clamp; defaults/feature-off paths unchanged | non-finite/inverted ranges, out-of-[0,1] ranges at draw, and user ranges not contained in active RTL viewport depth ranges reject loudly; no RTL/ISA/MMIO/ABI change; no full CTS claim |
| `VK_EXT_ycbcr_image_arrays` | yes (spec 1; `ycbcrImageArrays=TRUE`; depends on `VK_KHR_sampler_ycbcr_conversion` or Vulkan 1.1) | standalone `ycbcrImageArrays` query and direct/nested device gating with extension/boolean validation and extension-only devices; feature-gated 2D/2D_ARRAY YCbCr image/view creation, per-layer layout/transfer, descriptor lowering and arrayed RefBackend/RTL SimBackend sampling with 64-byte aligned per-layer strides; single-layer contracts unchanged | cube-compatible YCbCr images, cube views, plane 2D_ARRAY views and feature-off arrays reject loudly; TextureUnit.scala RTL change requires fresh build; no full CTS claim |
| `VK_EXT_discard_rectangles` | yes (spec 2; featureless; depends on `VK_KHR_get_physical_device_properties2` or Vulkan 1.1) | reports `maxDiscardRectangles=4`; pipeline static `VkPipelineDiscardRectangleStateCreateInfoEXT` and dynamic `VK_DYNAMIC_STATE_DISCARD_RECTANGLE_EXT`/`_ENABLE_EXT`/`_MODE_EXT` with spec-version-2 command gating; `vkCmdSetDiscardRectangleEXT`/`Enable`/`Mode` dispatch and per-command-buffer dynamic state reset; validates VUIDs 00582/00585/00587/00588/00589/04058/07851/07852/07855/07856/07751/07880/07881; inclusive/exclusive per-sample discard test runs first in fragment operations before scissor/sample mask/shading/early-Z/ROP on RefBackend rasterizer and RTL SimBackend staging (RTL compacts per-pixel records before staging), with count 0/disabled and default behavior unchanged | zero-area rectangles are ineffective but active; no RTL port/MMIO/ISA/ABI change; no full CTS claim |
| `VK_KHR_maintenance7` | yes (spec 1; `maintenance7=TRUE`; depends on Vulkan 1.1, hidden below 1.1) | standalone feature query/direct/nested extension/boolean gating/extension-only devices; properties report truthful `robustFragmentShadingRateAttachmentAccess=FALSE`, `separateDepthStencilAttachmentAccess=FALSE` and dynamic descriptor totals `16/64/80` (matching UAB totals); non-layered `VkPhysicalDeviceLayeredApiPropertiesListKHR` query reports `layeredApiCount=0` while preserving `pLayeredApis`/entries; mixed inline+secondary render-pass subpass contents and dynamic-rendering `INLINE` flag gated by maintenance7 (including secondary inheritance matching); pipeline-layout dynamic descriptor limits enforced; 32-bit query results truncate to low 32 bits consistent with 64-bit queries | no layered API entries are synthesized; no RTL/ISA/MMIO/ABI change; no full CTS claim |
| `VK_EXT_non_seamless_cube_map` | yes (spec 1; `nonSeamlessCubeMap=TRUE`; depends on `VK_KHR_get_physical_device_properties2` or Vulkan 1.1) | standalone feature query/direct/nested extension/boolean gating/extension-only devices; accepts `VK_SAMPLER_CREATE_NON_SEAMLESS_CUBE_MAP_BIT_EXT` with VUID 06788 feature/extension gating and rejects unsupported flags; propagates `TEXTURE_FLAG_CUBE_NON_SEAMLESS` through descriptor flags (reserved bit 29 on cube descriptors) and implements face-local nearest/linear/trilinear/aniso/compare/gather cube sampling with independent sampler U/V modes (clamp/repeat/border) on RefBackend, RTL TMU and emulator; absent flag keeps seamless default behavior unchanged | RTL simulator changes require fresh build; no new descriptor layout/ISA/MMIO/ABI/port; no full CTS claim |
| `VK_KHR_maintenance5` | yes (spec 1; `maintenance5=TRUE`; depends on `(VK_VERSION_1_1 AND VK_KHR_dynamic_rendering) OR VK_VERSION_1_3`, hidden below Vulkan 1.3) | standalone feature query/direct/nested extension/boolean gating/extension-only devices; truthful properties (`earlyFragmentMultisampleCoverageAfterSampleCounting=FALSE`, `earlyFragmentSampleMaskTestBeforeSampleCounting=FALSE`, `depthStencilSwizzleOneSupport=FALSE`, `polygonModePointSize=TRUE`, `nonStrictSinglePixelWideLinesUseParallelogram=FALSE`, `nonStrictWideLinesUseParallelogram=TRUE`); `vkCmdBindIndexBuffer2KHR` bounded range/alignment validation and draw-time robust range enforcement, `vkCmdBindVertexBuffers2` pSizes/VK_WHOLE_SIZE, `VK_REMAINING_ARRAY_LAYERS` resolution/gating, 1D-as-2D copy gating, `VkBufferUsageFlags2CreateInfoKHR`/`VkPipelineCreateFlags2CreateInfoKHR` and chained shader module validation, `vkGetDeviceImageSubresourceLayoutKHR`/`vkGetRenderingAreaGranularityKHR`/`vkGetImageSubresourceLayout2KHR` dispatch/validation | optional maintenance5 formats `VK_FORMAT_A8_UNORM_KHR` and `VK_FORMAT_A1B5G5R5_UNORM_PACK16_KHR` remain unsupported and report zero properties; no RTL/ISA/MMIO/ABI change; no full CTS claim |
| `VK_EXT_legacy_vertex_attributes` | yes (spec 1; `legacyVertexAttributes=TRUE`; depends on `VK_EXT_vertex_input_dynamic_state`) | standalone feature query and truthful `nativeUnalignedPerformance=FALSE` property, direct/nested dependency/boolean gating and extension-only devices; feature-off VUID 10389/10390 packed/component alignment rejects preserved; enabled mode accepts non-64-bit legacy alignment, packed/unpacked vertex fetch, arbitrary/zero vertex strides via static/dynamic input state, dynamic numeric-type mismatch with deterministic conversions (VUID 08734), static numeric-type validation (VUID 08733), and shared host staging on RefBackend and RTL SimBackend | 64-bit vertex formats and unsupported formats reject loudly; no RTL/ISA/MMIO/ABI change; no full CTS claim |
| `VK_EXT_memory_budget` | yes (spec 1; depends on `VK_KHR_get_physical_device_properties2` or Vulkan 1.1) | reports `VkPhysicalDeviceMemoryBudgetPropertiesEXT` via `vkGetPhysicalDeviceProperties2`/KHR chain: single 256 MiB UMA heap `heapBudget[0] = 256 MiB`, `heapUsage[0]` exact process-wide live `VkDeviceMemory` bytes across devices/instances (import/export allocations counted, failed allocations rolled back, device teardown cleanup), unsupported heap entries zero; allocation reservation enforces the global 256 MiB bound; no new RTL/ABI/MMIO | fixed full-heap budget with no dynamic reserve pressure; internal non-`VkDeviceMemory` staging excluded; imported/shared aliases counted per live `VkDeviceMemory` object; no full CTS claim |
| `VK_EXT_texel_buffer_alignment` | yes (spec 1; `texelBufferAlignment=TRUE`; depends on `VK_KHR_get_physical_device_properties2` or Vulkan 1.1) | direct/nested device gating with extension/boolean validation; `VkPhysicalDeviceTexelBufferAlignmentProperties`/EXT and Vulkan 1.3 aggregate report truthful 16-byte base alignment with `singleTexelAlignment=TRUE` for uniform/storage roles; `vkCreateBufferView` enforces core 4-byte `minTexelBufferOffsetAlignment` when feature is off and per-role `min(alignmentBytes, texel element size)` when on for the bounded supported formats, with loud rejection of misaligned offsets/ranges, unsupported formats and non-texel usage; no RTL/MMIO/ABI change | bounded existing texel-buffer formats/usages only; core 1.3 automatic feature enablement not applied; no full CTS claim |
| `VK_EXT_primitive_topology_list_restart` | yes (`primitiveTopologyListRestart=TRUE`; `primitiveTopologyPatchListRestart=FALSE`) | indexed reset segmentation for point/line/triangle list and line/triangle list-with-adjacency on RefBackend and RTL `PrimitiveAssembler`; incomplete trailing list primitives are discarded, reset markers are never fetched, and the feature gates pipeline creation/device creation through direct or `VkPhysicalDeviceFeatures2` pNext chains with the 1.0 properties2 dependency | patch-list topology/restart and tessellation are rejected loudly; strip/fan restart remains core; default RTL contracts/ABI unchanged because the feature reuses the existing per-draw `restartEnable` input |

Deliberately **not advertised**, with feature queries reporting false and
extension enablement failing:

| Feature | Why not | Status / next |
|---|---|---|
| `DenormFlushToZero`/`RoundingModeRTZ` float-controls modes | not implemented | not claimed and rejected loudly; only IEEE-default `DenormPreserve`/`RoundingModeRTE` declarations are accepted |
| `OpGroupNonUniformClustered`/partitioned subgroup ops | not implemented; wave32 only | not claimed; clustered/partitioned reductions, `Float64` subgroup forms and non-compute subgroup use reject loudly (`VK_KHR_shader_subgroup_extended_types`, `VK_KHR_shader_subgroup_rotate` and fixed-32 `VK_EXT_subgroup_size_control` cover the bounded compute subgroup forms) |

### Subgroup operations (wave32 compute)

The compute compiler and both backends expose a bounded, real Vulkan 1.1
subgroup surface.  Each 32-lane AISA wave is one subgroup; workgroup local
invocations are linearised x-fastest, so `SubgroupId` is the wave index
(`S2R %warpgid`), `SubgroupLocalInvocationId` is the lane id, `SubgroupSize` /
`SubgroupMaxSize` are 32, and `NumSubgroups` is
`ceil(block.x*block.y*block.z / 32)` at run time.  A partial last wave (for
example block 48's second wave with 16 active lanes) keeps subgroup size 32
and uses its active lane mask.  `gl_SubgroupEq/Ge/Gt/Le/LtMask` are `uvec4`
values with the 32 lane bits in word 0 and zero in words 1..3.

Lowered SPIR-V operations: `OpGroupNonUniformElect`, `All`, `Any`, `AllEqual`,
`Broadcast`, `BroadcastFirst`, `Ballot`, `InverseBallot`, `BallotBitExtract`,
`BallotBitCount`, `BallotFindLSB/MSB`, `Shuffle`, `ShuffleXor`, `ShuffleUp`,
`ShuffleDown`, `QuadBroadcast`/`QuadSwap`, `OpGroupNonUniformRotateKHR`
(SPV_KHR_subgroup_rotate), and `IAdd/FAdd/IMul/FMul/SMin/UMin/FMin/SMax/
UMax/FMax/BitwiseAnd/Or/Xor/LogicalAnd/Or/Xor` with `Reduce`, `InclusiveScan`
or `ExclusiveScan`.  Lowering uses AISA `VOTE.ALL/ANY/BALLOT`,
`SHFL.IDX/UP/DOWN/XOR`, `MATCH.ANY`, `REDUX.ADD/MIN/MAX/AND/OR/XOR`, `POPC`,
`CLZ`/`BREV` and bounded active-mask shuffle walks (no new ISA words).  These
operations see the current active/path mask (including structured divergent
branches).  A shuffle of an inactive/out-of-range source returns
the issuing lane's own value.  Rotate computes source lane `L` =
`(L + Delta) mod 32` unclustered, or
`(L & ~(ClusterSize - 1)) | ((L + Delta) & (ClusterSize - 1))` for a
compile-time-constant non-zero power-of-two `ClusterSize` (above-wave32 values are SPIR-V undefined behavior but accepted over the full subgroup), using the `SHFL.IDX`
register form and the same scalar/vector 8/16/32/64-bit integer, 16/32-bit
float and bool type normalization as shuffle.  Unsupported forms —
clustered/partitioned reductions, non-Subgroup scopes, non-constant,
non-power-of-two rotate `ClusterSize`, `Float64` subgroup results, and
subgroup ops/builtins in vertex or fragment stages — fail compile/pipeline
creation with a diagnostic.

`vkGetPhysicalDeviceProperties2` (`VkPhysicalDeviceSubgroupProperties`,
`VkPhysicalDeviceVulkan11Properties`) reports subgroup size 32, compute stage
only, and `supportedOperations = BASIC | VOTE | ARITHMETIC | BALLOT | SHUFFLE
| SHUFFLE_RELATIVE | QUAD | ROTATE_KHR | ROTATE_CLUSTERED_KHR`, with quad
operations not claimed in all stages.
`VkPhysicalDeviceVulkan12Features::subgroupBroadcastDynamicId` is advertised
because the `SHFL.IDX` register form accepts dynamic per-lane ids, and
`VkPhysicalDeviceShaderSubgroupRotateFeaturesKHR` reports
`shaderSubgroupRotate = TRUE` and
`shaderSubgroupRotateClustered = TRUE` under the spec-version-2
`VK_KHR_shader_subgroup_rotate` extension.  Evidence: `llvm_compiler` (CPU vs
RefBackend exact for vote/ballot/shuffle/quad/reduction/scan/divergence/block-
48/block-128 kernels plus `subgroup_rotate.comp` unclustered/clustered types
and negative compiler cases), `sim_backend_unit` (same compiled kernels on the
RTL model, output words byte-identical to RefBackend including
`subgroup_rotate.comp`; the fast 2-warp RTL model covers block 48 while block
128 is exercised on RefBackend/CPU), `g3_subgroup_rtl` (raw AISA
`BALLOT.SYNC`/`MATCH.ANY`/`REDUX`/EXIT vectors), and the ICD
extension/conformance tests (`test_extensions`, `test_conformance`,
`test_info_metadata`; features/properties/gating).

### Graphics stages (vertex / fragment)

The same compiler accepts `OpEntryPoint Vertex` and `OpEntryPoint Fragment`
modules.  Graphics shaders are straight-line (or uniformly branched) SPIR-V
from `glslangValidator`; the compute builtins are replaced by a canonical
staging ABI:

```
vertex input record    vec4 attribute at 16 * location
vertex output record   gl_Position at 0, optional gl_PointSize/ViewportIndex
                       slots at 16 (+16), vec4 at 16 + 16 * location, then
                       optional 32-byte ClipDistance and 32-byte CullDistance
                       blocks after all varyings (offset/size in GraphicsInfo;
                       absent when unused)
fragment input record  x/y/depth/1/w at 0/4/8/12, front-facing at 16,
                       vec4 varying at 32 + 16 * location
fragment output record vec4 colour at 0, discard status at 16 (when used)
```

| Graphics feature | Supported | Rejected (with diagnostic) |
|---|---|---|
| Vertex inputs | `Location`-decorated float vectors 1–4, locations 0–15, `VertexIndex` builtin | integer vertex formats, other builtins |
| Vertex outputs | `gl_Position` (vec4), `Location`-decorated 32-bit float/integer vectors or scalars, locations 0–15, `gl_ClipDistance`/`gl_CullDistance` arrays of 1–8 `float` (combined ≤8; standalone or `gl_PerVertex` member; constant or dynamic element writes) | point size, multiple position outputs, clip/cull arrays >8 per array or >8 combined, fragment clip/cull reads |
| Fragment inputs | `Location`-decorated 32-bit float/integer vectors 1–4, locations 0–15; `FragCoord` and `FrontFacing`; smooth, flat (required for integers), noperspective, centroid (optionally noperspective) and sample interpolation; up to four non-flat locations interpolate in RTL (blocks 0/1 inline, blocks 2/3 in a final 64-byte extension line) with centroid covering all four | more than four non-flat locations, unsupported/64-bit varying precision and fragment `gl_ClipDistance`/`gl_CullDistance` reads are rejected loudly; 8/16-bit varyings remain open |
| Fragment outputs | one `vec4` at location 0; `discard`/`OpKill` (and demote-as-kill) | multiple outputs, non-vec4 outputs |
| Storage | `Input`, `Output`, `PushConstant`, `Private`, `Function`, `UniformConstant` combined image samplers plus non-arrayed separate `OpTypeSampler` + `OpSampledImage` merged descriptor bindings | storage buffers, shared memory, storage images, separate-sampler arrays |
| Images | `sampler2D` (combined image sampler) with `texture()`/`texelFetch()`, linear/nearest, clamp/repeat, packed mips with fixed LOD/bias and trilinear, sRGB decode | derivative/explicit-LOD shader ops, gradients/offsets, integer formats, cube/array/MS images, depth compare, swizzle, sRGB targets |

The ICD launches each stage as a 1-D block of 64 invocations.  The software
rasterizer performs near-plane clipping plus user `ClipDistance` plane clipping
(with attribute interpolation) and `CullDistance` primitive discard, perspective
divide, viewport transform, backface
culling, edge-function coverage with the Vulkan top-left fill rule and scissor,
perspective-correct varying interpolation and perspective-correct depth
interpolation.  Shared edges are owned by exactly one triangle (both windings
are canonicalised to the same positive-area traversal).  There is no blending
(the single supported colour attachment uses replace semantics) and 2×2 quads
remain deferred.

### Textures and samplers (G6 software increment)

One sampled 2D image can be bound through a combined image sampler and
sampled from a fragment or compute shader on the host `RefBackend`.  This is
the "texture unit": the fragment stage supplies a perspective-correct UV from
the rasterizer's varying interpolation, and the class-5 `TEX`/`TLD`
instructions perform nearest/linear lookup in device memory.  On
`AURORA_VK_BACKEND=sim` the same `TEX`/`TXL`/`TLD` ops execute in the per-CU
RTL TMU (G6.6b/c/d).  The table below is the original G6.6b/c subset; the
current bounded format/filter/3D/array/cube/ASTC contract is in
[`docs/05-vulkan.md`](../docs/05-vulkan.md), including G6.6r all-14 ASTC
footprints, G6.6r.2 breadth and G6.6r.3 generic four-partition decode plus
explicit Grad/Lod lowering.  The opt-in G6.6s four-slice
texture requester profile (`AURORA_TMU4=1`/`AURORA_TMU_SLICES=4`,
`TMU_SLICE_*` window) runs four requester context slots per CU over the
existing sampler/cache without changing the default one-TMU profile or
Vulkan contract.

| Piece | Implemented subset |
|---|---|
| Image | 2D/array, linear, 1..13 packed mip levels, `R8G8B8A8_UNORM`/`_SRGB` or BC1/BC2/BC3 (`_UNORM`/`_SRGB`) and BC4/BC5 `_UNORM`; sampled/transfer usage; per-level `vkCmdCopyBufferToImage` (full-mip or block-aligned partial compressed copies with padded row/height/edge blocks); barriers track the layout |
| View | `VK_IMAGE_VIEW_TYPE_2D`, sampled views allow `baseMipLevel > 0`/valid `levelCount` subsets (view-relative LOD 0; arrayed/cube partial ranges use `MIP_COUNT` bit-15 layer-stride mode), layer 0, no swizzle |
| Sampler | `VK_FILTER_NEAREST`/`VK_FILTER_LINEAR` (mag == min), `CLAMP_TO_EDGE`/`REPEAT`/`MIRRORED_REPEAT`/`CLAMP_TO_BORDER` (transparent black, opaque black, opaque white) on U/V/W, `VK_SAMPLER_MIPMAP_MODE_NEAREST`/`LINEAR`, fixed `mipLodBias` in `[-8, 8]`, no anisotropy, no compare, no unnormalized coordinates |
| Descriptor | `VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER` (GLSL `sampler2D`), `SAMPLED_IMAGE`, non-arrayed separate `SAMPLER` combined through `OpSampledImage` into a compiler-merged 48-byte TEX descriptor slot (multiple samplers per image within 32 slots; immutable/push/template/copy supported; separate-sampler arrays and YCbCr separate combinations reject loudly), `STORAGE_IMAGE`, and G6.9g.2 `INPUT_ATTACHMENT` (GLSL `subpassInput`/`subpassLoad`, fragment stage only, `InputAttachmentIndex`-decorated, 1× RGBA8_UNORM colour attachment read-only view) |
| SPIR-V | `OpTypeImage`/`OpTypeSampler`/`OpTypeSampledImage` (2D/array/cube/cube-array/3D, non-MS, sampled=1; `Depth=1` shadow), `OpLoad` of `UniformConstant`, `OpImageSampleImplicitLod`, `OpImageSampleExplicitLod` (Lod 0 or `TXL` for nonzero/dynamic Lod; `Grad` -> `TEX.GRAD`), `OpImageSampleDref*` (Lod 0 / Grad / implicit, plus nonzero/dynamic Dref Lod via native compare `TXL` for non-cube 1D/2D/2D-array/3D forms without Offset/MinLod with explicit Lod in `ra+2` and reference in `ra+3`, while Offset/MinLod and Cube/CubeArray keep compare `TEX.GRAD`/`TEX.CUBE` synthesized isotropic footprint paths), `OpImageSampleProj*`, `ConstOffset`/`Offset`, `MinLod` (`shaderResourceMinLod` gated; same per-level shader path), `OpImageFetch` (+ `OpImage` extraction), `OpImageQueryLod` (bounded spatial 1D/1DArray/2D/2DArray/3D/Cube/CubeArray and shadow forms with shared isotropic L-infinity or anisotropic minor-axis covariance footprint LOD math, 3D W-min, cube face projection, bias/minLod/maxLod and nearest-vs-linear rounding; flat-coordinate/multisampled/`maxAnisotropy > 8`/unsupported forms reject loudly), `OpVectorTimesScalar`, `imageCubeArray` feature metadata and cube/cube-array face-local gradient projection plus 3D W-gradient LOD selection; **G6.6r** supports `textureGrad` and nonzero/dynamic `textureLod` for 2D/array/cube/3D, with 3D shadow compare exercised through patched SPIR-V draws; legacy multi-mip RGBA8 UINT/SINT/A8B8G8R8 integer formats support nearest implicit/explicit LOD and fetch (non-legacy integer formats remain single-mip, MinLod clamps through the normal mip range); bounded 1D/1D-array/2D/2D-array/3D `OpImageFetch` constant/dynamic Lod lowers to TLD mip selection (`imm18=0x20|GPR`, signed per-lane i32 Lod, legacy Lod 0/omitted unchanged, out-of-range code-3 fault); texel-buffer/multisampled fetch Lod rejects loudly; bounded project-specific cube/cube-array integer `OpImageFetch` uses flattened `ivec3(layer,u,v)` with explicit i32 Lod via TLD selector 4; cube/cube-array explicit nonzero Dref Lod executes through `TEX.CUBE` synthesized gradients |
| AISA | `TEX` (filtered 2D sample, implicit LOD = bias), `TXL` (explicit F32 LOD in `ra+2`), `TLD` (unfiltered fetch; `imm18=0x20|GPR` selects a signed per-lane i32 mip in the existing bias slot, legacy `imm18=0` stays mip 0); `ra/ra+1` = (u,v) or (x,y), `rb` = constant-bank TEX descriptor offset, `rd..rd+3` = RGBA F32 (raw integer words for the AISA-only UINT/SINT formats) |

The TEX descriptor (48 bytes) is filled by the ICD for every
`combined image sampler` binding at
`0x900 + 48*slot`, where `slot = (const_bank_offset - 0x100)/16`:

| Offset | Field |
|---|---|
| `0x00` | `u64` device address of texel (0,0) / first block |
| `0x08` | `u32` width (1..4096) |
| `0x0c` | `u32` height (1..4096) |
| `0x10` | `u32` row pitch in bytes (BC: bytes per 4-row block line) |
| `0x14` | `u32` filter (0 nearest, 1 linear) |
| `0x18` | `u32` address mode U (0 clamp, 1 repeat, 2 mirrored repeat, 3 clamp-to-border) |
| `0x1c` | `u32` address mode V |
| `0x20` | `u32` format (0/1 RGBA8 UNORM/SRGB, 2/3 RGBA8 UINT/SINT, 4..11 BC1..BC5) |
| `0x24` | `u32`: low 16 bits mip count (0/1 = one level, up to 13), bit 15 backward-compatible partial-range arrayed/cube layer-stride mode, high 16 bits layer/face count (or base depth for volume descriptors) |
| `0x28` | `u32` bytes between mip levels (0 = packed ladder, else level i = base + i*stride; in bit-15 layer-stride mode, absolute full-image per-layer byte stride) |
| `0x2c` | `u32` flags: bit0 sRGB decode, bit1 trilinear, bits 2..3 border colour, bits 8..15 signed Q4.4 LOD bias |

Compressed formats decode to RGBA8 with the exact shared integer contract in
`src/backend/bc_decode.h` before filtering; level *i* uses
`ceil(width_i/4)*blockBytes` bytes per block line and `ceil(height_i/4)`
lines.  The `samplerAnisotropy` feature stays false,
`vkGetPhysicalDeviceFormatProperties` advertises
`SAMPLED_IMAGE_BIT | SAMPLED_IMAGE_FILTER_LINEAR_BIT` for RGBA8 and BC, and
format properties still report only what executes.

**Layout validation.** Sampling requires the image to be in
`VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL` (or `GENERAL`); the ICD validates
the tracked layout at draw/dispatch time and returns
`VK_ERROR_INITIALIZATION_FAILED` rather than reading stale memory.
`vkCmdCopyBufferToImage` requires a `TRANSFER_DST_OPTIMAL`/`GENERAL`
destination and `VK_IMAGE_USAGE_TRANSFER_DST_BIT`;
`vkCmdCopyImageToBuffer` requires a `TRANSFER_SRC_OPTIMAL`/`GENERAL` source and
`VK_IMAGE_USAGE_TRANSFER_SRC_BIT`.

**Limits.** No derivative-based LOD (the shader can compute `dFdx`/`dFdy`, but
the TMU still uses the descriptor/sampler bias), no Vulkan integer formats
(the AISA raw-kernel path implements UINT/SINT nearest fetch), no
cube/3D/array/multisample images, no separate-sampler arrays/YCbCr separate combinations, no depth compare, no
anisotropy, no ASTC.  sRGB is sampled/transfer only (no ROP encode) and is
decoded after 8-bit filtering, so bilinear sRGB edges are a documented
approximation.  The fragment shader receives the rasterizer's
perspective-correct UV; TEX only does the lookup.  A `vec4` `texture()`
becomes four TEX instructions (the compiler scalarises components), so the
interpreter cost is one lookup per component.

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

### Storage images (G5 compute increment + G5.xa/G5.xc + Batch-14 matrix + Batch-15 R2 + bounded 3D)

Compute shaders can read and write a **single-layer 2D storage image** or a
**bounded single-mip 3D storage image** with `imageLoad`, `imageStore` and
`imageSize` for seventeen formats:
`layout(rgba8/rgba8ui/rgba8i)` (RGBA8_UNORM/UINT/SINT),
`layout(r32ui/r32i/r32f)` (R32_UINT/SINT/SFLOAT),
`layout(rgba16f/rgba16ui/rgba16i)` (RGBA16F/UINT/SINT) and the narrow
storage-only group `layout(r8ui/r8i/r16ui/r16i/r16f/rg16ui/rg16i/rg16f)`
(R8/R16/RG16 UINT/SINT/SFLOAT).  The ICD accepts
`VK_DESCRIPTOR_TYPE_STORAGE_IMAGE` only for a 1×, `mipLevels=1`,
`arrayLayers=1` image created with `VK_IMAGE_USAGE_STORAGE_BIT` and bound in
`VK_IMAGE_LAYOUT_GENERAL`; storage-only formats (`R32_*`, `RGBA16F/UINT/SINT`
and the narrow R8/R16/RG16 group) accept only `STORAGE | TRANSFER_SRC |
TRANSFER_DST` with STORAGE required and restrict transitions to
`UNDEFINED`/`GENERAL`/transfer layouts, while RGBA8_UNORM/UINT/SINT are
dual-use and keep their sampled/colour/transfer paths.  Narrow images require
a 4-byte-multiple total byte size (odd tails reject loudly).  A sampler is forbidden on storage descriptors.  Pipeline creation
checks the shader uses the binding as a storage image; dispatch validation
checks format agreement, live layout GENERAL and rejects storage-vs-sampled
aliasing in one dispatch.

Bounded 3D storage images accept `OpTypeImage` `Dim=3D` (`image3D`/`uimage3D`/
`iimage3D`) with `ivec3` coordinates and `OpImageRead`/`OpImageWrite`/
`OpImageQuerySize` (3 components)/`OpImageQueryLevels` for the same seventeen
formats; the 32-byte descriptor's upper 32 bits of the flags word carry depth
(`STORAGE_IMAGE_DEPTH=0x1c`, zero for 1D/2D; layout and offsets unchanged),
and `VK_EXT_image_sliced_view_of_3d` applies sliceOffset/sliceCount to the
base and depth only when consumed as `STORAGE_IMAGE`. 3D texel pointers/
atomics and 3D storage descriptor arrays reject loudly.

There is no new instruction class: the compiler emits the constant-bank
storage descriptor offset, and the AISA backend turns `imageLoad` into
guarded predicated 32-bit `LDG` of `base + y*rowPitch + x*4` (or two 32-bit
words at +0/+4 with stride 8 for RGBA16 formats) and `imageStore` into
guarded 32-bit `STG`; 3D accesses add `z*(rowPitch*height)` with Z clamp and
OOB guards.  Batch-15 R2 narrow formats load with guarded
`LDG.U8/S8/U16/S16` and store through two guarded existing 32-bit global
`ATOM` AND/OR operations on the containing aligned word (disjoint lane byte
masks commute; no new ISA word).  RGBA8_UNORM expands bytes with `uitofp`/`fmul(1/255)`
and writes clamp → `×255` → `+0.5` → `F2I.U32`; R32_INT load returns
`(word,0,0,1)` and R32F returns `(float(word),+0,+0,1)`; packed RGBA8/RGBA16
integer lanes zero/sign-extend on load and pack low bits on store.  RGBA16F
widens each binary16 component exactly to binary32 and converts stores with
round-to-nearest-even, overflow to infinity and canonical quiet NaN (sign
preserved, payload 0x200), all through integer ALU (`CLZ`/shift/mask/select)
so the same words run on RefBackend and the RTL without an F2F unit.  Image
atomics are limited to R32_UINT (unsigned 32-bit ADD/MIN/MAX/AND/OR/XOR/EXCH/
CAS), R32_SINT (signed MIN/MAX plus ADD/SUB/AND/OR/XOR/EXCH/CAS and
acquire/release load/store) and scalar R32_SFLOAT (float32
add/min/max/exchange/load/store via a bounded CAS loop/ATOM.EXCH plus FPU
FADD/FMIN/FMAX; float16/float64/vector/sparse and packed-RGBA image atomics
reject loudly).  `imageSize` is an `LDC` of the descriptor's width/height.
Coordinates are clamped into the extent so the access never leaves the image;
out-of-range RGBA8/packed reads return zero, R32_INT reads zero bits
(substituting to `(0,0,0,1)`), R32F returns `(0,+0,+0,1)`, RGBA16F returns
four +0.0 bits, and out-of-range writes/atomics are discarded/return zero.
Fixed 2..32-element descriptor arrays select each descriptor field per lane
with bounded `LDC` + `SETP.EQ` + predicated `MOV`
(`@aurora.storage_image_*_array`); an out-of-range index selects a zero-extent
null descriptor (size zero, reads zero, writes discarded).  The RefBackend
and the RTL SimBackend execute the same words; the RTL differential requires
byte-identical 32×1 format/atomic/guard kernels and a 9,632-byte dump.

**G5.4 image descriptor arrays, robust buffer access and null descriptors.**
Sampled-image descriptor arrays (2..32 `sampler2D` elements) select a TEX
descriptor offset `base + index*48` with a trailing null fallback and require a
warp-uniform dynamic index; non-uniform sampled indexing remains false and
faults loudly.  Storage-image arrays support per-lane non-uniform indices.
Partial binding, variable descriptor count (last binding), update-after-bind
and `dstArrayElement` updates work for both image classes; null sampled
descriptors use a valid zero-filled 4 KiB page with sampled type/shape matching
the binding.  Core `robustBufferAccess` and `VK_EXT_robustness2`
`nullDescriptor` guard all storage-buffer scalar/64/128-bit loads, stores and
atomics with an all-or-nothing range check; out-of-range/null reads return
zero and writes/atomics are discarded or return zero, with scratch addresses
published in the constant bank and relocated by SimBackend.

**G5.4.2 runtime descriptor arrays and non-zero dynamic offsets.**
`OpTypeRuntimeArray` descriptor variables use the pipeline-layout
`descriptorCount` as their bounded length (1..32 storage/uniform buffers,
2..32 sampled/storage images); standalone compilation without a layout count
rejects loudly, and `spirv2aisa --binding-count SET:BINDING:COUNT`
supplies one.  Runtime arrays lower exactly like fixed arrays and compose with
image trailing null slots, partial binding, update-after-bind,
`dstArrayElement` and variable descriptor count (allocation 1..layoutCount;
elements beyond the effective count become null descriptors).
`VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC`/`UNIFORM_BUFFER_DYNAMIC`
fixed-count scalar or array bindings consume one dynamic offset per dynamic
descriptor in set/binding/array-element order; `vkCmdBindDescriptorSets`
checks the count and 16-byte alignment (a rejected bind leaves the previous
valid binding intact), and submission adds the offset to the descriptor base
and verifies `descriptor offset + dynamic offset + range <= buffer size`
before executing any shader.  Dynamic offsets are snapshotted with the command
and observe update-after-bind descriptor updates at submission.  Compute
uniform block shaders are supported read-only by Batch-15 R1 (std140/std430,
static/dynamic offsets, robust guards).

A SIMTCore fix latches the uniform TEX/TXL/TLD descriptor-bank address from
the active lane when the instruction issues, so blocks smaller than the
descriptor register index still select the intended descriptor; it adds no
pipeline cycle or ISA word.  Evidence: `robust_descriptor_host`/
`robust_descriptor_rtl` (ICD exact uint words, normalized image bytes,
byte-exact image readbacks, runtime-array/partial/variable/null/dynamic-offset
and update-after-bind cases on RefBackend and `aurora_sim`),
`spirv_compiler` (metadata + RefBackend runtime/robust cases and negative
rejection), `storage_images`/`storage_images_rtl` (exact byte comparison),
`llvm_compiler` (16×16 RefBackend copy, 3×3 out-of-range grid, OOB read zero,
plus R32_SINT/RGBA16F metadata/lowering)
and `sim_backend_unit` (1-D RTL copy).  Deferred and rejected loudly:
other storage texel formats (e.g. RGBA32F/RGBA32UI/RGBA8_SNORM), mipmapped/
arrayed/cube/multisample storage images, 3D storage descriptor arrays and
3D `OpImageTexelPointer`/image atomics, float/packed-RGBA/64-bit/16-byte
image atomics and image atomic flag ops (`OpImageTexelPointer` beyond
R32_UINT/R32_SINT), separate-sampler
arrays, 1-element image arrays, variable-count dynamic buffers, non-uniform
sampled arrays and sparse images (core `robustImageAccess` and
robustness2 `nullDescriptor`/`robustBufferAccess2`/`robustImageAccess2` guard
the bounded storage-image and null-descriptor paths).

### Multisample anti-aliasing (G6.5)

The host `RefBackend`/ICD implements fixed-pattern **4×/8× MSAA** for
render-pass colour and depth attachments.  `VkImageCreateInfo.samples` /
`VkAttachmentDescription.samples` accept 1×, 4× or 8×; `samples=2`/16× and
any other count are rejected with `VK_ERROR_FEATURE_NOT_PRESENT`.  A 4×/8×
image is attachment-only (no sampled/transfer usage).  The pipeline's
`rasterizationSamples` must match the render pass. `alphaToCoverageEnable`
and `alphaToOneEnable` are supported at 4×/8× (rejected with
`VK_ERROR_FEATURE_NOT_PRESENT` at 1×/other counts; `alphaToOne` is advertised
true). Alpha-to-coverage builds an ordered sample threshold mask from the
target-0 source alpha quantised to attachment 0's storage format: sample `s`
(0-based, lowest ids first) survives iff `a * N >= (s + 1) * amax`, then
intersects raster coverage, the pipeline sample mask and `gl_SampleMask`.
Alpha-to-one forces every active target's source alpha to its format maximum
(1.0) before blending/storage; with both flags coverage uses the original
alpha and the stored/blended alpha becomes 1.0. `sampleShadingEnable = VK_TRUE`
is supported at 4×/8× with `minSampleShading` in `(0, 1]`: the lowest
`max(1, ceil(minSampleShading * samples))` covered sample ids are shaded per
pixel (sample-position depth/varying interpolation and the
`gl_SampleID`/`gl_SamplePosition`/`gl_SampleMaskIn`/`gl_SampleMask` builtins)
and the first selected sample's result is replicated to the remaining covered
samples. G6.5i `Centroid`/`NoPerspective` inputs evaluate at the rounded
Q16.16 averaged covered-sample centroid (round-to-nearest, ties toward
+infinity; fully covered pixels equal the pixel centre; zero-covered pixels
are discarded) or at the selected sample position under sample shading;
`Flat` ignores centroid/sample, and a SPIR-V `Sample` input forces per-sample
shading. Bounded 4×/8× MSAA `dFdx`/`dFdy`/`fwidth` and implicit texture LOD
use forward differences of the unqualified interpolation plane at the
pixel-centre anchor (non-sample-shaded) or selected-sample anchor
(sample-shaded/fractional), helper-extrapolated outside the primitive;
centroid does not change the derivative plane, sample masks/alpha-to-coverage
gate writes only, and derivative-producing records defer early-Z to late-Z.
`minSampleShading <= 0`/`> 1`/NaN/infinity, 1× alpha-to-coverage/alpha-to-one,
derivatives of flat/non-input expressions, third/fourth non-flat locations and
point/line derivatives, and missing interpolation blocks/qualifiers are
rejected loudly (raw RTL faults 2). `alphaToOne` and
`sampleRateShading` are advertised true. `pSampleMask`, when supplied, masks
the fixed coverage bits; under fractional shading each record's alpha is
thresholded against the ordered mask, so replicated unshaded samples are
written only if their sample index is within the record's threshold mask.

| Piece | Implemented subset |
|---|---|
| Sample positions | Four or eight fixed positions per pixel, top-left origin: 4× `(3/8,1/8)`, `(7/8,3/8)`, `(1/8,5/8)`, `(5/8,7/8)` (`aurora::kRasterSamplePositions4`); 8× the standard `(9/16,5/16)`, `(7/16,11/16)`, `(13/16,9/16)`, `(5/16,3/16)`, `(3/16,13/16)`, `(1/16,7/16)`, `(11/16,15/16)`, `(15/16,1/16)` (`kRasterSamplePositions8`) |
| Image layout | Linear, sample-contiguous: sample `s` of pixel `(x,y)` is at `(x*N+s)` samples in the target format — 4 bytes/sample for RGBA8/RGB10A2/sRGB8_ALPHA8 and 8 bytes/sample for RGBA16 (`rowPitch = width*N*4` or `width*N*8`); depth is 4 bytes/sample for D32_SFLOAT/D24S8 (D32S8 stores an 8-byte `{float depth, u8 stencil}` record per sample, `rowPitch = width*N*8`). D24S8 packs depth bits 23:0 and stencil bits 31:24 per sample; D32S8 keeps per-sample depth plus separate N-byte-per-pixel stencil staging |
| Raster/FS | One edge test per sample. Without sample shading: one fragment per pixel with ≥1 covered sample, shaded once at the pixel centre (centroid inputs at the averaged covered-sample centroid), colour written to every covered sample. With `sampleShadingEnable = VK_TRUE` and `minSampleShading` in `(0, 1]`: one fragment per selected covered sample (`N = max(1, ceil(minSampleShading * samples))`, lowest N covered ids), sample-position depth/smooth/noperspective/centroid interpolation, sample-id/position/sample-mask builtins, per-sample ROP depth test/write and colour writes, and replication of the first selected sample to the remaining covered samples. Bounded 1×/4×/8× derivatives use the unqualified plane forward difference at the pixel-centre or selected-sample anchor (centroid does not change the derivative plane; helper extrapolation) |
| Stencil / clear | Per-sample 8-bit stencil on D24S8/D32S8 (all compare ops, pass/fail/depth-fail ops, read/write masks) and MSAA fast clear for 1..4 colour targets in any supported format and D24/D24S8/D32/D32S8 depth/stencil; render-pass, `vkCmdClear*Image` and dynamic-rendering clears use the ROP fast-clear on RTL |
| Alpha / coverage | `alphaToCoverageEnable`/`alphaToOneEnable` at 4×/8×: ordered target-0 alpha threshold mask `a*N >= (s+1)*amax` (RGBA8/sRGB8_ALPHA8 8-bit, RGB10A2 2-bit, RGBA16 16-bit), intersected with raster coverage, pipeline sample mask and `gl_SampleMask`; applied to every MRT target uniformly with target-0 alpha only. Under per-sample/fractional shading each record uses its own alpha; replicated unshaded bits and depth/colour updates follow the same intersection. `alphaToOneEnable` replaces each target's source alpha with its format maximum before blend/store (coverage still uses the original alpha when both are set) |
| Resolve | `VkSubpassDescription::pResolveAttachments` (1× matching format, after the colour/depth attachments) resolves at `vkCmdEndRenderPass` with per-colour `VK_ATTACHMENT_UNUSED` partial slots; dynamic rendering accepts per-attachment partial 1× AVERAGE/NONE colour resolves via `VkRenderingAttachmentInfo::resolveMode`/`resolveImageView`/`resolveImageLayout` (4×/8× source, 1× matching-format bound view, no source alias); `vkCmdResolveImage` performs the same full-image colour resolve. Every 1× colour texel is the exact per-field average `round((s0+...+sN-1)/N)` in the stored format: RGBA8/sRGB8_ALPHA8 average each stored 8-bit channel byte (sRGB stays encoded), RGB10A2 its 10:10:10:2 fields, RGBA16 its four 16-bit fields. `vkCreateRenderPass2` with `VkSubpassDescriptionDepthStencilResolve` and dynamic `pDepthAttachment`/`pStencilAttachment` resolve modes resolve depth/stencil into a 1× matching-format attachment (depth SAMPLE_ZERO/AVERAGE/MIN/MAX on the 24-bit depth quantization, stencil SAMPLE_ZERO/MIN/MAX on 8-bit storage; stencil AVERAGE is rejected); combined D24S8/D32S8 dynamic depth/stencil attachments require `pStencilAttachment` to reference the same non-arrayed 2D view/layout as `pDepthAttachment`, and when both dynamic aspects resolve they share one `resolveImageView`/layout. Uncovered samples keep the clear/load value; alpha-to-coverage only changes which samples are updated before resolve |
| Validation | Colour/depth sample counts must match; colour and depth/stencil resolves require 4×/8× attachments; RGBA16 is target 0 only at 4×/8× MSAA (1× mixed-width secondary targets are supported); resolve attachments must be 1× matching format/extent, bound, use the right usage and a supported non-UNDEFINED layout; dynamic colour resolve slots are independently AVERAGE or NONE and resolved colour views cannot alias a source; combined dynamic depth/stencil needs a matching stencil attachment view/layout and dual resolve aspects need one shared resolve view; framebuffer views must match the render-pass samples; `minSampleShading <= 0`/`> 1`/NaN/infinity, 1× alpha-to-coverage/alpha-to-one, derivatives of flat/third/host-interpolated inputs, point/line derivatives, unsupported resolve modes, mismatched/bad resolve attachments or stencil on D24/D32_SFLOAT are rejected loudly |

The 1× path is unchanged (one fragment per covered pixel centre, no resolve).
Limits: no 2×, fractional shading uses the deterministic lowest-N covered
subset (first selected result replicated), averaged centroid uses the
documented Q16.16 round-nearest covered-sample average rather than arbitrary
subsets, bounded 4×/8× derivatives use the unqualified-plane forward-difference
contract at the pixel-centre/selected-sample anchor, alpha-to-coverage/
alpha-to-one are bounded to the deterministic 4×/8× contract above, no
multisampled sampling or copies, no MSAA secondary 8/16-byte MRT target (1× mixed-width supported), no MSAA float blend/dual-source SRC1 float factors/RGBA32F logicOp, no >4
subpasses, no MSAA/multi-subpass input-attachment breadth beyond 1×
RGBA8_UNORM (`subpassInput` reads the current fragment pixel through `TLD`;
resolves only on the last subpass), no unsupported/backwards/zero/duplicate-
external subpass dependencies or dependency flags/stages/accesses outside the
bounded chain subset, no aliased framebuffer attachment storage (all attachment
slot aliases rejected), no dynamic-rendering secondary query/conditional/suspend-resume
inheritance beyond the bounded matching query/conditional inheritance
(per-subpass render-pass and dynamic-rendering secondary command buffers exist
under G6.9g/G6.9g.2/G6.9g.3), and
depth/stencil resolve is bounded to the render-pass depth/stencil resolve
attachment path and the dynamic depth/stencil/combined resolve contract
described above (core Vulkan has no depth/stencil `vkCmdResolveImage`).
Dynamic rendering supports the same bounded depth/stencil/combined resolve
contract plus per-attachment partial AVERAGE/NONE colour resolves and partial
render areas; unmatched slots/views, storage aliases, mismatched dual resolve
views and unsupported modes are rejected loudly. `gl_FragCoord` stays at the pixel centre;
`gl_SamplePosition` reports the sample offset.  The top-left rule applies to each fixed sample
position.  See
[`docs/05-vulkan.md` §5.2](../../docs/05-vulkan.md#52-4-msaa-g65) and
[`docs/13-real-gpu-roadmap.md` G6](../../docs/13-real-gpu-roadmap.md#g6--graphics-v2-on-the-rtl-path).

Exact commands and results:

```sh
ctest --test-dir build/vulkan -R 'msaa_pipeline|demo_msaa' -V
VK_ICD_FILENAMES=$PWD/build/vulkan/aurora_icd.x86_64.json \
  build/vulkan/aurora_vk_msaa_triangle build/vulkan
```

```
msaa: caps: colour/depth 4x+8x advertised, sampleRateShading true (minSampleShading in (0,1])
msaa: edge: interior=2048 exterior=1984 partial=64, pixel(32,32) samples=G,0,G,0 resolve=(0,128,0,255)
msaa: 1x comparison: green=2048 intermediate=0
msaa: 8x edge: resolved=(128,128,0,255), near samples 1,3,4,5; interior 31 green, 33 red
msaa: depth-resolve: edge depth samples = 0.250,0.750,0.250,0.750; resolved = 128,128,0; interior near=0.25 far=0.75
msaa: explicit vkCmdResolveImage matches the resolve attachment (16384 bytes)
msaa: validation: 2x/16x, 4x/8x sampled/transfer, sample mismatch and out-of-range minSampleShading rejected; fractional accepted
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

Limitations: depth attachments may be 1×/4×/8× (with the bounded render-pass/dynamic depth/stencil/combined D24S8/D32S8 resolve paths above on MSAA);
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
- not a cycle model: no caches, coalescing, latency, atomics, MMIO or real
  hardware timing.  The Python emulator (`sw/aurora_asm/emu.py`) remains the
  ISA golden model.  The legacy matrix units are documented under
  [Legacy](#legacy-out-of-product-scope).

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
- The RTL backend still compiles storage-buffer kernels in its 32-bit
  narrow-address mode, so kernels compiled for this backend set
  `CompileOptions::narrow_addresses`: dynamically indexed storage accesses and
  the vertex/fragment staging pointers use 32-bit arithmetic instead of
  `IMAD.WIDE`.  All simulator addresses fit in 32 bits, so this is
  exact for the image.
- Graphics (G6): `vkCmdDraw` for the triangle/cube subset runs the vertex
  shader, A20 rasterizer, fragment shader and ROP on the RTL (four simulator
  passes).  The host does only the fixed-function work the A20 lacks (input
  assembly, perspective-correct varying/depth interpolation, float→RGBA8,
  D32↔24-bit depth); primitive assembly, clipping, culling, the viewport
  transform, top-left coverage and scissor are RTL.  Supported: one RGB8A8
  colour attachment, `D32_SFLOAT` depth with
  `LESS`/`LESS_OR_EQUAL`/`ALWAYS`/`NEVER`, replace blend, write mask, static
  viewport/scissor, cull, 1..128 × 1..128 framebuffers.  Anything outside that
  fails loudly — there is no host-rasterizer fallback.  See
  [`docs/vulkan-rtl-backend.md §5`](../../docs/vulkan-rtl-backend.md#5-graphics-on-the-rtl-g6).
- Sampled images (`TEX`/`TLD`) are **host-RefBackend only**: the A20 has no
  TMU, so `vkCreateGraphicsPipelines` rejects a graphics pipeline whose shader
  binds a sampled image when `AURORA_VK_BACKEND=sim` is selected.
- bounded 3-D dispatch: each grid axis ≤65535 with total workgroups ≤2^32-1
  in x-fastest order, each block axis ≤128 with total ≤128 threads, ≤32 KiB
  shared memory, no 64/128-bit memory
  accesses and no per-access bounds checking.
- Slow by design: ≈1.5–2 × 10^3 RTL cycles/s on the reference `-O0` build
  plus a 256 MiB image round trip per pass (vecadd ≈19.4k cycles / ≈13 s,
  saxpy ≈46k cycles / ≈28 s, 64×64 triangle ≈80k cycles over 4 passes / ≈164 s,
  64×64 cube ≈394 s in one CTest run).  The wall time is build-dependent.
- The legacy matrix/AI feature tests are **not** validated on this backend:
  the RTL build has no `F2F.F16`/`FADD.F16`/`FMUL.F16` units, so the FP16
  path is RefBackend-only. Use the default RefBackend for those legacy tests;
  they are outside the product RTL matrix.

Exact mapping, environment variables, build targets, cycle measurements and
failure diagnostics are in
[`docs/vulkan-rtl-backend.md`](../../docs/vulkan-rtl-backend.md).

## ICD coverage and known gaps

Implemented Vulkan 1.3 core commands: instance/device creation and queries,
Vulkan 1.1+ `*Properties2`/`*Features2` queries, memory/buffer objects,
descriptor set layouts/pools/sets and updates, pipeline layouts, compute
pipelines, pipeline cache (empty), command pools/buffers and the compute
command path, fences, semaphores, events, `vkDeviceWaitIdle`, plus the graphics
subset: 2D linear RGBA8 images/image views, render passes/framebuffers with 1–4
colour attachments, an optional shared D32/D24S8/D32S8 depth/stencil attachment
and optional 1× colour and depth/stencil resolve attachments (1× or fixed-pattern
4×/8× samples), graphics pipelines (vertex + fragment SPIR-V, static
viewport/scissor, triangle list), combined image samplers and a sampled RGBA8
texture unit (`TEX`/`TLD`), `vkCmdClearColorImage`,
`vkCmdBindVertexBuffers`, `vkCmdDraw`, `vkCmdCopyImageToBuffer`,
`vkCmdCopyBufferToImage`, `vkCmdResolveImage` (4×→1× colour), validated
no-op image layout transitions, Vulkan 1.3 dynamic rendering
(`vkCmdBeginRendering`/`vkCmdEndRendering` with partial render areas,
1–4 colour attachments + optional shared D32/D24S8/D32S8 depth/stencil,
per-attachment clear/load/store, per-attachment 1× AVERAGE/NONE colour
resolves, bounded depth/stencil resolve with one shared view for dual aspects
and 4x/8x MSAA MRT; unmatched/aliased resolves and unsupported resolve modes
rejected), and query pools: timestamps (`vkCreateQueryPool`/`vkDestroyQueryPool`,
`vkResetQueryPool`/`vkCmdResetQueryPool`, `vkCmdWriteTimestamp`,
`vkGetQueryPoolResults` with 32/64-bit values and availability) and bounded
occlusion queries (`VK_QUERY_TYPE_OCCLUSION`, `vkCmdBeginQuery`/
`vkCmdEndQuery` inside/outside render passes without crossing them,
`VK_QUERY_CONTROL_PRECISE_BIT`, multi-draw accumulation, exact passed
fragment/sample counts including MSAA 4x/8x and early-Z/Hi-Z exclusion). On
the simulator a timestamp is a CP `TIMESTAMP` write, while occlusion
begin/end are CP `QUERY_BEGIN`/`QUERY_END` commands and the final ROP adds
the count to the 64-bit device result with carry; RefBackend uses its exact
host counter. `VK_EXT_conditional_rendering` adds 32-bit predicate conditional
rendering (`vkCmdBegin/EndConditionalRenderingEXT`, inverted bit), with CP
`COND_BEGIN`/`COND_END` skipping draws/dispatches on the RTL path and device
memory predicate evaluation on both backends; `vkCmdCopyQueryPoolResults`
copies query results into a device buffer so a previous occlusion query can
gate a later draw. Queue family 0 reports `timestampValidBits=64` and
`timestampComputeAndGraphics=TRUE`; `timestampPeriod` is 1.0 (one
nanosecond per tick, the nominal 1 GHz model clock), and
`occlusionQueryPrecise` is advertised.

Deliberately unsupported (returns an error + log): image ConstOffsets/Sample
operands, unsupported offset/projection shapes,
texel-buffer/multisampled `OpImageFetch` Lod
and non-legacy single-mip integer multi-mip use, Vulkan ASTC HDR/SFLOAT formats, unexposed footprint IDs 60..63,
dual-plane four-partition/over-18-endpoint ASTC blocks, non-block-aligned/
misaligned compressed copies, compressed 3D BC volumes, raw cube compare+TXL
(non-cube compare TXL is supported; cube explicit Lod uses `TEX.CUBE`), 2×/16× MSAA, multisampled sampling/copies, separate
image+sampler objects, multiple
samplers per shader, buffer views, optimal/mutable images, image formats other than
R8G8B8A8_UNORM/SRGB and D32_SFLOAT, more than four colour attachments or more
than one depth attachment, more than four subpasses, MSAA/non-RGBA8/non-earlier/
overlapping input attachments (1× RGBA8_UNORM input attachments are
implemented for multi-subpass render passes), aliased attachment storage across
framebuffer slots, unsupported subpass dependency flags/stages/accesses or
external-to-external/backwards/base-invalid edges, stencil (and D24S8/D32FS8), depth
bounds/bias/clamp, blending, dynamic state, instancing,
geometry/tessellation stages, storage-image formats outside the
seventeen-format matrix (e.g. RGBA32F/RGBA8_SNORM), mipmapped/arrayed/cube
storage images and 3D storage arrays/atomics, float16/float64/vector/16-byte image atomics, sparse binding,
specialization-info overrides, separate-sampler arrays, 1-element image descriptor arrays,
variable-count dynamic buffers, non-uniform sampled-image descriptor arrays,
uniform/storage texel buffers,
pipeline-statistics query pools (creation is rejected loudly because no
bounded statistics counter exists; occlusion pools are implemented),
64-bit/compare-op conditional predicates, `vkCmdWriteTimestamp2`/
`vkCmdWaitEvents2`, unsupported multi-subpass dependency/preserve/input forms,
mismatched dynamic-rendering secondary query/conditional/suspend-resume
inheritance (matching query/conditional inheritance and per-subpass
render-pass/dynamic-rendering secondary command buffers are implemented in the
render-pass row above), secondary
queries/copies/dispatch/clears/barriers/
timestamps/conditional commands, unmatched/unsupported resolve modes,
storage aliases, mismatched resolve views, combined depth/stencil without a
matching stencil attachment or invalid render areas, and queue-family ownership transfers.  Descriptor arrays are limited to bounded 1..32 storage/uniform-buffer and
2..32 sampled/storage-image arrays, fixed or runtime-sized with a layout
`descriptorCount`; separate-sampler arrays and variable-count dynamic buffers
stay rejected.  Compute uniform block shaders are supported read-only
(Batch-15 R1; storage/uniform dynamic offsets execute on both backends).  Buffer device address is
implemented on both the host RefBackend and the bounded RTL SimBackend compute
path (G5.xb): the extension and `bufferDeviceAddress` feature are advertised,
queries/pipelines are gated on the enabled feature, and the RTL path uses
deterministic image addresses plus compiler range/alignment guards.  Unsupported
BDA forms (non-Physical pointer phis, floating-point/16-byte atomics, illegal
barrier scope/semantics, graphics BDA)
are rejected loudly with `VK_ERROR_FEATURE_NOT_PRESENT` or an explicit compiler
diagnostic; see `docs/05-vulkan.md` §5.4 and `docs/vulkan-rtl-backend.md` §2–§3.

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
  it) with a 10 s safety cap.  On the RTL SimBackend a timeline queue signal is
  committed through the CP `FENCE` sequence; the host RefBackend has no
  device-side fence engine and publishes when the synchronous submission
  retires.
- No performance work: every dispatch is interpreted workgroup by workgroup.
  The API/GPU trace measures this honestly; nothing is cached or reordered.
- Graphics has one depth attachment (`D32_SFLOAT`), fixed-pattern 4×/8× MSAA
  on the host backend and one sampled texture, but no blending, top-left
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
| `demos/aurora_icd.x86_64.json.in` | ICD manifest template (paths substituted by CMake) |
| `tests/` | C++ tests (including `test_graphics.cpp`, `test_msaa.cpp`, `test_textures.cpp`, `test_sim_backend.cpp`), shared-memory/texture shaders, `test_api_trace.py`, `test_textured_cube.py`, `test_msaa_demo.py`, `run_graphics_rtl.py`, negative-case script, `run_sim.sh` RTL driver |
| `scripts/fetch-vulkan.sh` | pinned toolchain acquisition |
| `../../docs/vulkan-rtl-backend.md` | RTL backend mapping, limits, performance and tests |

## Legacy, out of product scope

The accelerator path is retained as unmaintained regression history. It is not
part of the product Vulkan subset, roadmap or claims. The implementation may be
removed in a later cleanup.

### Legacy product-boundary note

`VK_KHR_cooperative_matrix` is **not advertised** or accepted by the ICD:
extension enumeration, feature/property queries and entry-point lookup hide
it, and device creation rejects the extension or feature request. The legacy
RefBackend compiler lowering for 16×16×16 Subgroup tiles to two
`MMA.M16N8K16` ops per tile remains as unmaintained regression history only
(`saturatingAccumulation = VK_FALSE`; M=N=K=16, Subgroup scope, a
32-invocation workgroup, A/B `SINT8` with `SINT32` C/Result or A/B `FLOAT16`
with `FLOAT32` C/Result). FP16 uses the RefBackend `MMA.M16N8K16.F16` model
and is functional emulation (the RTL `MMAUnit` faults on FP16). There is no
cooperative matrix2, tensor-load, broadcast/reduce/transpose or conversion
support and no RTL `SimBackend` product path.

### Legacy lowering (`VK_KHR_cooperative_matrix`)

| Step | Implementation |
|---|---|
| Value storage | each cooperative matrix value is a 1 KiB per-workgroup shared-memory tile (row-major, one 32-bit slot per element; INT8 bytes are staged zero-extended) |
| Staging | `OpCooperativeMatrixLoadKHR`/`StoreKHR` move the 256 elements between global memory and the tile: each of the 32 lanes owns 8 elements, computes the `(row,col)` address from the RowMajor/ColumnMajor layout and constant stride, and uses scalar `LDG`/`STG` plus `LDS`/`STS` |
| Inner loop | `OpCooperativeMatrixMulAddKHR` packs the lane's tile elements into the lane-linear fragment ABI of [`docs/mma.md`](../../docs/mma.md) (lane `l` owns row `l/2`; 8 INT8 bytes or 8 FP16 halves of A, 4 values of each B/C 8-wide N tile), issues **two** `MMA.M16N8K16` (INT8) or two `MMA.M16N8K16.F16` (FP16) instructions, and writes the 16×8 D fragments back to the staging tile |
| Shapes | A is 16×16, B is 16×16, C/result are 16×16; the two MMAs cover the N=8 sub-tiles. K=16 is the AISA MMA reduction width |
| Encoding | no new opcode: the existing class-6 `MMA.M16N8K16`/`.F16` encodings from `sw/aurora_asm/mma.py` are emitted; `make_mma()` and the class-6 decoder were added to the C++ encoder and cross-checked against `isa.py` in `test_aisa`, and the RefBackend gained the execution units |

**Silicon status.** INT8 `MMA.M16N8K16` is the same path implemented by the
synthesizable RTL `MMAUnit` ([`docs/mma.md` §7](../../docs/mma.md)). FP16
`MMA.M16N8K16.F16` is assembler/emulator-only today: the RTL decodes it and
raises a clean illegal-instruction fault. The FP16 entry is therefore
**functional emulation** on the RefBackend, not a silicon claim. The work still
needed for FP16 is an RTL FP16 MMA datapath, wider-K encodings and the hardware
fragment-load path (`LDSM`/`WMMA.LOAD`).

**Measured cost (legacy).** For the 64×64×64 demo (16 workgroups, 4 K-steps,
8 MMA instructions per workgroup, 0.524 M MACs per dispatch) the lowering
retires **18384** RefBackend instructions and takes **~11.3 ms** median on the
interpreter; the scalar MAC expansion this replaced retired **40336**
instructions and took **~22.1 ms**. These are interpreter measurements, not
hardware projections.

### Legacy demos and tests

The legacy LLM GEMV demo enables its extra extensions and runs through the
loader; the cooperative-matrix GEMM demo is retained for compiler history and
skips with status 77 because the ICD does not expose
`VK_KHR_cooperative_matrix` or `vulkanMemoryModel`:

```sh
VK_ICD_FILENAMES=$PWD/build/vulkan/aurora_icd.x86_64.json \
  build/vulkan/aurora_vk_llm build/vulkan/shaders/gemv_int8.spv \
                              build/vulkan/shaders/gemv_fp16.spv
VK_ICD_FILENAMES=$PWD/build/vulkan/aurora_icd.x86_64.json \
  build/vulkan/aurora_vk_gemm build/vulkan/shaders/coopmat_gemm_int8.spv \
                               build/vulkan/shaders/coopmat_gemm_fp16.spv
```

The recorded outputs are 1024×128 INT8 and FP16 GEMV (max abs err 0) and
64×64×64 INT8/FP16 cooperative-matrix GEMM (max abs err 0); the RefBackend
latencies are ~20.2 ms/~53.6 ms (GEMV) and ~11.3 ms/~12.9 ms (GEMM). The
throughput figures are interpreter measurements, not hardware projections.

- `llm_extensions` (`test_extensions`) checks the advertised extension
  feature/property queries, the absence and rejection of
  `VK_KHR_cooperative_matrix`, `vkCreateDevice`, timeline wait/signal and
  `vkQueueSubmit2`.
- `coopmat_lowering` (`test_coopmat`) compiles and runs the INT8/FP16
  64×64×64 GEMM kernels against CPU references, executes `MMA.M16N8K16` and
  `MMA.M16N8K16.F16` against the fragment golden model, and checks rejection
  of 32×32 shapes, non-Subgroup workgroup sizes, FP32 components and
  over-large strides.
- `demo_llm` runs the GEMV demo through the loader; `demo_coopmat` skips with
  status 77 at the removed cooperative-matrix/missing memory-model boundary.
- `spirv_compiler` also compiles the `llm_features` kernel; `llvm_compiler`
  also compiles the three LLM kernels and both cooperative-matrix GEMMs.
- Source paths are `demos/llm/` (GEMV and GEMM shaders plus `gemm_demo.cpp`),
  `tests/test_extensions.cpp`, `tests/test_coopmat.cpp` and the
  `tests/shaders/llm_features.comp`/`gemv_*`/`coopmat_gemm_*` shaders.
