# Aurora GPU — Vulkan 1.3 Subset
Status: **a bring-up Vulkan 1.3 compute + headless graphics subset exists** in
`sw/vulkan/`: `libvulkan_aurora.so`, an ICD manifest, the LLVM-based SPIR-V→AISA compiler,
a bit-accurate AISA reference backend, a software rasterizer and a depth-testing
ROP for the fixed-function graphics stages. It is tested through the system
Vulkan loader (22 CTest entries with 5 RTL tests skipped when `aurora_sim` is
absent; vecadd + saxpy + triangle + depth-tested cube + LLM GEMV + cooperative
matrix GEMM demos, plus compute **and a 64×64 triangle/cube graphics slice** on
the Verilator RTL model when `aurora_sim` is available). The graphics subset is
one linear RGBA8 colour attachment plus an optional linear D32_SFLOAT depth
attachment, triangle list, replace blend, depth test/write; samplers, storage
images, blending beyond replace, multisampling and conformance remain open.

The LLM-oriented subset is implemented and advertised only where it executes:
FP16 (shaderFloat16) and INT8 arithmetic, 16/8-bit storage buffers, packed
INT8 dot products (`OpSDot`/`OpUDot` and saturating variants),
`VK_KHR_cooperative_matrix` (16x16x16, Subgroup scope; INT8->INT32 on the AISA
`MMA.M16N8K16` path and FP16->FP32 functional emulation on
`MMA.M16N8K16.F16`), timeline semaphores and `synchronization2`. Descriptor
indexing and buffer device address are **not** advertised; their feature
queries report false. `AURORA_VK_TRACE` writes an API/GPU Chrome trace with a
`tools/perf/aurora_api_trace.py` summary. See
[`../sw/vulkan/README.md`](../sw/vulkan/README.md#llm-extensions-and-feature-matrix)
for the exact extension matrix and emulation limits. Unsupported work fails at
creation time; silent fallbacks are bugs.

**Production note.** This is a **bring-up subset with no CTS run**. The
production target is the Vulkan 1.3 core subset plus only the standard
extensions selected in
[D14](13-real-gpu-roadmap.md#d14--software-vulkan-13-core-subset--standard-extensions-cts-subset);
an extension is advertised only when the RTL path executes it. Cooperative
matrix, graphics v2 and LLM are G5/G6 in
[`13-real-gpu-roadmap.md`](13-real-gpu-roadmap.md#4-phased-roadmap-g0g8--execution-plan);
the CTS, validation-layer and end-to-end evidence required for them is V5 in
[`14-verification-plan.md`](14-verification-plan.md).

`AURORA_VK_BACKEND=sim` executes compute dispatches on the RTL simulator
(`build/obj_dir/aurora_sim`) through the same ICD instead of the host
`RefBackend`.  Since G6 the same backend also lowers `vkCmdDraw` to the A20
rasterizer, AISA vertex/fragment stages and the ROP for a documented
triangle/cube subset (64×64 demos, depth test, culling, static viewport/
scissor); anything outside that subset fails loudly rather than falling back
to the host rasterizer.  The memory mapping, RTL instruction limits, the exact
graphics subset and measured cycle counts are in
[`vulkan-rtl-backend.md`](vulkan-rtl-backend.md) (§5).

## 1. Status
| Area | Current | Target |
|---|---|---|
| Loader / ICD | Implemented, ICD interface v5; loader-enumerated | keep |
| Instance / device / queue | One device, one compute+transfer queue | Vulkan 1.3 device |
| Memory, buffers, images | One host-visible 256 MiB heap, buffers/map, 2D linear RGBA8 images | BO-backed, tiling, more formats |
| Command buffers, pipelines, descriptors | Compute subset (storage/uniform buffers, push constants) + graphics subset (vertex/fragment pipelines, static state) | Full subset below |
| Render pass / graphics | Colour + optional D32 depth attachment, depth test/write; host reference rasterizer/RefBackend shaders, and (G6) the same `vkCmdDraw` on the RTL rasterizer + AISA stages + ROP for the triangle/cube subset | blending, MSAA, quads/lines, textures, early-Z |
| Fences, semaphores | Synchronous submit, fence/event objects | Ring fence sequences + IRQ |
| SPIR-V | LLVM pipeline: compute with OpPhi/loops/barriers, fp16/int8/dot, cooperative matrix; vertex/fragment staging subset | wider SPIR-V 1.3 (images, matrices, helper functions) |
| CTS | Not started | No conformance claim |

## 2. Exposed subset
Vulkan 1.3 core, one physical device, one queue family
(`GRAPHICS | COMPUTE | TRANSFER`), one queue. No surface/swapchain initially:
rendering targets an application image, read back through a host-visible BO. No
sparse resources, multiview, tessellation, geometry, ray tracing, video, or
display engine.

| Limit | v1 target | Basis |
|---|---|---|
| `maxComputeWorkGroupInvocations` | 128 | AISA CTA is 1–128 threads |
| `maxComputeWorkGroupSize` | `128,1,1` | 1-D blocks in v1 |
| `maxComputeWorkGroupCount` | `65535,65535,65535` | 16-bit grid register |
| `maxComputeSharedMemorySize` | 32768 | `smemBytes` |
| `maxImageDimension2D` | 4096 | linear images, no tiling |
| `maxFramebufferWidth/Height` | 4096 | rasterizer target |
| `maxMemoryAllocationCount` | 4096 | driver limit |
| `maxStorageBufferRange` | 256 MiB | device window |

Core `VkPhysicalDeviceFeatures` are all false: the ICD implements no optional
core feature (`geometryShader`, `tessellationShader`, `sparseBinding`,
`shaderFloat64`, `shaderInt64`, `shaderInt16`, `imageCubeArray`,
`sampleRateShading`, `dualSrcBlend`, `logicOp`, `depthClamp`,
`samplerAnisotropy`, `occlusionQueryPrecise`, robust buffer access and
vertex/fragment stage atomics/stores all report false).  The implemented LLM
features are advertised through extension structures instead -- see the
extension matrix in [`../sw/vulkan/README.md`](../sw/vulkan/README.md#llm-extensions-and-feature-matrix).

Formats implemented by `sw/vulkan` v1: `R8G8B8A8_UNORM` for linear 2D colour
images, `D32_SFLOAT` for linear 2D depth images and `R32_SFLOAT`,
`R32G32_SFLOAT`, `R32G32B32_SFLOAT`, `R32G32B32A32_SFLOAT` for vertex
attributes. The target list (`R8G8B8A8_UNORM/SRGB`, `B8G8R8A8_UNORM/SRGB`,
`R8_UNORM`, `D24S8`) remains for the BO-backed implementation; D24S8/D16 are
explicitly rejected today.
`vkGetPhysicalDeviceFormatProperties` reports only implemented bits. An
unsupported format/image returns `VK_ERROR_FORMAT_NOT_SUPPORTED`; an
unsupported feature returns `VK_ERROR_FEATURE_NOT_PRESENT`; an unknown
extension returns `VK_ERROR_EXTENSION_NOT_PRESENT`. There is no "nearest
supported" substitution.

## 3. Loader / ICD discovery
`libvulkan_aurora.so` exports:

```c
VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
vk_icdGetInstanceProcAddr(VkInstance instance, const char *pName);
VKAPI_ATTR VkResult VKAPI_CALL
vk_icdNegotiateLoaderICDInterfaceVersion(uint32_t *pVersion); /* 5 */
```

Install `aurora_icd.json` under `/usr/share/vulkan/icd.d/`:

```json
{ "file_format_version": "1.0.0",
  "ICD": { "library_path": "libvulkan_aurora.so", "api_version": "1.3.0" } }
```

Tests use `VK_ICD_FILENAMES=/path/to/aurora_icd.json`; the Khronos loader is
external and not vendored. `vkEnumerateInstanceVersion` returns 1.3.x,
`apiVersion = 1.3.0`, `deviceType = VK_PHYSICAL_DEVICE_TYPE_OTHER`.

## 4. SPIR-V → LLVM IR → AISA lowering plan
The compiler is the LLVM pipeline documented in
[`12-llvm-compiler.md`](12-llvm-compiler.md); there is no other lowering.

1. Parse `OpEntryPoint` (GLCompute/Vertex/Fragment), `OpExecutionMode
   LocalSize`, capabilities and decorations in the in-tree front-end
   (`sw/vulkan/llvm/spirv_to_llvm.cpp`).
2. Reject capabilities/opcodes outside the subset at pipeline creation.
3. Emit scalarised LLVM IR: `Private`/`Function` → `alloca`; `Workgroup` →
   `@aurora.shared`; `StorageBuffer` → `@aurora.buffer`; `PushConstant` →
   `@aurora.push_*`; graphics `Input`/`Output` → `@aurora.stage_in/out` with
   the canonical staging offsets.  Vectors are split into scalar components
   because one AISA GPR holds one 32-bit value.
4. Run LLVM 18 `opt` (`verify,mem2reg,instcombine,simplifycfg`).  AISA v1 has
   no divergence/reconvergence: structured `if`/`loop` is accepted but a
   provably non-uniform branch can be rejected with
   `CompileOptions::reject_non_uniform_branches`; the runtime still faults on a
   divergent warp branch.
5. Lower LLVM IR to AISA (`sw/vulkan/llvm/llvm_ir_to_aisa.cpp`): builtins from
   `TID/CTAID/NTID/NCTAID`, address pairs from the constant bank, `LDS/STS` for
   workgroup memory, `BAR.SYNC` for barriers, `MMA.M16N8K16` for cooperative
   matrix, `LDG`/`STG` for staging and buffers.
6. Emit AISA plus the existing `CompileResult` metadata (bindings, local size,
   `smem_bytes`, `GraphicsInfo`).

## 5. Descriptors and pipeline layout
Descriptor sets flatten into a device-resident table; each binding is
`{ uint64_t addr; uint32_t size; uint16_t type; uint16_t flags; }` (16 bytes).
Push constants start at constant-bank offset `0x100`; descriptor-table base
pointers follow. Uniform buffers lower to `LDC`; storage buffers to 64-bit
addresses in the constant bank plus `LDG`/`STG`; combined image samplers to
`TEX` only after the texture unit exists, otherwise that binding type fails at
`vkCreateDescriptorSetLayout`. The constant bank is capped at 64 KiB
(`docs/01-isa.md §12`).

## 6. Render-pass mapping
Implemented by `sw/vulkan` for one colour attachment plus an optional
`D32_SFLOAT` depth attachment and one subpass (the `Aurora` column names the
equivalent hardware stage; the reference backend executes it in software).

| Vulkan | Aurora |
|---|---|
| Colour attachment image | linear/2D RGBA8 image BO |
| Depth attachment image | linear/2D D32_SFLOAT image BO |
| `loadOp = CLEAR` (colour) | CP `FILL` with `pClearValues[0]` before the draw |
| `loadOp = CLEAR` (depth) | CP `FILL` with `pClearValues[1].depthStencil.depth`, default 1.0 |
| `loadOp = LOAD` | preserve image contents |
| `storeOp = STORE` | ROP writes colour/depth |
| Subpass | `DRAW` command range |
| Subpass dependency | `FENCE` / `MEMBAR.GPU` |
| Cull/front-face/depth/blend state | `aurora_draw_desc` fields |
| Vertex / fragment stage | VS dispatch / FS dispatch |

Supported graphics matrix (verified by `graphics_pipeline` + `demo_triangle` +
`demo_cube`):

| Area | Supported | Gaps |
|---|---|---|
| Images | 2D, linear, RGBA8 UNORM colour (attachment/transfer) and D32_SFLOAT depth (depth attachment only), 1 mip/layer/sample, device-local + host-visible | optimal tiling, sRGB/BGRA/float colour formats, D24S8/D16, mips, arrays, cubemaps, MSAA |
| Render pass | 1 colour attachment + optional D32 depth attachment (index 1), `CLEAR`/`LOAD`/`DONT_CARE`, `STORE`/`DONT_CARE`, 1 subpass, external/self dependencies accepted | >1 colour attachment, multiple subpasses, stencil, resolve, multiview |
| Pipeline | vertex + fragment SPIR-V → AISA, float vertex attributes (1–4 comps, locations 0–15, per-vertex bindings), static viewport/scissor, `TRIANGLE_LIST`, cull none/front/back, depth test/write (all 8 compare ops on the host backend; `LESS`/`LESS_OR_EQUAL`/`ALWAYS`/`NEVER` on the RTL backend), push constants (offset 0), replace blend + colour mask | instancing, indexed draws, dynamic state, geometry/tessellation, blending, depth bounds/bias/clamp, stencil, wide lines |
| Shading | straight-line/uniformly-branched vertex & fragment subset, `gl_Position`, `VertexIndex`, location varyings, perspective-correct interpolation | `FragCoord`, flat/integer varyings, clip/cull distance, sampling |
| Readback | `vkCmdCopyImageToBuffer`, `vkCmdCopyBufferToImage`, mapped image memory | image↔image copies, blits |

The rasterizer does near-plane clipping, perspective divide, viewport transform,
backface culling, edge-function coverage, perspective-correct varying
interpolation and NDC-z depth interpolation (`z_ndc = z_clip / w`, mapped
through `minDepth..maxDepth`).  It has no top-left fill rule (a shared edge may
be generated twice; with a depth attachment the strict compare rejects the
duplicate, otherwise the writes are identical for the single supported colour
attachment).  There is no far-plane clip: when a depth attachment is present,
fragments whose final depth is outside `[0, 1]` are dropped instead of clipped.
The ROP performs the depth compare/write after fragment shading (no early-Z).

The stages follow `docs/02-architecture.md §3` (VS, primitive assembly,
rasterization, FS, ROP), with the deviations stated above: the current ICD
rasterizer has no top-left rule, no early-Z (the ROP tests after shading) and
no far-plane clip. MSAA is later; v1 render passes use `sampleCount = 1`.

### RTL graphics path (G6)

With `AURORA_VK_BACKEND=sim`, `vkCmdDraw` for the subset above runs the vertex
shader, the A20 rasterizer, the fragment shader and the ROP on the RTL model.
The host performs only the fixed-function work the A20 does not implement
(input assembly, clip→screen 16.16, culling, scissor, perspective-correct
varying interpolation, float colour packing, D32↔24-bit depth).  The
`demo_triangle_rtl` and `demo_cube_rtl` CTests run each demo through the loader
at 64×64 with both backends and compare the images pixel for pixel; the cube
demo additionally checks its CPU reference coverage, face colours, hidden-face
rejection and depth buffer.  The exact subset, the four simulator passes per
draw, the loud-failure table, measured cycles and the limitations (no MSAA,
textures, geometry, early-Z, far-plane clip or top-left rule; 128×128 maximum
framebuffer; 24-bit RTL depth) are in
[`vulkan-rtl-backend.md §5`](vulkan-rtl-backend.md#5-graphics-on-the-rtl-g6).

The raw A20 pipeline (no ICD) remains available for stage-level checks:
`PYTHONPATH=sw python3 tests/graphics/run_triangle.py --sim build/obj_dir/aurora_sim`
and `run_cube.py` emit their own scripts, compare every pixel against the
rasterizer/ROP models and exercise the RTL ABI directly.

## 7. Synchronization mapping
| Vulkan | Aurora |
|---|---|
| `VkFence` | CP `FENCE` + `FENCE_ACK` / IRQ |
| `VkSemaphore` (binary) | ordered `FENCE`/`WAIT` pair; one queue |
| Timeline semaphore | 64-bit fence sequence |
| `vkCmdPipelineBarrier` | `MEMBAR.GPU` (+ `CCTL` for aliasing) |
| `VkQueryPool` timestamp | CP `TIMESTAMP` writes 64-bit ns |
| `vkDeviceWaitIdle` | wait for all outstanding sequences |

## 8. Code sketches
Headless triangle:

```c
VkApplicationInfo app = { .sType=VK_STRUCTURE_TYPE_APPLICATION_INFO,
                          .apiVersion=VK_API_VERSION_1_3 };
VkInstanceCreateInfo ici = { .sType=VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
                             .pApplicationInfo=&app };
vkCreateInstance(&ici, NULL, &inst);
vkEnumeratePhysicalDevices(inst, &n, &phys);       /* exactly one */
vkCreateDevice(phys, &dci, NULL, &dev);             /* one graphics+compute queue */
vkCmdBeginRenderPass(cmd, &rp_begin, VK_SUBPASS_CONTENTS_INLINE);
vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
vkCmdDraw(cmd, 3, 1, 0, 0);
vkCmdEndRenderPass(cmd);
vkQueueSubmit(q, 1, &submit, fence);
vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX);
/* read back the color image's host-visible BO */
```

Compute dispatch:

```c
vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, comp);
vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                        layout, 0, 1, &set, 0, NULL);
vkCmdDispatch(cmd, 64, 1, 1);                       /* 64 groups of 32 */
vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                     VK_PIPELINE_STAGE_HOST_BIT, 0, 0, NULL, 0, NULL, 0, NULL);
```

## 9. Conformance roadmap
0. ICD enumerates; `vkCreateDevice` succeeds; validation layers clean.
1. Compute without descriptors; `vkCmdDispatch`; readback matches the emulator.
2. Descriptors, storage/uniform buffers, push constants, timestamps.
3. Headless triangle: VS + raster + FS + ROP — **done** for the reference
   backend (`demo_triangle`, vertex-colour corners, PNG output); depth-tested
   3D cube — **done** (`demo_cube`: D32 depth attachment, `LESS` depth test,
   512×512 PNG/PPM, CPU reference rasterizer with zero pixel mismatches).
   **G6:** the same Vulkan triangle and cube render on the RTL pipeline at
   64×64 (`demo_triangle_rtl`, `demo_cube_rtl`) with zero pixel mismatches
   against the reference backend; the non-ICD stage-level scripts remain
   (`tests/graphics/run_triangle.py`, `run_cube.py`).
4. Synchronization, timeline semaphores, queries, negative paths.
5. Targeted CTS subsets (`dEQP-VK.api.*`, `dEQP-VK.compute.*`, limited
   `dEQP-VK.draw.*`). **No CTS pass is claimed or scheduled as a v1
   deliverable**; results will be published per subset.

See [`docs/04-driver-api.md`](04-driver-api.md) and
[`docs/07-roadmap.md`](07-roadmap.md).
