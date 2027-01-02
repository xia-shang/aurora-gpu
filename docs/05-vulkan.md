# Aurora GPU — Vulkan 1.3 Subset
Status: **a bring-up Vulkan 1.3 compute + headless graphics subset exists** in
`sw/vulkan/`: `libvulkan_aurora.so`, an ICD manifest, the LLVM-based SPIR-V→AISA compiler,
a bit-accurate AISA reference backend, a software rasterizer and a depth-testing
ROP for the fixed-function graphics stages. It is tested through the system

Vulkan loader (272 CTest entries with AURORA_SIM configured, 162 of them
`SKIP_RETURN_CODE 77` rows that skip when their optional simulator/special
build/`DEQP_VK_BIN` prerequisite is absent; vecadd + saxpy + triangle +
depth-tested cube + textured cube demos, plus compute **and a 64×64
triangle/cube graphics slice** on the Verilator RTL model when `aurora_sim` is
available).
The graphics subset is
one to four linear colour attachments on the 1x path (RGBA8, RGB10A2 and
sRGB8_ALPHA8 per target; RGBA16 stays attachment 0 only) plus an optional linear
D32_SFLOAT depth attachment, triangle list/strip/fan and (G6.11) point list
with line list/strip (width-1 diamond-exit and wide 1..8/1-16-step butt-capped
rectangles), per-target replace/blend and
channel masks, depth test/write, (G6 software
increment) one sampled RGBA8 2D image through a combined image sampler with
nearest/linear filtering and clamp/repeat addressing, and (G6.5/G6.12)
fixed-pattern 4×/8× MSAA colour/depth attachments, including 1..4 colour
targets in RGBA8/RGB10A2/sRGB8_ALPHA8/RGBA16 (RGBA16 attachment 0 only),
mixed-format MRT sharing per-sample depth with per-target blend/mask and
per-attachment resolves or `vkCmdResolveImage` per attachment, per-sample
8-bit stencil on D24S8/D32S8 attachments, MSAA ROP fast clear for
colour/depth/stencil, and bounded depth/stencil resolve attachments via
`VkSubpassDescriptionDepthStencilResolve` (sample-zero/average/min/max depth
and sample-zero/min/max stencil).  Vulkan 1.3 **dynamic rendering**
(`vkCmdBeginRendering`/`vkCmdEndRendering` with
`VkPipelineRenderingCreateInfo`) feeds the same attachment path and supports
1–4 colour attachments (per-attachment clear/load/store and blend/mask,
per-attachment partial AVERAGE/NONE colour resolves), an optional shared
D32/D24S8/D32S8 depth attachment (combined formats require a matching
`pStencilAttachment` using the same image view/layout) with bounded
depth/stencil resolve (`resolveMode`/`resolveImageView` on
`pDepthAttachment`/`pStencilAttachment`: depth sample-zero/average/min/max,
stencil sample-zero/min/max, one shared resolve view when both aspects
resolve), fragment outputs 0..3 and 4×/8× MSAA MRT, and is validated against
the same RTL/RefBackend subset; partial/mismatched colour or depth/stencil
resolves, stencil AVERAGE and suspend/resume are rejected loudly.
**Batch-13/rptmux S3.1–S3.2** extends the same paths: bounded core dynamic
`VIEWPORT`/`SCISSOR` state (`vkCmdSetViewport`/`vkCmdSetScissor`; Batch-15
residual further extends this to the bounded §5.9 set),
partial render areas clipped for draws (CLEAR/resolve phases with a partial
render area remain loud-rejected), 1..8 subpasses, inherited render
area/viewport/scissor state in secondary command buffers, 1..16 non-overlapping
partial 2D colour resolve rectangles (exact per-format host contract and
scratch-copyback RTL ROP resolve), and loud attachment/resolve image aliasing
rejection at framebuffer and dynamic-rendering begin. **G6.9g** adds bounded
render-pass secondary command buffers for the existing single-subpass path:
allocation, `VkCommandBufferInheritanceInfo` (matching render pass, subpass 0,
optional matching framebuffer or null resolved at execution),
graphics-state-bind plus draw-only recording, `vkCmdBeginRenderPass` with
`VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS` and `vkCmdExecuteCommands`
(see §6). **G6.9g.2** extends render-pass composition to 1–4 subpasses with
`vkCmdNextSubpass`/`vkCmdNextSubpass2`, per-subpass colour/depth references,
preserve attachment lists, bounded ordered subpass dependencies and 1×
RGBA8_UNORM input-attachment sampling (`VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT`,
`subpassInput`/`subpassLoad` lowered to exact per-pixel `TLD` reads on the
existing texture path); per-subpass secondary command buffers inherit
subpasses 0..N-1. **G6.9g.4** extends that bounded subset with multi-dependency
chains (`vkCreateRenderPass`/`vkCreateRenderPass2`), `VK_SUBPASS_EXTERNAL`
source/destination semantics, validated graphics stage/access masks and
self-dependency rules, bounded preserve/load/store attachment combinations and
loud rejection of aliased framebuffer attachment storage. **G6.9g.3** adds
bounded dynamic-rendering secondary command buffers (`VkRenderingInfo::flags = VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT`,
`VkCommandBufferInheritanceRenderingInfo` colour/depth/stencil format and
sample inheritance, atomic execute-list validation, same-device ownership and
the same RefBackend/RTL draw/ROP path with inline==secondary byte-exact
output). **query pools** support
timestamps (`vkCreateQueryPool`/`vkCmdWriteTimestamp`/reset/results write
64-bit ticks from the host steady clock on RefBackend and from the RTL CP
`TIMESTAMP` command on the simulator) and bounded **occlusion queries**
(G6.9b: exact fragment/sample counts, CP `QUERY_BEGIN`/`QUERY_END` +
ROP/RefBackend 64-bit counters). General-compute **storage images** (G5
increment) are implemented for a single-layer 2D image via
`OpImageRead`/`OpImageWrite`/`OpImageQuerySize` lowered to the ordinary AISA
memory path, on both the host RefBackend and the RTL SimBackend; G5.xa adds
the bounded R32_UINT integer load/store path and eight image atomics
(`ADD/MIN/MAX/AND/OR/XOR/EXCH/CAS`); G5.xc extends the same bounded path with
R32_SINT signed load/store and RGBA16F packed binary16 load/store with exact
f16↔f32 conversion; the batch-13 G5 closure adds R32_SINT signed image atomics
and RGBA8_UINT/RGBA8_SINT packed-component load/store (no RGBA8_UINT/SINT
atomics). **Batch-15 R2** extends the same bounded 32-byte descriptor with
eight narrow storage-only formats (`R8_UINT/SINT`, `R16_UINT/SINT/SFLOAT`,
`RG16_UINT/SINT/SFLOAT`, IDs 10..17), scalar/packed load/store and OOB guard
breadth, exact half bit conversion, and loud format/usage/size negatives.
Blending beyond replace, 8× MSAA, mipmapped/arrayed/cube storage-image
formats, 3D storage descriptor arrays/atomics, narrow-format atomics and
conformance remain open; bounded single-mip 3D storage images execute on both
backends (`docs/06` §125).

**Vulkan 1.3 copy commands (G7/Vulkan 1.3 increment).** `VK_KHR_copy_commands2`
is advertised and accepted at device creation, and the six Vulkan 1.3 core
entry points plus their KHR aliases are implemented: `vkCmdCopyBuffer2`,
`vkCmdCopyImage2`, `vkCmdCopyBufferToImage2`, `vkCmdCopyImageToBuffer2`,
`vkCmdBlitImage2` and `vkCmdResolveImage2` (plus the core
`vkCmdCopyImage`/`vkCmdBlitImage` paths).  Copy2 covers multi-region buffer
copies, 2D/array/3D mip/layer/z-slice image and buffer-image copies with
offset/row/height pitches, bounded block-aligned partial compressed copies
(BC1..BC5 4x4 blocks and ASTC 2D/array/volume footprints) plus full-mip
compressed copies and the existing 4×/8×→1× colour resolve contract; bounded
nearest/linear blits cover RGBA8
UNORM/SRGB/UINT/SINT (linear only RGBA8_UNORM).  Any non-null pNext chain
(copy-transform/extension structures) and every unsupported format, aspect,
sample count, overlap or geometry case is rejected loudly at record time with
no partial execution; exact rules and limits are in §5.8.  On
`AURORA_VK_BACKEND=sim` explicit resolves execute the real RTL ROP resolve job,
and the RTL row places copy2 upload/readback around a real storage-image
compute dispatch (`copy_commands2_host`, `copy_commands2_negative_host`,
`copy_commands2_rtl`). **A5d** separately lands a bounded hardware
asynchronous COPY/FILL/list DMA engine with its own memory master, physical
host doorbell ring, completion records and completion/fence/IRQ/error evidence
(`docs/cp-abi.md` §9.14); this increment does not yet wire Vulkan queue
submission or copy commands onto that engine, so Vulkan copy/blit moves remain
on the existing ICD/CP paths and no asynchronous Vulkan copy claim is added.

The general-compute subset is implemented and advertised only where it
executes: FP16 (`shaderFloat16`) and INT8 arithmetic, scalar 64-bit integers
(`shaderInt64`: arithmetic, bitfield/bitreverse/bitcount, carry/borrow and
extended multiply, rotates, signed/unsigned compares/selects/shifts,
GLSL min/max/clamp/abs/sign and find-bit builtins, exact integer<->binary32
conversions, 64-bit push constants, storage/shared scalar and `u64vec2`
layouts, and compute/vertex/fragment stages — with 64-bit graphics stage I/O
and `Float64` rejected loudly), 16/8-bit storage buffers **and 8/16-bit storage
push constants**, read-only compute **uniform buffer blocks** (std140/std430,
static and non-zero dynamic offsets, robust1/robust2 guards), packed INT8 dot
products (`OpSDot`/`OpUDot` and saturating variants), atomics, shared memory,
timeline semaphores, `synchronization2`, scalar 8/16/32/64-bit integer, boolean
and 16/32-bit float `OpSpecConstantOp` folding with 1/2/4/8-byte
specialization overrides, and bounded wave32 subgroup
operations (Vulkan 1.1 `VkPhysicalDeviceSubgroupProperties`/Vulkan 11
properties: size 32, compute stage, basic/vote/arithmetic/ballot/shuffle/
shuffle-relative/quad; `VK_KHR_shader_subgroup_extended_types` is advertised
and the compiler lowers bounded 8/16-bit signed and unsigned subgroup values
for the same 12 operations, while clustered/partitioned reductions remain
loud rejections; `VK_KHR_shader_subgroup_rotate` spec version 2 is advertised
with `shaderSubgroupRotate`/`shaderSubgroupRotateClustered` for wave32
compute `OpGroupNonUniformRotateKHR` over scalar/vector 8/16/32/64-bit
integers, 16/32-bit floats and bool, including compile-time-constant
non-zero power-of-two `ClusterSize`, lowered to the existing `SHFL.IDX` register
form on both RefBackend and RTL; `ClusterSize` values above wave32 are SPIR-V
undefined behavior but compile over the full subgroup so unreachable switch
arms are accepted; `VK_KHR_shader_subgroup_uniform_control_flow` spec 1 is
advertised with `shaderSubgroupUniformControlFlow` and accepts
`SubgroupUniformControlFlowKHR` on compute entry points with pipeline feature
gating and no AISA change). **Descriptor arrays**
(`VK_EXT_descriptor_indexing`, bounded fixed or variable count) are implemented
for storage buffers and execute on both the RefBackend and the RTL SimBackend.
**Buffer device address** (`VK_KHR_buffer_device_address`) is implemented for
the bounded `PhysicalStorageBuffer`/`buffer_reference` scalar/vector path on
both the host RefBackend and the RTL SimBackend (G5.xb): 64-bit device
addresses from `vkGetBufferDeviceAddress`, 64-bit AISA ALU/memory lowering,
bounded range/alignment/null checks, exact feature gating, and (batch-13 G5
S6.3) generic pointer graphs including `OpPtrAccessChain`/
`OpInBoundsPtrAccessChain`, pointer compare/difference, pointer phis/loops and
`PhysicalStorageBuffer` atomics; graphics BDA remains rejected loudly (see
§5.4). `AURORA_VK_TRACE` writes an
API/GPU Chrome trace with a `tools/perf/aurora_api_trace.py` summary. See
[`../sw/vulkan/README.md`](../sw/vulkan/README.md#extension-and-feature-matrix)
for the exact extension matrix and emulation limits. Unsupported work fails at
creation time; silent fallbacks are bugs.

**Production note.** This is a **bring-up subset with no CTS run**. The
production target is the Vulkan 1.3 core subset plus only the standard
extensions selected in
[D14](13-real-gpu-roadmap.md#d14--software-vulkan-13-core-subset--standard-extensions-cts-subset);
an extension is advertised only when the RTL path executes it. Graphics v2 is
G6 in
[`13-real-gpu-roadmap.md`](13-real-gpu-roadmap.md#4-phased-roadmap-g0g8--execution-plan)
and general compute is G5; the CTS, validation-layer and end-to-end evidence
required for them is V5 in
[`14-verification-plan.md`](14-verification-plan.md).

`AURORA_VK_BACKEND=sim` executes compute dispatches on the RTL simulator
(`build/obj_dir/aurora_sim`) through the same ICD instead of the host
`RefBackend`.  Since G6 the same backend also lowers `vkCmdDraw` to the A20
rasterizer, AISA vertex/fragment stages and the ROP for a documented
triangle/cube subset (64×64 demos, depth test, culling, static or bounded dynamic viewport/
scissor); anything outside that subset fails loudly rather than falling back
to the host rasterizer.  The memory mapping, RTL instruction limits, the exact
graphics subset and measured cycle counts are in
[`vulkan-rtl-backend.md`](vulkan-rtl-backend.md) (§5).

**Geometry staging (G6.7).**  There is no hardware geometry or tessellation
stage and none is advertised: `geometryShader` and `tessellationShader` remain
`VK_FALSE`, and pipelines with these stages fail with
`VK_ERROR_FEATURE_NOT_PRESENT`; `pTessellationState` without tessellation
stages is ignored per Vulkan, and plain adjacency topologies remain accepted
without a geometry stage.  Geometry amplification runs on the GPU through the
documented compute-staging contract: a compute dispatch writes device
vertex/index buffers, a barrier orders the writes, and a normal indexed draw
consumes them (including on `AURORA_VK_BACKEND=sim`).  Memory/layout rules,
barrier semantics, limits, measured cycles/bytes and the bounded proposal for
a future hardware unit are in [`geometry-staging.md`](geometry-staging.md);
the Batch-15 residual re-verifies the loud patch-topology boundary and keeps
the explicit deferral decision.  The host/RefBackend and RTL byte-exact rows
are `geometry_staging_host` and `geometry_staging_rtl`.

## 1. Status
| Area | Current | Target |
|---|---|---|
| Loader / ICD | Implemented, ICD interface v5; loader-enumerated | keep |
| Instance / device / queue | One device, one compute+transfer queue | Vulkan 1.3 device |
| Memory, buffers, images | One host-visible 256 MiB heap, buffers/map (**buffer device address** on RefBackend and the bounded RTL SimBackend path), linear 1D and 2D images (1D: sampled/transfer and single-layer RGBA8/BGRA8/sRGB colour attachments, shadow formats, mips/layers; 2D: RGBA8 colour / transfer / **sampled** / **storage**) | BO-backed, tiling, more formats |
| Command buffers, pipelines, descriptors | Compute subset (storage/uniform buffers, **bounded fixed/runtime descriptor arrays**, **non-zero dynamic buffer offsets**, push constants, **storage images**) + graphics subset (vertex/fragment pipelines, static state plus bounded dynamic viewport/scissor/count forms, line width, cull/front-face, depth test/write/compare/bounds/bias, stencil test/op/masks/reference, primitive topology/restart and vertex binding stride, combined image samplers); **indirect draw/indexed draw/dispatch, bounded indirect-count and `VK_EXT_multi_draw` host arrays** | Full subset below |
| Render pass / graphics | 1–4 colour attachments + optional shared depth, per-attachment load/store/clear, depth test/write, one subpass; fixed-pattern 4×/8× MSAA (1..4 colour targets in RGBA8/RGB10A2/sRGB8_ALPHA8/RGBA16 with RGBA16 at target 0, shared depth, per-attachment resolves); depth/stencil resolve attachments with bounded `VkResolveMode` modes; dynamic rendering (`VkRenderingInfo`, 1–4 colour + optional D32/D24S8/D32S8 depth with optional all-or-none AVERAGE colour resolves and bounded depth/stencil resolve, per-attachment load/store/clear, 4×/8× MSAA MRT, full-extent render area) through the same path; host reference rasterizer/RefBackend shaders, and (G6) the same `vkCmdDraw` on the RTL rasterizer + AISA stages + ROP for the triangle/cube subset | partial/unmatched resolves, subpasses, quads/lines |
| Textures / samplers | **VK_EXT_sampler_filter_minmax MIN/MAX footprint reduction;** **G6 software + RTL TMU increments 1–12 (G6.6b–s):** sampled 2D images, bounded 2D arrays (up to 256 layers) and bounded cube/cube-array images (6 faces per cube up to 60 face layers) (RGBA8 UNORM/sRGB/UINT/SINT, BC1..BC5, bounded ASTC LDR all 14 standard 2D footprints 4x4..12x12 UNORM/sRGB or R8/R16/D16/D32 shadow) in a combined image sampler, nearest/linear filter, CLAMP_TO_EDGE/REPEAT/MIRRORED_REPEAT/CLAMP_TO_BORDER (three border colours), packed mip levels with derivative-based implicit LOD (bias + integer-quantized `minLod`/`maxLod` clamp) and trilinear blending; `OpImageSampleImplicitLod`/`OpImageSampleDrefImplicitLod` lower to class-5 `TEX.GRAD`, constant Lod 0/Grad to `TEX`/`TEX.GRAD` and nonzero/dynamic Lod to `TXL` (non-cube `OpImageSampleDrefExplicitLod` without Offset/MinLod uses native compare `TXL` with explicit Lod in `ra+2` and reference in `ra+3`; cube/cube-array and Offset/MinLod forms keep synthesized compare `TEX.CUBE`/`TEX.GRAD`, and raw cube compare+TXL rejects loudly), and `OpImageFetch` to `TLD`. Integer `usampler2D`/`usampler2DArray`/`usamplerCube[Array]`/`isampler2D[Array]` sampling returns raw `uvec4`/`ivec4` words (nearest-only; no linear filtering, trilinear, anisotropy or compare) with zero/sign extension of 8-bit channels; the legacy RGBA8 UINT/SINT encodings (including A8B8G8R8 packed aliases) support multi-mip packed ladders with nearest implicit/explicit LOD (`TEX.GRAD`/`TXL`/`TLD`), while non-legacy integer formats remain single-mip. `OpImageQueryLod` (`textureQueryLod`) is supported on bounded scalar/vec2/vec3 spatial coordinates for 1D/1DArray/2D/2DArray/3D/Cube/CubeArray and shadow variants, using the shared isotropic L-infinity or anisotropic minor-axis covariance footprint LOD math (descriptor anisotropy limit, 3D W-min, cube face projection) with bias/minLod/maxLod and nearest-vs-linear rounding; flat-coordinate, multisampled, `maxAnisotropy > 8` and unsupported forms reject loudly. The core `imageCubeArray` device feature is advertised and captured through legacy `pEnabledFeatures`/`VkPhysicalDeviceFeatures2`; `VK_IMAGE_VIEW_TYPE_CUBE_ARRAY` and cube-array shader pipelines require the enabled feature (otherwise rejected loudly), and the compiler records `uses_image_cube_array` metadata; cube/cube-array and 3D gradient sampling projects direction derivatives onto the selected cube face (using the shared TMU face table/major-axis tie rules) and carries W derivatives scaled by depth into the 3D gradient LOD selection, with signed Q16.16 implicit LOD before bias/`[minLod,maxLod]` clamping. G6.6j adds `sampler2DArray`/`usampler2DArray`/`isampler2DArray`/`sampler2DArrayShadow`, vec3/ivec3/vec4 coordinates and layer selection; G6.6k adds `samplerCube`/`samplerCubeArray` (+ integer/shadow variants) with vec3/vec4 direction coordinates, exact fixed-point face selection (`+X,-X,+Y,-Y,+Z,-Z`, signed sc/tc, Q16.16 S/T), cube layer `face + cubeIndex*6`, tightly packed layer-major mip layouts, seamless cross-face filtering within a cube (G6.6n) and deterministic code-3 faults for zero directions/out-of-range cube indices. The RefBackend and the RTL path (per-CU TMU + 4 KiB 2-way texture cache) both execute them with perspective-correct UV; the RTL sampler uses the exact Q16.16 contract and exact BC/ASTC decode, the TMU selects the mip, G6.6o forms the derivative covariance for rotated elliptical anisotropy (major-eigenvector taps, minor-axis LOD, bounded 1/2/4/8-tap budget) and supports implicit-LOD cube/cube-array shadow compare through `TEX.CUBE`; G6.6l adds bounded 3D volumes (depth 1..256, z-slice mips, trilinear U/V/W) and G6.6p extends the bounded anisotropy contract to volumes (U/V/W footprint, capped UV×W sub-samples) and shadow-compare anisotropy on 2D/array/cube/cube-array/volume depth formats; G6.6s adds an opt-in 2/4-slice texture requester front-end over the shared sampler/cache (default one-TMU behavior unchanged) and G6.6q.3 adds an opt-in bounded shared read-only L0 texture line cache over shared L1T (`AURORA_SHARED_L0T=1`, `L0T_SHARED_*` window); G6.9g/rptmux adds additive internal ASTC HDR RGBA16F descriptor IDs `64..77` (2D) and `78..91` (2D-slice volumes, nearest-only exact half→float32 TEX/TLD, no Vulkan format token) and an opt-in physical 4-TMU/SM profile (`AURORA_PHYS_TMU=4`, four independent samplers/private caches + round-robin memory arbiter) | generic-format linear/aniso/trilinear/multi-mip/volume sampling beyond the bounded nearest 2D/2D-array/cube/cube-array/MSAA/block-texel path (including R8/R8G8 integer formats), anisotropy above 8 taps, 3D/multisample-array images, Vulkan ASTC RGBA16F/HDR `VkFormat` imports, true 3D ASTC block footprints, BC6H/BC7, compressed 3D volumes, MSAA derivatives, sRGB render targets |
| Fences, semaphores | Synchronous submit, fence/event objects | Ring fence sequences + IRQ |
| Query pools | Timestamp, occlusion and pipeline-statistics pools: create/destroy, host and command-buffer reset, 32/64-bit results with availability, WAIT/PARTIAL bits, `vkCmdCopyQueryPoolResults` into a device buffer; `timestampValidBits=64`, `timestampPeriod=1.0` (host ns / RTL cycles at the nominal 1 GHz model clock). Occlusion counts passed fragments (1x) or passed samples (4x/8x) exactly per draw/multi-draw range, with `occlusionQueryPrecise` advertised; pipeline-statistics pools count IA/VS/FS/ROP invariants on host and through the RTL `PipelineStats` hardware counters; core `inheritedQueries` is advertised and secondary command buffers may record query/timestamp commands, extend inherited primary occlusion/pipeline-statistics coverage over render-pass/dynamic-rendering spans per spec scope, and execute direct `vkCmdDispatch` in non-rendering secondaries; One concurrent active occlusion and one concurrent active pipeline-statistics query from distinct pools are supported in primary/secondary inherited command buffers (same-type concurrency rejects loudly; RTL ROP/PipelineStats keep one destination per type); GPU path is CP `QUERY_BEGIN`/`QUERY_END` + ROP 64-bit device-memory increment; `VK_EXT_conditional_rendering` (32-bit predicate, inverted bit, CP `COND_BEGIN`/`COND_END`, conditional draws and dispatches, occlusion-query-result gating, render-pass/dynamic-rendering/non-rendering secondary-local regions and `inheritedConditionalRendering`) is implemented on host and RTL. See §5.5 and §5.6 | 64-bit/compare-op conditional predicates, indirect compute dispatch in secondaries |
| SPIR-V | LLVM pipeline: compute with OpPhi/loops/barriers, fp16/int8/dot, **scalar 64-bit integer ops/builtins/conversions and i64<->f32** (`shaderInt64`, including bitfield/reverse/count, carry/borrow/extended multiply, rotates and 64-bit push constants), **read-only uniform buffer blocks** (std140/std430, dynamic offsets, robust guards), **8/16-bit storage push constants**, **wave32 subgroup `GroupNonUniform` vote/ballot/shuffle/quad/reduction/scan + 8/16-bit extended result types and subgroup builtins + `OpGroupNonUniformRotateKHR` unclustered/clustered rotate**, **bounded scalar 32/64-bit integer/boolean `OpSpecConstantOp` default folding**, seventeen bounded storage-image formats (RGBA8_UNORM/UINT/SINT, R32_UINT/SINT/SFLOAT, RGBA16F/UINT/SINT, and R8/R16/RG16 UINT/SINT/SFLOAT) with `OpImageRead`/`OpImageWrite`/`OpImageQuerySize` plus bounded single-mip 3D `image3D`/`uimage3D`/`iimage3D` read/write/querySize/queryLevels (ivec3 coordinates), R32_UINT and R32_SINT `OpImageTexelPointer` and bounded `ADD/SUB/MIN/MAX/AND/OR/XOR/EXCH/CAS` image atomics, **generic `PhysicalStorageBuffer` pointer graphs (`OpConvertUToPtr`/`OpConvertPtrToU`/`OpBitcast`, `OpPtrAccessChain`/`OpInBoundsPtrAccessChain`, pointer compare/diff/phi, traffic through `PhysicalStorageBuffer` and scalar/vector 16-byte-aligned accesses, plus physical atomics on RefBackend and RTL SimBackend)**, **dynamic storage-buffer and fixed/runtime sampled/storage-image descriptor-array indexing, non-zero dynamic buffer descriptor offsets, robust/null buffer guards, and robustBufferAccess2/robustImageAccess2 scalarised 128-bit/OOB guards**; vertex/fragment staging subset (scalar 64-bit arithmetic with 32-bit stage I/O); `sampler2D` image sampling/fetch plus bounded `Dim=Buffer` uniform/storage texel-buffer fetch/read/write and R32 atomics; GLSL.std.450 full math set (trig/hyperbolic/exp/log/pow/frexp/modf/ldexp), `OpQuantizeToF16`, `OpSourceContinued`, empty aggregates, streaming `OpCopyMemory` with alignment/volatile hints, and dynamic private/function aggregate stores; direct integer-ALU f16 conversions, lazy half matrix×matrix conversion with packed-subword folding, packed aligned 16-bit storage vector/matrix stores, high-pressure scalarized vector stores, and pressure-aware wide-load/GEP/select/phi/scheduling lowerings | wider SPIR-V 1.3 (matrices, helper functions, mipmapped image ops); 8-bit integer stage Input/Output variables rejected per VUID-RuntimeSpirv-None-10980, 64-bit stage I/O and `Float64` rejected; shader shapes exceeding the 23-GPR scalar live budget reject loudly; graphics pass-through stage inputs are declared pure and sunk to their later use block |
| CTS | Not started | No conformance claim |

## 2. Exposed subset
Vulkan 1.3 core, one physical device, one queue family
(`GRAPHICS | COMPUTE | TRANSFER`), one queue. No surface/swapchain initially:
rendering targets an application image, read back through a host-visible BO. No
sparse resources, multiview, tessellation/geometry shader stages (use the
compute-based staging path in [`geometry-staging.md`](geometry-staging.md)),
ray tracing, video, or display engine.

| Limit | v1 target | Basis |
|---|---|---|
| `maxComputeWorkGroupInvocations` | 128 | AISA CTA is 1–128 threads |
| `maxComputeWorkGroupSize` | `128,128,128` | per-axis 1..128; product must also be ≤128 invocations |
| `maxComputeWorkGroupCount` | `65535,65535,65535` | per-axis 16-bit launch fields; total product must be 1..2^32-1 workgroups |
| `maxComputeSharedMemorySize` | 32768 | `smemBytes` |
| `maxImageDimension2D` | 4096 | linear images, no tiling |
| `maxFramebufferWidth/Height` | 4096 | rasterizer target |
| `maxFramebufferLayers` | 256 | non-multiview 2D/2D_ARRAY layered framebuffers/dynamic rendering: multi-layer loads/stores/clears/resolves with per-view base layer; vertex `BuiltIn Layer` output routes primitives to the selected relative layer (out-of-range deterministically discarded) when `shaderOutputLayer`/`VK_EXT_shader_viewport_index_layer` is enabled, otherwise draws target relative layer 0 |
| `maxDrawIndirectCount` | 65535 | Vulkan 1.2 minimum; loop over the existing direct-draw path |
| `maxMultiDrawCount` (`VK_EXT_multi_draw`) | 64 | bounded host-array loop over the existing direct-draw path; `drawCount > 64` and malformed stride/pointer rejected loudly |
| `maxVertexAttribDivisor` (`VK_EXT_vertex_attribute_divisor`) | 65535 | Vulkan 1.2 minimum; per-instance step rate implemented by the input assembler |
| Backend instance limit | 64 instances/draw | one contiguous vertex-output block per instance; reported in the rejection message |
| Instanced vertex records | 1,048,576 (`instances × paddedVertices`) | contiguous staging bound |
| `maxDrawIndexedIndexValue` | `0xFFFFFFFF` | UINT16/UINT32 index buffers |
| `maxMemoryAllocationCount` | 4096 | driver limit |
| `maxStorageBufferRange` | 256 MiB | device window |
| `lineWidthRange`, `lineWidthGranularity` | `[1, 8]`, `1/16` | fixed-point wide-line path for line topologies at 1× |
| `pointSizeRange`, `pointSizeGranularity` | `[1, 1]`, `0` | ICD cannot forward shader `gl_PointSize`; raw RTL/model support 1..64 at 1/16 |
| `maxClipDistances`, `maxCullDistances`, `maxCombinedClipAndCullDistances` | `8, 8, 8` | vertex `gl_ClipDistance`/`gl_CullDistance` arrays of 1..8 floats, combined <= 8; clipped/culled by host rasterizer and RTL PrimitiveAssembler |

Implemented `VkPhysicalDeviceFeatures` include
`shaderStorageBufferArrayDynamicIndexing`, `shaderSampledImageArrayDynamicIndexing`,
`shaderStorageImageArrayDynamicIndexing`, `robustBufferAccess`,
`occlusionQueryPrecise`, `pipelineStatisticsQuery`, `inheritedQueries`,
`sampleRateShading`, `alphaToOne`, `wideLines`, `shaderInt64`, `shaderInt16`,
`shaderStorageImageExtendedFormats`, `shaderImageGatherExtended`,
`shaderResourceMinLod`, `fragmentStoresAndAtomics`,
`vertexPipelineStoresAndAtomics`, `depthClamp`, `depthBiasClamp`,
`fillModeNonSolid`, `largePoints`, `independentBlend`, `dualSrcBlend`,
`logicOp`, `multiViewport`, `shaderOutputViewportIndex`, `shaderOutputLayer`,
`imageCubeArray` and `shaderClipDistance`/`shaderCullDistance` (each within the bounded host/RTL subset
documented below; unsupported combinations reject loudly). Vulkan 1.2/1.3
features include `shaderBufferInt64Atomics`/`shaderSharedInt64Atomics`
(`VK_KHR_shader_atomic_int64`), `hostQueryReset`, `privateData`,
`pipelineCreationCacheControl`, `separateDepthStencilLayouts`,
`scalarBlockLayout`, `uniformBufferStandardLayout`,
`shaderDemoteToHelperInvocation`, `shaderTerminateInvocation`,
`shaderZeroInitializeWorkgroupMemory`, `robustImageAccess` and Vulkan 1.3
`maintenance4`/inline uniform blocks as detailed below. `geometryShader`,
`tessellationShader`, `sparseBinding`, `shaderFloat64`, `transformFeedback`
and other optional core bits not listed above report false. The implemented
optional features are advertised through extension structures too -- see the
extension matrix in [`../sw/vulkan/README.md`](../sw/vulkan/README.md#extension-and-feature-matrix).

Formats implemented by `sw/vulkan` cover the Vulkan 1.1 mandatory format
matrix as bounded by `format_info.hpp` / `uniform_texel_decode.hpp`: RGBA8
UNORM/SRGB/UINT/SINT, BGRA8 UNORM/SRGB, R8/R8G8 UNORM, R16/RG16/RGBA16
UNORM/SFLOAT/UINT/SINT, R32/RG32/RGBA32 SFLOAT/UINT/SINT, RGB10A2 UNORM,
B10G11R11_UFLOAT_PACK32 / E5B9G9R9_UFLOAT_PACK32 (exact packed unsigned-float
decode, sampled/transfer only), the depth/stencil formats D16_UNORM, D32_SFLOAT, D24_UNORM_S8_UINT,
D32_SFLOAT_S8_UINT, X8_D24_UNORM_PACK32 and S8_UINT, the bounded ASTC/BC
compressed family, the bounded 2/3-plane YCbCr formats (8-bit 2-plane 420/422/444 and 3-plane 420/422/444; core Vulkan 1.1 10/12/16-bit planar set 2-plane 420/422 and 3-plane 420/422/444; `VK_EXT_ycbcr_2plane_444_formats` 2-plane 444 set 8/10/12/16-bit; single-plane packed 4:2:2 formats `G8B8G8R8_422_UNORM`/`B8G8R8G8_422_UNORM`, 10/12-bit `_4PACK16` G/B variants and 16-bit `G16B16G16R16_422_UNORM`/`B16G16R16G16_422_UNORM` with additive internal TMU IDs 167..174; companion single-plane plane formats `R10X6_UNORM_PACK16`, `R10X6G10X6_UNORM_2PACK16`, `R12X4_UNORM_PACK16`, `R12X4G12X4_UNORM_2PACK16`, `R16G16_UNORM`), and the optional `VK_EXT_4444_formats` packed `A4R4G4B4_UNORM_PACK16` / `A4B4G4R4_UNORM_PACK16` formats (extension spec 1 with per-format feature gating; sampled/transfer/blit-source roles only, attachment/storage/vertex roles rejected loudly), and the optional `VK_EXT_rgba10x6_formats`
`VK_FORMAT_R10X6G10X6B10X6A10X6_UNORM_4PACK16` format (spec 1;
8-byte packed four-10-bit UNORM in the high 10 bits of each 16-bit word at
offsets 6/22/38/54; sampled/transfer/blit-source roles only, linear
2D/2D-array/cube single-mip, sampling without a YCbCr conversion requires the
enabled `formatRgba10x6WithoutYCbCrSampler` feature). Colour images
support the implemented sampling, storage, attachment, clear, blit, resolve
and transfer roles; RGBA32F colour attachments support 1× and 4× MSAA on
optimal tiling, with bounded 1× binary32 float blending and 1× mixed-width
secondary 8/16-byte MRT source slots; multisampled colour images accept COLOR_ATTACHMENT,
TRANSFER_SRC/DST and INPUT_ATTACHMENT usage while sampled/storage MSAA usage
stays rejected. Uniform/storage texel buffers, mutable format lists, view
formats and format aliasing are routed through the same format table.
`vkGetPhysicalDeviceFormatProperties` reports only implemented bits. An
unsupported format/image returns `VK_ERROR_FORMAT_NOT_SUPPORTED`; an
unsupported feature returns `VK_ERROR_FEATURE_NOT_PRESENT`; an unknown
extension returns `VK_ERROR_EXTENSION_NOT_PRESENT`. There is no "nearest
supported" substitution.

Image usage is the union of the implemented paths: colour images accept
`COLOR_ATTACHMENT | TRANSFER_SRC | TRANSFER_DST | SAMPLED | STORAGE`; depth
images accept `DEPTH_STENCIL_ATTACHMENT` only (there is no depth transfer
path). A sampled image must be transitioned to `SHADER_READ_ONLY_OPTIMAL` (or
`GENERAL`) before it is bound for sampling. A storage image must be a 1×,
`mipLevels=1` image in `R8G8B8A8_UNORM` (float load/store),
`R8G8B8A8_UINT`/`R8G8B8A8_SINT` (packed integer component load/store),
`R32_UINT` (unsigned integer load/store + atomics), `R32_SINT` (signed integer
load/store + signed atomics) or `R16G16B16A16_SFLOAT` (RGBA16F load/store
conversions) created with `VK_IMAGE_USAGE_STORAGE_BIT` and transitioned to `GENERAL`.
The R32/RGBA16F formats require STORAGE usage and accept
`STORAGE | TRANSFER_SRC | TRANSFER_DST` only; RGBA8_UINT/SINT accept
`STORAGE | TRANSFER_SRC | TRANSFER_DST` for storage images or
`SAMPLED | TRANSFER_SRC | TRANSFER_DST` for integer sampling; the ICD validates usage, format,
mip/sample count, shader/bound format agreement and the tracked layout at
dispatch time and fails with `VK_ERROR_INITIALIZATION_FAILED` instead of
reading or writing stale memory.
Storage images and sampled images share the descriptor-table/constant-bank
mechanism but take different descriptor tables, so a shader cannot silently
treat one as the other: the compiler records each binding's kind and pipeline
creation checks it against the `VkPipelineLayout` descriptor type.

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
   the canonical staging offsets; `UniformConstant` sampled images carry the
   constant-bank offset of their TEX descriptor.  Vectors are split into
   scalar components because one AISA GPR holds one 32-bit value.
4. Run LLVM 18 `opt` (`verify,mem2reg,instcombine,simplifycfg`).  AISA v1 has
   no divergence/reconvergence: structured `if`/`loop` is accepted but a
   provably non-uniform branch can be rejected with
   `CompileOptions::reject_non_uniform_branches`; the runtime still faults on a
   divergent warp branch.
5. Lower LLVM IR to AISA (`sw/vulkan/llvm/llvm_ir_to_aisa.cpp`): 3-D
   dispatch builtins (`WorkgroupId`, `NumWorkgroups`, `LocalInvocationId`,
   `GlobalInvocationId`, `WorkgroupSize`, `LocalInvocationIndex`) lower to the
   `CTAID/NCTAID/TID/NTID` special registers plus the workgroup-size constant
   and warp/lane linear index, address pairs from the constant bank, `LDS/STS`
   for workgroup memory, `BAR.SYNC` for barriers, `TEX`/`TLD` for image
   sampling/fetch, `LDG`/`STG` for staging and buffers. LocalSize is limited
   to 128 per axis and 128 invocations total; larger pipelines fail at
   compilation/creation.
6. Emit AISA plus the existing `CompileResult` metadata (bindings, local size,
   `smem_bytes`, `GraphicsInfo`).

## 5. Descriptors and pipeline layout
Descriptor sets flatten into a constant-bank table; each binding slot is
`{ uint64_t addr; uint64_t size; }` (16 bytes) at `0x100 + 16*slot`.
Push constants start at constant-bank offset `0x800`; the graphics staging
ABI lives at `0x700`. Uniform buffers lower to `LDC`; storage buffers to 64-bit
addresses in the constant bank plus `LDG`/`STG`. A combined image sampler
binding additionally gets a 48-byte TEX descriptor at
`0x900 + slot*48` (see §5.1); the shader emits the descriptor offset as the
`rb` operand of `TEX`/`TXL`/`TLD`/`TEX.GRAD`. The constant bank is capped at
64 KiB (`docs/01-isa.md §12`).

### 5.1 Textures and samplers (G6 software increment)

This increment makes sampled 2D images (RGBA8 UNORM/sRGB, BC1..BC5 or the bounded ASTC LDR subset, with an
optional packed mip ladder) usable from a fragment or compute shader. The host
`RefBackend` is the reference; on `AURORA_VK_BACKEND=sim` the same descriptor
and `TEX`/`TXL`/`TLD` ops execute in the RTL TMU (G6.6b/c/d), with the exact
Q16.16 fixed-point contract.

| Piece | Implemented subset |
|---|---|
| Image | 2D, linear, `arrayLayers` 1..256 (`maxImageArrayLayers = 256`), mip levels 1..13 (a packed ladder). `VK_FORMAT_R8G8B8A8_UNORM`/`R8G8B8A8_SRGB`; block-compressed `BC1_RGBA_UNORM/SRGB`, `BC2_UNORM/SRGB`, `BC3_UNORM/SRGB`, `BC4_UNORM` and `BC5_UNORM`; **G6.6h** bounded ASTC LDR `ASTC_{4x4,5x4,5x5,6x5,6x6,8x5,8x6,8x8,10x5,10x6,10x8,10x10,12x10,12x12}_{UNORM,SRGB}_BLOCK` (all 14 standard 2D footprints, 16-byte blocks, `ceil(w/bw)*ceil(h/bh)` block grid including padded partial edge blocks, sampled/transfer only; non-standard footprints are not Vulkan tokens and reject loudly). **Batch 14 X1:** ASTC HDR `ASTC_{4x4,5x4,5x5,6x5,6x6,8x5,8x6,8x8,10x5,10x6,10x8,10x10,12x10,12x12}_SFLOAT_BLOCK` maps 1:1 to internal RGBA16F descriptor IDs 64..77 as a bounded 2D single-layer/single-mip nearest sampled/transfer surface (format queries report sampled+transfer only, no linear filter/attachment/storage; linear filters, mips, arrays, cubes, 3D, attachment/storage and non-2D views reject loudly). **G6.6r.2/G6.6r.5 compressed copies:** BC1..BC5 (8-byte BC1/BC4 and 16-byte BC2/BC3/BC5 4x4 blocks, UNORM/sRGB exact-format) and ASTC 2D/array/volume footprints accept bounded block-aligned partial subregions: block-aligned x/y offsets, extent multiple of the block footprint or ending at the mip edge (padded edge blocks copy the whole block), optional block-aligned `bufferRowLength`/`bufferImageHeight` (>= extent) with 8/16-byte block-offset alignment and padded row/slice strides, block-aligned image-to-image subrects (matching format/type/layerCount), and ASTC volume per-slice z ranges; non-aligned/misaligned/out-of-range/overlapping copies, UNORM<->sRGB or cross-format image copies, compressed array layer mismatches reject loudly (BC1..BC5 3D volumes are supported as 2D-slice block grids by Batch 14 X1); **G6.6g** `R8G8B8A8_UINT`/`R8G8B8A8_SINT` (sampled/transfer only; every mip level is a tightly packed ladder and multi-mip views/baseMipLevel subsets are supported; non-legacy integer sampled formats remain single-mip). `R8_UINT`/`R8_SINT`/`R8G8_UINT`/`R8G8_SINT` and the other R8/R8G8/R16/R16G16/R16G16B16A16/R32/R32G32/R32G32B32A32 UNORM/SNORM/UINT/SINT/SFLOAT formats execute through additive generic descriptor IDs 128..163 for bounded nearest single-mip 2D/2D-array/cube/cube-array sampling/fetch, 4x/8x `sampler2DMS` sample-index fetch and raw block-texel views (linear/anisotropy/trilinear, multi-mip, volume and min/max reduction reject loudly; see `docs/06` §109/§123 and `docs/vulkan-rtl-backend.md`). IDs `164`/`165` add `B10G11R11_UFLOAT_PACK32` and `E5B9G9R9_UFLOAT_PACK32` exact packed unsigned-float decode on the same bounded nearest single-mip 2D/2D-array/cube/cube-array/MSAA/block-texel path (`docs/06` §116/§123). ID `166` adds `R10X6G10X6B10X6A10X6_UNORM_4PACK16` (8-byte packed 4x10-bit UNORM) on the same generic path with the `VK_EXT_rgba10x6_formats` feature gating (`docs/06` §117/§123). **G6.6j:** 2D arrays (`arrayLayers > 1`) are sampled/transfer-only with 1× samples; colour/depth-attachment, storage, multisample arrays and 3D array images are rejected loudly (the `2D_ARRAY_COMPATIBLE` flag is rejected; cube/cube-array images are covered by G6.6k below, bounded 3D volumes by G6.6l). Each layer holds a complete tightly packed mip ladder at `layer * layer_size`, where `layer_size` is the sum of all mip levels' row pitches × rows (compressed formats use block rows/ceil geometry exactly like layer 0). `vkCmdCopyBufferToImage`/`vkCmdCopyImageToBuffer` accept a layer range (`baseArrayLayer`/`layerCount`) with densely packed layer slices in the buffer, and `vkGetImageSubresourceLayout` reports the layer offset/`arrayPitch = layer_size`. Uploaded per level with `vkCmdCopyBufferToImage`; barriers track the layout. **G6.6k:** `VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT` (alone) is accepted on 1× sampled/transfer-only 2D images with `arrayLayers` 6..60 in multiples of 6 (at most 10 cubes; `maxImageDimensionCube = 4096`); the six face layers are ordered +X, -X, +Y, -Y, +Z, -Z and use the same tightly packed layer-major mip ladder (`arrayPitch = layer_size`). Cube/cube-array images reject colour/depth attachment, storage, multisample, numeric-format and combined flags; partial-mip cube views and all other create flags stay rejected loudly. **G6.6l/G6.6r.4:** `VK_IMAGE_TYPE_3D` images (linear, `arrayLayers=1`, 1×, `extent` width/height 1..4096 and depth 1..256, sampled/transfer-only) support uncompressed `R8G8B8A8_UNORM`/`SRGB`/`UINT`/`SINT`, the scalar shadow formats `R8_UNORM`/`R16_UNORM`/`D16_UNORM`/`D32_SFLOAT`, and bounded 2D-slice ASTC volumes using the 14 standard 2D ASTC footprints (4x4..12x12 UNORM/sRGB, 16-byte blocks, padded `ceil(w/bw) x ceil(h/bh)` edge blocks per slice), and **Batch 14 X1** bounded 2D-slice BC1..BC5 volumes (4x4 blocks, 8-byte BC1/BC4, 16-byte BC2/BC3/BC5, padded edge blocks per slice); each mip level stores `depth_i=max(1,depth>>i)` tightly packed z-slices of `pitch_i*rows_i` bytes (`rows_i` is the block-row count for compressed formats), with `vkGetImageSubresourceLayout` reporting mip `offset`, `rowPitch`, `depthPitch = slice_size`, `size = slice_size*depth_i` and `arrayPitch = 0`. Transfers accept `imageOffset.z`/`imageExtent.depth` with `baseArrayLayer=0`/`layerCount=1`, dense or `bufferRowLength`/`bufferImageHeight`-padded slices, and bounded block-aligned BC/ASTC partial subregions (including per-slice z ranges and padded edge blocks). BC6H/BC7, non-standard ASTC footprints (internal IDs 44..59), reserved footprint IDs 60..63, HDR-profile volumes/HDR `*SFLOAT` formats, numeric/other formats, 3D arrays, attachments, storage, MSAA and create flags (cube or `2D_ARRAY_COMPATIBLE`) are rejected loudly |
| View | `VK_IMAGE_VIEW_TYPE_2D` (one layer, baseArrayLayer selecting the layer), `VK_IMAGE_VIEW_TYPE_2D_ARRAY` (`baseArrayLayer`/`layerCount` range inside the image), `VK_IMAGE_VIEW_TYPE_CUBE` (baseArrayLayer multiple of 6, exactly 6 layers) and `VK_IMAGE_VIEW_TYPE_CUBE_ARRAY` (base multiple of 6, layerCount multiple of 6), with sampled views accepting `baseMipLevel > 0` and valid `levelCount` subsets (shader/descriptor LOD 0 is the view base mip, and arrayed/cube partial-range views use the backward-compatible `MIP_COUNT` bit-15 layer-stride mode with `MIP_STRIDE` carrying the absolute full-image per-layer byte stride; legacy baseMipLevel=0/full-range packing is byte-identical); 2D views of cube images select one face. Cube views require the image's `CUBE_COMPATIBLE` flag; invalid ranges, marker misuse and unsupported single-level forms reject loudly. **G6.6l** adds `VK_IMAGE_VIEW_TYPE_3D` for `VK_IMAGE_TYPE_3D` images only (`baseArrayLayer=0`, `layerCount=1`); 1D views, 3D views on 2D images, and 2D/2D_ARRAY/CUBE views on 3D images are rejected loudly. A shader `sampler2D` requires a 2D view, `sampler2DArray` a 2D_ARRAY view, `samplerCube[Array]` a CUBE/CUBE_ARRAY view, `sampler3D` a 3D view, and matching arrayed/volume/cube view dimensions fail loudly at dispatch. |
| Sampler | `VK_FILTER_NEAREST`/`VK_FILTER_LINEAR` (mag == min), `CLAMP_TO_EDGE`, `REPEAT`, `MIRRORED_REPEAT`, `CLAMP_TO_BORDER` and (with `VK_KHR_sampler_mirror_clamp_to_edge`/`samplerMirrorClampToEdge`) `MIRROR_CLAMP_TO_EDGE` on U/V/W (`mipmapMode` nearest/linear, `mipLodBias` in `[-8, 8]` as Q4.4; `maxSamplerLodBias` reports 8). **G6.6f:** implicit sampling computes a signed Q16.16 log2 LOD from the fragment derivatives on the TMU (`rho == 0` maps to -128 levels so magnification LOD remains negative), adds signed `mipLodBias`, then clamps to `[minLod, maxLod]`; the two clamps are stored as integer mip levels (`round(clamp(x, 0, 15))`, 15 = `VK_LOD_CLAMP_NONE`), a documented bounded quantization. For cube/cube-array gradients the compiler projects direction-space screen derivatives onto face-local (s,t) using the TMU face table/major-axis tie rules before `TEX.GRAD`/`TEX.CUBE`; 3D gradient LOD includes W derivatives scaled by depth (in both anisotropy and non-anisotropic LOD selection) when W traces to a smooth/noperspective fragment input or linear expression. CLAMP_TO_BORDER accepts transparent black, opaque black and opaque white. **G6.6e/G6.6i/G6.6o/G6.6p:** `compareEnable` with every `VkCompareOp` (0 NEVER..7 ALWAYS) and `anisotropyEnable` with `maxAnisotropy` quantized to 1/2/4/8 (`maxSamplerAnisotropy` reports 8). Anisotropy is a bounded rotated elliptical filter with an explicit budget of at most 8 sub-samples (32 raw bilinear fetches per mip). For `TEX.GRAD` (`OpImageSampleImplicitLod`/`OpImageSampleDrefImplicitLod`) the TMU forms the signed 2×2 derivative covariance in Q16.16 (derivative components scaled by descriptor width/height, saturated to ±0x7fffffff), selects the major eigenvector as the tap axis, chooses the mip LOD from the minor footprint length (`isqrt(lambdaMin<<16)`, biased/clamped through the implicit-LOD path), and selects 1/2/4/8 taps from squared-eigenvalue tiers `lambdaMax >= 4/16/64*lambdaMin` capped by `maxAnisotropy` (zero minor length uses the maximum). Ellipse taps sit one texel apart across N texels and rotate by `(cos,sin)` Q16.16 (fallback +U when the eigenvector is degenerate); each tap is nearest or 16-bit-weighted bilinear, with seamless cross-face cube taps and 2D array/cube/cube-array support. Explicit `TEX`/`TXL` have no derivative source and retain the fixed U axis with the historical sub-texel offsets extended to odd sixteenths for 8 taps. Non-anisotropic `TEX.GRAD` keeps the original L-infinity LOD and single-tap contract. **G6.6p:** for volume/3D descriptors `TEX.GRAD` reads the optional `rc` register pair as signed raw `(ddx_w, ddy_w)`, scales them by depth, derives the W footprint `wLen = max(|ddx_w*depth|, |ddy_w*depth|)`, selects 1/2/4/8 W taps by the `wLen`/in-plane-minor length ratio (zero minor uses the sampler maximum, zero `wLen` keeps one W slice), and caps the total sub-samples `uvTaps*wTaps` at 4 for linear filtering (each 3D sample is 8 raw fetches, so at most 32 raw taps) or 8 for nearest filtering; W taps use centred `(2*s+1-N)*32768` Q16.16 offsets and the implicit-LOD minor length is `min(uvMinor,wLen)` when `wLen!=0`, else `uvMinor`. Fixed-axis `TEX`/`TXL` volumes use `min(maxAnisotropy,budget)` UV taps with one W slice. Compare+anisotropy is supported for depth formats on 2D, 2D-array, cube/cube-array (`TEX`, `TEX.GRAD`, `TEX.CUBE`) and volumes: each tap is a nearest or 2x2 compare/PCF lookup and the 0/255 results are averaged by the same exact equal-tap weights, separate from colour filtering. Unnormalized coordinates, `maxAnisotropy` above 8, anisotropy on integer/BC/ASTC formats and anisotropy with TLD remain rejected loudly, as are compare on colour, depth without compare, compare with TLD (except the bounded R8/R16/D16/D32 raw-depth TLD path in §5.7a), raw cube compare+TXL (non-cube compare TXL with explicit `ra+2` Lod and `ra+3` reference is supported, including 3D volumes) and legacy `TEX.GRAD` cube compare without `rc`. **G6.6g:** integer sampled images require `VK_FILTER_NEAREST`, nearest `mipmapMode`, an integer border colour (`VK_BORDER_COLOR_INT_*`), and no compare/anisotropy/trilinear blend; legacy RGBA8 UINT/SINT/A8B8G8R8 encodings support packed multi-mip ladders with nearest mip selection, while non-legacy integer formats remain single-mip; linear filtering, linear mipmapMode, float border colours, compare and anisotropy are rejected loudly at submit |
| Descriptor | `VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER` (shader `sampler2D`/`sampler2DShadow`/`usampler2D`/`isampler2D`/`sampler2DArray`/`sampler2DArrayShadow`/`usampler2DArray`/`isampler2DArray`, G6.6k `samplerCube`/`usamplerCube`/`isamplerCube`/`samplerCubeArray`/`usamplerCubeArray`/`isamplerCubeArray`, and G6.6l `sampler3D`/`usampler3D`/`isampler3D`), `SAMPLED_IMAGE` and non-arrayed separate `SAMPLER` bindings: SPIR-V `OpTypeSampler` + `OpSampledImage` pairs a separate image and sampler through a compiler-allocated merged 48-byte TEX descriptor slot (distinct `(image,sampler)` pairs get distinct slots so multiple samplers per image work within the 32-slot table; immutable samplers, push descriptors, update templates and descriptor copies are handled; exhaustion and separate-sampler descriptor arrays reject loudly, as do YCbCr separate-sampler combinations). The compiler records the SPIR-V sampled type, arrayed, Cube and 3D-volume dimension; the ICD requires `usampler2D[Array]`/`usamplerCube[Array]`/`usampler3D`↔`R8G8B8A8_UINT`, `isampler2D[Array]`/`isamplerCube[Array]`/`isampler3D`↔`R8G8B8A8_SINT`, float↔non-integer formats, and a matching view type (2D vs 2D_ARRAY vs 3D, CUBE vs CUBE_ARRAY, cube vs non-cube vs volume) exactly for the shader dimension. Volume descriptors accept sampler anisotropy (G6.6p) and the W address mode comes from `VkSamplerCreateInfo::addressModeW` |
| SPIR-V | `OpTypeImage`/`OpTypeSampler`/`OpTypeSampledImage` (2D or Cube, Arrayed=0/1, non-MS, sampled=1; `Depth=1` for shadow samplers; sampled element type 32-bit float, uint or int), `OpLoad` of `UniformConstant` (including separate non-arrayed `OpTypeSampler` bindings combined by `OpSampledImage` through compiler-merged TEX descriptor slots), `OpImageSampleImplicitLod` (float only), `OpImageSampleDrefImplicitLod`/`DrefExplicitLod` (Lod 0 or Grad; nonzero/dynamic Dref Lod without Offset/MinLod lowers to native compare `TXL` for non-cube 1D/2D/2D-array/3D forms with explicit Lod in `ra+2` and reference in `ra+3`, while cube/cube-array and Offset/MinLod forms use the bounded compare `TEX.CUBE`/`TEX.GRAD` synthesized-LOD paths; raw cube compare+TXL remains unsupported), `OpImageSampleExplicitLod` (constant +0 Lod -> `TEX`/Lod-0 path, any other/dynamic float Lod -> `TXL`, or Grad -> `TEX.GRAD` for float colour/compare 2D/array/cube/3D), `OpImageFetch` (+ `OpImage` extraction; constant/dynamic 32-bit Lod on 1D/1D-array/2D/2D-array/3D sampled images via the additive TLD mip encoding `imm18=0x20|GPR`, including legacy multi-mip RGBA8 integer formats; legacy Lod 0/omitted keeps `imm18=0`; non-legacy integer single-mip fetch Lod, texel-buffer, multisampled and non-integer Lod types reject loudly; a bounded project-specific Cube/CubeArray `OpImageFetch` extension accepts an integer `ivec3 (layer, u, v)` flattened face/layer coordinate with explicit constant/dynamic i32 Lod (the standard SPIR-V/GLSL cube-fetch form does not exist; offsets and Sample operands reject loudly), `OpImageQueryLod` (1D/1DArray/2D/2DArray/3D/Cube/CubeArray and shadow spatial-coordinate forms lowered to existing ALU/FPU LOD math with isotropic L-infinity or anisotropic minor-axis covariance footprint, 3D W-min, cube face projection, bias/minLod/maxLod and nearest-vs-linear rounding; flat-coordinate, multisampled, `maxAnisotropy > 8` and unsupported forms reject loudly), `OpVectorTimesScalar`. Cube/cube-array explicit/implicit gradient sampling lowers direction derivatives projected to face-local `(s,t)` through the shared face table/major-axis tie rules; 3D gradient sampling propagates U/V/W derivatives (W scaled by depth) into the LOD selection. **Bounded offset/projection slice:** `OpImageSampleProjImplicitLod`/`ProjExplicitLod`/`ProjDrefImplicitLod`/`ProjDrefExplicitLod` divide consumed `(u[,v][,w])` and Dref by the trailing `q` using an RTL-compatible bit/Newton reciprocal (no `FDIV`), with quotient-rule implicit derivatives and loud rejection of arrayed/cube projection. `ConstOffset` (0x8) and `Offset` (0x10) are accepted on sampling ops and `OpImageFetch`/`OpImageRead`/`OpImageWrite`; fetch/storage offsets are integer coordinate adds (never layer), while normalized sampling offsets are scaled by the selected mip-level descriptor dimensions (computed per level, including trilinear pairs) and lowered to existing per-level `TEX`/`TXL`/`TEX.GRAD` intrinsics with x2 blend in the shader. `MinLod` (0x80) is accepted on all sampling forms with a constant or dynamic float operand and `shaderResourceMinLod` is advertised; the compiler folds the clamp into the same per-selected-mip `TXL`/compare `TEX.GRAD`/`TEX.CUBE` shader arithmetic (no new ISA/TMU/RTL word), legacy multi-mip RGBA8 integer descriptors clamp through their mip range (single-mip integers clamp to level 0), and pipeline creation gates on the enabled `shaderResourceMinLod` feature. ConstOffsets, Cube offsets, Sample/texel qualifiers outside the bounded slice and offsets with mismatched component counts reject loudly. Normalized array layer / cube-array index coordinates are clamped in the shader to `[0, layers-1]` / `[0, cubes-1]` before the existing TMU conversion (raw out-of-range TMU layer operands still fault). **G6.6r** adds explicit image-gradient (`textureGrad`/`OpImageSampleExplicitLod` Grad) and explicit/nonzero LOD (`textureLod` -> `TXL`, with explicit `ra+2` Lod and `ra+7` W/layer) lowering for `sampler3D`/`usampler3D`/`isampler3D` and 2D/array/cube forms; legacy RGBA8 integer sampled formats support multi-mip nearest sampling (`TEX.GRAD`/`TXL`/`TLD`), while non-legacy integer formats remain single-mip; gradients on unsupported single-mip integer images and mismatched gradient widths fail loudly. Arrayed sampling/fetch requires a 3-component coordinate (vec3/ivec3 for sample/fetch, vec4 for array shadow where the reference is the separate Dref operand) and lowers to additive array intrinsics (`@aurora.texture_sample_array`, `..._grad_array`, `..._dref_array`, `..._dref_grad_array`, `..._fetch_array`, integer `i32` variants) carrying the layer in AISA operand slot `ra+7`. **G6.6k/G6.6o** Cube/CubeArray requires a vec3 direction (vec4 x/y/z + cube index for cube array) and lowers to `@aurora.texture_sample_cube[_array]`, `..._grad_cube[_array]`, `..._dref_cube[_array]` (explicit Lod 0), `..._dref_grad_cube[_array]` (implicit Lod and explicit nonzero/dynamic Lod via `TEX.CUBE` opcode 9 with the compare reference in `rc`; explicit Lod emits synthesized isotropic per-level gradients through the same path), and integer `..._sample_i32_cube[_array]`; the direction z is in AISA operand slot `ra+6` and the cube-array index in `ra+7`. bounded cube/cube-array integer `OpImageFetch` lowers to TLD selector 4 with flattened face/layer validation; implicit-LOD cube/cube-array shadow compare requires a fragment-input x/y derivative source (otherwise it fails loudly with the UV-derivative diagnostic); explicit nonzero/dynamic Dref Lod on cube/cube-array uses the bounded compare `TEX.CUBE` synthesized-LOD path without requiring derivative inputs, while offsets, Sample and projection operands remain loud rejects. **G6.6l/G6.6p** `Dim=3D` (non-arrayed) images require a vec3/ivec3 coordinate `(u,v,w)` and lower to additive `@aurora.texture_sample_3d`, `..._grad_3d`, `..._dref_3d`, `..._dref_grad_3d`, `..._sample_i32_3d`, `..._fetch_3d` and `..._fetch_i32_3d` intrinsics; the normalized W / signed TLD z is carried in AISA slot `ra+7`. 3D implicit LOD propagates the U/V derivatives and, when W traces to a smooth/noperspective fragment input or a linear expression of one, also passes the W derivatives into the `rc` register pair of `TEX.GRAD` (zero W gradients when W derives from `gl_FragCoord`/non-derivable expressions); the shared 3D anisotropy contract then applies the bounded UV/W tap budget. Integer 3D supports nearest multi-mip sampling for legacy RGBA8 formats (non-legacy integer formats remain nearest/single-mip); 3D `OpImageSampleDref*` (SPIR-V depth compare) is accepted with explicit Lod, explicit Grad or UV-gradient implicit LOD (plus optional W gradients under the same contract; nonzero Dref Lod without Offset/MinLod uses native compare `TXL` with explicit Lod in `ra+2` and reference in `ra+3`, while Offset/MinLod keeps the bounded compare `TEX.GRAD` synthetic-LOD path), but GLSL 450 has no `sampler3DShadow` type so the Vulkan GLSL surface cannot spell 3D shadow compare (it is tested through raw AISA/TMU/emulator/RefBackend, SPIR-V lowering, and G6.6r patched-SPIR-V draws on the ICD RefBackend/RTL; no GLSL source surface is claimed). Integer results must be `uvec4`/`ivec4` matching the sampled type with no implicit float conversion; supported legacy multi-mip RGBA8 integer images accept nearest implicit/explicit LOD and `texelFetch` through integer TEX.GRAD/TXL/TLD, while non-legacy integer formats stay single-mip and reject multi-mip use loudly. Implicit float samples require a UV coordinate whose gradient is derivable from a smooth/noperspective fragment input (directly or through add/sub/mul/negate and vector composition); otherwise pipeline creation fails loudly; for cube implicit sampling the bounded contract uses the x/y direction derivatives. Image Bias/ConstOffsets/Sample operands and gradient ops on unsupported single-mip integer images are rejected; MinLod clamps through the normal integer mip range (single-mip clamps to level 0); unsupported sampled types, arrayed 3D storage images and mismatched result types fail loudly |
| AISA | class-5 `TEX` (explicit LOD/descriptor bias; implicit LOD = `TEX.GRAD`), `TXL` (explicit F32 LOD in `ra+2`; non-cube depth compare adds the reference in `ra+3` and uses `rb` for the descriptor) and `TLD` (unfiltered texel fetch, with optional explicit mip selection via `imm18=0x20|GPR` signed per-lane i32 Lod in the existing bias slot; legacy `imm18=0` remains mip 0) executed by the RefBackend texture unit and the RTL TMU: `ra/ra+1` = (u,v) or (x,y), `ra+2` = the depth-compare reference for compare-enabled `TEX` (and explicit Lod for compare-enabled non-cube `TXL`, with the reference in `ra+3`; for `TEX.GRAD`, `ra+2..ra+5` are gradients), **additive arrayed layer / 3D W coordinate in `ra+7`** (F32 bits for `TEX`/`TXL`/`TEX.GRAD`, signed i32 for `TLD`; ignored by non-arrayed/non-volume descriptors and absent from old 2D encodings), **G6.6k cube direction z in `ra+6`** (F32 bits), **G6.6p optional `TEX.GRAD` `rc` as the first of two registers holding raw `(ddx_w, ddy_w)` on volume descriptors** (ignored outside volume/anisotropy). Bounded **cube/cube-array TLD** uses the same class-5 opcode 3 with two additive forms: gather (G6.6x) uses `ra+0/1` = direction x/y F32, `ra+2` = signed tap selector 0..3 (R/G/B/A), `ra+6` = direction z F32, `ra+7` = signed i32 cube array index (when arrayed; ignored for a single cube); integer cube/cube-array texel fetch uses `ra+2` = selector 4, `ra+0/1` = signed i32 `(u,v)` texel coordinates, `ra+6` = signed i32 flattened face/layer index (0..layerCount-1), no direction mapping, and the optional TLD Lod operand in `ra+4` via `imm18=0x20|GPR`; both use `rb` = constant-bank TEX descriptor offset (compiler places it in `ra+3`) and `rd..rd+3` = RGBA after view swizzle (or raw recoverable D32 depth in channel 0, zero G/B, alpha 1.0 for compare-enabled `D32_SFLOAT`). Raw cube compare `TXL` faults code 1; cube explicit-Lod depth compare uses `TEX.CUBE` synthesized gradients. Cube/cube-array implicit-LOD shadow compare uses class-5 opcode 9 `TEX.CUBE`: `ra+0/1` = direction x/y, `ra+2..5` = derivatives, `ra+6` = direction z, `ra+7` = cube index (when arrayed), and `rc` = the per-lane compare reference (the legacy `TEX.GRAD` cube-compare form without `rc` faults descriptor code 1). `rb` = constant-bank TEX descriptor offset, `rd..rd+3` = RGBA F32 (or raw zero/sign-extended 32-bit integer words for `RGBA8_UINT/SINT`) |

TEX descriptor ABI (48 bytes, little-endian, filled by the ICD at draw/
dispatch time):

| Offset | Field |
|---|---|
| `0x00` | `u64` device address of texel (0,0) / first block |
| `0x08` | `u32` width (1..4096) |
| `0x0c` | `u32` height (1..4096) |
| `0x10` | `u32` row pitch in bytes (for BC: bytes per 4-row block line; for ASTC: bytes per block row) |
| `0x14` | `u32` filter (0 nearest, 1 linear) |
| `0x18` | `u32` address mode U (0 clamp-to-edge, 1 repeat, 2 mirrored repeat, 3 clamp-to-border) |
| `0x1c` | `u32` address mode V |
| `0x20` | `u32` format (0 RGBA8_UNORM, 1 RGBA8_SRGB, 2 RGBA8_UINT, 3 RGBA8_SINT, 4/5 BC1 UNORM/SRGB, 6/7 BC2, 8/9 BC3, 10 BC4, 11 BC5, 12 R8_UNORM, 13 R16_UNORM, 14 D16_UNORM, 15 D32_SFLOAT, 16/17 ASTC 4x4 UNORM/SRGB, 18/19 ASTC 6x6 UNORM/SRGB, 20/21 ASTC 8x8 UNORM/SRGB, 22/23 ASTC 5x4, 24/25 ASTC 5x5, 26/27 ASTC 6x5, 28/29 ASTC 8x5, 30/31 ASTC 8x6, 32/33 ASTC 10x5, 34/35 ASTC 10x6, 36/37 ASTC 10x8, 38/39 ASTC 10x10, 40/41 ASTC 12x10, 42/43 ASTC 12x12 (even UNORM, odd sRGB); **G6.6r.6 additive internal 64..77 ASTC HDR RGBA16F** standard 2D footprints 4x4..12x12 in order (64=4x4, 65=6x6, 66=8x8, 67=5x4, 68=5x5, 69=6x5, 70=8x5, 71=8x6, 72=10x5, 73=10x6, 74=10x8, 75=10x10, 76=12x10, 77=12x12; nearest 2D TEX/TEX.GRAD/TLD single-mip; mapped to Vulkan `*_SFLOAT_BLOCK` by Batch 14 X1); 96..101/102..119 YCbCr planar IDs (see YCbCr section); **additive depth/stencil input-attachment IDs 120..127**; **additive generic-format IDs 128..166** (R5G6B5/A1R5G5B5/A2B10G10R10 UNORM/UINT, R8/R8G8/R16/R16G16/R16G16B16A16/R32/R32G32/R32G32B32A32 UNORM/SNORM/UINT/SINT/SFLOAT, packed UFLOAT B10G11R11 IDs 164 / E5B9G9R9 ID 165, and packed RGBA10X6 UNORM ID 166; non-compare R16_UNORM uses ID 158 while compare-enabled R16_UNORM shadow sampling keeps legacy ID 13) for bounded nearest single-mip 2D/2D-array/cube/cube-array TEX/TLD sampling/fetch, 4x/8x MSAA sampler2DMS fetch and raw block-texel views; **167..174 single-plane packed 4:2:2 YCbCr IDs** (see YCbCr section); see `docs/vulkan-rtl-backend.md` and `docs/06` §109/§116/§117/§123/§124)) |
| `0x24` | `u32`: bits 0..14 = mip count (0/1 = one level, up to 13); bit 15 = backward-compatible partial-range arrayed/cube view layer-stride mode (`MIP_STRIDE` carries the absolute full-image per-layer byte stride and view mips remain packed relative to the descriptor base; bit 15 clear keeps legacy packing byte-identical); high 16 bits = layer/face count (1..256 when flags bit 7 is set; 6 for a single cube with bit 7 clear; 6..60 in multiples of 6 with flags bit 27 set; **G6.6l:** base depth 1..256 when flags bit 28 is set; 0 for old non-arrayed 2D descriptors) |
| `0x28` | `u32` bytes between mip levels (0 = packed ladder, else level i = base + i*stride; BC/ASTC strides must be block-aligned: 8/16 bytes; in `MIP_COUNT` bit-15 layer-stride mode this holds the absolute full-image per-layer byte stride) |
| `0x2c` | `u32` flags: bit0 sRGB decode, bit1 trilinear mip blend, bits 2..3 border colour (0 transparent black, 1 opaque black, 2 opaque white), bits 4..5 anisotropy exponent (0 = 1x, 1 = 2x, 2 = 4x, 3 = 8x; this is the sampler maximum used by the G6.6o covariance/eigen-ratio tap selection), bit6 depth compare enable, **bit7 arrayed descriptor coordinate (G6.6j 2D array / G6.6k cube array; layer count in the MIP_COUNT high 16 bits)**, bits 8..15 signed Q4.4 LOD bias, bits 16..18 `VkCompareOp` (0..7), bits 19..22 implicit `minLod` and bits 23..26 `maxLod` quantized to integer mip levels (15 = `VK_LOD_CLAMP_NONE`/mips-1), **bit27 cube descriptor (G6.6k)**, **bit28 volume/3D descriptor (G6.6l; high 16 bits of MIP_COUNT = base depth)**, **bits 29..30 W address mode (0 clamp, 1 repeat, 2 mirror, 3 border; valid only with bit28, zero otherwise)**, **bit31 bounded ASTC HDR-profile selector on even ASTC footprint IDs 16..59 (G6.6r.2; rejected elsewhere; additive 64..77 RGBA16F formats reject bit31)**. The 48-byte layout is unchanged and derivative normalization uses the descriptor width/height |

Level 0 uses `width/height/row pitch`; level *i* has `max(1, width>>i)` ×
`max(1, height>>i)` and a tightly packed row pitch of `width_i*bpp` (4 for
RGBA8, 1/2/4 for R8/R16,D16/D32, or `ceil(width_i/bw)*blockBytes` for BC
4x4 or the selected ASTC footprint) in the packed layout. The ICD writes exactly this ladder.

**G6.6s four-slice texture requester profile (opt-in).**  With
`AURORA_TMU_SLICES=2|4` (`AURORA_TMU4=1` for 4) the CU maintains 2 or 4
bounded requester context slots and assigns each texture instruction round-robin to
the next free slot (`min(warps, slots)` can be outstanding concurrently; the
default 2-warp fast CU still rotates through all four slots).
`TmuSliceScheduler` buffers one request per slot, round-robins buffered slots
into the existing `TextureUnit` sampler/cache (per-CU 4 KiB or opt-in shared
L1T), routes the response back only to the owner slot with sampler
backpressure, and exposes per-slot `reqs`/`resps`/`texels`/`faults` plus
stall/issue-wait cycles in the disjoint `TMU_SLICE_*` window
(`0x2160..0x21bf`).  The sampler is shared, so texel/LOD/format/fault behavior
is identical to the single-TMU path; this is an opt-in requester-breadth
slice, with physical four-TMU/SM replication and a shared instruction cache
remaining open.  **G6.6q.3** adds an opt-in bounded shared read-only L0
texture line cache (`AURORA_SHARED_L0T=1`, implies `AURORA_SHARED_L1T=1`)
layered in front of the shared L1T service: default 2 KiB 2-way/16-set
64-byte-line exact-LRU cache with 2 MSHRs, cross-port hits/merges,
hit-under-miss, response-FIFO/downstream backpressure, host/device line
invalidation with fill poisoning, global invalidates for both levels and an
L0-only invalidate (`L0T_SHARED_*` window `0x2600..0x265f`, with an in-flight
downstream fill drained/discarded without install).  Its cache/L1T
hierarchy serves the four requester contexts above the existing single shared
sampler datapath; it does not add instruction-cache sharing or physical
four-sampler replication.  The default one-slice model and all checked-in
cycle contracts remain unchanged.

**G6.6j array layout:** for an arrayed descriptor (flag bit 7) each layer
holds a complete mip ladder at `layerBase = texelBase + layer * layerStride`,
where `layerStride` is `mipStride * mipCount` when `mipStride != 0` and the
packed total of all `mipCount` levels when `mipStride == 0` (the ICD always
uses 0, so `layerStride` is the tight sum of level pitches × rows for that
format, including BC/ASTC block geometry). Level *i* of layer *l* is at
`layerBase + (mipStride ? i*mipStride : packedMipOffset(i))`. The ABI layer
coordinate is not floating-point-filtered across layers: for normalized
sampling `TEX`/`TXL`/`TEX.GRAD` convert the per-lane F32 at `ra+7` with the
exact integer contract `layer = floor(x + 0.5)` (ties toward +infinity, NaN/
infinity/|x|>=128 invalid); `TLD` uses the signed i32 at `ra+7` directly.
Nearest/linear/trilinear/anisotropy/compare/BC/ASTC paths clamp and filter
inside the selected layer only. Vulkan leaves out-of-range array-layer
sampling undefined/robust; this implementation deterministically faults with
code 3 when the rounded layer is outside `[0, layerCount)`, matching TLD
out-of-range faults. Out-of-range formats,
unaligned BC/ASTC bases/pitches/strides (8/16-byte block alignment), integer formats with linear filtering,
sRGB/trilinear flags, mip levels, TXL or implicit LOD (`TEX.GRAD`),
depth formats without compare, compare on a colour format, TLD with
compare (except the bounded raw-depth TLD path), raw cube compare+TXL,
anisotropy on integer/BC/ASTC formats, anisotropy with TLD and
TEX.CUBE on non-cube/non-compare descriptors, and reserved flags fault
loudly with descriptor code 1; TLD out-of-range coordinates fault with code
3. G6.6p accepts compare+anisotropy on depth formats and anisotropy on
volume descriptors; the bounded 3D/W contract is exact per `docs/22` and
`docs/vulkan-rtl-backend.md`. Anisotropy codes 0..3 map to the sampler maxima
1/2/4/8. Integer
CLAMP_TO_BORDER returns integer 0/1 channel words (transparent black 0,0,0,0;
opaque black 0,0,0,1; opaque white 1,1,1,1), not float bit patterns.

**G6.6k cube/cube-array contract (normative).** A cube descriptor sets flag
bit 27, reserves `MIP_COUNT` bits 16..31 to the total face-layer count (6 for a
single cube, 6*N for a cube array up to 60), and gives each face layer a
complete packed mip ladder (face order +X, -X, +Y, -Y, +Z, -Z). Cube sampling
reads F32 direction bits `x = ra+0`, `y = ra+1`, `z = ra+6`; when bit 7 is set
it also reads the F32 cube-array index in `ra+7`. Each direction component is
converted to an unsigned fixed-point magnitude with the exact integer contract
`mag = floor(min(|component|, 64) * 65536)` (NaN -> 0, infinity -> 64.0,
subnormals floored, sign from the F32 sign bit) and a signed two's-complement
sign. The major axis is selected by unsigned magnitude with ties ordered X
then Y then Z, and the face plus signed `sc`/`tc` follow the public
Vulkan/GLSL cube table: +X face 0 `sc=-z tc=-y`; -X face 1 `sc=+z tc=-y`;
+Y face 2 `sc=+x tc=+z`; -Y face 3 `sc=+x tc=-z`; +Z face 4 `sc=+x tc=-y`;
-Z face 5 `sc=-x tc=-y`. With `ma = |major|` and signed fixed-point
`sc`/`tc`, the returned Q16.16 face-local S/T coordinates are
`sQ = floor(((ma + sc) * 32768) / ma)` and
`tQ = floor(((ma + tc) * 32768) / ma)` (range 0..65536, equal to
`(sc/ma + 1)/2` in Q16.16). The sampled face layer is `face` for a single cube
or `face + cubeIndex*6` for a cube array, where `cubeIndex = floor(x + 0.5)`
ties toward +infinity over the per-lane F32 in `ra+7` validated against
`layerCount/6` (out-of-range/NaN/infinity -> code 3). An all-zero/NaN
direction deterministically faults code 3. Derived S/T always lie in [0,1],
and G6.6n maps out-of-face filter taps across cube edges within the same cube
(seamless bilinear/trilinear/TEX.GRAD-anisotropy/BC/ASTC/compare; single-tap
nearest stays face-edge clamped; cube-array taps change only the face offset,
never the cube index; cube faces must be square, non-square descriptors fault
code 1). Cube descriptors accept bounded `TLD` gather taps (direction x/y/z,
tap selector 0..3 in `ra+2`, signed cube index in `ra+7`, descriptor offset in
`ra+3`; zero/NaN direction and out-of-range cube index fault code 3, a tap
selector outside 0..3 faults code 1, and compare-enabled `D32_SFLOAT` returns
raw depth in channel 0 for `DrefGather`) and the bounded project-specific
integer cube/cube-array texel-fetch form (selector 4 in `ra+2`, signed i32
`(u,v)` in `ra+0/1`, signed i32 flattened face/layer in `ra+6`, optional
explicit signed i32 Lod via `imm18=0x20|GPR`; layer/u/v/Lod bounds fault
code 3, selectors outside 0..4 fault code 1); all other cube `TLD` uses and
reserved flags fault descriptor code 1. Cube shadows support
explicit Lod 0 `TEX` compare (reference in `ra+2`) and implicit-LOD
`TEX.CUBE` compare (opcode 9, gradients in `ra+2..5`, reference in `rc`);
legacy cube compare `TEX.GRAD` without the reference-register encoding faults
code 1, while compare+anisotropy is supported per tap (G6.6p). Cube `TEX.GRAD` uses the derivative/LOD
contract over the x/y direction derivatives (the z derivative is outside the
8-slot operand block), with the same rotated elliptical anisotropy and
seamless cross-face taps; `TEX`/`TXL`/`TEX.GRAD`/`TEX.CUBE` all share the
same face mapping, mip ladder, and layer selection.

**G6.6l volume contract (normative).** A volume descriptor sets flag bit 28,
reserves bit 7 and bit 27 to zero, puts the base depth in `MIP_COUNT` bits
16..31 (1..256), and puts the W address mode in flags bits 29..30 (bits
28..30 are rejected on non-volume descriptors; bit 31 is always reserved).
The normalized W coordinate is passed per lane in `ra+7` as F32 bits for
`TEX`/`TXL`/`TEX.GRAD` or signed i32 z for `TLD`, using the same Q16.16
clamp/repeat/mirror/border transform as U/V (`coordQ16(w, wrapW)`); if the W
mode is CLAMP_TO_BORDER and W is outside [0,1], the sample returns the
descriptor border colour (or compare against the border depth) exactly like
U/V. Mip level *i* has width `max(1, width>>i)`, height `max(1, height>>i)`
and depth `max(1, depth>>i)`, with `depth_i` slices packed consecutively at
`slice_size_i = pitch_i * rows_i`; a packed ladder's total is
`sum_i slice_size_i * depth_i`. The ICD exposes this layout through
`vkGetImageSubresourceLayout` (`offset = mip base`, `rowPitch = pitch_i`,
`depthPitch = slice_size_i`, `size = slice_size_i * depth_i`,
`arrayPitch = 0`). Transfer copies support `imageOffset.z` and
`imageExtent.depth` inside the mip with `baseArrayLayer=0`,
`layerCount=1`, and dense or `bufferRowLength`/`bufferImageHeight`-padded
slices (buffer slice stride = `rowLength * imageHeight * bpp`, with
`rowLength=0`/`imageHeight=0` using the extent). Sampling is exact Q16.16:
nearest selects `clamp(floor(q*dim/65536))` in all three axes; linear filters
U/V bilinearly on each of the two clamped z slices (`floor(qw*depth/65536 -
0.5)` and the next slice, with the low-16-bit W fraction) using the existing
single-rounding 2D formula, then blends the two 8-bit slice results with
`(b0*(65536-tz) + b1*tz + 32768) >> 16` (up to 8 taps; no cross-slice
bleed beyond the defined interpolation). Trilinear mip blending applies the
same rule to the chosen mip pair. Integer volume formats use nearest/fetch
only with raw zero/sign-extended `uvec4`/`ivec4` words; `TLD` requires
`0 <= x < width`, `0 <= y < height`, `0 <= z < depth` and faults code 3
otherwise; out-of-range normalized W is wrapped/clamped/bordered by the W
address mode. `TEX.GRAD` uses the U/V derivative contract plus optional W
derivatives in the `rc` register pair (G6.6p; zero W gradients when absent)
and its bounded UV/W anisotropy budget; mip selection still halves depth.
Non-standard ASTC volume footprints (internal format
IDs 44..59), reserved footprint IDs 60..63, HDR-profile volumes, arrayed/cube
volume flags, depth formats without compare, and unsupported anisotropy
combinations (integer/BC/ASTC/TLD, compare on colour, compare with TLD on
volumes; non-cube compare TXL including 3D volumes is supported) fault
descriptor code 1;
out-of-range/NaN/inf W is never a random slice (it follows the address mode,
and border handles NaN/inf as outside). 3D shadow compare (`R8/R16/D16/D32`
with compare flag) uses the same per-tap compare, nearest or trilinear PCF
and bounded UV/W anisotropy contract; the shared TMU/emulator/RefBackend/
compiler implement `OpImageSampleDref*` for Dim=3D, though GLSL 450 does not
define a `sampler3DShadow` spelling; **G6.6r** exercises 3D shadow compare on
the Vulkan ICD RefBackend and RTL paths through a patched SPIR-V fixture
(`OpTypeImage` Dim=2D -> 3D with Depth=1 and Dref operand redirected to the
0.5 constant) for both implicit LOD and explicit Lod 0, in addition to the
raw differential and TMU bench (the GLSL source spelling remains absent).

Depth compare (`format` 12..15, `flags` bit6 set, `VkCompareOp` in bits
16..18) evaluates `reference compareOp value` (the reference is the left
operand, like GLSL `texture(sampler2DShadow, vec3)`). UNORM formats quantise
the reference to the stored integer domain as
`round(clamp01(ref) * maxv)` and compare integers; D32 compares IEEE-754 bit
patterns with ordered comparisons. Nearest returns 0/1 F32; linear averages a
2×2 set of 0/255 comparison results with the same exact Q16.16 weights as
colour bilinear filtering (documented 2×2 PCF, not hardware multi-tap PCF).
The result is replicated to all four components. CLAMP_TO_BORDER compares
against border depth 0 (transparent/opaque black) or 1 (opaque white).
Non-compare sampling of depth formats is rejected.

BC decode is an exact integer contract shared by the RTL, the Python emulator
and the RefBackend (`sw/vulkan/src/backend/bc_decode.h`): RGB565 expands by bit
replication; BC1/BC2/BC3 colour interpolation is truncating
`(2*c0+c1)/3`/`(c0+2*c1)/3`, BC2/BC3 always four-colour, BC1 three-colour with
transparent black when `color0 <= color1`; BC3/BC4 alpha uses the 8-value
(`a0>a1`) or 6-value+0/255 mode with truncating `/7` and `/5`; BC2 alpha is
four nibbles expanded as `a*17`; BC4 returns R only and BC5 R/G. Filtering
operates on the decoded RGBA8 values, and sRGB BC formats decode the filtered
8-bit result exactly like the RGBA8 sRGB path.

**Bounded ASTC decode (G6.6h/r/r.2/r.4).** The exact integer contract is shared
by the RTL TMU (`AstcDecode.scala`), the Python emulator
(`sw/aurora_asm/astc.py`) and the RefBackend
(`sw/vulkan/src/backend/astc_decode.h`). Supported descriptor format words are
all 14 standard 2D footprints 4x4, 5x4, 5x5, 6x5, 6x6, 8x5, 8x6, 8x8, 10x5,
10x6, 10x8, 10x10, 12x10 and 12x12 (16..43) plus the eight bounded
non-standard 2D footprints 6x4, 4x6, 7x5, 8x7, 9x8, 9x9, 11x9 and 11x11
(descriptor IDs 44..59; 60..63 reserved and rejected; the Vulkan ICD format
enum still exposes only the 14 standard `VkFormat` tokens), UNORM and sRGB
(16-byte blocks;
block address row `y/bh`, column `x/bw`, texel inside block `(x%bw, y%bh)`;
the 16-byte block is extracted from the resident 64-byte cache line without a
second fetch). Partial-footprint edge images use the padded
`ceil(w/bw) x ceil(h/bh)` block grid; the full-level upload includes those
edge blocks, sampling clamps only at image edges and indexes the block-local
footprint `(x%bw, y%bh)`; block alignment remains 16 bytes. The
supported block subset is: 2D LDR void-extent blocks (UNORM16 colour, reserved
bits 10..11 must be 1, dynamic-range bit 9 must be 0, extent coordinates
validated or all-ones); every valid 2D block mode whose weight grid fits the
footprint and whose weight stream is 24..96 bits with at most 64 weights; all
12 weight ranges (bits/trit/quint combinations), exact integer-sequence
decoding/unquantization, 1, 2, 3 or 4 partitions (hash52 pattern selection,
shared CEM or class/M per-partition CEM selector with additional CEM bits
below the weight stream, 4-way `d` partition term, <=18 endpoint integers),
dual-plane weights with the 2-bit CCS selector (dual-plane four-partition
blocks are illegal), and LDR endpoint modes
0, 1, 4, 5, 6, 8, 9, 10, 12 and 13 (luminance/RGB/RGBA direct, base+offset,
base+scale, blue contraction and clamping). Weight infill uses the ASTC
fixed-point bilinear formula (`Ds = (1024 + floor(bw/2))/(bw-1)`, grid-space
4:4 corners, `w00..w11` with rounding +8) and endpoint interpolation uses
`C = floor((C0*(64-i) + C1*i + 32)/64)` with 16-bit `C0/C1` expanded by bit
replication (`(c<<8)|c`) in linear mode and `(c<<8)|0x80` for sRGB RGB
endpoints; the top 8 bits feed the same filtering/sRGB-LUT path as BC.
Filtering happens on the decoded RGBA8 values in encoded space, exactly like
BC. Descriptor flag bit 31 opts into a **bounded ASTC HDR profile** on even
(UNORM) ASTC footprints only (odd/sRGB, non-ASTC and sRGB-flag combinations
fault code 1): HDR endpoint modes 2, 3, 7, 11, 14 and 15 plus HDR void-extent
blocks decode with exact integer LNS endpoint unpacking, 16-bit interpolation,
LNS-to-FP16 conversion and a documented saturating round-to-nearest
FP16->UNORM8 conversion (LDR endpoints inside an HDR-profile descriptor stay
linear). The bit-31 path is a bounded HDR-block-to-RGBA8 contract; **G6.6r.6**
adds a separate bounded ASTC HDR-profile RGBA16F readback/sampling contract via
additive internal descriptor format IDs 64..77 (64=4x4, 65=6x6, 66=8x8,
67=5x4, 68=5x5, 69=6x5, 70=8x5, 71=8x6, 72=10x5, 73=10x6, 74=10x8,
75=10x10, 76=12x10, 77=12x12; standard 2D footprints only, non-standard
44..59/60..63 and 78+ rejected). `decode_hdr_f16` returns four IEEE binary16
words: LNS channels use exact integer `lns_to_half`, LNS-off linear 16-bit
channels (LDR endpoints and CEM14 alpha) map by exact integer
round-to-nearest-even `unorm16_to_half(C / 65536)`, HDR void-extent returns
raw half words and LDR void-extent expands `(c<<8)|c`. The shared
`half_to_f32_bits` / `astc_half_to_f32` / `AstcDecode.halfToF32` conversion
maps binary16 to binary32 bit-for-bit (signed zero, subnormals, Inf and NaN
payloads) for TMU/emulator/RefBackend nearest TEX/TLD output. The bounded
G6.6r.6 slice supports only 2D single-layer nearest filtering, one mip and
TEX/TEX.GRAD/TLD (nearest only: `TEX.GRAD` is accepted because the one-mip
surface makes the filter footprint moot; no sRGB, trilinear, compare,
anisotropy, array/cube/volume, TXL, bit31 profile flag or dual-plane blocks:
all fault/reject code 1 loudly). Existing UNORM/sRGB/RGBA8 and bit31 HDR-profile-to-UNORM8 paths are
unchanged; the additive IDs are internal descriptor/test formats, not Vulkan
`VkFormat` tokens. Without bit 31 HDR endpoint modes/void-extent, dual-plane
four-partition blocks, blocks requiring more than 18 endpoint values,
reserved/illegal block encodings, weight grids exceeding the footprint and
insufficient endpoint bits are rejected deterministically with descriptor/block
fault code 1 (RefBackend `IllegalInstruction`, emulator
`AstcError`/`ILLEGAL_INSTRUCTION`) rather than returning garbage. At G6.6r.6 only the 14
standard ASTC LDR `VkFormat` tokens were exposed; **Batch 14 X1** now also
exposes the 14 Vulkan ASTC HDR `*_SFLOAT_BLOCK` tokens as the bounded 2D
single-layer/single-mip nearest sampled/transfer surface over internal IDs
64..77 (format queries, transfer and loud invalid-view/filter/mip/array/cube/
attachment/storage rejection are covered by `texture_astc_hdr_host`/`_rtl`).
Non-standard footprints, 3D ASTC block footprints and attachment/storage usage
remain rejected loudly. G6.6r.2/G6.6r.5 extend the bounded compressed-copy
contract to both ASTC and BC1..BC5: the ICD accepts block-aligned partial
2D/array subregions (x/y offset multiple of the 4x4 BC or ASTC footprint,
extent multiple of the footprint or ending at the mip edge, optional
block-aligned `bufferRowLength`/`bufferImageHeight` with padded row/slice
strides, padded edge blocks copied whole, and block-aligned image-to-image
subrects with matching format/type/layerCount) for buffer<->image and
image<->image copies; BC1/BC4 buffer offsets align to 8-byte blocks and
BC2/BC3/BC5 to 16-byte blocks, BC UNORM/sRGB pairs remain exact-format (no
format conversion), and ASTC volumes retain block-aligned per-slice z ranges
at the G6.6r.5 slice; **Batch 14 X1** adds bounded BC1..BC5 2D-slice volumes
(same block-aligned per-slice z-range/partial rules; BC6H/BC7 remain rejected).
Misaligned offsets/extents, block-unaligned
or too-small strides/buffer offsets, out-of-range regions, overlaps and
compressed format/layer mismatches are rejected loudly. The shared decoder's opt-in
`volume` contract accepts only standard 2D footprints 16..43 (UNORM/sRGB) and
rejects non-standard footprints (44..59), reserved IDs (60..63), HDR-profile/
HDR blocks and dual-plane blocks loudly; 2D-slice ASTC volumes address each z
slice at `slice_base = mip_base + z * pitch * block_rows`, use the same
block-local `(x%bw, y%bh)` decode and padded edge blocks, and support
depth-halving mips, nearest/linear/trilinear U/V/W filtering, TLD z fetches and
bounded block-aligned z-slice transfers. The per-texel decode is identical to
the 2D slice contract; there are no 3D ASTC block footprints. **Batch-13
rptmux S3.3** adds additive internal descriptor IDs `64..77` (the same 14
standard 2D footprints as nearest-only RGBA16F surfaces) and `78..91` (the
same footprints as bounded 2D-slice RGBA16F volumes). The shared Python,
RefBackend, Scala/RTL decoder converts each decoded LNS endpoint channel with
exact integer rounding to binary16 and returns exact half→float32 output; only
one mip level, nearest filtering and 2D or volume `TEX`/`TLD` are accepted, and
sRGB/trilinear/compare/anisotropy/array/cube/ASTC-HDR-profile flags are loud
code-1 rejections. Reserved IDs `60..63`, out-of-subset BC6H/BC7 IDs `92..95`
and true 3D ASTC blocks remain loudly rejected; `TEXTURE_FORMAT_MAX` is 91 and
the existing LDR RGBA8/BC/ASTC contract is unchanged.

Limits are deliberate and documented rather than silent: **G6.6r** explicit
`textureLod` lowers nonzero/dynamic float Lod to `TXL` (nonzero/dynamic Dref
`textureLod` without Offset/MinLod lowers to native compare `TXL` for non-cube
1D/2D/2D-array/3D forms with explicit `ra+2` Lod and `ra+3` reference;
cube/cube-array and Offset/MinLod forms use compare `TEX.GRAD` or `TEX.CUBE`
with a synthesized per-level LOD footprint, and raw cube compare+TXL remains
unsupported) and explicit `textureGrad` lowers to `TEX.GRAD`
(including W gradients on volumes); **bounded offset/projection slice** adds
`ConstOffset`/`Offset` on sampling/fetch/storage instructions and
`OpImageSampleProj*` with per-selected-mip normalized offsets, quotient-rule
projected derivatives and RTL-compatible software reciprocal; **MinLod slice**
adds the `MinLod` operand on sampling forms with enabled
`shaderResourceMinLod` (dynamic/constant clamp folded into the same
per-selected-mip shader arithmetic; single-mip integer clamps to level 0);
all use existing `TEX`/`TXL`/`TLD`/`TEX.GRAD`/`TEX.CUBE` intrinsics only (no
ABI/RTL change). `ConstOffsets`, cube offsets, arrayed/cube projection and offset
combinations outside the bounded checked shapes reject loudly; `OpImageFetch` accepts constant and dynamic 32-bit Lod
on non-integer 1D/1D-array/2D/2D-array/3D sampled images through the existing
TLD instruction with `imm18=0x20|GPR` selecting a per-lane signed i32 mip
level (legacy Lod-0/omitted fetch stays `imm18=0`; out-of-range Lod faults
code 3; non-legacy single-mip integer fetch Lod, texel buffers, multisampled
images and non-integer Lod reject loudly).  A bounded project-specific integer
Cube/CubeArray `OpImageFetch` contract (`ivec3(layer,u,v)`, flattened face/layer
selector, explicit i32 Lod via the same TLD selector 4 encoding) executes on
RefBackend, emulator and RTL TMU with loud bounds/selector faults; offsets,
Sample operands, non-integer coordinate types and standard cube direction
fetches reject or fault loudly. Projected/first-mip offset sampling and
MinLod use the same per-level `TXL`/compare-`TEX.GRAD` blend and are not
claimed for anisotropic samplers beyond the fixed-axis `TXL` footprint. The
MinLod shader-sided level selection uses the Euclidean per-screen-axis
derivative magnitude (including volume W) before clamping; non-MinLod
implicit `TEX.GRAD` retains the TMU L-infinity approximation. The
offset/MinLod path reads the integer descriptor `mipLodBias`/`minLod`/`maxLod`
fields from `TEXTURE_FLAGS` (fractional filter LOD-clamp bits are not
represented in the front-end). The RefBackend legacy RGBA8/BC sampler routes
CLAMP_TO_BORDER through the exact border path and accepts the volume W
`MIRROR_CLAMP_TO_EDGE` bit31/W=2 descriptor encoding (shared descriptor
contract unchanged).
implicit LOD propagates derivatives from smooth/noperspective fragment inputs
and is computed on the TMU. G6.6e adds
depth compare (all `VkCompareOp`s, R8/R16/D16/D32, nearest/2×2-linear PCF) and
bounded anisotropy filter; G6.6o implements derivative covariance/eigenvector
rotated elliptical anisotropy with minor-axis LOD and a 1/2/4/8-tap budget
while `TEX`/`TXL` retain the fixed U axis (extended to 8 taps). There are no multisample images and no multisample array images;
bounded 2D arrays (`arrayLayers` up to 64), cube/cube-array images (6..60 face
layers in multiples of 6) and bounded 3D volumes (`VK_IMAGE_TYPE_3D`,
depth 1..256, `arrayLayers=1`) are implemented for the sampled formats above
(RGBA8 UNORM/SRGB/UINT/SINT, BC1..BC5, bounded ASTC LDR all 14 standard 2D
footprints plus bounded partial ASTC copies, R8/R16/D16/D32 shadow; volumes
accept the uncompressed RGBA8/UINT/SINT and shadow formats plus bounded
2D-slice standard-footprint ASTC and BC1..BC5 and reject non-standard/HDR ASTC,
BC6H/BC7/numeric loudly) with sampled/transfer usage
only, no array/volume attachments or storage images; sampled partial-mip/
baseMipLevel>0 2D_ARRAY/CUBE/CUBE_ARRAY views are supported by the bounded
view slice with view-relative LOD 0 and the layer-stride marker mode. Cube filtering is seamless across face edges within one cube (G6.6n; square
faces, non-square descriptors fault code 1; cube-array taps stay on the same
cube), cube shadows accept explicit Lod 0 and implicit-LOD `TEX.CUBE`
compare with seamless compare taps, and cube `TEX.GRAD` uses the bounded x/y
derivative contract; volume `TEX.GRAD` likewise uses only U/V derivatives
and supports the bounded W-gradient/anisotropy contract; G6.6r.3 decodes
generic four-partition ASTC through the shared RGBA8 contract (dual-plane
four-partition and >18-endpoint-integer blocks remain loud faults), while
Vulkan ASTC HDR `*_SFLOAT_BLOCK`/RGBA16F float surfaces remain out of scope
(only the internal additive TMU/descriptor RGBA16F IDs 64..91 are provided),
3D ASTC block footprints, BC6H/BC7 and compressed 3D BC volumes remain loud
rejections, and unexposed non-standard footprint IDs 60..63 remain reserved.
Separate `SAMPLED_IMAGE` + `SAMPLER` bindings are supported through compiler-merged TEX descriptor slots (non-arrayed scalars; separate-sampler arrays and YCbCr separate combinations reject loudly). Integer support for separate-sampler forms remains limited to RGBA8 UINT/SINT and A8B8G8R8 aliases (nearest-only; legacy aliases allow mips, other integer formats single-mip); combined-image-sampler R8/R8G8 and wider integer formats use the bounded additive generic descriptor path (see `docs/vulkan-rtl-backend.md`).
sRGB decode is applied to the filtered 8-bit result (including alpha), so
bilinear sRGB edges are a documented approximation; linear-space filtering
and ROP sRGB encode are deferred.
perspective-correct varying interpolation; TEX only performs the lookup.
MSAA is implemented by the separate G6.5 increment described in §5.3. The
texture increment itself still samples only 1× images. The exact commands,
test results and the textured-cube evidence are in
[`../sw/vulkan/README.md`](../sw/vulkan/README.md#textures-and-samplers).

### 5.2 Storage images (G5 increment + G5.xa/G5.xc/S6.1/Batch-15 R2 bounded format and atomic breadth)

This increment adds `VK_DESCRIPTOR_TYPE_STORAGE_IMAGE` for a **single 2D
layer** with seventeen bounded texel formats: RGBA8_UNORM (float load/store),
RGBA8_UINT/RGBA8_SINT (packed unsigned/signed 8-bit component load/store, no
atomics), R32_UINT (unsigned 32-bit load/store plus all eight image atomics),
R32_SINT (signed 32-bit load/store plus nine signed image atomics), RGBA16F
(packed binary16 load/store with exact f16↔f32 conversion), plus the
**Batch-15 R2** narrow storage-only group `R8_UINT/SINT`, `R16_UINT/SINT/SFLOAT`
and `RG16_UINT/SINT/SFLOAT` (scalar and packed 8/16-bit integer or exact half
load/store; no atomics). There is
no sampled-image shortcut: the compiler records the binding as `StorageImage`
plus the shader texel format, the pipeline layout must declare `STORAGE_IMAGE`,
and the ICD fills a separate storage-image descriptor rather than a TEX
descriptor.

| Piece | Implemented subset |
|---|---|
| Image | 2D or bounded single-mip 3D (`image3D`) linear, 1×, `arrayLayers=1`, `mipLevels=1` for the storage view, `VK_IMAGE_USAGE_STORAGE_BIT` (optionally with transfer usage); must be in `VK_IMAGE_LAYOUT_GENERAL` at dispatch. 3D storage views are single-mip `VK_IMAGE_VIEW_TYPE_3D`; `VK_EXT_image_sliced_view_of_3d` slices shift the descriptor base and depth only for `STORAGE_IMAGE` descriptors. `VK_FORMAT_R8G8B8A8_UNORM/SINT/UINT`, `VK_FORMAT_R32_UINT/SINT/SFLOAT`, `VK_FORMAT_R16G16B16A16_SFLOAT/UINT/SINT`, `VK_FORMAT_R8_UINT/SINT`, `VK_FORMAT_R16_UINT/SINT/SFLOAT` and `VK_FORMAT_R16G16_UINT/SINT/SFLOAT` are supported. RGBA8_UNORM accepts the broad colour/transfer/sampled/storage union; RGBA8_UINT/SINT accept `STORAGE \| TRANSFER_SRC \| TRANSFER_DST` or `SAMPLED \| TRANSFER_SRC \| TRANSFER_DST` (never both); all other listed formats are storage-only and accept `STORAGE \| TRANSFER_SRC \| TRANSFER_DST` with STORAGE required (no sampled/colour-attachment/mip/array/MSAA use); narrow R8/R16/RG16 images require a 4-byte-multiple total byte size (odd tails reject loudly) |
| View | `VK_IMAGE_VIEW_TYPE_2D`, full subresource, no swizzle; bounded 3D uses `VK_IMAGE_VIEW_TYPE_3D`, `levelCount=1`, `layerCount=1`, `baseArrayLayer=0` (sliced view optional) |
| Descriptor | `VK_DESCRIPTOR_TYPE_STORAGE_IMAGE`; a sampler is forbidden; update-time validation requires STORAGE usage, one of the supported formats and 1×/one mip. At dispatch the descriptor format must match the shader's `OpTypeImage` format (RGBA8_UNORM/UINT/SINT, R32_UINT/SINT/SFLOAT, RGBA16F/UINT/SINT or R8/R16/RG16 UINT/SINT/SFLOAT) or submit fails with `VK_ERROR_INITIALIZATION_FAILED` |
| SPIR-V | `OpTypeImage` with `Sampled=2`, dim 2D, non-array, non-MS, format `Rgba8` (SPIR-V `Unknown` maps to RGBA8 for the original default), `Rgba8ui`/`Rgba8i`, `Rgba16f`/`Rgba16ui`/`Rgba16i`, `R32ui`/`R32i`/`R32f`, `R8ui`/`R8i`, `R16ui`/`R16i`/`R16f`, `Rg16ui`/`Rg16i`/`Rg16f`; `OpImageRead`, `OpImageWrite`, `OpImageQuerySize` for all seventeen formats, including bounded `Dim=3D` storage images (`image3D`/`uimage3D`/`iimage3D`) with `ivec3` coordinates and 3-component querySize; 3D `OpImageQueryLevels` is accepted and 3D `OpImageTexelPointer`/atomics reject loudly. `OpImageTexelPointer` (sample=0) and image atomics are supported for R32_UINT (`IAdd`, `UMin`, `UMax`, `And`, `Or`, `Xor`, `Exchange`, `CompareExchange`), R32_SINT (`IAdd`, `ISub`, `SMin`, `SMax`, `And`, `Or`, `Xor`, `Exchange`, `CompareExchange`) and scalar R32_SFLOAT (`OpAtomicExchange`, `OpAtomicLoad`, `OpAtomicStore`, `OpAtomicFAddEXT`, `OpAtomicFMinEXT`, `OpAtomicFMaxEXT`); the result element signedness must match the integer format. `OpImageQuerySizeLod`, `OpImageQueryLevels`, `OpImageQuerySamples`, RGBA32F/RGBA32UI/R16G16_UNORM/other formats, narrow-format/RGBA8_UINT/SINT/RGBA16F/RGBA8_UNORM atomics, float16/float64/vector/sparse float atomics, signed/unsigned selector mismatches on a signed format and unsupported opcodes (`OpAtomicSMin`/`SMax` on R32_UINT, increment/decrement/flag ops) are rejected with a diagnostic at pipeline creation |
| Decode/write | RGBA8_UNORM load expands four UNORM bytes with `uitofp`/`fmul(1/255)` and writes clamp → `×255` → `+0.5` → `F2I.U32`. RGBA8_UINT/SINT load unpacks the four little-endian bytes into four u32/s32 components (SINT sign-extends each byte); store clamps each component to `[0,255]`/`[-128,127]` and packs the four bytes into one word. R32_UINT and R32_SINT `imageLoad` return `(word, 0, 0, 1)` per the Vulkan missing-component substitution contract `(0,0,0,1)` (the raw 32-bit word is identical for both signednesses); `imageStore` writes only the red component and discards G/B/A. RGBA16F texels are two little-endian words (`R\|G<<16`, `B\|A<<16`): `imageLoad` widens each binary16 component exactly to binary32 (preserving NaN payloads, subnormals and signed zeros) and `imageStore` converts binary32 to binary16 with round-to-nearest-even, overflow to infinity and canonical quiet NaN (sign preserved, payload 0x200). R32_UINT/R32_SINT image atomics implement the listed 32-bit RMW selectors with pre-update return values and modulo-2^32 ADD/SUB |
| Lowering | The shader gets the storage-image descriptor's constant-bank byte offset. RGBA8_UNORM/UINT/SINT and both R32 formats emit a guarded 32-bit `LDG`/`STG` of `base + y*rowPitch + x*4`; RGBA8_UNORM uses `@aurora.storage_image_{load,store,dim}`, R32 uses `@aurora.storage_image_{load_u32,store_u32}`, integer RGBA8 uses `@aurora.storage_image_{load,store}_rgba8u32`/`_rgba8s32`, and R32_UINT/R32_SINT use predicated `ATOM.*.U32`/`ATOM.*.S32` (`ADD/SUB/MIN/MAX/AND/OR/XOR/EXCH/CAS` from `@aurora.storage_image_atomic[_array]` / `@aurora.storage_image_atomic_s32[_array]`). Scalar R32_SFLOAT exchange lowers to predicated `ATOM.EXCH.U32`, load/store to predicated `LDG`/`STG.U32` plus `bitcast`, and add/min/max to a bounded CAS loop over `ATOM.CAS.U32` with FPU `FADD`/`FMIN`/`FMAX`. RGBA16F emits two predicated 32-bit `LDG`/`STG` at offsets +0/+4 with stride 8 from `@aurora.storage_image_{load,store}_rgba16f[_array]` (the load returns the two words as an i64 pair); the f16↔f32 conversion is emitted as integer ALU (`CLZ`/shift/mask/select), not `F2F.F16`/`F2F.F32`, because the RTL build has no FP16 conversion unit. Batch-15 narrow R8/R16/RG16 loads use predicated `LDG.U8/S8/U16/S16` of `base + y*rowPitch + x*bpp` from `@aurora.storage_image_{load,store}_b8[_array]`/`_b16[_array]`; narrow stores clear and set the containing aligned 32-bit word with two predicated existing `ATOM.*.U32` AND/OR operations (disjoint lane byte masks commute; no new ISA word) so the same words execute byte-exact on RefBackend and RTL. `imageSize` loads width/height (and depth for 3D) with `LDC`. 3D accesses add `z*(rowPitch*height)` to the same guarded `LDG`/`STG` sequence with Z clamp/OOB zero-discard. No new instruction class is introduced |
| Robust access | Coordinates are clamped into `[0,width)×[0,height)` (and `[0,depth)` for 3D) for addressing; an out-of-range RGBA8_UNORM read returns `(0,0,0,0)` and out-of-range write is discarded. For R32 the raw guard returns zero, so component substitution yields `(0,0,0,1)`, writes are discarded and atomics are predicated off and return zero. For RGBA8_UINT/SINT an out-of-range load returns zeroed components (SINT zero-extended guard) and stores/atomics are predicated off; for RGBA16F both words are zeroed, yielding `(0,0,0,0)` floats (all +0.0 bits), and out-of-range stores are discarded. Under `robustImageAccess2` (see §5.4) OOB components zero/discard with the same per-format rules. The AISA guard is a `SETP.EQ` on the clamp difference plus predicated `LDG`/`STG`/`ATOM`, so both RefBackend and the RTL execute the same words |
| ABI | Storage-image descriptor at `0x1000 + slot*32`: u64 texel base, u32 width, u32 height, u32 row pitch in bytes, u32 format (`0 = RGBA8_UNORM`, `2 = RGBA8_UINT`, `3 = R32_UINT`, `4 = R32_SINT`, `5 = RGBA16F`, `6 = RGBA8_SINT`, `7 = R32_SFLOAT`, `8 = RGBA16_UINT`, `9 = RGBA16_SINT`, `10..17 = R8_UINT/R8_SINT/R16_UINT/R16_SINT/R16_SFLOAT/RG16_UINT/RG16_SINT/RG16_SFLOAT`; IDs 1 and other values rejected), u32 flags (`STORAGE_IMAGE_FLAG_RB_SWAP`) followed by u32 3D depth (`STORAGE_IMAGE_DEPTH=0x1c`, zero for 1D/2D; 32-byte layout and existing offsets unchanged). The ordinary descriptor-table slot still carries `{base,size}` |
| RTL | Executes through the ordinary memory/atomic path (32-bit `LDG`/`STG` and bounded global `ATOM` LSU sequence; no new ISA/MMIO/RTL block ABI or Scala change). The Verilator host-launch path is Nx1x1, so the RTL evidence uses a 64×1 RGBA8 variant and 32×1 R32_UINT, R32_SINT (load/store and atomics), RGBA8_UINT, RGBA8_SINT, RGBA16F and R32_SFLOAT scalar float32 buffer/shared/image atomic variants; the storage-image lowering itself is identical to the 2D-block host path |

**Limits and deferrals.** Only the seventeen listed formats, one layer, one
mip level, 1×. RGBA32F/RGBA16_UNORM/R16G16_UNORM/RGBA8_SNORM and other
formats, arrayed/cube images, mipmapped storage images, 3D storage descriptor
arrays and 3D `OpImageTexelPointer`/image atomics, sparse images, formatless
(`Unknown` with non-RGBA8 layout) descriptors, narrow-format/RGBA8/RGBA16F
image atomics, float16/float64/vector/sparse float atomics, unsigned
image atomics on R32_SINT and signed image atomic min/max on R32_UINT, 64-bit
image atomics, image atomic increment/decrement/flag ops and unsupported
opcodes are deferred and rejected loudly. Narrow R8/R16/RG16 storage images require a 4-byte-multiple
image byte size and use guarded 32-bit ATOM clear/set for stores; distinct-lane
writes to different bytes of one word are safe, while same-byte concurrent
non-atomic stores remain an ordinary shader data race. The RGBA8 UNORM write contract clamps to `[0,1]` and
rounds; NaN maps to zero through the saturating conversion; integer RGBA8
stores clamp/saturate per component (documented implementation-defined
conversion for this bounded increment). The 4× MSAA subset is in §5.3.

**Batch-15 residual compute breadth (R1/R3/R4/R5).** Read-only compute
uniform buffer blocks (`layout(std140/std430) uniform Block { ... }`) are
supported with static and 16-byte-aligned non-zero dynamic offsets, core
`robustBufferAccess` all-or-nothing guards and `robustBufferAccess2` component
guards; uniform-block stores, missing `Block`, storage/uniform descriptor
kind mismatches and misaligned dynamic offsets reject loudly (R1).
`storagePushConstant16/8` are advertised and 16/8-bit scalar plus exact half
bit-pattern push constants execute on both backends; `storageInputOutput16`
and 16-bit graphics stage I/O remain rejected (R3). `VK_KHR_shader_subgroup_extended_types`
is advertised with flat and Vulkan 1.2 `shaderSubgroupExtendedTypes = TRUE`;
bounded signed/unsigned 8/16-bit subgroup reductions, broadcasts, shuffles and
quad operations execute, while Float64 and clustered/partitioned reductions
reject loudly (R4); `VK_KHR_shader_subgroup_rotate` (spec version 2) adds
wave32 `OpGroupNonUniformRotateKHR` over scalar/vector signed/unsigned
8/16/32/64-bit integers, 16/32-bit floats and bool, unclustered and with
non-zero power-of-two `ClusterSize` (values above wave32 are SPIR-V undefined
behavior but accepted over the full subgroup). Scalar 8/16/32/64-bit integer, boolean and 16/32-bit float
`OpSpecConstantOp` folding supports arithmetic/div/mod/negate/not,
bitwise/logical, shifts, comparisons, select, UConvert/SConvert/Bitcast and
FConvert ops with 1/2/4/8-byte typed specialization overrides; zero-divisor,
out-of-width shift, mismatched override sizes and unsupported result/operand
types reject loudly (R5). Evidence:
`g5_residual_host`/`g5_residual_rtl` (6208-byte Ref-vs-RTL dump, 0 byte
differences, eight 32-lane RTL kernels `1001, 1001, 20457, 2025, 3049, 1001,
1001, 2025` cycles), `test_extensions`/`test_conformance`
matrices and `llvm_compiler`. Owned files and per-slice gaps are recorded in
[`06-verification.md`](06-verification.md) §13.

### 5.3 4×/8× MSAA and MRT (G6.5/G6.12)

The host `RefBackend`/ICD and the RTL path implement **fixed-pattern 4× and 8×
MSAA** for RGBA8/RGB10A2/sRGB8_ALPHA8/RGBA16 colour (RGBA16 attachment 0
only) and D24/D24S8/D32/D32S8 depth/stencil render-pass attachments, and
G6.12/G6.5c extend the same path to **1–4 mixed-format colour targets sharing
one depth attachment**. G6.5b adds per-sample 8-bit stencil on D24S8/D32S8
and MSAA fast clear for colour, depth and stencil; G6.5c adds exact
per-format colour resolve, depth/stencil resolve attachments and dynamic
colour/all-or-none resolves plus combined D24S8/D32S8 depth/stencil resolve
(one shared resolve view when both aspects resolve). The `samples` field accepts `VK_SAMPLE_COUNT_1_BIT`,
`VK_SAMPLE_COUNT_4_BIT` and `VK_SAMPLE_COUNT_8_BIT`; every other count is
rejected with `VK_ERROR_FEATURE_NOT_PRESENT`.
`VkPipelineMultisampleStateCreateInfo::rasterizationSamples` must equal the
render pass sample count. G6.5h implements `alphaToCoverageEnable` and
`alphaToOneEnable` for the bounded 4×/8× MSAA path (the `alphaToOne` device
feature is advertised true); both are rejected with
`VK_ERROR_FEATURE_NOT_PRESENT` at 1× and any other sample count, and are
never silently ignored. Alpha-to-coverage uses the unmodified target-0
fragment shader source alpha quantised to attachment 0's storage format:
normalised alpha `a/amax` covers sample `s` (0-based, lowest ids first) iff
`a * N >= (s + 1) * amax` — an ordered threshold mask where alpha 0 drops every
sample, alpha 1 keeps all N, and alpha-to-coverage intersects the raster
coverage, pipeline sample mask and `gl_SampleMask` output. Alpha-to-one
replaces each active colour target's source alpha field with its format
maximum (1.0) before blending and storage; when both flags are set coverage
uses the original alpha and the stored/blended alpha becomes 1.0.
`sampleShadingEnable = VK_TRUE` accepts any finite
`minSampleShading` in `(0, 1]` at 4×/8× (values `<= 0`, `> 1`, NaN and
infinity are rejected with `VK_ERROR_FEATURE_NOT_PRESENT` at pipeline
creation). The number of covered samples shaded per pixel is
`N = max(1, ceil(minSampleShading * rasterizationSamples))`; the rasterizers
deterministically select the lowest `min(N, covered_count)` covered sample ids
at each pixel, shade each selected sample at its sample position, and
replicate the lowest selected sample's colour and depth to the remaining
covered samples of the same primitive (uncovered samples stay unchanged).
Thus `minSampleShading = 1.0` is the legacy all-samples-per-pixel case, while
e.g. 4× with 0.25/0.5/0.75 shades 1/2/3 samples and 8× with 0.25/0.5/0.75
shades 2/4/6 samples. The core `sampleRateShading` feature is advertised true.
G6.5i upgrades `Centroid`-qualified fragment inputs (`Centroid`, optionally
combined with `NoPerspective`) to deterministic **averaged centroid**
interpolation. For non-sample-shaded 4×/8× MSAA the evaluation point is the
rounded Q16.16 average of the covered sample positions:
`offset = floor((sum(offsets) + floor(count/2)) / count)` (round-to-nearest,
ties toward +infinity) applied independently to x and y over the pixel's
rasterizer coverage mask. A fully covered 4×/8× pixel averages exactly to the
pixel centre `(0.5, 0.5)`; a pixel with zero covered samples is discarded and
never shades. The centroid uses geometric pixel coverage, so pipeline sample
masks, `gl_SampleMask` and alpha-to-coverage affect which samples are written,
not the centroid position. Under sample shading (including fractional
`minSampleShading`) centroid is overridden and every non-flat input is
evaluated at the selected sample position; at 1× the difference is a no-op
because the pixel centre is the sole sample. `Flat` ignores centroid/sample
qualifiers (provoking-vertex value). A SPIR-V `Sample` input decoration
forces per-sample shading (all covered samples) even when `sampleShadingEnable
= VK_FALSE`.

G6.2e extends the RTL interpolation contract from two to **up to four
non-flat (smooth/noperspective) fragment input locations**: blocks 0/1 stay
inline in fragment line 0 words 8..15, and blocks 2/3 are carried in a final
64-byte extension line (bytes 0..15 block 2, bytes 16..31 block 3, zero
padding) emitted after any MSAA/derivative side lines. The 192-byte
triangle-record extension carries the inline block 0/1 pairs; when blocks
2/3 are present the assembler/ICD use a 256-byte triangle record (base
v0/v1/v2, block 1, block 2, block 3 and the 16-byte flat/primitive trailer),
so existing ≤2-block 128/192-byte records and fragment strides stay
bit-compatible. Each of the four blocks is independently smooth,
noperspective or averaged centroid (centroid bits cover all four blocks) and
follows the same MSAA/sample-shading rules; flat locations still use the
provoking value and integer fragment inputs must be flat. A fragment shader
with five or more non-flat input locations, or with unsupported varying
precision (only 32-bit float/integer components are accepted; 64-bit double
inputs are rejected loudly), fails pipeline creation with a diagnostic
naming the limit; a raw RTL job with a missing block/qualifier faults 2.

G6.5i also implements bounded **4×/8× MSAA derivatives**
(`OpDPdx`/`OpDPdy`/`OpFwidth` and implicit-LOD sampling). The contract is a
deterministic forward difference of the **unqualified** smooth/noperspective
interpolation plane: `ddx = plane(anchor + (1,0)) - plane(anchor)` and `ddy =
plane(anchor + (0,1)) - plane(anchor)`, where the anchor is the pixel centre
for non-sample-shaded fragments and the selected sample position for
sample-shaded/fractional records. Neighbour points outside the primitive or
scissor are helper invocations: the plane is extrapolated to the neighbour
anchor at the same sample offset. A centroid qualifier changes only the
interpolated value, never the derivative plane. Derivatives are computed by
the rasterizer before shading, so pipeline sample masks and alpha-to-coverage
gate only the sample writes; derivative-producing fragment records defer
early-Z/Hi-Z loudly to the late-Z ROP (the existing policy). The RTL record
is 64 bytes at 1× without side lines, 128 bytes with either the 1× derivative
line or the MSAA line, 192 bytes with two of {MSAA line, derivative line,
block 2/3 extension} and 256 bytes when all three are present; the derivative
line itself remains 64 bytes at byte 64 (1×) or byte 128 after the MSAA line
and carries only blocks 0/1 even when blocks 2/3 are interpolated. Derivatives
of flat inputs, of non-input expressions, of the third/fourth non-flat
locations and on points/lines are rejected loudly (flat/non-input at
pipeline creation, third/fourth non-flat locations at draw validation).
3/4-block extension records defer early-Z/Hi-Z loudly to the late-Z ROP so
the 64-byte extension line is never lost by record compaction.

| Piece | Implemented subset |
|---|---|
| 4×/8× sample positions | Fixed standard patterns: 4× `(3/8,1/8)`, `(7/8,3/8)`, `(1/8,5/8)`, `(5/8,7/8)`; 8× `(9/16,5/16)`, `(7/16,11/16)`, `(13/16,9/16)`, `(5/16,3/16)`, `(3/16,13/16)`, `(1/16,7/16)`, `(11/16,15/16)`, `(15/16,1/16)` in pixel space, top-left origin |
| Image layout | Linear, N samples per pixel stored contiguously: RGBA8/RGB10A2/sRGB8_ALPHA8 colour at 4 bytes/sample, RGBA16 at 8 bytes/sample and 1× RGBA32F at 16 raw bytes/pixel (1× replace or bounded binary32 float blend; MSAA replace/resolve); D32_SFLOAT and D24S8 depth at `y*rowPitch + (x*N+s)*4`; D32S8 interleaves an 8-byte `{float depth, u8 stencil}` record per sample (`rowPitch = width*N*8`); 1× D16_UNORM is 2 bytes/pixel, X8_D24_UNORM_PACK32 is 4 bytes/pixel with preserved top byte, and S8_UINT is 1 stencil byte/pixel. D24S8 packs depth bits 23:0 and stencil bits 31:24 in each sample word; D32S8 stores the 32-bit depth per sample plus a separate per-sample u8 stencil array at the ROP's N-byte-aligned `stencilBase`. 4×/8× images are render-pass/dynamic-rendering attachments only (no `SAMPLED`, `TRANSFER_SRC`, `TRANSFER_DST`); the 4-byte ROP colour formats and D32_SFLOAT/D24_UNORM_S8_UINT/D32_SFLOAT_S8_UINT depth are multisampled (RGBA16 at attachment 0 only; RGBA32F and D16/X8/S8 are 1× only) |
| Coverage | One edge-function test per sample. With `sampleShadingEnable = VK_FALSE` a pixel emits one fragment when ≥1 sample is covered, shaded once at the pixel centre, and the colour is written to every covered sample; centroid varyings evaluate at the averaged covered-sample centroid. With `sampleShadingEnable = VK_TRUE`, `N = max(1, ceil(minSampleShading * rasterizationSamples))` lowest covered samples emit one fragment record each with depth and smooth/noperspective/centroid varyings at that sample position, flat inputs use the provoking vertex, and the remaining covered samples are replicated from the lowest selected sample; `minSampleShading = 1.0` shades every covered sample. Alpha-to-coverage (4×/8×) intersects each record's raster coverage with the ordered target-0 alpha threshold mask `a*N >= (s+1)*amax` (using the record's own shader alpha under per-sample/fractional shading), the pipeline sample mask and `gl_SampleMask`, and gates per-sample depth/stencil and colour updates for every target uniformly; alpha-to-one forces each target's source alpha to its format maximum before blend/storage. RTL and RefBackend use the same fixed sample positions and selection rule |
| Alpha flags | `alphaToCoverageEnable`/`alphaToOneEnable` are accepted only at 4×/8×; 1× (and 2×/16× counts) are rejected with `VK_ERROR_FEATURE_NOT_PRESENT`. Target-0 alpha is taken from RGBA8/sRGB8_ALPHA8 (8-bit), RGB10A2 (2-bit) or RGBA16 (16-bit); MRT coverage always uses attachment 0 and applies to all targets. Resolves average the resulting per-sample state unchanged; write masks still gate source alpha storage after alpha-to-one |
| Sample qualifiers | `Centroid` (smooth or `NoPerspective`) evaluates at the rounded Q16.16 averaged covered-sample centroid for MSAA non-sample shading and at the selected sample position under sample shading; `Flat` wins over centroid/sample; SPIR-V `Sample` forces full per-sample shading regardless of pipeline `sampleShadingEnable`; `gl_SampleID`/`gl_SamplePosition`/`gl_SampleMaskIn`/`gl_SampleMask` remain per selected-sample record |
| Sample builtins | `gl_SampleID` (sample index), `gl_SamplePosition` (2D sample position within the pixel matching the fixed 4×/8× pattern), `gl_SampleMaskIn` (coverage AND pipeline sample mask), and `gl_SampleMask` output (ANDed with coverage and the pipeline sample mask before the ROP write). These lower to a 16-byte sample-builtins block at the end of the fragment input record; shaders that do not use them keep the existing record stride. Bounded dFdx/dFdy/fwidth and implicit texture LOD are supported at 4×/8× MSAA (including sample-shaded/fractional and centroid-qualified inputs) as forward differences of the unqualified interpolation plane at the pixel-centre or selected-sample anchor; derivative-producing records defer early-Z to late-Z |
| Depth | Per-sample depth test/write into the shared N× depth attachment (D32_SFLOAT keeps the 24-bit RTL depth precision; D24S8 packs 24-bit depth + 8-bit stencil per sample; D32S8 uses full 32-bit depth quantised through the RTL's 24-bit rasterizer depth and a separate per-sample stencil byte); each target shares the same per-sample depth decision. Under sample-rate shading each sample record carries its own sample-indexed depth and colour result |
| Stencil | Per-sample 8-bit stencil test before the depth test with all eight compare functions, pass/fail/depth-fail operations (bounded to the ROP's existing operations: keep/zero/replace/incr-sat/decr-sat/invert/incr-wrap/decr-wrap), read/write masks, and per-sample storage (D24S8 packed in each word's top byte; D32S8 one byte per sample at `stencilBase`). Uncovered or masked-out samples never apply stencil operations |
| Fast clear | 4×/8× ROP fast clear fills 1..4 colour targets in their storage formats (each sample gets the format's clear word(s), RGBA16 alternating low/high words) and D32_SFLOAT/D24S8/D32S8 depth/stencil (stencil clear on D24S8 writes each packed word's top byte, on D32S8 fills N stencil bytes/pixel). Render-pass `loadOp=CLEAR`, `vkCmdClearColorImage`/`vkCmdClearDepthStencilImage` and dynamic-rendering clears use the same ROP clear job at 4×/8× on the RTL path |
| Colour/MRT | 1..4 colour attachments in one batched fragment stream/ROP job, with mixed formats per target at 1× and 4×/8× (RGBA8/RGB10A2/sRGB8_ALPHA8/RGBA16; RGBA16 target 0 only at MSAA; 1× mixed-width 8/16-byte secondary targets supported via the two-line 128-byte record with per-target 16-byte source slots; 1× bounded binary32 float blend on RGBA32F/SFLOAT targets); each active target applies its own per-sample blend mode and channel write mask |
| Resolve | Render-pass `pResolveAttachments` accepts a full 1× matching-format resolve for every colour attachment in canonical attachment-index order (`color_count + has_depth + i`, all-or-none); dynamic rendering accepts the same all-or-none contract using `VkRenderingAttachmentInfo::resolveMode = AVERAGE` and a 1× matching-format `resolveImageView` for every colour attachment (per-attachment `resolveImageLayout`); `vkCmdResolveImage` resolves any single N× colour attachment to a 1× matching-format image. Every resolved colour texel is the exact per-field average `round((s0+...+sN-1)/N)` in the stored format representation: RGBA8 and sRGB8_ALPHA8 average each stored 8-bit channel byte (sRGB stays encoded), RGB10A2 averages its 10:10:10:2 fields, RGBA16 averages its four 16-bit fields; 64-bit RGBA16 storage is 8 bytes per 1× texel. Uncovered samples keep the clear/load value. Per-attachment partial colour resolves are supported: render-pass `pResolveAttachments` may use `VK_ATTACHMENT_UNUSED` and dynamic rendering may use `resolveMode = NONE` for individual slots, leaving the unresolved destination untouched; partial render areas resolve/update only inside `renderArea`. Combined D24S8/D32S8 dynamic depth/stencil attachments require `pStencilAttachment` to reference the same non-arrayed 2D view and `DEPTH_STENCIL_ATTACHMENT_OPTIMAL` layout as `pDepthAttachment`. Depth/stencil resolve attachments are supported through `vkCreateRenderPass2` + `VkSubpassDescriptionDepthStencilResolve` and dynamic `pDepthAttachment`/`pStencilAttachment` `resolveMode`/`resolveImageView`: depth modes are `SAMPLE_ZERO`, `AVERAGE`, `MIN` and `MAX`, and stencil modes are `SAMPLE_ZERO`, `MIN` and `MAX` (stencil `AVERAGE` is rejected loudly); `NONE` for one aspect of a depth/stencil resolve attachment leaves that aspect unchanged, while both modes `NONE` is rejected; when both dynamic depth and stencil modes are non-`NONE` they must share one `resolveImageView` and layout. Depth resolve is defined on the 24-bit depth quantization (D24/D24S8 low 24 bits; D32/D32S8 stored float via `depth24_from_float`), averaged/min/maxed with integer rounding and re-encoded for D32/D32S8 with `depth_from_24`; the resolved stencil is an 8-bit value. Resolve attachments must be 1×, matching format/extent, bound, use COLOR_ATTACHMENT / DEPTH_STENCIL_ATTACHMENT usage and a supported non-UNDEFINED layout; colour resolve views must not alias a colour source; `vkCmdResolveImage` remains colour-only in core Vulkan |
| Validation | Colour/depth sample counts must match; a colour or depth/stencil resolve requires a 4×/8× attachment; 1× mixed-width 8/16-byte secondary MRT targets are supported through the two-line source record while MSAA secondary wide targets (8/16-byte targets beyond target 0, including RGBA16 at 4×/8× MSAA), MSAA float blend, dual-source SRC1 float factors, batched multi-target wide clears and RGBA32F logicOp are rejected loudly; stencil needs D24S8/D32S8 (stencil with D24 or D32_SFLOAT is rejected); combined dynamic depth/stencil requires a matching stencil view; dynamic colour resolve requires every colour attachment to use AVERAGE with a 1× matching-format view (partial or unsupported modes rejected); `minSampleShading <= 0`/`> 1`/NaN/infinity, 1× alpha-to-coverage/alpha-to-one, MSAA points/lines, derivatives of flat inputs, of non-input expressions or of third/host-interpolated locations, depth bounds/bias with MSAA, unsupported resolve modes (stencil `AVERAGE`/unsupported bit combinations, both modes `NONE`, stencil mode on depth-only formats, mismatched dual resolve views), mismatched resolve format/sample count/usage/layout/alias, dynamic-render secondary inheritance/execution mismatches, suspend-resume, mismatched/unsupported partial resolve slots, multisampled sampled/transfer usage and empty sample masks are rejected loudly; framebuffer views must match the render-pass sample count; `rasterizationSamples` must match the render pass |

The rasterizer still has no top-left rule on the host path (a shared edge can
cover a sample twice; the depth test disambiguates when a depth attachment is
present), no far-plane clip and no early-Z at MSAA. On the RTL 1× path the
test-only early-Z pass is stencil-aware on D24S8/D32S8 when the stencil
attachment is invariant across the pass (write mask zero or all stencil ops
`KEEP`); mutating stencil pipelines are deferred loudly to the late-Z ROP, and
the conservative Hi-Z pyramid (8×8 base plus 16×16/32×32 reductions) applies
only to monotone LESS/LEQUAL/GREATER/GEQUAL depth compares without stencil.
Core Vulkan has no
depth/stencil `vkCmdResolveImage`, so depth/stencil resolve uses the render-pass
`VkSubpassDescriptionDepthStencilResolve` extension path (available through
`vkCreateRenderPass2`) or dynamic-rendering depth/stencil resolve; `test_msaa`,
`test_mrt_msaa`, `test_msaa_breadth` and
`test_dynamic_rendering_resolve` verify per-sample depth/stencil directly and
check resolved colour/depth/stencil bytes against their exact contract.

Limits: fixed-pattern 4×/8× only, fractional sample-rate shading selects the
lowest N covered samples and replicates the first selected sample's result to
the remaining covered samples rather than arbitrary per-implementation
subsets, averaged centroid uses the documented Q16.16 round-nearest contract
over the fixed sample pattern rather than arbitrary coverage subsets or
implementation-chosen sample positions, MSAA derivatives use the bounded
forward-difference plane contract at the pixel-centre/selected-sample anchor
(no second-order or per-quad helper-value feedback), alpha-to-coverage uses
the deterministic ordered threshold mapping above (not implementation-chosen
subsets) and alpha-to-one is bounded to the 4×/8× colour path, no
multisampled sampling or copy paths, no MSAA secondary 8/16-byte MRT target,
no MSAA float blend/dual-source SRC1 float factors/RGBA32F logicOp, and
`gl_FragCoord` remains the pixel-centre coordinate while per-sample
interpolation and `gl_SamplePosition` identify the sample offset. Stencil
and fast clear are
bounded to the D24S8/D32S8 operations above (one front=back stencil state, no
stencil reset or separate front/back ops); depth/stencil resolve is bounded to
the depth sample-zero/average/min/max and stencil sample-zero/min/max modes
with 24-bit depth quantization and 8-bit stencil, and dynamic rendering
supports the same combined D24S8/D32S8 attachments and resolve modes with an
per-attachment partial AVERAGE/NONE colour resolve contract. Exact commands and results are in
[`../sw/vulkan/README.md`](../sw/vulkan/README.md#multisample-antialiasing-g65).

### 5.4 Buffer device address, robust access and descriptor arrays (G5 increment + G5.xb bounded RTL BDA)

**Buffer device address (G5.xb bounded RefBackend + RTL SimBackend path).**
`VK_KHR_buffer_device_address` is advertised (and
`VkPhysicalDeviceBufferDeviceAddressFeatures::bufferDeviceAddress` and the
Vulkan 1.2 aggregate field are true) on both the host RefBackend and the RTL
SimBackend.  Capture-replay and multi-device are false and requesting either
is rejected at device creation.  A buffer must be created with
`VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT` and bound; `vkGetBufferDeviceAddress`
returns its 16-byte-aligned device address only when the
`bufferDeviceAddress` feature was enabled at device creation (otherwise the
query returns 0 and BDA pipeline creation returns `VK_ERROR_FEATURE_NOT_PRESENT`).
On the RefBackend the memory model is flat host address space, so the address
is the mapped pointer.  On the RTL SimBackend with `bufferDeviceAddress`
enabled, `Memory` allocates deterministic 64-bit device addresses inside the
simulator image space `[0x00200000, 256 MiB)` and the simulator uses those
addresses directly (the default non-BDA SimBackend relocation/cycle behavior is
unchanged).  Because Vulkan device addresses on that path are image addresses,
they are usable by the RTL physical-storage-buffer memory instructions without
rewriting host pointer graphs; a zero/out-of-window/misaligned address is
rejected instead of silently wrapping.

The compiler maps SPIR-V `PhysicalStorageBuffer` pointers to the ordinary
64-bit AISA global pointer pair: `OpConvertUToPtr` emits `inttoptr i64 -> ptr`
(which the AISA backend lowers to a full 64-bit address pair, also in
narrow-address mode), `OpConvertPtrToU` emits `ptrtoint`, `OpAccessChain`
becomes `getelementptr` (constant offsets stay in the 17-bit immediate; dynamic
indices use the existing 64-bit `IMAD.WIDE` word even when narrow descriptor
addressing is active), and `OpLoad`/`OpStore` become `LDG`/`STG` (including
`LDG.U64`/`STG.U64` and 16-byte-aligned `LDG.128`/`STG.128`) with the full
64-bit address.  Pointer values can also be loaded from and stored to
Function/private variables and `PhysicalStorageBuffer` memory, so bounded
`buffer_reference` temporaries and one-hop node pointers lower without a
special case.  A compile-time mismatch between the access size and a constant
offset is rejected loudly.

Every physical load/store emits a bounded validation guard using only existing
AISA words (`LDC`, 64-bit compares/selects, `IADD64`/`ISUB64`, `AND`, `BSSY`,
`BRA.P`, `BSYNC`, `TRAP`): the access must be naturally aligned and its
`[address, address+size)` range must fall inside the live-allocation window
published at the additive constant-bank offsets `BDA_VALID_BASE`/`BDA_VALID_LIMIT`
(`0x1c10`/`0x1c18`, previously unused, no MMIO/ISA change).  The ICD fills that
window from `Memory::regions()` per dispatch; direct compiler/backend launches
may publish it themselves (SimBackend fills it when left zero).  Null, low,
out-of-window and misaligned accesses fault loudly (AISA `TRAP`, code 6) on
both backends; this is a bounded window check, not per-allocation
per-allocation `robustBufferAccess2` remapping (the advertised `robustBufferAccess2` compiler guard is descriptor-range based).  Core
`robustBufferAccess`/`nullDescriptor` descriptor-buffer guards are unchanged.

**S6.3 generic BDA pointer graphs.** The compiler now also supports
`OpPtrAccessChain`/`OpInBoundsPtrAccessChain` pointer arithmetic (constant or
dynamic element offsets folded into the 64-bit address, including pending
constant offsets on pointer compares/round-trips), `OpPtrEqual`/`OpPtrNotEqual`
(`icmp eq/ne` on the pointer pair), `OpPtrDiff` (word-scaled signed/unsigned
64-bit difference), pointer `OpPhi` (i64 address pair merged through the phi
and converted back with `inttoptr`), pointer values loaded from/stored to
`PhysicalStorageBuffer` memory, and the same `PhysicalStorageBuffer`
scalar/vector loads/stores plus bounded 32/64-bit `@aurora.atomic_i32/i64`
atomics with a null/misaligned physical-address guard (`BSSY`/`TRAP`, plus
barrier sequencing as ordinary AISA `BAR.SYNC`). The compiler emits the same
64-bit AISA pointer pair and range/alignment window guard for both backends;
the new `bda_graphs.comp`, `bda_atomics.comp` and `bda_ptr_ops.spvasm` kernels
run through `test_bda` and the RefBackend/RTL `run_bda_rtl.py` differential
(byte-exact 612-byte output dump). Misaligned constant offsets, writes/atomics
outside the reported allocation window, null/misaligned BDA atomics, and BDA
in graphics pipelines remain rejected loudly (`VK_ERROR_FEATURE_NOT_PRESENT`
at pipeline creation, a compiler diagnostic, or an AISA `TRAP`). There is no
claim of full generic BDA pointer-graph coverage beyond these bounded forms,
and no BDA graphics or per-allocation remapping support.

**Descriptor arrays.** `VK_EXT_descriptor_indexing` is advertised for the
implemented slice only: `shaderStorageBufferArrayNonUniformIndexing`,
`descriptorBindingStorageBufferUpdateAfterBind`,
`descriptorBindingPartiallyBound` and
`descriptorBindingVariableDescriptorCount`.  A descriptor-set layout may
declare a storage/uniform-buffer `descriptorCount` of 1..32; the pipeline
layout reserves that many consecutive 16-byte constant-bank slots.  The
compiler detects a fixed-size array in the descriptor variable and lowers a
dynamic index to `@aurora.buffer_array`: bounded `LDC` pairs selected by
`SETP.EQ` + predicated `MOV`, which keeps the RTL path valid (no `IMAD.WIDE`).
A variable-count binding must be the highest binding; allocation may request
1..descriptorCount elements, and unwritten/partially-bound slots stay zero
(the RefBackend then faults rather than reading an unrelated allocation).
**G5.4 conservative robust access, null descriptors and image descriptor
arrays.** Core `robustBufferAccess` is advertised and enabled per device.  A
compiled robust kernel guards every storage-buffer load/store/atomic against
the descriptor byte range: an access is valid only when
`offset <= range && range - offset >= access_size`; otherwise reads return
zero and stores/atomics are discarded (atomics return zero).  The guard is
all-or-nothing for the whole access, so a 64-bit or 128-bit vector that
partially overlaps the range returns/discards the entire vector.  Out-of-range
descriptor-array indices and null elements (missing in a partially-bound
binding or explicitly written as null) are guarded identically.  Null/robust
guards use the existing predicated AISA memory path and two 64-byte scratch
device allocations whose addresses are published in the constant bank at
`ROBUST_NULL_LOAD_ADDR`/`ROBUST_NULL_STORE_ADDR`; loads select the zero-filled
load scratch, stores/atomics select the discard-only store scratch.  No new
ISA instruction or cache path is added, so RefBackend and RTL SimBackend
execute the same guarded words.

`VK_EXT_robustness2` is advertised with `nullDescriptor=TRUE`,
`robustBufferAccess2=TRUE` and `robustImageAccess2=TRUE` (S6.4); each
requires the `VK_EXT_robustness2` extension to be enabled at device creation
(otherwise creation fails loudly). Vulkan 1.3 core `robustImageAccess` is
accepted as a device feature and maps to the same bounded storage-image OOB
contract. A null buffer, storage
image or sampled image descriptor reads zero and discards writes/stores; a
null sampled image is backed by a valid zero-filled 4 KiB descriptor page
(formats match float/uint/sint/shadow sampled type, 1x1 nearest/clamp, with
the binding's array/cube/volume shape and compare-never for shadow).  Null
storage images report `imageSize = (0,0)`, load zero and discard stores (integer
R32 missing-component substitution yields `(0,0,0,1)` for a zero raw
texel, RGBA16F loads four +0.0 components, and R32_UINT atomics also discard
and return zero).  Core
`robustBufferAccess2` scalarises 128-bit storage-buffer vector loads/stores
into four guarded 32-bit components, so a vector that only partially overlaps
the descriptor byte range reads zero for each OOB component and writes only
in-range components (rather than all-or-nothing); scalar/64-bit accesses keep
the same per-access guard and signed/unsigned OOB reads return zero while
stores/atomics are discarded. `robustImageAccess2` applies the per-format OOB
zero/discard contract to storage-image loads/stores (R32 missing components
still substitute `(0,0,0,1)`) without a host fallback. Core
`robustBufferAccess`/`robustImageAccess` are also advertised and enabled per
device; in-range storage-image behavior keeps the existing defined
clamp/zero/discard contract.

**Load/store op none.** `VK_EXT_load_store_op_none` (spec version 1; no
feature struct and no extension/version dependencies; store NONE is core
Vulkan 1.3) is advertised (`docs/06` §132). Render-pass (`vkCreateRenderPass`/
`vkCreateRenderPass2`) and dynamic-rendering color/depth/stencil attachment
fields accept `VK_ATTACHMENT_LOAD_OP_NONE_EXT` and
`VK_ATTACHMENT_STORE_OP_NONE_EXT` with API/extension gating (load NONE
requires the enabled extension; store NONE is accepted on Vulkan 1.3 or with
the extension). Existing CLEAR/LOAD layout, resolve, aspect and invalid-enum
validation remains authoritative; invalid values and missing
extension/API gating reject loudly. The synchronous direct-write execution
contract performs no load/clear access for NONE load (existing backing bytes
serve as deterministic poison inside the pass), performs no deferred store
operation (untouched NONE-store attachments remain byte-identical; attachments
written by draws/clears/resolves retain rendered values as a permitted
DONT_CARE outcome). Existing render-pass/dynamic-rendering/subpass/secondary
paths and both backends implement the same contract with no new RTL/ISA/
descriptor/MMIO/ABI change.

**Shader module identifier.** `VK_EXT_shader_module_identifier` (spec version 1;
dependency metadata `(((VK_KHR_get_physical_device_properties2) OR
(VK_VERSION_1_1)) AND (VK_EXT_pipeline_creation_cache_control)) OR
(VK_VERSION_1_3)`) is advertised (`docs/06` §133). The feature
`VkPhysicalDeviceShaderModuleIdentifierFeaturesEXT::shaderModuleIdentifier`
is reported true and gated through direct/nested device creation with
extension/boolean validation (extension-only devices are accepted);
`VkPhysicalDeviceShaderModuleIdentifierPropertiesEXT` reports a deterministic
16-byte clean-room algorithm UUID. `vkGetShaderModuleIdentifierEXT` and
`vkGetShaderModuleCreateInfoIdentifierEXT` resolve through the loader and
device dispatch tables and return a deterministic 32-byte SHA-256 digest over
the algorithm UUID, create-info flags, `codeSize` and exact SPIR-V code bytes,
with unused identifier bytes cleared and module/create-info equivalence; query
validation rejects null/wrong-device handles, invalid create info, unsupported
pNext/flags and SPIR-V environment violations and clears the output.
`VkPipelineShaderStageModuleIdentifierCreateInfoEXT` is validated in compute
and graphics stage pNext chains (extension/feature gating, size/pointer
bounds, `module == VK_NULL_HANDLE`, no combined `VkShaderModuleCreateInfo`,
duplicate/unknown pNext, `FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT` requirement
and specialization-info compatibility); zero-size identifier structures remain
a no-op on the normal module path. Because the bounded pipeline cache stores
no serialized blobs, a valid identifier-only stage with the required flag
returns `VK_PIPELINE_COMPILE_REQUIRED` with a null pipeline and makes no
cache-hit claim; without the flag it rejects loudly. Existing shader-module
and pipeline paths are unchanged on both RefBackend and RTL SimBackend; no
RTL/ISA/MMIO/ABI change is added.

**Subpass merge feedback.** `VK_EXT_subpass_merge_feedback` (spec version 2;
dependency metadata `(VK_KHR_get_physical_device_properties2) OR
(VK_VERSION_1_1)`) is advertised (`docs/06` §135) with
`subpassMergeFeedback = TRUE` and direct/nested feature gating. The
spec-defined pNext chains are accepted only on render-pass-2 structures:
`VkRenderPassCreationControlEXT` on `VkRenderPassCreateInfo2` or
`VkSubpassDescription2`, `VkRenderPassCreationFeedbackCreateInfoEXT` on
`VkRenderPassCreateInfo2`, and `VkRenderPassSubpassFeedbackCreateInfoEXT` on
`VkSubpassDescription2` (legacy `vkCreateRenderPass` rejects them), with
extension/feature gating, boolean validation, duplicate/unknown/cyclic-chain
and null-output rejection. Because this synchronous implementation executes
subpasses separately and never merges them, render-pass feedback reports the
actual `postMergeSubpassCount` and subpass feedback reports
`DISALLOWED_EXT` when render-pass/subpass control disallows merging,
`NOT_MERGED_SINGLE_SUBPASS_EXT` for a single-subpass pass,
`NOT_MERGED_UNSPECIFIED_EXT` otherwise, and the original `postMergeIndex`;
`MERGED_EXT` is never claimed. Existing multi-subpass execution, preserve
lists and RefBackend/RTL byte-exact behavior are unchanged; no RTL/ISA/MMIO/
ABI change is added.

**Image robustness extension.** `VK_EXT_image_robustness` (spec version 1;
dependency metadata `(VK_KHR_get_physical_device_properties2) OR
(VK_VERSION_1_1)`) is advertised on the default Vulkan 1.3 and forced 1.1
profiles (`docs/06` §131), exposing the alias
`VkPhysicalDeviceImageRobustnessFeaturesEXT` / `robustImageAccess`.
`vkGetPhysicalDeviceFeatures2` reports `robustImageAccess = TRUE` through the
standalone/EXT feature struct on both core-1.3 and extension paths (under the
forced-1.1 profile the core Vulkan-1.3 aggregate stays false while the
extension-backed feature is true). Device creation accepts the feature via
direct pNext and `VkPhysicalDeviceFeatures2` nesting when Vulkan 1.3 core or
the enabled extension is available, rejects feature requests without the
extension on <1.3 and non-boolean values, and accepts extension-only devices
with the feature off. The existing always-guarded storage-image OOB path
(out-of-range reads zero, writes/atomics discarded) satisfies enabled
semantics on both RefBackend and RTL SimBackend; feature-off behavior is
spec-undefined, so retaining guards is valid. Existing core-1.3,
`VK_EXT_robustness2` and `VK_EXT_pipeline_robustness` paths are unchanged;
no RTL/ISA/TMU/MMIO/ABI change is added.

**Pipeline creation feedback.** `VK_EXT_pipeline_creation_feedback` (spec
version 1; no feature struct or dependency metadata) is advertised on the
default Vulkan 1.3 and forced 1.1/1.0 profiles. `VkPipelineCreationFeedbackCreateInfo`
is accepted as core Vulkan 1.3; below 1.3 it requires the enabled extension
(otherwise rejected with `VK_ERROR_FEATURE_NOT_PRESENT`). Null/duplicate/
excess-stage-count/unknown-pNext validation is preserved. Successful compute
and graphics pipeline creations populate `VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT_EXT`
with host `std::chrono::steady_clock` nanosecond pipeline creation durations
and per-stage SPIR-V→AISA compile/lower durations (zero stage feedback count
with a null array works, and multiple pipelines in one graphics call receive
independent feedback). Cache-hit and base-pipeline acceleration bits are
never claimed because the bounded pipeline cache stores no serialized blobs
and always recompiles; rejected creations leave caller feedback storage
untouched. No RTL/TMU/compiler/ISA/MMIO/ABI source change; both backends use
the shared ICD pipeline creation path (`docs/06` §127).

**Pipeline robustness.** `VK_EXT_pipeline_robustness` (spec version 1;
dependency metadata `(VK_KHR_get_physical_device_properties2) OR
(VK_VERSION_1_1)`) is advertised with `pipelineRobustness = TRUE` through
`vkGetPhysicalDeviceFeatures2` and direct/nested feature gating with
extension and boolean validation (`docs/06` §122). Truthful
`VkPhysicalDevicePipelineRobustnessPropertiesEXT` defaults report
storage/uniform/vertex-input robustness `DISABLED` and image robustness
`ROBUST_IMAGE_ACCESS_EXT` (storage-image guards are always emitted).
`VkPipelineRobustnessCreateInfoEXT` on graphics and compute pipeline create
pNext chains is validated (sType, duplicate, enum, pNext/feature gating) and
per-pipeline storage/uniform buffer overrides (`DEVICE_DEFAULT`, `DISABLED`,
`ROBUST_BUFFER_ACCESS_EXT`, `ROBUST_BUFFER_ACCESS_2_EXT`) are resolved by the
ICD into additive per-class compiler options so guards and vector
scalarisation execute identically on RefBackend and RTL SimBackend without
changing behavior when the structure is absent. Vertex-input robustness is
`DISABLED`-only and robust requests reject loudly; image robustness accepts
only `DEVICE_DEFAULT`/`ROBUST_IMAGE_ACCESS_EXT` (disabling or robust2 image
behavior rejects loudly); stage-level robustness structures are rejected.
No RTL source, ISA, MMIO, ABI or CTest row change.

`VK_EXT_descriptor_indexing` is advertised for the implemented slice:
`shaderStorageBufferArrayNonUniformIndexing`,
`shaderStorageImageArrayNonUniformIndexing`,
`descriptorBindingStorageBufferUpdateAfterBind`,
`descriptorBindingSampledImageUpdateAfterBind`,
`descriptorBindingStorageImageUpdateAfterBind`,
`descriptorBindingPartiallyBound` and
`descriptorBindingVariableDescriptorCount`, plus core
`shaderSampledImageArrayDynamicIndexing` and
`shaderStorageImageArrayDynamicIndexing`.  Fixed descriptor arrays use
consecutive constant-bank slots: buffers 1..32, sampled/storage images 2..32
(an image array reserves one trailing null descriptor slot so an out-of-range
dynamic index selects a valid zero descriptor).  A dynamic storage-buffer
index lowers to `@aurora.buffer_array`/`@aurora.buffer_array_range`
(bounded `LDC` pairs selected by `SETP.EQ` + predicated `MOV`).  Sampled-image
arrays require a dynamically uniform index within a wave (warp-uniform TEX
descriptor; non-uniform sampled indexing remains false and a lane-varying
descriptor faults loudly); the selected TEX descriptor offset is computed as
`base + index*48` with an out-of-range null fallback.  Storage-image arrays
select descriptor fields per lane with bounded `LDC` + `SETP.EQ` + predicated
`MOV`, so non-uniform lane indices execute on both backends.  Variable count
applies only to the highest binding (allocated 1..layoutCount; elements beyond
the effective count become null descriptors).  Partial binding and
update-after-bind work for buffer/sampled/storage descriptors, descriptor
updates honor `dstArrayElement`, and descriptor sets are dereferenced at
submission so updates recorded between `vkCmdDispatch` and `vkQueueSubmit`
are observed.  Separate-sampler arrays, 1-element image descriptor arrays,
image/texel-buffer update-unused-while-pending and unsupported descriptor
classes remain rejected loudly at layout creation/compilation; runtime arrays
and dynamic descriptor offsets deferred here are implemented in G5.4.2 below.

**G5.4.2 bounded runtime descriptor arrays and non-zero dynamic offsets.**
`runtimeDescriptorArray` is advertised and accepted at device creation.
`OpTypeRuntimeArray` descriptor variables for storage/uniform buffers and
sampled/storage images take their bounded length (buffers 1..32, images 2..32)
from the pipeline-layout `descriptorCount`; the compiler requires that
layout bound (standalone compilation without one rejects loudly, and the
`spirv2aisa` CLI accepts `--binding-count SET:BINDING:COUNT`).  Runtime
arrays reuse the same constant-bank slots and lowering as fixed arrays,
including image trailing-null slots, partial binding, update-after-bind,
`dstArrayElement`, and variable descriptor count (allocation 1..layoutCount;
elements beyond the effective count become null descriptors).  In addition,
`VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC` and
`VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC` fixed-count bindings (including
arrays) are accepted by layout/update/bind; `vkCmdBindDescriptorSets` consumes
one dynamic offset per dynamic descriptor in set/binding/array-element order,
checks the declared count and the 16-byte alignment against
`minStorageBufferOffsetAlignment`/`minUniformBufferOffsetAlignment` (rejecting
mismatches without changing the previously valid binding), and applies
`offset + offset_dynamic` at submission.  The sum of descriptor offset,
dynamic offset and range must stay within the bound buffer size; otherwise
the submission is rejected loudly before any shader runs.  Dynamic offsets
compose with update-after-bind and descriptor arrays.  Compute uniform block
shaders are implemented by Batch-15 R1 (static/dynamic offsets, read-only,
robust guards).  No new ISA word, MMIO window or RTL module
is added; default compiler output and all checked-in cycle contracts remain
exact.  Separate-sampler arrays, 1-element image arrays, >32 elements,
image/texel-buffer update-unused-while-pending, variable-count dynamic
buffers, non-uniform sampled-image arrays and unsupported descriptor classes
remain rejected loudly at layout creation/compilation.

| Piece | Implemented | Rejected loudly |
|---|---|---|
| BDA query/usage | `VK_KHR_buffer_device_address` + `bufferDeviceAddress` feature on RefBackend and RTL SimBackend (Vulkan 1.2 aggregate too), `VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT`, 16-byte alignment, feature/pipeline gating, unbound/without-usage query returns 0 | capture replay, multi-device, query/pipeline without the enabled feature, graphics BDA |
| SPIR-V | `OpConvertUToPtr`, `OpConvertPtrToU`, `OpBitcast` pointer forms, scalar/vector `OpLoad`/`OpStore` through `PhysicalStorageBuffer`, constant/dynamic `buffer_reference` access chains, `OpPtrAccessChain`/`OpInBoundsPtrAccessChain`, pointer compare/diff/phi and pointer graphs/loops, `PhysicalStorageBuffer` scalar/vector loads/stores and bounded 32/64-bit atomics, natural alignment + bounded window guard (fault on null/out-of-range/misaligned) on both backends | misaligned constant offsets, non-Physical pointer conversion, 32-bit host-pointer truncation, BDA atomics with null/misaligned address, BDA graphics pipelines |
| Descriptor arrays | fixed 1..32 storage/uniform buffers and runtime `OpTypeRuntimeArray` buffers bounded by layout; fixed/runtime 2..32 sampled/storage images; dynamic uniform sampled and uniform/non-uniform storage-buffer/storage-image indices; variable count, partial binding, update-after-bind, `dstArrayElement` | separate-sampler arrays, 1-element image arrays, runtime/bounded counts >32 or image <2, missing layout bound, >32 elements, non-uniform sampled images |
| Dynamic offsets | fixed-count `STORAGE_BUFFER_DYNAMIC`/`UNIFORM_BUFFER_DYNAMIC` scalar and array bindings, 16-byte alignment, submit-time base/offset/range bounds check, update-after-bind composition | wrong offset count, misaligned offsets, out-of-range dynamic offset, variable-count dynamic bindings |
| Robust/null access | core `robustBufferAccess`/`robustImageAccess`, `VK_EXT_robustness2::nullDescriptor`/`robustBufferAccess2`/`robustImageAccess2` (requires the extension), `VK_EXT_image_robustness` standalone/EXT feature query and core/extension device gating, per-component 128-bit robustBufferAccess2 scalarisation with partial-vector semantics, OOB storage-image zero/discard, null buffer/storage-image/sampled-image zero/discard semantics, `VK_EXT_pipeline_robustness` per-pipeline storage/uniform overrides with truthful defaults and feature/pNext gating | without-extension `*2`/pipeline-robustness enable, `DISABLED`/robust2 vertex-input and `DISABLED`/robust2 image overrides, null/misaligned BDA/descriptor guards outside the bounded window, unsupported format/descriptor combinations |

### 5.5 Occlusion queries (G6.9b)

`VK_QUERY_TYPE_OCCLUSION` pools (any `queryCount` > 0) are implemented through
the same ICD/backend path as timestamps. `VK_QUERY_TYPE_PIPELINE_STATISTICS`
pools remain rejected with `VK_ERROR_FEATURE_NOT_PRESENT`; timestamps remain
64-bit (`VK_QUERY_RESULT_64_BIT` or the low 32 bits), and results/availability
use `VK_QUERY_RESULT_WITH_AVAILABILITY_BIT`, `WAIT_BIT` and `PARTIAL_BIT`.
Submission is synchronous, so `WAIT_BIT` on an unwritten query returns
`VK_NOT_READY` (with a warning) rather than hanging, and partial availability
reads return per-query availability flags. `vkResetQueryPool` and
`vkCmdResetQueryPool` zero the selected range and make it unavailable;
`vkCmdResetQueryPool` is rejected inside render passes/dynamic rendering and
while a query from that pool is active.

Exact counting rule (host and RTL agree byte-for-byte):

- 1× render targets: one count per fragment that survives discard and passes
  the enabled stencil and depth/bounds tests; with no depth test every
  surviving fragment counts.
- 4×/8× MSAA: one count per covered sample that passes the per-sample
  depth test (the ROP increments by the popcount of the per-sample pass mask;
  the host increments per passing covered sample). `sampleMask` is honoured.
- Discarded fragments (OpKill) never contribute because the fragment stage
  filters them before the final ROP; the RTL early-Z/Hi-Z pass is
  test-only (depth and, when eligible, stencil) and never receives the query address, while the final ROP
  re-tests only survivors, so occluded/tile-skipped fragments add zero and a
  fully occluded draw adds zero.
- Multi-draw accumulation between `vkCmdBeginQuery`/`vkCmdEndQuery` is exact
  in the little-endian 64-bit result slot (32-bit carry handled in RTL ROP).

Bounded subset and loud restrictions: `vkCmdBeginQuery` accepts only
`VK_QUERY_CONTROL_PRECISE_BIT` (advertised `occlusionQueryPrecise=TRUE`), one
active query per recording command buffer, matching pool/index at
`vkCmdEndQuery`; nested/overlapping begins, end-without-begin, mismatched
ended queries, unsupported control flags and active queries at
`vkEndCommandBuffer` are rejected with diagnostics and record nothing.
Occlusion and pipeline-statistics queries begun outside a render pass or
dynamic rendering may span the complete instance (ending after the boundary),
while inner queries must end before that boundary; mismatched end-command
scope is rejected. Core `inheritedQueries` is advertised: secondary command
buffers may record `vkCmdBeginQuery`/`vkCmdEndQuery`/`vkCmdWriteTimestamp`
(render-pass/dynamic-rendering/non-rendering secondaries) and
`vkCmdResetQueryPool`/`vkCmdCopyQueryPoolResults` (non-rendering secondaries
only), execute inherited primary occlusion/pipeline-statistics coverage with
matching `occlusionQueryEnable`/`queryFlags`/`pipelineStatistics` superset
validation, and record direct `vkCmdDispatch` in non-rendering secondaries
through the normal descriptor/push-constant snapshot and RefBackend/RTL
dispatch path. Nested/overlapping begins, a secondary-local begin while a
primary query is active, `vkCmdDispatchIndirect` in secondaries, mismatched
inheritance fields, destroyed/re-recorded secondaries and unsupported
commands reject loudly. Dynamic secondary buffers carrying matching
`occlusionQueryEnable`/`queryFlags` inherit the active primary occlusion query
and gate their draws on the primary conditional-rendering predicate. Subpass
suspend/resume doesn't exist in this subset. Begin/end outside a render pass is
supported and an empty outside range returns 0.

GPU path: SimBackend maps `BeginQuery` to a real CP `QUERY_BEGIN` command
(CP writes zero through its memory master and arms the per-context range; a
CP-VM translation fault reports `0x52`) and `EndQuery` to CP `QUERY_END`
(clears the range; idempotent across simulator invocations). Each
`vkCmdDraw`'s final ROP job carries the mapped query result address
(`ROP_QUERY_ADDR` / ROP `queryAddr`) and atomically adds its passed count to
the 64-bit device counter with carry. RefBackend uses its own exact host ROP
counter and updates the same result slot. CP `QUERY_BEGIN`/`QUERY_END` are
also available in the packet stream (`CP_PKT_OPCODES` bitmap `0x3fff`,
including `COPY`/`FILL` opcodes 3/4).
Occlusion queries combined with compute-based geometry staging are counted
normally because they observe the ordinary draw. Pipeline-statistics queries
count compute dispatch and graphics IA/VS/clipping/FS/ROP work through the
bounded host counters and RTL `PipelineStats` hardware counters; secondary
inheritance and direct secondary compute dispatch follow the `inheritedQueries`
contract above. Conditional rendering is implemented as §5.6.

### 5.6 Conditional rendering (G6.9c)

`VK_EXT_conditional_rendering` (extension spec version 2) is advertised with
`conditionalRendering=TRUE` and `inheritedConditionalRendering=TRUE`; the
extension and feature are required at device creation (a feature request
without the extension is refused). `vkCmdBeginConditionalRenderingEXT` takes a bound
device buffer, a 4-byte-aligned offset with a full 32-bit word in range, and
flags limited to `VK_CONDITIONAL_RENDERING_INVERTED_BIT_EXT`. The predicate is
always a 32-bit word: nonzero runs, zero skips, and the inverted bit flips the
decision; there is no 64-bit predicate, compare operator or predicate-word
change mid-region (the condition is sampled when the begin command executes).
`vkCmdEndConditionalRenderingEXT` ends the region. Both commands are supported
inside or outside render passes and dynamic rendering, and also in render-pass,
dynamic-rendering and non-rendering secondary command buffers (self-contained
secondary-local regions execute through the same backend begin/end path and
map to CP `COND_BEGIN`/`COND_END`). A condition cannot span a render-pass or
dynamic-rendering boundary (begin/end render pass/dynamic rendering are
rejected while it is active), cannot be nested, and cannot be left open at
`vkEndCommandBuffer` or ended without a begin. `VkCommandBufferInheritanceConditionalRenderingInfoEXT`
with `conditionalRenderingEnable` permits executing the secondary both inside
and outside an active primary conditional region; `VK_FALSE`/absent rejects
execution while a primary region is active. Execute-time prevalidation rejects
inheritance mismatch, destroyed/re-recorded secondaries and nested or
unpaired local regions atomically across a secondary list.

While the predicate disables execution, the ICD skips all work commands:
draws (direct/indirect/indexed), compute dispatches (direct/indirect), buffer
copies/fills/updates, image copies/resolves and image clears. Barriers, query
commands (`vkCmdBeginQuery`/`vkCmdEndQuery`/`vkCmdResetQueryPool`/
`vkCmdWriteTimestamp`/`vkCmdCopyQueryPoolResults`) and queue fences still
execute. A skipped draw therefore never launches the vertex shader,
primitive assembler, rasterizer, fragment shader or ROP on either backend, so
it cannot write colour/depth or increment an active occlusion query; the
submission fence and command-buffer completion still advance. `RefBackend`
reads the predicate word from its device-memory image; `SimBackend` maps
begin/end to the real CP `COND_BEGIN`/`COND_END` commands (§`docs/cp-abi.md`
§6.5). The CP fetches the word through its memory master (CP-VM translated
when enabled), evaluates run/skip including the inverted flag, skips
subsequent `DISPATCH`/`DRAW` units without descriptor fetch or engine launch
until `COND_END`, and still retires fences and query commands. Invalid
predicate addresses report CP faults `0x54` (misaligned/out-of-range) or
`0x53` (CP-VM translation fault) precisely, and SimBackend also rejects a
predicate outside live device allocations before invoking the model.

`vkCmdCopyQueryPoolResults` (32/64-bit results, availability bit, WAIT/PARTIAL
accepted) copies query results from the pool's device memory into a device
buffer at execution time. This is what lets a previous occlusion-query result
gate a later conditional draw without a host round trip: the ROP writes the
count to the query pool, the copy writes its low dword to the predicate buffer,
and the CP/Conditional path reads that buffer. The end-to-end tests cover
predicate 0/1, inverted flag, skipped/executed occlusion queries, query-result
gating with both nonzero and zero counts, conditional compute dispatch and
the record validation matrix (`conditional_host`, `conditional_rtl`).

Remaining conditional gaps: only the 32-bit EXT predicate form (no future
64-bit/compare-op extensions); boundaries remain forbidden; non-local
inheritance of an active primary region with mismatched fields is rejected.

Bounded core 1D images/views are implemented on host RefBackend and RTL
SimBackend (`docs/06` §45/§58): `VK_IMAGE_TYPE_1D` linear 4096×1×1 images with
width-halving mips, 1..256 layers and `VK_IMAGE_VIEW_TYPE_1D`/`1D_ARRAY`
subset views in RGBA8/BGRA8 UNORM/SRGB/UINT/SINT plus R8/R16/D16/D32 shadow
formats, sampled/transfer usage and single-layer RGBA8/BGRA8/sRGB colour
attachments. 1D and 1D_ARRAY storage images cover the bounded storage format
matrix (1 mip/1×/1..256 layers, `STORAGE|TRANSFER`, existing 32-byte storage
descriptor + LDG/STG/ATOM, R32 atomics, layer-offset views) and 1D blits
cover matching RGBA8/BGRA8 UNORM/sRGB/UINT/SINT with nearest/UNORM-linear
filtering and array/offset/scale rules. The SPIR-V compiler accepts
`OpTypeImage` `1D`/`1DArray` sampled and storage `image1D*` operations,
`sampler1D`/`sampler1DArray`, 1D gradients and shadow/integer fetch. 1D
resolve/MSAA/depth attachments, mixed 1D/2D blits, mixed storage+sampled or
colour usage, arrayed 1D colour attachments and unsupported formats remain
loud rejections.

### 5.7 Subgroup operations (G5 general-compute increment)

The LLVM front-end and AISA backend now lower a bounded Vulkan subgroup
surface using one 32-lane wave per subgroup.  Workgroups with multiple warps
map each 32-lane wave independently (`SubgroupId = warpgid`,
`SubgroupLocalInvocationId = laneid`, `SubgroupSize = 32`, `NumSubgroups =
ceil(block product / 32)`); a partial last wave keeps active lane mask
semantics.  Supported SPIR-V operations: `Elect`, `All`, `Any`, `AllEqual`,
`Ballot` plus inverse/bit-extract/bit-count/find-LSB/MSB, `Broadcast`,
`BroadcastFirst`, `Shuffle/Xor/Up/Down`, `QuadBroadcast/QuadSwap`,
`OpGroupNonUniformRotateKHR` (SPV_KHR_subgroup_rotate), and
`IAdd/FAdd/IMul/FMul/Min/Max/BitwiseAnd/Or/Xor/LogicalAnd/Or/Xor` with
`Reduce`, `InclusiveScan` or `ExclusiveScan`.  Lowering uses the existing
AISA `VOTE.*`, `SHFL.*`, `MATCH.ANY`, `REDUX.*`, `POPC`/`CLZ`/`BREV` words plus
bounded active-mask walks; structured divergence (`BSSY`/`BSYNC`) preserves
the current active/path mask.  The ICD reports subgroup size 32, compute
stage, `BASIC | VOTE | ARITHMETIC | BALLOT | SHUFFLE | SHUFFLE_RELATIVE |
QUAD | ROTATE_KHR | ROTATE_CLUSTERED_KHR` operations, quad ops not in all
stages, `subgroupBroadcastDynamicId = TRUE`,
`VK_KHR_shader_subgroup_extended_types` (Batch-15 R4, bounded to 8/16-bit
types; flat feature struct and Vulkan 1.2 aggregate
`shaderSubgroupExtendedTypes = TRUE`) and `VK_KHR_shader_subgroup_rotate`
spec version 2 (`VkPhysicalDeviceShaderSubgroupRotateFeaturesKHR`
`shaderSubgroupRotate = TRUE`, `shaderSubgroupRotateClustered = TRUE`) and
`VK_EXT_subgroup_size_control` spec 2 (`subgroupSizeControl = TRUE`,
`computeFullSubgroups = TRUE`, `minSubgroupSize = maxSubgroupSize = 32`,
`requiredSubgroupSizeStages = COMPUTE_BIT`, `maxComputeWorkgroupSubgroups = 4`);
it still does not advertise `OpGroupNonUniformClustered`/partitioned
operations.  The compiler lowers
bounded signed/unsigned 8-bit and 16-bit subgroup
reduction/shuffle/broadcast/quad result types by truncating or
sign/zero-extending the 32-bit lane result per the SPIR-V result type
(`subgroup_ext16.comp`).  Rotate semantics follow the SPV_KHR_subgroup_rotate
definition: result lane `L` reads source lane `(L + Delta) mod 32`; with a
`ClusterSize` operand `C` (compile-time constant, non-zero power of two) the
source is `(L & ~(C-1)) | ((L + Delta) & (C-1))`; values above wave32 are
SPIR-V undefined behavior and are accepted as full-subgroup rotation so
unreachable switch arms compile.  Both forms lower to the
existing `SHFL.IDX` register form and preserve scalar/vector signed/unsigned
8/16/32/64-bit integer, 16/32-bit float and bool result types (`subgroup_rotate.comp`);
non-constant/non-power-of-two `ClusterSize`, `Float64` rotate results, missing
`GroupNonUniformRotateKHR` capability, subgroup use in vertex/fragment stages
and non-Subgroup scopes reject loudly at compile/pipeline creation, and
pipeline creation gates on the enabled `shaderSubgroupRotate` and
`shaderSubgroupRotateClustered` features.  Evidence:
`llvm_compiler` (CPU vs RefBackend word-exact for all positive kernels,
including `subgroup_ext16.comp` at 248 AISA words / 248 instructions and
`subgroup_rotate.comp` for unclustered/clustered scalar/vector types),
`sim_backend_unit` (RTL SimBackend output byte-identical to RefBackend,
including `subgroup_rotate.comp`; block 48 covers two waves with a partial
second wave on the fast 2-warp model), `g3_subgroup_rtl`, and the ICD
extension/conformance tests (`test_extensions`, `test_conformance`,
`test_info_metadata`, `spirv13_frontend`) (properties/features/gating).

### 5.7a Bounded image gather (`OpImageGather` / `OpImageDrefGather`)

`VkPhysicalDeviceFeatures::shaderImageGatherExtended` is advertised and both
RefBackend and the RTL TMU execute the bounded gather slice.  The compiler
accepts `OpImageGather` (opcode 96) and `OpImageDrefGather` (opcode 97) for
2D, 2D-array, Cube and CubeArray sampled images: float colour
(`sampler2D[Array]`/`samplerCube[Array]`), single-mip integer
`usampler*`/`isampler*` (existing integer descriptor contract), and
`sampler2DShadow`/`sampler2DArrayShadow`/`samplerCubeShadow`/
`samplerCubeArrayShadow` Dref gather over compare-enabled `R8_UNORM`,
`R16_UNORM`, `D16_UNORM` and `D32_SFLOAT` descriptors.  Gather always uses the base mip and the linear footprint texel
order R=(i0,j0+1), G=(i0+1,j0+1), B=(i0+1,j0), A=(i0,j0) with
`i0=floor(s*W-0.5)`, `j0=floor(t*H-0.5)`, independent of sampler min/mag
filters; `ConstOffset` (0x8), runtime `Offset` (0x10) and constant
`ConstOffsets` (0x20) are supported on 2D/2D-array only (SPIR-V validation
forbids offsets on Cube/CubeArray, and the compiler rejects them loudly) with
constant offsets checked against `[-32, 31]` (`minTexelGatherOffset`/
`maxTexelGatherOffset` are -32/31).  Address modes
clamp/repeat/mirrored-repeat/clamp-to-border/mirror-clamp-to-edge,
component selection (constant 0..3, VUID-04664), VkImageView component
swizzle, border colour synthesis and (for DrefGather) the descriptor compare
op bits 16..18 with `ref` as the left operand are implemented in compiler
arithmetic over four existing class-5 `TLD` fetches (`texture_fetch` /
`texture_fetch_array` / `_i32` variants plus new LDC-only
`@aurora.texture_address_u`/`_v` queries).  Cube/CubeArray gather uses the
new bounded cube TLD encoding (one TLD per tap with direction x/y/z,
selector 0..3 in `ra+2`, signed cube index in `ra+7`, descriptor in `ra+3`):
the TMU maps the direction to the Vulkan face-local Q16.16 S/T footprint
origin (`+X,-X,+Y,-Y,+Z,-Z`, `tc=-y` on both Z faces), extracts the requested
tap (R=+Y, G=+X+Y, B=+X, A=base) and maps it seamlessly across cube faces
within the same cube; cube-array indices are clamped in the shader to
`0..layers/6-1` (the TMU faults code 3 for raw out-of-range indices), zero/NaN
directions fault code 3, and invalid tap selectors fault code 1.  The 48-byte
TEX descriptor, AISA encoding, MMIO and default timing contracts are
unchanged.  DrefGather uses the bounded B1 raw-depth TLD path: compare-enabled
R8_UNORM/R16_UNORM/D16_UNORM/D32_SFLOAT 2D/2D-array/cube descriptors accept
`TLD` and return raw depth in channel 0 (UNORM zero-extended integer words or
raw D32 F32 bits; zero G/B, alpha 1.0) on RefBackend, the Python emulator and
RTL. The compiler queries the descriptor format with the additive LDC-only
`@aurora.texture_format` helper, quantises the reference in the stored UNORM
integer domain (`round-half-up clamp01`), applies the descriptor compare op
with exact small-integer F32 comparisons (or ordered IEEE D32 compares) and
format-specific border depth, and applies the view's component swizzle to the
scalar compare result after the four raw-depth taps (the raw-depth TLD path
bypasses descriptor swizzle). compare+TLD on volumes and raw cube compare+TXL
remain loud code-1 faults (non-cube compare TXL, including 3D volumes, is
supported).

`Capability ImageGatherExtended` (25) and the `Offset`/`ConstOffsets`
operands require the enabled `shaderImageGatherExtended` feature at pipeline
creation (basic gather and `ConstOffset` do not), and capability 25 is
recorded in compiler metadata.  1D, 3D, Rect, Buffer, SubpassData and
multisampled gather, Cube/CubeArray offsets, `OpImageGather` on depth images,
`OpImageDrefGather` on non-depth images, dynamic sampled-image-array
descriptors, non-constant/out-of-range Component, Bias/Lod/Grad/MinLod/
Sample operands, malformed or non-constant offsets, short cube coordinates
and out-of-range ConstOffsets reject loudly.  Known gaps: raw cube compare+TXL and volume compare+TLD remain unsupported;
synthesized border taps do not apply mutable-format BGRA/RGBA alias R/B swap;
sparse gather, AMD gather-bias/LOD extensions and integer multi-mip gather
forms outside the bounded slice retain their existing separate
restrictions/are not advertised. Sampled views with baseMipLevel>0 and
legacy multi-mip integer sampled images are now supported by their separate
slices.  Evidence: `llvm_compiler` (compiler
positive/negative matrix and RefBackend execution for 2D/2D-array/cube/cube-
array colour/dref/integer, offsets, wrap, swizzle, border and cube taps),
`tests/tmu/tmu_tb.cpp` and `tests/run_tex_sim.py` (2D/array/cube
R8/R16/D16/D32 raw-depth TLD, non-identity depth-view swizzle bypass, cube
gather taps/array/layer faults, invalid tap and volume compare+TLD
rejection), and ICD feature/gating tests in `test_extensions`,
`test_conformance`, `test_info_metadata` and `spirv13_frontend`.

### 5.8 Copy, blit and resolve commands (Vulkan 1.3 copy_commands2)

`VK_KHR_copy_commands2` (spec version 1) is enumerated and accepted by
`vkCreateDevice`.  The extension has no feature struct (it was promoted to
Vulkan 1.3 core); the core entry points are always exported and the KHR
aliases resolve to the same code.  Every copy command validates its info and
region `sType`, and **any non-null `pNext` chain is rejected loudly** at record
time (no copy-transform/extension chain is implemented); rejected commands
record nothing, so their source/destination memory stays byte-identical.

| Piece | Implemented subset | Rejected loudly |
|---|---|---|
| Buffer copy | `vkCmdCopyBuffer` / `vkCmdCopyBuffer2` (+KHR): multiple regions, zero-size no-op regions, 64-bit bounds, `TRANSFER_SRC`/`TRANSFER_DST` usage, all-or-nothing validation; overlapping destination regions and same-buffer source/destination overlap | bounds/usage/sType/pNext errors, source/destination or destination/destination overlap |
| Buffer↔image copy | `vkCmdCopyBufferToImage`/`2`, `vkCmdCopyImageToBuffer`/`2`: single-plane aspect check (depth-attachment formats use `DEPTH`, everything else `COLOR`), 2D/2D-array/cube/3D, mip levels, layer ranges, 3D `imageOffset.z`/`imageExtent.depth`, non-negative offsets, non-zero extents, `bufferRowLength`/`bufferImageHeight` ≥ extent or 0, `bufferOffset` aligned to the texel block, overflow-safe footprint/bounds check, region overlap on both buffer ranges and image subresources; compressed BC1..BC5 and ASTC copies accept block-aligned partial subregions, padded edge blocks, block-aligned padded row/height strides (8/16-byte block alignment; ASTC volume per-slice z ranges) and full-mip copies | negative/out-of-range offsets or extents, bad layers/mips/z slices, non-block-aligned compressed offsets/extents/strides, short or misaligned pitches, buffer overrun, region overlap, wrong aspect/usage/layout, multisampled images, BC6H/BC7 or unsupported compressed 3D volumes, sType/pNext errors |
| Image copy | `vkCmdCopyImage` / `vkCmdCopyImage2` (+KHR): matching format/type linear images, 1× samples, transfer usage, 2D/array/3D subresource and offset/extent copies (mip/layer/z-slice), compressed BC1..BC5/ASTC block-aligned partial subrects (edge-block padded, matching format/type/layerCount, UNORM/sRGB exact-format) and full-mip copies, row-by-row linear bit copy; overlap validation for destination regions and same-image source/destination regions | format/type mismatch (no format conversion or 2D↔3D mixing, UNORM<->sRGB or cross-BC format copies), layout/usage errors, bad subresources/offsets/extents, non-block-aligned compressed copies, compressed layerCount mismatch, overlap, multisampled images, sType/pNext errors |
| Blit | `vkCmdBlitImage` / `vkCmdBlitImage2` (+KHR): 2D/2D-array uncompressed 4-byte `RGBA8_UNORM/SRGB/UINT/SINT`, equal source/destination layer counts, `NEAREST` for all four formats (`sx = sx0 + floor((2*dx+1)*sw/(2*dw))`, same for y) and `LINEAR` for `RGBA8_UNORM` only (Q16.16 destination-centre sampling, clamp-to-edge, rounded 32-bit weighted bilinear) | 3D images, compressed/depth/shadow/other formats, mismatched formats/layer counts, reversed/mirrored offsets, zero/out-of-range extents, z other than `(0,1)`, linear filter on sRGB/integer, same-image overlap, multisampled images, bad filter enum, sType/pNext errors |
| Resolve | `vkCmdResolveImage` / `vkCmdResolveImage2` (+KHR): existing 4×/8×→1× RGBA8/RGB10A2/sRGB8_ALPHA8/RGBA16 colour-attachment contract, one full-image 2D region (mip 0, layer 0, zero offsets, depth 1), exact per-field `round((s0+…+sN-1)/N)` average; on `AURORA_VK_BACKEND=sim` the same RTL ROP resolve job as render-pass resolves executes on the model | non-4×/8× source or non-1× destination, format/usage/layout mismatch, non-full/partial/multi-region or array resolves, depth/stencil formats, pNext/sType errors |

Copy/blit moves run in the ICD's UMA memory glue on both backends (the same
existing copy path, so a dispatch/ROP sees the moved bytes in the simulator
snapshot).  The RTL `copy_commands2_rtl` row therefore stages an image with
`CopyBufferToImage2`, runs a real storage-image compute dispatch on the RTL
model, reads it back with `CopyImageToBuffer2`, and runs 4×/8×
`ResolveImage2` through the RTL ROP; the RefBackend/RTL dump is byte-identical
(6,464 bytes, 0 differences, including the BC1..BC5 partial-copy matrix;
RTL compute 1 workgroup × 64 threads = 3,049 cycles, two ROP resolve jobs =
913 cycles (4×) and 1,937 cycles (8×) on the default simulator).
`copy_commands2_host` covers positive CPU-verified copy/blit/resolve paths and
`copy_commands2_negative_host` the complete malformed/overlap/constraint
matrix.  Exact results are in [`06-verification.md`](06-verification.md).

### 5.9 Bounded dynamic state, multi-draw and query breadth (G5 S6.5)

**Dynamic state.** `VkPipelineDynamicStateCreateInfo` accepts the bounded
core plus `VK_EXT_extended_dynamic_state`/`2`/`3`,
`VK_EXT_color_write_enable`, `VK_EXT_vertex_input_dynamic_state` and
`VK_EXT_vertex_attribute_divisor` subset at pipeline creation: `VIEWPORT`, `SCISSOR`, `LINE_WIDTH`,
`VIEWPORT_WITH_COUNT`, `SCISSOR_WITH_COUNT`, `CULL_MODE`, `FRONT_FACE`,
`DEPTH_TEST_ENABLE`, `DEPTH_WRITE_ENABLE`, `DEPTH_COMPARE_OP`,
`DEPTH_BOUNDS_TEST_ENABLE`, `DEPTH_BOUNDS`, `DEPTH_BIAS_ENABLE`,
`DEPTH_BIAS`, `STENCIL_TEST_ENABLE`, `STENCIL_OP`,
`STENCIL_COMPARE_MASK`, `STENCIL_WRITE_MASK`, `STENCIL_REFERENCE`,
`PRIMITIVE_TOPOLOGY`, `PRIMITIVE_RESTART_ENABLE`,
`VERTEX_INPUT_BINDING_STRIDE`, `VERTEX_INPUT_EXT`, `DEPTH_CLAMP_ENABLE`, `DEPTH_CLIP_ENABLE_EXT`, `DEPTH_CLIP_NEGATIVE_ONE_TO_ONE_EXT`, `POLYGON_MODE`,
`RASTERIZER_DISCARD_ENABLE`, `LOGIC_OP`, `BLEND_CONSTANTS`, `PATCH_CONTROL_POINTS`,
`SAMPLE_MASK`, `ALPHA_TO_COVERAGE_ENABLE`, `ALPHA_TO_ONE_ENABLE`,
`COLOR_WRITE_ENABLE`, `COLOR_WRITE_MASK`, `BLEND_ENABLE`, `BLEND_OP`,
`SRC_COLOR_BLEND_FACTOR`, `DST_COLOR_BLEND_FACTOR`, `SRC_ALPHA_BLEND_FACTOR`,
`DST_ALPHA_BLEND_FACTOR` and `PROVOKING_VERTEX_MODE` (feature query truthfully
reports EDS1/EDS2 bits, EDS3 supported bits including
`extendedDynamicState3DepthClipEnable`/`extendedDynamicState3DepthClipNegativeOneToOne`,
`colorWriteEnable` and `vertexInputDynamicState`, with patch-control-points and
unsupported EDS3 features false/rejected loudly). `VK_EXT_vertex_input_dynamic_state` (spec 2)
is advertised with dependency metadata and device-create feature gating:
`vkCmdSetVertexInputEXT` validates counts/ranges/binding uniqueness/rates/
strides/divisors/attribute locations/formats/offsets atomically, pipelines may
omit `pVertexInputState` or request `VK_DYNAMIC_STATE_VERTEX_INPUT_EXT`,
shader-input coverage is checked at draw time from captured snapshots, and
state resets on command-buffer reset/begin/pool reset; bounded 16
bindings/16 attributes/32-bit vertex format rules still reject `pSizes`/robust
vertex fetch and out-of-bounds vertex fetches loudly.
Static viewport/scissor/vertex-input state may be omitted for states declared dynamic; every
other dynamic state (for example unsupported EDS3 forms
such as sample-location/rasterization-sample/tessellation-domain-origin/
conservative-mode/extra-primitive/line-rasterization/viewport-
swizzle/coverage/shading-rate and unsupported vertex-input forms) is
rejected at pipeline creation with `VK_ERROR_FEATURE_NOT_PRESENT` and a loud
diagnostic.  Duplicate or conflated entries (`VIEWPORT` with
`VIEWPORT_WITH_COUNT`, repeated enums) are rejected.
The commands `vkCmdSetViewport`, `vkCmdSetScissor`, `vkCmdSetLineWidth`,
`vkCmdSetViewportWithCount`, `vkCmdSetScissorWithCount`, `vkCmdSetCullMode`,
`vkCmdSetFrontFace`, `vkCmdSetDepthTestEnable`, `vkCmdSetDepthWriteEnable`,
`vkCmdSetDepthCompareOp`, `vkCmdSetDepthBoundsTestEnable`,
`vkCmdSetDepthBounds`, `vkCmdSetDepthBiasEnable`, `vkCmdSetDepthBias`,
`vkCmdSetStencilTestEnable`, `vkCmdSetStencilOp`,
`vkCmdSetStencilCompareMask`, `vkCmdSetStencilWriteMask`,
`vkCmdSetStencilReference`, `vkCmdSetPrimitiveTopology`,
`vkCmdSetPrimitiveRestartEnable`, `vkCmdSetBlendConstants`,
`vkCmdSetLogicOpEXT`, `vkCmdSetColorWriteMaskEXT`, `vkCmdSetVertexInputEXT`
and `vkCmdBindVertexBuffers2` validate their arguments and store the latest
value in the command buffer.  Bounded rules:
viewport/scissor/count forms accept exactly one entry at index 0; line width
is `[1,8]` on the advertised 1/16-pixel grid; depth bounds require finite
`0 <= min <= max <= 1`; depth bias supports finite constant and slope
factors with non-negative clamp (non-zero clamp requires the `depthBiasClamp`
feature; non-zero slope is bounded to triangle topologies and rejects on
point/line or S8 stencil-only); stencil face masks must be
`FRONT_AND_BACK` (one shared front/back ROP state), ops/compare op are validated
and masks/reference are 8-bit-effective; dynamic topology accepts only the ten
list/strip/fan/point/line/adjacency topologies (patch list stays loudly
rejected as the geometry/tessellation boundary) and primitive restart requires
a strip topology unless `VK_EXT_primitive_topology_list_restart`'s
`primitiveTopologyListRestart` feature is enabled for list/adjacency-list
topologies (patch-list restart stays rejected); dynamic vertex stride is supplied via
`vkCmdBindVertexBuffers2::pStrides` in `1..2048` and must cover every
attribute on the binding (`pSizes`/robust vertex fetch stays loudly rejected).
Invalid setter calls are ignored without corrupting prior state; a state
declared dynamic but never set before a draw is rejected loudly at record
time.  At draw record time the pipeline's static state is snapshotted into
`Cmd::graphics` / `has_graphics_snapshot` and the dynamic values are applied;
effective dynamic depth test/write/bounds without a depth attachment, dynamic
cull mode on point/line topology, point/line topology with MSAA, dynamic
stencil testing without a D24S8/D32S8 attachment, and any effective stencil
op/compare outside the enums are rejected loudly.  Both host `execute_draw`
and RTL `execute_rtl_draw` consume the recorded snapshot so command-buffer
state changes after a draw do not retroactively alter it.  No new MMIO, ISA,
or RTL ABI is added.

**Mirror clamp to edge.** `VK_KHR_sampler_mirror_clamp_to_edge` (spec 3) and core `samplerMirrorClampToEdge` are implemented on host RefBackend and RTL TMU (`docs/06` §61): checks for feature/extension gating and a new descriptor wrap encoding with 48-byte ABI preserved, exact Q16.16 mirror-clamp folding across 2D/array/cube/3D/mips/aniso/compare/integer paths with reserved-combo loud rejects and word-exact host/RTL output.

**External fence/semaphore.** Bounded Vulkan 1.1 `VK_KHR_external_fence*` / `external_semaphore*` OPAQUE_FD support is implemented on host RefBackend and RTL SimBackend (`docs/06` §63): capability queries, export/import info, eventfd-backed FD get/import, duplicate/ownership/temporary-vs-permanent payload semantics, binary/timeline semaphore handling, real CP FENCE signaling on RTL and workspace fork/process interop; SYNC_FD/Win32/dma-buf and malformed/cross-kind handles reject loudly.

**External memory.** Bounded Vulkan 1.1 `VK_KHR_external_memory*` `OPAQUE_FD` sharing is implemented on host RefBackend and RTL SimBackend (`docs/06` §64): capability/image/buffer properties, export/import FD allocations with memfd/`MAP_SHARED` backing, dedicated allocation checks, stable UUIDs, cross-process/fork+SCM_RIGHTS sharing and RTL simulator placement of aliased shared buffers; DMA_BUF/Win32/other handle types reject loudly.

**Protected memory.** Bounded Vulkan 1.1 `protectedMemory` model is implemented (`docs/06` §65): protected memory type, protected queue selection, binding/usage/mapping rules, protected submit bits and command-buffer/resource access validation on host RefBackend and RTL SimBackend, with explicit model-level (not physical MMU/cryptographic) isolation limits and no protected swapchain.

**Packed 4:4:4:4 formats.** Bounded `VK_EXT_4444_formats` (spec 1; dependency `VK_KHR_get_physical_device_properties2` or Vulkan 1.1) is implemented for `VK_FORMAT_A4R4G4B4_UNORM_PACK16`/`VK_FORMAT_A4B4G4R4_UNORM_PACK16`: feature bits `formatA4R4G4B4`/`formatA4B4G4R4` are exposed/queried and gated per format at device and image/view creation; packed nibble UNORM decode/encode, sampled image (nearest/linear), transfer source/destination and blit-source roles work on RefBackend and RTL TMU via the bounded generic Vulkan-magic decode path; attachment/storage/vertex roles and disabled-feature use reject loudly. Evidence in `docs/06` §108.

**Mutable format lists / relaxed layout.** Bounded Vulkan 1.1 `VK_KHR_image_format_list`, `VK_KHR_relaxed_block_layout`, `VK_KHR_maintenance1` (version 2) and `VK_KHR_maintenance2` support is implemented (`docs/06` §66): mutable-format view compatibility and view-format routing through sampling/storage/attachments/ROP, format-list validation and extended-usage views, block-texel views (`R16G16B16A16*`, `R32G32*`, `R32G32B32A32*` raw 64/128-bit texel views over size-compatible images) sampled/fetched through the bounded generic-format decoder on RefBackend and RTL TMU, plus compiler relaxed block layout rules; unsupported maintenance1/2 portions reject loudly. Generic-format sampling, MSAA `sampler2DMS` sample-index fetch beyond legacy RGBA8 (bounded packed/UNORM/UINT/SINT/SFLOAT/packed-UFLOAT/RGBA10X6 formats through additive RTL generic-format IDs `128..166` (including SNORM/UNORM mandatory formats 154..163, packed UFLOAT B10G11R11/E5B9G9R9 IDs 164/165 and packed RGBA10X6 ID 166), bounded nearest single-mip 2D/2D-array/cube/cube-array TEX/TLD and MSAA-only nearest/unfiltered) executes on both backends with loud rejection of unsupported generic RTL descriptor forms.

**Variable pointers.** Bounded Vulkan 1.1 `VK_KHR_variable_pointers` / `VK_KHR_variable_pointers_storage_buffer` compute support is implemented (`docs/06` §67): truthful feature bits and pipeline gating, SPIR-V pointer selection/phi/copy/function-parameter lowering for StorageBuffer/Workgroup pointers with robust LDG/STG/LDS/STS/ATOM guards, and loud rejection of graphics-stage or unsupported pointer forms.

**Shader draw parameters.** Bounded Vulkan 1.1 `VK_KHR_shader_draw_parameters` / `shaderDrawParameters` is implemented (`docs/06` §68): vertex-stage signed int32 `BaseVertex`, `BaseInstance` and `DrawIndex` lowered via the shared launch constant bank with real values from direct/indirect/count/multi-draw and secondary command buffers on host RefBackend and RTL SimBackend, plus loud negative rejection of unsupported stages/types/decorations.

**Vulkan 1.1 core API / maintenance breadth.** Bounded Vulkan 1.1 core API surface is implemented (`docs/06` §69): single-device-group enumeration and validation, device-group submit/bind/memory queries and KHR aliases, bind-memory2/get-memory-requirements2 families, `vkTrimCommandPool`, descriptor-set-layout support and sparse-image-format-properties2; maintenance1 negative/zero viewport height and ALL_CLIP_PLANES point clipping on host+RTL, maintenance2 view-usage/input-attachment checks, and maintenance3 limits. Multi-device groups, split image bindings and non-zero `vkCmdDispatchBase` base groups remain loud bounded gaps.

**StorageInputOutput16 and YCbCr.** Bounded Vulkan 1.1 `storageInputOutput16` graphics stage I/O (`docs/06` §70; packed f16/i16/u16 vertex-output/fragment-input varyings on host+RTL with integer-expanded f16 conversion) and `VK_KHR_sampler_ycbcr_conversion` (`docs/06` §71/§101/§124) are implemented. The YCbCr slice covers the 8-bit 2/3-plane formats, the core Vulkan 1.1 10/12/16-bit planar formats (10X6/12X4 bit-packed 16-bit words with residual masking; 2-plane 420/422, 3-plane 420/422/444), the `VK_EXT_ycbcr_2plane_444_formats` 2-plane 444 set (8/10/12/16-bit; extension spec 1 advertised with `ycbcr2plane444Formats` feature, API 1.0–1.2 extension+feature gating and API 1.3 optional core exposure), all eight single-plane packed 4:2:2 formats (8/10/12/16-bit G/B variants; additive internal TMU IDs 167..174; 2x1 texel blocks of 4 or 8 bytes with G-style `Y0,Cb,Y1,Cr` or B-style `Cb,Y0,Cr,Y1` packing), conversion objects, RGB/BT.601/709/2020 full/narrow-range fixed-point sampling with nearest/linear chroma reconstruction and cosited/midpoint alignment, plane views/copies and companion single-plane plane formats. High-bit sampling preserves a Q16.16 fractional raw sample contract with generalized integer span expansion (8-bit keeps its pinned round-to-integer bilinear contract). RTL TMU implements high-bit, 2-plane 444 and packed 4:2:2 sampling; companion single-plane high-bit plane-view sampling is host RefBackend-supported and transfer-only/loudly rejected on the RTL backend. Packed 4:2:2 images are bounded to 2D single-mip/single-layer 1x sampled/transfer images with `COLOR` aspect and block-aligned buffer/image and image/image copies, CLAMP_TO_EDGE-only samplers and the existing conversion matrix/swizzle contract; attachments/storage/input-attachment/disjoint/1D/3D/array/cube/volume/mips/MSAA/blits/TLD/TEX.CUBE and malformed descriptors reject loudly. Disjoint images, explicit-forced chroma reconstruction, odd subsampled extents, misaligned copies, reserved config bits, TLD and invalid descriptors reject loudly.

**Depth bias slope.** Non-zero `depthBiasSlopeFactor` (with constant factor
and `depthBiasClamp`) is implemented on host RefBackend and default RTL
SimBackend (`docs/06` §50): polygon slope `m = max(|dz/dx|, |dz/dy|)` in
framebuffer space is applied per fragment as `m*slopeFactor + constantFactor`
with clamp before depth bounds/test/write and `gl_FragCoord.z`/`gl_FragDepth`.
The RTL Rasterizer computes a Q8.24 raw24 slope per triangle from original
vertices and emits it only when the new `biasSlope` (`RASTER_INTERP[12]`) bit
is set (no new MMIO registers); ICD staging applies combined constant+slope
clamp, keeping early-Z/Hi-Z and late ROP consistent without ROP port/ABI or
cycle change. Static and dynamic state, D24/D24S8/D32/D32S8/D16/X8 and
early-Z/Hi-Z paths are covered; non-zero slope on point/line topologies and S8
stencil-only depth bias reject loudly.

**Depth bias control.** `VK_EXT_depth_bias_control` (spec version 1;
dependency metadata `(VK_KHR_get_physical_device_properties2) OR
(VK_VERSION_1_1)`) is advertised with all four queryable feature bits
(`depthBiasControl`, `leastRepresentableValueForceUnormRepresentation`,
`floatRepresentation`, `depthBiasExact`) and implemented on host RefBackend
and default RTL SimBackend (`docs/06` §118). Feature requests through direct
or `VkPhysicalDeviceFeatures2`-nested device pNext chains require the enabled
extension and boolean values and reject invalid combinations loudly.
`VkDepthBiasRepresentationInfoEXT` is accepted on the graphics pipeline
rasterization-state pNext and `vkCmdSetDepthBias2EXT` with sType/duplicate/
unknown-structure, boolean, enum and per-feature/extension gating.
`LEAST_REPRESENTABLE_VALUE_FORMAT_EXT` with `depthBiasExact=TRUE` scales the
constant factor by `r=2^-n` (n=24; 16 for D16), `FORCE_UNORM_EXT` uses the
fixed-point `1/(2^n-1)` (or `2^-n` with `depthBiasExact=TRUE`) step and
`FLOAT_EXT` uses `r=1` (direct depth offset); absent representation/`FORMAT`
with `depthBiasExact=FALSE` preserve the legacy per-format raw step
bit-exactly. Constant, slope and clamp ride the shared ICD depth-bias staging
for both RefBackend and RTL staging/early-Z/ROP (no new RTL source, MMIO,
ABI or registers). Core `vkCmdSetDepthBias` resets representation to
FORMAT/false, while `vkCmdSetDepthBias2EXT` snapshots representation/exact
with command-buffer reset/begin/pool and secondary handling. Non-zero
slope/clamp remain bounded by existing triangle/slope and `depthBiasClamp`
rules; malformed values and unsupported pNext structures reject loudly.

**EDS3 / color write enable.** `VK_EXT_extended_dynamic_state3` (spec 2) and
`VK_EXT_color_write_enable` are implemented on host RefBackend and RTL
SimBackend (`docs/06` §60/§115) with truthful feature bits for depth clamp,
depth clip enable, depth clip negative-one-to-one, polygon mode, sample mask,
alpha-to-coverage/one, logic op enable, color blend enable/equation, color
write mask and provoking vertex mode; unsupported EDS3 features remain false
and reject loudly. Dynamic setters (`vkCmdSetSampleMaskEXT`,
`vkCmdSetAlphaToCoverageEnableEXT`, `vkCmdSetAlphaToOneEnableEXT`,
`vkCmdSetColorBlendEnableEXT`, `vkCmdSetColorBlendEquationEXT`,
`vkCmdSetColorWriteMaskEXT`, `vkCmdSetColorWriteEnableEXT`,
`vkCmdSetDepthClampEnableEXT`, `vkCmdSetDepthClipEnableEXT`,
`vkCmdSetDepthClipNegativeOneToOneEXT`, `vkCmdSetPolygonModeEXT`,
`vkCmdSetLogicOpEnableEXT`, `vkCmdSetProvokingVertexModeEXT` and static
`VkPipelineColorWriteCreateInfoEXT`) validate range/enum/extension/feature
gating, per-attachment state, reset/secondary behavior and snapshot through the
existing host/RTL draw path; 1× sample-mask-zero suppresses shading on both
paths.

**Texel buffers.** Bounded core `VkBufferView` + `VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER`/`STORAGE_TEXEL_BUFFER` support is implemented on host RefBackend and RTL SimBackend (`docs/06` §47). Uniform fetch (`samplerBuffer`/`usamplerBuffer`/`isamplerBuffer` + `OpImageFetch`) covers R32_SFLOAT/UINT/SINT; storage read/write (`imageBuffer` + `OpImageRead`/`OpImageWrite`) covers R32_SFLOAT/UINT/SINT, RGBA8_UNORM and RGBA16F, with `OpImageTexelPointer` R32_UINT/SINT integer atomics and scalar R32_SFLOAT float32 load/store/exchange/add/min/max atomics. Format queries advertise `bufferFeatures` uniformly; SPIR-V `OpTypeImage Dim=Buffer` lowers to the existing storage-image descriptor table and guarded `LDG`/`STG`/`ATOM` path with no RTL/MMIO/ISA/backend change. Unsupported formats/usages/operations reject loudly; out-of-range/null R32 fetches return the shared zero-word expansion and writes/atomics are discarded safely.

**Image 2D view of 3D.** `VK_EXT_image_2d_view_of_3d` (spec version 1;
dependency metadata `(VK_KHR_maintenance1 & VK_KHR_get_physical_device_properties2)
OR (VK_VERSION_1_1)`) is advertised with `image2DViewOf3D = TRUE` and
`sampler2DViewOf3D = TRUE` through `vkGetPhysicalDeviceFeatures2`; direct and
nested device creation gate each boolean independently on the enabled
extension (`docs/06` §128). `VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT` is
accepted only on 3D images with the extension and `image2DViewOf3D` enabled
(1D/2D images, attachment usage without `2D_ARRAY_COMPATIBLE`, and
feature/extension-off requests reject loudly). Single-mip `VK_IMAGE_VIEW_TYPE_2D`
views of flagged images (with 2D_ARRAY only when `2D_ARRAY_COMPATIBLE` is also
set) reuse the existing maintenance1 slice geometry and validation of
mip/slice ranges, format/aspect/swizzle and usage, with matching
`vkGetPhysicalDeviceImageFormatProperties`/2 queries. Sampled and combined
descriptors of flagged 2D views require `sampler2DViewOf3D`; storage remains
gated on `image2DViewOf3D`, and 2D_ARRAY/descriptor misuse rejects per VUID.
Existing maintenance1 and `VK_EXT_image_sliced_view_of_3d` 3D storage paths
are preserved; no RTL/ISA/descriptor/MMIO/ABI change is added.

**Image sliced view of 3D and bounded 3D storage images.**
`VK_EXT_image_sliced_view_of_3d` (spec version 1; dependency metadata
`(VK_KHR_maintenance1 & VK_KHR_get_physical_device_properties2) OR
(VK_VERSION_1_1)`) is advertised with `imageSlicedViewOf3D = TRUE` through
`vkGetPhysicalDeviceFeatures2` and direct/nested device gating with
extension/boolean validation (`docs/06` §125).
`VkImageViewSlicedCreateInfoEXT` on `vkCreateImageView` requires a 3D image
and `VK_IMAGE_VIEW_TYPE_3D` view with exactly one mip level, validates
duplicate/unknown pNext, feature gating, `sliceOffset <` the
baseMip-adjusted effective depth, non-zero or `VK_REMAINING_3D_SLICES_EXT`
`sliceCount`, and overflow-safe range. Resolved slice fields affect only
`VK_DESCRIPTOR_TYPE_STORAGE_IMAGE` descriptors (descriptor base shifted by
`sliceOffset * slice_size`, depth set to `sliceCount`); sampled and other
descriptors ignore them and retain full-volume geometry. Bounded 3D storage
images (`image3D`/`uimage3D`/`iimage3D`) execute on both RefBackend and RTL
SimBackend for the existing seventeen storage formats with `ivec3`
coordinates, `OpImageRead`/`OpImageWrite`/`OpImageQuerySize` (3 components)
and `OpImageQueryLevels`; depth is stored in the upper 32 bits of the
existing 8-byte flags word (`0x1c`, 1D/2D depth zero, 32-byte descriptor
layout/offsets unchanged) and accesses share the guarded `LDG`/`STG` path
with Z clamp/OOB zero-discard. 3D storage descriptor arrays,
`OpImageTexelPointer`/atomics and mipmapped/multisample forms reject loudly;
no new ISA opcode, MMIO window, register/port ABI or RTL hardware source is
added.

**Mutable descriptor types.** `VK_EXT_mutable_descriptor_type` (spec version 1;
dependency metadata `VK_KHR_maintenance3` or `VK_VERSION_1_1`) is advertised
with `mutableDescriptorType = TRUE` through `vkGetPhysicalDeviceFeatures2`
and direct/nested device gating with extension/boolean validation
(`docs/06` §126). `VkMutableDescriptorTypeCreateInfoEXT` on descriptor-set
layout and pool pNext chains validates explicit unique allowed concrete type
lists, requires a non-empty explicit list on layout mutable bindings and
empty/absent lists on non-mutable bindings, and supports pool mutable sizes
with explicit or no-list universal entries, subset matching at allocation,
disjoint/equal overlap validation and loud rejection of mixed/partial overlap.
Nested `MUTABLE_EXT`, dynamic buffers, inline uniform blocks, unsupported
enums, duplicate structs, malformed pointers/counts and unknown pNext reject
loudly. Active concrete types are tracked across `vkUpdateDescriptorSets`
writes (including type changes, null descriptors and typed/untyped writes),
copies between mutable/typed descriptors (VUID 04612/04613/04614 validation
and per-element active type propagation), descriptor arrays, variable-count
allocations and pool free/reset charge return; runtime consuming-type
validation runs on both RefBackend and RTL SimBackend through the shared ICD
descriptor resolution path, with immutable/typed descriptor behavior
unchanged. Per spec, update templates on mutable layouts (VUID 04615) and
push-descriptor layouts with mutable bindings (VUID 04591) reject loudly.
`VK_DESCRIPTOR_POOL_CREATE_HOST_ONLY_BIT_EXT`, descriptor-buffer mutable
paths, unsupported descriptor types and host-only/speculative variants are
unadvertised/rejected; no RTL source, ISA, MMIO or ABI change is added.

**Texel buffer alignment.** `VK_EXT_texel_buffer_alignment` (spec version 1;
dependency metadata `(VK_KHR_get_physical_device_properties2) OR
(VK_VERSION_1_1)`) is advertised with
`VkPhysicalDeviceTexelBufferAlignmentFeaturesEXT::texelBufferAlignment =
TRUE` through direct and `VkPhysicalDeviceFeatures2`-nested device creation
gating (extension required, boolean validation) (`docs/06` §120).
`vkGetPhysicalDeviceProperties2` reports truthful
`VkPhysicalDeviceTexelBufferAlignmentProperties` (and EXT/core-1.3
aggregate) values of 16-byte base alignment with
`singleTexelAlignment = TRUE` for both uniform and storage texel buffers.
`vkCreateBufferView` enforces the core 4-byte `minTexelBufferOffsetAlignment`
when the feature is disabled, and per-role offset alignment
`min(advertised alignment, texel element size)` (single-texel relaxation)
for the bounded supported texel formats when the feature is enabled;
misaligned offsets, bad ranges, unsupported formats and non-texel usages
reject loudly, and execution uses the existing host/RTL descriptor paths
with no RTL source, MMIO or ABI change.

**Filter minmax.** `VK_EXT_sampler_filter_minmax` (spec version 2) and core
Vulkan 1.2 `samplerFilterMinmax` are implemented on host RefBackend and the
RTL TMU (`docs/06` §49): `VkSamplerReductionModeCreateInfo` selects
`WEIGHTED_AVERAGE_EXT` (existing behavior), `MIN_EXT` or `MAX_EXT`; MIN/MAX
reduce component-wise over texels with nonzero filter weight across 2D/array/
cube/3D footprints, mipmap-linear and anisotropic sampling, while compare
remains weighted-average and `compareEnable` + MIN/MAX rejects loudly.
`filterMinmaxSingleComponentFormats` and
`filterMinmaxImageComponentMapping` are truthfully false and
`VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_MINMAX_BIT(_2)` is advertised only for
supported sampled formats. The reduction mode rides existing descriptor
`TEXTURE_FLAGS` bits without changing the 48-byte descriptor layout or
default weighted-average behavior.

**Descriptor update templates.** Core Vulkan 1.1 `VkDescriptorUpdateTemplate` (and `VK_KHR_descriptor_update_template` aliases) is implemented for bounded existing descriptor types (`docs/06` §55): storage/uniform buffers including dynamic offsets, combined/sampled/storage images, input attachments, separate samplers, texel buffers and inline uniform blocks. Creation/update validation covers layout/type compatibility, binding/array bounds, offsets/stride/element size/overflow, overlap/duplicate entries, inline alignment, variable counts and destroyed/stale handles; unsupported push/mutable/cross-binding templates reject loudly. Execution reuses the existing descriptor snapshot path on host RefBackend and RTL SimBackend.

**Push descriptors.** `VK_KHR_push_descriptor` (spec version 1) is implemented on host RefBackend and RTL SimBackend (`docs/06` §56): maxPushDescriptors=16, push-descriptor layout flag/gating, `vkCmdPushDescriptorSetKHR` copy-on-write record-time snapshots per bind point/bind point banks, layout compatibility and write validation for buffers, images, texel buffers and input attachments. Push-template interaction (`vkCmdPushDescriptorSetWithTemplateKHR`) rejects loudly; execution reuses the existing descriptor snapshot path.

**Imageless framebuffers.** `VK_KHR_imageless_framebuffer` / core `imagelessFramebuffer` is implemented on host RefBackend and RTL SimBackend (`docs/06` §59): imageless `VkFramebufferCreateInfo` flag/attachment-info validation, `VkRenderPassAttachmentBeginInfo` view resolution and validation at render-pass begin, per-instance view-set snapshots for clear/depth-stencil/MRT/MSAA/input/resolve/secondary paths and reuse with different view sets. Exact framebuffer-dimension image info, zero create flags and supported view formats remain bounded requirements with loud rejection otherwise.

**Multi-viewport and ViewportIndex.** Core Vulkan 1.2 `shaderOutputViewportIndex`
and `shaderOutputLayer` are implemented on host RefBackend and default RTL
SimBackend (`docs/06` §48/§97): vertex `BuiltIn ViewportIndex` selects
viewport/scissor slots `0..15` per primitive using the provoking vertex across
static and dynamic viewport/scissor state (including `*_WITH_COUNT`);
out-of-range indices deterministically discard the primitive. `VK_EXT_shader_viewport_index_layer`
is advertised: enabling the extension sets both shader-output features, and
pipelines gate on them. Vertex `BuiltIn Layer` output (32-bit signed scalar,
written, standalone, with `ShaderLayer` or `ShaderViewportIndexLayerEXT`
capability) routes fragments to the relative framebuffer layer within the
render-pass/dynamic `layerCount`, stages fragment `BuiltIn Layer` reads, and
discards out-of-range layers (`<0` or `>= layerCount`, valid per Vulkan
undefined framebuffer results). Layer output combined with multiview
`viewMask`/subpass masks, fragment/geometry/tessellation Layer forms,
declaration-only/undeclared/unwritten outputs reject loudly; RTL SimBackend
orchestrates per-layer RTL ROP jobs and rejects `EarlyFragmentTests` with a
shader Layer plus D32 scratch depth combinations (D16/X8_D24/D24S8/S8 direct
paths supported). The optional 16-byte vertex output slot preserves existing
Position/PointSize/ViewportIndex layouts, with no new RTL block port/ABI.

**User-defined clip/cull distances.** Core `shaderClipDistance` and
`shaderCullDistance` are advertised with `maxClipDistances=8`,
`maxCullDistances=8` and `maxCombinedClipAndCullDistances=8` and implemented
on both RefBackend and the default RTL SimBackend: vertex-stage
`BuiltIn ClipDistance`/`CullDistance` outputs (standalone or `gl_PerVertex`
struct members, arrays of 1..8 32-bit floats, combined <= 8, including
constant/dynamic array element writes) are staged in optional 32-byte blocks
after the location varyings, leaving the vertex output stride unchanged when
unused. The host rasterizer and RTL `PrimitiveAssembler` evaluate all active
planes in fixed/floating point, clip primitives against `ClipDistance < 0`
with attribute interpolation at the new edge, discard a primitive when an
active `CullDistance` is negative for all of its vertices, and handle points
and lines as well as
triangles. Pipeline creation requires the corresponding enabled device
feature; fragment `ClipDistance`/`CullDistance` reads, geometry/tessellation
stages, arrays outside 1..8 and combined sizes above 8 reject loudly. See
`docs/06-verification.md` (proposed evidence in the clip/cull slice) and
`docs/17-conformance.md` for the bounded CTS user_defined subset.

**Provoking vertex.** `VK_EXT_provoking_vertex` (spec version 1) is
implemented on host RefBackend and default RTL SimBackend (`docs/06` §51):
`provokingVertexLast=TRUE` and per-pipeline
`VkPipelineRasterizationProvokingVertexStateCreateInfoEXT` FIRST/LAST
selection plus dynamic `VK_DYNAMIC_STATE_PROVOKING_VERTEX_MODE_EXT` /
`vkCmdSetProvokingVertexModeEXT` select the provoking vertex for flat varyings
across triangle lists/strips/fans, adjacency lists/strips, points and lines,
including primitive-restart segment-local winding/fan parity. Properties
truthfully report `provokingVertexModePerPipeline=TRUE` and
`transformFeedbackPreservesProvokingVertex=FALSE`; transform-feedback
preservation requests and invalid enums/duplicate structs reject loudly.
`gl_PrimitiveID` remains unsupported by the bounded compiler; geometry and
tessellation stages stay absent and adjacency remains fetch/validation-only.
The path propagates through host rasterizer and RTL PrimitiveAssembler/Rasterizer
without new MMIO/ports and preserves the default LAST_VERTEX behavior and ABI.

**Depth clip control.** `VK_EXT_depth_clip_control` (spec version 1;
dependency metadata `(VK_KHR_get_physical_device_properties2) OR
(VK_VERSION_1_1)`) is advertised with `depthClipControl=TRUE` and implemented
on host RefBackend and the default RTL SimBackend (`docs/06` §114). The
feature is queryable through `vkGetPhysicalDeviceFeatures2` and
`vkCreateDevice`'s direct or `VkPhysicalDeviceFeatures2`-nested pNext chain,
requires the enabled extension, and rejects non-boolean feature values loudly.
Static `VkPipelineViewportDepthClipControlCreateInfoEXT` on the pipeline
viewport-state pNext selects `negativeOneToOne` (default FALSE): the
clip-space near plane becomes `z >= -w` while the far plane stays `z <= w`,
and NDC z in `[-1, 1]` maps to viewport depth `[0, 1]` before
`minDepth`/`maxDepth` on points, lines and triangles, with matching depth
test/write/clear and MSAA depth resolve (4x exercised by the depth-clip
differential). Duplicate/unknown viewport
pNext structures, non-boolean values and extension/feature-less use reject
loudly. EDS3 dynamic `VK_DYNAMIC_STATE_DEPTH_CLIP_NEGATIVE_ONE_TO_ONE_EXT` /
`vkCmdSetDepthClipNegativeOneToOneEXT` is supported with the EDS3 + depth clip
control extension/feature gating, per-command snapshots, reset/secondary
handling and draw-time consumption on both backends (`docs/06` §115). The RTL
PrimitiveAssembler/Rasterizer reuses `ASM_DEPTH_CLAMP` bit1 and packed script
depth-word bit1 with no new MMIO register, block port or ABI change; defaults
remain bit-exact.

**Depth clip enable.** `VK_EXT_depth_clip_enable` (spec version 1; dependency
metadata `(VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1)`) is
advertised with `depthClipEnable=TRUE` and implemented on host RefBackend and
the default RTL SimBackend (`docs/06` §115). The feature is queryable through
`vkGetPhysicalDeviceFeatures2`, gated in `vkCreateDevice` direct/nested pNext
chains (extension required, non-boolean rejected), and static
`VkPipelineRasterizationDepthClipStateCreateInfoEXT` on the rasterization-state
pNext validates flags==0, boolean values, duplicate/unknown structures and
extension/feature gating. When the structure is present its explicit
`depthClipEnable` controls depth clipping (FALSE disables near/far clipping
and clamps depth to [0,1]); when absent, core `depthClampEnable` behavior is
unchanged. It composes with `negativeOneToOne` and viewport depth mapping on
both backends by mapping onto the existing shared `depth_clamp` plumbing, and
EDS3 `VK_DYNAMIC_STATE_DEPTH_CLIP_ENABLE_EXT` /
`vkCmdSetDepthClipEnableEXT` overrides the static state per draw. No RTL
source, MMIO, block port or ABI change is needed; remaining EDS3 dynamic
states, geometry/tessellation stages and invalid combinations reject loudly.

**RGBA10x6 formats.** `VK_EXT_rgba10x6_formats` (spec version 1;
dependency metadata `(VK_KHR_sampler_ycbcr_conversion) OR (VK_VERSION_1_1)`)
is advertised with `formatRgba10x6WithoutYCbCrSampler=TRUE` and implemented
on host RefBackend and the default RTL SimBackend (`docs/06` §117). The
feature is queried through `vkGetPhysicalDeviceFeatures2`, gated in
`vkCreateDevice` direct/nested pNext chains (extension required, non-boolean
rejected), and the `VK_FORMAT_R10X6G10X6B10X6A10X6_UNORM_4PACK16` format is
supported as bounded 2D/2D-array/cube single-mip sampled/transfer/blit-source
images with exact 8-byte packed four-10-bit UNORM components at bit offsets
6/22/38/54; attachment/storage/vertex/texel-buffer/blit-destination roles,
mipmapped/volume shapes and malformed copies reject loudly (2D-array/cube
images are single-sampled; non-cube 2D retains bounded 4x/8x MSAA). Sampling
without a YCbCr conversion requires the enabled feature (otherwise loud
`VK_ERROR_FEATURE_NOT_PRESENT`), with nearest and linear sampling on
RefBackend and a bounded additive generic TEX descriptor ID 166 (nearest
single-mip 2D/2D-array/cube/cube-array TEX/TLD and 2D 4x/8x `sampler2DMS`
TLD) on the RTL TMU; generic RTL linear/aniso/trilinear/multi-mip/volume
forms reject loudly.
No new MMIO/ISA opcode or block port is added.

**Subgroup uniform control flow.** `VK_KHR_shader_subgroup_uniform_control_flow`
(spec version 1; dependency metadata `VK_VERSION_1_1`, hidden below the
Vulkan 1.1 profile) is advertised with `shaderSubgroupUniformControlFlow = TRUE`
through `vkGetPhysicalDeviceFeatures2` and direct/nested device gating with
extension/boolean validation (`docs/06` §130). The SPIR-V front end accepts
`OpExtension "SPV_KHR_subgroup_uniform_control_flow"` and execution mode
`SubgroupUniformControlFlowKHR` (4421) on compute entry points (SPIR-V 1.3+,
`Shader` capability, extension declaration present, no extra operands,
duplicate/non-entry/`OpExecutionModeId` misuse rejected) and records
`CompileResult::uses_subgroup_uniform_control_flow`; compute pipeline creation
gates on the enabled feature (`VK_ERROR_FEATURE_NOT_PRESENT` otherwise).
The mode is a shader declaration/feature requirement: it leaves AISA words
byte-identical to the same shader without the mode and adds no runtime
reconvergence enforcement, ISA opcode, RTL source, MMIO or ABI change.
Compute-only execution follows the advertised `subgroupSupportedStages =
VK_SHADER_STAGE_COMPUTE_BIT`; vertex/fragment use rejects loudly per VUID
06379, and SPIR-V below 1.3 with the mode is rejected.

**Maximal reconvergence.** `VK_KHR_shader_maximal_reconvergence` (spec version
1; dependency metadata `VK_VERSION_1_1`, hidden below the Vulkan 1.1 profile;
not promoted into core Vulkan 1.3, so only the standalone feature struct is
reported) is advertised (`docs/06` §134) with
`shaderMaximalReconvergence = TRUE` through
`vkGetPhysicalDeviceFeatures2` and direct/nested device gating with
extension/boolean validation. The SPIR-V front end accepts
`OpExtension "SPV_KHR_maximal_reconvergence"` and execution mode
`MaximallyReconvergesKHR` (6023) on compute entry points with the `Shader`
capability and extension declaration, validating operands, duplicates,
non-entry targets, `OpExecutionModeId`, duplicate branch labels and the
maximal-reconvergence structured-CFG rule that only loop headers, declared
merge blocks, continue targets and switch targets/defaults may have multiple
unique predecessors. It records `CompileResult::uses_maximal_reconvergence`
and compute pipeline creation gates on the enabled feature
(`VK_ERROR_FEATURE_NOT_PRESENT` otherwise). The mode is a declaration and
validation requirement: AISA words remain byte-identical to the same shader
without it, and the existing structured divergence lowering
(`BSSY`/`BSYNC`/`PBREAK` active-mask stack) provides the bounded
reconvergence behavior on both RefBackend and RTL SimBackend (a divergent
compute dispatch with the mode produces the full-wave subgroup result). No
ISA, RTL, MMIO or ABI change is added; vertex/fragment use and unsupported
divergent control-flow shapes reject loudly.

**Shader expect/assume.** `VK_KHR_shader_expect_assume` (spec version 1;
dependency metadata `(VK_KHR_get_physical_device_properties2) OR
(VK_VERSION_1_1)`) is advertised (`docs/06` §136) with
`shaderExpectAssume = TRUE` and direct/nested feature gating. The SPIR-V front
end accepts `OpExtension "SPV_KHR_expect_assume"`, capability
`ExpectAssumeKHR` (5629), `OpAssumeTrueKHR` (5630) and `OpExpectKHR` (5631),
validating extension/capability dependencies, scalar/vector integer or
Boolean result types, operand types/arity and function placement. `OpExpectKHR`
is lowered to an identity copy of its `Value` operand and `OpAssumeTrueKHR` is
treated as a non-observable hint, so AISA matches the same shader without the
hints byte-for-byte; no `llvm.expect`/`llvm.assume` optimization is claimed.
The compiler records capability (`uses_shader_expect_assume`) and extension
declaration (`uses_shader_expect_assume_extension`) metadata, and pipeline
creation gates on the enabled extension/feature. Both backends execute the
resulting kernels unchanged; no ISA/RTL/MMIO/ABI change is added.

**Image view minimum LOD.** `VK_EXT_image_view_min_lod` (spec version 1;
dependency metadata `(VK_KHR_get_physical_device_properties2) OR
(VK_VERSION_1_1)`) is advertised (`docs/06` §137) with standalone
`minLod = TRUE` feature query and direct/nested gating.
`VkImageViewMinLodCreateInfoEXT` on `VkImageViewCreateInfo` is validated for
finite/non-negative values, extension/feature gating for non-zero `minLod`
(zero remains accepted as the core no-op), duplicate/unknown pNext, the
last-accessible-mip range `minLod <= baseMipLevel + levelCount - 1`, and
VUID 06450 rejecting input-attachment writes whose view has non-zero
`minLod`. Views store `min_lod`; the ICD folds the view-relative clamp into
the existing shared TEX descriptor Q8.8 `[minLod,maxLod]` fields, raising both
bounds so the view minimum wins after the sampler clamp, matching
`d' = max(baseMipLevel + clamp(lambda, 0, levelCount-1), minLod_view)` on
RefBackend and RTL sampling without ISA/MMIO/ABI/RTL changes. Fractional
values inherit the existing 1/256-mip quantization; `OpImageQueryLod`
inherits the existing integer-flags-only clamp limitation. `OpImageFetch` and
gather bindings whose `minLodInteger` exceeds `baseMipLevel` are rejected
loudly because the shared TLD path cannot encode the spec zero/poison result
on both backends.

**Workgroup memory explicit layout.** `VK_KHR_workgroup_memory_explicit_layout`
(spec version 1; dependency metadata
`(VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1)`) is advertised
(`docs/06` §138) with `workgroupMemoryExplicitLayout = TRUE` and
`workgroupMemoryExplicitLayoutScalarBlockLayout = TRUE` (8/16-bit access bits
FALSE and rejected if requested), plus direct/nested feature gating. The
SPIR-V front end accepts `SPV_KHR_workgroup_memory_explicit_layout` and the
`WorkgroupMemoryExplicitLayoutKHR` (4428) capability on SPIR-V 1.4+ (8/16-bit
capabilities 4429/4430 are parsed and gated then rejected), validating
Workgroup Block `Offset`/`ArrayStride`/`MatrixStride` decorations, alignment,
stride minimums, overlap/tail-padding and scalar-vs-relaxed layout rules,
all-or-none Workgroup interface Block variables and `Aliased` multi-block
storage. Explicit Workgroup Blocks alias at shared-memory offset 0 sized to
the largest block and lower through the existing AISA `LDS`/`STS` path on
RefBackend and RTL SimBackend; legacy Workgroup allocation and AISA output are
unchanged. Unsupported 8/16-bit members, runtime arrays, arrays of Blocks and
`OpPtrAccessChain` on Workgroup pointers reject loudly; no ISA/RTL/MMIO/ABI
change is added.

**Line rasterization.** `VK_KHR_line_rasterization` and its
`VK_EXT_line_rasterization` alias (both spec version 1; dependency metadata
`(VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1)`) are advertised
(`docs/06` §139) with `rectangularLines = TRUE`,
`lineSubPixelPrecisionBits = 4`, and `bresenhamLines`, `smoothLines` and all
stippled bits FALSE. `VkPipelineRasterizationLineStateCreateInfoKHR/EXT` is
validated on the rasterization pNext with extension/feature gating,
duplicate/unknown/enum/boolean/factor checks; `DEFAULT` and `RECTANGULAR` map
to the existing RefBackend/RTL width-1 diamond-exit and 1..8 fixed-point
butt-capped rectangular line coverage contract, while `BRESENHAM`,
`RECTANGULAR_SMOOTH`, `stippledLineEnable = TRUE` and
`VK_DYNAMIC_STATE_LINE_STIPPLE_KHR/EXT` reject loudly.
`vkCmdSetLineStippleKHR/EXT` is registered in dispatch/metadata and validates
recording state, extension enablement and factor `[1,256]` while storing a
non-observable reset-on-begin state because stippling is unsupported. Width-1
explicit `RECTANGULAR` retains the existing width-1 diamond-exit contract;
widths >1 keep the exact butt-capped rectangle contract; no RTL/ISA/MMIO/ABI
change is added.

**Global queue priority.** `VK_KHR_global_priority` (spec version 1;
dependency metadata `(VK_KHR_get_physical_device_properties2) OR
(VK_VERSION_1_1)`), `VK_EXT_global_priority_query` (spec version 1;
`VK_EXT_global_priority AND ((VK_KHR_get_physical_device_properties2) OR
(VK_VERSION_1_1))`) and featureless `VK_EXT_global_priority` (spec version 2)
are advertised (`docs/06` §140) with standalone `globalPriorityQuery = TRUE`
query and direct/nested feature gating. `vkGetPhysicalDeviceQueueFamilyProperties2`
and its KHR alias accept `VkQueueFamilyGlobalPriorityPropertiesKHR/EXT` and
report a truthful continuous priority list containing only
`VK_QUEUE_GLOBAL_PRIORITY_MEDIUM_KHR` (`priorityCount = 1`, unused slots
zeroed). Queue creation parses `VkDeviceQueueGlobalPriorityCreateInfoKHR/EXT`
on `VkDeviceQueueCreateInfo::pNext`, validating sType, duplicate/unknown/
cyclic chains, enum, extension gating, consistent priority across queue
entries sharing family 0, unreported priority while `globalPriorityQuery` is
enabled (`VK_ERROR_INITIALIZATION_FAILED`), and above-default denial without
the query feature (`VK_ERROR_NOT_PERMITTED_KHR`); `VkDeviceQueueInfo2::pNext`
remains required NULL. The accepted priority is stored as a scheduling hint
only: this single-UMA-queue implementation does not change scheduling or claim
higher-priority QoS. No RTL/ISA/TMU/MMIO/ABI change is added.

**Pipeline properties identifier.** `VK_EXT_pipeline_properties` (spec version
1; dependency metadata `(VK_KHR_get_physical_device_properties2) OR
(VK_VERSION_1_1)`) is advertised (`docs/06` §141) with standalone
`pipelinePropertiesIdentifier = TRUE` query and direct/nested feature gating.
`vkGetPipelinePropertiesEXT` is registered in dispatch/function tables and
metadata so it resolves through the loader; it validates feature/extension
gating, `VkPipelineInfoEXT` sType, null pNext and valid device-owned pipeline,
non-null `pPipelineProperties` (there is no validation-only null mode per
VUID-06739), and output `VkPipelinePropertiesIdentifierEXT` sType with null
pNext, writing the output only on success. The identifier is the first 16
bytes of a domain-separated SHA-256 over the pipeline's monotonic object ID,
kind/flags, layout binding declarations, compiled kernel code/metadata and
captured fixed-function state; it is stable for the pipeline lifetime and
distinct per pipeline object, including pipelines created from identical
create infos. It is deliberately process/object-sequence scoped rather than
cross-process stable, and no serialized pipeline cache or offline identifier
matching is claimed. No RTL/ISA/TMU/MMIO/ABI change is added.

**Subgroup size control.** `VK_EXT_subgroup_size_control` (spec version 2;
dependency metadata `VK_VERSION_1_1`, hidden below Vulkan 1.1; promoted into
Vulkan 1.3 core aggregate features/properties) is advertised (`docs/06`
§142) with `subgroupSizeControl = TRUE` and `computeFullSubgroups = TRUE`.
Standalone and Vulkan 1.3 aggregate queries report truthful
`minSubgroupSize = maxSubgroupSize = 32`,
`maxComputeWorkgroupSubgroups = 4` (`maxComputeWorkGroupInvocations 128 / 32`)
and `requiredSubgroupSizeStages = COMPUTE_BIT`; direct/nested device creation
validates extension/core-1.3 gating and booleans. Pipeline stage pNext
`VkPipelineShaderStageRequiredSubgroupSizeCreateInfo` validates sType,
duplicate/unknown/cyclic chains, feature/compute-stage gating, power-of-two
within the fixed 32 range, and conflict with
`ALLOW_VARYING_SUBGROUP_SIZE_BIT`; pipeline stage flags are gated on the
enabled features, `REQUIRE_FULL_SUBGROUPS` is compute-only and validates the
spec local-X multiple and combined workgroup bound. Pipeline metadata stores
the accepted subgroup flags/size; AISA output and execution remain identical
(wave32 compute with full lanes when X is a multiple of 32). Subgroup size
remains fixed at 32 (only required size 32 accepted); clustered/partitioned
operations and non-compute subgroup use reject loudly, and no RTL/ISA/TMU/
MMIO/ABI change is added.

**Pipeline executable properties.** `VK_KHR_pipeline_executable_properties` (spec
version 1; dependency metadata `(VK_KHR_get_physical_device_properties2) OR
(VK_VERSION_1_1)`) is advertised (`docs/06` §143) with standalone
`pipelineExecutableInfo = TRUE` query and direct/nested feature gating.
`vkGetPipelineExecutablePropertiesKHR`,
`vkGetPipelineExecutableStatisticsKHR` and
`vkGetPipelineExecutableInternalRepresentationsKHR` are registered in
dispatch/function tables and metadata. The implementation validates
feature/extension gating, device-owned valid pipeline handles, pipeline
capture flags (`CAPTURE_STATISTICS`/`CAPTURE_INTERNAL_REPRESENTATIONS`),
`executableIndex` bounds, input/output sType and null-pNext rules, count-only
and partial/full array query semantics (`VK_INCOMPLETE`), destroyed handles
and two-pass IR `pData` queries without writing on failure. Truthful output
is one executable per actually compiled stage (compute, or vertex/fragment
graphics), bounded NUL-terminated stage/entry-point names with
`subgroupSize = 32`, five real compile-time statistics as `UINT64` (`AISA
instruction words`, `AISA code size`, `GPRs per lane`, `Shared memory bytes`,
`Subgroup size`), and one opaque `AISA binary` internal representation holding
the actual compiled AISA stream. No optimization-pass or specialization
splitting, disassembly IR, ray-tracing executable kinds or runtime performance
counters are claimed; no RTL/ISA/TMU/MMIO/ABI change is added.

**ASTC decode mode.** `VK_EXT_astc_decode_mode` (spec version 1; dependency
metadata `(VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1)`) is
advertised (`docs/06` §144) with truthful
`decodeModeSharedExponent = FALSE`; requests for that optional feature or
non-boolean values reject loudly, while extension-only devices are accepted.
`VkImageViewASTCDecodeModeEXT` on `VkImageViewCreateInfo` validates
extension gating, duplicate/unknown pNext, the decode-mode enum
(`R16G16B16A16_SFLOAT`, `R8G8B8A8_UNORM`, or `E5B9G9R9_UFLOAT_PACK32`), the
shared-exponent feature gate for E5B9G9R9, ASTC-only view formats and the
HDR-SFLOAT plus R8G8B8A8 combination. Existing RefBackend/RTL TMU ASTC decode
paths are reused for LDR unorm/sRGB and HDR SFLOAT views; `R8G8B8A8_UNORM`
LDR views match CPU decode and HDR `R16G16B16A16_SFLOAT` decode-mode draws
are covered on RTL. No RTL/ISA/descriptor/MMIO/ABI change is added.

**Maintenance6.** `VK_KHR_maintenance6` (spec version 1; dependency metadata
`VK_VERSION_1_1`, hidden below Vulkan 1.1; promoted only to later Vulkan 1.4
beyond this bounded 1.3 profile) is advertised (`docs/06` §145) with
standalone `maintenance6 = TRUE` query and direct/nested feature gating.
Properties truthfully report `blockTexelViewCompatibleMultipleLayers = FALSE`,
`maxCombinedImageSamplerDescriptorCount = 1` and
`fragmentShadingRateClampCombinerInputs = FALSE`. `VkBindMemoryStatusKHR` is
supported on `VkBindBufferMemoryInfo`/`VkBindImageMemoryInfo` chains with
sType/duplicate/unknown/cycle/`pResult` validation, feature/extension gating
and continue-all-binds per-bind result reporting. `vkCmdBindDescriptorSets2KHR`
and `vkCmdPushConstants2KHR` share the bounded descriptor/push-constant state
paths with the legacy commands under strict structure/pNext/layout/stage/
pointer/firstSet/count/dynamic-offset and push-constant overlap validation.
Optional `vkCmdPushDescriptorSet2KHR`/`WithTemplate2KHR` are implemented and
AND-gated on `VK_KHR_push_descriptor`; `VK_EXT_descriptor_buffer` is not
advertised, so its maintenance6 commands are unregistered and direct calls
reject loudly. Null index-buffer binding and zero-index draws work through
existing RefBackend/RTL ICD glue; no RTL/ISA/TMU/MMIO/ABI change is added.

**Memory priority.** `VK_EXT_memory_priority` (spec version 1; dependency
metadata `(VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1)`) is
advertised (`docs/06` §146) with standalone `memoryPriority = TRUE` query and
direct/nested feature gating. `VkMemoryPriorityAllocateInfoEXT` on
`VkMemoryAllocateInfo` validates sType, duplicate/unknown/cyclic pNext,
extension/feature gating and finite priority in `[0, 1]` (NaN, infinities and
out-of-range values reject per VUID 02602), storing the validated hint
(default 0.5) on the memory object without changing allocator eviction or
budget accounting in this single-heap UMA system. All existing import/export,
dedicated-allocation, protected-memory and memory-budget paths are preserved.
`VK_EXT_pageable_device_local_memory` is deliberately not advertised: the
single host-backed UMA heap has no separate host-local heap, OS paging or
device/host migration mechanism, so `vkSetDeviceMemoryPriorityEXT` is not
registered and pageable semantics are not faked. No RTL/ISA/TMU/MMIO/ABI
change is added.

**Image compression control.** `VK_EXT_image_compression_control` (spec version 1;
dependency metadata `(VK_KHR_get_physical_device_properties2) OR
(VK_VERSION_1_1)`) is advertised (`docs/06` §147) with standalone
`imageCompressionControl = TRUE` query and direct/nested device gating.
`VkImageCompressionControlEXT` on `VkImageCreateInfo` validates
sType/duplicate/unknown/cyclic pNext, the exact flags enum (VUID 06747),
`FIXED_RATE_EXPLICIT` pointer/plane counts (06748/06743/06744) and fixed-rate
bits; on the uncompressed UMA backing, `DEFAULT`/`DISABLED` and all-`NONE`
explicit rates create ordinary uncompressed images, while fixed-rate default
or non-`NONE` explicit requests fail loudly with
`VK_ERROR_COMPRESSION_EXHAUSTED_EXT` rather than claiming compression.
`vkGetPhysicalDeviceImageFormatProperties2` validates compression-control
input and reports `DEFAULT/NONE` properties. `vkGetImageSubresourceLayout2EXT`
(hidden KHR/core aliases remain gated by their own extensions) validates
structure/pNext/feature/ownership/aspect/mip/layer rules and returns the same
layout fields as legacy `vkGetImageSubresourceLayout` while truthfully
reporting `VK_IMAGE_COMPRESSION_DISABLED_EXT` and `FIXED_RATE_NONE_EXT` in
`VkImageCompressionPropertiesEXT`; failures write nothing. No RTL/ISA/TMU/
MMIO/ABI change is added.

**Map memory 2.** `VK_KHR_map_memory2` (spec version 1; no dependency metadata
and no feature struct or bits; promoted to Vulkan 1.4 beyond this 1.3 ICD) is
advertised (`docs/06` §148) on all supported profiles.
`vkMapMemory2KHR`/`vkUnmapMemory2KHR` are registered in dispatch/function
tables and extension metadata and resolve via device proc addresses/loader.
`VkMemoryMapInfoKHR`/`VkMemoryUnmapInfoKHR` validation covers
sType/duplicate/unknown/cyclic pNext, flags, memory ownership, host-visible
and non-protected memory, offset/size/`VK_WHOLE_SIZE`/range, already-mapped
and unmapped state, no-write/no-state-corruption on failure, and loud
rejection of `VK_EXT_map_memory_placed` flags/structs and unmap-reserve
flags (that extension is not advertised and its feature bits report FALSE).
The *2 commands share the existing bounded mapping state with legacy
`vkMapMemory`/`vkUnmapMemory`, track the mapped range for flush/invalidate
containment, and clean up on `vkFreeMemory`. No RTL/ISA/TMU/MMIO/ABI change
is added.

**Separate stencil usage.** `VK_EXT_separate_stencil_usage` (spec version 1; no
feature struct, commands or dependency metadata; promoted to Vulkan 1.2) is
advertised (`docs/06` §149) on all profiles.
`VkImageStencilUsageCreateInfo`/EXT is accepted on `VkImageCreateInfo` and
`VkPhysicalDeviceImageFormatInfo2` pNext chains (core Vulkan 1.2+ without the
extension; below 1.2 only with the extension enabled), rejecting
duplicate/unknown/cyclic chains, invalid flag bits/02539, non-depth-stencil
formats, and 02795-02798 usage/`stencilUsage` disagreement while checking
format usage support. Images store separate stencil usage; views, descriptors,
input attachments (VUID 01976), copies, clears, barriers and imageless
framebuffers apply aspect-aware usage checks, with supported bits limited to
`DEPTH_STENCIL_ATTACHMENT`, `TRANSFER_SRC/DST`, `INPUT_ATTACHMENT` and
`TRANSIENT_ATTACHMENT` on combined D24_UNORM_S8_UINT/D32_SFLOAT_S8_UINT
formats. Non-separate image validation/behavior is preserved unchanged; no
RTL/ISA/TMU/MMIO/ABI change is added.

**Depth range unrestricted.** `VK_EXT_depth_range_unrestricted` (spec version 1;
no feature struct, commands or dependency metadata) is advertised
(`docs/06` §150) on all profiles, removing the `[0,1]` restriction from
viewport `minDepth`/`maxDepth`, pipeline/dynamic depth bounds endpoints and
clear depth values while retaining finite/min<=max bounds rules. Viewport
inverted `minDepth > maxDepth` is accepted (no viewport ordering VUID) and
`depthClampEnable` clamps to the sorted viewport depth range in the host
RefBackend and RTL `PrimitiveAssembler`; out-of-`[0,1]` fixed-point fragment
depth saturates consistently into the bounded 24-bit storage domain, while
out-of-range D32 viewport depth/clear requests are rejected loudly. Clear
validation covers `vkCmdClearDepthStencilImage`, `vkCmdClearAttachments`,
render-pass begin and dynamic-rendering begin; pipeline `minDepthBounds`/
`maxDepthBounds` and `vkCmdSetDepthBounds` honor extension gating and
`min<=max`; the Python primitive-assembler model mirrors the RTL viewport
clamp. No new RTL port, MMIO, ISA or ABI change is added.

**Relaxed extended instruction.** `VK_KHR_shader_relaxed_extended_instruction`
(spec version 1; dependency metadata `(VK_KHR_get_physical_device_properties2)
OR (VK_VERSION_1_1)`) is advertised (`docs/06` §151) with standalone
`shaderRelaxedExtendedInstruction = TRUE` query and direct/nested feature
gating. The SPIR-V front end accepts `SPV_KHR_relaxed_extended_instruction`
(no new capability; SPIR-V 1.0+, requires the non-semantic info environment)
and `OpExtInstWithForwardRefsKHR` (4433) with `OpExtInst`-like layout
(`Result Type`, `Result`, `Set`, literal ext opcode and IdRef operands),
validating result type/bounds, non-semantic set membership, at least one
forward-reference operand, duplicate/self/dangling/out-of-range references,
and rejecting forward references in ordinary non-semantic `OpExtInst`.
Relaxed instructions are validated and eliminated before LLVM translation
with no observable semantic effect; AISA output is byte-identical to the
baseline shader. Pipeline creation requires the enabled extension for the
SPIR-V declaration and the enabled feature for opcode use (VUID 10773), and
enforces SPIR-V non-semantic info gating on Vulkan 1.3 or
`VK_KHR_shader_non_semantic_info`. No ISA/RTL/TMU/MMIO/ABI change is added.

**Replicated composites.** `VK_EXT_shader_replicated_composites` (spec version 1;
dependency metadata `(VK_KHR_get_physical_device_properties2) OR
(VK_VERSION_1_1)`) is advertised (`docs/06` §152) with standalone
`shaderReplicatedComposites = TRUE` query and direct/nested device gating.
The SPIR-V front end accepts `SPV_EXT_replicated_composites`, capability
`ReplicatedCompositesEXT` (6024) and `OpConstantCompositeReplicateEXT`
(4461), `OpSpecConstantCompositeReplicateEXT` (4462) and
`OpCompositeConstructReplicateEXT` (4463) with four-word
`Result Type/Result/Value` layout. It validates homogeneous composite result
types whose top-level constituent type ID matches `Value`, constant-class
rules (`OpConstantCompositeReplicateEXT` requires a non-specialization
constant or `OpUndef`; spec-constant form accepts specialization constant/
constant/`OpUndef`; runtime construct accepts any matching value), ID
ordering/duplicates/bounds and pipeline extension/feature gating. Supported
forms lower by expansion to existing ordinary composite operations on
RefBackend and RTL compute+graphics with AISA byte-identical to an equivalent
ordinary shader. Empty structs, zero-length arrays, non-basic matrix result types
and >4096-scalar expansions reject loudly; composite
specialization constants decorated `SpecId` remain rejected under the
existing policy. No ISA/RTL/TMU/MMIO/ABI change is added.

**Float controls 2.** `VK_KHR_shader_float_controls2` (spec version 1;
dependency metadata `VK_VERSION_1_1 AND VK_KHR_shader_float_controls`, hidden
below Vulkan 1.1) is advertised (`docs/06` §153) with standalone
`shaderFloatControls2 = TRUE` query, direct/nested device gating, boolean and
dependency validation and extension-only devices. The SPIR-V front end
accepts `SPV_KHR_float_controls2` (SPIR-V 1.2+), capability `FloatControls2`
(6029), `OpExecutionModeId FPFastMathDefault` (6028) and `FPFastMathMode`
decoration (40), validating scalar float16/float32 targets, constant 32-bit
integer mode operands, the exact supported mask bits and `AllowTransform`
coupling, duplicates, and `NoContraction`/`SignedZeroInfNanPreserve`/`Fast`
interactions, with pipeline extension/feature gating. Fast-math controls are
permissions; the compiler deliberately keeps strict IEEE per-operation
lowering, which is a valid implementation of every accepted mask and keeps
AISA byte-identical to the baseline with compute result 3 on RefBackend and
RTL. No ISA/RTL/TMU/MMIO/ABI change is added.

**Shader stencil export.** `VK_EXT_shader_stencil_export` (spec version 1;
featureless, no extension dependencies) is advertised (`docs/06` §154). The
SPIR-V front end accepts `SPV_EXT_shader_stencil_export`, capability
`StencilExportEXT` (5013), `BuiltIn FragStencilRefEXT` (5014) and execution
mode `StencilRefReplacingEXT` (5027) in fragment shaders, enforcing
fragment-only Output scalar-integer declarations, extension/capability/mode
consistency, write/initialize-or-discard validation (VUID 06686) and 8-bit
stage-interface rejection. The low 8 bits of the exported reference become the
stencil test/write reference for late-Z fragment processing on RefBackend
1x/MSAA D24S8/D32S8/S8 and the RTL SimBackend path; the value occupies a
trailing 16-byte fragment output slot and the RTL path carries it through
fragment record word 4 and an existing unused non-clear clear-colour pair with
no new port, MMIO register, ISA or reported ABI. Shaders not using the
extension keep unchanged layout/AISA, and malformed/partial-write forms reject
loudly.

**Depth clamp zero one.** `VK_EXT_depth_clamp_zero_one` (registry 422) and its
promoted `VK_KHR_depth_clamp_zero_one` alias (registry 605), both spec version
1 with dependency metadata `(VK_KHR_get_physical_device_properties2) OR
(VK_VERSION_1_1)`, are advertised (`docs/06` §155) using the shared
`VkPhysicalDeviceDepthClampZeroOneFeaturesEXT`/KHR feature structure and
`depthClampZeroOne=TRUE` query, with direct/nested device gating and
extension/boolean/dependency validation. When enabled, supported fixed-point
and non-unrestricted floating-point depth formats clamp `FragDepth` to
`[0,1]` on RefBackend and RTL SimBackend staging, `depthClampEnable` viewport
clamping composes before the zero-one clamp, and depth bias is omitted on late
`FragDepth` replacement; feature-off behavior is unchanged. Floating-point
depth with `VK_EXT_depth_range_unrestricted`, active bias with unrestricted
fixed-point depth, `depthClipEnable=false` without `depthClampEnable`, and
multi-viewport `FragDepth` viewport clamping reject loudly. No RTL, ISA,
MMIO or ABI change is added.

**Depth clamp control.** `VK_EXT_depth_clamp_control` (spec version 1;
dependency metadata `(VK_KHR_get_physical_device_properties2) OR
(VK_VERSION_1_1)`; current Khronos defines no `VK_KHR_depth_clamp_control`
alias) is advertised (`docs/06` §156) with standalone `depthClampControl = TRUE`
query, direct/nested device gating and extension-only devices. The ICD
validates `VkPipelineViewportDepthClampControlCreateInfoEXT`, static/dynamic
`VkDepthClampRangeEXT`, `vkCmdSetDepthClampRangeEXT` dispatch and
`VK_DYNAMIC_STATE_DEPTH_CLAMP_RANGE_EXT` (VUIDs 00999/09646/09647/09648/09649
and dynamic-state omission), implementing `VIEWPORT_RANGE_EXT` and
`USER_DEFINED_RANGE_EXT` clamp ranges on RefBackend and RTL SimBackend staging
with `depthClampEnable` and zero-one clamp composition. Non-finite/inverted
ranges, out-of-`[0,1]` draw ranges and bounded RTL ranges outside active
viewport ranges reject loudly; no RTL/ISA/MMIO/ABI change is added.

**YCbCr image arrays.** `VK_EXT_ycbcr_image_arrays` (spec version 1;
dependency metadata `(VK_KHR_sampler_ycbcr_conversion) OR (VK_VERSION_1_1)`) is
advertised (`docs/06` §157) with standalone `ycbcrImageArrays = TRUE` query
and direct/nested device gating. When enabled, bounded 2D/2D_ARRAY YCbCr
images, views, per-layer layouts/transfers, descriptor lowering and arrayed
sampling/fetch work on RefBackend and RTL SimBackend with 64-byte aligned
per-layer strides while single-layer behavior is unchanged. Cube-compatible
YCbCr images, cube views, plane 2D_ARRAY views and feature-off arrays reject
loudly. The RTL `TextureUnit` implements arrayed YCbCr layer selection; no
new ISA/MMIO/ABI is added.

**Discard rectangles.** `VK_EXT_discard_rectangles` (spec version 2;
featureless, dependency metadata `(VK_KHR_get_physical_device_properties2) OR
(VK_VERSION_1_1)`) is advertised (`docs/06` §158) with truthful
`maxDiscardRectangles = 4`. Static
`VkPipelineDiscardRectangleStateCreateInfoEXT` (render-pass and
dynamic-rendering pipelines) and dynamic
`VK_DYNAMIC_STATE_DISCARD_RECTANGLE_EXT`/`_ENABLE_EXT`/`_MODE_EXT` state,
spec-version-2 command gating, `vkCmdSetDiscardRectangleEXT`/`Enable`/`Mode`
dispatch, per-command-buffer state/reset and the spec VUIDs are validated.
Inclusive/exclusive per-sample discard runs before scissor, sample mask,
fragment shading, early tests and ROP on the RefBackend rasterizer and RTL
SimBackend host-staging filter (which compacts per-pixel fragment records
before RTL shading/ROP). Count-0/disabled/default behavior is unchanged and
zero-area rectangles are ineffective but active. No RTL source, port, MMIO,
ISA or ABI change is added.

**Maintenance 7.** `VK_KHR_maintenance7` (spec version 1; dependency
`VK_VERSION_1_1`, hidden below Vulkan 1.1) is advertised (`docs/06` §159)
with standalone `maintenance7=TRUE` query, direct/nested gating and
extension-only devices. Properties report truthful
`robustFragmentShadingRateAttachmentAccess=FALSE`,
`separateDepthStencilAttachmentAccess=FALSE` and dynamic descriptor totals
`16/64/80` (with matching update-after-bind totals); the non-layered
`VkPhysicalDeviceLayeredApiPropertiesListKHR` query returns
`layeredApiCount=0` and preserves caller arrays/entries without synthesizing
layers. Mixed inline+secondary render-pass subpass contents and dynamic
rendering `INLINE` flags are feature-gated (including secondary inheritance
match), pipeline-layout dynamic descriptor totals are enforced, and 32-bit
query results match the low 32 bits of 64-bit queries. No RTL/ISA/MMIO/ABI
change is added.

**Non-seamless cube map.** `VK_EXT_non_seamless_cube_map` (spec version 1;
dependency metadata `(VK_KHR_get_physical_device_properties2) OR
(VK_VERSION_1_1)`) is advertised (`docs/06` §160) with standalone
`nonSeamlessCubeMap=TRUE` query and direct/nested device gating. The sampler
flag `VK_SAMPLER_CREATE_NON_SEAMLESS_CUBE_MAP_BIT_EXT` is accepted only when
the feature/extension are enabled (VUID 06788). With the flag, cube sampling
uses face-local taps with independent sampler U/V address modes (clamp,
repeat, border) across nearest/linear/trilinear/aniso/compare/gather paths on
RefBackend, the RTL `TextureUnit` (carried by existing `TEXTURE_FLAGS` bit 29
on cube descriptors), and the emulator; absent the flag, existing seamless
cube behavior is unchanged. No descriptor layout/ISA/MMIO/ABI/port change is
added.

**Maintenance 5.** `VK_KHR_maintenance5` (spec version 1; dependency
`(VK_VERSION_1_1 AND VK_KHR_dynamic_rendering) OR VK_VERSION_1_3`, hidden
below Vulkan 1.3 while `VK_KHR_dynamic_rendering` is unadvertised) is
advertised (`docs/06` §161) with standalone `maintenance5=TRUE` query,
direct/nested extension/boolean gating and extension-only devices. Properties
report the truthful bounded values (`earlyFragmentMultisampleCoverageAfterSampleCounting=FALSE`,
`earlyFragmentSampleMaskTestBeforeSampleCounting=FALSE`,
`depthStencilSwizzleOneSupport=FALSE`, `polygonModePointSize=TRUE`,
`nonStrictSinglePixelWideLinesUseParallelogram=FALSE`,
`nonStrictWideLinesUseParallelogram=TRUE`). The ICD implements
`vkCmdBindIndexBuffer2KHR` with bounded range/alignment validation and
draw-time robust range enforcement, `vkCmdBindVertexBuffers2`
`pSizes`/`VK_WHOLE_SIZE`, `VK_REMAINING_ARRAY_LAYERS` resolution/gating,
1D-as-2D copy gating, `VkBufferUsageFlags2CreateInfoKHR`/`VkPipelineCreateFlags2CreateInfoKHR`
and chained `VkShaderModuleCreateInfo` validation, and the
`vkGetDeviceImageSubresourceLayoutKHR`/`vkGetRenderingAreaGranularityKHR`/`vkGetImageSubresourceLayout2KHR`
queries. Optional formats `VK_FORMAT_A8_UNORM_KHR` and
`VK_FORMAT_A1B5G5R5_UNORM_PACK16_KHR` stay unadvertised with zero properties.
No RTL/ISA/MMIO/ABI change is added.

**Legacy vertex attributes.** `VK_EXT_legacy_vertex_attributes` (spec version
1; dependency `VK_EXT_vertex_input_dynamic_state`) is advertised (`docs/06`
§162) with standalone `legacyVertexAttributes=TRUE` query, truthful
`nativeUnalignedPerformance=FALSE` property, direct/nested dependency/boolean
gating and extension-only devices. With the feature off, VUID 10389/10390
packed/component alignment rejects are unchanged; when enabled, non-64-bit
packed/unpacked attributes accept legacy alignment/offsets and arbitrary or
zero vertex strides through static or `vkCmdSetVertexInputEXT` dynamic input
state, dynamic numeric-type mismatches use deterministic conversions per VUID
08734, static numeric mismatches enforce VUID 08733, and the shared host
staging feeds both RefBackend and RTL SimBackend. 64-bit/unknown formats
remain loudly rejected; no RTL/ISA/MMIO/ABI change is added.

**8-bit stage interface gating.** Vulkan `VUID-RuntimeSpirv-None-10980`
unconditionally forbids 8-bit integer (and floating-point) elements in SPIR-V
`Input`/`Output` storage classes; declaring the `Int8` capability or enabling
`shaderInt8`/8-bit storage does not enable 8-bit graphics stage interfaces.
The compiler therefore rejects every 8-bit vertex/fragment input/output
variable form (scalar, vector, array, struct or builtin, with or without the
`Int8` capability) loudly with an explicit VUID-RuntimeSpirv-None-10980
diagnostic advising 32-bit stage variables with in-shader pack/unpack
(`docs/06` §129). Separately, the SPIR-V `Int8` capability is recorded as
`uses_int8_capability` in compiler metadata, device creation captures
`shaderInt8` from both `VkPhysicalDeviceShaderFloat16Int8Features` and
`VkPhysicalDeviceVulkan12Features`, and compute/graphics pipeline creation
gates legal Int8-capability shaders on the enabled `shaderInt8` feature
(otherwise `VK_ERROR_FEATURE_NOT_PRESENT`). Existing 32-bit and 16-bit stage
I/O is unchanged; no RTL/ISA/MMIO/ABI change is added.

**Memory budget.** `VK_EXT_memory_budget` (spec version 1; dependency
metadata `(VK_KHR_get_physical_device_properties2) OR (VK_VERSION_1_1)`) is
advertised and reports `VkPhysicalDeviceMemoryBudgetPropertiesEXT` through
`vkGetPhysicalDeviceProperties2` (and the KHR alias), with duplicate/unknown
chain handling consistent with existing property queries (`docs/06` §119).
The single 256 MiB UMA heap reports `heapBudget[0] = 256 MiB` and
`heapUsage[0]` equal to the exact process-wide live `VkDeviceMemory` bytes
across devices/instances (external import/export allocations counted, failed
allocations rolled back, device teardown releases leaked accounting);
unsupported heap entries remain zero. Allocation reservation enforces the
global 256 MiB heap bound across devices, including external import/export
paths, without changing the memory type/heap properties or allocation
semantics for successful allocations. Internal non-`VkDeviceMemory` staging
is excluded and the budget is a fixed full-heap estimate; no RTL source,
MMIO, ABI or CTest row is added.

**Primitive topology list restart.** `VK_EXT_primitive_topology_list_restart`
(spec version 1) is implemented on host RefBackend and default RTL SimBackend:
feature query reports `primitiveTopologyListRestart=TRUE` and
`primitiveTopologyPatchListRestart=FALSE`; `vkCreateDevice` accepts the
feature through direct pNext and `VkPhysicalDeviceFeatures2` chains only when
the extension is enabled, and loudly rejects `primitiveTopologyPatchListRestart`
and invalid feature requests. With the feature enabled, indexed `POINT_LIST`,
`LINE_LIST`, `TRIANGLE_LIST`, `LINE_LIST_WITH_ADJACENCY` and
`TRIANGLE_LIST_WITH_ADJACENCY` draws split at the format reset index
(0xFF/0xFFFF/0xFFFFFFFF), discard incomplete list primitives per segment and
never fetch the reset index; feature-off behavior, strip/fan restart,
default RTL contracts and the A-block ABI are unchanged (the feature rides the
existing per-draw `restartEnable` config with no new MMIO port). Patch-list
topology remains unsupported and rejects loudly; the 1.0 dependency is
`VK_KHR_get_physical_device_properties2` or Vulkan 1.1.

**Scalar float32 atomics.** `VK_EXT_shader_atomic_float` (spec version 1)
and `VK_EXT_shader_atomic_float2` (spec version 1, depends on the former)
are advertised on host RefBackend and the default RTL SimBackend for a bounded
scalar binary32 slice: `OpAtomicExchange`, `OpAtomicLoad`, `OpAtomicStore`,
`OpAtomicFAddEXT`, `OpAtomicFMinEXT` and `OpAtomicFMaxEXT` on
`StorageBuffer`, `Workgroup` and `R32_SFLOAT` storage-image/storage-texel-buffer
memory. Feature queries expose only `shaderBufferFloat32Atomics`/`Add`/`MinMax`,
`shaderSharedFloat32Atomics`/`Add`/`MinMax` and
`shaderImageFloat32Atomics`/`Add`/`MinMax`; float16/float64/sparse/vector bits
report false and reject loudly at device creation. Device creation requires
the matching extension to be enabled for its feature bits, and pipeline
creation gates each storage class and operation (load/store/exchange vs add vs
min/max) on the compiler's feature metadata. Add/min/max lower to a bounded
bitwise-compare CAS loop over the existing 32-bit integer `ATOM`/`ATOMS`
selector using FPU `FADD`/`FMIN`/`FMAX`; exchange uses the existing
`ATOM.EXCH` selector and load/store use the existing guarded 32-bit memory
paths. `FMIN`/`FMAX` follow IEEE minimum/maximum NaN and signed-zero rules
(one NaN returns the other operand, `+0`/`-0` yields `-0` for min and `+0` for
max). No new ISA, MMIO, ABI, backend or RTL change is introduced, so the same
AISA words execute on both backends. The pinned SPIR-V headers define
`SPV_EXT_shader_atomic_float_add` and `SPV_EXT_shader_atomic_float_min_max`
with `AtomicFloat32AddEXT` (6033) and `AtomicFloat32MinMaxEXT` (5612), opcodes
`OpAtomicFAddEXT` (6035), `OpAtomicFMinEXT` (5614) and `OpAtomicFMaxEXT`
(5615); there is no `OpAtomicFExchangeEXT` in the headers, so float exchange
is the core `OpAtomicExchange` opcode. Float16/float64/vector/sparse atomics,
floating-point atomics on RGBA8/RGBA16F or uniform blocks, and unsupported
float capability declarations (`AtomicFloat16AddEXT`, `AtomicFloat64AddEXT`,
`AtomicFloat16MinMaxEXT`, `AtomicFloat64MinMaxEXT`, `AtomicFloat16VectorNV`,
`SPV_EXT_shader_atomic_float16_add`) reject loudly.

**Multi-draw.** `VK_EXT_multi_draw` is advertised and accepted at device
creation, with `VkPhysicalDeviceMultiDrawFeaturesEXT::multiDraw = VK_TRUE`
and `VkPhysicalDeviceMultiDrawPropertiesEXT::maxMultiDrawCount = 64`
(reported through `vkGetPhysicalDeviceFeatures2`/`Properties2`; `maxDrawIndirectCount`
reports 65535).  `vkCmdDrawMultiEXT` and `vkCmdDrawMultiIndexedEXT` accept 0..64
host-side `VkMultiDrawInfoEXT`/`VkMultiDrawIndexedInfoEXT` records with an
explicit stride (at least the structure size and 4-byte aligned when
`drawCount > 1`), optional `pVertexOffset` for indexed records, and expand
each record through the validated `vkCmdDraw`/`vkCmdDrawIndexed` path in
order; zero-count records are skipped.  `drawCount > 64`, null arrays,
undersized/misaligned strides, bad index/vertex counts, and unbound
pipelines/vertex buffers are rejected loudly without recording.  Because the
expansion reuses the existing draw path, dynamic-state snapshots and the
RefBackend/RTL draw differentials are inherited unchanged; no new RTL or
shader encoding is added.

**Query breadth.** `vkGetPhysicalDeviceFormatProperties2` returns the same
`VkFormatProperties` as the core query; format/feature/limit queries cover
the extended storage formats (`RGBA8_UINT`/`RGBA8_SINT` storage/transfer/
sampled bits with no atomics, unsupported RGBA32F reporting all-zero
features, storage+sampled combination rejection), `VK_EXT_multi_draw`
(feature true, `maxMultiDrawCount=64`), `VK_EXT_robustness2`,
`VK_EXT_pipeline_robustness`, `VK_EXT_pipeline_creation_feedback`, `VK_EXT_image_robustness`, `VK_EXT_load_store_op_none`, `VK_EXT_shader_module_identifier`, `VK_EXT_image_sliced_view_of_3d`, `VK_EXT_image_2d_view_of_3d`, `VK_EXT_mutable_descriptor_type`, `VK_KHR_shader_subgroup_uniform_control_flow`, `VK_KHR_shader_maximal_reconvergence`, `VK_EXT_subpass_merge_feedback`, `VK_KHR_shader_expect_assume`, `VK_EXT_image_view_min_lod`, `VK_KHR_workgroup_memory_explicit_layout`, `VK_KHR_line_rasterization`/`VK_EXT_line_rasterization`, `VK_KHR_global_priority`/`VK_EXT_global_priority`/`VK_EXT_global_priority_query`, `VK_EXT_pipeline_properties`, `VK_EXT_subgroup_size_control`, `VK_KHR_pipeline_executable_properties`, `VK_EXT_astc_decode_mode`, `VK_KHR_maintenance6`, `VK_EXT_memory_priority`, `VK_EXT_image_compression_control`, `VK_KHR_map_memory2`, `VK_EXT_separate_stencil_usage`, `VK_EXT_depth_range_unrestricted`, `VK_KHR_shader_relaxed_extended_instruction`, `VK_EXT_shader_replicated_composites`, `VK_KHR_shader_float_controls2`, `VK_EXT_depth_clamp_zero_one`/`VK_KHR_depth_clamp_zero_one`, `VK_EXT_depth_clamp_control`, `VK_EXT_shader_stencil_export`, `VK_EXT_ycbcr_image_arrays`, `VK_EXT_discard_rectangles`, `VK_KHR_maintenance7`, `VK_EXT_non_seamless_cube_map`, `VK_KHR_maintenance5`, `VK_EXT_legacy_vertex_attributes`, `VK_KHR_buffer_device_address` and the advertised limits.  Unsupported
shader/extension combinations stay unadvertised and are rejected at
`vkCreateDevice` with `VK_ERROR_EXTENSION_NOT_PRESENT` (tested for
`VK_EXT_mesh_shader`, `VK_KHR_variable_pointers` and
`VK_EXT_transform_feedback`).  Evidence: `state_breadth_host`
(`AURORA_VK_STATE_BREADTH=1 ./build/vulkan/test_graphics`) covers format/
formatProperties2 echoes, unsupported-format zero features, rejected
storage+sampled RGBA8_SINT combination, extension gating/query, dynamic
pipeline rejection matrix, missing/unset dynamic state rejection, invalid
setter rejections, scissored dynamic draw pixels, multi-draw vs single-draw
pixel coverage, indexed multi-draw byte-exact equality and invalid multi-draw
argument rejection.

## 6. Render-pass mapping
Implemented by `sw/vulkan` for one to four colour attachments plus an
optional shared `D32_SFLOAT`/D24S8/D32S8 depth/stencil attachment and one to
four subpasses (the `Aurora` column names the equivalent hardware stage; the
reference backend executes it in software).

| Vulkan | Aurora |
|---|---|
| Colour attachment images | linear/2D image BOs; 1–4 attachments in order 0..N-1 |
| Depth attachment image | linear/2D D32_SFLOAT image BO |
| `loadOp = CLEAR` (colour) | one fill per attachment with `pClearValues[i]` before the draw |
| `loadOp = CLEAR` (depth) | CP `FILL` with `pClearValues[1].depthStencil.depth`, default 1.0 |
| `loadOp = LOAD` | preserve image contents (including seeded multi-subpass colour attachments; `CLEAR` clears once before subpass 0, `DONT_CARE` does not clear); `VK_ATTACHMENT_LOAD_OP_NONE_EXT` performs no clear/load access (gated on the enabled extension) |
| `storeOp = STORE` / `DONT_CARE` | `STORE` keeps ROP colour/depth writes; `DONT_CARE` is accepted and leaves the backend's stored bytes unspecified by the contract; `VK_ATTACHMENT_STORE_OP_NONE(_EXT)` has no deferred store pass, leaves untouched attachments byte-identical and keeps direct-rendered values as a permitted DONT_CARE outcome (core 1.3 or extension gated) |
| Subpass | `DRAW` command range; `vkCmdNextSubpass`/`vkCmdNextSubpass2` records a bounded transition between 1..4 subpasses (G6.9g.2) |
| `vkCmdBeginRenderPass(..., VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS)` + `vkCmdExecuteCommands` | secondary command-buffer draw commands expand in execution order into the same `DRAW` range (G6.9g; per-subpass inheritance/execution in G6.9g.2, multi-subpass chain in G6.9g.4) |
| Input attachment | `VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT` (`subpassInput`/`subpassLoad`) reads an earlier 1× RGBA8_UNORM colour attachment in `SHADER_READ_ONLY_OPTIMAL` layout through the existing `TLD` texel-fetch path; descriptor/view must match the active subpass input slot (chained across subpasses in G6.9g.4) |
| Preserve attachment | reference validated against the attachment range/subpass usage (including depth/resolve attachments unused by that subpass, rejecting same-subpass colour/depth/resolve/input overlaps) and kept untouched across the subpass |
| Subpass dependency | `FENCE` / `MEMBAR.GPU`; bounded multi-edge chains with `VK_SUBPASS_EXTERNAL` source/destination (both-external rejected), `NONE`/`BY_REGION` flags, validated graphics stage/access masks and framebuffer-space self-dependency rules; unsupported flags/stages/accesses and backwards/invalid indices rejected loudly |
| Cull/front-face/depth/blend state | `aurora_draw_desc` fields |
| Vertex / fragment stage | VS dispatch / FS dispatch |

**G6.9g bounded render-pass secondary command buffers.** Secondary command
buffers allocate with `VK_COMMAND_BUFFER_LEVEL_SECONDARY` and begin only with a
`VkCommandBufferInheritanceInfo` whose `renderPass` is a valid render pass for
the same device, whose `subpass` is 0 (the only subpass), whose optional
framebuffer was created for that render pass (null is allowed and resolves to
the active framebuffer when executed), with no unsupported `pNext` chain, and
whose query enable/flags/pipeline-statistics fields follow the core
`inheritedQueries` contract (§5.5) when execution inherits an active query.
The secondary records graphics-state binds (`vkCmdBindPipeline`, descriptor
sets, push constants, vertex/index buffers), draws (direct/indexed/indirect and
the bounded indirect-count forms), and `vkCmdBeginQuery`/`vkCmdEndQuery`/
`vkCmdWriteTimestamp`; the bound pipeline must have been created for the
inherited render pass. `vkCmdBeginRenderPass` accepts
`VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS`, under which inline draws are
rejected and only `vkCmdExecuteCommands` (plus bind state, which records
nothing) is accepted until `vkCmdEndRenderPass`. Each executed secondary was
ended (executable), is a secondary for the same device, inherited the active
render pass (and either the active framebuffer or null), and contains only
supported draw/query/timestamp commands targeting that pass/framebuffer; the
whole execute list is validated atomically before any command is appended.
Non-rendering secondaries additionally allow synchronization/queries/reset/
copy and direct `vkCmdDispatch` (indirect dispatch and render-pass reset/copy
remain loud rejections). Execution outside a
render pass, under `VK_SUBPASS_CONTENTS_INLINE`, under dynamic rendering, with
an active conditional region (active occlusion/pipeline-statistics queries are
allowed when `inheritedQueries` inheritance fields match, §5.5), nested
execution from another secondary, direct queue submission of a secondary,
non-secondary/mismatched/unended entries, or any unsupported recorded command
in a secondary is rejected loudly with no partial mutation. Executed draws use the identical
RefBackend/RTL rasterizer, shader and ROP path as inline draws, including 4×/8×
MSAA resolve attachments; inline and secondary output is byte-identical and
the `secondary_commands_host`/`secondary_commands_rtl` rows compare every
colour/depth/resolve dump between backends. **G6.9g.2** adds bounded
multi-subpass render passes (1..4 subpasses): per-subpass colour/depth
references, `vkCmdNextSubpass`/`vkCmdNextSubpass2`, resolve attachments limited
to the last subpass, preserve attachment lists, ordered subpass dependencies
(including `VK_DEPENDENCY_BY_REGION_BIT`; backwards/invalid indices and
unsupported flags rejected) and fragment input attachments (`subpassInput` /
`OpImageRead` lowered to an exact per-pixel `TLD` read from the earlier 1×
RGBA8_UNORM colour attachment or a depth/stencil aspect attachment; read-only
`SHADER_READ_ONLY_OPTIMAL` descriptor must match the active subpass view). Per-subpass secondary command buffers
inherit subpass 0..N-1 and execute across `vkCmdNextSubpass`; inline and
secondary output is byte-identical (`multi_subpass_host`/`multi_subpass_rtl`).
Batch-13/rptmux S3.1 extends the bounded subpass count to 1..8 and adds
inherited render-area clipping plus dynamic viewport/scissor capture in
secondaries; S3.2 adds partial/multi-rectangle colour resolves, attachment
load/store and aliasing checks. Unsupported forms—>8 subpasses,
zero/duplicate colour references, overlapping
or non-earlier/MSAA/unsupported input attachments, invalid/duplicate/overlapping
preserve attachments, invalid/backwards/flagged dependencies, non-last
resolves, mismatched pipeline subpass/input index/descriptor type and
wrong-layout input descriptors—remain loudly rejected with no partial
mutation. **G6.9g.4** adds bounded dependency and attachment breadth on top:
multi-edge chains (`external -> 0 -> 1 / 0 -> 2 -> external`), external
source/destination and intra-subpass self-dependency validation, a bounded
stage mask (`TOP`/`BOTTOM_OF_PIPE`, `DRAW_INDIRECT`, `VERTEX_SHADER`,
`FRAGMENT_SHADER`, `EARLY`/`LATE_FRAGMENT_TESTS`, `COLOR_ATTACHMENT_OUTPUT`,
`ALL_GRAPHICS`) and access mask (input/colour/depth-stencil attachment
read/write plus memory read/write) with `NONE`/`BY_REGION` flags; LOAD/CLEAR/
DONT_CARE and STORE/DONT_CARE combinations with preserve lists spanning
subpasses; and loud rejection of zero/missing/backwards/duplicate-external
dependencies, unsupported flags/stages/accesses, invalid resolve/attachment
load-store ops, v2 attachment pNext/subpass flags, and any framebuffer
attachment slot pair backed by the same image (even through distinct views).
The G6.9g.2 two-subpass scene remains byte-identical; the new 3-subpass,
4-attachment colour-only chain exercises LOAD-preserved seeded left pixels,
CLEAR vs DONT_CARE load, DONT_CARE/STORE combinations, preserve lists across
both later subpasses and chained `subpassInput` reads with inline and
per-subpass secondary output identical on RefBackend and RTL (evidence row in
`docs/06-verification.md`).
**G6.9g.3** adds bounded dynamic-rendering secondary command buffers.
Secondary command buffers begin with `VkCommandBufferInheritanceInfo`
`renderPass = VK_NULL_HANDLE`, `subpass = 0`, null framebuffer and exactly one
`VkCommandBufferInheritanceRenderingInfo` in `pNext` (1–4 colour formats,
optional D32/D24S8/D32S8 depth/stencil format pair, 1×/4×/8× sample count,
`flags = 0`, `viewMask = 0`); query/conditional/viewport-scissor inheritance
structures, occlusion/query inheritance fields and unsupported
flags/formats/sample counts are rejected loudly. `vkCmdBeginRendering` accepts
`VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT` (inline draws are then
rejected) or inline flags 0, and `vkCmdExecuteCommands` validates the whole
list before recording: every entry must be an executable same-device
dynamic-rendering secondary whose inherited formats, depth/stencil formats and
sample count match the active primary attachments; non-multiview layered
(`layerCount` 1..256) dynamic secondaries are supported because the primary
render instance's `layerCount` governs shader `Layer` routing, out-of-range
discard, fragment `gl_Layer` input and per-layer RTL ROP jobs at execution
(time deferral for dynamic secondary clear-attachment validations), while
secondary `viewMask != 0`, primary multiview + secondary contents and
mismatched inherited framebuffer layer counts reject loudly; `vkCmdEndRendering` closes
the secondary-contents region. Draw recording in a dynamic secondary validates
the bound pipeline's dynamic rendering formats/samples against the inherited
rendering info and carries the pipeline's static viewport/scissor and other
static state; pipelines using the bounded dynamic-state subset record the
latest `vkCmdSet*` snapshot at draw time and execute through the same draw
validation (dynamic states outside the bounded subset still reject at
pipeline creation).
Execute-time prevalidation rejects a destroyed/re-recorded secondary before
any draw runs, and rejected list entries/inline draws inside secondary contents
record nothing. Accepted secondary draws expand onto the identical
RefBackend/RTL rasterizer/shader/ROP path (including 2-target MRT and 4× MSAA
colour/depth/resolve attachments); `dynamic_rendering_secondary_host` and
`dynamic_rendering_secondary_rtl` compare inline/secondary and RefBackend/RTL
dumps. Secondary inheritance of queries/conditional rendering, suspend/resume,
multiview, nested execution and dynamic pipeline state beyond
`VIEWPORT`/`SCISSOR` remain rejected. Batch-13/rptmux S3.1 adds inherited
render-area clipping and effective dynamic viewport/scissor capture (four new
dumps in `test_inherited_state_and_render_area`); S3.2 adds exact
partial/multi-rectangle colour resolve formats and rejects aliased
attachments/resolves with negative tests.
S6.5 extends bounded dynamic pipeline state to viewport, scissor, line width, cull mode, front face, depth test, depth write and depth compare; Batch-15 residual extends the same snapshot path to dynamic stencil test/op/masks/reference, depth bounds, constant depth bias/enable, primitive topology/restart, vertex binding stride and viewport/scissor-with-count forms (remaining blend/logic/extended-dynamic-state3/rasterizer-discard states reject loudly).

Supported graphics matrix (verified by `graphics_pipeline` + `demo_triangle` +
`demo_cube`):

| Area | Supported | Gaps |
|---|---|---|
| Images | 2D, linear, RGBA8 UNORM colour (attachment/transfer), RGBA8/RGB10A2/sRGB/RGBA16/RGBA32F and bounded SFLOAT targets (1× replace or bounded binary32 float blend; 1× mixed-width 8/16-byte secondary MRT targets) and bounded 1× replace/write-mask R8_UNORM/R8G8_UNORM (also MRT-mixed and large-point targets; R8 preserves its shadow-sampled/transfer role) render targets and D32_SFLOAT/D24S8/D16_UNORM/D32S8/X8_D24/S8_UINT depth/stencil (1× D16/X8_D24/S8_UINT on the RTL path; depth attachment only), 1 mip/layer; colour/depth attachments at 1× or fixed-pattern 4×/8× (4×/8× attachment-only; MSAA colour covers RGBA8/RGB10A2/sRGB8_ALPHA8/RGBA16 with RGBA16 attachment 0 only; depth D32/D24S8/D32S8), device-local + host-visible | optimal tiling, sRGB/BGRA/float colour formats, mips, arrays, cubemaps, multisampled sampling/copy, MSAA D16/X8/S8 |
| Render pass | 1–4 colour attachments (indices 0..N-1) + optional D32/D24S8/D32S8 depth at index N + optional per-attachment 1× colour resolves at indices N(+depth)+0..N-1 (all-or-none; single target keeps legacy index) + optional 1× depth/stencil resolve attachment via `VkSubpassDescriptionDepthStencilResolve` (vkCreateRenderPass2), per-attachment `CLEAR`/`LOAD`/`DONT_CARE` and `STORE`/`DONT_CARE`, 1–8 subpasses with `vkCmdNextSubpass(2)`, per-subpass colour/depth references, preserve attachment lists, bounded multi-dependency chains (`vkCreateRenderPass`/`2`, `VK_SUBPASS_EXTERNAL` source/destination, `NONE`/`BY_REGION`, validated graphics stage/access masks and self-dependency rules) and 1× RGBA8_UNORM input-attachment sampling (`VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT`, read-only `SHADER_READ_ONLY_OPTIMAL` view matching the active subpass input; resolves limited to the last subpass and may cover 1..16 non-overlapping partial 2D rectangles); G6.9g render-pass secondary command buffers support `VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS` + `vkCmdExecuteCommands` with draw-only inheritance for subpass 0..N-1 (matching/optional null framebuffer, inherited render area/viewport/scissor, graphics-state binds + draws only; inline/secondary byte-exact pixels including 4×/8× MSAA resolves); G6.9g.3 dynamic-rendering secondary command buffers support `VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT` + `VkCommandBufferInheritanceRenderingInfo` format/sample inheritance and atomic `vkCmdExecuteCommands` validation with the same draw/ROP path; bounded core dynamic state (Batch-15 residual set in §5.9) accepted, remaining dynamic state rejected; 1× and 4×/8× MRT support 1..4 mixed-format colour targets, with 1× wide 8/16-byte secondary targets via per-target 16-byte source slots (two-line 128-byte record) and 4×/8× RGBA16 target 0 only + shared D32/D24S8/D32S8 depth (per-sample stencil supported; render-pass clears use the ROP fast-clear at 4×/8× for colour/depth/stencil); dynamic rendering supports the same 1–4 colour/optional D32/D24S8/D32S8 depth set with per-attachment `CLEAR`/`LOAD`/`DONT_CARE` and `STORE`/`DONT_CARE`, all-or-none per-attachment 1× AVERAGE colour resolves, combined depth/stencil requiring matching `pStencilAttachment` view/layout, bounded depth/stencil resolve (one shared resolve view for dual aspects), partial render areas clipped for draws, and 4×/8× MRT. Unsupported resolve modes, partial/mismatched CUBE/3D resolves, MSAA secondary 8/16-byte MRT targets (1× mixed-width supported), >8 subpasses, MSAA/non-RGBA8/non-earlier/overlapping input attachments, invalid preserve/dependency forms, mismatched dynamic-rendering secondary inheritance/execution, inherited conditional rendering in unsupported secondary forms, suspend/resume, attachment/resolve image aliasing and CLEAR/resolve with a partial render area stay rejected loudly; inherited occlusion/pipeline-statistics queries, secondary query/timestamp commands, non-rendering secondary reset/copy and direct compute dispatch are supported under `inheritedQueries` (§5.5). | >4 colour attachments, >8 subpasses, partial render-pass/dynamic resolves with clear or depth/stencil, MSAA/multi-subpass input-breadth beyond 1× RGBA8_UNORM, multiview, unsupported resolve modes, secondary conditional/indirect-dispatch/copy-command breadth, dynamic pipeline state beyond the bounded §5.9 set |
| Pipeline | vertex + fragment SPIR-V → AISA, float vertex attributes (1–4 comps, locations 0–15, per-vertex bindings), static/dynamic viewport/scissor (1..16 slots and per-primitive `ViewportIndex` selection; bounded dynamic-state set in §5.9), vertex user `ClipDistance`/`CullDistance` (up to 8 combined planes, clip with edge interpolation and primitive cull), `TRIANGLE_LIST`/`TRIANGLE_STRIP`/`TRIANGLE_FAN`/`POINT_LIST`/`LINE_LIST`/`LINE_STRIP` plus `LINE_LIST_WITH_ADJACENCY`/`LINE_STRIP_WITH_ADJACENCY`/`TRIANGLE_LIST_WITH_ADJACENCY`/`TRIANGLE_STRIP_WITH_ADJACENCY` (G6.11 + adjacency, 1×/no cull for points/lines/line adjacency; adjacency accepted without a geometry stage and only the main primitive rasterizes), wide lines `lineWidth` in `[1, 8]` in 1/16-pixel steps for line topologies including adjacency and indexed line-strip restart (width 1 keeps diamond-exit; wider lines are exact fixed-point butt-capped rectangles; limits report `lineWidthRange=[1,8]`, `lineWidthGranularity=1/16`), cull none/front/back (triangles), depth test/write (all 8 compare ops on both host and RTL 1× formats), push constants (offset 0), per-target blend/mask (legacy 9 ROP modes plus bounded Vulkan blend factors 0..18, ADD/SUBTRACT/REVERSE_SUBTRACT/MIN/MAX, constant blend colour/alpha, all 16 logicOp modes and dual-source `SRC1_COLOR`/`SRC1_ALPHA` factors through the default 134-port RTL ROP; also per sample at 4×/8× MSAA; bounded 1× binary32 float blending on RGBA32F and SFLOAT targets for factors 0..14 with ADD/SUBTRACT/REVERSE_SUBTRACT/MIN/MAX, exact 0/1/UNORM-constant handling and RNE binary16 encode; 1× mixed-width secondary 8/16-byte MRT targets through the two-line record), single front=back stencil test/write with all eight compares/ops and read/write masks on D24S8/D32S8/S8_UINT at 1× and D24S8/D32S8 4×/8× MSAA | stippling, MSAA points/lines/line adjacency, wide lines with MSAA, line joins beyond butt caps, dynamic blend/logic/extended-dynamic-state3/rasterizer-discard/vertex-input-layout states beyond the bounded core §5.9 set, geometry/tessellation stages (compute-based staging only, [`geometry-staging.md`](geometry-staging.md); adjacency with tessellation unsupported), stencil on D24/D32_SFLOAT, split front/back stencil state, MSAA float blend, dual-source SRC1 float factors, batched multi-target wide clears, MSAA secondary wide MRT targets and RGBA32F logicOp |
S6.5 extends bounded dynamic pipeline state to viewport, scissor, line width, cull mode, front face, depth test, depth write and depth compare; Batch-15 residual extends the same snapshot path to dynamic stencil test/op/masks/reference, depth bounds, constant depth bias/enable, primitive topology/restart, vertex binding stride and viewport/scissor-with-count forms (remaining blend/logic/extended-dynamic-state3/rasterizer-discard states reject loudly).
| Shading | straight-line/uniformly-branched vertex & fragment subset, `gl_Position`, `VertexIndex`, location varyings, vertex `gl_ClipDistance`/`gl_CullDistance`, perspective-correct interpolation | `FragCoord`, flat/integer varyings, fragment clip/cull distance reads, sampling |
| Readback | `vkCmdCopyImageToBuffer`/`2`, `vkCmdCopyBufferToImage`/`2`, `vkCmdCopyImage`/`2`, `vkCmdCopyBuffer`/`2`, `vkCmdBlitImage`/`2`, `vkCmdResolveImage`/`2` (4×/8×→1× colour, per attachment), mapped image memory; subregions, mips, array layers, 3D z slices, padded row/height pitches, block-aligned partial and full-mip compressed BC1..BC5/ASTC copies and bounded nearest/linear RGBA8 blits | format-converting copies/blits, 2D↔3D copy mixing, copy-transform pNext chains, multisampled copies, depth/stencil copies/resolves, blit formats beyond 4-byte RGBA8, linear blit beyond RGBA8_UNORM, non-block-aligned/misaligned compressed copies, BC6H/BC7 compressed volumes |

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
no far-plane clip. The render pass supports sample count 1 or fixed-pattern 4×/8×
(§5.3); MSAA does not change the 1× path.

### RTL graphics path (G6)

With `AURORA_VK_BACKEND=sim`, `vkCmdDraw` for the subset above runs the vertex
shader, the G6.1 primitive assembler, the A20 rasterizer, the fragment shader
and the ROP on the RTL model. The host performs only the work the RTL does not:
vertex attribute fetch, scissor, flat provoking-value forwarding, float
colour packing and D32↔24-bit depth staging. Up to four non-flat
(smooth/noperspective) fragment input locations run in the RTL rasterizer
(blocks 0/1 in line 0, blocks 2/3 in the final extension line); a fragment
shader requesting a fifth non-flat location rejects loudly at pipeline
creation instead of falling back to host interpolation.
Triangle-list/strip/fan and point/line assembly, near/far + guard-band
clipping, culling, the perspective divide and the viewport transform execute in
`PrimitiveAssembler.scala`. **G6.11** adds `VK_PRIMITIVE_TOPOLOGY_POINT_LIST`,
`LINE_LIST` and `LINE_STRIP` (plus indexed list/line-strip restart): the assembler
emits one/two-vertex records in the triangle ABI, clips points by depth only and
lines against the six planes, and bakes the provoking-vertex payload (second
line vertex under Vulkan's default LAST_VERTEX convention). The rasterizer
covers a `PointSize` square (1.0..64.0 at 1/16 granularity in the RTL; the ICD
programs 1.0 because the compiler subset has no `gl_PointSize`) and lines:
width 1.0 uses the documented half-open diamond-exit rule, while widths
1.0..8.0 in 1/16 steps use an exact fixed-point butt-capped rectangle
(`0 <= U < L2`, `4*V^2 <= L2*w^2`; lateral edges inclusive, final cap
half-open) on the 1x path for line lists/strips, indexed strip restart and
line adjacency. 1/w, depth and up to four Q8.24 varying blocks (blocks 0/1
inline, blocks 2/3 in the extension line) interpolate along the segment with
the same t-projection; flat uses the provoking vertex and wide lines keep
`lineWidthRange=[1,8]`/`lineWidthGranularity=1/16`; invalid widths
(`<=0`, NaN, `>8`), MSAA wide lines, culling/derivatives on lines and stipple
remain loud rejections. **G6.1 adjacency** accepts
`LINE_LIST_WITH_ADJACENCY`, `LINE_STRIP_WITH_ADJACENCY`,
`TRIANGLE_LIST_WITH_ADJACENCY` and `TRIANGLE_STRIP_WITH_ADJACENCY` without a
geometry shader stage: the assembler fetches/validates the full 4/6-vertex
adjacency window (including out-of-range faults and host staging) but clips,
culls and rasterizes only the Vulkan main line/triangle with segment-local
restart and provoking rules. Indexed list restart (point/line/triangle lists
and adjacency lists) is enabled when the pipeline/device has
`VK_EXT_primitive_topology_list_restart`'s `primitiveTopologyListRestart`
feature; patch-list topology/restart remains outside the subset. Culling, MSAA
points/lines/line adjacency, patch-list restart, stipple, wide lines with MSAA
and geometry/tessellation stages are rejected loudly. The `demo_triangle_rtl` and `demo_cube_rtl`
CTests run each demo through the loader at 64×64 with both backends and compare
the images pixel for pixel; `primitives_rtl` does the same for points and lines,
and `wide_lines_rtl` covers widths 1/2/3.5/8, strip/restart/adjacency and
limits/negative matrix.
The cube demo additionally checks its CPU reference coverage, face colours,
hidden-face rejection and depth buffer.  The exact subset, the four simulator
passes per draw, the loud-failure table, measured cycles and the limitations
(no MSAA points/lines/line adjacency, stippling, line joins beyond butt caps,
geometry or tessellation, so adjacency with tessellation is absent; adjacency lines
rasterize only the main line; 128×128 maximum framebuffer; 24-bit RTL depth)
are in
[`vulkan-rtl-backend.md §5`](vulkan-rtl-backend.md#5-graphics-on-the-rtl-g6).

The raw A20 pipeline (no ICD) remains available for stage-level checks:
`PYTHONPATH=sw python3 tests/graphics/run_triangle.py --sim build/obj_dir/aurora_sim`
and `run_cube.py` emit their own scripts, compare every pixel against the
rasterizer/ROP models and exercise the RTL ABI directly.

### 6.1 Indirect commands

`vkCmdDrawIndirect`, `vkCmdDrawIndexedIndirect`, `vkCmdDispatchIndirect`,
`vkCmdDrawIndirectCount`, `vkCmdDrawIndexedIndirectCount` and the
`VK_KHR_draw_indirect_count` aliases are implemented on both backends.  The
argument block is read from the device/UMA memory image at **submit** time
(the emulator's device memory *is* host-visible memory, so the bytes the model
sees and the bytes the ICD reads are the same allocation image), then the
parsed counts are fed into the same `execute_draw`/`execute_dispatch` path as
the direct command.  The indirect fetch itself is host glue because the RTL CP
has no indirect-argument fetch command; the vertex/fragment stages, rasterizer,
ROP and compute AISA code still execute in the selected backend.  Updating the
argument block after recording and before submission is observed.

| Piece | Implemented | Rejected loudly |
|---|---|---|
| Draw indirect | `VkDrawIndirectCommand` (`vertexCount`, `instanceCount`, `firstVertex`, `firstInstance`) and the indexed `VkDrawIndexedIndirectCommand` (`indexCount`, `instanceCount`, `firstIndex`, `vertexOffset`, `firstInstance`); indexed draws reuse the same index fetch, primitive-restart and vertex-staging path, and instancing runs through the same direct-draw path (same images as `vkCmdDraw*`) | `instanceCount > 64`, `firstInstance + instanceCount` overflowing 32 bits, or instance staging above 1,048,576 records |
| Dispatch shape | Bounded 2-D/3-D `vkCmdDispatch(gx,gy,gz)` and indirect dispatch: each grid axis 1..65535, total workgroups 1..2^32-1 (x-fastest order), each block axis 1..128 with product 1..128 threads; direct zero dimensions, over-limit axes, total-count overflow and over-size pipelines are rejected loudly; indirect zero dimensions are a legal no-op | a group count above the advertised `maxComputeWorkGroupCount`, total-count overflow, zero direct count, or a local size above the advertised limits |
| Indirect count | `vkCmdDraw*IndirectCount` reads a `uint32` count from the count buffer, clamps it to `maxDrawCount`, and executes at most `maxDrawIndirectCount` structures | count-buffer/usage/range errors and `maxDrawCount > maxDrawIndirectCount` |
| Buffer rules | `VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT`, 4-byte aligned offset, stride multiple of 4 and at least the argument-structure size when more than one structure is read, full range inside the bound buffer | missing usage, unbound buffer, misaligned offset, short stride, out-of-range block, `drawCount > 65535` |
| Counts | `drawCount = 0`, `vertexCount/indexCount = 0`, `instanceCount = 0` and a zero dispatch dimension draw/dispatch nothing | — |
| Instancing | `vkCmdDraw`/`vkCmdDrawIndexed` honour `instanceCount`/`firstInstance`; per-instance `VkVertexInputBindingDivisorDescription{EXT,KHR}` (divisor 1..65535) fetches `floor((firstInstance + i) / divisor) * stride`; `gl_InstanceIndex` is exposed to the vertex stage; the RTL assembler iterates instances internally and stamps a global primitive id | divisor 0 on an INSTANCE-rate binding, vertex-rate binding with a non-zero divisor, divisor above 65535, a divisor state naming a missing binding, or a per-instance attribute overrunning its stride |

`VkPhysicalDeviceLimits::maxDrawIndirectCount` reports **65535** (the Vulkan
1.2 minimum; core indirect draw with `drawCount = 1` and multi-draw remain
covered) and `maxDrawIndexedIndexValue` reports `0xFFFFFFFF`.  The indirect paths are
exercised by `indirect_host`, `indirect_compute_host`, the negative rows and
the RefBackend-vs-RTL `indirect_rtl` row; see
[`06-verification.md`](06-verification.md).

## 7. Synchronization mapping
| Vulkan | Aurora |
|---|---|
| `VkFence` | CP `FENCE` + `FENCE_ACK` / IRQ |
| `VkSemaphore` (binary) | ordered `FENCE`/`WAIT` pair; one queue |
| Timeline semaphore | 64-bit CP fence sequence; RefBackend publishes on submission completion, SimBackend runs a real CP `FENCE` and requires `FENCE_ACK >= value` |
| `vkWaitSemaphores` | host wait on the 64-bit value, ALL/ANY, nanosecond timeout; a queue-side wait blocks the submitting thread with a 10 s device-lost cap |
| `vkCmdPipelineBarrier` | `MEMBAR.GPU` (+ `CCTL` for aliasing) |
| `VkQueryPool` timestamp | CP `TIMESTAMP` writes the 64-bit model clock; RefBackend uses host steady-clock nanoseconds. Queue family reports `timestampValidBits=64`, `timestampComputeAndGraphics=TRUE` |
| `VkQueryPool` occlusion | CP `QUERY_BEGIN` zeroes the result u64 and arms the active range, the final ROP job increments it with passed fragments/samples (64-bit, carry), and `QUERY_END` clears the range; RefBackend adds the identical exact host-ROP count. `occlusionQueryPrecise=TRUE`; exact supported subset in §5.5 |
| `vkDeviceWaitIdle` | wait for all outstanding sequences |

### 7.1 Timeline semaphores

`VK_KHR_timeline_semaphore` (Vulkan 1.2 core) is implemented on the single
compute/transfer queue. A `VkSemaphore` created with
`VkSemaphoreTypeCreateInfo.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE` starts
at `initialValue`; binary semaphores still require `initialValue = 0` and keep
their existing ordered `FENCE`/`WAIT` model. The timeline feature must be
enabled at `vkCreateDevice` (through `VkPhysicalDeviceTimelineSemaphoreFeatures`
or the Vulkan 1.2 aggregate); creating a timeline semaphore without it fails
with `VK_ERROR_FEATURE_NOT_PRESENT`. `vkGetPhysicalDeviceFeatures2` reports
`timelineSemaphore = VK_TRUE` and
`maxTimelineSemaphoreValueDifference = UINT64_MAX`; the device reports Vulkan
1.3, so the 1.2-core timeline semantics and version advertising agree.

Counter rules:

- `vkGetSemaphoreCounterValue` returns the current 64-bit value; it rejects a
  binary semaphore and a semaphore owned by another device.
- `vkSignalSemaphore` is a host signal and must advance the value; an equal or
  smaller value fails loudly and leaves the counter unchanged.
- `vkWaitSemaphores` supports ALL and `VK_SEMAPHORE_WAIT_ANY_BIT`, a nanosecond
  timeout (`0`, finite, or `UINT64_MAX`), and is woken by a host signal from
  another thread. An empty wait set, a binary semaphore and unknown flags are
  rejected.
- `vkQueueSubmit` accepts timeline waits/signals only through
  `VkTimelineSemaphoreSubmitInfo`; its wait/signal value counts must match the
  `VkSubmitInfo` counts and a timeline semaphore without the structure is
  rejected. `vkQueueSubmit2` carries values in `VkSemaphoreSubmitInfo`,
  rejects a non-zero value on a binary semaphore, and rejects
  `VK_PIPELINE_STAGE_2_HOST_BIT` on a timeline wait/signal.
- Every signal must be strictly greater than the current value and, within one
  `vkQueueSubmit`/`vkQueueSubmit2` call, greater than any value already
  queued for the same semaphore. Duplicate signal entries in one submission
  are rejected. Validation happens before any command buffer executes, so a
  rejected submission runs nothing and signals nothing; a command buffer that
  fails during execution also skips that submission's signals.
- A single wait or signal set may mix binary and timeline semaphores (legal in
  Vulkan); the binary entries carry no value. The timeline-only entry points
  (`vkSignalSemaphore`, `vkGetSemaphoreCounterValue`, `vkWaitSemaphores`)
  reject a binary semaphore loudly.

Queue submission is synchronous. The ICD executes the command buffers of each
`VkSubmitInfo` in order, then applies that submission's signals, so a later
submit in the same call can wait on a value produced by an earlier one. A
timeline wait for a value that no submission can reach blocks the submitting
thread for at most 10 s and then fails with `VK_ERROR_DEVICE_LOST` instead of
hanging. On `AURORA_VK_BACKEND=sim` each timeline signal is committed by a CP
`FENCE` command whose 64-bit sequence is the Vulkan value; the host counter is
published only after `CP_FENCE_ACK` reaches that value. The RefBackend has no
device-side fence engine and publishes at submission completion; the host
counter is still monotonic and shared by both paths.

Not implemented: sparse/external semaphores, device-group/swapchain semaphore
import, and a queue-side wait that remains pending asynchronously (the queue is
synchronous, so waits naturally complete before `vkQueueSubmit` returns).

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

2-D and 3-D shapes use the same entry points, e.g.
`vkCmdDispatch(cmd, 3, 2, 2)` with a `local_size_x = 4, local_size_y = 2`
pipeline (12 workgroups x 8 threads) or `local_size = 2x2x2`. All six
invocation builtins (WorkgroupId, NumWorkgroups, LocalInvocationId,
WorkgroupSize, GlobalInvocationId, LocalInvocationIndex) are available on the
RefBackend and the RTL SimBackend; `dispatch3d_host` and `dispatch3d_rtl`
compare the 1-D/2-D/3-D direct and indirect outputs word-exactly against the
CPU model.

## 8.99 Staged Vulkan version profiles

The ICD defaults to Vulkan 1.3 for the existing bounded test suite, while `AURORA_VK_FORCE_API_VERSION=1.0|1.1|1.2|1.3` provides a test/CTS profile that caps instance/device API version reporting, filters extension visibility for the selected milestone and rejects feature structures above the selected version. The tracked CTS default targets Vulkan 1.1 (`tests/cts/cases.txt` / `cases-vk11.txt`: 729 host + 21 fast sim) with the previous Vulkan 1.3 tracked selection archived as `tests/cts/cases-vk13.txt` (796 host + 21 sim); `tests/cts/run_cts.py --api-version 1.3` selects the archived profile. Local diagnostics also exercise targeted official Vulkan 1.1.6.3 probes (depth/stencil resolve, subgroup compute, multiview and the 1.1.6.3 subset of tracked leaves) without claiming full CTS conformance; see `docs/06` §62, §72-§75 and `docs/17-conformance.md`.

## 8.100 Vulkan 1.1 completion summary

The Vulkan 1.1 feature-completion wave implements, on the bounded
RefBackend + RTL SimBackend paths:

- **Core/API surface:** single-device-group commands and queries, maintenance
  1/2/3 helpers, distinct `VkPhysicalDeviceFeatures2`/`VkPhysicalDeviceVulkan11Features`
  support, protectedMemory model, query/occlusion/pipeline-statistics
  semantics, external OPAQUE_FD memory/fence/semaphore interop, and strict
  extension/dependency/proc-addr metadata (`extension_metadata.cpp`).
- **Formats/images:** the mandatory Vulkan 1.1 colour format matrix and
  uniform/storage texel formats, depth/stencil formats and aspect rules,
  mutable-format image lists/alias layouts, format clears/blits/resolves,
  bounded 2/3-plane YCbCr sampling including 10/12/16-bit core planar formats
  and companion plane formats, and KHR `create_renderpass2` aliases.
- **Descriptors:** immutable samplers, push descriptors (spec version 2),
  descriptor update templates, layout support queries, pool accounting and
  bounded descriptor-indexing rules (`descriptor_rules.cpp`).
- **Compiler/SPIR-V:** SPIR-V 1.3 validation and `OpCopyLogical`/DeviceIndex,
  variable-pointer compute graphs, 16-bit storage semantics, shader draw
  parameters, wave32 subgroup operations (with 8/16/64-bit extended types and
  `VK_KHR_shader_subgroup_rotate` unclustered/clustered rotate),
  `Exp2`/reciprocal/FDIV lowering, draw-time `OpSwitch` lowering and the
  bounded render-pass input-attachment/colour/shadow format fetch paths.
- **Graphics/render-pass:** arbitrary attachment ordering, unused/input/
  preserve timelines, per-subpass resolves, depth/stencil resolve modes,
  multiview broadcast over 2D-array layers and per-view input attachments,
  layered 4× RGBA32F MSAA optimal-tiling resolves, dynamic-rendering resolve
  parity, imageless framebuffer usage validation, and corrected
  `CmdClearAttachments` slot semantics.
- **Synchronization:** per-queue pending submissions, wait-before-signal,
  timeline/event progress, D16/3D/raw clears, graphics specialization
  constants and secondary transfer commands.

**Honest gaps:** only one physical device group; no geometry/tessellation
stages; no sparse bindings; no protected swapchain/WSI or physical
cryptographic isolation; protected memory is a model/SoC filter; YCbCr is a
bounded planar subset; host and RTL differ for some new-format/8× RGBA32F ROP
paths; descriptor indexing and variable pointers are bounded compute subsets;
full RTL graphics-draw CTS throughput and validation-layer-clean conformance
remain open. The detailed feature matrix, test commands and measured counts
are in `docs/06-verification.md` §72-§74.

## 8.101 Vulkan 1.2 core shader/metadata slice

The first Vulkan 1.2 core slice advertises `VK_KHR_driver_properties`
(Vulkan 1.2 properties are filled, while `conformanceVersion` stays `0.0.0.0`
because no full conformance claim is made), `VK_KHR_spirv_1_4` (SPIR-V 1.4
accepted on Vulkan 1.1 when the extension is enabled, with the full version
table 1.0/1.3/1.5/1.6 selected from the active API profile), and
`VK_KHR_shader_atomic_int64` (`shaderBufferInt64Atomics` /
`shaderSharedInt64Atomics` exposed in both the standalone and Vulkan 1.2
feature structures and gated at pipeline creation). The compiler reports
64-bit buffer/shared atomic use and Vulkan memory-model declarations as
pipeline metadata; the Vulkan memory model remains unadvertised and shaders
requesting it are rejected loudly. `VkPhysicalDeviceVulkan12Properties`
float-controls and integer-color sample-count fields are populated
consistently, and `maxDrawIndirectCount`/`maxVertexAttribDivisor` report the
Vulkan 1.2 minimum `65535` with host positive/negative coverage
(`spirv13_icd`, `spirv13_frontend`, extension-metadata, `llvm_compiler`,
`conformance_host`, `indirect_*`, `graphics_pipeline`, plus `atomic64` CTS
probes). Remaining 1.2 gaps include the full Vulkan memory model, larger
update-after-bind descriptor limits/remaining descriptor-indexing feature
bits, and several optional features (`bufferDeviceAddressCaptureReplay` and
the remaining descriptor-indexing/Vulkan memory-model 1.2 feature bits).
Non-multiview layered framebuffers (`maxFramebufferLayers =
256`) are supported for 2D/2D_ARRAY attachments with per-layer clears,
`vkCmdClearAttachments`, colour and depth/stencil resolve loops,
`baseArrayLayer`-offset attachments and default relative-layer-0 draws;
dynamic-rendering `layerCount` 1..256 is supported inline and with bounded
secondary command buffers, and shader-authored `Layer` output is supported
(both per §8.103); dynamic multiview secondaries remain loud rejections.


## 8.102 Vulkan 1.1 feature-completion swarm

A 20-worktree completion wave closed the remaining Vulkan 1.1 gaps across
the ICD, LLVM SPIR-V compiler, RefBackend, RTL SimBackend and RTL ROP/TMU:

- **API and objects:** promoted-extension entry-point aliases, allocation
  callback routing and balanced OOM cleanup, per-instance physical-device
  state, render-pass-destroyed pipeline/framebuffer lifetime safety, correct
  instance API-version negotiation, descriptor-array spillover and partial
  descriptor-set binding, and loud single-device-group VUID enforcement.
- **Images and formats:** cube-compatible colour/depth/input attachments,
  4x/8x sampled colour images with `sampler2DMS` sample-index fetch,
  mandatory-format/usage/query consistency, ASTC LDR feature reporting,
  compressed-source blit decode, maintenance 1/2/3 3D/2D-array/block-texel
  views and size-compatible copies, multi-mip/3D/layered clears and blits,
  and expanded YCbCr 8-bit planar formats, plane views and identity mappings.
- **Graphics pipeline and shader:** scalar/vec2/vec3 and `Component`-packed
  fragment outputs, interface blocks/matrices/location arrays, `gl_PointCoord`
  and interpolation builtins, 16-bit vertex inputs and fragment outputs,
  image-query/LOD/Log2 and broader SPIR-V conversion/composite/composite
  instruction lowering, graphics-stage variable pointers, corrected default
  FIRST_VERTEX provoking vertex, non-zero `vkCmdDispatchBase` base groups,
  render-pass depth/stencil input reads on RefBackend and RTL (bounded
  D16/D32/X8D24/D24S8/D32S8/S8 aspects, §105), layered clears/resolves in
  secondary command buffers and thread-safe device-memory bookkeeping.
- **Sampler/texture and synchronization:** independent min/mag filter,
  fractional min/max LOD, per-tap wrap/border, dynamic shader LOD bias,
  component swizzles, view subresource `REMAINING_*` ranges, mip-range clears,
  exact shared LOD approximation and RTL/emulator/model synchronization;
  query range, pending-fence reset, line-width clamping, no-attachment MSAA
  occlusion counts and external/protected-access semantics.
- **RTL/AISA/hardware:** widened ROP colour-format encoding to 6 bits within
  the unchanged 134-port ROP ABI, ROP v2 extended format paths (packed UNORM,
  R8/R8G8 blend/logic, integer, SFLOAT replace and 16-byte RGBA32F/UINT/SINT),
  8x RGBA32F ROP/resolve support, interleaved MSAA sample addressing in
  RefBackend/AISA emulator/RTL `TextureUnit`, and synchronized TMU descriptor
  fields for split filters, fractional LOD and bias. Final review alignment
also gated the Vulkan 1.3-promoted 2-plane 444 format to API 1.3+ profiles,
allowed colour MSAA transfer/input images without `COLOR_ATTACHMENT`,
aligned simulator relocation placement for 8x RGBA32F ROP attachments, and
kept the legacy `demo_coopmat` entry skipped when `vulkanMemoryModel` is
unavailable.

Measured verification, slice-level probes and the remaining honest gaps are
recorded in `docs/06-verification.md` §77. In particular this remains a
bounded Vulkan 1.1 completion claim backed by host/RTL tests and targeted CTS
probes, not a full conformance claim: geometry/tessellation, sparse bindings,
multi-device groups, protected swapchain/WSI, remaining YCbCr role coverage (the core 1.1 high-bit planar, optional 2-plane 444 and single-plane packed 4:2:2 subsets land in §101/§103/§124; disjoint/attachment-role forms remain),
descriptor-indexing/variable-pointer subsets, 23-GPR SSA pressure limits and
some RTL-format/role restrictions remain documented gaps.

## 8.103 Non-multiview layered framebuffers

`maxFramebufferLayers` is advertised as **256** for non-multiview 2D/2D_ARRAY
colour, depth/stencil and resolve attachments. Render-pass and inline dynamic
rendering (`layerCount` 1..256) clear, load, store and resolve every relative
layer from each view's `baseArrayLayer`; draws without a shader-authored
`Layer` output use the Vulkan default relative layer 0. Depth/stencil resolve
loops cover all layers (and reach every multiview view-mask layer with the
correct per-layer offsets). Framebuffers with `layers > 256`, dynamic
`layerCount` 0/over-limit/underlying-view-shortfall reject loudly; layered
dynamic rendering and layered render-pass secondary command buffers execute
with the primary instance's `layerCount` governing routing/discard, while
mismatched inherited framebuffer layer counts and secondary multiview
`viewMask != 0` reject loudly. `shaderOutputLayer`
and `VK_EXT_shader_viewport_index_layer` are advertised; vertex
`BuiltIn Layer` output selects the relative framebuffer layer per primitive
(out-of-range discarded), fragment `BuiltIn Layer` reads the primitive's
selected layer, and geometry/tessellation Layer output remains rejected
loudly. See `docs/06-verification.md` §82/§97.

## 8.104 Truthful advertisement cleanup and non-semantic info

`VK_KHR_cooperative_matrix` is no longer advertised or accepted by the ICD
(extension/feature/property/proc-address queries hide it and device creation
rejects the extension or feature bits); the legacy compiler lowering remains
unmaintained history only. `storageImageSampleCounts` advertises 1× only.
`DenormPreserve`, `RoundingModeRTE` and `SignedZeroInfNanPreserve` execution
modes for 16/32-bit floats are accepted with their required capabilities as
default IEEE/RNE declarations, while `DenormFlushToZero`/`RoundingModeRTZ`
reject loudly. `VK_KHR_shader_non_semantic_info` is advertised: `NonSemantic.*`
and `OpenCL.DebugInfo.100` extended-instruction imports/calls are ignored at
global and function scope, semantic use of a dropped result rejects, and dead
opaque image/sampler loads are pruned before descriptor analysis. See
`docs/06-verification.md` §84.

## 9. Conformance roadmap
0. ICD enumerates; `vkCreateDevice` succeeds; validation layers clean.
1. Compute without descriptors; `vkCmdDispatch`; readback matches the emulator.
2. Descriptors, storage/uniform buffers, push constants, timestamps
   (`vkCmdWriteTimestamp` + timestamp query pools mapped to CP `TIMESTAMP` on
   the RTL path; **done**, host and RTL).
3. Headless triangle: VS + raster + FS + ROP — **done** for the reference
   backend (`demo_triangle`, vertex-colour corners, PNG output); depth-tested
   3D cube — **done** (`demo_cube`: D32 depth attachment, `LESS` depth test,
   512×512 PNG/PPM, CPU reference rasterizer with zero pixel mismatches).
   Textured cube — **done on the host RefBackend** (`demo_textured_cube`:
   64×64 procedural checker, combined image sampler, linear filtering,
   class-5 `TEX`, 106414/106414 covered pixels matching the CPU reference).
   **G6:** the same Vulkan triangle and cube render on the RTL pipeline at
   64×64 (`demo_triangle_rtl`, `demo_cube_rtl`) with zero pixel mismatches
   against the reference backend; the non-ICD stage-level scripts remain
   (`tests/graphics/run_triangle.py`, `run_cube.py`). Host and RTL
   fixed-pattern 4×/8× MSAA with per-attachment resolves is implemented
   (`msaa_pipeline`, `mrt_msaa_host`, `msaa_pipeline_rtl`, `mrt_msaa_rtl`,
   `demo_msaa`); MSAA per-sample stencil and fast clear are covered by
   `msaa_stencil_host`/`msaa_stencil_rtl`; RTL texturing is implemented too
   (see §5.1).
4. Synchronization, timeline semaphores, queries, negative paths. Timeline
   semaphores (host signal/wait, submit wait/signal values, monotonicity,
   timeout, CP-fence mapping on RTL) and synchronization2 are implemented;
   timestamp and bounded occlusion query pools plus dynamic rendering and
   `VK_EXT_conditional_rendering` (32-bit predicate, inverted bit, conditional
   draw/dispatch, occlusion-query-result gating) are implemented on host and
   RTL. Pipeline-statistics queries, secondary conditional rendering/inheritance,
   `vkCmdWriteTimestamp2`, `vkCmdPipelineBarrier2`, `vkCmdSetEvent2`/
   `vkCmdWaitEvents2`/`vkCmdResetEvent2` and render-pass/dynamic-rendering
   secondary command buffers are implemented; 64-bit/compare-op conditional
   forms remain open.
5. Targeted CTS subsets (`dEQP-VK.api.*`, `dEQP-VK.compute.*`, limited
   `dEQP-VK.draw.*`). **No CTS pass is claimed or scheduled as a v1
   deliverable**; results will be published per subset.

See [`docs/04-driver-api.md`](04-driver-api.md) and
[`docs/07-roadmap.md`](07-roadmap.md).

## 10. Legacy, out of product scope

The tree still contains the bring-up accelerator path. It is retained as
unmaintained regression history and is **not** part of the Vulkan product
subset, roadmap or claims:

- `VK_KHR_cooperative_matrix` is **not advertised** or accepted by the ICD:
  extension enumeration, feature/property queries and entry-point lookup hide
  it, and device creation rejects the extension or feature request. The
  legacy compiler lowering for 16×16×16 Subgroup tiles (two `MMA.M16N8K16`
  ops per tile) remains unmaintained regression history only; there is no RTL
  `SimBackend` product path.
- The INT8/FP16 GEMV and cooperative-matrix GEMM demos (`demo_llm`,
  `demo_coopmat`) and the `llm_extensions`/`coopmat_lowering` CTests exist only
  as legacy regression assets.
- FP8/TF32/INT4 tensor formats, `ldmatrix`, asynchronous copies and multi-warp
  MMA are not developed.
