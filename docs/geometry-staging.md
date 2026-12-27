# Compute-based geometry staging (G6.7)

Status: **implemented and verified on the host RefBackend and the RTL
SimBackend (`AURORA_VK_BACKEND=sim`).**  This is the first G6.7 increment: the
GPU expands geometry in a compute shader into device vertex/index buffers and a
normal indexed draw consumes that output.

**There is no hardware geometry shader or tessellation unit in Aurora.**  The
Vulkan core features `geometryShader` and `tessellationShader` remain `false`
and are never advertised on either backend.  Creating a graphics pipeline with
a geometry or tessellation stage, or a `VkTessellationStateCreateInfo`, fails
loudly with `VK_ERROR_FEATURE_NOT_PRESENT` (plain adjacency topologies are
valid without a geometry/tessellation stage and are supported since G6.1f); there is
no host-side fallback that silently emulates those stages.  The G6.7 plan
(`docs/13-real-gpu-roadmap.md`, G6.7) says "a documented compute-based staging
step first; a hardware tessellator only if measured necessary", and "the
Vulkan feature is advertised only if the stage exists".  This document is that
staging contract and the evidence for keeping the hardware stage out for now.

## 1. Contract

An application that needs geometry amplification, tessellation-like
subdivision, or primitive extrusion does it explicitly on the GPU:

1. **Control input on the device.**  The application provides a small input
   buffer (structured buffer / storage buffer) holding the control points or
   control triangles.  The ICD does not interpret this data; the layout is the
   application's compute-shader ABI.
2. **Compute dispatch on the GPU.**  A compute pipeline (`vkCmdDispatch`, or
   `vkCmdDispatchIndirect` within the existing bounds) reads the control data
   and writes complete output vertices and indices into device buffers.  On
   `AURORA_VK_BACKEND=sim` the compute shader executes on the RTL `SIMTCore`
   through the ICD's SimBackend; the host does not transform, expand, or
   synthesize any primitive.
3. **Barrier.**  The application records a pipeline barrier between the
   compute dispatch and the draw: compute-shader writes to
   `VERTEX_ATTRIBUTE_READ` / `INDEX_READ` at the vertex-input stage (a global
   or per-buffer `VkBufferMemoryBarrier` as shown below).  This is required by
   the Vulkan memory model and by this driver's contract.
4. **Normal draw over the staged buffers.**  The application binds the compute
   output buffers with `vkCmdBindVertexBuffers` and `vkCmdBindIndexBuffer` and
   calls `vkCmdDraw`/`vkCmdDrawIndexed` (or the indirect forms).  The pipeline
   is an ordinary vertex + fragment graphics pipeline; the staged vertex
   buffer and index buffer are consumed exactly like application-written ones.
5. **Readback / presentation.**  The draw writes colour/depth attachments
   normally; `vkCmdCopyImageToBuffer`, resolve, sampled-image reads or mapped
   memory observe the result.

The test/demo implementation is:

| Piece | File | Role |
|---|---|---|
| Compute expansion kernel | `sw/vulkan/tests/shaders/geometry_stage.comp` | One 16-thread workgroup reads four control points (8 floats = 32 B, a bilinear control quad) and writes 16 cells x 4 vertices = 64 vertices (32 B records: xy clip-space position, rgb colour, pad) and 96 UINT32 indices (6 per cell, 32 triangles total).  Each invocation owns one cell; no atomics or shared memory are used, so the output is deterministic. |
| Consumer vertex/fragment shaders | `geometry_stage.vert`, `geometry_stage.frag` | Pass the staged position/colour through; the fragment colour is a flat varying (all four vertices of a cell carry the same colour). |
| End-to-end test | `sw/vulkan/tests/test_geometry_staging.cpp` | Checks the feature gate, expands a 4-point control quad on the GPU, records dispatch -> buffer barrier -> indexed draw, verifies every staged vertex/index word against the CPU expansion, checks the 32x32 image and requires staged-vs-direct byte equality, then measures the equivalent direct draw. |
| Host CTest row | `geometry_staging_host` | Runs the test on the RefBackend. |
| RTL CTest row | `geometry_staging_rtl` (`run_geometry_staging_rtl.py`) | Runs the test on RefBackend and RTL, requires the RTL log to show the compute kernel and both draws on SimBackend, compares the 6,528-byte image+vertex+index dump byte-for-byte, and records cycles/bytes.  Exits 77 (CTest SKIP) when `AURORA_SIM`/the default `build/obj_dir/aurora_sim` is absent. |

The exact command sequence recorded by the test (after the compute and graphics
pipelines are created) is:

```c
vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, compute);
vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, compute_layout,
                        0, 1, &set, 0, NULL);
vkCmdDispatch(cb, 1, 1, 1);

VkBufferMemoryBarrier bars[2] = {
    { .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
      .dstAccessMask = VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT,
      .buffer = staged_vertex_buffer, .size = 2048, ... },
    { .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
      .dstAccessMask = VK_ACCESS_INDEX_READ_BIT,
      .buffer = staged_index_buffer, .size = 384, ... },
};
vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                     VK_PIPELINE_STAGE_VERTEX_INPUT_BIT, 0,
                     0, NULL, 2, bars, 0, NULL);

vkCmdBeginRenderPass(cb, &rp_begin, VK_SUBPASS_CONTENTS_INLINE);
vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, graphics);
vkCmdBindVertexBuffers(cb, 0, 1, &staged_vertex_buffer, &zero);
vkCmdBindIndexBuffer(cb, staged_index_buffer, 0, VK_INDEX_TYPE_UINT32);
vkCmdDrawIndexed(cb, 96, 1, 0, 0, 0);
vkCmdEndRenderPass(cb);
```

## 2. Memory and layout requirements

- **One UMA heap.**  The device exposes one 256 MiB `DEVICE_LOCAL |
  HOST_VISIBLE | HOST_COHERENT` memory type (`docs/03-memory-model.md`,
  `docs/vulkan-rtl-backend.md` §2).  On the RTL backend the ICD relocates live
  allocations into the simulator image at each backend call and copies every
  allocation back after the simulator run, so device memory written by the
  dispatch is visible to the next draw.
- **Buffer usage flags.**  Output buffers bound both to compute and to the
  draw must carry both usages, for example:
  - vertex output: `VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
    VK_BUFFER_USAGE_VERTEX_BUFFER_BIT`;
  - index output: `VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
    VK_BUFFER_USAGE_INDEX_BUFFER_BIT`.
  Control input needs `STORAGE_BUFFER_BIT` (an optional readback dump needs
  `TRANSFER_DST_BIT` on a separate readback buffer).  Buffer memory bindings
  are 16-byte aligned; sizes are in bytes.
- **Compute write ABI.**  Storage buffers use the standard constant-bank
  descriptor table; the shader sees the relocated image address via the
  compiler's narrow 32-bit address mode.  The compute kernel must write only
  aligned 32-bit words into the buffer regions declared in its descriptor set.
  The test's layout is:
  - control: 8 float32 = 32 B (`p00.xy, p10.xy, p01.xy, p11.xy`);
  - vertices: 64 records x 32 B = 2,048 B, record offsets `pos.xy` at +0,
    `rgb` at +8, 12 B trailing padding to the 32 B stride;
  - indices: 96 x `uint32_t` = 384 B, UINT32 index buffer (`VK_INDEX_TYPE_UINT32`; UINT16
    is also supported if the kernel packs 16-bit indices into the buffer).
- **Draw vertex-input ABI.**  Vertex bindings are per-vertex float attributes:
  `VK_FORMAT_R32G32_SFLOAT` at offset 0 and `VK_FORMAT_R32G32B32_SFLOAT` at
  offset 8, stride 32, locations 0 and 1.  Any supported vertex format/stride
  in `docs/05-vulkan.md` works; the compute shader must match it exactly.
  Indexed draws validate the bound index type/offset/range and reject UINT8 or
  out-of-range indices loudly.
- **No hidden host staging.**  On RTL the draw's existing input-assembler
  fetch reads the staged device buffer into the vertex-shader staging area; it
  does not transform vertices or generate indices on the host.  The RTL vertex
  shader, primitive assembler, rasterizer, fragment shader and ROP all execute
  in `aurora_sim`.  The host only performs the same attribute fetch and
  staging glue used by every direct draw.
- **Output ownership.**  A kernel using one invocation per output record
  (the shipped pattern) needs no atomics and no shared-memory compaction.
  If an application instead appends an unknown number of primitives, it must
  implement its own device-side counter/atomics (supported storage-buffer
  atomics) and keep the resulting vertex/index counts within the buffer and
  draw limits; this increment does not add a hardware primitive counter or
  stream output.

## 3. UMA coherence and barrier rules

- **Barrier is mandatory.**  Record a pipeline barrier (or `synchronization2`
  barrier) after the dispatch and before the draw, with source stage
  `VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT` and destination stage
  `VK_PIPELINE_STAGE_VERTEX_INPUT_BIT` (or `..._VERTEX_SHADER_BIT` for
  vertex-stage storage-buffer reads), source access `SHADER_WRITE`, destination
  access `VERTEX_ATTRIBUTE_READ` and/or `INDEX_READ`.  A global
  `VkMemoryBarrier` or per-buffer `VkBufferMemoryBarrier` is accepted; the
  buffers must be live and the range must fit inside the buffer.
- **What the current backends execute.**  Both backends are synchronous at
  `vkQueueSubmit`: command buffers execute in recorded order.  The ICD records
  the barrier command and executes a host `std::atomic_thread_fence(seq_cst)`
  at the barrier point; the submit-time fence orders all device work.  On the
  RTL SimBackend, the dispatch's simulator run writes the full device image
  back into the ICD's UMA allocation, and the next draw's simulator launches
  reload a fresh snapshot of that allocation, so a compute-produced vertex or
  index is visible to the vertex/primitive-assembly stages across the barrier
  without any host flush/invalidate (the memory type is `HOST_COHERENT` and
  `vkFlushMappedMemoryRanges`/`vkInvalidateMappedMemoryRanges` are validated
  no-ops).  A host-visible write followed by submit is likewise visible.
- **Ordering boundary.**  The ordering point on RTL is the completion of the
  dispatch simulator invocation plus the recorded barrier before the draw's
  simulator invocations begin.  There is no overlapping in-flight RTL compute
  and draw queue in this model; the real RTL `MEMBAR.GPU`/`FENCE` machinery
  (`docs/03-memory-model.md` §3.4) exists for future concurrent in-flight
  execution, and the ICD's CP timeline `FENCE` uses a real RTL `F` command for
  semaphore signals.  Applications must still issue the Vulkan barrier: the
  contract preserves the same rules if/when dispatch and draw overlap, and
  omitting it is undefined behaviour even though the current synchronous
  simulator happens to execute commands sequentially.
- **Cross-submit ordering.**  A `vkQueueSubmit` fence or a timeline semaphore
  signal/wait orders the dispatch submit before a later submit's draw; on RTL
  the timeline signal runs the real CP FENCE command.  `vkDeviceWaitIdle` waits
  for all outstanding sequences.
- **Do not** read the staged buffer on the host between dispatch and draw and
  write it back as a workaround; that would break the "no host staging"
  contract and fails the RTL differential (the compute kernel must be the
  writer on the device).

## 4. Limits and loud failures

The compute-staging path inherits the documented compute and graphics limits;
none are silently clamped:

- the dispatch-shape contract is bounded 2-D/3-D (see `docs/05-vulkan.md`);
  the geometry-staging kernel itself uses a 1-D shape (grid Y/Z = 1,
  block Y/Z = 1, block X
  <= 128 threads, grid X <= 65,535, shared memory <= 32 KiB (the shipped
  kernel is 1 workgroup x 16 threads, 1 workgroup, no shared memory);
- RTL code <= 512 KiB, no 128-bit vector memory and no TEX/MMA/SYS; the
  compiler's narrow-address mode is selected automatically for SimBackend;
- staged vertex/index buffers must fit in the 256 MiB UMA heap and inside the
  relocated simulator image (2 MiB reserved for code/constant bank);
- draws are bounded by the existing limits: 1..4 colour attachments, RTL
  framebuffer <= 128x128 (the test uses 32x32), <= 64 instances, 1,048,576
  instanced vertex records, `maxDrawIndirectCount` = 65535, and index values
  within the bound index buffer/vertex range;
- geometry/tessellation features: `geometryShader` and `tessellationShader`
  are `VK_FALSE` in `vkGetPhysicalDeviceFeatures`/`Features2`; a graphics
  pipeline with `VK_SHADER_STAGE_GEOMETRY_BIT`,
  `VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT` or
  `VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT` returns
  `VK_ERROR_FEATURE_NOT_PRESENT`; a non-null `pipeline.pTessellationState` on
  a VS/FS-only pipeline is ignored per Vulkan (it is only meaningful when a
  tessellation stage exists) and creates the pipeline normally.
  Adjacency topologies (`TRIANGLE_LIST_WITH_ADJACENCY`, etc.) are valid
  without a geometry stage since G6.1f: the main primitive rasterizes and the
  adjacency window is fetched/validated.  No geometry/tessellation extension
  or feature is exposed.  The test asserts these rejections on both backends
  and that a plain adjacency VS/FS pipeline is accepted.

## 5. Evidence and measured cost

Exact commands (repository root; requires the Vulkan dependencies and, for the
RTL row, `build/obj_dir/aurora_sim`):

```sh
cmake -S sw/vulkan -B build/vulkan -DCMAKE_BUILD_TYPE=Release
cmake --build build/vulkan -j
# host row
ctest --test-dir build/vulkan -R '^geometry_staging_host$' --output-on-failure
# RTL row (skips with exit 77 when no AURORA_SIM/default simulator exists)
AURORA_SIM=$PWD/build/obj_dir/aurora_sim \
  ctest --test-dir build/vulkan -R '^geometry_staging_rtl$' --output-on-failure
```

The host row checks the 32x32 image (580 covered pixels, all 8 cell colours,
staged == direct image 0 diffs), every staged vertex/index word against the CPU
bilinear expansion, the geometry/tessellation rejection matrix, and that plain adjacency is accepted without a stage.
The RTL row runs the same executable with `AURORA_VK_BACKEND=sim`, compares
the 6,528-byte dump (4,096 image + 2,048 vertex + 384 index bytes) between
RefBackend and RTL (**0 byte differences**), and asserts the RTL log contains
the compute kernel `aurora-sim: kernel 'main': 1 workgroup(s) x 16 thread(s)`
and both RTL draws (`aurora-gfx-rtl: draw`, raster/shade/ROP).

Measured on the Verilator RTL model for the 32x32 / 32-triangle / 64-vertex /
96-index case (staged path and the equivalent direct draw with host-filled
buffers; the clear is present in both paths and is excluded from the "draw"
number below; the direct path's clear and draw cycles are identical):

| Item | Cycles | Bytes |
|---|---:|---:|
| Compute dispatch (`geometry_stage`, 1 wg x 16 threads) | 11,241 | 32 B control read + 2,048 B vertex write + 384 B index write = 2,464 B logical writes; simulator kernel image extent 2,110,272 B |
| Barrier (`COMPUTE_SHADER` -> `VERTEX_INPUT`, buffer barriers) | 0 RTL cycles | 0 device bytes; host `seq_cst` fence / recorded barrier (no extra simulator launch) |
| Staged draw (`vkCmdDrawIndexed`) | 53,990 = VS 5,097 + raster 11,159 + FS 20,457 + ROP 17,277 | 2,432 B (read staged vertex/index into vertex-input/assembler); simulator image extent 2,114,368 B |
| **Dispatch + barrier + staged draw** | **65,231** | 4,896 B logical device traffic (2,464 staged + 2,432 draw read) |
| Equivalent direct draw (no dispatch/barrier) | 53,990 = VS 5,097 + raster 11,159 + FS 20,457 + ROP 17,277 | 2,432 B read; simulator image extent 2,114,368 B |
| **Staging overhead** | **+11,241 cycles (17.23% of staged total)** | +2,464 B staged writes |

Per-launch simulator overhead is the model's full-image write/readback:
`aurora_sim --save` writes the 256 MiB device image on every launch, and the
staged path uses 11 simulator launches (1 compute dispatch + per draw: 1
render-pass clear ROP, 1 vertex shader, 1 rasterizer, 1 fragment shader, 1
ROP), while the direct path uses 10 (no compute dispatch).  The report is
`build/vulkan/geometry_staging_rtl/geometry_staging_metrics.json`; the CTest
row prints the same numbers.  These are bring-up-model cycles, not a
production GPU performance claim: the compute dispatch itself is one 16-thread
workgroup, so the staging cost is dominated by the workgroup startup and the
simulator round trip in this microbenchmark.

## 6. Proposed bounded path to a real hardware geometry/tessellation unit

This is a proposal only; no hardware GS/TS RTL exists and no feature may be
advertised until the stage actually executes on RTL and the loud-rejection
matrix is replaced by positive tests.

**Ordering / prerequisites.**  Adjacency topologies and full instancing are
prerequisites: a geometry shader consumes `lines_adjacency` (4 vertices),
`triangles_adjacency` (6 vertices) and per-instance invocations, with
`gl_PrimitiveIDIn`/`gl_InvocationID` and stream output metadata; the current
primitive assembler already owns indexed fetch, strips/fans, restart,
instancing (divisor + `gl_InstanceIndex`), point/line/triangle lists and
G6.1f adjacency assembly (full 4/6-vertex window fetch/validation, segment
restart, main-primitive rasterization).  The GS/TS consumer itself is still
absent, so adjacency vertices are validated but not expanded.  Tessellation
also needs per-patch invocation IDs and indexed/instanced control-point fetch
plus the existing per-vertex attribute staging.  Therefore: (1) reuse G6.1f
adjacency windows and G6.10 instancing metadata/primitive IDs; (2) add GS
emit/endprimitive streams and TS patch/domain stages; (3) only then advertise
the features.

**Evidence that would justify hardware (gate).**

1. **Primitive amplification benchmark.**  Define a workload generator that
   takes M input control primitives/points and emits N output primitives
   (e.g. 1 triangle -> 4/16/64/256 subtriangles, 4-point quad -> extruded
   quads) and run it both through the compute-staging path and through an
   equivalent direct draw with pre-expanded buffers.  Measure N/M (amplification
   factor), dispatched workgroups, vertex/index bytes, and output pixels for
   representative frames (32x32 up to 128x128).  Hardware is only justified if
   a real application requires amplification the compute path cannot express
   cheaply (e.g. GS emit/endprimitive stream-cut semantics with bounded output
   FIFO and per-primitive ordering, or indexed triangle tessellation with
   adjacent-edge sharing).
2. **Staging overhead measurement.**  Record dispatch + barrier + draw cycles
   and device bytes as in §5, plus logical bytes and simulator-launch count;
   compare with the direct draw over a matrix of primitive counts and
   amplification factors.  The current 32-triangle case measures +11,241
   cycles (17.23% of staged total) on RTL.  A proposed threshold for revisiting
   hardware: on a representative scene the compute staging path remains above
   ~20% of total frame cycles (or adds a full CP dispatch/barrier round-trip
   whose latency exceeds the HUD/frame budget) after kernel occupancy and buffer
   layout tuning, or the workload needs GS/TS semantics that cannot be
   implemented with storage buffers/atomics at acceptable cost.  Until then
   compute staging is the supported path and `geometryShader`/
   `tessellationShader` stay false.
3. **Area/latency estimate.**  Before committing RTL, write a bounded
   microarchitecture estimate and synthesis-check it with the existing
   Yosys/Chisel flow (order-of-magnitude placeholder, not a measured result):
   - GS input assembly/FIFO + output FIFO + `emit`/`endprimitive` sequencer:
     roughly 2-4 k LUTs / 1.5-3 k FFs per CU plus ~4-8 KiB SRAM for input/output
     vertex records (at the existing 32-byte VS record / 64-byte fragment
     convention), 1-2 extra cycles per emitted vertex and a bounded max output
     vertex count per input primitive;
   - TCS/TES patch buffer (e.g. up to 32 control points x 32-64 B = 1-2 KiB per
     in-flight patch, plus user varyings) and a fixed-point triangle/quad/
     isoline domain tessellator with edge/inside level registers, winding and
     top-left-consistent sub-triangle generation: roughly 3-6 k LUTs / 2-4 k
     FFs per CU plus a small patch SRAM, with a measured latency budget per
     patch (target single-digit cycles per output triangle after setup);
   - new datapath stages and storage must be added to the `CU`/`DrawEngine`
     blocks, BlockIO and the A20 RTL graphics job ABI, and validated against the
     existing A20 rasterizer/ROP and the RTL primitives/instancing tests.
   If the estimated area/latency is disproportionate to the measured staging
   overhead, defer hardware and keep improving the compute path; if a workload
   justifies it, implement in bounded increments behind the same feature gate
   and only then set `geometryShader`/`tessellationShader` true on RTL (and
   never on a host-only path).

**Required new units (when justified).**

- **GS input FIFO/assembler**: adjacency-aware primitive fetch (4/6 vertex
  records), per-primitive metadata (`gl_PrimitiveIDIn`, instance ID,
  provoking vertex, topology), input counter and primitive header; connects to
  the existing `PrimitiveAssembler`.
- **GS execution/output FIFO**: shader invocation per input primitive with
  `gl_InvocationID`, new `emit`/`endprimitive` instruction/control support in
  the AISA compiler/ISA or a bounded graphics microcode path, output vertex
  FIFO with stream-cut on capacity, max-vertex-per-primitive enforcement and
  direct handoff to the primitive assembler/rasterizer (or a storage stream
  pass-through); must preserve provoking-vertex and winding conventions.
- **TCS/TES patch buffers**: per-patch output/input control point and varying
  storage with indexed/instanced fetch, patch size/tessellation-level
  registers, per-patch barrier/phase sequencing, and a `TES` invocation
  consuming a patch and a domain coordinate with `gl_TessCoord`/patch IDs.
- **Domain/tessellator rasterization**: fixed-point subdivision coordinate
  generator for triangles/quads/isolines from outer/inner levels, producing
  sub-primitives in the existing vertex record format with deterministic
  top-left ownership and culling; plus patch-count/draw-indirect integration
  if indirect patch counts are later required.
- **Verification**: adjacency and instancing prerequisites must have byte-exact
  RTL differentials first; then directed GS/TS unit benches, RefBackend-vs-RTL
  pixel differentials, loud-failure gates while incomplete, and RTL
  performance counters for primitive amplification, FIFO stalls and patch
  latency.

None of these units is implemented in this increment; the supported G6.7
answer is the compute-staging contract in §§1-5.


## 7. Batch 14 X3 explicit geometry/tessellation decision (deferred)

**Decision (batch 14, X3): defer bounded hardware geometry and tessellation
stages; keep the verified compute-based staging path and the loud
`geometryShader`/`tessellationShader` = `VK_FALSE` contract.**  No hardware
GS/TS RTL, ISA opcode, MMIO window, block-ABI port or Vulkan feature claim is
added by this slice.  This is an explicit decision record, not a silent
"implemented" claim.

Measured evidence on the default 1-CU/two-warp Verilator model
(`geometry_staging_host` and `geometry_staging_rtl`; the RTL row dumps
`build/vulkan/geometry_staging_rtl/geometry_staging_metrics.json`).  These
values are from the fresh Batch 14 default build (RTL row PASS in 836.17 s,
0 byte differences), and supersede the earlier pre-revision snapshot in §5
(same compute dispatch; draw cycles moved with the current RTL revision):

| Path | Cycles | Device bytes (logical) |
|---|---:|---:|
| Compute dispatch (`geometry_stage`, 1x16 threads) | 11,241 | 2,464 B (32 B read + 2,432 B vertex/index write) |
| Barrier (`COMPUTE_SHADER` -> `VERTEX_INPUT`) | 0 RTL cycles | 0 (recorded host barrier; no simulator launch) |
| Staged indexed draw (32x32, 32 triangles) | 53,990 (VS 5,097 + raster 11,159 + FS 20,457 + ROP 17,277) | 2,432 B read |
| **Staged total** | **65,231** | **4,896 B** |
| Equivalent direct draw | 53,990 | 2,432 B |
| **Staging overhead** | **+11,241 cycles (+17.23%)** | **+2,464 B** |

Cost analysis of a hardware GS/TS alternative (bounded estimate, not an
implementation): a useful geometry/tessellation stage needs at least
(a) adjacency-aware input fetch and primitive topology expansion into
points/lines/triangles with per-primitive provoking metadata, (b) an
output-vertex FIFO and stream-out path with buffer-range validation, (c)
tessellation-level / outer-inner edge evaluation and primitive generation
deterministic fixed-point rules, (d) interpolation/varying patch metadata
through the primitive assembler, (e) new ISA/ABI staging fields and a new
loud-rejection matrix for every unsupported topology/state combination, and
(f) RTL differentials plus cycle-cost evidence.  The existing compute staging
cost is dominated by one 16-thread workgroup launch and is already within
~17% of the equivalent draw in this smallest microbenchmark; no engine or
application workload in the tracked suite demonstrates a benefit that
justifies that fixed-function surface and its verification burden.  The
compute path also has no hidden host staging (the RTL log proves the compute
kernel and both draws execute on `aurora_sim`).

Revisit triggers (explicit): a real graphics workload whose compute-staged
geometry cost is measured above the direct-draw budget; a requirement from a
tracked conformance/engine target that cannot be expressed by compute
staging; or availability of a bounded fixed-point tessellation specification
that fits the documented RTL/ABI and test budget.  Until then, the decision is
deferred and `geometry_staging_host`/`geometry_staging_rtl` continue to assert
that geometry/tessellation stages are rejected loudly, while plain adjacency
topologies remain accepted without a stage and non-null
`pTessellationState` without tessellation stages is ignored per Vulkan.

## 8. Batch-15 residual closure (decision unchanged)

Re-baselined on merged post-batch-14 master (`bb11b05`).  No hardware geometry
or tessellation stage is added and no feature is advertised:
`geometryShader`/`tessellationShader` stay `VK_FALSE`.  The residual closure
re-verifies the loud boundary for dynamic primitive topology: a pipeline
declaring `VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY` rejects
`VK_PRIMITIVE_TOPOLOGY_PATCH_LIST` at setter/effective-state validation and
draws no fragments (`test_dynamic_state`, host RefBackend plus RTL SimBackend differential),
while the ten list/strip/fan/point/line/adjacency
topologies remain supported and restart stays strip-only.  `geometry_staging_host`
is re-run PASS on the merged tree (0.17 s) and the Batch-14 X3 fresh
default-RTL measurement (11,241-cycle dispatch, 65,231-cycle staged total
versus 53,990 direct, 0 byte differences) remains the recorded measurement;
the RTL `geometry_staging_rtl` row was not rerun in this bounded residual
slice because no RTL source changed.  The compute-staging path and loud
rejection matrix are unchanged; no hardware GS/TS ISA/ABI/MMIO/module is
claimed.
