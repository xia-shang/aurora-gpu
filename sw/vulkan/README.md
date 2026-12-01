# `sw/vulkan` — Aurora Vulkan 1.3 compute + graphics subset ICD

A from-scratch, loader-visible Vulkan ICD for Aurora that lowers a defined
SPIR-V compute and graphics subset to AISA v1 and executes it on the host
reference backend.  The graphics path adds a software rasterizer for the
fixed-function stages.

```
Vulkan app
   │  Vulkan 1.3 API (system loader, libvulkan.so.1)
   ▼
libvulkan_aurora.so        ← this directory: ICD interface + object model
   │  SPIR-V → AISA (src/compiler/spirv2aisa.cpp)
   │  AISA → workgroups/lanes (src/backend/ref_backend.cpp)
   │  triangles → fragments (src/backend/rasterizer.cpp, graphics only)
   │  AISA → RTL (src/backend/sim_backend.cpp, compute only, opt-in)
   ▼
AISA RefBackend            ← host interpreter for the emitted subset (default)
AISA SimBackend            ← Verilator `aurora_sim`, via AURORA_VK_BACKEND=sim
```

**Status: a real, working compute subset plus a headless graphics subset —
not a conformant Vulkan driver.**  The demos and tests run through
`/usr/bin`'s Vulkan loader with
`VK_ICD_FILENAMES`.  Everything outside the documented subset fails loudly
(`VK_ERROR_FEATURE_NOT_PRESENT` / `VK_ERROR_INITIALIZATION_FAILED` + a log
line); nothing is silently ignored.  There is no Vulkan conformance claim.

## What works (verified by `ctest`)

| Layer | Verified behaviour |
|---|---|
| Loader/ICD interface | ICD interface version 5 (`vk_icdGetInstanceProcAddr`, `vk_icdGetPhysicalDeviceProcAddr`, `vk_icdNegotiateLoaderICDInterfaceVersion`); instance/device enumeration through `libvulkan.so.1` |
| Device | 1 physical device ("Aurora GPU (AISA RefBackend)"), Vulkan 1.3, one compute+transfer queue, one 256 MiB host-visible/coherent memory type |
| Buffers/memory | create/bind/destroy, `vkAllocateMemory`/map/unmap/flush/invalidate, device addresses are the backend's host addresses |
| Descriptors | storage/uniform buffer bindings (one descriptor each), pipeline layouts, pools/sets, `vkUpdateDescriptorSets`, `vkCmdBindDescriptorSets` |
| Pipelines | `vkCreateComputePipelines` compiles SPIR-V at pipeline creation; push constants (≤256 B); one entry point per module |
| Commands | `vkCmdDispatch`, `vkCmdCopyBuffer`, `vkCmdFillBuffer`, `vkCmdUpdateBuffer`, `vkCmdPipelineBarrier`, `vkCmdPushConstants` |
| Synchronisation | fences signal synchronously on submit; binaries/timeline semaphores host-side; events |
| Backend | AISA ALU/FP/MEM/CTRL/MISC interpreter, warp-synchronous scheduling, shared memory, workgroup barriers, bounds-checked device memory |
| Images | 2D linear `VK_FORMAT_R8G8B8A8_UNORM`, color-attachment/transfer-src/transfer-dst usage, memory binding, views, `vkCmdClearColorImage`, validated no-op layout transitions |
| Render passes | one color attachment (clear/load, store/dont-care, single subpass), framebuffers, begin/end, clear at pass start |
| Graphics pipelines | vertex + fragment SPIR-V → AISA, vertex input (float 1–4 components, per-vertex bindings), viewport/scissor, triangle list, cull front/back/none, replace-blend color write mask |
| Graphics draw | `vkCmdBindVertexBuffers`, `vkCmdDraw`, software rasterizer (near-plane clip, perspective divide, edge functions, perspective-correct varying interpolation) |
| Readback | `vkCmdCopyImageToBuffer`, `vkCmdCopyBufferToImage`, or mapped image memory (all memory is host visible/coherent) |
| Demos | `vecadd` (SSBO + push constants), `saxpy` (4-iteration loop) and `triangle` (256×256 RGBA8, per-vertex colors, PNG output) compiled from GLSL with `glslangValidator -V`, executed through the loader |
| RTL backend | `AURORA_VK_BACKEND=sim` maps device memory into the Verilator model's 256 MiB image and runs the same `vecadd`/`saxpy` pipelines on `build/obj_dir/aurora_sim` (compute only; see [docs/vulkan-rtl-backend.md](../../docs/vulkan-rtl-backend.md)) |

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
works: the three `*_sim` tests skip themselves (CTest `SKIP_RETURN_CODE 77`).

## Test

```sh
ctest --test-dir build/vulkan --output-on-failure
```

Expected (13 tests):

```
 1/13 Test #1: aisa_encoding .................... Passed
 2/13 Test #2: spirv_compiler ................... Passed
 3/13 Test #3: spirv2aisa_cli ................... Passed
 4/13 Test #4: spirv2aisa_rejects_unsupported ... Passed
 5/13 Test #5: icd_lifetime ..................... Passed
 6/13 Test #6: loader_enumeration ............... Passed
 7/13 Test #7: graphics_pipeline ................ Passed
 8/13 Test #8: demo_vecadd ...................... Passed
 9/13 Test #9: demo_saxpy ....................... Passed
10/13 Test #10: demo_triangle ................... Passed
11/13 Test #11: demo_vecadd_sim ................. Passed   (Skipped without aurora_sim)
12/13 Test #12: demo_saxpy_sim .................. Passed   (Skipped without aurora_sim)
13/13 Test #13: sim_backend_unit ................ Passed   (Skipped without aurora_sim)
```

- `aisa_encoding` — C++ encoder words cross-checked against
  `sw/aurora_asm/isa.py` (the single source of truth).
- `spirv_compiler` — compiles the demo shaders plus a shared-memory/barrier
  kernel, executes them on the RefBackend, compares against the CPU; also runs
  a `spirv-opt -O` variant to exercise `OpPhi`.
- `spirv2aisa_rejects_unsupported` — image samplers, integer division,
  non-uniform branches and garbage SPIR-V are rejected with diagnostics.
- `icd_lifetime` — links the ICD directly, checks all objects are released
  (`aurora_icd_live_objects()` test hook) and that unsupported features return
  the documented errors.
- `loader_enumeration`, `demo_vecadd`, `demo_saxpy` — run through the
  **system Vulkan loader** with `VK_ICD_FILENAMES=build/vulkan/aurora_icd.x86_64.json`.
- `graphics_pipeline` — links the ICD directly: linear RGBA8 image creation /
  binding / view, `vkCmdClearColorImage`, render-pass clear, a full graphics
  pipeline + rasterizer + `vkCmdDraw` + `vkCmdCopyImageToBuffer` readback with
  per-vertex color checks, validated no-op image barriers, loud rejection of
  unsupported graphics features (optimal tiling, multisampling, extra
  attachments, geometry stage), and no leaked ICD objects.
- `demo_triangle` — runs `aurora_vk_triangle` through the loader; it draws a
  256×256 per-vertex-colored triangle, checks coverage/vertex colors and writes
  `build/vulkan/triangle.png`.
- `demo_vecadd_sim`, `demo_saxpy_sim` — run the same demos through the loader
  with `AURORA_VK_BACKEND=sim` on the Verilator RTL model, verify 1024/1024
  elements and report the RTL cycle count.  Skipped when `AURORA_SIM`/the
  default `build/obj_dir/aurora_sim` is absent.
- `sim_backend_unit` — links the backend directly, compiles `vecadd.spv`,
  dispatches twice through `SimBackend` (host-visible updates and new push
  constants), verifies 1024/1024 results and the rejection of oversized
  blocks / 2-D grids.  Also skipped without a simulator.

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

The demos do not link the ICD: they use the normal loader entry points, and
the loader discovers the ICD through the manifest.

The same demos run on the Verilator RTL model (compute only):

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
| `0x800` | push-constant bytes (≤256) |

Slots are assigned to `(set, binding)` pairs in ascending order by the
pipeline layout; shaders with bindings the layout does not declare are
rejected at pipeline creation.

## Supported SPIR-V subset

C++17 compiler, no external runtime dependency; the AISA encoder is a port of
`sw/aurora_asm/isa.py`.

| Category | Supported | Rejected (with diagnostic) |
|---|---|---|
| Versions | SPIR-V 1.0–1.6, `Logical` memory model | physical addressing, capabilities other than `Shader`, extensions |
| Types | `void`, `bool`, 32-bit int/float, vectors 2–4, arrays, runtime arrays, structs, pointers | images, samplers, matrices, 64-bit int/float, opaque types |
| Storage | StorageBuffer, Uniform (std430/std140 offsets), PushConstant, Workgroup, Private/Function locals, compute Input builtins | Output, UniformConstant, cross-workgroup, generic pointers |
| Memory | `OpLoad`, `OpStore`, `OpAccessChain`/`OpInBoundsAccessChain`, dynamic array indices, constant struct/vector indices | pointer phi/select, local arrays, `OpArrayLength`, `OpCopyMemory` |
| Integer | add/sub/mul, shifts, and/or/xor/not, signed/unsigned compares, `OpSNegate`, bitcast 32-bit | div/mod/rem, 64-bit ops, saturating/bitfield ops |
| Float | add/sub/mul/div, negate, F2I/I2F, ordered `< <= > >= ==`, unordered `!=` | remainder, unordered `< > <= >=`, `OpFOrdNotEqual`, numerics beyond GLSL.std.450 list |
| GLSL.std.450 | `FAbs`, `Fsqrt`, `FMax`, `FMin`, `Fma`, `FClamp` | floor/ceil/round/trunc/fract/pow/exp/log/trig |
| Control flow | structured branches/loops/`OpPhi`, constant folding of branch conditions | `OpSwitch`, `OpKill`, function calls, multiple entry functions |
| Builtins | `GlobalInvocationId`, `LocalInvocationId`, `WorkgroupId`, `NumWorkGroups`, `SubgroupSize` (32) | `LocalInvocationIndex`, subgroup ops, all graphics builtins |
| Composite | construct/extract/shuffle/copy-object (32-bit lanes) | insert, dynamic vector indexing, matrices |
| Barriers | `OpControlBarrier` / `OpMemoryBarrier` → `MEMBAR.GPU` + `BAR.SYNC` | atomics (not emitted) |

**Uniform control flow is an AISA v1 hard requirement.**  The compiler emits
real branches and warns when a branch condition is derived from per-thread
values (`GlobalInvocationId`, `LocalInvocationId`); the backend raises
`DIVERGENT_BRANCH` if a warp actually diverges.  The demo guard is uniform at
run time (n = 1024 = 16×64).  `--reject-divergent-branches` turns the warning
into an error.  If-conversion of single-block `if` bodies is a TODO.

Other compiler limits: one entry point per module (the module's `OpEntryPoint`
is used, `pName` is recorded but not matched); no specialization constants;
live SSA registers must fit in R1–R23 (clear diagnostic otherwise); dynamic
push-constant indexing is rejected.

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
| Storage | `Input`, `Output`, `Private`, `Function` | descriptors, push constants, shared memory, images/samplers |

The ICD launches each stage as a 1-D block of 64 invocations.  The software
rasterizer performs near-plane clipping (other clip planes are handled by the
scissor/bounding-box clamp), perspective divide, viewport transform, backface
culling, edge-function coverage and perspective-correct varying interpolation.
There is no depth buffer, blending, multisample or top-left rule: triangles use
replace semantics, so shared edges may be shaded twice (identical writes for
the single supported color attachment).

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
- not a cycle model: no caches, coalescing, latency, atomics, or MMIO.  The
  Python emulator (`sw/aurora_asm/emu.py`) remains the ISA golden model.

## SimBackend (Verilator RTL)

`src/backend/sim_backend.cpp` executes the same AISA kernels on the RTL model.
It is selected with `AURORA_VK_BACKEND=sim` (the default remains `RefBackend`)
and shells out to `aurora_sim` once per dispatch:

```
device memory ──relocate──▶ 256 MiB image.bin ──aurora_sim──▶ device.bin ──▶ device memory
                             (+ code + constant bank)       (full 256 MiB)
```

- Allocations are copied into the image at 2 MiB and up (sorted, 16-byte
  aligned); the kernel is placed at 1 MiB and the 64 KiB constant bank at
  1.5 MiB.  Descriptor-table entries are rewritten to image addresses, push
  constants are copied verbatim.
- The RTL AISA subset has no 64-bit ALU ops, so kernels compiled for this
  backend set `CompileOptions::narrow_addresses`: dynamically indexed storage
  accesses use a 32-bit `IADD` instead of `IMAD.WIDE`.  All simulator addresses
  fit in 32 bits, so this is exact for the image.
- Compute only.  `vkCreateGraphicsPipelines` returns
  `VK_ERROR_FEATURE_NOT_PRESENT` because the RTL build has no rasterizer/ROP.
- 1-D dispatch only (`grid = gx × 1 × 1`, `block = n × 1 × 1`), n ≤ 128
  threads, ≤65535 workgroups, ≤32 KiB shared memory, no 64/128-bit memory
  accesses and no per-access bounds checking.
- Slow by design: ≈10^4 RTL cycles/s plus a 256 MiB image round trip per
  dispatch (vecadd ≈19.4k cycles / ≈2 s, saxpy ≈46k cycles / ≈4 s).

Exact mapping, environment variables, build targets, cycle measurements and
failure diagnostics are in
[`docs/vulkan-rtl-backend.md`](../../docs/vulkan-rtl-backend.md).

## ICD coverage and known gaps

Implemented Vulkan 1.3 core commands: instance/device creation and queries,
Vulkan 1.1+ `*Properties2`/`*Features2` queries, memory/buffer objects,
descriptor set layouts/pools/sets and updates, pipeline layouts, compute
pipelines, pipeline cache (empty), command pools/buffers and the compute
command path, fences, semaphores, events, `vkDeviceWaitIdle`, plus the graphics
subset: 2D linear RGBA8 images/image views, single-attachment render passes and
framebuffers, graphics pipelines (vertex + fragment SPIR-V, static
viewport/scissor, triangle list), `vkCmdClearColorImage`,
`vkCmdBindVertexBuffers`, `vkCmdDraw`, `vkCmdCopyImageToBuffer`,
`vkCmdCopyBufferToImage` and validated no-op image layout transitions.

Deliberately unsupported (returns an error + log): samplers, buffer views,
optimal/mutable/cube/multisample images, formats other than R8G8B8A8_UNORM,
multiple render-pass attachments/subpasses, depth/stencil, blending, dynamic
state, instancing, indexed draws, geometry/tessellation stages, image sampling,
storage images, `vkCmdDispatchIndirect`, sparse binding, specialization
constants, descriptor arrays, dynamic descriptor offsets, uniform/storage texel
buffers, query pools/timestamps, dynamic rendering, 1.3 sync2 commands, and
device/instance extensions (the ICD advertises none).

Other gaps:

- `vkQueueSubmit` executes synchronously on the calling thread.  An unsignaled
  fence can therefore never become signaled; `vkWaitForFences` returns
  `VK_TIMEOUT` rather than blocking forever.
- No Vulkan validation; invalid API usage may be rejected inconsistently.
- The instance accepts API versions ≤1.3.  Tooling that requests 1.4 (the
  system `vulkaninfo` does) is correctly refused with
  `VK_ERROR_INCOMPATIBLE_DRIVER`; use the loader-level tests instead.
- No external-synchronisation, timeline-wait blocking, or queue-family
  transfer semantics beyond the single compute+transfer family.
- No performance work: every dispatch is interpreted workgroup by workgroup.
- Graphics has no depth buffer, blending, multisampling, top-left fill rule,
  instancing or indexed draws; every draw synchronously runs vertex fetch,
  a RefBackend vertex stage, the host rasterizer, a RefBackend fragment stage
  and a host ROP.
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
| `include/aurora/compiler.hpp`, `src/compiler/spirv2aisa.cpp` | SPIR-V subset compiler |
| `tools/spirv2aisa_main.cpp` | compiler CLI |
| `src/icd/icd.cpp` | Vulkan ICD entry points and object model |
| `demos/*.comp`, `demos/host.c` | GLSL compute kernels and C host demo |
| `demos/triangle/` | triangle vertex/fragment GLSL and C host demo + PNG writer |
| `demos/aurora_icd.x86_64.json.in` | ICD manifest template (paths substituted by CMake) |
| `tests/` | C++ tests (including `test_graphics.cpp`, `test_sim_backend.cpp`), shared-memory test kernel, negative-case script, `run_sim.sh` RTL driver |
| `scripts/fetch-vulkan.sh` | pinned toolchain acquisition |
| `../../docs/vulkan-rtl-backend.md` | RTL backend mapping, limits, performance and tests |
