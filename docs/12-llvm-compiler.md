# LLVM-based Vulkan shader compiler

Status: **the only shader compiler in the stack** (roadmap G2; see
[`13-real-gpu-roadmap.md`](13-real-gpu-roadmap.md) §3 D12 and §4).  The
hand-written `spirv2aisa.cpp` lowering has been deleted.  Every shader compiled
by `libvulkan_aurora.so`, the `spirv2aisa` CLI and the tests goes through:

```
SPIR-V --front-end--> LLVM IR --LLVM 18 opt--> LLVM IR --AISA emitter--> AISA
```

The driver is now LLVM-only: there is no `AURORA_VK_COMPILER` switch and no
fallback compiler.  A missing `opt` binary is a loud compile/configure error.

## Current status (what is real)

| Piece | Status | Evidence |
|---|---|---|
| Pinned LLVM toolchain | **Required** | `.tools/llvm` from `sw/vulkan/scripts/fetch-llvm.sh`; manifest in `sw/vulkan/llvm/toolchain.json` (LLVM 18.1.8, SHA-256 pinned) |
| SPIR-V → LLVM IR | **Working for every shipped shader category** | `sw/vulkan/llvm/spirv_to_llvm.cpp` |
| LLVM optimization | **Working** | external `opt -passes=verify,mem2reg,instcombine,simplifycfg -S` |
| LLVM IR → AISA | **Working for every shipped shader category** | `sw/vulkan/llvm/llvm_ir_to_aisa.cpp` |
| Compute | **Working** | vecadd, SAXPY (loops/phis), shared_rotate (LDS/STS + BAR.SYNC) |
| Divergence / reconvergence | **Working (G2.4b)** | control-sensitive uniformity analysis on the optimized LLVM IR (a phi after a divergent merge is lane-varying even when every operand is uniform); structured non-uniform branches lower to AISA v2 `BSSY`/`BSYNC`, per-lane loop exits to `PBREAK`; nested-if/else, per-lane break and uniform-constant-phi differential vectors run on RefBackend and the RTL sim |
| Graphics | **Working** | triangle, depth-tested cube, `graphics_pipeline` test, vertex/fragment staging ABI; `discard`/`OpKill`, `FragCoord`, `FrontFacing`, flat/integer varyings, bounded `OpDPdx`/`OpDPdy`/`OpFwidth` |
| Sampled images | **Working (G6 host increment)** | `sampler2D` `texture()`/`texelFetch()` lowered to class-5 `TEX`/`TLD`; nearest/linear, clamp/repeat, LOD 0; `texture_sampling` + textured cube |
| Separate image/sampler descriptors | **Working (bounded scalar pairs)** | non-arrayed `OpTypeSampler` `UniformConstant` bindings and `OpSampledImage` with distinct image/sampler operands lower through a compiler-allocated merged 48-byte TEX descriptor slot per distinct `(image,sampler)` pair (multiple samplers per image and multiple images per sampler within the 32-slot table); combined-image-sampler encoding is unchanged; separate-sampler arrays, slot exhaustion and YCbCr separate combinations reject loudly |
| Storage images | **Working (G5 compute increment + G5.4/G5.4.2 array breadth + S6.1 format/atomic breadth + Batch-15 R2 narrow breadth)** | Seventeen bounded formats: `rgba8`/`rgba8ui`/`rgba8i`/`r32ui`/`r32i`/`r32f`/`rgba16f`/`rgba16ui`/`rgba16i` plus the narrow storage-only group `r8ui`/`r8i`/`r16ui`/`r16i`/`r16f`/`rg16ui`/`rg16i`/`rg16f`; fixed/runtime `image2D` descriptor arrays, `imageLoad`/`imageStore`/`imageSize` lowered to guarded predicated `LDG`/`STG`/`LDC` plus `@aurora.storage_image_*[_array]`; RGBA8_UINT/SINT byte unpack/sign-extend and saturating pack; R32_UINT eight unsigned and R32_SINT nine signed (`ADD/SUB/MIN/MAX/AND/OR/XOR/EXCH/CAS`) image atomics with matching signed result types, plus scalar R32_SFLOAT float32 load/store/exchange/add/min/max image atomics; R8/R16/RG16 scalar/packed loads use `LDG.U8/S8/U16/S16` and stores use two guarded existing 32-bit `ATOM` AND/OR operations on the aligned containing word (4-byte-multiple image size required); unsigned selectors on signed format, narrow/RGBA8/RGBA16F and float16/float64/vector/sparse float atomics and other formats reject loudly; `storage_images`/`robust_descriptor`/`storage_images_rtl`/`storage_images_r32_rtl`/`g5_residual_*` exact byte/word comparison |
| Uniform buffer blocks | **Working (Batch-15 R1)** | compute `StorageClass Uniform` + `Block` structs lower read-only through the constant-bank `{base,size}` slot and scalar/vector `LDC` loads; static and non-zero 16-byte-aligned dynamic offsets, `robustBufferAccess` all-or-nothing and `robustBufferAccess2` per-component guards exact; stores to uniform blocks, missing `Block`, descriptor-kind mismatch and misaligned dynamic offsets reject loudly; `g5_residual_host`/`g5_residual_rtl` |
| Generic buffer device address (`buffer_reference`) | **Working (G5.xb + S6.3, RefBackend + RTL SimBackend)** | `OpConvertUToPtr`/`OpConvertPtrToU`/`OpBitcast` map to 64-bit `inttoptr`/`ptrtoint` register pairs even in narrow-address mode; `PhysicalStorageBuffer` scalar/vector loads/stores lower to `LDG`/`STG` (including `.U64`/`.128`) with dynamic `OpAccessChain` indices using `IMAD.WIDE`; S6.3 adds `OpPtrAccessChain`/`OpInBoundsPtrAccessChain` (pending constant offsets folded into compares/round-trips), pointer compare/diff (`icmp eq/ne`/word-scaled difference), i64 address `phi` + `inttoptr` for pointer loops, and guarded 32/64-bit `@aurora.atomic_i32/i64` on `PhysicalStorageBuffer` (`BSSY`/`TRAP` null/misaligned guard, barrier sequencing); every physical access keeps the existing-word range/alignment guard against `BDA_VALID_BASE`/`BDA_VALID_LIMIT`; `bda_graphs.comp`/`bda_atomics.comp`/`bda_ptr_ops.spvasm` execute on both backends | misaligned constant offsets, null/misaligned BDA atomics, BDA graphics pipelines and `PhysicalStorageBuffer` atomics outside 32/64-bit scalar forms reject loudly; no per-allocation remap or full generic BDA claim |
| Robust buffer access / null descriptors | **Working (G5.4 + S6.4)** | `CompileOptions::robust_buffer_access` guards every storage-buffer load/store/atomic with `offset <= range && range - offset >= size` (`@aurora.buffer_range`/`buffer_array_range`, pointer `select` to `@aurora.null_load_ptr`/`null_store_ptr` scratch addresses); scalar/64-bit accesses are all-or-nothing; `CompileOptions::robust_buffer_access2` scalarises 128-bit vector loads/stores into four guarded 32-bit components (per-component OOB zero/discard, partial 24-byte vector range exact); OOB/null reads zero, stores/atomics discard/return zero; sampled-image descriptor arrays select base+index*48 with null fallback; ICD advertises `VK_EXT_robustness2` `nullDescriptor`/`robustBufferAccess2`/`robustImageAccess2` (extension required) and core `robustImageAccess` with per-format OOB storage-image zero/discard | separate-sampler arrays, image arrays outside 2..32, runtime arrays without a layout bound and unsupported descriptor/format combinations rejected; `robustBufferAccess2` covers storage buffers and read-only uniform blocks (Batch-15 R1) |
| Runtime descriptor arrays / dynamic offsets | **Working (G5.4.2)** | `OpTypeRuntimeArray` descriptor variables take their bounded length (buffers 1..32, images 2..32) from `CompileOptions::binding_counts` (populated from the pipeline-layout `descriptorCount`); runtime arrays lower through the same bounded slot selection and keep trailing image null slots, partial/update-after-bind/variable-count behaviour. `VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC`/`UNIFORM_BUFFER_DYNAMIC` fixed-count scalar or array bindings consume ordered 16-byte-aligned `pDynamicOffsets`, checked for count/alignment at record time and base+offset+range at submit; dynamic offsets compose with update-after-bind. No new ISA word, ABI slot or RTL change | variable-count dynamic buffers, missing runtime layout bound, misaligned or out-of-range dynamic offsets, separate-sampler arrays; uniform block shaders are handled by Batch-15 R1 |
| GLSL.std.450 | **Working (common subset)** | `FClamp/FMin/FMax/Sqrt/FAbs/Floor/Ceil/Trunc/Fract/SAbs/SSign` and signed/unsigned min/max/clamp plus `FindILsb/FindSMsb/FindUMsb` for 32/64-bit integers; `glsl_math`, `glsl_int`, `int64_ops` differentials |
| Integer atomics | **Working (32/64-bit all selectors, global + shared)** | SPIR-V `OpAtomicIAdd/ISub/SMin/SMax/UMin/UMax/And/Or/Xor/Exchange/CompareExchange` over `StorageBuffer`/`Workgroup` pointers lower to AISA `ATOM`/`ATOMS`; `atomic.spv` runs on RefBackend and the RTL `SimBackend`; 64-bit global/shared all-selector forms lower to `ATOM`/`RED`/`ATOMS` `.U64` (with `.S64` signed MIN/MAX) and run on both backends (`atomic64.spv`, `atomic64_breadth.spv`); FP, sub-word and 16-byte atomics rejected |
| `OpSwitch` | **Working (uniform selector)** | lowered to an equality/branch chain; `switch.comp` differential |
| Differential evidence | **Recorded before legacy removal** | the pre-removal `llvm_compiler` test compiled every category with both compilers and checked local size/binding parity; vecadd/SAXPY executed bit-identically |
| SPIRV-LLVM-Translator | **Not used** | see “Front-end choice” below |
| Matrix types, helper functions, specialization constants | **Working (G2.5 breadth + R5 + 16-bit spec/convert closure)** | `mat2/3/4` column-major values from storage buffers, push constants and Function locals; `OpMatrixTimesVector`/`VectorTimesMatrix`/`MatrixTimesMatrix`/`MatrixTimesScalar`/`Transpose` scalarised to FP32; GLSL helper functions (`OpFunctionCall`) emitted as internal LLVM functions and expanded by AlwaysInliner; `OpSpecConstant`/`True`/`False`/`Composite` with typed 1/2/4/8-byte overrides; `OpSpecConstantOp` folds scalar bool/8/16/32/64-bit-int arithmetic/div/mod/negate/not/bitwise/logical/shift/compare/select/UConvert/SConvert/Bitcast and 16/32-bit FConvert at defaults and re-folds after overrides; unsupported/mismatched overrides reject loudly; `OpDot`/`OpVectorShuffle`; RefBackend + RTL `matrix_ops`, `helper_functions`, `spec_const`, `spec_const_op` (`g5_residual_*`) |
| 64-bit integer ALU/memory (bounded) | **Working** | i64 add/sub/mul/udiv/sdiv/urem/srem/smod, bitwise/shifts, signed/unsigned compares/select/`sext`/`zext`/`trunc`, `OpSNegate`/`OpNot`, and bounded structured `phi`/loops on aligned register pairs, lowered to `IADD64`/`ISUB64`/`SETP.EQ64` and class-7 `AND64..MOV64`/`SETP.*64`, `NEG64`/`NOT64`, and op-31 `MUL64..MAX64`; `int64_alu` and `int64_wide` run on RefBackend and the RTL `SimBackend`; scalar 64-bit global memory loads/stores (`int64_mem.spv`) lower to aligned-pair `LDG.U64`/`STG.U64`; G2.9 adds 64-bit shared loads/stores (`int64_shared.spv`) lowered to `LDS.64`/`STS.64` with dynamic index/divergence; G2.9b extends 64-bit atomics to all eight selectors on global `ATOM`/`RED` and shared `ATOMS` (`atomic64.spv`, `atomic64_breadth.spv`: SPIR-V all selectors including signed/unsigned MIN/MAX, EXCH and CAS, `.S64`/`.U64`), all executing on RefBackend and narrow-address RTL `SimBackend`; saturating/128-bit results, 16-byte atomics, vector 64-bit memory and unstructured i64 CFG remain rejected |
| 128-bit vector global memory (bounded, G2.10) | **Working** | Whole `<4 x i32>`/`<4 x float>` storage-buffer (`uvec4`/`ivec4` use i32 lanes) loads and stores lower to one naturally 16-byte-aligned `LDG.128`/`STG.128` (four contiguous little-endian words in an even-base four-register GPR window) with extract/insert component handling, dynamic/constant 16-byte indices, predication and divergence; `vec128_mem.spv` (float + u32 copy/arithmetic) runs on RefBackend and the narrow-address RTL `SimBackend`; statically misaligned 128-bit constant offsets, shared/constant 128-bit accesses and 16-byte atomics reject/fault loudly; 64-bit/shared/other malformed forms unchanged |
| Subgroup operations (wave32 compute) | **Working (bounded + S6.5 8/16-bit + Batch-15 R4 advertisement)** | SPIR-V `OpGroupNonUniform*` vote/ballot/ballot-bit/shuffle/quad/reduction/scan ops lower to AISA `VOTE.*`, `SHFL.*`, `MATCH.ANY`, `REDUX.*`, `POPC`/`CLZ`/`BREV` and bounded active-mask shuffle walks; subgroup builtins (`SubgroupSize`, `SubgroupMaxSize`, `NumSubgroups`, `SubgroupId`, `SubgroupLocalInvocationId`, `SubgroupMask` Eq/Ge/Gt/Le/Lt); S6.5 lowers signed/unsigned 8-bit and 16-bit result types for the same operations by truncating or sign/zero-extending the 32-bit lane result (`subgroup_ext16.comp`, 248 AISA words exact on RefBackend + RTL); `subgroup_*.spv` kernels run word-exact on RefBackend and the RTL `SimBackend`; Batch-15 R4 advertises `VK_KHR_shader_subgroup_extended_types` with flat/Vulkan1.2 `shaderSubgroupExtendedTypes = TRUE` for this bounded 8/16-bit result-type subset; clustered/partitioned and 64-bit forms remain loud rejections (`g5_residual_host`/`g5_residual_rtl`) |
| Bounded image gather (`OpImageGather` / `OpImageDrefGather`) | **Working (bounded 2D/2D-array/Cube/CubeArray slice)** | Four class-5 `TLD` fetches per gather: 2D/2D-array use compiler-side linear-footprint coordinates, wrap (clamp/repeat/mirror/clamp-to-border/mirror-clamp), border synthesis, component swizzle, constant `0..3` component selection and `ConstOffset`/`Offset`/`ConstOffsets` (constant range `[-32,31]`); Cube/CubeArray use the bounded cube TLD encoding (direction x/y/z, tap selector 0..3 in `ra+2`, signed cube index in `ra+7`, descriptor in `ra+3`) with TMU face mapping and seamless cross-face taps, no offsets allowed; `OpImageDrefGather` lowers over the bounded raw-depth D32 `TLD` path and descriptor compare-op bits using IEEE ordered/unordered compares matching the backends; new LDC-only `@aurora.texture_address_u`/`_v` descriptor queries; `ImageGatherExtended` capability metadata gates pipeline creation on `shaderImageGatherExtended`; 1D/3D/Rect/MS/Buffer/SubpassData, cube offsets, depth-mismatch gather, dynamic sampled-image arrays, non-constant component/offsets and unsupported operands reject loudly | D16/R16/R8 shadow DrefGather and non-identity depth swizzle remain unsupported; synthesized border ignores mutable-format RB alias swap; sparse/AMD gather extensions are not supported; cube arrays clamp the layer/cube-index in shader arithmetic (bounded finite coordinates) |
| Explicit-LOD / gradient sampling, offsets/projection, MinLod, 3D volume surface and ASTC breadth | **Working (G6.6r + bounded offset/projection + MinLod slices)** | `textureGrad` -> `TEX.GRAD` (including volume W gradients in `rc`), nonzero/dynamic float `textureLod` -> `TXL` (`ra+2` Lod, `ra+7` W/layer; non-cube explicit-Lod Dref -> native compare `TXL` with reference in `ra+3`, while cube/cube-array and Offset/MinLod Dref keep synthesized compare `TEX.CUBE`/`TEX.GRAD`), constant Lod 0 preserved as `TEX`/`TLD`; bounded `ConstOffset`/`Offset` on sampling/fetch/storage (integer adds for fetch/storage, per-selected-mip normalized offsets and two-level `TXL`/`TEX.GRAD` blend for normalized sampling), `OpImageSampleProj*` with RTL-compatible software reciprocal and quotient-rule implicit derivatives; `MinLod` (0x80) with constant/dynamic float operand accepted on sampling forms and gated on `shaderResourceMinLod` (`CompileResult::uses_min_lod`), folded into the same per-selected-mip `TXL`/compare-`TEX.GRAD`/`TEX.CUBE` shader arithmetic (Euclidean per-axis derivative footprint including volume W; no new ISA/RTL; legacy multi-mip RGBA8 integer clamps through the normal mip range, single-mip integer clamps to level 0); nonzero/dynamic Dref explicit Lod without Offset/MinLod lowers to native compare `TXL` for non-cube 1D/2D/2D-array/3D forms (reference in `ra+3`), while Offset/MinLod forms and cube/cube-array keep the synthesized compare `TEX.GRAD`/`TEX.CUBE` footprint paths (raw cube compare+TXL stays a loud reject); normalized array layer / cube-array index clamped in shader to valid layer range (raw TMU out-of-range still faults); 3D Dref implicit/explicit lowering tested via patched SPIR-V; all 14 ASTC LDR 2D footprints + HDR loud rejection; `OpImageFetch` constant/dynamic Lod lowers on 1D/1D-array/2D/2D-array/3D sampled images (including legacy multi-mip RGBA8 UINT/SINT) to a TLD mip operand (`imm18=0x20|GPR`, signed per-lane i32 Lod; legacy Lod 0/omitted unchanged; non-legacy single-mip integer fetch Lod, cube fetch, texel buffers, multisampled images and non-integer Lod reject loudly); `OpImageQueryLod` on bounded spatial coordinates (1D/1DArray/2D/2DArray/3D/Cube/CubeArray and shadow) lowers to shared non-anisotropic texel-space L-infinity LOD math (face-local cube derivative projection, 3D W scaling, signed LOD with bias/minLod/maxLod and nearest-vs-linear rounding; flat-coordinate, multisampled, anisotropic and unsupported forms reject loudly); cube/cube-array explicit/implicit gradient sampling projects direction-space derivatives onto face-local `(s,t)` with the shared TMU face table/major-axis tie rules, and 3D gradient sampling carries W derivatives scaled by depth into LOD selection; other storage-image formats/image atomics, ConstOffsets/Sample operands, raw cube compare+TXL, unsupported projection shapes and lane-varying `OpSwitch` remain rejected |

CTest: **224 entries / 138 `SKIP_RETURN_CODE` properties** when configured with
`-DAURORA_SIM=<path>` (`ctest --test-dir build/vulkan --output-on-failure`); the RTL-simulator rows
(including the subgroup, raw G3.3b and mem128 rows) skip with exit 77 without
`aurora_sim`; the legacy matrix entries are listed under
[Legacy](#legacy-out-of-product-scope).

## Toolchain and build integration

The compiler invokes the external `opt` binary; **no LLVM library is linked**
and CMake/CTest never download anything.  The pinned release is LLVM 18.1.8
(`sw/vulkan/llvm/toolchain.json` records the URL and SHA-256).

```sh
# one-time, gitignored .tools/llvm
sw/vulkan/scripts/fetch-llvm.sh

# configure; opt is required and baked in as the default
cmake -S sw/vulkan -B build/vulkan \
  -DAURORA_LLVM_DIR="$PWD/.tools/llvm"
cmake --build build/vulkan -j
ctest --test-dir build/vulkan --output-on-failure
```

Configure fails with an actionable `FATAL_ERROR` when no `opt` is found.
Runtime discovery order in `llvm_toolchain.cpp`:

1. `AURORA_LLVM_OPT` (explicit path),
2. `AURORA_LLVM_DIR/bin/opt`,
3. the configure-time `AURORA_LLVM_OPT` default,
4. `opt` on `PATH`.

If none exists at run time (for example a test binary copied to another host),
`aurora::compile_spirv` returns `LLVM opt was not found …`; the ICD reports
`VK_ERROR_INITIALIZATION_FAILED`.  `llvm_compiler` exits 77 (CTest SKIP) in that
case; nothing silently falls back.  The prebuilt Ubuntu 18.04 binary needs
`libtinfo.so.5`; `fetch-llvm.sh` installs the pinned compatibility library into
the LLVM prefix and `find_opt` adds that directory to the child process's
`LD_LIBRARY_PATH`.

## API

Public headers:

- `sw/vulkan/include/aurora/compiler.hpp` — `CompileOptions`, `CompileResult`,
  `GraphicsInfo`, and `aurora::compile_spirv` (the LLVM pipeline).
- `sw/vulkan/include/aurora/compiler_llvm.hpp` — the artifact-returning
  `compile_spirv_llvm` used by tests/diagnostics.

```cpp
namespace aurora {

struct LlvmCompileResult {
    CompileResult result;      // AISA words + metadata (public ABI)
    std::string spirv_ir;      // LLVM IR emitted by the front-end
    std::string optimized_ir;  // LLVM IR after opt
    std::string opt_path;      // resolved opt binary ("" if missing)
    std::string opt_passes;    // "verify,mem2reg,instcombine,simplifycfg"
};

LlvmCompileResult compile_spirv_llvm(const uint8_t* data, size_t size,
                                     const CompileOptions& options = {});
CompileResult compile_spirv(const uint8_t* data, size_t size,
                            const CompileOptions& options = {});
bool llvm_opt_available(std::string* opt_path, std::string* error);

}  // namespace aurora
```

`AURORA_LLVM_DUMP_DIR=<dir>` makes `test_llvm_compiler` write
`*.before.ll`, `*.after.ll` and (via the test's own dumps) the AISA listing for
inspection.

## Pipeline details

### 1. SPIR-V → LLVM IR (`spirv_to_llvm.cpp`)

The in-tree reader parses exactly the SPIR-V glslang emits for the shipped
shader set and emits target-independent LLVM IR.  **Vectors are scalarised**
and 8/16-bit integers are promoted or carried as raw `i16` bits, because one
AISA GPR holds one 32-bit value.  Mapping:

| SPIR-V | LLVM IR |
|---|---|
| `OpVariable Function`/`Private` | `alloca` per scalar (promoted by `mem2reg`) |
| storage buffer | `call ptr @aurora.buffer(i32 const-bank-slot)` materialised lazily at first access |
| workgroup variable | `call ptr @aurora.shared(i32 smem-offset)` |
| `OpVariable PushConstant` | `call i32 @aurora.push_i32(i32 off)` / `@aurora.push_f32` |
| vertex/fragment `Input`/`Output` | `@aurora.stage_in`/`@aurora.stage_out` + scalar loads/stores at the canonical staging offsets |
| builtins | `@aurora.global_id_x/y/z`, `local_id_*`, `workgroup_id_*`, `num_workgroups_*`, `@aurora.local_index`, `@aurora.vertex_index` |
| arithmetic/compare/convert | `add`, `mul`, `fadd`, `fmul`, `icmp`, `fcmp`, `sext`/`zext`/`trunc`, … |
| `OpControlBarrier`/`OpMemoryBarrier` | `@aurora.memory_barrier(i32 scope, i32 order)` + `@aurora.barrier()`; Workgroup/Device/CrossDevice scopes map to CTA/GPU/SYS `MEMBAR`, order bits map to ACQ/REL/ACQ_REL/RELAXED/SC, QueueFamily and Volatile/MakeAvailable/MakeVisible are rejected |
| fp16 load/store | raw `i16`; arithmetic goes `i16 -> f32 -> op -> f32 -> i16` through `@aurora.f16_to_f32`/`@aurora.f32_to_f16` |
| `OpSDot`/`OpUDot` packed | `@aurora.dot_i8`/`dot_u8`; saturating forms `dot_*_sat(a,b,c)` |
| vector int8 dot | `@aurora.dot_i8x4`/`dot_u8x4` with 4+4 scalar components |
| `OpBranch`/`OpBranchConditional`/`OpPhi` | `br`, `br i1`, `phi` |
| structured non-uniform branch / loop exit | `BSSY <join>` + `BSYNC` at the join; per-lane loop exits use `PBREAK` inside the loop's region; uniform conditions keep plain `BRA`/`BRA.P` |

`OpExtInstImport` accepts `GLSL.std.450`, `NonSemantic.*` sets and the legacy
`OpenCL.DebugInfo.100` set; non-semantic `OpExtInst` calls are dropped and a
semantic use of their discarded result is rejected loudly. Dead plain
`OpLoad` results of opaque image/sampler type are removed before descriptor
analysis so non-semantic-only image references do not create bindings.
`DenormPreserve`, `RoundingModeRTE` and `SignedZeroInfNanPreserve` execution
modes for 16/32-bit floats are accepted as declaration-only IEEE-default
modes; flush-to-zero/RTZ modes and capabilities reject loudly.
`VK_KHR_shader_float_controls2` additionally accepts `SPV_KHR_float_controls2`
on SPIR-V 1.2+ with capability `FloatControls2` (6029),
`OpExecutionModeId FPFastMathDefault` (6028) and `FPFastMathMode` decoration
(40): scalar float16/32 targets, constant 32-bit integer mode operands,
supported mask bits with `AllowTransform` coupling, duplicate rejection and
`NoContraction`/`SignedZeroInfNanPreserve`/`Fast` interaction checks.
Fast-math modes are permissions only; the compiler keeps strict IEEE
per-operation lowering, which is valid for every accepted mask and preserves
AISA byte-identically.
`VK_EXT_shader_stencil_export` accepts `SPV_EXT_shader_stencil_export`,
`StencilExportEXT` (5013), `FragStencilRefEXT` (5014) and
`StencilRefReplacingEXT` (5027) in fragment shaders: fragment-only Output
scalar-integer declarations, extension/capability/mode consistency and
write/initialize-or-discard (VUID 06686) are validated, the low 8 bits lower
into a trailing 16-byte fragment output slot (`has_stencil_ref`,
`stencil_ref_offset`), and shaders not using the extension keep unchanged
layout and AISA byte-identically; malformed/partial-write forms reject
loudly.

Descriptor slots use `CompileOptions::binding_offsets` when the ICD supplies a
pipeline layout, otherwise ascending `(set, binding)` slots at `0x100 + 16*i`.
The graphics staging layout is the same constant-bank ABI the deleted
compiler used (`0x700` block: in/out base + stride).  Module metadata
(`bindings`, local size, `smem_bytes`, `GraphicsInfo`) is computed by the
front-end and returned next to the IR.  Vertex-stage `gl_ClipDistance`
and `gl_CullDistance` (`BuiltIn ClipDistance`/`CullDistance`, standalone or
`gl_PerVertex` members) are accepted as arrays of 1..8 32-bit floats with a
combined size of at most 8 and packed at a 4-byte element stride; when
written they occupy optional 32-byte blocks after all location varyings
(`clip_distance_offset`, then `cull_distance_offset`).  When neither is
written the vertex output stride and all existing offsets are unchanged.
`GraphicsInfo` carries the counts/offsets and `CompileResult` carries
`uses_shader_clip_distance`/`uses_shader_cull_distance` for device feature
gating.  Fragment-stage clip/cull reads, arrays outside 1..8, combined sizes
above 8 and malformed member types reject loudly.

### 2. LLVM optimization

`opt -passes=verify,mem2reg,instcombine,simplifycfg -S` runs over the emitted
IR.  `verify` fails a front-end bug in LLVM rather than miscompiling;
`mem2reg` builds SSA and loop phis; `instcombine` canonicalises address
arithmetic and narrows promoted 8-bit arithmetic back to `i8`;
`simplifycfg` cleans up the structured CFG.  The pass pipeline and resolved
`opt` path are recorded in `LlvmCompileResult`.  Vectorisers are not run: the
backend consumes the scalarised form by design.

### 3. LLVM IR → AISA (`llvm_ir_to_aisa.cpp`)

A parser consumes the optimized IR and emits AISA v1 through
`aurora::aisa::Builder`:

- `@aurora.buffer(slot)` → two `LDC` (64-bit descriptor pair).
- `@aurora.shared(off)` → `LDS`/`STS` with `R0` (hardwired zero) plus the
  constant offset; dynamic workgroup indices use a 32-bit byte offset.
- `@aurora.stage_in/out(base)` → graphics base + `invocation * stride` where
  `invocation = tid + ctaid * ntid`; reads/writes use `LDG`/`STG`.
- `@aurora.push_*` → `LDC` from `PUSH_CONSTANT + offset`.
- builtins → `S2R` + `IMAD`.
- `getelementptr` → `IMAD.WIDE` (or narrow `IADD` for the RTL backend);
  every SSA pointer owns its address pair so the liveness allocator cannot
  free a base while an alias is live.
- `load`/`store` → `LDG`/`STG`, `LDS`/`STS` for shared memory; `i8` loads use
  `LDG.S8`, sub-word stores use `STG.U8/U16`. Scalar `i64` global loads/stores
  use `LDG.U64`/`STG.U64` with aligned even register pairs (little-endian low
  word at the lower address; constant stores materialise both words). Scalar
  `i64` shared loads/stores lower to the dedicated `LDS.64`/`STS.64` opcodes
  with dynamic shared index GEPs, predication/divergence, and compile-time
  rejection of statically misaligned 8-byte constant offsets (runtime
  alignment faults code 2 in both backends). **G2.10:** whole
  `<4 x i32>`/`<4 x float>` storage-buffer loads/stores (the canonical
  `vec4`/`ivec4`/`uvec4` shapes) remain vector operations through `opt` and
  lower to `LDG.128`/`STG.128` with an aligned even four-register GPR window
  and little-endian word split/merge; `extractelement`/`insertelement` alias
  or reuse the window, and `store <4 x ...>` supports constant vector
  lowering. Statically misaligned constant offsets, shared 128-bit forms and
  other vector widths/shapes reject loudly or fall back to the scalar path
  where it is exact.
- arithmetic/conversions/compares → `IADD`/`ISUB`/`IMUL`, `FADD`/`FMUL`, `S2R`
  helpers, `SETP`/`FSETP`, `F2I`/`I2F`, `F2F_F32`/`F2F_F16`.  i64 values use
  aligned even register pairs and lower add/sub to `IADD64`/`ISUB64`,
  bitwise/shifts/ordered compares/select to class-7 `AND64..SEL64`,
  multiply/divide/remainder to op-31 `MUL64`/`DIV64`/`REM64`, negate/not to
  `NEG64`/`NOT64`, widen/narrow to `SEXT64`/`ZEXT64` and `MOV`/`trunc`, and
  i64 phi edges to `MOV64`; 64-bit constants are built with positive 18-bit
  `MOV`/`SHL`/`IADD` sequences.  GLSL signed `%` (`OpSMod`) is lowered as
  `srem` plus a sign correction to match SPIR-V's sign-of-divisor rule.
- `br`/`phi` → `BRA`/`BRA.P`; phi copies are emitted on predecessor edges.
  A uniformity pass over the optimized IR classifies branch conditions.
  Uniform conditions keep the plain branch fast path.  Structured non-uniform
  branches open a `BSSY` region at the branch (or at the loop preheader for a
  divergent loop), close it with `BSYNC` at the post-dominator, and use per-lane
  `PBREAK` for loop-exit conditions.  Nested branches that share a merge
  coalesce into one region.  A divergent branch whose CFG has no structured
  reconvergence block, or an irreducible/multi-entry loop, is rejected loudly
  rather than miscompiled.
  Phi uniformity is **control-sensitive**: operands being uniform is not enough
  because lanes can arrive through different divergent edges.  A merge phi is
  uniform only when its incoming pred edge is not control-dependent on a
  non-uniform branch.  A loop-header phi keeps the operand rule only while all
  its uses stay inside that loop (the mask-stack model runs the remaining
  active lanes in lockstep); if the value escapes, lanes that exit after
  different trip counts can observe different values, so it is treated as
  lane-varying at those uses.
  The emitter also models the mask stack in emitted order and rejects a program
  that would exceed depth 8, emit a region-less divergent branch, or close
  regions out of order.  The reference `assembler.validate_divergence` is run
  on the emitted words by `divergence_structure`.
- non-uniform `select i1` (commonly produced by `simplifycfg` when it merges a
  loop condition with a break) is lowered through `P2R`/`R2P` and integer
  logic.
- packed int8 dot → shift/sign-extract + `IMAD`, with the saturating forms
  ported from the deleted lowering (32-bit overflow detection + clamp).
- `OpKill`/`OpDemoteToHelperInvocation` → a discard-status store followed by
  the AISA `KILL`; the fragment output record grows to 32 bytes so the host/RTL
  ROP can skip the killed fragment.  Both write the status before the lane is
  removed; demote is approximated by kill (helper-invocation derivatives are
  deferred).
- `gl_FragCoord` reads the fragment-record header (integer x/y converted to
  float with the +0.5 pixel-centre offset, float depth and `1/w`);
  `gl_FrontFacing` reads the rasterizer's winding flag.
- flat and noperspective fragment inputs: the staging ABI carries a 16-byte
  lane per location, and interpolation is selected per varying on the fixed
  function side; integer varyings must be flat (provoking first vertex).
- `OpDPdx`/`OpDPdy`/`OpFwidth` (and the Fine/Coarse forms) lower to loads from
  the fragment staging derivative area. The operand must be a direct fragment
  input value (a load or a component of one, possibly through
  `OpCopyObject`/`OpCompositeExtract`/`OpVectorShuffle`); the front-end
  records the source location/component and emits `@aurora.stage_in(base + 32
  * location + 4 * component)` for `ddx` and `+16` for `ddy`. `fwidth` is
  lowered to `FAbs(ddx) + FAbs(ddy)`. The record stride grows by 32 bytes per
  input location when any derivative is present. A derivative of a flat input,
  of a third location the rasterizer does not interpolate, or of any computed
  expression fails loudly at pipeline creation instead of fabricating a
  gradient.
- `GLSL.std.450` unary/binary/ternary ops listed in the status table lower to
  `FMIN/FMAX/FSQRT/FABS`, `MIN/MAX/IABS`, and `F2I/I2F`+`FADD/FSUB`/`FSEL`
  sequences for floor/ceil/trunc/fract.
- uniform `OpSwitch` lowers to equality predicates and `BRA.P`; a lane-varying
  selector is rejected loudly because it would need one sensitivity region per
  case edge.

**Structured loop-shape restrictions (G2.4b).**  The loop region is opened at
the header's unique external predecessor.  That block must end in an
unconditional branch to the header; a conditional guard block cannot also be
the preheader.  In particular `if (c) { while (...) { ... } }`, where the loop
is the first statement of the arm, is rejected with a diagnostic naming the
preheader (the guard and loop would otherwise open `BSSY` regions in the wrong
order and `PBREAK` could park in the wrong mask-stack entry).  Move the guard
into the loop bound (`limit = c ? n : 0`) or restructure so the loop has a
distinct preheader; `guard_loop_restructured.comp` is the positive test.
Nested loops that share an exit are not currently coalesced when the preheader
dominates the exit check runs first; they are rejected rather than miscompiled.
A non-uniform `continue` (or a break target that is not the loop's unique merge
exit) inside a divergent `if` is likewise rejected loudly.  Irreducible CFGs
are detected by SCC coverage of natural loops and rejected before region
planning; the compiler never accepts one silently.

**Register allocation** is a real liveness allocator: registers are released
at a value's last textual use, values used in another block and all phi
operands are pinned, and pointers are copied rather than aliased.  R0 is the
hardwired zero register; normal kernels use R1–R23 for SSA values.  The legacy
matrix path uses a narrower, separately documented window (see
[Legacy](#legacy-out-of-product-scope)). R24–R31 are backend scratch.  The cap
is enforced with a compile error, never a silent spill.

## Supported shader set

Executed and tested (all through the LLVM path):

- `GLCompute` with `LocalSize`; scalar/vector 32-bit int/float, fp16 arithmetic
  and storage, int8 storage and arithmetic;
- storage buffers (`StorageBuffer`, runtime arrays, `ArrayStride`), push
  constants, guard branches, loops/`OpPhi`, and structured per-lane
  divergence (`if`/`else`, nested selects, loops with per-lane `break`);
- workgroup memory and barriers;
- builtins `GlobalInvocationId`, `LocalInvocationId`, `WorkgroupId`,
  `NumWorkgroups`, `WorkgroupSize`, `LocalInvocationIndex` (all 3-D);
- `OpSDot`/`OpUDot`/`OpSUDot`, their `AccSat` forms, packed 4x8 and vector
  forms;
- vertex and fragment stages: location attributes/varyings (0–15), `gl_Position`
  via `gl_PerVertex`, push constants, 64-invocation staging blocks; depth-tested
  cube and triangle demos;
- fragment `discard`/`OpKill` (and `OpDemoteToHelperInvocation` as kill),
  `gl_FragCoord`, `gl_FrontFacing`, flat integer and flat/noperspective float
  varyings; 32-byte fragment input header (`x/y/depth/1/w`, facing) and a
  32-byte fragment output record when a discard status is present;
- `GLSL.std.450` `FClamp`, `FMin`, `FMax`, `Sqrt`, `FAbs`, `Floor`, `Ceil`,
  `Trunc`, `Fract`, `SAbs`, and signed/unsigned `Min`/`Max`/`Clamp`;
- 32/64-bit integer atomics on storage buffers, workgroup memory and bounded
  `PhysicalStorageBuffer` pointers: `OpAtomicIAdd`, `OpAtomicISub`,
  `OpAtomicIIncrement`/`IDecrement`, `OpAtomicSMin`, `OpAtomicUMin`,
  `OpAtomicSMax`/`UMax`, `OpAtomicAnd`, `OpAtomicOr`, `OpAtomicXor`,
  `OpAtomicExchange`, `OpAtomicCompareExchange` and weak form,
  `OpAtomicLoad`/`OpAtomicStore`.  RMWs emit
  `@aurora.atomic_i32(ptr, value, compare, selector, typ, scope, semantics)`
  / `@aurora.atomic_i64(..., signed)`; `OpAtomicISub`/`IDecrement` lower to ADD
  of the two's-complement negation, `OpAtomicIIncrement` to ADD 1, and
  `OpAtomicLoad`/`Store` validate acquire/release/SC semantics and lower to
  naturally aligned guarded loads/stores.  The AISA v1 `ATOM`/`ATOMS` word is
  sequentially consistent at device scope, subsuming Device/Workgroup/Subgroup/
  Invocation scopes and Relaxed/Acquire/Release/AcquireRelease/
  SequentiallyConsistent orders; CrossDevice/QueueFamily scopes and
  Volatile/MakeAvailable/MakeVisible or contradictory order bits are rejected.
  `ATOM` is used for `StorageBuffer` and `PhysicalStorageBuffer` pointers with
  the BDA range/alignment guard, and `ATOMS` for `Workgroup` pointers.
  `OpAtomicFlagTestAndSet`/`OpAtomicFlagClear`, 8/16-bit and 16-byte
  atomics remain loud rejections; scalar binary32 floating-point atomics
  (`VK_EXT_shader_atomic_float` / `VK_EXT_shader_atomic_float2`) add
  `OpAtomicExchange`/`OpAtomicLoad`/`OpAtomicStore` on float pointers and
  `OpAtomicFAddEXT` (capability 6033, `SPV_EXT_shader_atomic_float_add`) /
  `OpAtomicFMinEXT`/`OpAtomicFMaxEXT` (capability 5612,
  `SPV_EXT_shader_atomic_float_min_max`) on StorageBuffer, Workgroup,
  PhysicalStorageBuffer and scalar R32_SFLOAT image/buffer texels.  Add/min/
  max emit an internal alwaysinline helper containing a bitwise-compare CAS
  loop over the existing 32-bit integer `@aurora.atomic_i32` (or
  `@aurora.storage_image_atomic[_array]`) selector with FPU `FADD`/`FMIN`/
  `FMAX` and `bitcast`; exchange uses selector `EXCH` and float load/store use
  the existing guarded 32-bit load/store paths.  Compiler metadata records
  per-storage-class atomics/add/minmax feature use for ICD pipeline gating.
  There is no `OpAtomicFExchangeEXT` opcode in the pinned SPIR-V headers;
  float exchange is `OpAtomicExchange`.  Float16/float64/vector/sparse forms
  and unsupported float capability declarations remain loud rejections;
- subgroup operations (compute, wave32): `subgroupElect`, `subgroupAll/Any/
  AllEqual`, `subgroupBallot` and the ballot bit/count/find operations,
  `subgroupBroadcast/BroadcastFirst`, `subgroupShuffle/Xor/Up/Down`, the quad
  broadcast/swap operations, integer/float/logical reductions (Add/Min/Max/
  Mul/And/Or/Xor) and inclusive/exclusive scans, plus the subgroup size/id/
  lane/mask builtins.  S6.5 extends the integer reductions/scans/broadcasts/
  shuffles/quad forms to signed/unsigned 8/16-bit result types (truncate or
  sign/zero-extend the 32-bit lane result; all 12 op families covered by
  `subgroup_ext16.comp`).  Clustered/partitioned ops, 64-bit extended types
  and non-compute subgroup use are rejected; Batch-15 R4 advertises
  `VK_KHR_shader_subgroup_extended_types` for the bounded 8/16-bit result-type
  subset;
- uniform `OpSwitch` (the selector chain is emitted as `SETP.EQ` + `BRA.P`);
  lane-varying switch selectors are rejected;
- matrices (`OpTypeMatrix`, `mat2/mat3/mat4`): `OpLoad`/`OpStore` from storage
  buffers, push constants and Function variables, constant column access
  chains (dynamic columns for storage-buffer matrices), and
  `OpMatrixTimesVector`, `OpVectorTimesMatrix`,
  `OpMatrixTimesMatrix`, `OpMatrixTimesScalar`, `OpTranspose`, componentwise
  matrix arithmetic plus `OpDot`/`OpVectorShuffle`.  SPIR-V's column-major
  layout is preserved; std430 `MatrixStride` (16 for `mat3`/`mat4`, 8 for
  `mat2`) is honoured from the struct member decoration.  Every element is a
  scalar AISA SSA value (no matrix instruction exists);
- GLSL helper functions (`OpFunctionParameter`/`OpFunctionCall`): the front end
  emits each non-entry function as an internal LLVM function with scalar/vector/
  matrix values passed by pointer or scalar struct; `opt`'s `always-inline`
  pass expands them into `@main` and `globaldce` removes the definitions, since
  AISA has no call/return instruction.  Scalar, vector and matrix parameters
  and returns, nested calls and loop-containing helpers are supported.
  Vector/matrix parameters are read-in copies (glslang passes a Function
  pointer; aggregate arguments are packed into a contiguous temporary), so
  writing to one is rejected: an `out`/`inout` aggregate can never be
  silently lost.  Scalar `out`/`inout` parameters use the caller's alloca and
  do propagate;
- specialization constants: `OpSpecConstant`, `OpSpecConstantTrue`,
  `OpSpecConstantFalse` and `OpSpecConstantComposite` are compiled at their
  declared defaults or with `VkSpecializationInfo` overrides (1/2/4/8-byte
  scalar bool, 8/16/32/64-bit integer and 16/32-bit float entries, with map
  size validated against the declared SPIR-V type; legacy 32-bit programmatic
  overrides remain accepted).  `OpSpecConstantOp` folds scalar 8/16/32/64-bit
  integer/boolean arithmetic, div/mod, negate/not, bitwise, logical, shift,
  compare, select, UConvert/SConvert/Bitcast and 16/32-bit float FConvert
  opcodes, including re-folding after operand overrides (zero divisor,
  out-of-width shift, unsupported result/operand types and unsupported opcodes
  reject loudly); specialization-constant `LocalSizeId` overrides and
  `Bounded WorkgroupSize` composites are supported;
- `OpTypeImage`/`OpTypeSampler`/`OpTypeSampledImage` (2D, 2D array, cube,
  cube array and bounded 3D volume, non-MS, sampled=1; `Depth=1` for shadow
  samplers), `UniformConstant` loads (including non-arrayed separate
  `OpTypeSampler` combined via `OpSampledImage` into merged TEX slots), `OpImageSampleImplicitLod`,
  `OpImageSampleExplicitLod` (constant +0 Lod -> `TEX`; nonzero/dynamic float
  Lod -> `TXL` in `ra+2`; Grad -> `TEX.GRAD`), `OpImageSampleDref*` (Lod 0 ->
  `TEX`, Grad/implicit -> `TEX.GRAD`/`TEX.CUBE`; nonzero/dynamic Dref Lod ->
  native compare `TXL` for non-cube 1D/2D/2D-array/3D forms without
  Offset/MinLod with reference in `ra+3`, while Offset/MinLod and
  cube/cube-array explicit nonzero Dref Lod use synthesized compare
  `TEX.GRAD`/`TEX.CUBE`), `OpImageFetch`/`OpImage`,
  `OpVectorTimesScalar`; `MinLod` (0x80) clamps the selected LOD through the
  same per-selected-mip `TXL`/compare-`TEX.GRAD`/`TEX.CUBE` path and sets
  `CompileResult::uses_min_lod` for `shaderResourceMinLod` gating (constant or
  dynamic float operand); normalized array/cube-array layer coordinates are
  clamped in shader arithmetic before the TMU operand; the combined-image handle is the constant-bank offset
  of the 48-byte TEX descriptor the ICD fills. Arrayed layer and 3D W
  coordinates use the additive `ra+7` slot, cube direction z `ra+6`, and
  volume W derivatives the optional `rc` pair of `TEX.GRAD`; integer sampled
  images stay nearest/fetch with constant Lod 0 only (single-mip MinLod clamps to level 0);
- 8-bit stage interfaces and `shaderInt8` gating: SPIR-V `Input`/`Output`
  variables containing 8-bit integer elements (scalar/vector/array/struct/
  builtin, vertex or fragment) are rejected unconditionally with
  `VUID-RuntimeSpirv-None-10980` even when `Int8`/8-bit storage capabilities
  are declared; the front end records `uses_int8_capability` and the ICD
  requires the enabled `shaderInt8` feature at compute/graphics pipeline
  creation for legal Int8-capability shaders (captured from both
  `VkPhysicalDeviceShaderFloat16Int8Features` and
  `VkPhysicalDeviceVulkan12Features`). Existing 32/16-bit stage I/O is
  unchanged.
- image gather: `OpImageGather` (96) and `OpImageDrefGather` (97) for 2D,
  2D-array, Cube and CubeArray sampled images (float, single-mip integer, and
  D32 shadow DrefGather) lower to four TLD calls.  2D/2D-array use
  `@aurora.texture_fetch[_array][_i32]` with compiler-emitted
  floor/remainder/wrap/border/component-select and compare-op arithmetic;
  Cube/CubeArray use new compiler-internal
  `@aurora.texture_fetch[_i32]_cube[_array](desc, x, y, z, [cube_index],
  tap, component)` intrinsic calls lowered to the existing class-5 TLD opcode
  with the descriptor offset in `ra+3`, tap selector 0..3 in `ra+2`, the
  signed clamped cube index in `ra+7`, and TMU face/seam mapping (no cube
  offsets; SPIR-V/Vulkan rejects offsets on Cube).  `@aurora.texture_address_u`/
  `_v` are LDC-only descriptor queries for wrap mode and swizzle.
  `ConstOffset` (0x8) needs no capability; `Offset` (0x10) and `ConstOffsets`
  (0x20) require SPIR-V `ImageGatherExtended` (25) and set
  `CompileResult::uses_image_gather_extended` for
  `shaderImageGatherExtended` pipeline gating.  Constant offsets outside
  `[-32, 31]`, non-constant `Component`/offsets, cube offsets, 1D/3D/Rect/MS
  images, depth-mismatch gather, short Cube/CubeArray coordinates and dynamic
  sampled-image-array descriptors reject loudly;
- storage images (`OpTypeImage` sampled=2, 2D/1D/1D-array or bounded single-mip
  3D `image3D`/`uimage3D`/`iimage3D`, non-MS, texel formats
  `Rgba8`/`Rgba8ui`/`Rgba8i`/`R32ui`/`R32i`/`Rgba16f` and the bounded narrow
  formats; SPIR-V `Unknown` maps to RGBA8): `OpImageRead`, `OpImageWrite`,
  `OpImageQuerySize` (3 components for 3D), `OpImageQueryLevels`.  The handle
  is the constant-bank offset of the 32-byte storage-image descriptor
  (base/width/height/row pitch/format, 3D depth in the upper 32 bits of the
  flags word at `0x1c`); 3D coordinates use `ivec3`, add
  `z*(rowPitch*height)` with Z clamp/OOB guards, and 3D
  `OpImageTexelPointer`/atomics and descriptor arrays reject loudly.  The front end emits
  `@aurora.storage_image_load/store/dim` for RGBA8_UNORM/R32,
  `@aurora.storage_image_load/store_rgba8u32`/`_rgba8s32` for integer RGBA8
  (byte unpack/sign-extend and saturating pack), and
  `@aurora.storage_image_load/store_rgba16f` for packed binary16; the AISA
  backend clamps the coordinate into the extent and guards the access with a
  predicated `LDG`/`STG`, so an OOB or null (zero-extent) read yields zero and
  an OOB/null write is discarded.  Fixed 2..32-element and layout-bounded
  runtime-sized `image2D` arrays lower dynamic indices to the `_array`
  intrinsics, which select each descriptor field with bounded
  `LDC`+`SETP.EQ`+predicated `MOV`; an out-of-range index selects the
  zero-extent null descriptor.  `OpImageTexelPointer` (sample=0) and image
  atomics are lowered for R32_UINT (`ADD/UMIN/UMAX/AND/OR/XOR/EXCH/CAS`),
  R32_SINT (`ADD/SUB/SMIN/SMAX/AND/OR/XOR/EXCH/CAS`, `ATOM.*.S32`, result
  signedness must match the format) and scalar R32_SFLOAT (float32
  `OpAtomicExchange`/`OpAtomicLoad`/`OpAtomicStore`/`OpAtomicFAddEXT`/
  `OpAtomicFMinEXT`/`OpAtomicFMaxEXT`, lowered through `ATOM.EXCH`/CAS plus
  FPU `FADD`/`FMIN`/`FMAX` and guarded `LDG`/`STG.U32` bitcasts); Batch-15 R2
  adds `R8ui`/`R8i`/`R16ui`/`R16i`/`R16f`/`Rg16ui`/`Rg16i`/`Rg16f` narrow
  storage-only formats with predicated narrow loads and guarded 32-bit AND/OR
  atomic word RMW stores (4-byte-multiple image byte size);
  `OpImageQuerySizeLod`/`Levels`/`Samples`, narrow/RGBA8/RGBA16F and
  float16/float64/vector/sparse float atomics, mismatched signed/unsigned
  image atomics and other texel formats are rejected with a diagnostic;
- runtime descriptor arrays and dynamic offsets (G5.4.2): an
  `OpTypeRuntimeArray` descriptor variable takes its bounded length from
  `CompileOptions::binding_counts` (the pipeline-layout `descriptorCount`);
  without that entry the compiler rejects with a diagnostic naming the
  missing layout `descriptorCount`.  The runtime array compiles through the
  same bounded constant-bank slot selection as a fixed array and reports
  `BindingSlot::runtime_array = true`.  Dynamic buffer descriptor offsets are
  an ICD submit-time descriptor-base adjustment (no compiler instruction
  change); the shader sees ordinary buffer slots.
- robust buffer access / null descriptors (G5.4): with
  `CompileOptions::robust_buffer_access`, every storage-buffer access computes
  `offset <= descriptor_range && descriptor_range - offset >= access_size` from
  the constant-bank descriptor slot (or selected array element) and lowers a
  pointer `select` to a zero-load or discard-store scratch pointer loaded from
  the constant-bank ABI fields `ROBUST_NULL_LOAD_ADDR`/`ROBUST_NULL_STORE_ADDR`
  (`@aurora.buffer_range`, `@aurora.buffer_array_range`,
  `@aurora.null_load_ptr`, `@aurora.null_store_ptr`, pointer `select`).  The
  guard is all-or-nothing for scalar, 64-bit and 128-bit vector accesses and
  also masks 32/64-bit atomic results to zero when out of range; SSA live-range
  pressure stays within the existing 23-GPR budget.  Fixed 2..32 sampled-image
  descriptor arrays compute `base + index*48` in the descriptor table and
  select a trailing null descriptor for out-of-range indices; the TEX
  descriptor operand may be a register (uniform within a wave) as well as an
  immediate.  Null sampled-image descriptors are valid zero-texel descriptors
  filled by the ICD; non-uniform sampled array indexing stays rejected/faulting.
  With `CompileOptions::robust_buffer_access2`, 128-bit storage-buffer vector
  loads/stores are scalarised into four guarded 32-bit components so each OOB
  component independently reads zero/discards while in-range components
  execute (tested with a 24-byte vector descriptor range partial overlap);
  `robustImageAccess2` uses the same per-format storage-image OOB zero/discard
  guards on both backends; `VK_EXT_pipeline_robustness` adds additive
  `CompileOptions` per-class overrides (`pipeline_robustness_override`,
  `robust_storage_buffer_access[_2]`, `robust_uniform_buffer_access[_2]`) so
  ICD-resolved per-pipeline `VkPipelineRobustnessCreateInfoEXT` storage/uniform
  behaviors apply independently on RefBackend and RTL with absent-structure
  behavior unchanged;
- generic `PhysicalStorageBuffer` BDA (S6.3): in addition to scalar/vector
  physical loads/stores, the front end accepts `OpPtrAccessChain`/
  `OpInBoundsPtrAccessChain`, `OpPtrEqual`/`OpPtrNotEqual`, `OpPtrDiff`,
  pointer `OpPhi` (lowered to an i64 address phi plus `inttoptr` on the
  Physical pair), and `OpAtomic*` on 32/64-bit Physical pointers; the AISA
  backend emits `phi ptr`, pointer `icmp eq/ne`, pending-offset-aware
  `ptrtoint`/pointer compare, and `@aurora.atomic_i32/i64` with a
  null/misaligned physical guard (`BSSY`/`BSSY...CTRL.7` trap).  Misaligned
  constant offsets, unattached/non-Physical pointer conversions and BDA
  graphics pipelines remain rejected loudly;
- `InstanceIndex`, fragment-stage clip/cull distance reads, image
  ConstOffsets/Sample operands, raw cube compare+TXL,
  cube/texel-buffer/multisampled `OpImageFetch` Lod and multi-mip use of
  non-legacy single-mip integer formats, unsupported offset/projection
  shapes, the remaining
  deferred 64-bit forms (saturating and 128-bit results, unstructured i64 CFG,
  16-byte atomics and vector 64-bit memory), shared/constant 128-bit memory,
  64-bit vector ops and lane-varying `OpSwitch` remain **rejected** with a
  diagnostic.  **G6.6r** explicit-Grad/nonzero-Lod lowering was added for 3D
  volumes and the 2D/array/cube forms; GLSL 450 still has no
  `sampler3DShadow` spelling (SPIR-V Dref 3D is covered by tests).

### Subgroup operations (wave32 compute)

The bounded subgroup surface maps one 32-lane AISA wave to one SPIR-V
subgroup.  A workgroup's local invocations are linearised in x-fastest order:
the wave index is `S2R %warpgid` (`SubgroupId`), the lane within the wave is
`S2R %laneid` (`SubgroupLocalInvocationId`), `SubgroupSize` and
`SubgroupMaxSize` are 32, and `NumSubgroups` is computed at run time as
`ceil(NTID.x * NTID.y * NTID.z / 32)`.  A partial last wave (for example a
48-thread workgroup has one full 32-lane wave and one 16-lane wave) still
reports subgroup size 32; its active lane mask limits every operation.  The
`SubgroupEq/Ge/Gt/Le/LtMask` builtins are `uvec4` values derived from the
current lane id with word 0 holding the 32 lane bits and words 1..3 zero.

All subgroup work is currently compute-only (graphics-stage subgroup use is
rejected loudly) and every operation requires SPIR-V `Scope = Subgroup(3)`.
Lowering uses existing AISA v1/v2 primitives without new ISA encodings:

| SPIR-V | AISA lowering |
|---|---|
| `Elect` | `S2R %laneid`, `S2R %lanemask`, `BREV`+`CLZ` (lowest active lane), `SETP.EQ` |
| `All`, `Any` | predicate from bool bits, `VOTE.ALL` / `VOTE.ANY`, consumed as `i1` |
| `AllEqual` (int/uint/bool) | `MATCH.ANY` over the active mask compared with `S2R %lanemask` |
| `AllEqual` (float32) | `SHFL.IDX` broadcast-first of the lowest active lane, `FSETP.EQ`, `VOTE.ALL` |
| `Ballot` | `VOTE.BALLOT` returns word 0; words 1..3 are constant zero (wave32) |
| `InverseBallot`, `BallotBitExtract`, `BallotBitCount`, `BallotFindLSB/MSB` | integer shifts/masks, `POPC`, `CLZ`/`BREV`/`CTZ` and component selects over the four ballot words |
| `Broadcast`, `Shuffle` | `SHFL.IDX` with a register source id (dynamic ids supported) |
| `ShuffleXor`, `ShuffleUp`, `ShuffleDown` | `SHFL.XOR`, `SHFL.UP`, `SHFL.DOWN` |
| `BroadcastFirst` | `SHFL.IDX` from `ctz(S2R %lanemask)` |
| `QuadBroadcast`, `QuadSwap` | `SHFL.IDX` from `(lane & ~3) \| (id & 3)`; `SHFL.XOR` with 1/2/3 horizontal/vertical/diagonal |
| `IAdd`, `SMin`, `SMax`, `UMin`, `UMax`, `BitwiseAnd/Or/Xor` reductions | `REDUX.ADD/MIN/MAX/AND/OR/XOR` into `URd` then `MOV`; unsigned min/max XOR the sign bit around signed `REDUX` |
| `LogicalAnd/Or/Xor` reductions | the same `REDUX` bitwise selectors on 0/1 bool lanes |
| `IMul`, `FAdd`, `FMul`, `FMin`, `FMax` reductions and all `InclusiveScan`/`ExclusiveScan` forms | bounded 32-step `SHFL.IDX` walk over the active mask (and a lane-prefix mask for scans) combining with `IMUL`/`FADD`/`FMUL`/`FMIN`/`FMAX` or the bitwise/integer ALU op under a per-lane predicate; inactive lanes never enter the result |

`VOTE.*`, `SHFL.*`, `MATCH.ANY` and `REDUX.*` operate on the current
active/path mask, so inside a `BSSY`/`BSYNC` divergent branch the active mask is
the branch path's mask.  This matches the AISA active-mask contract; the
compiler emits `VOTE.BALLOT` for `OpGroupNonUniformBallot` (the raw
`BALLOT.SYNC` instruction remains the convergent primitive and is covered by
the G3.3b tests).  Shuffle operations with an inactive or out-of-range source
lane return the issuing lane's own value, matching the existing AISA `SHFL`
rule.  The Vulkan properties advertise `BASIC`, `VOTE`, `ARITHMETIC`, `BALLOT`,
`SHUFFLE`, `SHUFFLE_RELATIVE` and `QUAD` for the compute stage at subgroup size
32, with dynamic broadcast ids enabled and quad operations not claimed in all
stages.

`VK_KHR_shader_subgroup_uniform_control_flow` (spec 1, Vulkan 1.1 dependency)
is advertised with `shaderSubgroupUniformControlFlow`; the front end accepts
`SPV_KHR_subgroup_uniform_control_flow` and execution mode
`SubgroupUniformControlFlowKHR` (4421) on compute entry points (SPIR-V 1.3+,
`Shader` capability, extension declaration present, no extra operands,
duplicate/non-entry/`OpExecutionModeId` rejected), records
`CompileResult::uses_subgroup_uniform_control_flow`, and compute pipeline
creation gates on the enabled feature (`VK_ERROR_FEATURE_NOT_PRESENT`
otherwise).  The mode is a declaration/feature requirement and leaves AISA
words byte-identical to the same shader without it; vertex/fragment use is
rejected per VUID 06379 (compute-only `subgroupSupportedStages`).

`VK_KHR_shader_maximal_reconvergence` (spec 1, Vulkan 1.1 dependency) is
advertised with `shaderMaximalReconvergence`; the front end accepts
`SPV_KHR_maximal_reconvergence` and execution mode `MaximallyReconvergesKHR`
(6023) on compute entry points (`Shader` capability, extension declaration,
no extra operands, duplicate mode/non-entry/`OpExecutionModeId` rejected) and
enforces the structured-CFG restrictions on multiple unique predecessors and
`OpBranchConditional` labels. It records
`CompileResult::uses_maximal_reconvergence`, compute pipeline creation gates
on the enabled feature, and AISA words remain byte-identical to the same
shader without the mode; the existing structured divergence lowering
(`BSSY`/`BSYNC`/`PBREAK`) provides the bounded reconvergent execution on both
backends. Vertex/fragment use, divergent `OpSwitch`, unsupported divergent
loop/continue shapes, unstructured/irreducible CFG and >8 nested regions are
rejected loudly.

`VK_KHR_shader_expect_assume` (spec 1, properties2/1.1 dependency) is
advertised with `shaderExpectAssume`; the front end accepts
`SPV_KHR_expect_assume`, capability `ExpectAssumeKHR` (5629), and the hint
instructions `OpAssumeTrueKHR` (5630) and `OpExpectKHR` (5631) with
extension/capability, result/operand type, arity and placement validation.
`OpExpectKHR` lowers to an identity copy of its `Value` operand and
`OpAssumeTrueKHR` is ignored as a non-observable hint, leaving AISA words
byte-identical to the same shader without the hints. The compiler records
`CompileResult::uses_shader_expect_assume` and
`CompileResult::uses_shader_expect_assume_extension`; pipeline creation gates
the extension declaration on the enabled extension and the capability on the
enabled feature. The hints are not consumed by LLVM optimization.

`VK_EXT_image_view_min_lod` adds per-binding
`BindingSlot::uses_image_fetch`/`uses_image_gather` metadata (no AISA change)
so the ICD rejects fetch/gather bindings whose view `minLodInteger` exceeds
`baseMipLevel` loudly while ordinary sampling folds the view clamp into the
existing descriptor `[minLod,maxLod]` fields.

`VK_KHR_workgroup_memory_explicit_layout` (spec 1, properties2/1.1
dependency) supports SPIR-V 1.4+ `SPV_KHR_workgroup_memory_explicit_layout`
with `WorkgroupMemoryExplicitLayoutKHR` (4428) and explicit Workgroup `Block`
layout (`Offset`/`ArrayStride`/`MatrixStride`), validating alignment, stride
minimums, overlap/tail-padding, scalar-vs-relaxed layout selection,
all-or-none Workgroup Block interface variables and `Aliased` multi-block
storage. Explicit Blocks alias at shared-memory offset 0 sized to the largest
block and lower through the existing AISA `LDS`/`STS` path; legacy Workgroup
allocation and AISA words are unchanged. `workgroupMemoryExplicitLayout8BitAccess`/
`workgroupMemoryExplicitLayout16BitAccess` remain false and their
capabilities/members reject loudly, as do runtime arrays, arrays of Blocks
and `OpPtrAccessChain` on Workgroup pointers.

`VK_EXT_shader_replicated_composites` (spec 1, properties2/1.1 dependency) is
accepted with `SPV_EXT_replicated_composites` capability
`ReplicatedCompositesEXT` (6024) and replicate instructions 4461/4462/4463.
The front end validates four-word `Result Type/Result/Value` layout,
homogeneous composite operand type identity, constant-class requirements
(non-specialization constant or `OpUndef` for constants; specialization
constant/constant/`OpUndef` for spec constants), ID bounds/order/duplicates,
and pipeline extension/feature gating. Supported forms expand to ordinary
composite/constant construction with AISA byte-identical to equivalent
ordinary shaders; empty structs, zero-length arrays, non-basic matrix types and
>4096-scalar expansions reject loudly, and composite specialization
constants decorated `SpecId` remain rejected under the existing bounded
specialization policy.

Clustered/partitioned subgroup operations (`OpCapability
GroupNonUniformClustered`, `ClusteredReduce`, partitioned forms), non-Subgroup
scopes, subgroup use in vertex/fragment shaders, and 64-bit subgroup
reductions or shuffles (core `shaderInt64` alone does not extend subgroup
values) are rejected with explicit diagnostics rather than partially lowered.
S6.5 adds bounded signed/unsigned 8-bit and 16-bit result typing for the
existing integer subgroup helpers: the operation runs on the 32-bit lane
value and the result is truncated or sign/zero-extended to the SPIR-V result
width (`subgroup_ext16.comp` exercises reductions, scans, broadcasts,
shuffles and quad swaps over `int16`/`uint16`/`int8`/`uint8` storage values).
The ICD still does not advertise `VK_KHR_shader_subgroup_extended_types`; the
bounded support is a compiler/host contract and a 64-bit subgroup request is
still diagnosed with the 32-bit limit.

### Matrices, helper functions and the scalar GPR budget

Matrix lowering is deliberately shape-preserving but scalar underneath: a
`mat4` value is 16 float SSA values stored column-major, so
`OpMatrixTimesVector` becomes four dot-product chains of `fmul`/`fadd`.
`OpMatrixTimesMatrix` expands the same way over the inner dimension.  This
keeps uniformity/divergence analysis unchanged and runs on both backends, but
the AISA liveness allocator has a hard R1–R23 budget and there is no spill.
The peak live set therefore bounds the matrix shapes a shader may hold at
once: `mat4 * vec4` (16 + 4 elements), `vec4 * mat4`, `mat3 * mat3`
(9 + 9), `transpose(mat4)` and `matrix * scalar` fit.  Half-precision
`matrix * matrix` at `mat4 * mat4` (32 scalarised half inputs) also fits now
by converting operands lazily per dot-product use and folding packed-word
extraction directly into low/high `f16_to_f32` calls.  A full fp32
`mat4 * mat4` with all 32 widened elements live still exceeds the scalar
budget and is rejected by the register allocator rather than silently
spilled.  Write each result to memory before computing the next one when a
shader needs several large fp32 matrices.  Function local matrices/vectors
are promoted by `sroa`+`mem2reg`; helper pointer parameters are passed through
temporary contiguous allocas that the same passes remove.  The backend keeps
this budget as tight as it can without spilling: constant-offset GEP SSA
values alias their base pointer pair through reference counts, i32->i64
extensions used only as GEP indices stay a single low-word register, scalar
select/binary/trunc dying operands and merge-phi destinations coalesce under
pressure, loop/cross-loop pinned values stay live until the owning loop exits,
helper shader blocks use a short-window pure-expression cache, half
conversions run as exact backend integer-ALU sequences in R24–R29 scratch (no
post-opt SSA expansion and no F2F word), a conservative straight-line block
scheduler reorders only pure non-trapping half-heavy ops while preserving all
fixed memory/side-effect order and keeps conversion/packing chains adjacent to
their wide-load producer so one aligned four-register window dies before the
next load, and half matrix operations use lazy per-use conversion, interleaved
dot products, shape-aware loop order and packed subword extraction folding.
Adjacent 16-bit storage vector/matrix elements that are 4-byte aligned are
emitted as packed 32-bit stores when robust buffer guards are not active (the
guarded path keeps per-element scalar stores).  In straight-line high-pressure
blocks, an insertelement chain that feeds an aligned `<4 x float>`/`<4 x i32>`
store from a plain descriptor-backed pointer is folded into four scalar
stores, avoiding an extra aligned four-register window while low-pressure
vector stores keep `STG.128`.  Dying 64-bit register pairs are coalesced into
i64 results (`try_borrow_dying_pair`), and straight-line blocks with at least
four i64 loads and an i64 shift run the pressure scheduler using width-aware
result weights and i32-only pack-chain weights; this closes the vec4
i16-modulo and signed/unsigned vec4 i64 shift pressure cases.  Graphics
`@aurora.stage_in`/`@aurora.stage_out` calls are declared `readnone nounwind
willreturn`, and private scalar `@aurora.stage_in` load chains are sunk to their
single later use block so pass-through varyings do not occupy GPRs across long
loop/matrix regions; this closes the remaining 26-case graphics float16/struct
and i16-modulo/i64-shift pressure subset without changing values or fixed
memory order. 64-bit subgroup shuffles lower through `@aurora.subgroup_shfl64`
(two backend `SHFL.IDX` words from the reserved scratch window), avoiding
zext/shl/or SSA temporaries under pressure and reducing `subgroup_rotate.comp`
to 478 AISA words.  Loop-carried merge phis that feed a loop-header phi
through an intermediate latch share the header register pair (including
2-register i64 phis) when the header value has no uses other than that merge
phi; the merge phi may still carry extra loop-body uses.  When a first
lowering attempt still exceeds R1-R23, the backend retries once with
pressure-relief rematerialization of self-contained read-only load chains
into each dominated use block before its first use, only when no memory
clobber can execute on any CFG path from the load to that use.  This closes
the loop/switch clustered i64/u64 vec3/vec4 subgroup-rotate pressure shape
without changing ordinary successful shaders; a retry that still exceeds the
budget preserves the original loud 23-GPR reject.  The same retry path can
also sink plain single-use loads and their private constant-offset GEP chains
to a later disjoint-address-space store consumer (e.g. descriptor/global to
workgroup/shared) when no clobber intervenes; same-space or clobbered cases
still take the loud reject.  The 1,279-case
compute probe and 2,431-case
graphics 16-bit-storage probe now have zero supported-case failures after
these reductions (1,166 Pass / 113 NotSupported and 706 Pass / 1,725
NotSupported respectively); the NotSupported cases are Float64 or
unadvertised optional extension/format gates.  The 23-GPR limit remains a
hard compile-time bound for larger scalar live sets with no silent spill.

Helper-function calls disappear before the AISA backend.  The front end emits
real LLVM calls (so the SPIR-V control flow, including helper loops and
branches, is preserved), marks every helper `internal` + `alwaysinline`, and
the pipeline runs `always-inline,globaldce` ahead of `sroa,mem2reg`.  If a
future pass leaves a call or an alloca behind, the AISA backend fails loudly
instead of miscompiling.

**64-bit integer ALU (bounded slice).**  AISA v2 defines the 64-bit integer
ALU slice in `docs/16-aisa-v2.md` §9.9 and the RTL `SIMTCore` implements the
same v1 class-0 words (`IMAD.WIDE`, `IADD64`, `ISUB64`, `SETP.EQ64`) and
class-7 opcodes (`LEA.64`, `AND64..MOV64`, `NEG64`/`NOT64`, and op-31
`MUL64`/`DIV64`/`REM64`/`MIN64`/`MAX64` plus class-7 immediate forms).  The
LLVM backend lowers 64-bit `add`/`sub`/`mul`/`udiv`/`sdiv`/`urem`/`srem`
(and `OpSMod` via `srem` + correction), bitwise/`shl`/`lshr`/`ashr`,
signed/unsigned `icmp`, `select`, `sext`/`zext`/`trunc`, `OpSNegate`/`OpNot`
and bounded structured 64-bit `phi`/loops on aligned register pairs
(`int64_alu` and `int64_wide` vectors), plus narrow-address scalar 64-bit
global memory loads/stores (`int64_mem` vector: `uint64_t`/`int64_t`
storage-buffer `LDG.U64`/`STG.U64`, dynamic and constant indices, divergent
branch, non-atomic two-word little-endian split), the G2.9 64-bit shared
memory path (`int64_shared`: dynamic-index `LDS.64`/`STS.64` with
divergence/barrier).  G2.9b adds all-selector 64-bit global/shared atomics
(`atomic64`/`atomic64_breadth`: `ATOM`/`RED`/`ATOMS` `.U64`, `.S64` signed
MIN/MAX, little-endian pair old values).  G2.10 adds bounded 128-bit vector
global memory: whole `<4 x i32>`/`<4 x float>` storage-buffer loads/stores
lower to `LDG.128`/`STG.128` (even four-register windows, little-endian
four-word split/merge, dynamic/constant indices, predication/divergence;
`vec128_mem` runs on RefBackend and RTL `SimBackend`), while shared/constant
128-bit forms, statically misaligned offsets and 16-byte atomics reject/fault
loudly.  The emitted sequence stays inside the RTL narrow-address subset; the
64-bit multiply/divide/remainder ops execute on the RTL bounded fixed-64-cycle
iterative unit.  Still rejected with a diagnostic: saturating and 128-bit
results, 16-byte atomics, shared/constant 128-bit memory, scoped class-7 RTL
forms and unstructured/irreducible 64-bit control flow.  The Vulkan ICD does
advertise `shaderInt64` for the completed bounded scalar 64-bit surface
(compute/vertex/fragment, 32-bit stage I/O): bitfield/reverse/count,
carry/borrow, extended multiply, saturating min/max/abs/sign/clamp, find-bit,
rotate, exact i64<->f32 conversions, 64-bit push constants and `u64vec2`
std430.  64-bit graphics stage I/O, `Float64` conversions, vector `OpPhi` and
64-bit `OpSwitch` reject loudly.

Explicitly rejected with a diagnostic (no partial lowering):

- SPIR-V capabilities outside the shader subset (e.g. `Kernel`);
- atomics outside the supported forms: `OpAtomicFlag*`, 8/16-bit widths,
  16-byte widths and floating-point atomics other than scalar binary32
  (float16/float64/vector/sparse, unsupported float capabilities; 32/64-bit
  `ATOM`/`ATOMS`/`RED` cover integer RMW selectors plus
  `OpAtomicLoad`/`Store`/`IIncrement`/`IDecrement`/weak CAS, and scalar
  float32 load/store/exchange/add/min/max lower through CAS/EXCH + FPU);
- specialization-constant `OpExecutionModeId` and `OpSpecConstantOp` outside
  scalar bool/32/64-bit-int folded ops, mipmapped sampling, storage-image
  atomics beyond R32_UINT/R32_SINT/R32_SFLOAT and storage-image formats outside
  the seventeen-format matrix, lane-varying `OpSwitch`, and the
  deferred 64-bit forms listed above
  (saturating/128-bit results, 16-byte atomics, 64-bit graphics stage I/O,
  `Float64` conversions, vector `OpPhi`, unstructured i64 CFG);
  32-bit integer division/remainder also remains rejected (only the bounded
  64-bit slice has divide/remainder AISA ops);
- subgroup clustered/partitioned operations (`GroupNonUniformClustered`,
  `ClusteredReduce`, partitioned forms), non-Subgroup scopes, subgroup
  operations/builtins in vertex/fragment stages, and 64-bit subgroup
  reductions or shuffles (the 8/16-bit result-type subset is implemented and
  `VK_KHR_shader_subgroup_extended_types` is advertised for it; 64-bit forms
  still reject loudly);
- GLSL.std.450 instructions outside the common subset above (transcendentals,
  rounding modes, mix/step, pack/unpack, frexp/ldexp);
- a fragment derivative whose operand is not a direct fragment input (for
  example `dFdx(v + 1.0)`), a derivative of a flat/integer input, or a
  derivative of a location beyond the two the rasterizer interpolates;
- non-uniform branches whose CFG has no structured reconvergence block
  (irreducible or multi-entry loops, or divergent arms with no common merge).
  `CompileOptions::reject_non_uniform_branches` is a deprecated compatibility
  knob: it no longer rejects the supported structured path, and truly
  unstructured divergent CFG fails in the AISA backend either way;
- 8/16-bit workgroup or graphics-stage storage, vector `OpPhi`.

### In-instruction cache-policy metadata (S5.3, opt-in RTL profile)

The front-end recognizes the clean-room module metadata declaration
`OpSourceExtension "AURORA.cache_policy=<mode>"` where mode is `inherit`
(0), `default` (1), `evict_first` (2), `no_allocate` (3) or the numeric
spelling `0..3`. Unknown spellings carrying the `AURORA.cache_policy=` prefix,
reserved values `4..7`, malformed numbers and conflicting declarations reject
loudly. An absent declaration leaves every emitted instruction word
unchanged (sideband 0/inherit). The front-end emits a module-level
`@aurora.cache_policy(i32 N)` marker; the AISA backend validates it (also
rejecting reserved values on raw IR) and writes the 3-bit policy into the
in-instruction sideband of emitted class-2 non-atomic global `LDG/STG/LD/ST`
(`rc[2:0]`, `rc[4:3]=0`) and class-5 `TEX/TLD/TXL/TEX.GRAD/TEX.CUBE`
(`{sat,absA,negA}`, `{absB,negB}=0`). RTL features
`AuroraConfig.shaderCachePolicy` (`AURORA_MEMFABRIC=1`) validate those fields
and forward the policy through LSU/L1D and TMU/texture-cache requests into
`AuroraMemReq.cachePolicy`; reserved encodings fault loudly (code 1). The
default compiler/RTL path is unchanged and ignores the sideband bits. This is
a bounded module-level metadata path, not per-instruction SPIR-V decoration
or vendor cache-operator encoding. Evidence: `llvm_compiler`
(`test_cache_policy_metadata`) and `tests/run_memfabric_sim.py`; models in
`tests/test_memfabric_model.py`.

## Front-end choice: in-tree parser, not SPIRV-LLVM-Translator

The task originally preferred SPIRV-LLVM-Translator.  It is **not used**:
the prebuilt LLVM tarball ships no translator tool, and linking the translator
would make the driver link LLVM libraries and consume the translator's
vector/address-space IR (`<4 x float>`, SPIR-V address spaces, `llvm.spv.*`
intrinsics), which the AISA backend would then have to normalise back to a
scalar Aurora ABI anyway.  The in-tree front-end emits that scalar ABI
directly, keeps the pipeline to a single external `opt` binary, and is covered
by the category tests above.  Revisit this when the shader set grows beyond the
current, bounded opcode list (storage images/mipmapped sampling/matrices/
the bounded 64-bit integer slice).

## Tests and evidence

```sh
cmake -S sw/vulkan -B build/vulkan -DAURORA_LLVM_DIR="$PWD/.tools/llvm"
cmake --build build/vulkan -j
ctest --test-dir build/vulkan --output-on-failure        # 270 configured entries / 161 SKIP_RETURN_CODE rows
```

- `llvm_compiler` (`tests/test_llvm_compiler.cpp`): compiles vecadd, SAXPY,
  shared_rotate, all six graphics stages and the divergence vectors; checks
  pipeline artifacts (`@aurora.buffer`, `mem2reg`, `@aurora.stage_in`,
  `@aurora.dot_i8`), metadata (local size, bindings,
  `GraphicsInfo`, `smem_bytes`), and executes vecadd/SAXPY on `RefBackend`
  with 1024/1024 correct elements.  Recorded on this revision: vecadd 42 AISA
  words / 1312 warp instructions; SAXPY 60 words / 4288; divergent nested
  if/else 66 words; per-lane `PBREAK` loop 53 words; divergent-constant phi
  60 words; restructured guard+loop 32 words.
- G2 subgroup lowering: `subgroup_vote.spv` (vote/ballot/ballot bits/subgroup
  builtins and masks), `subgroup_arith.spv` (32-bit signed/unsigned/bitwise/
  multiplicative/logical reductions and inclusive/exclusive scans),
  `subgroup_float.spv` (float reductions/scans/allEqual and uint/float
  shuffles/quad swaps), `subgroup_shuffle.spv` (uint/vector broadcasts,
  shuffles and quad swaps), `subgroup_divergent.spv` (two disjoint structured
  branch paths with active-mask vote/ballot/reduction/elect/broadcastFirst and
  inactive-source shuffle), `subgroup_workgroup48.spv` (two waves, second
  partial) and `subgroup_workgroup128.spv` (four independent waves) are
  compiled through the LLVM pipeline and compared word-for-word against the
  CPU model on RefBackend.  `subgroup_clustered.spv`, `subgroup_bad_i64.spv`
  and `subgroup_graphics.spv` are rejected loudly.  The raw AISA
  `BALLOT.SYNC`/`MATCH.ANY`/`REDUX`/`MOV UR`/`SHFL.XOR` path is also checked
  on RefBackend, and `test_sim_backend` runs the same compiled subgroup kernels
  on the RTL `SimBackend`, comparing every output word with RefBackend (a
  partial second wave is exercised at block 48; the fast RTL model has two
  resident warps, so the block-128 RefBackend/CPU test is not run on the fast
  model — the wide 4-warp model can execute it);
- G5.x scalar 64-bit integer breadth: `int64_ops.spv` (722 AISA words,
  directed + 4 random 32-lane batches) exercises unsigned/signed min/max/
  clamp, `SAbs`, `bitCount`/`findLSB`/`findMSB`, rotate idioms, exact
  i64<->f32 conversions (rounding/saturation/NaN boundaries), 64-bit push
  constants and `u64vec2` local operations; `int64_vec.spv` (57 words)
  checks the std430 `u64vec2` 16-byte stride and component operations;
  `int64_extended` is a raw SPIR-V module covering `OpIAddCarry`/
  `OpISubBorrow`/`OpUMulExtended`/`OpSMulExtended`/`OpBitField*`/
  `OpBitReverse`/`OpBitCount`; `int64_push.vert` (178 warp instructions)
  and `int64_push.frag` (166) execute 64-bit push-constant arithmetic and
  rotate/compare/select on 64/64 staging records against RefBackend and the
  RTL `SimBackend`.  Negative matrix: 64-bit graphics stage I/O
  (`int64_stage_bad.frag`), `Float64` conversions (`int64_fp64_bad.comp`)
  and 64-bit `OpSwitch` selectors reject loudly.  The extension feature test
  checks `shaderInt64` through both the core and `Features2` queries and device
  creation.
- G5 general-compute storage images: `storage_image.spv` (16×16 RGBA8,
  `imageLoad`/`imageStore`/`imageSize`) copies one image to another and
  `test_llvm_compiler` compares every byte on RefBackend; a 3×3 grid over a
  16×16 image proves OOB writes are discarded, and `storage_image_robust.spv`
  proves an OOB read returns zero.  `storage_image_bad_format.spv` (rgba32f)
  is rejected with a diagnostic naming the format and RGBA8.  The ICD
  `storage_images` test runs the same kernel through
  `VK_DESCRIPTOR_TYPE_STORAGE_IMAGE` and `vkCmdCopyImageToBuffer`, and the RTL
  `storage_images_rtl` row executes it on `aurora_sim` (1-D 64×1 workgroup,
  2025 cycles, exact bytes).
- G5.4 robust access/null descriptors and image descriptor arrays:
  `robust_descriptor.spv` (dynamic 2-element storage-buffer array, scalar +
  128-bit vector + 32-bit atomic, OOB/null reads/writes) compiles to 645 AISA
  words with the robust guard and 204 without it; `image_arrays.spv` (2-element
  sampled array, per-lane non-uniform storage-image arrays, null descriptors
  and variable-count storage image array) compiles to 1,051 robust words.
  `spirv_compiler` verifies metadata and runs the robust shader on RefBackend
  (in-range, null and OOB cases exact), `llvm_compiler`/`sim_backend_unit`
  cover the direct backend path, and `robust_descriptor_host`/
  `robust_descriptor_rtl` execute exact byte/word checks through the ICD on
  RefBackend and RTL.  Runtime/sampler image arrays and 1-element image arrays
  reject loudly.
- Batch-13 G5 closure (S6.1/S6.3/S6.4/S6.5) host evidence:
  `storage_image_rgba8_uint.comp`/`storage_image_rgba8_sint.comp` plus the
  converted `storage_image_r32sint_atomic.comp` compile and execute on the
  RefBackend/RTL (`test_storage_images` prints six format lines including
  `RGBA8_UINT`/`RGBA8_SINT` packed component exact and `R32_SINT` signed
  atomics exact; `test_llvm_compiler` prints
  `storage images/LLVM: RGBA8 + RGBA8_UINT/SINT + R32_UINT + R32_SINT +
  RGBA16F load/store/atomics + negatives`); `bda_graphs.comp`
  (`BDA graph loop/pointer phi exact`), `bda_atomics.comp`
  (`BDA atomic/barrier exact`) and `bda_ptr_ops.spvasm`
  (`BDA pointer ops (compare/diff/PtrAccessChain) exact`) pass in
  `test_bda` and produce a byte-exact 612-byte RefBackend/RTL dump;
  `test_robust_descriptor` adds `robustBufferAccess2: partial 128-bit vector
  exact` and `robustImageAccess2: OOB zero/discard exact` (host and RTL
  byte-identical 852-word dump); `subgroup_ext16/LLVM` reports 248 AISA
  words / 248 instructions exact; `test_graphics` `AURORA_VK_STATE_BREADTH=1`
  passes bounded dynamic state, multi-draw host arrays, format/limit/feature
  queries and unsupported extension/dynamic-state rejection (`state_breadth:
  dynamic state + multi-draw + queries PASS`).  The ICD extension test reports
  `robustness2 nullDescriptor + robustBufferAccess2/robustImageAccess2
  advertised` and accepts them only with `VK_EXT_robustness2`.
- G5 general-compute atomics: `atomic.spv` (2 workgroups × 64 threads) runs
  13 concurrent atomics per invocation over three storage buffers plus
  workgroup memory; the test
  checks final values and every returned old value for ADD/MIN/MAX/AND/OR/XOR/
  EXCHANGE/CAS and signed/unsigned MIN/MAX.  RefBackend: 245 AISA words,
  13 `ATOM`/`ATOMS` words, 980 warp instructions.  `test_sim_backend` runs the same
  kernel on the RTL model: **PASS**, 20,457 cycles, 2×64 threads.  A
  hand-built SPIR-V module exercises `OpAtomicISub` (no GLSL spelling) on
  RefBackend, and negative cases reject unsupported 64-bit atomic widths
  (16-byte), malformed signed modifiers, unknown selectors, QueueFamily scope,
  volatile semantics and misaligned addresses; `atomic64.spv` covers the
  bounded 64-bit global ADD/EXCH/CAS forms and `atomic64_breadth.spv` covers
  all eight global/shared selectors with signed/unsigned MIN/MAX and shared
  contention on RefBackend and RTL.
- G2.4b divergence differential: `divergent_nested.spv` (nested per-lane
  if/else, branches kept by side-effecting stores), `divergent_loop.spv`
  (per-lane trip count plus data-dependent break) and `divergent_phi.spv`
  (both phi operands are warp-uniform constants but arrive on different
  divergent edges) are compiled through the LLVM pipeline, checked for
  `BSSY`/`BSYNC`/`PBREAK`, then run on RefBackend and compared lane-by-lane
  against the CPU formula (and a hand-written AISA kernel for the first two).
  `test_sim_backend` runs the same shaders recompiled for the RTL backend's
  `narrow_addresses=true` address lowering on the `aurora_sim` model and
  checks all 32 lanes again.  `guard_loop.spv` must be rejected with a
  preheader diagnostic; `guard_loop_restructured.spv` is the supported positive
  shape.  `divergence_structure` feeds the emitted words of all of these to the
  reference Python `assembler.validate_divergence`.
- The C++ tests also cover deterministic raw-IR phi reproducers (sequential
  merge, loop-exit escape, and break-exit control dependence), the
  conditional-guard loop rejection, an irreducible SCC, and compile-time depth
  (8 nested loops accepted, 9 rejected).
- `spirv_compiler` (`test_compiler`): vecadd, SAXPY (including
  `spirv-opt -O` `OpPhi`), shared_rotate — all values checked
  against the CPU reference; the legacy strict-divergence option now accepts
  the structured vecadd guard and checks its `BSSY`.
- `graphics_pipeline` (`test_graphics`): triangle and depth-tested graphics
  through the ICD; `demo_triangle`, `demo_cube` validate PNG colours/coverage.
  The same test now paints a `discard`/`FragCoord` split (left half killed,
  right half red), both `gl_FrontFacing` polarities (CCW blue / CW red), and a
  flat integer varying (left tag 0 red, right tag 3 green).
- `graphics_breadth_sim` runs those three pixel checks through the ICD's RTL
  path (`AURORA_VK_BACKEND=sim`, fragment shader + ROP in `aurora_sim`).
- `llvm_compiler` also compiles and runs `glsl_math.spv` (clamp/min/max/sqrt/
  abs/floor/ceil/trunc/fract), `glsl_int.spv` (SAbs + signed clamp) and
  `switch.spv` (uniform `OpSwitch`, six workgroups) on RefBackend;
  `sim_backend_unit` repeats the RTL-compatible GLSL/int/switch kernels with
  `narrow_addresses=true` on `aurora_sim`.
- `demo_vecadd`, `demo_saxpy`, `api_trace`,
  `llvm_extensions`, `icd_lifetime`, `loader_enumeration`, `aisa_encoding`,
  `spirv2aisa_cli`, `spirv2aisa_rejects_unsupported`.
- RTL: `demo_vecadd_sim`, `demo_saxpy_sim`, `sim_backend_unit` run the same
  shaders on the Verilator model.  They are compiled separately with
  `CompileOptions::narrow_addresses = true` (the RTL backend has no
  `IMAD.WIDE`), so they are not the same 64-bit-addressing words as the
  RefBackend vectors.

G2.4 evidence run (commands and results recorded together):
`ctest --test-dir build/vulkan --output-on-failure` with `AURORA_SIM` set is
**31/31 pass** in the previous revision; this increment's host run is
**24/24 pass** (`ctest -E 'sim|rtl'`) and the targeted RTL rows are
`demo_vecadd_sim` 24.3 s, `demo_saxpy_sim` 43.7 s, `demo_matmul_sim` 44.4 s,
`sim_backend_unit` 109.5 s, `storage_images_rtl` 5.7 s, `demo_triangle_rtl`
187.8 s, `demo_cube_rtl` 532.0 s, `demo_textured_cube_rtl` 667.5 s and
`graphics_breadth_sim` 679.0 s, all pass; this increment adds `storage_images`
(host) and `storage_images_rtl` (2,025 cycles, exact bytes).
`PYTHONPATH=sw python3 -m unittest discover -s tests` was **457 tests OK,
5 skipped** at that historical G2.4 snapshot (current authority: **1,252
tests / 5 skipped OK** and non-legacy **1,223** in `docs/06` §13);
`tests/run_g3_sim.py` passes the mask-stack RTL slice.  On the
compiler test the differential vectors report nested if/else 66 AISA words and
the per-lane `PBREAK` loop 53 words, all 32/32 lanes matching.

Graphics-breadth evidence (this increment): `llvm_compiler` reports
`glsl_math` 82 AISA words / 82 warp instructions, `glsl_int` 28 words, and
`switch` 49 words / 6 workgroups, all values matching the CPU formula.
`sim_backend_unit` runs `glsl_math_rtl` (1001 cycles), `glsl_int` (1001) and
`switch` (2025) on the RTL model.  `graphics_breadth_sim` reports the discard
draw keeping 676 right-half pixels and killing all 2048 left-half pixels,
FrontFacing CCW/CW, and flat varying red=459/green=459 on the RTL.
`FSqrt` executes on RefBackend but the current RTL FPU model reports it as
unsupported, so the RTL math vector omits sqrt; the RTL FPU gap is deferred.

Matrix/helper/specialization-constant evidence (this increment):
`llvm_compiler` reports `matrix_ops` 467 AISA words / 467 warp instructions
(the full `mat4`/`mat3` differential: transpose, matrix*vector,
vector*matrix, `mat3*mat3`, matrix*scalar, std430 stride-16 `mat3` loads and
element access; lower than the earlier 771-word snapshot after
pointer-alias/select/liveness pressure reductions), `helper_functions` 101
words / 138 instructions (scalar,
vector and matrix helpers, nested call, loop helper; `always-inline` leaves
only `@main` and SROA removes every alloca) and `spec_const` 33 words.  The
vertex-stage `mat_transform.vert` compiles a push-constant `mat3 * vec3`
through the staging ABI (92 words; 184 RefBackend warp instructions for 64
vertex records).  `sim_backend_unit` executes the same
three compute kernels on the RTL model (the G2.5 snapshot before the later
local lowering-pressure reductions measured `matrix_ops` 22,505 cycles,
`helper_functions` 1,001 cycles and `spec_const` 1,001 cycles; this
compiler-only batch re-ran the host/RefBackend differentials and default RTL
contracts, not that full RTL matrix benchmark), with every differential value
matching the CPU reference; the vertex stage runs on the RTL too (64 staging
records, 5,097 cycles).

Batch-15 residual G5 evidence: `g5_residual_host` / `g5_residual_rtl`
compile and execute `uniform_block.comp`/`uniform_robust.comp`,
`storage_residual.comp`, `push_constants.comp`, `subgroup_ext16.comp`,
`spec_const_op.comp` and their negative SPIR-V modules; RefBackend and RTL
dumps are byte-identical (6208 bytes, 0 differences, eight 32-lane RTL
dispatches at 1001/1001/20457/2025/3049/1001/1001/2025 cycles).  `llvm_compiler`
covers the `storage_residual` and `subgroup_ext16` lowering paths, and
`test_extensions`/`test_conformance` verify the advertised
`storagePushConstant16/8` and `VK_KHR_shader_subgroup_extended_types` feature
matrix.  `docs/06-verification.md` §13 records per-slice owned files and
bounded gaps.

These are instruction counts and functional checks, not performance claims.

## Remaining gaps

1. **Front-end breadth:** storage-image formats beyond the seventeen-format
   matrix and R32 integer atomics (e.g. RGBA32F/UI, RGBA8_SNORM, narrow/
   RGBA/RGBA16 image atomics, 64-bit/16-byte image atomics), image atomic flag
   ops, mipmaps/LOD selection,
   saturating/128-bit 64-bit integer forms, 16-byte atomics,
   shared/constant 128-bit memory, vector 64-bit memory and
   unstructured i64 CFG,
   non-scalar/float/vector `OpSpecConstantOp`, the remaining
   GLSL.std.450 ops (transcendentals,
   rounding modes, mix/step, pack/unpack), lane-varying `OpSwitch`, and
   clustered/partitioned or 64-bit-extended subgroup operations.  These are
   rejected rather than miscompiled.  Wave32 subgroup vote/ballot/shuffle/
   quad/reduction/scan lowering and subgroup builtins are implemented for
   compute on both backends.  Matrices, helper functions,
   default-valued specialization constants, bounded scalar integer/boolean
   `OpSpecConstantOp` folding, read-only uniform buffer blocks, 8/16-bit
   storage push constants, `OpDot` and constant `OpVectorShuffle` are
   implemented.  Integer RMW atomics plus
   `OpAtomicLoad`/`OpAtomicStore`/`IIncrement`/`IDecrement`/weak CAS are
   implemented for storage/workgroup/PhysicalStorageBuffer pointers;
   `OpAtomicFlag*`, float16/float64/vector/sparse floating-point atomics,
   16-byte atomics and non-Physical pointer-graph forms remain
   deferred/rejected; scalar binary32 `OpAtomicExchange`/`Load`/`Store`/
   `OpAtomicFAddEXT`/`FMinEXT`/`FMaxEXT` are implemented through the
   32-bit integer CAS/EXCH path with FPU operations.  BDA
   `OpPtrAccessChain`/`OpPtrEqual`/`OpPtrDiff`, pointer select/phi and scoped
   barrier lowering landed in Batch-14 K2/K3; `shaderInt16` and the
   nine-format storage-image matrix landed in K1/K4; Batch-15 R2 adds the
   eight narrow R8/R16/RG16 formats for the seventeen-format matrix.  The bounded 64-bit integer
   ALU slice (add/sub/mul/div/rem/bitwise/shifts/compare/select/negate/not/
  extend and structured loop phis), bounded scalar 64-bit global/shared
  memory loads/stores (`int64_mem`, `int64_shared`) and all-selector 64-bit
  global/shared atomics (`atomic64`, `atomic64_breadth`: ADD/MIN/MAX/AND/OR/
  XOR/EXCH/CAS with `.S64`/`.U64`) are implemented, and the scalar 64-bit
  breadth row (G5.x) advertises `shaderInt64` for the completed scalar
  surface across compute/vertex/fragment; 16-byte atomics, 128-bit/saturating
  results, 64-bit graphics stage I/O, vector `OpPhi`, scoped RTL 64-bit forms
  and remaining v2-L classes stay loud rejections.  Bounded 128-bit vector
  global memory (`vec4`/`uvec4` 32-bit storage buffers) is implemented by
  G2.10.
2. **Graphics v2:** `InstanceIndex`, centroid/sample interpolation and
   8/16-bit varyings (vertex `gl_ClipDistance`/`gl_CullDistance` outputs are
   now implemented; fragment reads remain unsupported).  Integer and
   flat/noperspective varyings, `FragCoord`, `FrontFacing` and `discard` are
   implemented, and a vertex stage can apply a push-constant `mat3` to its
   position.
3. **RTL model gap:** the current `FPU` marks `FSQRT`/`FDIV`/`FRCP`/`FRSQ` as
   unsupported; the compiler emits them for RefBackend and the RTL math test
   omits sqrt until the FPU model gains them.  The RTL implements the
   bounded 64-bit integer ALU slice (§9.9), including the fixed-64-cycle
   iterative multiply/divide/remainder unit, plus the bounded scalar 64-bit
   global memory slice (non-atomic two-word transactions), bounded 64-bit
   shared loads/stores and all-selector 64-bit global/shared atomics
   (`ATOM`/`RED`/`ATOMS`, `.U64`/`.S64`), but not 16-byte atomics,
   shared/constant 128-bit memory, saturating/128-bit ops, scoped class-7 RTL
   forms or the v2-L 64-bit classes.  The gem5 interpreter
   is not updated for the new class-7 wide-ALU ops.  The default fast RTL
   model has two resident warps (64 lanes), so block-128 subgroup kernels are
   verified on RefBackend/CPU; executing them on RTL needs the wide 4-warp
   model.
4. **Backend:** no instruction scheduler/occupancy model, no spill; the
   scalarised vector handling is intentionally simple. Register caps are
   documented (R1–R23; the legacy matrix path has a narrower window).  Matrix
   shapes that exceed the scalar live set fail at compile time rather than
   spill.  Divergence lowering covers
   structured SPIR-V only.  Per-thread PCs and helper-function divergence
   remain deferred; irreducible CFGs, conditional-guard loop preheaders,
   shared-exit nested-loop coalescing and non-uniform `continue`/non-merge
   breaks are rejected loudly (see the loop-shape restrictions above).
5. **SPIRV-LLVM-Translator** as an alternative front-end (see above).
6. **Hermetic Bazel LLVM toolchain:** Bazel uses the same runtime `opt`
   discovery; no repository rule fetches LLVM.

## Gates

- Existing Vulkan loader/CTest suite stays green (currently 270 configured
  entries / 161 `SKIP_RETURN_CODE` rows with `AURORA_SIM` configured; the
  optional simulator/special-build/CTS rows skip when their prerequisite is
  absent).
- Every new ISA instruction or ABI change introduced for the backend must first
  pass `thirdparty/aurora-gem5/tests/run_arch_gate.sh` (see
  [`10-gem5.md`](10-gem5.md)).  G2.4 emits the already-specified AISA v2
  `BSSY`/`BSYNC`/`PBREAK` words; no ISA encoding changes.
- Performance claims only with a stated workload and `aurora-prof` counters.

## Legacy, out of product scope

The accelerator shader path is retained as unmaintained regression history. It
is not part of the graphics+compute product subset and is not developed.

- **Status row (legacy):** cooperative matrix — 16x16x16 INT8→INT32 and
  FP16→FP32 GEMM on `MMA.M16N8K16`.
- **Mapping (legacy):** `OpCooperativeMatrixLoad/Store/MulAddKHR` lowers to
  `@aurora.coop_load/store/copy/fill/muladd(i32 tile, …)`; a tile is a 1 KiB
  shared-memory matrix.
- **Lowering (legacy):** cooperative matrix → 1 KiB shared tiles, per-lane
  `LDG`/`STS`, then `MMA.M16N8K16` (INT8) or `.F16`; accumulator/result tiles
  are staged back with `LDS`/`STG`.
- **Register window (legacy):** cooperative-matrix kernels use R1–R15
  (R16–R29 hold MMA fragments/lane scratch).
- **Shader set (legacy):** `VK_KHR_cooperative_matrix` 16x16x16, Subgroup scope,
  INT8/FP16 inputs and INT32/FP32 accumulators; the `llm_features` kernel.
- **Tests (legacy):** `llvm_compiler` additionally compiles the three LLM
  kernels and both cooperative-matrix GEMMs; `spirv_compiler` covers
  `llm_features`; `coopmat_lowering` (`test_coopmat`) checks INT8 and FP16
  64x64x64 GEMM against the CPU; `demo_llm` and `demo_coopmat` are legacy
  demos. These four CTest entries are outside the product matrix.
