// Shader compiler ABI shared by the LLVM pipeline and the Vulkan ICD.
//
// The compiler itself lives in sw/vulkan/llvm/ (SPIR-V -> LLVM IR -> opt ->
// AISA).  Unsupported constructs fail with an explicit diagnostic; the caller
// (spirv2aisa CLI or the ICD) must surface that as
// VK_ERROR_INITIALIZATION_FAILED.  See docs/12-llvm-compiler.md for the
// supported IR/ops matrix.
#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace aurora {

struct BindingSlot {
    // How the shader uses the descriptor.  The ICD validates this against the
    // VkPipelineLayout descriptor type and fills the matching constant-bank
    // descriptor (buffer pair, TEX descriptor or storage-image descriptor).
    enum class Kind : uint32_t {
        Buffer = 0,
        SampledImage = 1,
        StorageImage = 2,
        // G6.9g.2: fragment subpass input attachment (OpTypeImage with
        // Dim=SubpassData). Reads the current subpass attachment at the
        // fragment's pixel coordinate through the same 48-byte texture
        // descriptor; bounded to 1x RGBA8_UNORM colour attachments.
        InputAttachment = 3,
        // Batch-15 residual: compute uniform block (StorageClass Uniform, Block
        // struct) bound to UNIFORM_BUFFER/UNIFORM_BUFFER_DYNAMIC.  The shader
        // path is read-only and uses the same constant-bank {base,size} slot
        // and robust range guard as storage buffers.
        UniformBuffer = 4,
        // Vulkan 1.3 inline uniform block (StorageClass Uniform, Block struct
        // bound to VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK).  Descriptor data
        // is not backed by a VkBuffer: the ICD copies the binding bytes from
        // the descriptor set into the constant-bank inline table and the
        // compiler lowers constant-indexed reads to LDC (see
        // CompileOptions::inline_uniform_* and abi::INLINE_UNIFORM_TABLE).
        InlineUniformBlock = 5,
        // Bounded Vulkan texel buffers (OpTypeImage Dim=Buffer).  Uniform
        // texel buffers are samplerBuffer/usamplerBuffer/isamplerBuffer
        // (OpImageFetch, R32_SFLOAT/UINT/SINT); storage texel buffers are
        // imageBuffer (OpImageRead/Write and bounded R32 integer image
        // atomics).  Both reuse the 32-byte storage-image descriptor table
        // fields (width = texel count, height = 1, row_pitch = view range)
        // and lower to the guarded LDG/STG/ATOM path shared by RefBackend
        // and the RTL SimBackend.
        UniformTexelBuffer = 6,
        StorageTexelBuffer = 7,
        // Bounded separate sampler object (OpTypeSampler UniformConstant
        // variable bound to VK_DESCRIPTOR_TYPE_SAMPLER).  The ICD validates
        // the separate sampler state and merges it with the paired sampled
        // image descriptor at dispatch using SampledImagePair metadata.
        Sampler = 8,
    };
    // SPIR-V sampled-image component type for a SampledImage binding.  The
    // ICD checks it against the bound VkImageView format so a usampler2D
    // cannot sample a UNORM/SINT image (or vice versa).
    enum class SampledType : uint32_t {
        Float = 0,
        Uint = 1,
        Sint = 2,
    };
    // Storage-image texel format declared by OpTypeImage/GLSL layout().
    // The ICD checks this against the bound VkImageView format so a shader
    // compiled for one format cannot load/store an image of another.  The
    // bounded slice is RGBA8_UNORM (original G5 default), R32_UINT/R32_SINT
    // (32-bit integer load/store and bounded image atomics), RGBA16F (IEEE
    // binary16 load/store with exact f16<->f32 conversion, no atomics),
    // RGBA8_UINT/RGBA8_SINT (packed 8-bit integer load/store), R32_SFLOAT
    // (raw 32-bit float load/store) and RGBA16_UINT/RGBA16_SINT (packed
    // 16-bit integer load/store).
    enum class StorageFormat : uint32_t {
        Rgba8Unorm = 0,
        R32Uint = 1,
        R32Sint = 2,
        Rgba16f = 3,
        // S6.1 bounded format breadth: 8-bit integer component formats.
        // Load/store only (32-bit word unpack/pack); no image atomics.
        Rgba8Uint = 4,
        Rgba8Sint = 5,
        // Batch-14 format matrix.
        R32Sfloat = 6,
        Rgba16Uint = 7,
        Rgba16Sint = 8,
        // Batch-15 residual R2: scalar/2-component 8/16-bit storage formats.
        R8Uint = 9,
        R8Sint = 10,
        R16Uint = 11,
        R16Sint = 12,
        R16Sfloat = 13,
        Rg16Uint = 14,
        Rg16Sint = 15,
        Rg16Sfloat = 16,
        // Vulkan 1.1 mandatory colour storage-image formats.
        Rgba8Snorm = 17,
        Rg32Uint = 18,
        Rg32Sint = 19,
        Rg32Sfloat = 20,
        Rgba32Uint = 21,
        Rgba32Sint = 22,
        Rgba32Sfloat = 23,
    };
    uint32_t set = 0;
    uint32_t binding = 0;
    uint32_t const_bank_offset = 0;
    // InlineUniformBlock only: byte size of the Block struct declared by the
    // shader.  The layout binding's descriptorCount is the byte capacity; the
    // compiler rejects a block larger than the layout capacity and the ICD
    // rejects a bound variable-size descriptor smaller than this block.
    uint32_t inline_size = 0;
    // Descriptor array length (>=1).  The array occupies `count` consecutive
    // 16-byte descriptor slots starting at const_bank_offset.  The ICD fills
    // every slot; the compiler lowers a dynamic array index by selecting
    // among the slots (AISA LDC has an immediate offset only).  For a
    // runtime-sized descriptor array (OpTypeRuntimeArray) this is the
    // pipeline-layout descriptorCount bound supplied by CompileOptions.
    uint32_t count = 1;
    // G5.4.2: SPIR-V variable was declared as a runtime-sized descriptor
    // array (OpTypeRuntimeArray); `count` is the bounded layout maximum.
    bool runtime_array = false;
    Kind kind = Kind::Buffer;
    SampledType sampled = SampledType::Float;
    StorageFormat storage_format = StorageFormat::Rgba8Unorm;
    // G6.6j: sampled image declared as a 2D array (sampler2DArray /
    // usampler2DArray / isampler2DArray, or sampler2DArrayShadow).  The ICD
    // requires this to match the bound VkImageView type (2D vs 2D_ARRAY).
    bool sampled_arrayed = false;
    // G6.6k: sampled image declared as a cube/cube-array (samplerCube,
    // samplerCubeArray, usamplerCube/isamplerCube and shadows).  The ICD
    // requires the matching VkImageView type (CUBE vs CUBE_ARRAY) and the
    // image's VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT.
    bool sampled_cube = false;
    // G6.6l: sampled image declared as a 3D volume (sampler3D / usampler3D /
    // isampler3D / sampler3DShadow).  The ICD requires a VK_IMAGE_TYPE_3D
    // image and matching VK_IMAGE_VIEW_TYPE_3D view.
    bool sampled_volume = false;
    // Bounded core 1D sampled image (sampler1D / sampler1DArray and integer /
    // shadow variants).  The ICD requires a VK_IMAGE_TYPE_1D image and a
    // matching VK_IMAGE_VIEW_TYPE_1D / 1D_ARRAY view; the TMU sees a height-1
    // descriptor with the V operand fixed to zero by the compiler.
    bool sampled_1d = false;
    // G5.4: shadow/depth sampled image (OpTypeImage Depth=1).  Null
    // sampled-image descriptors use a conservative R8_UNORM compare
    // descriptor whose compare op is NEVER and whose reads are zero.
    bool sampled_depth = false;
    // Bounded multisampled 2D combined sampled image (sampler2DMS /
    // isampler2DMS / usampler2DMS): OpImageFetch with an explicit Sample
    // operand and OpImageQuerySamples.  The TEX descriptor carries the
    // sample count 4/8 in the high 16 bits of TEXTURE_MIP_COUNT (non-arrayed
    // 2D descriptor; rowPitch = width * bpp * samples) and the per-lane
    // sample index in the TLD ra+7 operand slot.
    bool sampled_ms = false;
    // Bounded 1D storage images (image1D / image1DArray).  The ICD requires
    // the bound VkImageView type to match (1D vs 1D_ARRAY) and a
    // VK_IMAGE_TYPE_1D image; non-1D storage images stay 2D.
    bool storage_1d = false;
    bool storage_arrayed = false;
    // Bounded 3D storage image (image3D/uimage3D/iimage3D): the shader
    // supplies ivec3 coordinates and OpImageQuerySize returns 3 components.
    bool storage_3d = false;
    // Bounded separate image object (OpTypeImage UniformConstant variable
    // loaded directly and bound to VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE instead
    // of a combined OpTypeSampledImage variable).  The ICD requires the
    // layout binding to be VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE.
    bool separate_image = false;
    // G6.9g.2: InputAttachmentIndex decoration for InputAttachment bindings.
    uint32_t input_attachment_index = 0;
    // VK_EXT_image_view_min_lod: this sampled-image binding is consumed by
    // OpImage*Gather / OpImageFetch.  Those operations lower to TLD and read
    // the base/requested integer mip level directly; the ICD rejects a bound
    // view whose minLodInteger exceeds the view base level on these bindings
    // because the shared TEX descriptor cannot encode the spec zero/poison
    // result on both backends.
    bool uses_image_gather = false;
    bool uses_image_fetch = false;
};

// One unique (separate sampled image, separate sampler) pairing used by
// OpSampledImage.  The ICD merges the bound image descriptor's geometry with
// the bound sampler descriptor's state into the 48-byte TEX descriptor at
// `tex_descriptor_offset` (a slot in the constant-bank TEX descriptor table
// allocated by the compiler from unused table indices).  Multiple pairings
// of the same image or sampler get distinct TEX descriptor slots.
struct SampledImagePair {
    uint32_t image_set = 0;
    uint32_t image_binding = 0;
    uint32_t sampler_set = 0;
    uint32_t sampler_binding = 0;
    uint32_t tex_descriptor_offset = 0;
};

// Exact specialization-constant override bytes.  `size` is the byte width
// from VkSpecializationMapEntry (1/2/4/8) and `bits` stores the little-endian
// value in its low bytes; the front end validates the size against the
// declared SPIR-V scalar type.
struct SpecConstantOverride {
    uint64_t bits = 0;
    uint32_t size = 0;
};

struct CompileOptions {
    // Explicit (descriptor set, binding) -> constant-bank slot byte offset.
    // The ICD builds this from VkPipelineLayout so a layout with unused
    // bindings still maps used ones correctly.  Empty means auto-assign slots
    // in ascending (set, binding) order.
    std::map<std::pair<uint32_t, uint32_t>, uint32_t> binding_offsets;
    // G5.4.2 bounded runtime descriptor arrays: (descriptor set, binding) ->
    // pipeline-layout descriptorCount (1..32).  Required only when the shader
    // declares an OpTypeRuntimeArray descriptor variable; fixed-size arrays
    // take their length from the SPIR-V OpTypeArray instruction.  The ICD
    // populates this from VkPipelineLayout; standalone compilation without a
    // layout bound rejects runtime descriptor arrays loudly.
    std::map<std::pair<uint32_t, uint32_t>, uint32_t> binding_counts;
    // Bit i (descriptor-table slot index 0..31) is set when the pipeline
    // layout reserves the TEX descriptor table entry for a sampled-image or
    // input-attachment binding.  The compiler allocates merged separate
    // image+sampler TEX descriptors (OpSampledImage) only from indices whose
    // bit is clear (and from indices not used by this shader's own sampled
    // bindings).  The ICD populates this from VkPipelineLayout; standalone
    // compilation derives it from the shader's own bindings.
    uint32_t reserved_tex_slots = 0;
    // Legacy shorthand specialization-constant overrides: maps SPIR-V
    // specialization constant IDs to 32-bit scalar values (equivalent to a
    // 4-byte SpecConstantOverride).
    std::map<uint32_t, uint32_t> spec_constant_u32;
    // Typed specialization-constant overrides from VkSpecializationInfo
    // (1/2/4/8-byte scalar bool/int/float, including Float16/Int16).
    // Malformed, duplicate, mismatched-size or unbound overrides are rejected
    // loudly.
    std::map<uint32_t, SpecConstantOverride> spec_constant_overrides;
    // Vulkan 1.3 inline uniform blocks: (set, binding) -> constant-bank byte
    // offset of the binding's data in abi::INLINE_UNIFORM_TABLE and the
    // layout descriptorCount (capacity in bytes).  Presence in
    // inline_uniform_offsets tells the front-end that a StorageClass Uniform
    // Block variable at that binding lowers to constant-bank LDC loads rather
    // than a buffer-backed uniform block.  Populated by the ICD from
    // VkPipelineLayout; standalone compilation without these maps keeps
    // treating Uniform blocks as uniform buffers.
    std::map<std::pair<uint32_t, uint32_t>, uint32_t> inline_uniform_offsets;
    std::map<std::pair<uint32_t, uint32_t>, uint32_t> inline_uniform_sizes;
    // Deprecated compatibility knob.  Structured non-uniform branches are now
    // lowered to AISA v2 mask-stack regions; genuinely unstructured divergent
    // CFG is always rejected by the AISA backend.
    bool reject_non_uniform_branches = false;
    // Local workgroup size used for vertex/fragment stage launches.  Graphics
    // stages have no OpExecutionMode LocalSize; the ICD launches them as
    // 1-D blocks of this many invocations.
    uint32_t graphics_block = 64;
    // Vulkan 1.1 vkCmdDispatchBase support: pipelines created with
    // VK_PIPELINE_CREATE_DISPATCH_BASE add the constant-bank base-group
    // offsets (abi::HEADER_BASE_GROUP) to gl_WorkGroupID and
    // gl_GlobalInvocationID.  The offsets are zero for ordinary dispatches,
    // so default pipelines keep their instruction streams unchanged.
    bool dispatch_base = false;
    // Emit 32-bit (IADD) instead of 64-bit (IMAD.WIDE) storage-buffer address
    // arithmetic.  This remains the default for the Verilator/RTL simulator
    // backend (the simulator relocates all device memory below 2^32 so the
    // narrow add cannot carry); the RTL also implements IMAD.WIDE and the
    // bounded 64-bit integer ALU slice, so wide-address kernels execute too.
    bool narrow_addresses = false;
    // G5.4 conservative robust buffer access / null descriptors.  Every
    // storage-buffer load/store/atomic is guarded by the descriptor range:
    // out-of-range or null accesses read zero and discard writes (the whole
    // access, including a 64/128-bit vector, is all-or-nothing).  The backend
    // needs the two 64-byte scratch addresses at the ABI offsets
    // ROBUST_NULL_LOAD_ADDR / ROBUST_NULL_STORE_ADDR in the constant bank.
    bool robust_buffer_access = false;
    // A3.4c bounded wave64 compilation target: emits the existing AISA v1
    // register/instruction subset for 64-lane warp metadata and lowers
    // local-invocation-index / subgroup-count constants for 64 lanes.
    // Wide subgroup primitives that need a full 64-bit lane mask (ballot,
    // elect, broadcast-first, all-equal, reductions/scans) reject loudly.
    bool wave64 = false;
    // S6.4 robustBufferAccess2: component-wise guarding for 128-bit vector
    // storage-buffer accesses (the vector is lowered as four independently
    // guarded 32-bit components).  Requires robust_buffer_access for the
    // scalar/null guards; descriptor ranges remain byte-granular.
    bool robust_buffer_access2 = false;
    // VK_EXT_pipeline_robustness per-pipeline override slice.  When false
    // (the default) robust_buffer_access / robust_buffer_access2 apply to all
    // storage and uniform buffer accesses unchanged.  When true the caller
    // (the ICD) has resolved VkPipelineRobustnessCreateInfoEXT per resource
    // class: robust_buffer_access is true when either storage or uniform
    // guards are requested, and the four flags below select which buffer
    // class is guarded and whether component-wise robustBufferAccess2 vector
    // lowering applies to it.  Storage and uniform guards are independent
    // even though both use the @aurora.buffer descriptor range ABI.
    bool pipeline_robustness_override = false;
    bool robust_storage_buffer_access = false;
    bool robust_storage_buffer_access2 = false;
    bool robust_uniform_buffer_access = false;
    bool robust_uniform_buffer_access2 = false;
    // Vulkan 1.2 scalarBlockLayout: Block-decorated structs in uniform,
    // storage-buffer and push-constant interfaces may use scalar alignment
    // (component alignment for vectors and matrices).  Without this feature
    // such layouts are rejected loudly rather than mis-compiled.
    bool scalar_block_layout = false;
    // Vulkan 1.2 uniformBufferStandardLayout: uniform blocks may use the
    // std430 alignment rules.  Without this (and scalar_block_layout), UBO
    // layouts are validated against std140.
    bool uniform_buffer_standard_layout = false;
    // Vulkan 1.1 / VK_KHR_relaxed_block_layout: vectors in explicitly laid
    // out blocks align to scalar alignment while offset/stride, improper
    // straddle and UBO/std140 extended-alignment rules still apply.  Without
    // this (and scalar_block_layout / uniform_buffer_standard_layout) such
    // layouts are rejected loudly rather than mis-compiled.
    bool relaxed_block_layout = false;
    // Vulkan 1.3 shaderDemoteToHelperInvocation: OpDemoteToHelperInvocation,
    // OpIsHelperInvocationEXT and BuiltIn HelperInvocation.  Demoted
    // invocations remain active for derivatives/group operations while all
    // later memory/output side effects are suppressed.
    bool shader_demote_to_helper_invocation = false;
    // Vulkan 1.3 shaderTerminateInvocation: OpTerminateInvocation terminates
    // the fragment invocation immediately with sample coverage zero.
    bool shader_terminate_invocation = false;
    // Vulkan 1.3 shaderZeroInitializeWorkgroupMemory: a Workgroup variable
    // with an OpConstantNull initializer is zeroed at the start of every
    // workgroup execution (before user code).
    bool shader_zero_initialize_workgroup_memory = false;
    // VK_KHR_workgroup_memory_explicit_layout: Workgroup Block variables may
    // use explicit Offset/ArrayStride/MatrixStride layout.  The base feature
    // is recorded in shader metadata and gated at pipeline creation; this
    // option additionally enables the scalar-alignment rule from
    // workgroupMemoryExplicitLayoutScalarBlockLayout.
    bool workgroup_memory_explicit_layout = false;
    bool workgroup_memory_explicit_layout_scalar_block_layout = false;
    // Entry point name selected by VkPipelineShaderStageCreateInfo::pName.
    // Empty selects the module's sole OpEntryPoint (standalone compiler use);
    // when non-empty it must match the module entry point name or compilation
    // fails loudly.
    std::string entry_point_name;
    // Fragment pipeline sample count (1, 4 or 8) for InterpolateAtSample.
    // The ICD sets this from VkPipelineMultisampleStateCreateInfo at pipeline
    // creation; standalone compilation defaults to 1x (only sample 0).
    uint32_t fragment_samples = 1;
    // Selected SPIR-V execution model (0 Vertex, 4 Fragment, 5 GLCompute) for
    // modules declaring more than one OpEntryPoint.  -1 leaves selection to
    // entry_point_name or the sole entry point.
    int32_t execution_model = -1;
};

// Scalar type of a location-decorated graphics varying.  Vulkan 1.1
// StorageInputOutput16 extends the stage record with 16-bit float/int/uint
// scalar or 1-4 component vectors for vertex outputs and fragment inputs.
// 16-bit components are packed little-endian at the start of the existing
// 16-byte per-location slot (2 * components bytes); the remaining bytes stay
// zero, so records without 16-bit stage I/O keep the original 32-bit layout.
enum class StageScalar : uint32_t {
    Float32 = 0,
    SInt32 = 1,
    UInt32 = 2,
    Float16 = 3,
    SInt16 = 4,
    UInt16 = 5,
};

struct StageVarying {
    uint32_t location = 0;
    // SPIR-V Component decoration (0..3); 0 when absent.  Fragment outputs
    // use this to pack multiple variables into one 16-byte location slot.
    uint32_t component = 0;
    uint32_t components = 1;  // 1 scalar, 2..4 for vec2..vec4
    // Fragment output Index decoration (0 or 1); 0 for non-fragment outputs.
    uint32_t index = 0;
    StageScalar scalar = StageScalar::Float32;

    bool is_16bit() const {
        return scalar == StageScalar::Float16 ||
               scalar == StageScalar::SInt16 ||
               scalar == StageScalar::UInt16;
    }
    bool is_float16() const { return scalar == StageScalar::Float16; }
    bool is_int16() const {
        return scalar == StageScalar::SInt16 ||
               scalar == StageScalar::UInt16;
    }
};

// Graphics-stage metadata.  The staging layout is canonical:
//   vertex input record:   vec4 attribute at 16 * location
//   vertex output record:  gl_Position at 0, vec4 at 16 + 16 * location
//   fragment input record: frag coord x/y/depth/1/w at 0/4/8/12,
//                          gl_FrontFacing at 16, vec4 at 32 + 16 * location,
//                          derivative area at 32 + 16 * (maxloc + 1):
//                            ddx vec4 at derivative area + 32 * location,
//                            ddy vec4 at derivative area + 32 * location + 16
//                          (present only when has_derivatives; locations not
//                           used by a derivative are zero-filled)
//   fragment output record: vec4 colour at 0, discard status at 16 (if used)
// A 16-bit location still occupies its 16-byte slot; its 1..4 components are
// packed as little-endian binary16/signed-16/unsigned-16 at the slot start.
struct GraphicsInfo {
    enum Stage { None = 0, Vertex = 1, Fragment = 2 };
    Stage stage = None;
    uint32_t input_stride = 0;
    uint32_t output_stride = 0;
    std::vector<uint32_t> input_locations;
    std::vector<uint32_t> output_locations;
    // Location-decorated varying/output types for the bounded
    // StorageInputOutput16 interface.  vertex_inputs / vertex_outputs are
    // populated by a vertex shader and fragment_inputs / fragment_outputs by
    // a fragment shader; every location-decorated interface variable is
    // recorded (including 32-bit ones) so the ICD can validate matching types
    // when either side uses 16-bit components.
    std::vector<StageVarying> vertex_outputs;
    std::vector<StageVarying> vertex_inputs;
    std::vector<StageVarying> fragment_inputs;
    // Every Location-decorated fragment output variable, including
    // Component/Index decorations and component-packed variables sharing a
    // Location.  Variables with identical Location/Index values occupy
    // disjoint Component slots; Component 0 is the R word of the 16-byte
    // colour slot (and of the dedicated dual-source slot for Index 1).
    std::vector<StageVarying> fragment_outputs;
    // Fragment input interpolation.  Flat locations forward the provoking
    // (first) vertex; noperspective locations interpolate without the 1/w
    // correction.  Integer varyings are always flat.
    std::vector<uint32_t> flat_input_locations;
    std::vector<uint32_t> noperspective_input_locations;
    // G6.5/G6.5i averaged centroid interpolation: Centroid-decorated fragment
    // inputs are evaluated at the rounded Q16.16 average of the covered
    // sample positions of the pixel when MSAA is active and sample shading is
    // off (or at the selected sample position under sample shading).
    // NoPerspective may be combined with Centroid.  Flat inputs ignore the
    // qualifier (flat forwarding wins).
    std::vector<uint32_t> centroid_input_locations;
    // Sample-decorated fragment inputs request per-sample shading regardless
    // of the pipeline's sampleShadingEnable state.
    std::vector<uint32_t> sample_input_locations;
    // G6.2d/G6.5i: the fragment shader evaluates OpDPdx/OpDPdy/OpFwidth and
    // the record carries the derivative area at 1x and at 4x/8x MSAA (the
    // RTL rasterizer appends a third line after the MSAA side record).
    // `derivative_input_locations` lists the varying locations whose
    // derivatives are read; the ICD rejects any location it does not
    // interpolate in the RTL (or host) path.  Derivatives of centroid-qualified
    // inputs use the unqualified interpolation plane.
    bool has_derivatives = false;
    std::vector<uint32_t> derivative_input_locations;
    // Sample-rate shading builtins. When a fragment shader reads gl_SampleID,
    // gl_SamplePosition or gl_SampleMaskIn, the fragment input record ends
    // with a 16-byte block at `sample_builtins_offset`:
    //   +0 u32 sample id, +4 f32 sample position x, +8 f32 position y,
    //   +12 u32 sample mask in.
    // `sample_builtins_offset` is zero when the block is absent, so shaders
    // that do not use these builtins keep their existing input stride.
    bool has_sample_builtins = false;
    uint32_t sample_builtins_offset = 0;
    bool uses_sample_id = false;
    bool uses_sample_position = false;
    bool uses_sample_mask_in = false;
    // Bounded fragment BuiltIn PrimitiveId (gl_PrimitiveID, signed 32-bit
    // scalar input).  When present, the fragment input record ends with a
    // 16-byte block at `primitive_id_offset`, after any sample-builtins block:
    //   +0 i32 primitive id (0-based input primitive ordinal; reset to zero
    //      for every instance of a draw and unaffected by primitive restart),
    //   +4..+15 zero padding.
    // `primitive_id_offset` is zero when the block is absent, so shaders that
    // do not read gl_PrimitiveID keep their existing input stride.
    bool has_primitive_id = false;
    uint32_t primitive_id_offset = 0;
    // Fragment shader writes gl_SampleMask. The fragment output record then
    // carries a 32-bit sample mask word at `sample_mask_offset` in its own
    // 16-byte output slot (like the discard status word).
    bool has_sample_mask = false;
    uint32_t sample_mask_offset = 0;
    bool has_position = false;
    // Fragment shader reads BuiltIn PointCoord (gl_PointCoord): the fragment
    // input record ends with a 16-byte block at `point_coord_offset`:
    // +0 f32 u, +4 f32 v, +8..+15 zero padding.  The host/RTL rasterizer
    // computes the point-sprite coordinate for point primitives; non-point
    // primitives leave the block zeroed (the Vulkan value is undefined).
    bool has_point_coord = false;
    uint32_t point_coord_offset = 0;
    // Fragment shader reads BuiltIn Layer (gl_Layer): the fragment input
    // record ends with a 16-byte block at `layer_input_offset`:
    // +0 i32 selected framebuffer layer, +4..+15 zero padding.  The ICD
    // stages the vertex shader's Layer output for the primitive (or the
    // multiview view index when no shader writes Layer).
    bool has_layer_input = false;
    uint32_t layer_input_offset = 0;
    // Vertex shader writes gl_PointSize (BuiltIn PointSize).  The float
    // point size lives in its own 16-byte slot at point_size_offset; vertex
    // varyings start after it at 32 + 16*location (otherwise they start at
    // 16 + 16*location as before).
    bool has_point_size = false;
    uint32_t point_size_offset = 0;
    // Vertex shader writes gl_ViewportIndex (BuiltIn ViewportIndex,
    // shaderOutputViewportIndex). The signed 32-bit viewport index lives in
    // its own 16-byte slot after Position and any PointSize slot:
    //   16 without PointSize, 32 when PointSize is also present.
    // Vertex varyings start after both optional slots
    //   (16 + 16*has_point_size + 16*has_viewport_index + 16*location).
    // Per primitive the provoking vertex's index selects the viewport and
    // scissor slot; out-of-range indices discard the primitive.
    bool has_viewport_index = false;
    uint32_t viewport_index_offset = 0;
    // Vertex shader writes gl_Layer (BuiltIn Layer, shaderOutputLayer).
    // The signed 32-bit layer lives in its own 16-byte slot after Position,
    // any PointSize slot and any ViewportIndex slot:
    //   16 + 16*has_point_size + 16*has_viewport_index.
    // Vertex varyings start after every optional builtin slot:
    //   16 + 16*has_point_size + 16*has_viewport_index + 16*has_layer.
    // The provoking vertex's layer selects the framebuffer layer for the
    // primitive; layers outside [0, framebuffer layers) discard the primitive.
    bool has_layer = false;
    uint32_t layer_offset = 0;
    // Vertex shader writes user clip/cull distances (BuiltIn ClipDistance /
    // CullDistance arrays of 32-bit float, length 1..8, combined <= 8).
    // When present, each block occupies a 32-byte (8-float) region after all
    // location varyings; `*_count` is the declared array length (1..8) read
    // by the rasterizer.  The vertex staging stride is unchanged when
    // neither builtin is written, preserving the default ABI.
    bool has_clip_distance = false;
    uint32_t clip_distance_count = 0;
    uint32_t clip_distance_offset = 0;
    bool has_cull_distance = false;
    uint32_t cull_distance_count = 0;
    uint32_t cull_distance_offset = 0;
    // Fragment shader writes a dual-source second colour (Location 0,
    // Index 1).  It is stored in a dedicated 16-byte slot at
    // dual_source_offset after the normal attachment colour slots; the host
    // ROP consumes it as source 1 for attachment 0 (dualSrcBlend).
    bool has_dual_source = false;
    uint32_t dual_source_offset = 0;
    // Fragment shader executes OpKill/OpDemoteToHelperInvocation.  The
    // fragment output record then carries a 32-bit discard status word at
    // `discard_offset` (the colour outputs remain at 16*location); the ROP
    // skips fragments whose status is non-zero.  `discard_offset` is 16 for a
    // single colour output (the legacy layout) and 16*(N+1) when the shader
    // writes N colour outputs, so it never overlaps a colour slot.
    bool has_discard = false;
    uint32_t discard_offset = 16;
    // SPIR-V EarlyFragmentTests execution mode: depth bounds/stencil/depth
    // tests and occlusion sample counting are performed before fragment
    // shading; FragDepth writes have no effect on those tests.
    bool early_fragment_tests = false;
    // True when a graphics shader writes storage resources or executes
    // atomics.  A late-Z optimization must not skip such a shader for
    // fragments that fail depth/stencil tests (Vulkan fragment shading rules).
    bool has_storage_side_effects = false;
    // Fragment shader writes gl_FragDepth (BuiltIn FragDepth): the float
    // value is stored in its own 16-byte output slot at `frag_depth_offset`
    // after colour, discard and sample-mask slots.  The host ROP and the RTL
    // ROP both use it in place of the interpolated clip depth on the late-Z
    // path; EarlyFragmentTests keeps the interpolated early depth.
    bool has_frag_depth = false;
    uint32_t frag_depth_offset = 0;
    // SPV_EXT_shader_stencil_export: the fragment shader writes BuiltIn
    // FragStencilRefEXT.  The 32-bit little-endian scalar word lives in its
    // own 16-byte output slot at `stencil_ref_offset` after the frag_depth
    // slot; draw execution masks its least-significant 8 bits into the
    // stencil reference for stencil test/ops on the late-Z path.
    bool has_stencil_ref = false;
    uint32_t stencil_ref_offset = 0;
    // Highest byte offset used by OpLoad/OpStore on a PushConstant variable.
    // The ICD checks this against the VkPipelineLayout push-constant ranges.
    uint32_t push_constant_bytes = 0;
    // Lowest and one-past-highest push-constant bank byte actually loaded by
    // the shader.  Both are zero when the shader does not read push constants.
    // The ICD validates that the pipeline layout's ranges cover this span for
    // the shader's stage, allowing non-zero range offsets and disjoint
    // per-stage ranges.
    uint32_t push_constant_access_offset = 0;
    uint32_t push_constant_access_end = 0;
    // Shader reads BuiltIn ViewIndex (SPV_KHR_multiview); Vulkan requires
    // the device multiview feature to be enabled.  Fragment BuiltIn Layer
    // input is reported separately in has_layer_input/layer_input_offset.
    bool uses_view_index = false;
    // Vertex shader reads Vulkan 1.1 shaderDrawParameters BuiltIns
    // (BaseVertex, BaseInstance and/or DrawIndex).  The device must enable
    // the shaderDrawParameters feature; the ICD fills the launch constants.
    bool uses_shader_draw_parameters = false;
};

struct CompileResult {
    bool ok = false;
    std::string error;
    std::vector<std::string> warnings;
    std::vector<uint64_t> code;   // AISA words, entry at byte 0
    std::vector<uint32_t> entry_pc{0};
    uint32_t smem_bytes = 0;
    uint32_t num_gprs = 0;        // highest register index used + 1
    uint32_t num_lanes = 32;      // 32 default or opt-in 64 wave64 target
    uint32_t local_size[3] = {1, 1, 1};
    std::vector<BindingSlot> bindings;
    // Unique separate image+sampler pairings lowered through OpSampledImage.
    // Empty for combined-image-sampler shaders, preserving their encodings.
    std::vector<SampledImagePair> sampled_image_pairs;
    GraphicsInfo graphics;
    // G5.xb: the shader uses PhysicalStorageBuffer / buffer_reference pointers
    // (OpConvertUToPtr / OpConvertPtrToU).  The ICD gates pipeline creation on
    // the bufferDeviceAddress feature and enables the numeric BDA device
    // address space before any allocation.
    bool uses_bda = false;
    // SPV_KHR_variable_pointers / VK_KHR_variable_pointers feature gating.
    // variable_pointers implies variable_pointers_storage_buffer.
    bool uses_variable_pointers_storage_buffer = false;
    bool uses_variable_pointers = false;
    // Vulkan 1.1 16-bit storage features (VkPhysicalDevice16BitStorageFeatures
    // / Vulkan11) plus the shader scalar arithmetic capabilities.  Set from
    // declared SPIR-V capabilities and from 16-bit use in each storage class;
    // the ICD gates pipeline creation on the corresponding enabled features.
    bool uses_storage_buffer_16bit_access = false;
    bool uses_uniform_and_storage_buffer_16bit_access = false;
    bool uses_storage_push_constant_16 = false;
    bool uses_storage_input_output_16 = false;
    bool uses_int16_capability = false;
    bool uses_float16_capability = false;
    // Vulkan 1.2 / VK_KHR_shader_float16_int8 shaderInt8 gating: set when the
    // SPIR-V module declares the Int8 capability.  Vulkan forbids 8-bit
    // integer elements in Input/Output storage classes regardless of this
    // feature (VUID-RuntimeSpirv-None-10980); 8-bit stage interface variables
    // are rejected by the compiler and this bit gates the legal non-interface
    // 8-bit integer uses on the enabled device shaderInt8 feature.
    bool uses_int8_capability = false;
    // Vulkan 1.2 / VK_KHR_shader_atomic_int64 feature gating: 64-bit atomic
    // operations on storage/physical buffers versus Workgroup memory.
    bool uses_int64_buffer_atomics = false;
    bool uses_int64_shared_atomics = false;
    // VK_EXT_shader_atomic_float / VK_EXT_shader_atomic_float2 feature
    // gating: scalar binary32 atomic load/store/exchange, add and min/max
    // per storage class.  float16/float64/vector/sparse forms never set
    // these bits because they are rejected at compile time.
    bool uses_float32_buffer_atomics = false;
    bool uses_float32_buffer_atomic_add = false;
    bool uses_float32_buffer_atomic_minmax = false;
    bool uses_float32_shared_atomics = false;
    bool uses_float32_shared_atomic_add = false;
    bool uses_float32_shared_atomic_minmax = false;
    bool uses_float32_image_atomics = false;
    bool uses_float32_image_atomic_add = false;
    bool uses_float32_image_atomic_minmax = false;
    // Vulkan 1.2 / VK_KHR_vulkan_memory_model: shader declares the Vulkan
    // memory model (OpMemoryModel Vulkan, VulkanMemoryModel capability or
    // SPV_KHR_vulkan_memory_model extension).
    bool uses_vulkan_memory_model = false;

    // The shader declares the SPIR-V DrawParameters capability or the
    // SPV_KHR_shader_draw_parameters extension (including draw-parameter
    // builtins).  Pipeline creation requires shaderDrawParameters to be
    // enabled for every stage when this is set.
    bool requires_shader_draw_parameters = false;
    // VK_KHR_shader_subgroup_rotate feature gating: the module declares
    // SPIR-V capability GroupNonUniformRotateKHR and/or uses the optional
    // ClusterSize operand of OpGroupNonUniformRotateKHR.  Pipeline creation
    // requires the matching enabled shaderSubgroupRotate /
    // shaderSubgroupRotateClustered features.
    bool uses_subgroup_rotate = false;
    bool uses_subgroup_rotate_clustered = false;
    // VK_KHR_shader_subgroup_uniform_control_flow feature gating: the selected
    // entry point declares the SPIR-V execution mode
    // SubgroupUniformControlFlowKHR (4421).  Pipeline creation requires the
    // enabled shaderSubgroupUniformControlFlow feature; the AISA instruction
    // stream is unchanged because the mode is a shader declaration.
    bool uses_subgroup_uniform_control_flow = false;
    // VK_KHR_shader_maximal_reconvergence feature gating: the selected entry
    // point declares the SPIR-V execution mode MaximallyReconvergesKHR
    // (6023, SPV_KHR_maximal_reconvergence).  Compute pipeline creation
    // requires the enabled shaderMaximalReconvergence feature.  The mode is
    // satisfied by the existing structured BSSY/BSYNC mask-stack
    // reconvergence lowering and leaves AISA words byte-identical.
    bool uses_maximal_reconvergence = false;
    // VK_KHR_shader_expect_assume feature gating: the module declares the
    // SPIR-V ExpectAssumeKHR capability (SPV_KHR_expect_assume extension).
    // Pipeline creation requires the enabled shaderExpectAssume feature; the
    // expectation/assumption instructions themselves leave the AISA stream
    // unchanged.
    bool uses_shader_expect_assume = false;
    // The module declares OpExtension "SPV_KHR_expect_assume"; pipeline
    // creation requires VK_KHR_shader_expect_assume to be enabled.
    bool uses_shader_expect_assume_extension = false;
    // VK_KHR_shader_relaxed_extended_instruction feature gating: the module
    // uses OpExtInstWithForwardRefsKHR (SPV_KHR_relaxed_extended_instruction).
    // Pipeline creation requires the shaderRelaxedExtendedInstruction feature;
    // the ignored non-semantic instruction leaves AISA words byte-identical.
    bool uses_shader_relaxed_extended_instruction = false;
    // The module declares OpExtension "SPV_KHR_relaxed_extended_instruction";
    // pipeline creation requires
    // VK_KHR_shader_relaxed_extended_instruction to be enabled.
    bool uses_shader_relaxed_extended_instruction_extension = false;
    // The module uses non-semantic instruction sets / declares
    // SPV_KHR_non_semantic_info; pipeline creation requires Vulkan 1.3 or the
    // VK_KHR_shader_non_semantic_info extension to be enabled.
    bool uses_non_semantic_info = false;
    // VK_EXT_shader_replicated_composites feature gating: the module declares
    // the SPIR-V ReplicatedCompositesEXT capability (SPV_EXT_replicated_
    // composites). Pipeline creation requires the shaderReplicatedComposites
    // feature; the instructions lower to existing scalar/vector/composite
    // operations with no new AISA/RTL/ABI.
    bool uses_shader_replicated_composites = false;
    // The module declares OpExtension "SPV_EXT_replicated_composites";
    // pipeline creation requires VK_EXT_shader_replicated_composites to be
    // enabled.
    bool uses_shader_replicated_composites_extension = false;
    // VK_KHR_shader_float_controls2 feature gating: the module declares the
    // SPIR-V FloatControls2 capability (SPV_KHR_float_controls2).  Pipeline
    // creation requires the shaderFloatControls2 feature; the fast-math
    // decorations/execution mode are permissions only and leave the strict
    // per-operation AISA stream byte-identical.
    bool uses_shader_float_controls2 = false;
    // The module declares OpExtension "SPV_KHR_float_controls2"; pipeline
    // creation requires VK_KHR_shader_float_controls2 to be enabled.
    bool uses_shader_float_controls2_extension = false;
    // VK_EXT_shader_stencil_export gating (featureless): the module declares
    // the SPIR-V StencilExportEXT capability, BuiltIn FragStencilRefEXT or
    // StencilRefReplacingEXT execution mode.  Pipeline creation requires the
    // VK_EXT_shader_stencil_export device extension to be enabled.
    bool uses_shader_stencil_export = false;
    // The module declares OpExtension "SPV_EXT_shader_stencil_export".
    bool uses_shader_stencil_export_extension = false;
    // VK_KHR_workgroup_memory_explicit_layout shader metadata.  The base
    // capability covers the extension's explicit Workgroup Block layout;
    // scalar layout is tracked separately when a block's offsets/strides
    // actually require workgroupMemoryExplicitLayoutScalarBlockLayout.
    // 8-bit/16-bit access capability declarations are recorded so pipeline
    // creation refuses them while the corresponding feature bits are false.
    bool uses_workgroup_memory_explicit_layout = false;
    bool uses_workgroup_memory_explicit_layout_extension = false;
    bool uses_workgroup_memory_explicit_layout_8bit_access = false;
    bool uses_workgroup_memory_explicit_layout_16bit_access = false;
    bool uses_workgroup_memory_explicit_layout_scalar_block_layout = false;
    // Core shaderImageGatherExtended feature gating: the module declares the
    // SPIR-V ImageGatherExtended capability and/or uses Offset/ConstOffsets.
    bool uses_image_gather_extended = false;
    // Core shaderClipDistance / shaderCullDistance feature gating: the
    // module declares the SPIR-V ClipDistance/CullDistance capability or a
    // vertex shader writes the corresponding builtin output.
    bool uses_shader_clip_distance = false;
    bool uses_shader_cull_distance = false;
    // Core shaderResourceMinLod feature gating: the shader uses the SPIR-V
    // MinLod image operand on a sampled-image instruction.
    bool uses_min_lod = false;
    // Core imageCubeArray feature gating: the module declares SPIR-V
    // ImageCubeArray/SampledCubeArray or samples a cube-array image.
    bool uses_image_cube_array = false;
    std::string listing;          // address / word / disassembly
};

// Compiles through the LLVM pipeline and returns the AISA image + metadata.
// Implemented in sw/vulkan/llvm/compile_llvm.cpp; there is no other compiler.
CompileResult compile_spirv(const uint8_t* data, size_t size,
                            const CompileOptions& options = {});

}  // namespace aurora
