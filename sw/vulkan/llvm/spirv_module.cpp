// SPIR-V module header/environment validation (see spirv_module.hpp).
#include "spirv_module.hpp"

#include <cstdio>
#include <cstring>
#include <utility>

namespace aurora {
namespace llvm_backend {
namespace {

struct CapabilityName {
    uint32_t id;
    const char* name;
};

const CapabilityName kCapabilityNames[] = {
    {0, "Matrix"},
    {1, "Shader"},
    {2, "Geometry"},
    {3, "Tessellation"},
    {4, "Addresses"},
    {5, "Linkage"},
    {6, "Kernel"},
    {7, "Vector16"},
    {8, "Float16Buffer"},
    {9, "Float16"},
    {10, "Float64"},
    {11, "Int64"},
    {12, "Int64Atomics"},
    {13, "ImageBasic"},
    {14, "ImageReadWrite"},
    {15, "ImageMipmap"},
    {17, "Pipes"},
    {18, "Groups"},
    {19, "DeviceEnqueue"},
    {20, "LiteralSampler"},
    {21, "AtomicStorage"},
    {22, "Int16"},
    {23, "TessellationPointSize"},
    {24, "GeometryPointSize"},
    {25, "ImageGatherExtended"},
    {27, "StorageImageMultisample"},
    {28, "UniformBufferArrayDynamicIndexing"},
    {29, "SampledImageArrayDynamicIndexing"},
    {30, "StorageBufferArrayDynamicIndexing"},
    {31, "StorageImageArrayDynamicIndexing"},
    {32, "ClipDistance"},
    {33, "CullDistance"},
    {34, "ImageCubeArray"},
    {35, "SampleRateShading"},
    {36, "ImageRect"},
    {37, "SampledRect"},
    {38, "GenericPointer"},
    {39, "Int8"},
    {40, "InputAttachment"},
    {41, "SparseResidency"},
    {42, "MinLod"},
    {43, "Sampled1D"},
    {44, "Image1D"},
    {45, "SampledCubeArray"},
    {46, "SampledBuffer"},
    {47, "ImageBuffer"},
    {48, "ImageMSArray"},
    {49, "StorageImageExtendedFormats"},
    {50, "ImageQuery"},
    {51, "DerivativeControl"},
    {52, "InterpolationFunction"},
    {53, "TransformFeedback"},
    {54, "GeometryStreams"},
    {55, "StorageImageReadWithoutFormat"},
    {56, "StorageImageWriteWithoutFormat"},
    {57, "MultiViewport"},
    {58, "SubgroupDispatch"},
    {59, "NamedBarrier"},
    {60, "PipeStorage"},
    {61, "GroupNonUniform"},
    {62, "GroupNonUniformVote"},
    {63, "GroupNonUniformArithmetic"},
    {64, "GroupNonUniformBallot"},
    {65, "GroupNonUniformShuffle"},
    {66, "GroupNonUniformShuffleRelative"},
    {67, "GroupNonUniformClustered"},
    {68, "GroupNonUniformQuad"},
    {69, "ShaderLayer"},
    {70, "ShaderViewportIndex"},
    {71, "UniformDecoration"},
    {4422, "FragmentShadingRateKHR"},
    {4423, "SubgroupBallotKHR"},
    {4424, "SubgroupFirstInvocationKHR"},
    {4427, "DrawParameters"},
    {4428, "WorkgroupMemoryExplicitLayoutKHR"},
    {4429, "WorkgroupMemoryExplicitLayout8BitAccessKHR"},
    {4430, "WorkgroupMemoryExplicitLayout16BitAccessKHR"},
    {4431, "SubgroupVoteKHR"},
    {4433, "StorageBuffer16BitAccess"},
    {4434, "UniformAndStorageBuffer16BitAccess"},
    {4435, "StoragePushConstant16"},
    {4436, "StorageInputOutput16"},
    {4437, "DeviceGroup"},
    {4439, "MultiView"},
    {4441, "VariablePointersStorageBuffer"},
    {4442, "VariablePointers"},
    {4448, "StorageBuffer8BitAccess"},
    {4449, "UniformAndStorageBuffer8BitAccess"},
    {4450, "StoragePushConstant8"},
    {4464, "DenormPreserve"},
    {4465, "DenormFlushToZero"},
    {4466, "SignedZeroInfNanPreserve"},
    {4467, "RoundingModeRTE"},
    {4468, "RoundingModeRTZ"},
    {5254, "ShaderViewportIndexLayerEXT"},
    {5301, "ShaderNonUniform"},
    {5302, "RuntimeDescriptorArray"},
    {5306, "UniformBufferArrayNonUniformIndexing"},
    {5307, "SampledImageArrayNonUniformIndexing"},
    {5308, "StorageBufferArrayNonUniformIndexing"},
    {5309, "StorageImageArrayNonUniformIndexing"},
    {5310, "InputAttachmentArrayNonUniformIndexing"},
    {5311, "UniformTexelBufferArrayNonUniformIndexing"},
    {5312, "StorageTexelBufferArrayNonUniformIndexing"},
    {5345, "VulkanMemoryModel"},
    {5347, "PhysicalStorageBufferAddresses"},
    {5379, "DemoteToHelperInvocation"},
    {6016, "DotProductInputAll"},
    {6017, "DotProductInput4x8Bit"},
    {6018, "DotProductInput4x8BitPacked"},
    {6019, "DotProduct"},
    {5013, "StencilExportEXT"},
    {6022, "CooperativeMatrixKHR"},
    {6024, "ReplicatedCompositesEXT"},
    {6026, "GroupNonUniformRotateKHR"},
    {5404, "AtomicFloat16VectorNV"},
    {5612, "AtomicFloat32MinMaxEXT"},
    {5613, "AtomicFloat64MinMaxEXT"},
    {5616, "AtomicFloat16MinMaxEXT"},
    {6033, "AtomicFloat32AddEXT"},
    {6034, "AtomicFloat64AddEXT"},
    {6095, "AtomicFloat16AddEXT"},
    {5629, "ExpectAssumeKHR"},
    {6029, "FloatControls2"},
};

// Capabilities accepted by the bounded Aurora front-end.  Capabilities that
// imply unimplemented execution models or operations are rejected loudly.
// Geometry is accepted as a declaration because glslang emits it for
// standards-conforming fragment PrimitiveId/Layer inputs; Geometry execution
// models and operations are rejected by the front-end/emitter separately.
bool capability_supported(uint32_t cap) {
    switch (cap) {
        case 0:   // Matrix
        case 1:   // Shader
        case 2:   // Geometry (compatibility declaration; see above)
        case 4:   // Addresses
        case 8:   // Float16Buffer
        case 9:   // Float16
        case 11:  // Int64
        case 12:  // Int64Atomics
        case 21:  // AtomicStorage
        case 22:  // Int16
        case 25:  // ImageGatherExtended
        case 32:  // ClipDistance
        case 33:  // CullDistance
        case 34:  // ImageCubeArray
        case 35:  // SampleRateShading
        case 39:  // Int8
        case 40:  // InputAttachment
        case 42:  // MinLod
        case 43:  // Sampled1D
        case 44:  // Image1D
        case 45:  // SampledCubeArray
        case 46:  // SampledBuffer
        case 47:  // ImageBuffer
        case 49:  // StorageImageExtendedFormats
        case 50:  // ImageQuery
        case 51:  // DerivativeControl
        case 52:  // InterpolationFunction
        case 55:  // StorageImageReadWithoutFormat
        case 56:  // StorageImageWriteWithoutFormat
        case 57:  // MultiViewport
        case 61:  // GroupNonUniform
        case 62:  // GroupNonUniformVote
        case 63:  // GroupNonUniformArithmetic
        case 64:  // GroupNonUniformBallot
        case 65:  // GroupNonUniformShuffle
        case 66:  // GroupNonUniformShuffleRelative
        case 68:  // GroupNonUniformQuad
        case 69:  // ShaderLayer
        case 70:  // ShaderViewportIndex
        case 71:  // UniformDecoration
        case 4427:  // DrawParameters
        case 4428:  // WorkgroupMemoryExplicitLayoutKHR
        case 4429:  // WorkgroupMemoryExplicitLayout8BitAccessKHR
        case 4430:  // WorkgroupMemoryExplicitLayout16BitAccessKHR
        case 4433:  // StorageBuffer16BitAccess
        case 4434:  // UniformAndStorageBuffer16BitAccess
        case 4435:  // StoragePushConstant16
        case 4436:  // StorageInputOutput16
        case 4437:  // DeviceGroup
        case 4439:  // MultiView
        case 4441:  // VariablePointersStorageBuffer
        case 4442:  // VariablePointers
        case 4448:  // StorageBuffer8BitAccess
        case 4449:  // UniformAndStorageBuffer8BitAccess
        case 4450:  // StoragePushConstant8
        case 4464:  // DenormPreserve (IEEE default, declaration-only)
        case 4466:  // SignedZeroInfNanPreserve
        case 4467:  // RoundingModeRTE (IEEE default, declaration-only)
        case 5254:  // ShaderViewportIndexLayerEXT
        case 5301:  // ShaderNonUniform
        case 5302:  // RuntimeDescriptorArray
        case 5306: case 5307: case 5308: case 5309:
        case 5310: case 5311: case 5312:
        case 5345:  // VulkanMemoryModel
        case 5347:  // PhysicalStorageBufferAddresses
        case 5379:  // DemoteToHelperInvocation
        case 6016:  // DotProductInputAll
        case 6017:  // DotProductInput4x8Bit
        case 6018:  // DotProductInput4x8BitPacked
        case 6019:  // DotProduct
        case 6022:  // CooperativeMatrixKHR
        case 5013:  // StencilExportEXT (SPV_EXT_shader_stencil_export)
        case 6024:  // ReplicatedCompositesEXT
        case 6026:  // GroupNonUniformRotateKHR
        case 5612:  // AtomicFloat32MinMaxEXT
        case 6033:  // AtomicFloat32AddEXT
        case 5629:  // ExpectAssumeKHR (SPV_KHR_expect_assume)
        case 6029:  // FloatControls2 (SPV_KHR_float_controls2)
            return true;
        default:
            return false;
    }
}

const char* const kSupportedExtensions[] = {
    "SPV_KHR_storage_buffer_storage_class",
    "SPV_KHR_variable_pointers",
    "SPV_KHR_16bit_storage",
    "SPV_KHR_8bit_storage",
    "SPV_KHR_shader_draw_parameters",
    "SPV_KHR_multiview",
    "SPV_KHR_device_group",
    "SPV_KHR_integer_dot_product",
    "SPV_KHR_cooperative_matrix",
    "SPV_KHR_float_controls",
    "SPV_KHR_float_controls2",
    "SPV_KHR_terminate_invocation",
    "SPV_KHR_vulkan_memory_model",
    "SPV_KHR_physical_storage_buffer",
    "SPV_EXT_physical_storage_buffer",
    "SPV_KHR_shader_subgroup_extended_types",
    "SPV_KHR_shader_subgroup_ballot",
    "SPV_KHR_shader_subgroup_vote",
    "SPV_KHR_shader_subgroup_arithmetic",
    "SPV_KHR_subgroup_rotate",
    "SPV_KHR_shader_subgroup_rotate",
    "SPV_KHR_subgroup_uniform_control_flow",
    "SPV_KHR_maximal_reconvergence",
    "SPV_KHR_non_semantic_info",
    "SPV_KHR_relaxed_extended_instruction",
    "SPV_EXT_demote_to_helper_invocation",
    "SPV_KHR_demote_to_helper_invocation",
    "SPV_EXT_shader_atomic_float_add",
    "SPV_EXT_shader_atomic_float_min_max",
    "SPV_EXT_shader_viewport_index_layer",
    "SPV_EXT_descriptor_indexing",
    "SPV_KHR_no_integer_wrap_decoration",
    "SPV_KHR_expect_assume",
    "SPV_EXT_replicated_composites",
    "SPV_EXT_shader_stencil_export",
    "SPV_KHR_workgroup_memory_explicit_layout",
};

bool extension_supported(const std::string& extension) {
    for (const char* name : kSupportedExtensions)
        if (extension == name) return true;
    return false;
}

}  // namespace

bool parse_spirv_header(const uint8_t* data, size_t size, SpirvHeader* header,
                        std::string* error) {
    auto fail = [&](const std::string& msg) {
        if (error) *error = msg;
        return false;
    };
    if (!data) return fail("SPIR-V blob is null");
    if (size < 20)
        return fail("SPIR-V blob is too small (need at least the 5-word "
                    "header)");
    if (size % 4 != 0)
        return fail("SPIR-V byte size " + std::to_string(size) +
                    " is not a multiple of 4");
    uint32_t words[5];
    std::memcpy(words, data, sizeof words);
    if (words[0] == kSpirvMagicSwapped)
        return fail("big-endian SPIR-V modules are not supported");
    if (words[0] != kSpirvMagic) return fail("bad SPIR-V magic");
    const uint32_t version = words[1];
    if ((version & 0xFF0000FFu) != 0)
        return fail("malformed SPIR-V version word 0x" +
                    [&] {
                        char buf[16];
                        std::snprintf(buf, sizeof buf, "%08x", version);
                        return std::string(buf);
                    }());
    const uint32_t major = (version >> 16) & 0xFFu;
    const uint32_t minor = (version >> 8) & 0xFFu;
    if (major != 1 || version < kMinSupportedSpirvVersion ||
        version > kMaxSupportedSpirvVersion) {
        return fail("unsupported SPIR-V version " + std::to_string(major) +
                    "." + std::to_string(minor) +
                    " (supported: 1.0 through 1.6; Vulkan 1.1 requires SPIR-V "
                    "1.3)");
    }
    if (words[3] == 0) return fail("SPIR-V header bound must be non-zero");
    if (words[4] != 0)
        return fail("SPIR-V header schema word must be 0 (got " +
                    std::to_string(words[4]) + ")");
    if (header) {
        header->version = words[1];
        header->generator = words[2];
        header->bound = words[3];
        header->schema = words[4];
    }
    return true;
}

std::string spirv_version_string(uint32_t version) {
    return std::to_string((version >> 16) & 0xFFu) + "." +
           std::to_string((version >> 8) & 0xFFu);
}

const char* spirv_capability_name(uint32_t capability) {
    for (const auto& entry : kCapabilityNames)
        if (entry.id == capability) return entry.name;
    return nullptr;
}

bool SpirvEnvironment::init(const uint8_t* data, size_t size,
                            std::string* error) {
    return parse_spirv_header(data, size, &header_, error);
}

bool SpirvEnvironment::add_capability(uint32_t capability,
                                      std::string* error) {
    auto fail = [&](const std::string& msg) {
        if (error) *error = msg;
        return false;
    };
    const char* name = spirv_capability_name(capability);
    if (!name)
        return fail("unknown SPIR-V capability " +
                    std::to_string(capability));
    if (!capability_supported(capability)) {
        if (capability == 67)
            return fail("SPIR-V capability GroupNonUniformClustered "
                        "(clustered subgroup operations) is not supported");
        if (capability == 6)
            return fail("SPIR-V capability Kernel is not supported by the "
                        "Aurora shader front-end");
        return fail(std::string("SPIR-V capability ") + name +
                    " is not supported by the Aurora shader front-end");
    }
    if (capabilities_.count(capability))
        return fail(std::string("duplicate OpCapability ") + name);
    capabilities_.insert(capability);
    return true;
}

bool SpirvEnvironment::add_extension(const std::string& extension,
                                     std::string* error) {
    auto fail = [&](const std::string& msg) {
        if (error) *error = msg;
        return false;
    };
    if (extension.empty())
        return fail("empty OpExtension name");
    if (!extension_supported(extension))
        return fail("unsupported SPIR-V extension '" + extension + "'");
    // Re-declaring an already supported extension is harmless (glslang emits
    // one OpExtension per storage-buffer declaration in some versions, and
    // SPIR-V places no uniqueness requirement on OpExtension declarations).
    extensions_.insert(extension);
    return true;
}

bool SpirvEnvironment::add_memory_model(uint32_t addressing_model,
                                        uint32_t memory_model,
                                        std::string* error) {
    auto fail = [&](const std::string& msg) {
        if (error) *error = msg;
        return false;
    };
    if (saw_memory_model_)
        return fail("duplicate OpMemoryModel declaration");
    saw_memory_model_ = true;
    addressing_model_ = addressing_model;
    memory_model_ = memory_model;
    if (addressing_model != 0 && addressing_model != 5348)
        return fail("SPIR-V addressing model " +
                    std::to_string(addressing_model) +
                    " is not supported (Logical and PhysicalStorageBuffer64 "
                    "only)");
    if (memory_model != 1 && memory_model != 3)
        return fail("SPIR-V memory model " + std::to_string(memory_model) +
                    " is not supported (GLSL450 and Vulkan only)");
    return true;
}

bool SpirvEnvironment::finalize(std::string* error) {
    auto fail = [&](const std::string& msg) {
        if (error) *error = msg;
        return false;
    };
    if (!saw_memory_model_)
        return fail("SPIR-V module has no OpMemoryModel declaration");
    const bool explicit_layout_cap =
        has_capability(CapWorkgroupMemoryExplicitLayoutKHR) ||
        has_capability(CapWorkgroupMemoryExplicitLayout8BitAccessKHR) ||
        has_capability(CapWorkgroupMemoryExplicitLayout16BitAccessKHR);
    // SPV_KHR_workgroup_memory_explicit_layout: the base capability
    // implicitly declares Shader (and the 8/16-bit capabilities implicitly
    // declare the base capability).
    if (!has_capability(CapShader) && !explicit_layout_cap)
        return fail("SPIR-V shader module must declare OpCapability Shader");
    if (memory_model_ == 3 && !has_capability(CapVulkanMemoryModel))
        return fail("SPIR-V Vulkan memory model requires OpCapability "
                    "VulkanMemoryModel");
    if (addressing_model_ == 5348 &&
        !has_capability(CapPhysicalStorageBufferAddresses))
        return fail("SPIR-V PhysicalStorageBuffer64 addressing requires "
                    "OpCapability PhysicalStorageBufferAddresses");
    if (has_capability(CapExpectAssumeKHR) &&
        !has_extension("SPV_KHR_expect_assume"))
        return fail("SPIR-V capability ExpectAssumeKHR requires the "
                    "SPV_KHR_expect_assume extension "
                    "(OpExtension \"SPV_KHR_expect_assume\")");
    if (has_capability(CapReplicatedCompositesEXT) &&
        !has_extension("SPV_EXT_replicated_composites"))
        return fail("SPIR-V capability ReplicatedCompositesEXT requires the "
                    "SPV_EXT_replicated_composites extension "
                    "(OpExtension \"SPV_EXT_replicated_composites\")");
    if (has_capability(CapFloatControls2) &&
        !has_extension("SPV_KHR_float_controls2"))
        return fail("SPIR-V capability FloatControls2 requires the "
                    "SPV_KHR_float_controls2 extension "
                    "(OpExtension \"SPV_KHR_float_controls2\")");
    if (has_capability(CapStencilExportEXT) &&
        !has_extension("SPV_EXT_shader_stencil_export"))
        return fail("SPIR-V capability StencilExportEXT requires the "
                    "SPV_EXT_shader_stencil_export extension "
                    "(OpExtension \"SPV_EXT_shader_stencil_export\")");
    if (has_extension("SPV_KHR_float_controls2") &&
        header_.version < kSpirvVersion12)
        return fail("SPV_KHR_float_controls2 requires SPIR-V 1.2 or later");
    const bool explicit_layout_ext =
        has_extension("SPV_KHR_workgroup_memory_explicit_layout");
    if (explicit_layout_cap && !explicit_layout_ext)
        return fail("SPIR-V WorkgroupMemoryExplicitLayoutKHR capability "
                    "requires the SPV_KHR_workgroup_memory_explicit_layout "
                    "extension "
                    "(OpExtension \"SPV_KHR_workgroup_memory_explicit_"
                    "layout\")");
    if ((explicit_layout_cap || explicit_layout_ext) &&
        header_.version < kSpirvVersion14)
        return fail("SPV_KHR_workgroup_memory_explicit_layout requires "
                    "SPIR-V 1.4 or later");
    // SPV_KHR_relaxed_extended_instruction requires SPV_KHR_non_semantic_info;
    // SPIR-V 1.6 incorporates the non-semantic info rules.
    if (has_extension("SPV_KHR_relaxed_extended_instruction") &&
        header_.version < kSpirvVersion16 &&
        !has_extension("SPV_KHR_non_semantic_info"))
        return fail("SPV_KHR_relaxed_extended_instruction requires the "
                    "SPV_KHR_non_semantic_info extension "
                    "(OpExtension \"SPV_KHR_non_semantic_info\")");
    return true;
}

}  // namespace llvm_backend
}  // namespace aurora
