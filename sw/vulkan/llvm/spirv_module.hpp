// SPIR-V module header/environment validation for the Aurora front-end.
//
// Kept separate from spirv_to_llvm.cpp so the Vulkan 1.1
// SPIR-V 1.3 environment rules -- header/version checks, capability and
// extension policy, and memory-model validation -- are shared by the compiler
// front-end and the ICD's vkCreateShaderModule entry point.
#pragma once

#include <cstddef>
#include <cstdint>
#include <set>
#include <string>

namespace aurora {
namespace llvm_backend {

constexpr uint32_t kSpirvMagic = 0x07230203u;
constexpr uint32_t kSpirvMagicSwapped = 0x03022307u;

// Header version word layout: reserved byte | major | minor | reserved byte.
constexpr uint32_t kSpirvVersion10 = 0x00010000u;
constexpr uint32_t kSpirvVersion11 = 0x00010100u;
constexpr uint32_t kSpirvVersion12 = 0x00010200u;
constexpr uint32_t kSpirvVersion13 = 0x00010300u;
constexpr uint32_t kSpirvVersion14 = 0x00010400u;
constexpr uint32_t kSpirvVersion15 = 0x00010500u;
constexpr uint32_t kSpirvVersion16 = 0x00010600u;

// The ICD advertises Vulkan 1.3, whose SPIR-V environment accepts SPIR-V
// 1.0 through 1.6 (Vulkan 1.1 introduced the SPIR-V 1.3 front-end contract).
constexpr uint32_t kMinSupportedSpirvVersion = kSpirvVersion10;
constexpr uint32_t kMaxSupportedSpirvVersion = kSpirvVersion16;

struct SpirvHeader {
    uint32_t version = 0;
    uint32_t generator = 0;
    uint32_t bound = 0;
    uint32_t schema = 0;
};

// Parses and validates the 5-word SPIR-V header: magic, word alignment,
// supported version range, generator (opaque), positive bound and schema 0.
bool parse_spirv_header(const uint8_t* data, size_t size, SpirvHeader* header,
                        std::string* error);

// Human-readable "1.3" representation of a header version word.
std::string spirv_version_string(uint32_t version);

// Returns the standard SPIR-V capability name, or nullptr for an unknown
// numeric capability.
const char* spirv_capability_name(uint32_t capability);

// Capability numeric constants used by the front-end policy checks.
enum SpirvCapabilityId : uint32_t {
    CapMatrix = 0,
    CapShader = 1,
    CapGeometry = 2,
    CapTessellation = 3,
    CapAddresses = 4,
    CapKernel = 6,
    CapFloat16Buffer = 8,
    CapFloat16 = 9,
    CapFloat64 = 10,
    CapInt64 = 11,
    CapInt64Atomics = 12,
    CapInt16 = 22,
    CapImageGatherExtended = 25,
    CapClipDistance = 32,
    CapCullDistance = 33,
    CapImageCubeArray = 34,
    CapSampleRateShading = 35,
    CapInt8 = 39,
    CapInputAttachment = 40,
    CapSampled1D = 43,
    CapImage1D = 44,
    CapSampledCubeArray = 45,
    CapSampledBuffer = 46,
    CapImageBuffer = 47,
    CapStorageImageExtendedFormats = 49,
    CapImageQuery = 50,
    CapDerivativeControl = 51,
    CapStorageImageReadWithoutFormat = 55,
    CapStorageImageWriteWithoutFormat = 56,
    CapMultiViewport = 57,
    CapGroupNonUniform = 61,
    CapGroupNonUniformVote = 62,
    CapGroupNonUniformArithmetic = 63,
    CapGroupNonUniformBallot = 64,
    CapGroupNonUniformShuffle = 65,
    CapGroupNonUniformShuffleRelative = 66,
    CapGroupNonUniformClustered = 67,
    CapGroupNonUniformQuad = 68,
    CapGroupNonUniformRotateKHR = 6026,
    CapShaderLayer = 69,
    CapShaderViewportIndex = 70,
    CapUniformDecoration = 71,
    CapDrawParameters = 4427,
    CapStorageBuffer16BitAccess = 4433,
    CapUniformAndStorageBuffer16BitAccess = 4434,
    CapStoragePushConstant16 = 4435,
    CapStorageInputOutput16 = 4436,
    CapDeviceGroup = 4437,
    CapMultiView = 4439,
    CapVariablePointersStorageBuffer = 4441,
    CapVariablePointers = 4442,
    CapStorageBuffer8BitAccess = 4448,
    CapUniformAndStorageBuffer8BitAccess = 4449,
    CapStoragePushConstant8 = 4450,
    CapShaderViewportIndexLayerEXT = 5254,
    CapShaderNonUniform = 5301,
    CapRuntimeDescriptorArray = 5302,
    CapVulkanMemoryModel = 5345,
    CapPhysicalStorageBufferAddresses = 5347,
    CapDemoteToHelperInvocation = 5379,
    CapDotProductInputAll = 6016,
    CapDotProductInput4x8Bit = 6017,
    CapDotProductInput4x8BitPacked = 6018,
    CapDotProduct = 6019,
    CapCooperativeMatrixKHR = 6022,
    CapAtomicFloat16VectorNV = 5404,
    CapAtomicFloat32MinMaxEXT = 5612,
    CapAtomicFloat64MinMaxEXT = 5613,
    CapAtomicFloat16MinMaxEXT = 5616,
    CapAtomicFloat32AddEXT = 6033,
    CapAtomicFloat64AddEXT = 6034,
    CapAtomicFloat16AddEXT = 6095,
    CapExpectAssumeKHR = 5629,
    CapReplicatedCompositesEXT = 6024,
    CapFloatControls2 = 6029,
    CapStencilExportEXT = 5013,
    CapWorkgroupMemoryExplicitLayoutKHR = 4428,
    CapWorkgroupMemoryExplicitLayout8BitAccessKHR = 4429,
    CapWorkgroupMemoryExplicitLayout16BitAccessKHR = 4430,
};

// Incremental SPIR-V environment: capabilities/extensions/memory model are
// validated as declarations are parsed, then finalize() checks the module
// level requirements (Shader capability, memory model presence, implicit
// capability dependencies).
class SpirvEnvironment {
  public:
    bool init(const uint8_t* data, size_t size, std::string* error);

    bool add_capability(uint32_t capability, std::string* error);
    bool add_extension(const std::string& extension, std::string* error);
    bool add_memory_model(uint32_t addressing_model, uint32_t memory_model,
                          std::string* error);
    bool finalize(std::string* error);

    bool has_capability(uint32_t capability) const {
        return capabilities_.count(capability) != 0;
    }
    bool has_extension(const char* extension) const {
        return extensions_.count(extension) != 0;
    }
    uint32_t version() const { return header_.version; }
    const SpirvHeader& header() const { return header_; }
    bool has_memory_model() const { return saw_memory_model_; }

  private:
    SpirvHeader header_;
    std::set<uint32_t> capabilities_;
    std::set<std::string> extensions_;
    bool saw_memory_model_ = false;
    uint32_t addressing_model_ = 0;
    uint32_t memory_model_ = 0;
};

}  // namespace llvm_backend
}  // namespace aurora
