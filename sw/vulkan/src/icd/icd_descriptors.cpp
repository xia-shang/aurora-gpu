// Shader modules, descriptor layouts/pools/sets, and descriptor updates.
// (split from sw/vulkan/src/icd/icd.cpp; see icd_internal.hpp for shared declarations.)
#include "icd_internal.hpp"

// ---------------------------------------------------------------------------
// Shader modules
// ---------------------------------------------------------------------------

extern "C" VKAPI_ATTR VkResult VKAPI_CALL
vkCreateShaderModule(VkDevice device, const VkShaderModuleCreateInfo* pCreateInfo,
                     const VkAllocationCallbacks* pAllocator,
                     VkShaderModule* pShaderModule) {
    if (!valid_device(device) || !pCreateInfo || !pShaderModule)
        return VK_ERROR_INITIALIZATION_FAILED;
    if (pCreateInfo->sType !=
            VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO ||
        pCreateInfo->flags != 0 || pCreateInfo->pNext != nullptr) {
        ICD_ERROR("vkCreateShaderModule: bad sType or unsupported "
                  "flags/pNext");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (pCreateInfo->codeSize == 0 || pCreateInfo->codeSize % 4 != 0) {
        ICD_ERROR("vkCreateShaderModule: codeSize must be a non-zero multiple "
                  "of 4");
        return VK_ERROR_INVALID_SHADER_NV;
    }
    if (!pCreateInfo->pCode) {
        ICD_ERROR("vkCreateShaderModule: pCode is null");
        return VK_ERROR_INVALID_SHADER_NV;
    }
    std::string header_error;
    if (!aurora::validate_spirv_header(
            reinterpret_cast<const uint8_t*>(pCreateInfo->pCode),
            pCreateInfo->codeSize, &header_error)) {
        ICD_ERROR("vkCreateShaderModule: invalid SPIR-V module: %s",
                  header_error.c_str());
        return VK_ERROR_INVALID_SHADER_NV;
    }
    // SPIR-V environment version rules (Vulkan specification appendix
    // "Vulkan Environment for SPIR-V"): 1.0 supports SPIR-V 1.0, 1.1 supports
    // through 1.3, 1.2 through 1.5 and 1.3 through 1.6.  On 1.1 the
    // VK_KHR_spirv_1_4 extension enables SPIR-V 1.4.
    const VkDevice_T* dev = reinterpret_cast<const VkDevice_T*>(device);
    const uint32_t spirv_version = pCreateInfo->pCode[1];
    uint32_t max_spirv = 0x00010000u;
    if (dev->instance_api_version >= VK_API_VERSION_1_3)
        max_spirv = 0x00010600u;
    else if (dev->instance_api_version >= VK_API_VERSION_1_2)
        max_spirv = 0x00010500u;
    else if (dev->instance_api_version >= VK_API_VERSION_1_1)
        max_spirv = dev->enabled_extensions.count("VK_KHR_spirv_1_4")
                        ? 0x00010400u
                        : 0x00010300u;
    if (spirv_version > max_spirv) {
        ICD_ERROR("vkCreateShaderModule: SPIR-V %u.%u requires a newer Vulkan "
                  "API version or extension (active maximum is %u.%u)",
                  (spirv_version >> 16) & 0xFFu,
                  (spirv_version >> 8) & 0xFFu, (max_spirv >> 16) & 0xFFu,
                  (max_spirv >> 8) & 0xFFu);
        return VK_ERROR_INVALID_SHADER_NV;
    }
    VkShaderModule_T* m = new_obj_alloc<VkShaderModule_T>(pAllocator);
    if (!m) return VK_ERROR_OUT_OF_HOST_MEMORY;
    m->h.type = ObjType::ShaderModule;
    m->device = reinterpret_cast<VkDevice_T*>(device);
    m->code.resize(pCreateInfo->codeSize / 4);
    std::memcpy(m->code.data(), pCreateInfo->pCode, pCreateInfo->codeSize);
    *pShaderModule = reinterpret_cast<VkShaderModule>(m);
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR void VKAPI_CALL
vkDestroyShaderModule(VkDevice device, VkShaderModule shaderModule,
                      const VkAllocationCallbacks* pAllocator) {
    (void)pAllocator;
    if (!valid_device(device) || !shaderModule) return;
    VkShaderModule_T* m = reinterpret_cast<VkShaderModule_T*>(shaderModule);
    if (is_obj(&m->h, ObjType::ShaderModule)) free_obj(m);
}

// ---------------------------------------------------------------------------
// VK_EXT_shader_module_identifier
// ---------------------------------------------------------------------------

namespace {

// Clean-room SHA-256 (FIPS 180-4) used to derive the opaque 32-byte shader
// module identifier from the algorithm UUID and VkShaderModuleCreateInfo.
struct Sha256 {
    uint32_t state[8]{};
    uint8_t block[64]{};
    uint64_t total_bytes = 0;
    size_t block_len = 0;

    static uint32_t rotr(uint32_t x, uint32_t n) {
        return (x >> n) | (x << (32u - n));
    }

    void reset() {
        state[0] = 0x6a09e667u;
        state[1] = 0xbb67ae85u;
        state[2] = 0x3c6ef372u;
        state[3] = 0xa54ff53au;
        state[4] = 0x510e527fu;
        state[5] = 0x9b05688cu;
        state[6] = 0x1f83d9abu;
        state[7] = 0x5be0cd19u;
        total_bytes = 0;
        block_len = 0;
        std::memset(block, 0, sizeof block);
    }

    void transform(const uint8_t chunk[64]) {
        static const uint32_t k[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
            0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
            0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
            0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
            0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
            0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
            0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
            0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
            0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
        uint32_t w[64];
        for (uint32_t i = 0; i < 16; ++i) {
            const uint32_t j = i * 4;
            w[i] = (static_cast<uint32_t>(chunk[j]) << 24) |
                   (static_cast<uint32_t>(chunk[j + 1]) << 16) |
                   (static_cast<uint32_t>(chunk[j + 2]) << 8) |
                   static_cast<uint32_t>(chunk[j + 3]);
        }
        for (uint32_t i = 16; i < 64; ++i) {
            const uint32_t s0 =
                rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^
                (w[i - 15] >> 3);
            const uint32_t s1 =
                rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^
                (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
        uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
        for (uint32_t i = 0; i < 64; ++i) {
            const uint32_t s1 =
                rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ (~e & g);
            const uint32_t temp1 = h + s1 + ch + k[i] + w[i];
            const uint32_t s0 =
                rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t temp2 = s0 + maj;
            h = g;
            g = f;
            f = e;
            e = d + temp1;
            d = c;
            c = b;
            b = a;
            a = temp1 + temp2;
        }
        state[0] += a;
        state[1] += b;
        state[2] += c;
        state[3] += d;
        state[4] += e;
        state[5] += f;
        state[6] += g;
        state[7] += h;
    }

    void update(const uint8_t* data, size_t len) {
        total_bytes += static_cast<uint64_t>(len);
        while (len > 0) {
            const size_t take = std::min(len, sizeof(block) - block_len);
            std::memcpy(block + block_len, data, take);
            block_len += take;
            data += take;
            len -= take;
            if (block_len == sizeof(block)) {
                transform(block);
                block_len = 0;
            }
        }
    }

    void finish(uint8_t out[32]) {
        const uint64_t bit_len = total_bytes * 8u;
        const uint8_t pad_one = 0x80u;
        update(&pad_one, 1);
        const uint8_t zero = 0;
        while (block_len != 56) update(&zero, 1);
        uint8_t len_be[8];
        for (uint32_t i = 0; i < 8; ++i)
            len_be[i] =
                static_cast<uint8_t>(bit_len >> (56u - i * 8u));
        update(len_be, 8);
        for (uint32_t i = 0; i < 8; ++i) {
            out[i * 4] = static_cast<uint8_t>(state[i] >> 24);
            out[i * 4 + 1] = static_cast<uint8_t>(state[i] >> 16);
            out[i * 4 + 2] = static_cast<uint8_t>(state[i] >> 8);
            out[i * 4 + 3] = static_cast<uint8_t>(state[i]);
        }
    }
};

void clear_shader_module_identifier(VkShaderModuleIdentifierEXT* p) {
    p->identifierSize = 0;
    std::memset(p->identifier, 0, sizeof p->identifier);
}

bool validate_shader_module_create_info_for_identifier(
    const VkDevice_T* dev, const VkShaderModuleCreateInfo* pCreateInfo,
    const char* api) {
    if (!pCreateInfo) {
        ICD_ERROR("%s: pCreateInfo must not be null", api);
        return false;
    }
    if (pCreateInfo->sType != VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO) {
        ICD_ERROR("%s: pCreateInfo->sType must be "
                  "VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO", api);
        return false;
    }
    if (pCreateInfo->flags != 0 || pCreateInfo->pNext != nullptr) {
        ICD_ERROR("%s: non-zero flags or chained pNext on "
                  "VkShaderModuleCreateInfo are not supported", api);
        return false;
    }
    if (pCreateInfo->codeSize == 0 || pCreateInfo->codeSize % 4 != 0) {
        ICD_ERROR("%s: codeSize must be a non-zero multiple of 4", api);
        return false;
    }
    if (!pCreateInfo->pCode) {
        ICD_ERROR("%s: pCode must not be null", api);
        return false;
    }
    std::string header_error;
    if (!aurora::validate_spirv_header(
            reinterpret_cast<const uint8_t*>(pCreateInfo->pCode),
            pCreateInfo->codeSize, &header_error)) {
        ICD_ERROR("%s: invalid SPIR-V module: %s", api,
                  header_error.c_str());
        return false;
    }
    // Match the environment-version rules enforced by vkCreateShaderModule so
    // module and create-info identifier queries accept the same inputs.
    uint32_t max_spirv = 0x00010000u;
    if (dev->instance_api_version >= VK_API_VERSION_1_3)
        max_spirv = 0x00010600u;
    else if (dev->instance_api_version >= VK_API_VERSION_1_2)
        max_spirv = 0x00010500u;
    else if (dev->instance_api_version >= VK_API_VERSION_1_1)
        max_spirv = dev->enabled_extensions.count("VK_KHR_spirv_1_4")
                        ? 0x00010400u
                        : 0x00010300u;
    const uint32_t spirv_version = pCreateInfo->pCode[1];
    if (spirv_version > max_spirv) {
        ICD_ERROR("%s: SPIR-V %u.%u requires a newer Vulkan API version or "
                  "extension (active maximum is %u.%u)", api,
                  (spirv_version >> 16) & 0xFFu,
                  (spirv_version >> 8) & 0xFFu, (max_spirv >> 16) & 0xFFu,
                  (max_spirv >> 8) & 0xFFu);
        return false;
    }
    return true;
}

void compute_shader_module_identifier(uint32_t flags, uint64_t code_size,
                                      const uint32_t* p_code,
                                      VkShaderModuleIdentifierEXT* out) {
    Sha256 sha;
    sha.reset();
    sha.update(kAuroraShaderModuleIdentifierAlgorithmUUID, VK_UUID_SIZE);
    uint8_t header[12];
    header[0] = static_cast<uint8_t>(flags);
    header[1] = static_cast<uint8_t>(flags >> 8);
    header[2] = static_cast<uint8_t>(flags >> 16);
    header[3] = static_cast<uint8_t>(flags >> 24);
    for (uint32_t i = 0; i < 8; ++i)
        header[4 + i] =
            static_cast<uint8_t>(code_size >> (i * 8u));
    sha.update(header, sizeof header);
    sha.update(reinterpret_cast<const uint8_t*>(p_code),
               static_cast<size_t>(code_size));
    uint8_t digest[VK_MAX_SHADER_MODULE_IDENTIFIER_SIZE_EXT];
    sha.finish(digest);
    clear_shader_module_identifier(out);
    out->sType = VK_STRUCTURE_TYPE_SHADER_MODULE_IDENTIFIER_EXT;
    out->pNext = nullptr;
    out->identifierSize = VK_MAX_SHADER_MODULE_IDENTIFIER_SIZE_EXT;
    std::memcpy(out->identifier, digest,
                VK_MAX_SHADER_MODULE_IDENTIFIER_SIZE_EXT);
}

}  // namespace

extern "C" VKAPI_ATTR void VKAPI_CALL vkGetShaderModuleIdentifierEXT(
    VkDevice device, VkShaderModule shaderModule,
    VkShaderModuleIdentifierEXT* pIdentifier) {
    if (!valid_device(device) || !pIdentifier) return;
    clear_shader_module_identifier(pIdentifier);
    VkDevice_T* d = reinterpret_cast<VkDevice_T*>(device);
    if (!d->shader_module_identifier ||
        d->enabled_extensions.count("VK_EXT_shader_module_identifier") == 0) {
        ICD_ERROR("vkGetShaderModuleIdentifierEXT: requires the "
                  "shaderModuleIdentifier feature from "
                  "VK_EXT_shader_module_identifier");
        return;
    }
    if (!shaderModule) {
        ICD_ERROR("vkGetShaderModuleIdentifierEXT: shaderModule must not be "
                  "VK_NULL_HANDLE");
        return;
    }
    VkShaderModule_T* m = reinterpret_cast<VkShaderModule_T*>(shaderModule);
    if (!is_obj(&m->h, ObjType::ShaderModule) || m->device != d) {
        ICD_ERROR("vkGetShaderModuleIdentifierEXT: invalid shader module "
                  "handle or wrong device");
        return;
    }
    compute_shader_module_identifier(
        0u, static_cast<uint64_t>(m->code.size()) * 4u, m->code.data(),
        pIdentifier);
}

extern "C" VKAPI_ATTR void VKAPI_CALL
vkGetShaderModuleCreateInfoIdentifierEXT(
    VkDevice device, const VkShaderModuleCreateInfo* pCreateInfo,
    VkShaderModuleIdentifierEXT* pIdentifier) {
    if (!valid_device(device) || !pIdentifier) return;
    clear_shader_module_identifier(pIdentifier);
    VkDevice_T* d = reinterpret_cast<VkDevice_T*>(device);
    if (!d->shader_module_identifier ||
        d->enabled_extensions.count("VK_EXT_shader_module_identifier") == 0) {
        ICD_ERROR("vkGetShaderModuleCreateInfoIdentifierEXT: requires the "
                  "shaderModuleIdentifier feature from "
                  "VK_EXT_shader_module_identifier");
        return;
    }
    if (!validate_shader_module_create_info_for_identifier(
            d, pCreateInfo, "vkGetShaderModuleCreateInfoIdentifierEXT"))
        return;
    compute_shader_module_identifier(
        static_cast<uint32_t>(pCreateInfo->flags),
        static_cast<uint64_t>(pCreateInfo->codeSize), pCreateInfo->pCode,
        pIdentifier);
}

// ---------------------------------------------------------------------------
// Descriptors
// ---------------------------------------------------------------------------

namespace {

// Validate one VkMutableDescriptorTypeListEXT and copy its concrete types.
bool parse_mutable_descriptor_list(const VkMutableDescriptorTypeListEXT& list,
                                   std::vector<VkDescriptorType>* out,
                                   std::string* error) {
    if (out) out->clear();
    auto fail = [&](const std::string& msg) {
        if (error) *error = msg;
        return false;
    };
    if (list.descriptorTypeCount > 0 && !list.pDescriptorTypes)
        return fail("descriptorTypeCount is " +
                    std::to_string(list.descriptorTypeCount) +
                    " but pDescriptorTypes is null");
    std::vector<VkDescriptorType> types;
    types.reserve(list.descriptorTypeCount);
    for (uint32_t k = 0; k < list.descriptorTypeCount; ++k) {
        const VkDescriptorType t = list.pDescriptorTypes[k];
        if (t == VK_DESCRIPTOR_TYPE_MUTABLE_EXT)
            return fail("pDescriptorTypes[" + std::to_string(k) +
                        "] contains VK_DESCRIPTOR_TYPE_MUTABLE_EXT");
        if (t == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC ||
            t == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC)
            return fail("pDescriptorTypes[" + std::to_string(k) +
                        "] contains a forbidden dynamic buffer type");
        if (t == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK)
            return fail("pDescriptorTypes[" + std::to_string(k) +
                        "] contains VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK");
        if (!aurora::descriptors::mutable_list_type_supported(t))
            return fail("pDescriptorTypes[" + std::to_string(k) +
                        "] contains unsupported descriptor type " +
                        std::to_string(static_cast<int>(t)));
        for (VkDescriptorType seen : types)
            if (seen == t)
                return fail("pDescriptorTypes[" + std::to_string(k) +
                            "] duplicates descriptor type " +
                            std::to_string(static_cast<int>(t)));
        types.push_back(t);
    }
    if (out) *out = std::move(types);
    return true;
}

std::vector<VkDescriptorType> supported_mutable_type_universe() {
    return {
        VK_DESCRIPTOR_TYPE_SAMPLER,
        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
        VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
        VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
        VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
        VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER,
        VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT,
    };
}

bool mutable_type_set_contains(const std::vector<VkDescriptorType>& types,
                               VkDescriptorType type) {
    return std::find(types.begin(), types.end(), type) != types.end();
}

bool mutable_type_set_subset(const std::vector<VkDescriptorType>& sub,
                             const std::vector<VkDescriptorType>& super) {
    for (VkDescriptorType t : sub)
        if (!mutable_type_set_contains(super, t)) return false;
    return true;
}

// True when the binding exposes `type` either directly or through its
// VK_DESCRIPTOR_TYPE_MUTABLE_EXT list.
bool layout_binding_allows_type(const LayoutBinding& lb,
                                VkDescriptorType type) {
    if (lb.type != VK_DESCRIPTOR_TYPE_MUTABLE_EXT) return lb.type == type;
    return mutable_type_set_contains(lb.mutable_types, type);
}

}  // namespace

// Internal reference counting for descriptor set layouts.  Public handles
// become invalid (and stale-handle calls reject) as soon as
// vkDestroyDescriptorSetLayout runs, but pipeline layouts and descriptor sets
// created from the layout keep a reference to the immutable binding table so
// the documented "destroy layout after creating pipeline layout" lifetime
// pattern remains safe.
void add_descriptor_set_layout_ref(VkDescriptorSetLayout_T* layout) {
    if (!layout || layout->h.magic != kMagic ||
        layout->h.type != ObjType::DescriptorSetLayout)
        return;
    if (layout->device) {
        std::lock_guard<std::recursive_mutex> lock(
            layout->device->descriptor_mutex);
        ++layout->internal_refs;
    } else {
        ++layout->internal_refs;
    }
}

void release_descriptor_set_layout_ref(VkDescriptorSetLayout_T* layout) {
    if (!layout) return;
    if (layout->h.magic != kMagic ||
        layout->h.type != ObjType::DescriptorSetLayout)
        return;
    if (layout->device) {
        std::lock_guard<std::recursive_mutex> lock(
            layout->device->descriptor_mutex);
        if (layout->internal_refs > 0) --layout->internal_refs;
        if (layout->destroyed && layout->internal_refs == 0)
            free_obj(layout);
    } else {
        if (layout->internal_refs > 0) --layout->internal_refs;
        if (layout->destroyed && layout->internal_refs == 0)
            free_obj(layout);
    }
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkCreateDescriptorSetLayout(
    VkDevice device, const VkDescriptorSetLayoutCreateInfo* pCreateInfo,
    const VkAllocationCallbacks* pAllocator, VkDescriptorSetLayout* pSetLayout) {
    if (pSetLayout) *pSetLayout = VK_NULL_HANDLE;
    if (!valid_device(device) || !pCreateInfo || !pSetLayout)
        return VK_ERROR_INITIALIZATION_FAILED;
    if (pCreateInfo->sType !=
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO) {
        ICD_ERROR("vkCreateDescriptorSetLayout: bad sType");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    VkDevice_T* dev = reinterpret_cast<VkDevice_T*>(device);
    const VkDescriptorSetLayoutCreateFlags supported_layout_flags =
        VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT |
        VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
    if ((pCreateInfo->flags & ~supported_layout_flags) != 0) {
        ICD_ERROR("vkCreateDescriptorSetLayout: layout create flags 0x%x are "
                  "not supported (accepted: UPDATE_AFTER_BIND_POOL_BIT 0x2 "
                  "and PUSH_DESCRIPTOR_BIT_KHR 0x1)",
                  static_cast<unsigned>(pCreateInfo->flags));
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    const bool push_descriptor =
        (pCreateInfo->flags &
         VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR) != 0;
    if (push_descriptor &&
        dev->enabled_extensions.count("VK_KHR_push_descriptor") == 0) {
        ICD_ERROR("vkCreateDescriptorSetLayout: "
                  "VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR "
                  "requires the VK_KHR_push_descriptor extension to be "
                  "enabled at device creation");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (pCreateInfo->bindingCount > 0 && !pCreateInfo->pBindings) {
        ICD_ERROR("vkCreateDescriptorSetLayout: null pBindings with count %u",
                  pCreateInfo->bindingCount);
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    const VkDescriptorSetLayoutBindingFlagsCreateInfo* flags_info = nullptr;
    const VkMutableDescriptorTypeCreateInfoEXT* mutable_info = nullptr;
    for (const VkBaseInStructure* s = reinterpret_cast<const VkBaseInStructure*>(
             pCreateInfo->pNext);
         s; s = s->pNext) {
        if (s->sType ==
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO) {
            if (flags_info) {
                ICD_ERROR("vkCreateDescriptorSetLayout: duplicate binding "
                          "flags create info");
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            flags_info = reinterpret_cast<
                const VkDescriptorSetLayoutBindingFlagsCreateInfo*>(s);
        } else if (s->sType ==
                   VK_STRUCTURE_TYPE_MUTABLE_DESCRIPTOR_TYPE_CREATE_INFO_EXT) {
            if (mutable_info) {
                ICD_ERROR("vkCreateDescriptorSetLayout: duplicate "
                          "VkMutableDescriptorTypeCreateInfoEXT in pNext");
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if (!dev->mutable_descriptor_type) {
                ICD_ERROR("vkCreateDescriptorSetLayout: "
                          "VkMutableDescriptorTypeCreateInfoEXT requires the "
                          "VK_EXT_mutable_descriptor_type extension and "
                          "mutableDescriptorType feature to be enabled at "
                          "device creation");
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            mutable_info = reinterpret_cast<
                const VkMutableDescriptorTypeCreateInfoEXT*>(s);
        } else {
            ICD_ERROR("vkCreateDescriptorSetLayout: unsupported pNext "
                      "structure sType %u", static_cast<unsigned>(s->sType));
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
    }
    std::vector<std::vector<VkDescriptorType>> mutable_lists;
    if (mutable_info) {
        if (mutable_info->mutableDescriptorTypeListCount > 0 &&
            !mutable_info->pMutableDescriptorTypeLists) {
            ICD_ERROR("vkCreateDescriptorSetLayout: null "
                      "pMutableDescriptorTypeLists with count %u",
                      mutable_info->mutableDescriptorTypeListCount);
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        mutable_lists.reserve(mutable_info->mutableDescriptorTypeListCount);
        for (uint32_t j = 0;
             j < mutable_info->mutableDescriptorTypeListCount; ++j) {
            std::vector<VkDescriptorType> types;
            std::string list_error;
            if (!parse_mutable_descriptor_list(
                    mutable_info->pMutableDescriptorTypeLists[j], &types,
                    &list_error)) {
                ICD_ERROR("vkCreateDescriptorSetLayout: mutable descriptor "
                          "type list %u is invalid: %s",
                          j, list_error.c_str());
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            mutable_lists.push_back(std::move(types));
        }
    }
    if (flags_info &&
        flags_info->bindingCount != 0 &&
        flags_info->bindingCount != pCreateInfo->bindingCount) {
        ICD_ERROR("vkCreateDescriptorSetLayout: bindingFlags count %u does "
                  "not match bindingCount %u", flags_info->bindingCount,
                  pCreateInfo->bindingCount);
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (flags_info && flags_info->bindingCount != 0 &&
        !flags_info->pBindingFlags) {
        ICD_ERROR("vkCreateDescriptorSetLayout: null pBindingFlags with "
                  "bindingCount %u", flags_info->bindingCount);
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    VkDescriptorSetLayout_T* l =
        new_obj_alloc<VkDescriptorSetLayout_T>(pAllocator);
    if (!l) return VK_ERROR_OUT_OF_HOST_MEMORY;
    l->h.type = ObjType::DescriptorSetLayout;
    l->device = dev;
    l->flags = pCreateInfo->flags;
    uint32_t highest_binding = 0;
    for (uint32_t i = 0; i < pCreateInfo->bindingCount; ++i)
        highest_binding = std::max(highest_binding, pCreateInfo->pBindings[i].binding);
    uint32_t inline_binding_count = 0;
    uint32_t inline_byte_count = 0;
    uint32_t inline_stage_count[3] = {0, 0, 0};
    uint64_t push_descriptor_total = 0;
    uint64_t set_descriptor_total = 0;
    bool any_update_after_bind = false;
    bool any_dynamic_buffer_type = false;
    for (uint32_t i = 0; i < pCreateInfo->bindingCount; ++i) {
        const VkDescriptorSetLayoutBinding& b = pCreateInfo->pBindings[i];
        for (uint32_t j = 0; j < i; ++j)
            if (pCreateInfo->pBindings[j].binding == b.binding) {
                ICD_ERROR("vkCreateDescriptorSetLayout: duplicate binding %u",
                          b.binding);
                l->destroyed = true;
                free_obj(l);
                return VK_ERROR_INITIALIZATION_FAILED;
            }
        const bool mutable_binding =
            aurora::descriptors::is_mutable_descriptor_type(b.descriptorType);
        if (!aurora::descriptors::type_supported(b.descriptorType) &&
            !mutable_binding) {
            ICD_ERROR("vkCreateDescriptorSetLayout: descriptor type %d is not "
                      "supported (storage/uniform buffer, dynamic storage/"
                      "uniform buffer, combined/sampled/storage image, "
                      "uniform/storage texel buffer, input attachment, "
                      "sampler, inline uniform block and mutable)",
                      static_cast<int>(b.descriptorType));
            l->destroyed = true;
            free_obj(l);
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (mutable_binding) {
            if (!dev->mutable_descriptor_type) {
                // VUID-VkDescriptorSetLayoutCreateInfo-mutableDescriptorType-
                // 04595.
                ICD_ERROR("vkCreateDescriptorSetLayout: binding %u uses "
                          "VK_DESCRIPTOR_TYPE_MUTABLE_EXT but the "
                          "mutableDescriptorType feature (and "
                          "VK_EXT_mutable_descriptor_type) is not enabled at "
                          "device creation", b.binding);
                l->destroyed = true;
                free_obj(l);
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            if (push_descriptor) {
                // VUID-VkDescriptorSetLayoutCreateInfo-flags-04591.
                ICD_ERROR("vkCreateDescriptorSetLayout: a push descriptor "
                          "layout binding %u must not use "
                          "VK_DESCRIPTOR_TYPE_MUTABLE_EXT", b.binding);
                l->destroyed = true;
                free_obj(l);
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            if (b.pImmutableSamplers != nullptr) {
                // VUID-VkDescriptorSetLayoutCreateInfo-descriptorType-04594
                // and VUID-VkDescriptorSetLayoutBinding-descriptorType-04605.
                ICD_ERROR("vkCreateDescriptorSetLayout: mutable binding %u "
                          "must have pImmutableSamplers == NULL", b.binding);
                l->destroyed = true;
                free_obj(l);
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            if (!mutable_info || i >= mutable_lists.size()) {
                // VUID-VkDescriptorSetLayoutCreateInfo-pBindings-07303.
                ICD_ERROR("vkCreateDescriptorSetLayout: mutable binding %u "
                          "requires VkMutableDescriptorTypeCreateInfoEXT with "
                          "mutableDescriptorTypeListCount > %u",
                          b.binding, i);
                l->destroyed = true;
                free_obj(l);
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if (mutable_lists[i].empty()) {
                // VUID-VkMutableDescriptorTypeListEXT-descriptorTypeCount-
                // 04597.
                ICD_ERROR("vkCreateDescriptorSetLayout: mutable binding %u "
                          "requires a non-empty descriptor type list",
                          b.binding);
                l->destroyed = true;
                free_obj(l);
                return VK_ERROR_INITIALIZATION_FAILED;
            }
        } else if (i < mutable_lists.size() && !mutable_lists[i].empty()) {
            // VUID-VkMutableDescriptorTypeListEXT-descriptorTypeCount-04599.
            ICD_ERROR("vkCreateDescriptorSetLayout: non-mutable binding %u "
                      "must have an empty descriptor type list in "
                      "VkMutableDescriptorTypeCreateInfoEXT", b.binding);
            l->destroyed = true;
            free_obj(l);
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        const bool inline_type =
            aurora::descriptors::is_inline_uniform_block(b.descriptorType);
        const bool dynamic_buffer =
            aurora::descriptors::is_dynamic_buffer(b.descriptorType);
        if (dynamic_buffer) any_dynamic_buffer_type = true;
        if (push_descriptor && dynamic_buffer) {
            // VUID-VkDescriptorSetLayoutCreateInfo-flags-00280.
            ICD_ERROR("vkCreateDescriptorSetLayout: a push descriptor layout "
                      "must not declare dynamic buffer binding %u "
                      "(descriptor type %d)",
                      b.binding, static_cast<int>(b.descriptorType));
            l->destroyed = true;
            free_obj(l);
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (push_descriptor && inline_type) {
            // VUID-VkDescriptorSetLayoutCreateInfo-flags-02208.
            ICD_ERROR("vkCreateDescriptorSetLayout: a push descriptor layout "
                      "must not declare an inline uniform block binding %u",
                      b.binding);
            l->destroyed = true;
            free_obj(l);
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (inline_type && !dev->inline_uniform_block) {
            // VUID-VkDescriptorSetLayoutBinding-descriptorType-04604.
            ICD_ERROR("vkCreateDescriptorSetLayout: "
                      "VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK requires the "
                      "inlineUniformBlock feature to be enabled at device "
                      "creation");
            l->destroyed = true;
            free_obj(l);
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        // descriptorCount == 0 marks a reserved binding entry; its type,
        // stage flags and pImmutableSamplers are not used by any shader and
        // it consumes no descriptors from a pool (VkDescriptorSetLayoutBinding
        // explicitly permits this and CTS exercises reserved holes between
        // active bindings).
        const bool reserved = b.descriptorCount == 0;
        if (!reserved) {
            const VkShaderStageFlags supported_stages =
                VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT |
                VK_SHADER_STAGE_COMPUTE_BIT;
            if (b.descriptorType == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT) {
                // VUID-VkDescriptorSetLayoutBinding-descriptorType-01510.
                // Input attachments are consumed only by the fragment stage;
                // VK_SHADER_STAGE_ALL / ALL_GRAPHICS include the fragment bit
                // and are accepted by the conformance suite.
                const bool input_stage_ok =
                    b.stageFlags == 0 ||
                    b.stageFlags == VK_SHADER_STAGE_FRAGMENT_BIT ||
                    b.stageFlags == VK_SHADER_STAGE_ALL_GRAPHICS ||
                    b.stageFlags == VK_SHADER_STAGE_ALL;
                if (!input_stage_ok) {
                    ICD_ERROR("vkCreateDescriptorSetLayout: input attachment "
                              "binding %u stageFlags 0x%x must be 0, "
                              "VK_SHADER_STAGE_FRAGMENT_BIT, ALL_GRAPHICS or "
                              "ALL", b.binding,
                              static_cast<unsigned>(b.stageFlags));
                    l->destroyed = true;
                    free_obj(l);
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
            } else {
                const bool stage_flags_ok =
                    b.stageFlags != 0 &&
                    (((b.stageFlags & ~supported_stages) == 0) ||
                     b.stageFlags == VK_SHADER_STAGE_ALL ||
                     b.stageFlags == VK_SHADER_STAGE_ALL_GRAPHICS);
                if (!stage_flags_ok) {
                    ICD_ERROR("vkCreateDescriptorSetLayout: binding %u has "
                              "unsupported stageFlags 0x%x", b.binding,
                              static_cast<unsigned>(b.stageFlags));
                    l->destroyed = true;
                    free_obj(l);
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
            }
        }
        if (inline_type && !reserved) {
            // VUID-VkDescriptorSetLayoutBinding-descriptorType-02209 and
            // 08004: descriptorCount is the block size in bytes, a multiple
            // of 4 bounded by maxInlineUniformBlockSize.
            if ((b.descriptorCount % 4) != 0) {
                ICD_ERROR("vkCreateDescriptorSetLayout: inline uniform block "
                          "binding %u descriptorCount %u is not a multiple of "
                          "4 bytes", b.binding, b.descriptorCount);
                l->destroyed = true;
                free_obj(l);
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            if (b.descriptorCount > kMaxInlineUniformBlockSize) {
                ICD_ERROR("vkCreateDescriptorSetLayout: inline uniform block "
                          "binding %u descriptorCount %u exceeds "
                          "maxInlineUniformBlockSize %u", b.binding,
                          b.descriptorCount, kMaxInlineUniformBlockSize);
                l->destroyed = true;
                free_obj(l);
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
        }
        if (!inline_type && !reserved && b.descriptorCount > 32) {
            ICD_ERROR("vkCreateDescriptorSetLayout: descriptorCount %u "
                      "exceeds the bounded 32-element descriptor-array limit "
                      "(VK_DESCRIPTOR_TYPE %d binding %u)",
                      b.descriptorCount, static_cast<int>(b.descriptorType),
                      b.binding);
            l->destroyed = true;
            free_obj(l);
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        // Maintenance3 maxPerSetDescriptors: inline uniform block bindings
        // count as one descriptor each; other bindings count descriptorCount.
        // Reserved descriptorCount==0 bindings charge nothing.
        if (!reserved)
            set_descriptor_total += inline_type ? 1u : b.descriptorCount;
        if (set_descriptor_total > kMaxPerSetDescriptors) {
            ICD_ERROR("vkCreateDescriptorSetLayout: layout declares more than "
                      "maxPerSetDescriptors (%u) descriptor(s)",
                      kMaxPerSetDescriptors);
            l->destroyed = true;
            free_obj(l);
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (push_descriptor) {
            push_descriptor_total += b.descriptorCount;
            if (push_descriptor_total > kMaxPushDescriptors) {
                // VUID-VkDescriptorSetLayoutCreateInfo-flags-00281.
                ICD_ERROR("vkCreateDescriptorSetLayout: push descriptor layout "
                          "uses %llu descriptors across all bindings, "
                          "maxPushDescriptors is %u",
                          static_cast<unsigned long long>(
                              push_descriptor_total),
                          kMaxPushDescriptors);
                l->destroyed = true;
                free_obj(l);
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
        }
        LayoutBinding lb;
        lb.binding = b.binding;
        lb.type = b.descriptorType;
        lb.count = b.descriptorCount;
        lb.stages = b.stageFlags;
        if (mutable_binding && i < mutable_lists.size())
            lb.mutable_types = mutable_lists[i];
        // Immutable samplers (VUID-VkDescriptorSetLayoutBinding-
        // descriptorType-00282).  pImmutableSamplers is ignored for other
        // descriptor types and for zero-count reserved bindings.
        if (!reserved &&
            aurora::descriptors::supports_immutable_samplers(b.descriptorType) &&
            b.pImmutableSamplers != nullptr) {
            bool saw_ycbcr = false;
            bool first_ycbcr = false;
            for (uint32_t e = 0; e < b.descriptorCount; ++e) {
                VkSampler_T* s = reinterpret_cast<VkSampler_T*>(
                    b.pImmutableSamplers[e]);
                if (!is_obj(&s->h, ObjType::Sampler) || s->device != dev) {
                    ICD_ERROR("vkCreateDescriptorSetLayout: binding %u "
                              "immutable sampler %u is not a valid sampler "
                              "created on this device", b.binding, e);
                    l->destroyed = true;
                    free_obj(l);
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                if (s->border_color == VK_BORDER_COLOR_FLOAT_CUSTOM_EXT ||
                    s->border_color == VK_BORDER_COLOR_INT_CUSTOM_EXT) {
                    ICD_ERROR("vkCreateDescriptorSetLayout: binding %u "
                              "immutable sampler %u uses a custom border "
                              "color", b.binding, e);
                    l->destroyed = true;
                    free_obj(l);
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                const bool ycbcr = s->has_ycbcr;
                if (b.descriptorType == VK_DESCRIPTOR_TYPE_SAMPLER && ycbcr) {
                    // VUID-VkDescriptorSetLayoutBinding-descriptorType-12215.
                    ICD_ERROR("vkCreateDescriptorSetLayout: SAMPLER binding %u "
                              "immutable sampler %u enables YCbCr conversion",
                              b.binding, e);
                    l->destroyed = true;
                    free_obj(l);
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                if (e == 0) first_ycbcr = ycbcr;
                else if (ycbcr != first_ycbcr || (ycbcr && !saw_ycbcr)) {
                    // VUID-VkDescriptorSetLayoutBinding-descriptorType-12200:
                    // combined image sampler immutable samplers must either
                    // all enable YCbCr conversion or none may.
                    ICD_ERROR("vkCreateDescriptorSetLayout: COMBINED_IMAGE_"
                              "SAMPLER binding %u immutable samplers mix "
                              "YCbCr-conversion and non-YCbCr samplers",
                              b.binding);
                    l->destroyed = true;
                    free_obj(l);
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                if (ycbcr) saw_ycbcr = true;
                lb.immutable_samplers.push_back(s);
                lb.immutable_sampler_ids.push_back(s->h.object_id);
            }
        }
        if (flags_info) {
            lb.flags = flags_info->pBindingFlags[i];
            const VkDescriptorBindingFlags supported_binding_flags =
                VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT |
                VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT |
                VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT;
            if (lb.flags & ~(supported_binding_flags |
                             VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT)) {
                ICD_ERROR("vkCreateDescriptorSetLayout: unsupported descriptor "
                          "binding flags 0x%x",
                          static_cast<unsigned>(lb.flags));
                l->destroyed = true;
                free_obj(l);
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            if (push_descriptor &&
                (lb.flags & (VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT |
                             VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT |
                             VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT))) {
                // VUID-VkDescriptorSetLayoutBindingFlagsCreateInfo-flags-03003.
                ICD_ERROR("vkCreateDescriptorSetLayout: a push descriptor "
                          "layout binding %u must not set UPDATE_AFTER_BIND, "
                          "UPDATE_UNUSED_WHILE_PENDING or VARIABLE_"
                          "DESCRIPTOR_COUNT binding flags", b.binding);
                l->destroyed = true;
                free_obj(l);
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            if ((lb.flags &
                 VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT) &&
                !dev->descriptor_binding_update_unused_while_pending) {
                ICD_ERROR("vkCreateDescriptorSetLayout: binding %u uses "
                          "UPDATE_UNUSED_WHILE_PENDING but the "
                          "descriptorBindingUpdateUnusedWhilePending feature "
                          "is not enabled", b.binding);
                l->destroyed = true;
                free_obj(l);
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            if ((lb.flags & VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT)) {
                any_update_after_bind = true;
                if (!(pCreateInfo->flags &
                      VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT)) {
                    // VUID-VkDescriptorSetLayoutCreateInfo-flags-03000.
                    ICD_ERROR("vkCreateDescriptorSetLayout: binding %u uses "
                              "UPDATE_AFTER_BIND without the layout "
                              "UPDATE_AFTER_BIND_POOL_BIT", b.binding);
                    l->destroyed = true;
                    free_obj(l);
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                auto uab_concrete_supported = [&](VkDescriptorType type) {
                    return (type == VK_DESCRIPTOR_TYPE_SAMPLER ||
                            type ==
                                VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER ||
                            type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE)
                               ? dev->descriptor_binding_sampled_image_update_after_bind
                           : type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
                               ? dev->descriptor_binding_storage_image_update_after_bind
                           : type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
                               ? dev->descriptor_binding_storage_buffer_update_after_bind
                           : type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER
                               ? dev->descriptor_binding_uniform_buffer_update_after_bind
                           : type ==
                                     VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER
                               ? dev->descriptor_binding_uniform_texel_buffer_update_after_bind
                           : type ==
                                     VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER
                               ? dev->descriptor_binding_storage_texel_buffer_update_after_bind
                           : type ==
                                     VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK
                               ? dev->descriptor_binding_inline_uniform_block_update_after_bind
                               : false;
                };
                bool uab_type_supported = false;
                if (mutable_binding) {
                    // VK_EXT_mutable_descriptor_type: UPDATE_AFTER_BIND with
                    // MUTABLE_EXT requires the corresponding update-after-bind
                    // feature for every listed concrete descriptor type.
                    uab_type_supported = !lb.mutable_types.empty();
                    for (VkDescriptorType t : lb.mutable_types)
                        if (!uab_concrete_supported(t))
                            uab_type_supported = false;
                } else {
                    uab_type_supported =
                        uab_concrete_supported(b.descriptorType);
                }
                if (!uab_type_supported) {
                    ICD_ERROR("vkCreateDescriptorSetLayout: binding %u "
                              "descriptorType %d cannot use UPDATE_AFTER_BIND "
                              "(required feature not enabled or type "
                              "forbidden by VkDescriptorSetLayoutBindingFlags"
                              "CreateInfo VUIDs 03005..03011/02211)",
                              b.binding, static_cast<int>(b.descriptorType));
                    l->destroyed = true;
                    free_obj(l);
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
            }
            if ((lb.flags & VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT) &&
                !dev->descriptor_binding_partially_bound) {
                ICD_ERROR("vkCreateDescriptorSetLayout: binding %u uses "
                          "PARTIALLY_BOUND but the "
                          "descriptorBindingPartiallyBound feature is not "
                          "enabled at device creation", b.binding);
                l->destroyed = true;
                free_obj(l);
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            lb.variable_count =
                (lb.flags &
                 VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT) != 0;
            if (lb.variable_count) {
                if (!dev->descriptor_binding_variable_descriptor_count) {
                    ICD_ERROR("vkCreateDescriptorSetLayout: binding %u uses "
                              "VARIABLE_DESCRIPTOR_COUNT but the "
                              "descriptorBindingVariableDescriptorCount "
                              "feature is not enabled at device creation",
                              b.binding);
                    l->destroyed = true;
                    free_obj(l);
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                if (b.binding != highest_binding) {
                    ICD_ERROR("vkCreateDescriptorSetLayout: a variable-count "
                              "binding must be the highest binding");
                    l->destroyed = true;
                    free_obj(l);
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                if (dynamic_buffer) {
                    // VUID-VkDescriptorSetLayoutBindingFlagsCreateInfo-
                    // pBindingFlags-03015.
                    ICD_ERROR("vkCreateDescriptorSetLayout: variable "
                              "descriptor count with dynamic buffer bindings "
                              "is not supported (forbidden by VUID-03015)");
                    l->destroyed = true;
                    free_obj(l);
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
            }
        }
        if (inline_type && !reserved) {
            ++inline_binding_count;
            inline_byte_count += b.descriptorCount;
            uint32_t stage_mask = 0;
            if (b.stageFlags == VK_SHADER_STAGE_ALL ||
                b.stageFlags == VK_SHADER_STAGE_ALL_GRAPHICS)
                stage_mask = 0x7u;
            else {
                if (b.stageFlags & VK_SHADER_STAGE_VERTEX_BIT)
                    stage_mask |= 1u;
                if (b.stageFlags & VK_SHADER_STAGE_FRAGMENT_BIT)
                    stage_mask |= 2u;
                if (b.stageFlags & VK_SHADER_STAGE_COMPUTE_BIT)
                    stage_mask |= 4u;
            }
            for (uint32_t st = 0; st < 3; ++st) {
                if (stage_mask & (1u << st)) {
                    if (++inline_stage_count[st] >
                        kMaxPerStageInlineUniformBlocks) {
                        ICD_ERROR("vkCreateDescriptorSetLayout: set uses more "
                                  "than maxPerStageDescriptorInlineUniformBlocks "
                                  "%u in stage slot %u",
                                  kMaxPerStageInlineUniformBlocks, st);
                        l->destroyed = true;
                        free_obj(l);
                        return VK_ERROR_FEATURE_NOT_PRESENT;
                    }
                }
            }
            if (inline_binding_count > kMaxDescriptorSetInlineUniformBlocks) {
                ICD_ERROR("vkCreateDescriptorSetLayout: set uses %u inline "
                          "uniform blocks, maxDescriptorSetInlineUniformBlocks "
                          "is %u", inline_binding_count,
                          kMaxDescriptorSetInlineUniformBlocks);
                l->destroyed = true;
                free_obj(l);
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            if (inline_byte_count > kMaxInlineUniformTotalSize) {
                ICD_ERROR("vkCreateDescriptorSetLayout: inline uniform blocks "
                          "total %u bytes, maxInlineUniformTotalSize is %u",
                          inline_byte_count, kMaxInlineUniformTotalSize);
                l->destroyed = true;
                free_obj(l);
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
        }
        l->bindings.push_back(std::move(lb));
    }
    // VUID-VkDescriptorSetLayoutCreateInfo-descriptorType-03001: a layout
    // with any update-after-bind binding cannot include dynamic buffer types.
    if (any_update_after_bind && any_dynamic_buffer_type) {
        ICD_ERROR("vkCreateDescriptorSetLayout: a layout with UPDATE_AFTER_"
                  "BIND bindings must not declare dynamic buffer bindings");
        l->destroyed = true;
        free_obj(l);
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    {
        std::lock_guard<std::recursive_mutex> lock(dev->descriptor_mutex);
        dev->live_descriptor_set_layouts.insert(l);
    }
    *pSetLayout = reinterpret_cast<VkDescriptorSetLayout>(l);
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkDestroyDescriptorSetLayout(
    VkDevice device, VkDescriptorSetLayout descriptorSetLayout,
    const VkAllocationCallbacks* pAllocator) {
    (void)pAllocator;
    if (!valid_device(device) || !descriptorSetLayout) return;
    VkDevice_T* dev = reinterpret_cast<VkDevice_T*>(device);
    VkDescriptorSetLayout_T* l =
        reinterpret_cast<VkDescriptorSetLayout_T*>(descriptorSetLayout);
    std::lock_guard<std::recursive_mutex> lock(dev->descriptor_mutex);
    auto it = dev->live_descriptor_set_layouts.find(l);
    if (it == dev->live_descriptor_set_layouts.end() ||
        !is_obj(&l->h, ObjType::DescriptorSetLayout) || l->device != dev)
        return;
    dev->live_descriptor_set_layouts.erase(it);
    l->destroyed = true;
    if (l->internal_refs == 0) free_obj(l);
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkCreateDescriptorPool(
    VkDevice device, const VkDescriptorPoolCreateInfo* pCreateInfo,
    const VkAllocationCallbacks* pAllocator, VkDescriptorPool* pDescriptorPool) {
    if (pDescriptorPool) *pDescriptorPool = VK_NULL_HANDLE;
    if (!valid_device(device) || !pCreateInfo || !pDescriptorPool)
        return VK_ERROR_INITIALIZATION_FAILED;
    if (pCreateInfo->sType !=
        VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO) {
        ICD_ERROR("vkCreateDescriptorPool: bad sType");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    VkDevice_T* dev = reinterpret_cast<VkDevice_T*>(device);
    if (pCreateInfo->flags &
        ~(VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT |
          VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT)) {
        ICD_ERROR("vkCreateDescriptorPool: unsupported pool flags 0x%x",
                  static_cast<unsigned>(pCreateInfo->flags));
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (pCreateInfo->maxSets == 0) {
        ICD_ERROR("vkCreateDescriptorPool: maxSets must be non-zero");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (pCreateInfo->poolSizeCount > 0 && !pCreateInfo->pPoolSizes) {
        ICD_ERROR("vkCreateDescriptorPool: null pPoolSizes with count %u",
                  pCreateInfo->poolSizeCount);
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    uint32_t inline_binding_capacity = 0;
    bool inline_pool_info_seen = false;
    const VkMutableDescriptorTypeCreateInfoEXT* mutable_info = nullptr;
    for (const VkBaseInStructure* s =
             reinterpret_cast<const VkBaseInStructure*>(pCreateInfo->pNext);
         s; s = s->pNext) {
        if (s->sType ==
            VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_INLINE_UNIFORM_BLOCK_CREATE_INFO) {
            if (inline_pool_info_seen) {
                ICD_ERROR("vkCreateDescriptorPool: duplicate "
                          "VkDescriptorPoolInlineUniformBlockCreateInfo in "
                          "pNext");
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            inline_pool_info_seen = true;
            const auto* iub = reinterpret_cast<
                const VkDescriptorPoolInlineUniformBlockCreateInfo*>(s);
            inline_binding_capacity = iub->maxInlineUniformBlockBindings;
        } else if (s->sType ==
                   VK_STRUCTURE_TYPE_MUTABLE_DESCRIPTOR_TYPE_CREATE_INFO_EXT) {
            if (mutable_info) {
                ICD_ERROR("vkCreateDescriptorPool: duplicate "
                          "VkMutableDescriptorTypeCreateInfoEXT in pNext");
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            if (!dev->mutable_descriptor_type) {
                ICD_ERROR("vkCreateDescriptorPool: "
                          "VkMutableDescriptorTypeCreateInfoEXT requires the "
                          "VK_EXT_mutable_descriptor_type extension and "
                          "mutableDescriptorType feature to be enabled at "
                          "device creation");
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            mutable_info = reinterpret_cast<
                const VkMutableDescriptorTypeCreateInfoEXT*>(s);
        } else {
            ICD_ERROR("vkCreateDescriptorPool: unsupported pNext structure "
                      "sType %u", static_cast<unsigned>(s->sType));
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
    }
    std::vector<std::vector<VkDescriptorType>> mutable_lists;
    if (mutable_info) {
        if (mutable_info->mutableDescriptorTypeListCount > 0 &&
            !mutable_info->pMutableDescriptorTypeLists) {
            ICD_ERROR("vkCreateDescriptorPool: null "
                      "pMutableDescriptorTypeLists with count %u",
                      mutable_info->mutableDescriptorTypeListCount);
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        mutable_lists.reserve(mutable_info->mutableDescriptorTypeListCount);
        for (uint32_t j = 0;
             j < mutable_info->mutableDescriptorTypeListCount; ++j) {
            std::vector<VkDescriptorType> types;
            std::string list_error;
            if (!parse_mutable_descriptor_list(
                    mutable_info->pMutableDescriptorTypeLists[j], &types,
                    &list_error)) {
                ICD_ERROR("vkCreateDescriptorPool: mutable descriptor type "
                          "list %u is invalid: %s", j, list_error.c_str());
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            std::sort(types.begin(), types.end());
            mutable_lists.push_back(std::move(types));
        }
    }
    std::map<VkDescriptorType, uint32_t> capacity;
    std::vector<MutablePoolEntry> mutable_pool_entries;
    struct MutablePoolSet {
        std::vector<VkDescriptorType> types;
        bool has_list = false;
    };
    std::vector<MutablePoolSet> mutable_pool_sets;
    uint32_t inline_byte_capacity = 0;
    for (uint32_t i = 0; i < pCreateInfo->poolSizeCount; ++i) {
        const VkDescriptorPoolSize& ps = pCreateInfo->pPoolSizes[i];
        const bool mutable_size =
            aurora::descriptors::is_mutable_descriptor_type(ps.type);
        if (!aurora::descriptors::type_supported(ps.type) && !mutable_size) {
            ICD_ERROR("vkCreateDescriptorPool: unsupported pool descriptor "
                      "type %d", static_cast<int>(ps.type));
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        if (mutable_size && !dev->mutable_descriptor_type) {
            // VUID-VkDescriptorPoolCreateInfo-mutableDescriptorType-04608.
            ICD_ERROR("vkCreateDescriptorPool: poolSize %u uses "
                      "VK_DESCRIPTOR_TYPE_MUTABLE_EXT but the "
                      "mutableDescriptorType feature is not enabled", i);
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
        const bool inline_type =
            aurora::descriptors::is_inline_uniform_block(ps.type);
        if (inline_type) {
            if (!dev->inline_uniform_block) {
                ICD_ERROR("vkCreateDescriptorPool: inline uniform block pool "
                          "size requires the inlineUniformBlock feature");
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            // VkDescriptorPoolSize::descriptorCount for an inline uniform
            // block is the total number of bytes (4-byte granular).
            if ((ps.descriptorCount % 4) != 0) {
                ICD_ERROR("vkCreateDescriptorPool: inline uniform block pool "
                          "size %u is not a multiple of 4 bytes", i);
                return VK_ERROR_FEATURE_NOT_PRESENT;
            }
            if (inline_byte_capacity > UINT32_MAX - ps.descriptorCount) {
                ICD_ERROR("vkCreateDescriptorPool: inline uniform block pool "
                          "size bytes overflow");
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            inline_byte_capacity += ps.descriptorCount;
        }
        if (ps.descriptorCount == 0) {
            // VUID-VkDescriptorPoolSize-descriptorCount-00302.
            ICD_ERROR("vkCreateDescriptorPool: poolSize %u descriptorCount "
                      "must be non-zero", i);
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        if (mutable_size) {
            std::vector<VkDescriptorType> types;
            const bool has_list =
                mutable_info && i < mutable_lists.size();
            if (has_list)
                types = mutable_lists[i];
            else
                types = supported_mutable_type_universe();
            std::sort(types.begin(), types.end());
            // VUID-VkDescriptorPoolCreateInfo-pPoolSizes-04787: mutable pool
            // entries must be fully overlapping (equal lists, or both without
            // lists) or disjoint.  A pool entry without a list is considered
            // to partially overlap any entry with a list.
            for (const MutablePoolSet& prev : mutable_pool_sets) {
                if (prev.has_list != has_list) {
                    ICD_ERROR("vkCreateDescriptorPool: poolSize %u mutable "
                              "entry with%s a descriptor type list partially "
                              "overlaps a mutable entry %s a list", i,
                              has_list ? "" : "out",
                              prev.has_list ? "with" : "without");
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                if (prev.types == types) continue;  // fully overlap
                bool disjoint = true;
                for (VkDescriptorType t : types)
                    if (mutable_type_set_contains(prev.types, t)) {
                        disjoint = false;
                        break;
                    }
                if (!disjoint) {
                    ICD_ERROR("vkCreateDescriptorPool: poolSize %u mutable "
                              "type list partially overlaps another "
                              "VK_DESCRIPTOR_TYPE_MUTABLE_EXT pool size "
                              "entry", i);
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
            }
            mutable_pool_sets.push_back({types, has_list});
            bool merged = false;
            for (MutablePoolEntry& entry : mutable_pool_entries) {
                if (entry.types == types) {
                    const uint64_t sum =
                        static_cast<uint64_t>(entry.capacity) +
                        ps.descriptorCount;
                    if (sum > UINT32_MAX) {
                        ICD_ERROR("vkCreateDescriptorPool: poolSize %u "
                                  "mutable count overflow", i);
                        return VK_ERROR_INITIALIZATION_FAILED;
                    }
                    entry.capacity = static_cast<uint32_t>(sum);
                    merged = true;
                    break;
                }
            }
            if (!merged) {
                MutablePoolEntry entry;
                entry.types = std::move(types);
                entry.capacity = ps.descriptorCount;
                mutable_pool_entries.push_back(std::move(entry));
            }
            continue;
        }
        uint64_t sum = capacity[ps.type];
        sum += ps.descriptorCount;
        if (sum > UINT32_MAX) {
            ICD_ERROR("vkCreateDescriptorPool: poolSize %u type %d count "
                      "overflow", i, static_cast<int>(ps.type));
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        capacity[ps.type] = static_cast<uint32_t>(sum);
    }
    if (capacity.count(VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK) &&
        (!inline_pool_info_seen || inline_binding_capacity == 0)) {
        // VUID-VkDescriptorPoolCreateInfo-pPoolSizes-09424.
        ICD_ERROR("vkCreateDescriptorPool: an inline uniform block pool size "
                  "requires VkDescriptorPoolInlineUniformBlockCreateInfo with "
                  "non-zero maxInlineUniformBlockBindings");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    VkDescriptorPool_T* p =
        new_obj_alloc<VkDescriptorPool_T>(pAllocator);
    if (!p) return VK_ERROR_OUT_OF_HOST_MEMORY;
    p->h.type = ObjType::DescriptorPool;
    p->device = dev;
    p->max_sets = pCreateInfo->maxSets;
    p->flags = pCreateInfo->flags;
    p->capacity = std::move(capacity);
    p->mutable_pool_entries = std::move(mutable_pool_entries);
    p->inline_byte_capacity = inline_byte_capacity;
    p->inline_binding_capacity = inline_binding_capacity;
    *pDescriptorPool = reinterpret_cast<VkDescriptorPool>(p);
    return VK_SUCCESS;
}

namespace aurora_icd {
void subtract_pool_usage(
    VkDescriptorPool_T* pool,
    const std::map<VkDescriptorType, uint32_t>& usage,
    const std::map<uint32_t, uint32_t>& mutable_usage,
    uint32_t inline_bindings, uint32_t inline_bytes) {
    for (const auto& kv : usage) {
        auto it = pool->used.find(kv.first);
        if (it == pool->used.end()) continue;
        if (it->second >= kv.second)
            it->second -= kv.second;
        else
            it->second = 0;
    }
    for (const auto& kv : mutable_usage) {
        if (kv.first >= pool->mutable_pool_entries.size()) continue;
        MutablePoolEntry& entry = pool->mutable_pool_entries[kv.first];
        if (entry.used >= kv.second)
            entry.used -= kv.second;
        else
            entry.used = 0;
    }
    if (pool->inline_bindings_used >= inline_bindings)
        pool->inline_bindings_used -= inline_bindings;
    else
        pool->inline_bindings_used = 0;
    if (pool->inline_bytes_used >= inline_bytes)
        pool->inline_bytes_used -= inline_bytes;
    else
        pool->inline_bytes_used = 0;
}

void release_descriptor_set_object(VkDescriptorPool_T* pool,
                                   VkDescriptorSet_T* s) {
    if (!s) return;
    auto it = std::find(pool->sets.begin(), pool->sets.end(), s);
    if (it != pool->sets.end()) pool->sets.erase(it);
    subtract_pool_usage(pool, s->pool_usage, s->mutable_pool_usage,
                        s->inline_binding_count, s->inline_byte_size);
    if (s->layout) release_descriptor_set_layout_ref(s->layout);
    if (s->device) {
        std::lock_guard<std::recursive_mutex> lock(
            s->device->descriptor_mutex);
        s->device->live_descriptor_sets.erase(s);
    }
    free_obj(s);
}
}  // namespace aurora_icd

extern "C" VKAPI_ATTR void VKAPI_CALL vkDestroyDescriptorPool(
    VkDevice device, VkDescriptorPool descriptorPool,
    const VkAllocationCallbacks* pAllocator) {
    (void)pAllocator;
    if (!valid_device(device) || !descriptorPool) return;
    VkDescriptorPool_T* p =
        reinterpret_cast<VkDescriptorPool_T*>(descriptorPool);
    if (!is_obj(&p->h, ObjType::DescriptorPool) ||
        p->device != reinterpret_cast<VkDevice_T*>(device)) {
        ICD_ERROR("vkDestroyDescriptorPool: invalid pool handle or wrong "
                  "device");
        return;
    }
    std::vector<VkDescriptorSet_T*> sets = p->sets;
    for (VkDescriptorSet_T* s : sets) release_descriptor_set_object(p, s);
    p->sets.clear();
    free_obj(p);
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkResetDescriptorPool(
    VkDevice device, VkDescriptorPool descriptorPool,
    VkDescriptorPoolResetFlags flags) {
    if (!valid_device(device) || !descriptorPool)
        return VK_ERROR_INITIALIZATION_FAILED;
    if (flags != 0) {
        // VUID-vkResetDescriptorPool-flags-zerobitmask.
        ICD_ERROR("vkResetDescriptorPool: flags 0x%x must be 0",
                  static_cast<unsigned>(flags));
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    VkDescriptorPool_T* p =
        reinterpret_cast<VkDescriptorPool_T*>(descriptorPool);
    if (!is_obj(&p->h, ObjType::DescriptorPool) ||
        p->device != reinterpret_cast<VkDevice_T*>(device)) {
        ICD_ERROR("vkResetDescriptorPool: invalid pool handle or wrong "
                  "device");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    std::vector<VkDescriptorSet_T*> sets = p->sets;
    for (VkDescriptorSet_T* s : sets) release_descriptor_set_object(p, s);
    p->sets.clear();
    p->used.clear();
    for (MutablePoolEntry& entry : p->mutable_pool_entries) entry.used = 0;
    p->inline_bytes_used = 0;
    p->inline_bindings_used = 0;
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkAllocateDescriptorSets(
    VkDevice device, const VkDescriptorSetAllocateInfo* pAllocateInfo,
    VkDescriptorSet* pDescriptorSets) {
    if (!valid_device(device) || !pAllocateInfo || !pDescriptorSets)
        return VK_ERROR_INITIALIZATION_FAILED;
    VkDevice_T* dev = reinterpret_cast<VkDevice_T*>(device);
    std::lock_guard<std::recursive_mutex> descriptor_lock(
        dev->descriptor_mutex);
    for (uint32_t i = 0; i < pAllocateInfo->descriptorSetCount; ++i)
        pDescriptorSets[i] = VK_NULL_HANDLE;
    if (pAllocateInfo->sType !=
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO) {
        ICD_ERROR("vkAllocateDescriptorSets: bad sType");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (pAllocateInfo->descriptorSetCount == 0) {
        ICD_ERROR("vkAllocateDescriptorSets: descriptorSetCount must be "
                  "greater than zero");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (!pAllocateInfo->pSetLayouts) {
        ICD_ERROR("vkAllocateDescriptorSets: null pSetLayouts with count %u",
                  pAllocateInfo->descriptorSetCount);
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    VkDescriptorPool_T* pool =
        reinterpret_cast<VkDescriptorPool_T*>(pAllocateInfo->descriptorPool);
    if (!is_obj(&pool->h, ObjType::DescriptorPool) || pool->device != dev) {
        ICD_ERROR("vkAllocateDescriptorSets: invalid descriptor pool or "
                  "pool created on a different device");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    const VkDescriptorSetVariableDescriptorCountAllocateInfo* var_info =
        nullptr;
    for (const VkBaseInStructure* b = reinterpret_cast<const VkBaseInStructure*>(
             pAllocateInfo->pNext);
         b; b = b->pNext) {
        if (b->sType ==
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_ALLOCATE_INFO) {
            if (var_info) {
                ICD_ERROR("vkAllocateDescriptorSets: duplicate "
                          "VkDescriptorSetVariableDescriptorCountAllocateInfo "
                          "in pNext");
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            var_info = reinterpret_cast<
                const VkDescriptorSetVariableDescriptorCountAllocateInfo*>(b);
        } else {
            ICD_ERROR("vkAllocateDescriptorSets: unsupported pNext structure "
                      "sType %u", static_cast<unsigned>(b->sType));
            return VK_ERROR_FEATURE_NOT_PRESENT;
        }
    }
    if (var_info && var_info->descriptorSetCount != 0 &&
        var_info->descriptorSetCount != pAllocateInfo->descriptorSetCount) {
        ICD_ERROR("vkAllocateDescriptorSets: variable descriptor count arrays "
                  "do not match descriptorSetCount");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (var_info && var_info->descriptorSetCount != 0 &&
        !var_info->pDescriptorCounts) {
        ICD_ERROR("vkAllocateDescriptorSets: null pDescriptorCounts with "
                  "descriptorSetCount %u", var_info->descriptorSetCount);
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    // Validate all layouts, variable-count requests and pool capacity before
    // mutating pool state so a failed allocation leaves the pool unchanged.
    const uint32_t count = pAllocateInfo->descriptorSetCount;
    std::vector<std::map<uint32_t, uint32_t>> effective_counts(count);
    std::vector<std::map<VkDescriptorType, uint32_t>> set_usage(count);
    std::vector<std::map<uint32_t, uint32_t>> set_mutable_usage(count);
    std::vector<uint32_t> set_inline_bindings(count, 0);
    std::vector<uint32_t> set_inline_bytes(count, 0);
    std::map<VkDescriptorType, uint32_t> total_usage;
    std::vector<uint32_t> sim_mutable_used;
    sim_mutable_used.reserve(pool->mutable_pool_entries.size());
    for (const MutablePoolEntry& entry : pool->mutable_pool_entries)
        sim_mutable_used.push_back(entry.used);
    uint64_t total_inline_bindings = 0;
    uint64_t total_inline_bytes = 0;
    for (uint32_t i = 0; i < count; ++i) {
        VkDescriptorSetLayout_T* layout =
            reinterpret_cast<VkDescriptorSetLayout_T*>(
                pAllocateInfo->pSetLayouts[i]);
        if (!is_obj(&layout->h, ObjType::DescriptorSetLayout) ||
            layout->device != dev ||
            dev->live_descriptor_set_layouts.count(layout) == 0) {
            ICD_ERROR("vkAllocateDescriptorSets: invalid or destroyed "
                      "descriptor set layout %u", i);
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        if ((layout->flags &
             VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR) != 0) {
            ICD_ERROR("vkAllocateDescriptorSets: layout %u was created with "
                      "VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR "
                      "and cannot be allocated from a descriptor pool", i);
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        if ((layout->flags &
             VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT) != 0 &&
            (pool->flags & VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT) ==
                0) {
            // VUID-VkDescriptorSetAllocateInfo-pSetLayouts-03044.
            ICD_ERROR("vkAllocateDescriptorSets: layout %u uses "
                      "UPDATE_AFTER_BIND_POOL_BIT but the descriptor pool was "
                      "not created with UPDATE_AFTER_BIND_BIT", i);
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        for (const LayoutBinding& lb : layout->bindings) {
            uint32_t requested = 0;
            if (lb.variable_count) {
                if (var_info && var_info->descriptorSetCount != 0 &&
                    var_info->pDescriptorCounts) {
                    requested = var_info->pDescriptorCounts[i];
                    const bool inline_type =
                        aurora::descriptors::is_inline_uniform_block(lb.type);
                    if (inline_type) {
                        if (requested > lb.count || (requested % 4) != 0) {
                            ICD_ERROR("vkAllocateDescriptorSets: variable "
                                      "inline uniform block capacity %u is "
                                      "outside 0..%u bytes (multiple of 4)",
                                      requested, lb.count);
                            return VK_ERROR_INITIALIZATION_FAILED;
                        }
                    } else if (requested > lb.count) {
                        ICD_ERROR("vkAllocateDescriptorSets: variable "
                                  "descriptor count %u is outside 0..%u",
                                  requested, lb.count);
                        return VK_ERROR_INITIALIZATION_FAILED;
                    }
                }
                // If no VkDescriptorSetVariableDescriptorCountAllocateInfo
                // is supplied (or descriptorSetCount is zero), the spec
                // considers the variable lengths to be zero.
                effective_counts[i][lb.binding] = requested;
            }
            const auto usage = aurora::descriptors::pool_binding_usage(
                lb.type, lb.count, lb.variable_count, requested);
            if (aurora::descriptors::is_inline_uniform_block(lb.type)) {
                if (usage.inline_binding) ++set_inline_bindings[i];
                set_inline_bytes[i] += usage.inline_bytes;
            }
            if (usage.count > 0) {
                if (aurora::descriptors::is_mutable_descriptor_type(
                        lb.type)) {
                    if (lb.mutable_types.empty()) {
                        ICD_ERROR("vkAllocateDescriptorSets: mutable binding "
                                  "%u has no allowed descriptor type list",
                                  lb.binding);
                        return VK_ERROR_INITIALIZATION_FAILED;
                    }
                    size_t match = pool->mutable_pool_entries.size();
                    for (size_t ei = 0;
                         ei < pool->mutable_pool_entries.size(); ++ei) {
                        const MutablePoolEntry& entry =
                            pool->mutable_pool_entries[ei];
                        if (mutable_type_set_subset(lb.mutable_types,
                                                   entry.types)) {
                            match = ei;
                            break;
                        }
                    }
                    if (match == pool->mutable_pool_entries.size()) {
                        ICD_ERROR("vkAllocateDescriptorSets: no "
                                  "VK_DESCRIPTOR_TYPE_MUTABLE_EXT pool entry "
                                  "supports layout %u binding %u's allowed "
                                  "descriptor type list", i, lb.binding);
                        return VK_ERROR_OUT_OF_POOL_MEMORY;
                    }
                    const MutablePoolEntry& entry =
                        pool->mutable_pool_entries[match];
                    uint64_t next = static_cast<uint64_t>(sim_mutable_used[match]) +
                                    usage.count;
                    if (next > entry.capacity) {
                        ICD_ERROR("vkAllocateDescriptorSets: mutable pool "
                                  "entry %zu capacity exhausted (need %llu, "
                                  "available %lld)", match,
                                  static_cast<unsigned long long>(next),
                                  static_cast<long long>(entry.capacity) -
                                      static_cast<long long>(
                                          sim_mutable_used[match]));
                        return VK_ERROR_OUT_OF_POOL_MEMORY;
                    }
                    sim_mutable_used[match] = static_cast<uint32_t>(next);
                    uint64_t mu = set_mutable_usage[i][static_cast<uint32_t>(match)];
                    mu += usage.count;
                    if (mu > UINT32_MAX) {
                        ICD_ERROR("vkAllocateDescriptorSets: mutable "
                                  "descriptor usage overflow");
                        return VK_ERROR_INITIALIZATION_FAILED;
                    }
                    set_mutable_usage[i][static_cast<uint32_t>(match)] =
                        static_cast<uint32_t>(mu);
                    continue;
                }
                uint64_t u = set_usage[i][lb.type];
                u += usage.count;
                if (u > UINT32_MAX) {
                    ICD_ERROR("vkAllocateDescriptorSets: descriptor usage "
                              "overflow");
                    return VK_ERROR_INITIALIZATION_FAILED;
                }
                set_usage[i][lb.type] = static_cast<uint32_t>(u);
            }
        }
        for (const auto& kv : set_usage[i]) {
            uint64_t u = total_usage[kv.first];
            u += kv.second;
            if (u > UINT32_MAX) {
                ICD_ERROR("vkAllocateDescriptorSets: total descriptor usage "
                          "overflow");
                return VK_ERROR_INITIALIZATION_FAILED;
            }
            total_usage[kv.first] = static_cast<uint32_t>(u);
        }
        total_inline_bindings += set_inline_bindings[i];
        total_inline_bytes += set_inline_bytes[i];
    }
    if (static_cast<uint64_t>(pool->sets.size()) + count > pool->max_sets) {
        ICD_ERROR("vkAllocateDescriptorSets: descriptor pool maxSets exhausted "
                  "(%zu + %u > %u)", pool->sets.size(), count, pool->max_sets);
        return VK_ERROR_OUT_OF_POOL_MEMORY;
    }
    for (const auto& kv : total_usage) {
        auto cit = pool->capacity.find(kv.first);
        const uint64_t used = pool->used.count(kv.first)
                                  ? pool->used.at(kv.first)
                                  : 0;
        if (cit == pool->capacity.end() ||
            used + kv.second > cit->second) {
            ICD_ERROR("vkAllocateDescriptorSets: descriptor pool type %d "
                      "capacity exhausted (need %u, available %lld)",
                      static_cast<int>(kv.first), kv.second,
                      cit == pool->capacity.end()
                          ? -1ll
                          : static_cast<long long>(cit->second) -
                                static_cast<long long>(used));
            return VK_ERROR_OUT_OF_POOL_MEMORY;
        }
    }
    if (total_inline_bindings > 0 &&
        (total_inline_bindings >
             static_cast<uint64_t>(pool->inline_binding_capacity) -
                 pool->inline_bindings_used ||
         total_inline_bytes >
             static_cast<uint64_t>(pool->inline_byte_capacity) -
                 pool->inline_bytes_used)) {
        ICD_ERROR("vkAllocateDescriptorSets: descriptor pool inline uniform "
                  "capacity exhausted (need %llu bindings/%llu bytes, "
                  "available %u/%u)",
                  static_cast<unsigned long long>(total_inline_bindings),
                  static_cast<unsigned long long>(total_inline_bytes),
                  pool->inline_binding_capacity - pool->inline_bindings_used,
                  pool->inline_byte_capacity - pool->inline_bytes_used);
        return VK_ERROR_OUT_OF_POOL_MEMORY;
    }
    for (uint32_t i = 0; i < count; ++i) {
        VkDescriptorSetLayout_T* layout =
            reinterpret_cast<VkDescriptorSetLayout_T*>(
                pAllocateInfo->pSetLayouts[i]);
        VkDescriptorSet_T* s = new_obj_alloc<VkDescriptorSet_T>(
            obj_callbacks(pool->h));
        if (!s) {
            for (uint32_t j = 0; j < i; ++j) {
                VkDescriptorSet_T* prev = reinterpret_cast<VkDescriptorSet_T*>(
                    pDescriptorSets[j]);
                if (prev) release_descriptor_set_object(pool, prev);
                pDescriptorSets[j] = VK_NULL_HANDLE;
            }
            return VK_ERROR_OUT_OF_HOST_MEMORY;
        }
        s->h.type = ObjType::DescriptorSet;
        s->device = dev;
        s->pool = pool;
        s->layout = layout;
        s->variable_counts = effective_counts[i];
        s->pool_usage = set_usage[i];
        s->mutable_pool_usage = set_mutable_usage[i];
        s->inline_binding_count = set_inline_bindings[i];
        s->inline_byte_size = set_inline_bytes[i];
        for (const LayoutBinding& lb : layout->bindings) {
            if (lb.type == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK) {
                const uint32_t cap =
                    lb.variable_count &&
                            effective_counts[i].count(lb.binding)
                        ? effective_counts[i][lb.binding]
                        : lb.count;
                s->inline_data[lb.binding] = std::vector<uint8_t>(cap, 0);
                continue;
            }
            // Immutable samplers are initialized as soon as the descriptor
            // set is allocated (vkAllocateDescriptorSets description).
            if (lb.type == VK_DESCRIPTOR_TYPE_SAMPLER &&
                !lb.immutable_samplers.empty()) {
                for (uint32_t e = 0;
                     e < lb.count && e < lb.immutable_samplers.size(); ++e) {
                    const uint64_t key =
                        (static_cast<uint64_t>(lb.binding) << 32) | e;
                    AuroraImageDesc d;
                    d.type = VK_DESCRIPTOR_TYPE_SAMPLER;
                    d.sampler = lb.immutable_samplers[e];
                    d.sampler_id =
                        e < lb.immutable_sampler_ids.size()
                            ? lb.immutable_sampler_ids[e]
                            : 0;
                    d.valid = true;
                    stamp_image_descriptor(&d);
                    s->images[key] = d;
                }
            }
        }
        add_descriptor_set_layout_ref(layout);
        dev->live_descriptor_sets.insert(s);
        pool->sets.push_back(s);
        pool->inline_bindings_used += s->inline_binding_count;
        pool->inline_bytes_used += s->inline_byte_size;
        for (const auto& kv : s->pool_usage)
            pool->used[kv.first] += kv.second;
        for (const auto& kv : s->mutable_pool_usage) {
            if (kv.first < pool->mutable_pool_entries.size())
                pool->mutable_pool_entries[kv.first].used += kv.second;
        }
        pDescriptorSets[i] = reinterpret_cast<VkDescriptorSet>(s);
    }
    return VK_SUCCESS;
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkFreeDescriptorSets(
    VkDevice device, VkDescriptorPool descriptorPool, uint32_t count,
    const VkDescriptorSet* pDescriptorSets) {
    if (!valid_device(device) || !descriptorPool || count == 0 ||
        !pDescriptorSets) {
        ICD_ERROR("vkFreeDescriptorSets: invalid arguments (count %u, "
                  "pDescriptorSets %s)", count,
                  pDescriptorSets ? "set" : "null");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    VkDevice_T* dev = reinterpret_cast<VkDevice_T*>(device);
    VkDescriptorPool_T* pool =
        reinterpret_cast<VkDescriptorPool_T*>(descriptorPool);
    if (!is_obj(&pool->h, ObjType::DescriptorPool) || pool->device != dev) {
        ICD_ERROR("vkFreeDescriptorSets: invalid descriptor pool or wrong "
                  "device");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if ((pool->flags & VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT) ==
        0) {
        // VUID-vkFreeDescriptorSets-descriptorPool-00312.
        ICD_ERROR("vkFreeDescriptorSets: descriptor pool was not created with "
                  "VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT");
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    // Validate the whole list before freeing anything.
    std::set<VkDescriptorSet_T*> seen;
    for (uint32_t i = 0; i < count; ++i) {
        if (pDescriptorSets[i] == VK_NULL_HANDLE) continue;
        VkDescriptorSet_T* s =
            reinterpret_cast<VkDescriptorSet_T*>(pDescriptorSets[i]);
        if (!is_obj(&s->h, ObjType::DescriptorSet) || s->device != dev ||
            s->pool != pool ||
            std::find(pool->sets.begin(), pool->sets.end(), s) ==
                pool->sets.end() ||
            seen.count(s) != 0) {
            ICD_ERROR("vkFreeDescriptorSets: element %u is not a live "
                      "descriptor set allocated from this pool", i);
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        seen.insert(s);
    }
    for (uint32_t i = 0; i < count; ++i) {
        if (pDescriptorSets[i] == VK_NULL_HANDLE) continue;
        VkDescriptorSet_T* s =
            reinterpret_cast<VkDescriptorSet_T*>(pDescriptorSets[i]);
        release_descriptor_set_object(pool, s);
    }
    return VK_SUCCESS;
}

// Validate and apply one VkWriteDescriptorSet to a descriptor storage target.
// Shared by vkUpdateDescriptorSets and vkCmdPushDescriptorSetKHR so pushed
// descriptors enforce exactly the same binding/type/range/view/buffer/image/
// texel/usage/layout rules as ordinary descriptor-set writes.  Returns false
// if any part of the write was rejected (callers may still have applied valid
// elements of an array write; push descriptors discard the transactional copy).
bool valid_sampled_image_layout(VkImageLayout layout) {
    switch (layout) {
        case VK_IMAGE_LAYOUT_GENERAL:
        case VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL:
        case VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL:
        case VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL:
        case VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_STENCIL_READ_ONLY_OPTIMAL:
        case VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL:
        case VK_IMAGE_LAYOUT_STENCIL_READ_ONLY_OPTIMAL:
            return true;
        default:
            return false;
    }
}

bool expand_descriptor_write(
    const VkDescriptorSetLayout_T* layout,
    const std::map<uint32_t, uint32_t>& variable_counts,
    const VkWriteDescriptorSet& w, const char* api, uint32_t write_index,
    std::vector<ExpandedDescriptorWrite>* out) {
    if (!out) return false;
    out->clear();
    const char* label = api ? api : "descriptor write";
    auto bad = [&](const std::string& msg) {
        ICD_ERROR("descriptor write: %s write %u %s", label, write_index,
                  msg.c_str());
        return false;
    };
    if (w.sType != VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET)
        return bad("has bad sType");
    if (w.dstBinding > 0xFFFFu) return bad("has invalid binding");
    if (w.descriptorCount == 0)
        return bad("descriptorCount must be greater than zero");
    const bool buffer_type = aurora::descriptors::is_buffer(w.descriptorType);
    const bool image_type = aurora::descriptors::is_image_info(w.descriptorType);
    const bool texel_type =
        aurora::descriptors::is_texel_buffer(w.descriptorType);
    const bool inline_type =
        w.descriptorType == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK;
    if (!buffer_type && !image_type && !texel_type && !inline_type)
        return bad("unsupported descriptor type " +
                   std::to_string(static_cast<int>(w.descriptorType)));
    if (!layout) return bad("has no descriptor set layout");
    const LayoutBinding* start = nullptr;
    for (const LayoutBinding& lb : layout->bindings)
        if (lb.binding == w.dstBinding) start = &lb;
    if (!start)
        return bad("binding " + std::to_string(w.dstBinding) +
                   " is not declared by the descriptor set layout");
    if (start->count == 0)
        return bad("binding " + std::to_string(w.dstBinding) +
                   " has descriptorCount 0 (reserved) and cannot be updated");
    if (!layout_binding_allows_type(*start, w.descriptorType))
        return bad("binding " + std::to_string(w.dstBinding) +
                   " has layout type " +
                   std::to_string(static_cast<int>(start->type)) +
                   " but is updated as type " +
                   std::to_string(static_cast<int>(w.descriptorType)) +
                   (start->type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT
                        ? " which is not in its mutable descriptor type list"
                        : ""));
    const VkWriteDescriptorSetInlineUniformBlock* inline_info = nullptr;
    if (!inline_type) {
        if (w.pNext != nullptr) return bad("has unsupported pNext");
    } else {
        for (const VkBaseInStructure* ps =
                 reinterpret_cast<const VkBaseInStructure*>(w.pNext);
             ps; ps = ps->pNext) {
            if (ps->sType ==
                VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_INLINE_UNIFORM_BLOCK) {
                if (inline_info)
                    return bad("has duplicate "
                               "VkWriteDescriptorSetInlineUniformBlock");
                inline_info =
                    reinterpret_cast<const VkWriteDescriptorSetInlineUniformBlock*>(
                        ps);
            } else {
                return bad("inline uniform block write " +
                           std::to_string(write_index) +
                           " has unsupported pNext sType " +
                           std::to_string(static_cast<unsigned>(ps->sType)));
            }
        }
        if ((w.dstArrayElement % 4) != 0 || (w.descriptorCount % 4) != 0)
            return bad("inline uniform block binding " +
                       std::to_string(w.dstBinding) + " byte offset " +
                       std::to_string(w.dstArrayElement) + "/count " +
                       std::to_string(w.descriptorCount) +
                       " must be nonzero multiples of 4");
        if (!inline_info || inline_info->dataSize != w.descriptorCount ||
            inline_info->dataSize == 0 ||
            (inline_info->dataSize % 4) != 0 || !inline_info->pData)
            return bad("inline uniform block binding " +
                       std::to_string(w.dstBinding) + " write requires "
                       "VkWriteDescriptorSetInlineUniformBlock with "
                       "dataSize == descriptorCount (" +
                       std::to_string(w.descriptorCount) +
                       ") and non-null pData");
    }
    std::vector<ConsecutiveBindingSegment> segments;
    std::string err;
    if (!resolve_consecutive_binding_segments(
            layout->bindings, variable_counts, w.dstBinding,
            w.dstArrayElement, w.descriptorCount, &segments, &err)) {
        return bad("binding " + std::to_string(w.dstBinding) + " update range [" +
                   std::to_string(w.dstArrayElement) + ", +" +
                   std::to_string(w.descriptorCount) + ") is invalid: " + err);
    }
    out->reserve(segments.size());
    uint64_t consumed = 0;
    for (const ConsecutiveBindingSegment& seg : segments) {
        out->emplace_back();
        ExpandedDescriptorWrite& ew = out->back();
        ew.write = w;
        ew.write.dstBinding = seg.binding->binding;
        ew.write.dstArrayElement = seg.array_element;
        ew.write.descriptorCount = seg.count;
        if (inline_type) {
            ew.inline_block.sType =
                VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_INLINE_UNIFORM_BLOCK;
            ew.inline_block.pNext = nullptr;
            ew.inline_block.dataSize = seg.count;
            const uint8_t* base =
                static_cast<const uint8_t*>(inline_info->pData);
            ew.inline_block.pData = const_cast<uint8_t*>(base + consumed);
            ew.write.pBufferInfo = nullptr;
            ew.write.pImageInfo = nullptr;
            ew.write.pTexelBufferView = nullptr;
            ew.write.pNext = &ew.inline_block;
        } else {
            ew.write.pNext = nullptr;
            if (buffer_type)
                ew.write.pBufferInfo =
                    w.pBufferInfo ? w.pBufferInfo + consumed : nullptr;
            if (image_type)
                ew.write.pImageInfo =
                    w.pImageInfo ? w.pImageInfo + consumed : nullptr;
            if (texel_type)
                ew.write.pTexelBufferView =
                    w.pTexelBufferView ? w.pTexelBufferView + consumed
                                       : nullptr;
        }
        consumed += seg.count;
    }
    return true;
}

bool apply_descriptor_write(
    VkDevice_T* dev, const VkDescriptorSetLayout_T* layout,
    const std::map<uint32_t, uint32_t>& variable_counts,
    std::map<uint64_t, AuroraBufferDesc>& buffers,
    std::map<uint64_t, AuroraImageDesc>& images,
    std::map<uint64_t, AuroraTexelDesc>& texel_buffers,
    std::map<uint64_t, VkDescriptorType>* active_descriptor_types,
    std::map<uint32_t, std::vector<uint8_t>>* inline_data,
    const VkWriteDescriptorSet& w, const char* api, uint32_t write_index,
    bool push_descriptor) {
    bool ok = true;
    if (w.sType != VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET) {
        ok = false;
        ICD_ERROR("descriptor write: %s write %u has bad sType", api,
                  write_index);
        return false;
    }
    if (w.pNext != nullptr &&
        w.descriptorType != VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK) {
        ok = false;
        ICD_ERROR("descriptor write: %s write %u has unsupported pNext", api,
                  write_index);
        return false;
    }
    if (w.dstBinding > 0xFFFFu) {
        ok = false;
        ICD_ERROR("descriptor write: %s write %u has invalid binding", api,
                  write_index);
        return false;
    }
    if (w.descriptorCount == 0) {
        ok = false;
        ICD_ERROR("descriptor write: %s write %u descriptorCount must be "
                  "greater than zero", api, write_index);
        return false;
    }
    const bool buffer_type =
        aurora::descriptors::is_buffer(w.descriptorType);
    const bool image_type =
        aurora::descriptors::is_image_info(w.descriptorType);
    const bool texel_type =
        aurora::descriptors::is_texel_buffer(w.descriptorType);
    if (!buffer_type && !image_type && !texel_type &&
        w.descriptorType != VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK) {
        ok = false;
        ICD_ERROR("descriptor write: unsupported descriptor type %d",
                  static_cast<int>(w.descriptorType));
        return false;
    }
    const LayoutBinding* lb = nullptr;
    if (layout) {
        for (const LayoutBinding& candidate : layout->bindings)
            if (candidate.binding == w.dstBinding) lb = &candidate;
    }
    if (!lb) {
        ok = false;
        ICD_ERROR("descriptor write: binding %u is not declared by "
                  "the descriptor set layout", w.dstBinding);
        return false;
    }
    if (lb->count == 0) {
        // VUID-VkWriteDescriptorSet-dstBinding-00316.
        ok = false;
        ICD_ERROR("descriptor write: binding %u has descriptorCount 0 "
                  "(reserved) and cannot be updated", w.dstBinding);
        return false;
    }
    if (!layout_binding_allows_type(*lb, w.descriptorType)) {
        ok = false;
        ICD_ERROR("descriptor write: binding %u has layout type %d "
                  "but is updated as type %d%s", w.dstBinding,
                  static_cast<int>(lb->type),
                  static_cast<int>(w.descriptorType),
                  lb->type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT
                      ? " (not in its mutable descriptor type list)"
                      : "");
        return false;
    }
    const bool mutable_binding =
        lb->type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT;
    auto reset_mutable_element = [&](uint64_t key) {
        if (!mutable_binding) return;
        buffers.erase(key);
        images.erase(key);
        texel_buffers.erase(key);
        if (active_descriptor_types)
            active_descriptor_types->erase(key);
    };
    auto mark_mutable_element = [&](uint64_t key) {
        if (mutable_binding && active_descriptor_types)
            (*active_descriptor_types)[key] = w.descriptorType;
    };
    uint32_t max_count = lb->count;
    auto vit = variable_counts.find(w.dstBinding);
    if (vit != variable_counts.end()) max_count = vit->second;
    // Explicit null descriptors require the nullDescriptor feature.  A
    // partially-bound binding may be left unwritten, but writing a null
    // descriptor handle still needs nullDescriptor (VUIDs 02995/02997/02998).
    const bool allow_null = dev && dev->null_descriptor;
    const bool has_immutable = !lb->immutable_samplers.empty();
    if (w.descriptorType == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK) {
        if (!inline_data) {
            ok = false;
            ICD_ERROR("descriptor write: inline uniform block writes are "
                      "not representable in a push descriptor set");
            return false;
        }
        if (w.dstArrayElement % 4 != 0 || w.descriptorCount % 4 != 0) {
            ok = false;
            ICD_ERROR("descriptor write: inline uniform block "
                      "binding %u byte offset %u/count %u must be nonzero "
                      "multiples of 4", w.dstBinding, w.dstArrayElement,
                      w.descriptorCount);
            return false;
        }
        if (static_cast<uint64_t>(w.dstArrayElement) + w.descriptorCount >
            max_count) {
            ok = false;
            ICD_ERROR("descriptor write: inline uniform block "
                      "binding %u byte range [%u, +%u) exceeds the %u-byte "
                      "capacity", w.dstBinding, w.dstArrayElement,
                      w.descriptorCount, max_count);
            return false;
        }
        const VkWriteDescriptorSetInlineUniformBlock* inline_info = nullptr;
        bool pnext_ok = true;
        for (const VkBaseInStructure* ps =
                 reinterpret_cast<const VkBaseInStructure*>(w.pNext);
             ps; ps = ps->pNext) {
            if (ps->sType ==
                VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_INLINE_UNIFORM_BLOCK) {
                if (inline_info) {
                    ok = false;
                    ICD_ERROR("descriptor write: duplicate "
                              "VkWriteDescriptorSetInlineUniformBlock in "
                              "write %u", write_index);
                    pnext_ok = false;
                    break;
                }
                inline_info = reinterpret_cast<
                    const VkWriteDescriptorSetInlineUniformBlock*>(ps);
            } else {
                ok = false;
                ICD_ERROR("descriptor write: unsupported pNext "
                          "sType %u in inline uniform block write %u",
                          static_cast<unsigned>(ps->sType), write_index);
                pnext_ok = false;
                break;
            }
        }
        if (!pnext_ok) return false;
        if (!inline_info || inline_info->dataSize != w.descriptorCount ||
            inline_info->dataSize == 0 ||
            (inline_info->dataSize % 4) != 0 || !inline_info->pData) {
            ok = false;
            ICD_ERROR("descriptor write: inline uniform block "
                      "binding %u write requires "
                      "VkWriteDescriptorSetInlineUniformBlock with "
                      "dataSize == descriptorCount (%u) and non-null pData",
                      w.dstBinding, w.descriptorCount);
            return false;
        }
        auto dit = (*inline_data).find(w.dstBinding);
        if (dit == (*inline_data).end())
            dit = (*inline_data)
                      .emplace(w.dstBinding, std::vector<uint8_t>(max_count, 0))
                      .first;
        if (dit->second.size() < max_count)
            dit->second.resize(max_count, 0);
        std::memcpy(dit->second.data() + w.dstArrayElement,
                    inline_info->pData, w.descriptorCount);
        return ok;
    }
    if (static_cast<uint64_t>(w.dstArrayElement) + w.descriptorCount >
        max_count) {
        ok = false;
        ICD_ERROR("descriptor write: binding %u update range "
                  "[%u, +%u) exceeds descriptor count %u",
                  w.dstBinding, w.dstArrayElement, w.descriptorCount,
                  max_count);
        return false;
    }
    if (texel_type) {
        if (!w.pTexelBufferView) {
            ok = false;
            ICD_ERROR("descriptor write: texel buffer descriptor "
                      "pTexelBufferView must be present");
            return false;
        }
        const bool uniform =
            w.descriptorType == VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER;
        for (uint32_t e = 0; e < w.descriptorCount; ++e) {
            const uint32_t elem = w.dstArrayElement + e;
            const uint64_t key =
                (static_cast<uint64_t>(w.dstBinding) << 32) | elem;
            reset_mutable_element(key);
            AuroraTexelDesc d;
            d.type = w.descriptorType;
            if (w.pTexelBufferView[e] == VK_NULL_HANDLE) {
                if (!allow_null) {
                    ok = false;
                    ICD_ERROR("descriptor write: null texel buffer "
                              "descriptor for binding %u element %u "
                              "requires the nullDescriptor feature",
                              w.dstBinding, elem);
                    texel_buffers.erase(key);
                    continue;
                }
                stamp_texel_descriptor(&d);
                texel_buffers[key] = d;
                mark_mutable_element(key);
                continue;
            }
            VkBufferView_T* v = reinterpret_cast<VkBufferView_T*>(
                w.pTexelBufferView[e]);
            if (!is_obj(&v->h, ObjType::BufferView) ||
                v->device != dev || !v->buffer || !v->buffer->bound) {
                ok = false;
                ICD_ERROR("descriptor write: texel buffer view for "
                          "binding %u element %u is invalid or its buffer "
                          "is not bound to memory",
                          w.dstBinding, elem);
                texel_buffers.erase(key);
                continue;
            }
            const VkBufferUsageFlags need =
                uniform ? VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT
                        : VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT;
            if ((v->buffer->usage & need) == 0) {
                ok = false;
                ICD_ERROR("descriptor write: buffer for %s texel "
                          "descriptor binding %u element %u lacks the "
                          "matching texel-buffer usage bit",
                          uniform ? "UNIFORM" : "STORAGE", w.dstBinding,
                          elem);
                texel_buffers.erase(key);
                continue;
            }
            const bool fmt_ok =
                uniform ? is_uniform_texel_buffer_format(v->format)
                        : is_storage_texel_buffer_format(v->format);
            if (!fmt_ok) {
                ok = false;
                ICD_ERROR("descriptor write: format %d is not valid "
                          "for a %s texel buffer descriptor (binding %u "
                          "element %u)",
                          static_cast<int>(v->format),
                          uniform ? "UNIFORM" : "STORAGE", w.dstBinding,
                          elem);
                texel_buffers.erase(key);
                continue;
            }
            d.view = v;
            d.valid = true;
            stamp_texel_descriptor(&d);
            texel_buffers[key] = d;
            mark_mutable_element(key);
        }
        return ok;
    }
    if (image_type) {
        if (!w.pImageInfo) {
            ok = false;
            ICD_ERROR("descriptor write: image pImageInfo must be present");
            return false;
        }
        for (uint32_t e = 0; e < w.descriptorCount; ++e) {
            const uint32_t elem = w.dstArrayElement + e;
            const uint64_t key =
                (static_cast<uint64_t>(w.dstBinding) << 32) | elem;
            reset_mutable_element(key);
            const VkDescriptorImageInfo& ii = w.pImageInfo[e];
            AuroraImageDesc d;
            d.type = w.descriptorType;
            d.layout = ii.imageLayout;
            const bool immutable_slot_valid =
                has_immutable && elem < lb->immutable_samplers.size();
            VkSampler_T* immutable_sampler =
                immutable_slot_valid ? lb->immutable_samplers[elem] : nullptr;
            const uint64_t immutable_sampler_id =
                immutable_slot_valid && elem < lb->immutable_sampler_ids.size()
                    ? lb->immutable_sampler_ids[elem]
                    : 0;
            if (w.descriptorType == VK_DESCRIPTOR_TYPE_SAMPLER) {
                if (has_immutable) {
                    if (!push_descriptor) {
                        // VUID-VkWriteDescriptorSet-descriptorType-02752.
                        ok = false;
                        ICD_ERROR("descriptor write: SAMPLER binding %u "
                                  "uses immutable samplers and cannot be "
                                  "written through vkUpdateDescriptorSets",
                                  w.dstBinding);
                        images.erase(key);
                        continue;
                    }
                    if (!immutable_slot_valid) {
                        ok = false;
                        ICD_ERROR("descriptor write: push SAMPLER binding %u "
                                  "has no immutable sampler for element %u",
                                  w.dstBinding, elem);
                        images.erase(key);
                        continue;
                    }
                    // Push descriptor semantics: pImageInfo is ignored and
                    // the immutable sampler from the layout is pushed.
                    d.sampler = immutable_sampler;
                    d.sampler_id = immutable_sampler_id;
                    d.valid = true;
                    stamp_image_descriptor(&d);
                    images[key] = d;
                    mark_mutable_element(key);
                    continue;
                }
                VkSampler_T* s =
                    reinterpret_cast<VkSampler_T*>(ii.sampler);
                if (!is_obj(&s->h, ObjType::Sampler) ||
                    s->device != dev) {
                    ok = false;
                    ICD_ERROR("descriptor write: SAMPLER binding %u element "
                              "%u needs a valid sampler created on this "
                              "device", w.dstBinding, e);
                    images.erase(key);
                    continue;
                }
                if (s->has_ycbcr) {
                    ok = false;
                    ICD_ERROR("descriptor write: SAMPLER binding %u element "
                              "%u uses a scalar YCbCr-conversion sampler; "
                              "YCbCr requires a COMBINED_IMAGE_SAMPLER with "
                              "matching view/sampler conversions",
                              w.dstBinding, e);
                    images.erase(key);
                    continue;
                }
                d.sampler = s;
                d.valid = true;
                stamp_image_descriptor(&d);
                images[key] = d;
                mark_mutable_element(key);
                continue;
            }
            const bool view_null = ii.imageView == VK_NULL_HANDLE;
            const VkSampler_T* raw_sampler =
                reinterpret_cast<const VkSampler_T*>(ii.sampler);
            const bool sampler_null = ii.sampler == VK_NULL_HANDLE;
            const bool combined =
                w.descriptorType ==
                VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            const bool combined_immutable = combined && has_immutable;
            const bool null_desc =
                view_null || (combined && !has_immutable && sampler_null);
            if (null_desc) {
                if (!allow_null || w.descriptorType ==
                                       VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT) {
                    ok = false;
                    ICD_ERROR("descriptor write: null image "
                              "descriptor for binding %u element %u "
                              "requires the nullDescriptor feature%s",
                              w.dstBinding, e,
                              w.descriptorType ==
                                      VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT
                                  ? " (input attachments cannot be null)"
                                  : "");
                    images.erase(key);
                    continue;
                }
                if (combined_immutable && immutable_slot_valid) {
                    d.sampler = immutable_sampler;
                    d.sampler_id = immutable_sampler_id;
                }
                d.valid = false;
                stamp_image_descriptor(&d);
                images[key] = d;
                mark_mutable_element(key);
                continue;
            }
            VkImageView_T* v =
                reinterpret_cast<VkImageView_T*>(ii.imageView);
            if (!is_obj(&v->h, ObjType::ImageView) || v->device != dev ||
                !v->image || !v->image->bound) {
                ok = false;
                ICD_ERROR("descriptor write: image view for binding "
                          "%u element %u is invalid or not bound to memory",
                          w.dstBinding, e);
                images.erase(key);
                continue;
            }
            if (w.descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE) {
                if (!(v->usage & VK_IMAGE_USAGE_STORAGE_BIT)) {
                    ok = false;
                    ICD_ERROR("descriptor write: image view for "
                              "STORAGE_IMAGE binding %u element %u was "
                              "not created with a usage permitting "
                              "VK_IMAGE_USAGE_STORAGE_BIT",
                              w.dstBinding, e);
                    images.erase(key);
                    continue;
                }
                const VkImage_T* simg = v->image;
                const bool storage_fmt_ok =
                    is_storage_image_format(v->format);
                const bool one_d =
                    simg->info.imageType == VK_IMAGE_TYPE_1D;
                const bool image_is_3d =
                    simg->info.imageType == VK_IMAGE_TYPE_3D;
                const bool view_3d_2d_array =
                    aurora::vk11::maint::is_3d_2d_array_view(
                        simg->info.imageType, simg->info.flags,
                        v->view_type) &&
                    v->view_type == VK_IMAGE_VIEW_TYPE_2D;
                const bool image_2d_view_flag =
                    (simg->info.flags &
                     VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT) != 0;
                if (image_2d_view_flag && !dev->image_2d_view_of_3d) {
                    // VUID-VkDescriptorImageInfo-descriptorType-06713.
                    ok = false;
                    ICD_ERROR("descriptor write: STORAGE_IMAGE binding %u "
                              "element %u uses a 2D view of a 3D image "
                              "created with "
                              "VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT "
                              "but the image2DViewOf3D feature is not "
                              "enabled on this device", w.dstBinding, e);
                    images.erase(key);
                    continue;
                }
                const bool view_ok =
                    one_d ? (v->view_type == VK_IMAGE_VIEW_TYPE_1D ||
                             v->view_type == VK_IMAGE_VIEW_TYPE_1D_ARRAY)
                          : (image_is_3d
                                 ? (v->view_type == VK_IMAGE_VIEW_TYPE_3D ||
                                    view_3d_2d_array)
                                 : (v->view_type == VK_IMAGE_VIEW_TYPE_2D));
                const uint32_t max_layers =
                    view_3d_2d_array
                        ? aurora::vk11::maint::image_mip_depth_sized(
                              simg->info.extent.depth,
                              v->base_mip_level)
                        : image_array_layers(simg);
                const bool layer_range_ok =
                    one_d ? (v->layer_count >= 1 &&
                             v->layer_count <= simg->info.arrayLayers &&
                             v->base_array_layer < simg->info.arrayLayers)
                          : (v->layer_count == 1 &&
                             v->base_array_layer < max_layers &&
                             v->base_mip_level <
                                 (simg->info.mipLevels
                                      ? simg->info.mipLevels
                                      : 1));
                if (!storage_fmt_ok || !view_ok || !layer_range_ok ||
                    simg->info.samples != VK_SAMPLE_COUNT_1_BIT ||
                    v->mip_levels != 1 ||
                    (one_d && simg->info.mipLevels != 1)) {
                    ok = false;
                    ICD_ERROR("descriptor write: STORAGE_IMAGE "
                              "binding %u element %u requires a 1x, "
                              "single-mip-level 1D/1D_ARRAY, 2D or 3D view "
                              "of an RGBA8_UNORM/UINT/SINT, R32_UINT/"
                              "SINT/SFLOAT, RGBA16F/UINT/SINT or R8/R16/"
                              "RG16 UINT/SINT/SFLOAT-compatible image",
                              w.dstBinding, e);
                    images.erase(key);
                    continue;
                }
                if (ii.imageLayout != VK_IMAGE_LAYOUT_GENERAL) {
                    ok = false;
                    ICD_ERROR("descriptor write: STORAGE_IMAGE "
                              "binding %u element %u requires "
                              "VK_IMAGE_LAYOUT_GENERAL (got %d)",
                              w.dstBinding, e,
                              static_cast<int>(ii.imageLayout));
                    images.erase(key);
                    continue;
                }
                d.view = v;
                d.valid = true;
                stamp_image_descriptor(&d);
                images[key] = d;
                mark_mutable_element(key);
                continue;
            }
            {
                const bool image_is_3d =
                    v->image->info.imageType == VK_IMAGE_TYPE_3D;
                const bool image_2d_view_flag =
                    (v->image->info.flags &
                     VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT) != 0;
                const bool descriptor_2d_view_of_3d =
                    image_is_3d && image_2d_view_flag &&
                    (v->view_type == VK_IMAGE_VIEW_TYPE_2D ||
                     v->view_type == VK_IMAGE_VIEW_TYPE_2D_ARRAY);
                if (descriptor_2d_view_of_3d &&
                    w.descriptorType != VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE &&
                    w.descriptorType !=
                        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER) {
                    // VUID-VkDescriptorImageInfo-imageView-07795.
                    ok = false;
                    ICD_ERROR("descriptor write: binding %u element %u "
                              "binds a 2D/2D_ARRAY view of a 3D image to "
                              "descriptor type %d; VK_EXT_image_2d_view_of_3d "
                              "2D views are only valid in STORAGE_IMAGE, "
                              "SAMPLED_IMAGE or COMBINED_IMAGE_SAMPLER "
                              "descriptors",
                              w.dstBinding, e,
                              static_cast<int>(w.descriptorType));
                    images.erase(key);
                    continue;
                }
                if (descriptor_2d_view_of_3d &&
                    v->view_type == VK_IMAGE_VIEW_TYPE_2D_ARRAY) {
                    // VUID-VkDescriptorImageInfo-imageView-06712.
                    ok = false;
                    ICD_ERROR("descriptor write: binding %u element %u "
                              "binds a 2D_ARRAY view of a 3D image created "
                              "with VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT "
                              "in a descriptor (VUID-VkDescriptorImageInfo-"
                              "imageView-06712)", w.dstBinding, e);
                    images.erase(key);
                    continue;
                }
            }
            if (w.descriptorType == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT) {
                if (v->min_lod != 0.0f) {
                    ok = false;
                    ICD_ERROR("descriptor write: INPUT_ATTACHMENT binding %u "
                              "element %u uses an image view with "
                              "VkImageViewMinLodCreateInfoEXT minLod %f; "
                              "VUID-VkWriteDescriptorSet-descriptorType-06450 "
                              "requires minLod 0.0",
                              w.dstBinding, e,
                              static_cast<double>(v->min_lod));
                    images.erase(key);
                    continue;
                }
                // Maintenance2 input attachments: 1x single-mip views of
                // colour (bounded to RGBA8/BGRA8 in the TEX input path) or
                // depth/stencil attachments, optionally arrayed for
                // multiview and with an aspect selected in the render
                // pass's VkRenderPassInputAttachmentAspectCreateInfo.
                const bool color_input_fmt =
                    input_attachment_tex_format(v->format, nullptr);
                const bool depth_input_fmt =
                    is_depth_image_format(v->format);
                const bool view_ok =
                    v->view_type == VK_IMAGE_VIEW_TYPE_2D ||
                    v->view_type == VK_IMAGE_VIEW_TYPE_2D_ARRAY;
                const ViewGeometry vg_in = image_view_geometry(v);
                bool aspect_ok = true;
                if (depth_input_fmt) {
                    const VkImageAspectFlags present =
                        aurora::depthfmt::present_aspects(v->format);
                    const VkImageAspectFlags view_aspect =
                        v->aspect_mask &
                        (VK_IMAGE_ASPECT_DEPTH_BIT |
                         VK_IMAGE_ASPECT_STENCIL_BIT);
                    aspect_ok = view_aspect != 0 &&
                                (view_aspect & ~present) == 0;
                } else if (color_input_fmt) {
                    aspect_ok =
                        (v->aspect_mask & VK_IMAGE_ASPECT_COLOR_BIT) != 0;
                }
                if (!view_ok || !(color_input_fmt || depth_input_fmt) ||
                    !aspect_ok || !vg_in.ok || v->layer_count < 1 ||
                    v->mip_levels != 1 ||
                    v->image->info.samples != VK_SAMPLE_COUNT_1_BIT) {
                    ok = false;
                    ICD_ERROR("descriptor write: INPUT_ATTACHMENT "
                              "binding %u element %u requires a 1x, "
                              "single-mip 2D/2D_ARRAY view of a supported "
                              "colour or depth/stencil attachment image "
                              "(format %d, viewType %d, mips %u, layers %u, "
                              "samples %d, geometry ok %d%s%s, aspect 0x%x)",
                              w.dstBinding, e, static_cast<int>(v->format),
                              static_cast<int>(v->view_type),
                              v->mip_levels, v->layer_count,
                              static_cast<int>(v->image->info.samples),
                              vg_in.ok ? 1 : 0,
                              vg_in.ok ? "" : ": ",
                              vg_in.ok ? "" : vg_in.error,
                              static_cast<unsigned>(v->aspect_mask));
                    images.erase(key);
                    continue;
                }
                const bool input_usage_ok =
                    v->usage_override
                        ? ((v->usage &
                            VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT) != 0)
                        : ((v->usage &
                            (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                             VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                             VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT)) != 0);
                if (!input_usage_ok) {
                    ok = false;
                    ICD_ERROR("descriptor write: image view for "
                              "INPUT_ATTACHMENT binding %u element %u "
                              "usage 0x%x does not include the required "
                              "input-attachment usage",
                              w.dstBinding, e,
                              static_cast<unsigned>(v->usage));
                    images.erase(key);
                    continue;
                }
                const bool input_layout_ok =
                    ii.imageLayout ==
                        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL ||
                    ii.imageLayout == VK_IMAGE_LAYOUT_GENERAL ||
                    (depth_input_fmt &&
                     (ii.imageLayout ==
                          VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL ||
                      ii.imageLayout ==
                          VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL ||
                      ii.imageLayout ==
                          VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_STENCIL_READ_ONLY_OPTIMAL ||
                      ii.imageLayout ==
                          VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL ||
                      ii.imageLayout ==
                          VK_IMAGE_LAYOUT_STENCIL_READ_ONLY_OPTIMAL));
                if (!input_layout_ok) {
                    ok = false;
                    ICD_ERROR("descriptor write: INPUT_ATTACHMENT "
                              "binding %u element %u layout %d is not a "
                              "valid read-only input-attachment layout",
                              w.dstBinding, e,
                              static_cast<int>(ii.imageLayout));
                    images.erase(key);
                    continue;
                }
                d.view = v;
                d.valid = true;
                stamp_image_descriptor(&d);
                images[key] = d;
                mark_mutable_element(key);
                continue;
            }
            if (v->image->info.imageType == VK_IMAGE_TYPE_3D &&
                (v->image->info.flags &
                 VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT) != 0 &&
                v->view_type == VK_IMAGE_VIEW_TYPE_2D &&
                !dev->sampler_2d_view_of_3d) {
                // VUID-VkDescriptorImageInfo-descriptorType-06714.
                ok = false;
                ICD_ERROR("descriptor write: %s binding %u element %u uses "
                          "a 2D view of a 3D image created with "
                          "VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT but "
                          "the sampler2DViewOf3D feature is not enabled on "
                          "this device",
                          combined ? "COMBINED_IMAGE_SAMPLER"
                                   : "SAMPLED_IMAGE",
                          w.dstBinding, e);
                images.erase(key);
                continue;
            }
            if (!(v->usage & VK_IMAGE_USAGE_SAMPLED_BIT)) {
                ok = false;
                ICD_ERROR("descriptor write: image view for binding %u "
                          "element %u does not permit "
                          "VK_IMAGE_USAGE_SAMPLED_BIT",
                          w.dstBinding, e);
                images.erase(key);
                continue;
            }
            if (!valid_sampled_image_layout(ii.imageLayout)) {
                ok = false;
                ICD_ERROR("descriptor write: %s binding %u element %u "
                          "imageLayout %d is not valid for a sampled image "
                          "descriptor",
                          combined ? "COMBINED_IMAGE_SAMPLER"
                                   : "SAMPLED_IMAGE",
                          w.dstBinding, e,
                          static_cast<int>(ii.imageLayout));
                images.erase(key);
                continue;
            }
            if (is_rgba10x6_format(v->format) &&
                !format_rgba10x6_usable(dev, v->format)) {
                ok = false;
                ICD_ERROR("descriptor write: R10X6G10X6B10X6A10X6_UNORM_4PACK16 "
                          "view for binding %u element %u requires the enabled "
                          "VK_EXT_rgba10x6_formats extension and its "
                          "formatRgba10x6WithoutYCbCrSampler feature",
                          w.dstBinding, e);
                images.erase(key);
                continue;
            }
            const bool ycbcr_view =
                is_ycbcr_conversion_format(v->image->info.format) &&
                !v->ycbcr_plane_view;
            if (ycbcr_view && !combined) {
                ok = false;
                ICD_ERROR("descriptor write: YCbCr multi-planar image "
                          "binding %u element %u requires "
                          "COMBINED_IMAGE_SAMPLER with a matching "
                          "sampler YCbCr conversion",
                          w.dstBinding, e);
                images.erase(key);
                continue;
            }
            if (ycbcr_view && !v->has_ycbcr) {
                ok = false;
                ICD_ERROR("descriptor write: YCbCr image view for "
                          "binding %u element %u has no "
                          "VkSamplerYcbcrConversionInfo",
                          w.dstBinding, e);
                images.erase(key);
                continue;
            }
            if (combined) {
                VkSampler_T* s = nullptr;
                if (has_immutable) {
                    if (!immutable_slot_valid) {
                        ok = false;
                        ICD_ERROR("descriptor write: COMBINED_IMAGE_SAMPLER "
                                  "binding %u has no immutable sampler for "
                                  "element %u", w.dstBinding, elem);
                        images.erase(key);
                        continue;
                    }
                    // Immutable sampler: pImageInfo::sampler is ignored.
                    s = immutable_sampler;
                    d.sampler_id = immutable_sampler_id;
                } else {
                    s = const_cast<VkSampler_T*>(raw_sampler);
                    if (!is_obj(&s->h, ObjType::Sampler) ||
                        s->device != dev) {
                        ok = false;
                        ICD_ERROR("descriptor write: "
                                  "COMBINED_IMAGE_SAMPLER binding %u element "
                                  "%u needs a valid sampler created on this "
                                  "device", w.dstBinding, e);
                        images.erase(key);
                        continue;
                    }
                }
                if (ycbcr_view &&
                    (!s->has_ycbcr ||
                     !ycbcr_config_equal(v->ycbcr, s->ycbcr))) {
                    ok = false;
                    ICD_ERROR("descriptor write: YCbCr binding %u "
                              "element %u view/sampler conversions are "
                              "not identically defined",
                              w.dstBinding, e);
                    images.erase(key);
                    continue;
                }
                d.sampler = s;
            }
            d.view = v;
            d.valid = true;
            stamp_image_descriptor(&d);
            images[key] = d;
            mark_mutable_element(key);
        }
        return ok;
    }
    if (!w.pBufferInfo) {
        ok = false;
        ICD_ERROR("descriptor write: pBufferInfo must be set");
        return false;
    }
    const bool uniform_buffer =
        w.descriptorType == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER ||
        w.descriptorType == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
    const VkPhysicalDeviceLimits& limits =
        dev ? dev->props.limits : g_physical.props.limits;
    const uint64_t offset_alignment =
        uniform_buffer
            ? std::max<uint32_t>(1, limits.minUniformBufferOffsetAlignment)
            : std::max<uint32_t>(1, limits.minStorageBufferOffsetAlignment);
    const uint64_t max_range =
        uniform_buffer ? limits.maxUniformBufferRange
                       : limits.maxStorageBufferRange;
    for (uint32_t e = 0; e < w.descriptorCount; ++e) {
        const uint32_t elem = w.dstArrayElement + e;
        const uint64_t key =
            (static_cast<uint64_t>(w.dstBinding) << 32) | elem;
        reset_mutable_element(key);
        const VkDescriptorBufferInfo& bi = w.pBufferInfo[e];
        if (bi.buffer == VK_NULL_HANDLE) {
            if (allow_null) {
                if (bi.offset != 0 || bi.range != VK_WHOLE_SIZE) {
                    ok = false;
                    ICD_ERROR("descriptor write: null buffer descriptor for "
                              "binding %u element %u must use offset 0 and "
                              "range VK_WHOLE_SIZE", w.dstBinding, e);
                    buffers.erase(key);
                    continue;
                }
                AuroraBufferDesc nd;
                buffers[key] = nd;  // explicit valid=false null
                mark_mutable_element(key);
                continue;
            }
            ok = false;
            ICD_ERROR("descriptor write: binding %u element %u has "
                      "a null buffer but nullDescriptor is disabled",
                      w.dstBinding, e);
            buffers.erase(key);
            continue;
        }
        VkBuffer_T* b = reinterpret_cast<VkBuffer_T*>(bi.buffer);
        if (!is_obj(&b->h, ObjType::Buffer) || b->device != dev ||
            !b->bound) {
            ok = false;
            ICD_ERROR("descriptor write: buffer is not bound to memory or "
                      "was created on another device");
            buffers.erase(key);
            continue;
        }
        const VkBufferUsageFlags need_usage =
            uniform_buffer ? VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT
                           : VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        if ((b->usage & need_usage) == 0) {
            ok = false;
            ICD_ERROR("descriptor write: buffer for %s descriptor binding %u "
                      "element %u lacks the required usage bit",
                      uniform_buffer ? "UNIFORM_BUFFER" : "STORAGE_BUFFER",
                      w.dstBinding, e);
            buffers.erase(key);
            continue;
        }
        if (bi.offset % offset_alignment != 0) {
            ok = false;
            ICD_ERROR("descriptor write: descriptor offset %llu for binding "
                      "%u element %u is not aligned to %llu",
                      static_cast<unsigned long long>(bi.offset),
                      w.dstBinding, e,
                      static_cast<unsigned long long>(offset_alignment));
            buffers.erase(key);
            continue;
        }
        if (bi.offset >= b->size) {
            ok = false;
            ICD_ERROR("descriptor write: descriptor offset out of "
                      "range");
            buffers.erase(key);
            continue;
        }
        if (bi.range != VK_WHOLE_SIZE && bi.range == 0) {
            ok = false;
            ICD_ERROR("descriptor write: descriptor range must be greater "
                      "than zero unless VK_WHOLE_SIZE");
            buffers.erase(key);
            continue;
        }
        uint64_t range = bi.range;
        if (range == VK_WHOLE_SIZE) range = b->size - bi.offset;
        if (range > b->size - bi.offset) {
            ok = false;
            ICD_ERROR("descriptor write: descriptor range out of "
                      "bounds");
            buffers.erase(key);
            continue;
        }
        if (range > max_range) {
            ok = false;
            ICD_ERROR("descriptor write: descriptor range %llu exceeds the "
                      "%s limit %llu (binding %u element %u)",
                      static_cast<unsigned long long>(range),
                      uniform_buffer ? "maxUniformBufferRange"
                                     : "maxStorageBufferRange",
                      static_cast<unsigned long long>(max_range),
                      w.dstBinding, e);
            buffers.erase(key);
            continue;
        }
        AuroraBufferDesc d;
        d.address = b->device_address + bi.offset;
        d.range = range;
        d.buffer_size = b->size;
        d.base_offset = bi.offset;
        d.valid = true;
        d.protected_resource = b->protected_resource;
        buffers[key] = d;
        mark_mutable_element(key);
    }
    return ok;
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkUpdateDescriptorSets(
    VkDevice device, uint32_t descriptorWriteCount,
    const VkWriteDescriptorSet* pDescriptorWrites, uint32_t descriptorCopyCount,
    const VkCopyDescriptorSet* pDescriptorCopies) {
    if (!valid_device(device)) return;
    if (descriptorWriteCount > 0 && !pDescriptorWrites) {
        ICD_ERROR("vkUpdateDescriptorSets: descriptorWriteCount %u with null "
                  "pDescriptorWrites", descriptorWriteCount);
        return;
    }
    if (descriptorCopyCount > 0 && !pDescriptorCopies) {
        ICD_ERROR("vkUpdateDescriptorSets: descriptorCopyCount %u with null "
                  "pDescriptorCopies", descriptorCopyCount);
        return;
    }
    for (uint32_t i = 0; i < descriptorWriteCount; ++i) {
        const VkWriteDescriptorSet& w = pDescriptorWrites[i];
        if (w.dstSet == VK_NULL_HANDLE) {
            ICD_ERROR("vkUpdateDescriptorSets: write %u has null dstSet", i);
            continue;
        }
        VkDescriptorSet_T* set =
            reinterpret_cast<VkDescriptorSet_T*>(w.dstSet);
        if (!is_obj(&set->h, ObjType::DescriptorSet) ||
            set->device != reinterpret_cast<VkDevice_T*>(device)) {
            ICD_ERROR("vkUpdateDescriptorSets: invalid destination set or "
                      "set from another device");
            continue;
        }
        std::vector<ExpandedDescriptorWrite> segments;
        if (!expand_descriptor_write(set->layout, set->variable_counts, w,
                                     "vkUpdateDescriptorSets", i,
                                     &segments)) {
            continue;
        }
        for (const ExpandedDescriptorWrite& ew : segments) {
            apply_descriptor_write(
                reinterpret_cast<VkDevice_T*>(device), set->layout,
                set->variable_counts, set->buffers, set->images,
                set->texel_buffers, &set->active_descriptor_types,
                &set->inline_data, ew.write, "vkUpdateDescriptorSets", i,
                false);
        }
    }
    // Spec vkUpdateDescriptorSets ordering: all writes are performed first,
    // then the copy operations in array order.  A single copy/write whose
    // range extends past its starting binding continues into consecutive
    // consistent bindings (VUIDs 00317/00318/00321/00346/00348/00349/02223-
    // 02225).  Inline uniform blocks copy bytes (srcArrayElement/
    // dstArrayElement/descriptorCount are byte offsets and byte counts,
    // multiples of 4).
    for (uint32_t i = 0; i < descriptorCopyCount; ++i) {
        const VkCopyDescriptorSet& c = pDescriptorCopies[i];
        if (c.sType != VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET ||
            c.pNext != nullptr) {
            ICD_ERROR("vkUpdateDescriptorSets: copy %u has bad sType or "
                      "non-null pNext", i);
            continue;
        }
        VkDescriptorSet_T* src =
            reinterpret_cast<VkDescriptorSet_T*>(c.srcSet);
        VkDescriptorSet_T* dst =
            reinterpret_cast<VkDescriptorSet_T*>(c.dstSet);
        if (!is_obj(&src->h, ObjType::DescriptorSet) ||
            !is_obj(&dst->h, ObjType::DescriptorSet) ||
            src->device != reinterpret_cast<VkDevice_T*>(device) ||
            dst->device != reinterpret_cast<VkDevice_T*>(device)) {
            ICD_ERROR("vkUpdateDescriptorSets: copy %u has invalid source/"
                      "destination set", i);
            continue;
        }
        if (c.descriptorCount == 0) {
            ICD_ERROR("vkUpdateDescriptorSets: copy %u descriptorCount must "
                      "be greater than zero", i);
            continue;
        }
        const LayoutBinding* slb = nullptr;
        const LayoutBinding* dlb = nullptr;
        if (src->layout)
            for (const LayoutBinding& lb : src->layout->bindings)
                if (lb.binding == c.srcBinding) slb = &lb;
        if (dst->layout)
            for (const LayoutBinding& lb : dst->layout->bindings)
                if (lb.binding == c.dstBinding) dlb = &lb;
        if (!slb || !dlb) {
            ICD_ERROR("vkUpdateDescriptorSets: copy %u references a binding "
                      "not present in its descriptor set layout", i);
            continue;
        }
        const bool src_mutable_layout =
            aurora::descriptors::is_mutable_descriptor_type(slb->type);
        const bool dst_mutable_layout =
            aurora::descriptors::is_mutable_descriptor_type(dlb->type);
        if (!src_mutable_layout && !dst_mutable_layout &&
            slb->type != dlb->type) {
            // VUID-VkCopyDescriptorSet-dstBinding-02632.
            ICD_ERROR("vkUpdateDescriptorSets: copy %u types differ (src %d, "
                      "dst %d)", i, static_cast<int>(slb->type),
                      static_cast<int>(dlb->type));
            continue;
        }
        if (dst_mutable_layout && !src_mutable_layout &&
            !mutable_type_set_contains(dlb->mutable_types, slb->type)) {
            // VUID-VkCopyDescriptorSet-dstSet-04612.
            ICD_ERROR("vkUpdateDescriptorSets: copy %u destination mutable "
                      "binding %u does not allow source descriptor type %d",
                      i, c.dstBinding, static_cast<int>(slb->type));
            continue;
        }
        if (src_mutable_layout && dst_mutable_layout &&
            !mutable_type_lists_equal(slb->mutable_types,
                                      dlb->mutable_types)) {
            // VUID-VkCopyDescriptorSet-dstSet-04614 (verified conservatively
            // for all mutable-to-mutable copies, matching the validation
            // contract for the mutable type-list pairing).
            ICD_ERROR("vkUpdateDescriptorSets: copy %u mutable source binding "
                      "%u and destination binding %u have different "
                      "descriptor type lists", i, c.srcBinding,
                      c.dstBinding);
            continue;
        }
        // VUID-VkCopyDescriptorSet-srcSet-01918/01920 and 04885/04887 require
        // matching UPDATE_AFTER_BIND layout/pool flags on both sets.
        const bool src_layout_uab =
            src->layout &&
            (src->layout->flags &
             VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT) != 0;
        const bool dst_layout_uab =
            dst->layout &&
            (dst->layout->flags &
             VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT) != 0;
        const bool src_pool_uab =
            src->pool &&
            (src->pool->flags &
             VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT) != 0;
        const bool dst_pool_uab =
            dst->pool &&
            (dst->pool->flags &
             VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT) != 0;
        if (src_layout_uab != dst_layout_uab ||
            src_pool_uab != dst_pool_uab) {
            ICD_ERROR("vkUpdateDescriptorSets: copy %u mixes update-after-bind "
                      "and non-update-after-bind sets/pools", i);
            continue;
        }
        const bool inline_type =
            slb->type == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK;
        if (inline_type &&
            (c.srcArrayElement % 4 != 0 || c.dstArrayElement % 4 != 0 ||
             c.descriptorCount % 4 != 0)) {
            ICD_ERROR("vkUpdateDescriptorSets: copy %u inline uniform block "
                      "offsets/count must be nonzero multiples of 4 (src "
                      "offset %u, dst offset %u, count %u)", i,
                      c.srcArrayElement, c.dstArrayElement,
                      c.descriptorCount);
            continue;
        }
        std::vector<ConsecutiveBindingSegment> src_segs;
        std::vector<ConsecutiveBindingSegment> dst_segs;
        std::string cerr;
        if (!resolve_consecutive_binding_segments(
                src->layout->bindings, src->variable_counts, c.srcBinding,
                c.srcArrayElement, c.descriptorCount, &src_segs, &cerr)) {
            ICD_ERROR("vkUpdateDescriptorSets: copy %u source range invalid: "
                      "%s", i, cerr.c_str());
            continue;
        }
        if (!resolve_consecutive_binding_segments(
                dst->layout->bindings, dst->variable_counts, c.dstBinding,
                c.dstArrayElement, c.descriptorCount, &dst_segs, &cerr)) {
            ICD_ERROR("vkUpdateDescriptorSets: copy %u destination range "
                      "invalid: %s", i, cerr.c_str());
            continue;
        }
        bool dst_immutable_sampler = false;
        for (const ConsecutiveBindingSegment& seg : dst_segs) {
            if (seg.binding->type == VK_DESCRIPTOR_TYPE_SAMPLER &&
                !seg.binding->immutable_samplers.empty()) {
                dst_immutable_sampler = true;
            }
        }
        if (dst_immutable_sampler) {
            // VUID-VkCopyDescriptorSet-dstBinding-02753.
            ICD_ERROR("vkUpdateDescriptorSets: copy %u targets SAMPLER "
                      "binding with immutable samplers", i);
            continue;
        }
        if (src == dst) {
            uint64_t src_lin = 0;
            uint64_t dst_lin = 0;
            if (!linear_descriptor_offset(src->layout->bindings,
                                          src->variable_counts, c.srcBinding,
                                          c.srcArrayElement, &src_lin) ||
                !linear_descriptor_offset(dst->layout->bindings,
                                          dst->variable_counts, c.dstBinding,
                                          c.dstArrayElement, &dst_lin)) {
                ICD_ERROR("vkUpdateDescriptorSets: copy %u could not resolve "
                          "linear range", i);
                continue;
            }
            // VUID-VkCopyDescriptorSet-srcSet-00349 (ranges may include
            // array elements from consecutive bindings).
            const uint64_t src_end = src_lin + c.descriptorCount;
            const uint64_t dst_end = dst_lin + c.descriptorCount;
            if (src_lin < dst_end && dst_lin < src_end) {
                ICD_ERROR("vkUpdateDescriptorSets: copy %u source and "
                          "destination ranges overlap within the same set", i);
                continue;
            }
        }
        const VkDescriptorType type = slb->type;
        const bool buffer_type = aurora::descriptors::is_buffer(type);
        const bool image_type = aurora::descriptors::is_image_info(type);
        const bool texel_type = aurora::descriptors::is_texel_buffer(type);
        size_t si = 0, di = 0;
        uint32_t soff = 0, doff = 0;
        uint32_t remaining = c.descriptorCount;
        bool failed = false;
        while (remaining > 0 && si < src_segs.size() &&
               di < dst_segs.size()) {
            const ConsecutiveBindingSegment& ss = src_segs[si];
            const ConsecutiveBindingSegment& ds = dst_segs[di];
            const uint32_t src_left = ss.count - soff;
            const uint32_t dst_left = ds.count - doff;
            const uint32_t chunk = std::min(remaining,
                                            std::min(src_left, dst_left));
            const bool src_is_mutable =
                aurora::descriptors::is_mutable_descriptor_type(
                    ss.binding->type);
            const bool dst_is_mutable =
                aurora::descriptors::is_mutable_descriptor_type(
                    ds.binding->type);
            if (inline_type) {
                const uint32_t src_cap = effective_layout_binding_count(
                    *ss.binding, src->variable_counts);
                const uint32_t dst_cap = effective_layout_binding_count(
                    *ds.binding, dst->variable_counts);
                auto sit = src->inline_data.find(ss.binding->binding);
                const uint32_t src_off = ss.array_element + soff;
                const uint32_t dst_off = ds.array_element + doff;
                if (sit == src->inline_data.end() ||
                    static_cast<uint64_t>(src_off) + chunk >
                        sit->second.size() ||
                    static_cast<uint64_t>(src_off) + chunk > src_cap) {
                    ICD_ERROR("vkUpdateDescriptorSets: copy %u source inline "
                              "uniform block binding %u has no descriptor "
                              "data", i, ss.binding->binding);
                    failed = true;
                    break;
                }
                auto dit = dst->inline_data.find(ds.binding->binding);
                if (dit == dst->inline_data.end())
                    dit = dst->inline_data
                              .emplace(ds.binding->binding,
                                       std::vector<uint8_t>(dst_cap, 0))
                              .first;
                if (dit->second.size() < dst_cap)
                    dit->second.resize(dst_cap, 0);
                if (static_cast<uint64_t>(dst_off) + chunk > dst_cap) {
                    ICD_ERROR("vkUpdateDescriptorSets: copy %u destination "
                              "inline uniform block binding %u range "
                              "overflows capacity", i, ds.binding->binding);
                    failed = true;
                    break;
                }
                std::memcpy(dit->second.data() + dst_off,
                            sit->second.data() + src_off, chunk);
            } else if (src_is_mutable || dst_is_mutable) {
                for (uint32_t j = 0; j < chunk; ++j) {
                    const uint32_t dst_elem =
                        ds.array_element + doff + j;
                    const uint64_t sk =
                        (static_cast<uint64_t>(ss.binding->binding) << 32) |
                        (ss.array_element + soff + j);
                    const uint64_t dk =
                        (static_cast<uint64_t>(ds.binding->binding) << 32) |
                        dst_elem;
                    VkDescriptorType src_type = ss.binding->type;
                    bool src_uninitialized = false;
                    if (src_is_mutable) {
                        auto ait = src->active_descriptor_types.find(sk);
                        if (ait == src->active_descriptor_types.end() ||
                            ait->second == VK_DESCRIPTOR_TYPE_MUTABLE_EXT) {
                            src_uninitialized = true;
                            src_type = VK_DESCRIPTOR_TYPE_MUTABLE_EXT;
                        } else {
                            src_type = ait->second;
                        }
                    }
                    VkDescriptorType new_active =
                        VK_DESCRIPTOR_TYPE_MUTABLE_EXT;
                    if (dst_is_mutable) {
                        if (src_uninitialized) {
                            if (!mutable_type_lists_equal(
                                    ss.binding->mutable_types,
                                    ds.binding->mutable_types)) {
                                // VUID-VkCopyDescriptorSet-dstSet-04614.
                                ICD_ERROR("vkUpdateDescriptorSets: copy %u "
                                          "copies an uninitialized mutable "
                                          "descriptor to a mutable binding "
                                          "%u with a different descriptor "
                                          "type list", i, c.dstBinding);
                                failed = true;
                                break;
                            }
                            new_active = VK_DESCRIPTOR_TYPE_MUTABLE_EXT;
                        } else {
                            new_active = src_type;
                            if (!mutable_type_set_contains(
                                    ds.binding->mutable_types,
                                    new_active)) {
                                // VUID-VkCopyDescriptorSet-dstSet-04612.
                                ICD_ERROR("vkUpdateDescriptorSets: copy %u "
                                          "new active descriptor type %d is "
                                          "not allowed by destination "
                                          "mutable binding %u", i,
                                          static_cast<int>(new_active),
                                          c.dstBinding);
                                failed = true;
                                break;
                            }
                        }
                    } else {
                        if (src_uninitialized || src_type != ds.binding->type) {
                            // VUID-VkCopyDescriptorSet-srcSet-04613.
                            ICD_ERROR("vkUpdateDescriptorSets: copy %u "
                                      "source mutable descriptor active type "
                                      "%d does not match destination binding "
                                      "%u type %d", i,
                                      static_cast<int>(src_type), c.dstBinding,
                                      static_cast<int>(ds.binding->type));
                            failed = true;
                            break;
                        }
                        new_active = ds.binding->type;
                    }
                    dst->buffers.erase(dk);
                    dst->images.erase(dk);
                    dst->texel_buffers.erase(dk);
                    dst->active_descriptor_types.erase(dk);
                    if (new_active == VK_DESCRIPTOR_TYPE_MUTABLE_EXT)
                        continue;  // uninitialized mutable descriptor
                    if (aurora::descriptors::is_buffer(new_active)) {
                        auto it = src->buffers.find(sk);
                        if (it != src->buffers.end())
                            dst->buffers[dk] = it->second;
                    } else if (aurora::descriptors::is_image_info(new_active)) {
                        auto it = src->images.find(sk);
                        if (it != src->images.end()) {
                            AuroraImageDesc value = it->second;
                            if (new_active ==
                                    VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER &&
                                !ds.binding->immutable_samplers.empty() &&
                                dst_elem <
                                    ds.binding->immutable_samplers.size()) {
                                value.sampler =
                                    ds.binding->immutable_samplers[dst_elem];
                                value.sampler_id =
                                    dst_elem <
                                            ds.binding
                                                ->immutable_sampler_ids.size()
                                        ? ds.binding->immutable_sampler_ids
                                              [dst_elem]
                                        : 0;
                                stamp_image_descriptor(&value);
                            }
                            dst->images[dk] = value;
                        }
                    } else if (aurora::descriptors::is_texel_buffer(
                                   new_active)) {
                        auto it = src->texel_buffers.find(sk);
                        if (it != src->texel_buffers.end())
                            dst->texel_buffers[dk] = it->second;
                    } else {
                        ICD_ERROR("vkUpdateDescriptorSets: descriptor copies "
                                  "for active type %d are not supported",
                                  static_cast<int>(new_active));
                        failed = true;
                        break;
                    }
                    if (dst_is_mutable)
                        dst->active_descriptor_types[dk] = new_active;
                }
            } else if (buffer_type) {
                for (uint32_t j = 0; j < chunk; ++j) {
                    const uint64_t sk =
                        (static_cast<uint64_t>(ss.binding->binding) << 32) |
                        (ss.array_element + soff + j);
                    const uint64_t dk =
                        (static_cast<uint64_t>(ds.binding->binding) << 32) |
                        (ds.array_element + doff + j);
                    auto it = src->buffers.find(sk);
                    if (it != src->buffers.end())
                        dst->buffers[dk] = it->second;
                    else
                        dst->buffers.erase(dk);
                }
            } else if (image_type) {
                for (uint32_t j = 0; j < chunk; ++j) {
                    const uint32_t dst_elem =
                        ds.array_element + doff + j;
                    const uint64_t sk =
                        (static_cast<uint64_t>(ss.binding->binding) << 32) |
                        (ss.array_element + soff + j);
                    const uint64_t dk =
                        (static_cast<uint64_t>(ds.binding->binding) << 32) |
                        dst_elem;
                    auto it = src->images.find(sk);
                    if (it == src->images.end()) {
                        dst->images.erase(dk);
                        continue;
                    }
                    AuroraImageDesc value = it->second;
                    if (type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER &&
                        !ds.binding->immutable_samplers.empty() &&
                        dst_elem < ds.binding->immutable_samplers.size()) {
                        value.sampler =
                            ds.binding->immutable_samplers[dst_elem];
                        value.sampler_id =
                            dst_elem < ds.binding->immutable_sampler_ids.size()
                                ? ds.binding
                                      ->immutable_sampler_ids[dst_elem]
                                : 0;
                        stamp_image_descriptor(&value);
                    }
                    dst->images[dk] = value;
                }
            } else if (texel_type) {
                for (uint32_t j = 0; j < chunk; ++j) {
                    const uint64_t sk =
                        (static_cast<uint64_t>(ss.binding->binding) << 32) |
                        (ss.array_element + soff + j);
                    const uint64_t dk =
                        (static_cast<uint64_t>(ds.binding->binding) << 32) |
                        (ds.array_element + doff + j);
                    auto it = src->texel_buffers.find(sk);
                    if (it != src->texel_buffers.end())
                        dst->texel_buffers[dk] = it->second;
                    else
                        dst->texel_buffers.erase(dk);
                }
            } else {
                ICD_ERROR("vkUpdateDescriptorSets: descriptor copies for "
                          "type %d are not supported", static_cast<int>(type));
                failed = true;
                break;
            }
            if (failed) break;
            remaining -= chunk;
            soff += chunk;
            if (soff >= src_left) {
                ++si;
                soff = 0;
            }
            doff += chunk;
            if (doff >= dst_left) {
                ++di;
                doff = 0;
            }
        }
        if (!failed && remaining != 0) {
            ICD_ERROR("vkUpdateDescriptorSets: copy %u range could not be "
                      "resolved across consecutive bindings", i);
        }
    }
}
