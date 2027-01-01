// Bounded Vulkan texel-buffer tests for the Aurora ICD, linked directly
// against libvulkan_aurora.so.
//
// Covers:
//   * VkBufferView creation/destruction and range/offset/alignment/format/
//     usage validation for the bounded texel-buffer format slice
//     (uniform: R32_SFLOAT/R32_UINT/R32_SINT; storage: the same three plus
//     RGBA8_UNORM and RGBA16F);
//   * VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER and
//     VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER descriptor set layouts, pools,
//     writes (including arrays), vkCopyDescriptorSet copies, updates and
//     partially-bound/null handling;
//   * uniform fetch (samplerBuffer/usamplerBuffer/isamplerBuffer) and storage
//     read/write + R32_UINT/R32_SINT image atomics + imageSize + format
//     conversions on RefBackend and the RTL SimBackend, with an independent
//     CPU model and byte-exact RefBackend-vs-RTL dumps;
//   * loud negative matrices for unsupported formats/usages/descriptor types,
//     invalid views, null descriptors without nullDescriptor/partial binding,
//     and shader/layout/format mismatches.
//
// The shaders are 1-D (32x1) so the same SPIR-V executes through the ICD on
// both the host RefBackend and the Verilator/RTL SimBackend.
#include <vulkan/vulkan.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>

extern "C" int aurora_icd_live_objects(void);

namespace {

int g_failures = 0;

#define EXPECT(cond, msg)                                                    \
    do {                                                                     \
        if (!(cond)) {                                                       \
            std::fprintf(stderr, "FAIL: %s (%s:%d)\n", msg, __FILE__,         \
                         __LINE__);                                          \
            ++g_failures;                                                    \
        }                                                                    \
    } while (0)

#define VK_CHECK(expr)                                                       \
    do {                                                                     \
        VkResult _r = (expr);                                                \
        if (_r != VK_SUCCESS) {                                              \
            std::fprintf(stderr, "FAIL: %s -> %d (%s:%d)\n", #expr,          \
                         static_cast<int>(_r), __FILE__, __LINE__);          \
            ++g_failures;                                                    \
            return false;                                                    \
        }                                                                    \
    } while (0)

std::vector<uint8_t> read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)),
                                std::istreambuf_iterator<char>());
}

uint32_t f32_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return u;
}
float bits_f32(uint32_t u) {
    float f = 0;
    std::memcpy(&f, &u, 4);
    return f;
}
uint32_t u32_le(const uint8_t* p) {
    uint32_t u = 0;
    std::memcpy(&u, p, 4);
    return u;
}
int32_t i32_bits(uint32_t u) {
    int32_t v = 0;
    std::memcpy(&v, &u, 4);
    return v;
}
uint32_t smin_bits(uint32_t a, uint32_t b) {
    return i32_bits(a) < i32_bits(b) ? a : b;
}
uint32_t smax_bits(uint32_t a, uint32_t b) {
    return i32_bits(a) > i32_bits(b) ? a : b;
}

// Exact IEEE binary16 <-> binary32 reference matching the bounded storage
// conversion contract (round-to-nearest-even, subnormals, canonical NaN).
uint32_t ref_f16_to_f32_bits(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x3ffu;
    if (exp == 0) {
        if (mant == 0) return sign;
        int e = -14;
        while ((mant & 0x400u) == 0) {
            mant <<= 1;
            --e;
        }
        mant &= 0x3ffu;
        return sign | (static_cast<uint32_t>(e + 127) << 23) |
               (mant << 13);
    }
    if (exp == 31)
        return sign | 0x7f800000u | (mant << 13);
    return sign | ((exp - 15 + 127) << 23) | (mant << 13);
}
uint16_t ref_f32_to_f16_bits(uint32_t x) {
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t exp = (x >> 23) & 0xffu;
    const uint32_t mant = x & 0x7fffffu;
    if (exp == 0xffu)
        return static_cast<uint16_t>(sign | 0x7c00u |
                                     (mant != 0 ? 0x200u : 0u));
    const int e = static_cast<int>(exp) - 112;
    if (e >= 31) return static_cast<uint16_t>(sign | 0x7c00u);
    if (e <= 0) {
        if (e < -10) return static_cast<uint16_t>(sign);
        const uint32_t ms = mant | 0x800000u;
        const uint32_t sh = static_cast<uint32_t>(14 - e);
        uint32_t half = ms >> sh;
        const uint32_t rem = ms & ((1u << sh) - 1u);
        const uint32_t halfway = 1u << (sh - 1u);
        if (rem > halfway || (rem == halfway && (half & 1u) != 0)) ++half;
        return static_cast<uint16_t>(sign | half);
    }
    uint32_t half = (static_cast<uint32_t>(e) << 10) | (mant >> 13);
    const uint32_t rem = mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (half & 1u) != 0)) ++half;
    return static_cast<uint16_t>(sign | half);
}

void append_dump(const void* data, size_t bytes) {
    const char* path = std::getenv("AURORA_VK_TEXEL_OUT");
    if (!path || !path[0]) return;
    std::ofstream f(path, std::ios::binary | std::ios::app);
    f.write(reinterpret_cast<const char*>(data),
            static_cast<std::streamsize>(bytes));
    EXPECT(f.good(), "texel-buffer dump appended");
}

struct Ctx {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cb = VK_NULL_HANDLE;
    bool sim = false;
    bool null_descriptor = false;
    bool texel_alignment = false;

    bool init(bool enable_null = true, bool enable_texel_alignment = false) {
        EXPECT(aurora_icd_live_objects() == 0, "ICD starts with live objects");
        const char* backend = std::getenv("AURORA_VK_BACKEND");
        sim = backend && std::strcmp(backend, "sim") == 0;
        VkApplicationInfo app{};
        app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app.apiVersion = VK_API_VERSION_1_3;
        VkInstanceCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &app;
        VK_CHECK(vkCreateInstance(&ici, nullptr, &instance));
        uint32_t count = 1;
        VK_CHECK(vkEnumeratePhysicalDevices(instance, &count, &phys));
        EXPECT(count == 1, "exactly one physical device");
        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = 0;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        VkPhysicalDeviceFeatures enabled{};
        enabled.shaderStorageImageExtendedFormats = VK_TRUE;
        enabled.fragmentStoresAndAtomics = VK_TRUE;
        enabled.vertexPipelineStoresAndAtomics = VK_TRUE;
        VkPhysicalDeviceRobustness2FeaturesEXT r2{};
        r2.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ROBUSTNESS_2_FEATURES_EXT;
        r2.nullDescriptor = enable_null ? VK_TRUE : VK_FALSE;
        VkPhysicalDeviceTexelBufferAlignmentFeaturesEXT tba{};
        tba.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TEXEL_BUFFER_ALIGNMENT_FEATURES_EXT;
        tba.texelBufferAlignment = enable_texel_alignment ? VK_TRUE : VK_FALSE;
        std::vector<const char*> extensions;
        if (enable_null) {
            extensions.push_back("VK_EXT_robustness2");
            r2.pNext = enable_texel_alignment ? &tba : nullptr;
        }
        if (enable_texel_alignment)
            extensions.push_back("VK_EXT_texel_buffer_alignment");
        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        if (enable_null) {
            dci.pNext = &r2;
        } else if (enable_texel_alignment) {
            dci.pNext = &tba;
        }
        if (!extensions.empty()) {
            dci.enabledExtensionCount =
                static_cast<uint32_t>(extensions.size());
            dci.ppEnabledExtensionNames = extensions.data();
        }
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.pEnabledFeatures = &enabled;
        VK_CHECK(vkCreateDevice(phys, &dci, nullptr, &device));
        null_descriptor = enable_null;
        texel_alignment = enable_texel_alignment;
        vkGetDeviceQueue(device, 0, 0, &queue);
        VkCommandPoolCreateInfo pci{};
        pci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        pci.queueFamilyIndex = 0;
        VK_CHECK(vkCreateCommandPool(device, &pci, nullptr, &pool));
        VkCommandBufferAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        ai.commandPool = pool;
        ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ai.commandBufferCount = 1;
        VK_CHECK(vkAllocateCommandBuffers(device, &ai, &cb));
        return true;
    }
    void destroy() {
        if (pool) vkDestroyCommandPool(device, pool, nullptr);
        if (device) vkDestroyDevice(device, nullptr);
        if (instance) vkDestroyInstance(instance, nullptr);
        pool = VK_NULL_HANDLE;
        device = VK_NULL_HANDLE;
        instance = VK_NULL_HANDLE;
    }
};

struct Buffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    void* mapped = nullptr;
    VkDeviceSize size = 0;
};

bool make_buffer(Ctx& ctx, VkDeviceSize size, VkBufferUsageFlags usage,
                 Buffer* out) {
    VkBufferCreateInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bi.size = size;
    bi.usage = usage;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VK_CHECK(vkCreateBuffer(ctx.device, &bi, nullptr, &out->buffer));
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(ctx.device, out->buffer, &req);
    VkMemoryAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = 0;
    VK_CHECK(vkAllocateMemory(ctx.device, &ai, nullptr, &out->memory));
    VK_CHECK(vkBindBufferMemory(ctx.device, out->buffer, out->memory, 0));
    VK_CHECK(vkMapMemory(ctx.device, out->memory, 0, VK_WHOLE_SIZE, 0,
                         &out->mapped));
    out->size = size;
    std::memset(out->mapped, 0, static_cast<size_t>(size));
    return true;
}

void destroy_buffer(Ctx& ctx, Buffer* b) {
    if (b->mapped && b->memory)
        vkUnmapMemory(ctx.device, b->memory);
    if (b->buffer) vkDestroyBuffer(ctx.device, b->buffer, nullptr);
    if (b->memory) vkFreeMemory(ctx.device, b->memory, nullptr);
    *b = Buffer{};
}

VkResult create_view(Ctx& ctx, VkBuffer buffer, VkFormat format,
                     VkDeviceSize offset, VkDeviceSize range,
                     VkBufferView* out) {
    VkBufferViewCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO;
    ci.buffer = buffer;
    ci.format = format;
    ci.offset = offset;
    ci.range = range;
    return vkCreateBufferView(ctx.device, &ci, nullptr, out);
}

bool make_view(Ctx& ctx, Buffer& b, VkFormat format, VkDeviceSize offset,
               VkDeviceSize range, VkBufferView* out) {
    VkResult r = create_view(ctx, b.buffer, format, offset, range, out);
    if (r != VK_SUCCESS) {
        std::fprintf(stderr, "FAIL: vkCreateBufferView -> %d (%s:%d)\n",
                     static_cast<int>(r), __FILE__, __LINE__);
        ++g_failures;
        return false;
    }
    return true;
}

void destroy_view(Ctx& ctx, VkBufferView* v) {
    if (*v) vkDestroyBufferView(ctx.device, *v, nullptr);
    *v = VK_NULL_HANDLE;
}

struct BindingSpec {
    uint32_t binding = 0;
    VkDescriptorType type = VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER;
    uint32_t count = 1;
    VkDescriptorBindingFlags flags = 0;
};

struct Pipeline {
    VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VkDescriptorSet set = VK_NULL_HANDLE;
    VkDescriptorSet set2 = VK_NULL_HANDLE;
};

bool create_pipeline(Ctx& ctx, Pipeline* p,
                     const std::vector<BindingSpec>& specs,
                     const std::string& spv_path, uint32_t max_sets = 2,
                     bool expect_success = true) {
    std::vector<VkDescriptorSetLayoutBinding> binds(specs.size());
    std::vector<VkDescriptorBindingFlags> flags(specs.size());
    bool any_flags = false;
    std::map<VkDescriptorType, uint32_t> type_counts;
    for (size_t i = 0; i < specs.size(); ++i) {
        binds[i].binding = specs[i].binding;
        binds[i].descriptorType = specs[i].type;
        binds[i].descriptorCount = specs[i].count;
        binds[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        flags[i] = specs[i].flags;
        if (flags[i]) any_flags = true;
        type_counts[specs[i].type] += specs[i].count * max_sets + 4;
    }
    VkDescriptorSetLayoutBindingFlagsCreateInfo fi{};
    fi.sType =
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO;
    fi.bindingCount = static_cast<uint32_t>(flags.size());
    fi.pBindingFlags = flags.data();
    VkDescriptorSetLayoutCreateInfo sli{};
    sli.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    if (any_flags) sli.pNext = &fi;
    sli.bindingCount = static_cast<uint32_t>(binds.size());
    sli.pBindings = binds.data();
    VkResult r = vkCreateDescriptorSetLayout(ctx.device, &sli, nullptr,
                                             &p->set_layout);
    if (r != VK_SUCCESS) {
        std::fprintf(stderr, "FAIL: set layout -> %d\n", static_cast<int>(r));
        ++g_failures;
        return false;
    }
    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &p->set_layout;
    r = vkCreatePipelineLayout(ctx.device, &pli, nullptr, &p->layout);
    if (r != VK_SUCCESS) {
        std::fprintf(stderr, "FAIL: pipeline layout -> %d\n",
                     static_cast<int>(r));
        ++g_failures;
        return false;
    }
    std::vector<VkDescriptorPoolSize> sizes;
    for (const auto& kv : type_counts) {
        VkDescriptorPoolSize s{};
        s.type = kv.first;
        s.descriptorCount = kv.second;
        sizes.push_back(s);
    }
    VkDescriptorPoolCreateInfo dpi{};
    dpi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpi.maxSets = max_sets;
    dpi.poolSizeCount = static_cast<uint32_t>(sizes.size());
    dpi.pPoolSizes = sizes.data();
    r = vkCreateDescriptorPool(ctx.device, &dpi, nullptr, &p->pool);
    if (r != VK_SUCCESS) {
        std::fprintf(stderr, "FAIL: descriptor pool -> %d\n",
                     static_cast<int>(r));
        ++g_failures;
        return false;
    }
    std::vector<uint8_t> spv = read_file(spv_path);
    if (spv.empty()) {
        std::fprintf(stderr, "FAIL: cannot read %s\n", spv_path.c_str());
        ++g_failures;
        return false;
    }
    VkShaderModuleCreateInfo smi{};
    smi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smi.codeSize = spv.size();
    smi.pCode = reinterpret_cast<const uint32_t*>(spv.data());
    VkShaderModule module = VK_NULL_HANDLE;
    r = vkCreateShaderModule(ctx.device, &smi, nullptr, &module);
    if (r == VK_SUCCESS) {
        VkComputePipelineCreateInfo cpi{};
        cpi.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpi.stage.sType =
            VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpi.stage.module = module;
        cpi.stage.pName = "main";
        cpi.layout = p->layout;
        r = vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1, &cpi,
                                     nullptr, &p->pipeline);
        vkDestroyShaderModule(ctx.device, module, nullptr);
    }
    if (r != VK_SUCCESS) {
        if (expect_success) {
            std::fprintf(stderr, "FAIL: compute pipeline %s -> %d\n",
                         spv_path.c_str(), static_cast<int>(r));
            ++g_failures;
        }
        return false;
    }
    return true;
}

bool allocate_set(Ctx& ctx, Pipeline& p, VkDescriptorSet* out) {
    VkDescriptorSetAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ai.descriptorPool = p.pool;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &p.set_layout;
    VkResult r = vkAllocateDescriptorSets(ctx.device, &ai, out);
    if (r != VK_SUCCESS) {
        std::fprintf(stderr, "FAIL: allocate set -> %d\n",
                     static_cast<int>(r));
        ++g_failures;
        return false;
    }
    return true;
}

void destroy_pipeline(Ctx& ctx, Pipeline* p) {
    if (p->pipeline) vkDestroyPipeline(ctx.device, p->pipeline, nullptr);
    if (p->pool) vkDestroyDescriptorPool(ctx.device, p->pool, nullptr);
    if (p->layout) vkDestroyPipelineLayout(ctx.device, p->layout, nullptr);
    if (p->set_layout)
        vkDestroyDescriptorSetLayout(ctx.device, p->set_layout, nullptr);
    *p = Pipeline{};
}

void write_texel(Ctx& ctx, VkDescriptorSet set, uint32_t binding,
                 VkDescriptorType type, uint32_t dst_element,
                 const std::vector<VkBufferView>& views) {
    VkWriteDescriptorSet w{};
    w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w.dstSet = set;
    w.dstBinding = binding;
    w.dstArrayElement = dst_element;
    w.descriptorCount = static_cast<uint32_t>(views.size());
    w.descriptorType = type;
    w.pTexelBufferView = views.empty() ? nullptr : views.data();
    vkUpdateDescriptorSets(ctx.device, 1, &w, 0, nullptr);
}

void write_storage_buffer(Ctx& ctx, VkDescriptorSet set, uint32_t binding,
                          VkBuffer buffer, VkDeviceSize range) {
    VkDescriptorBufferInfo bi{buffer, 0, range};
    VkWriteDescriptorSet w{};
    w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w.dstSet = set;
    w.dstBinding = binding;
    w.descriptorCount = 1;
    w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    w.pBufferInfo = &bi;
    vkUpdateDescriptorSets(ctx.device, 1, &w, 0, nullptr);
}

void copy_descriptor(Ctx& ctx, VkDescriptorSet src_set, uint32_t src_binding,
                     uint32_t src_element, VkDescriptorSet dst_set,
                     uint32_t dst_binding, uint32_t dst_element,
                     uint32_t count) {
    VkCopyDescriptorSet c{};
    c.sType = VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET;
    c.srcSet = src_set;
    c.srcBinding = src_binding;
    c.srcArrayElement = src_element;
    c.dstSet = dst_set;
    c.dstBinding = dst_binding;
    c.dstArrayElement = dst_element;
    c.descriptorCount = count;
    vkUpdateDescriptorSets(ctx.device, 0, nullptr, 1, &c);
}

bool dispatch_only(Ctx& ctx, Pipeline& p, VkDescriptorSet set,
                   VkResult* submit_result = nullptr) {
    if (vkResetCommandBuffer(ctx.cb, 0) != VK_SUCCESS) return false;
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    if (vkBeginCommandBuffer(ctx.cb, &bi) != VK_SUCCESS) return false;
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
    vkCmdBindDescriptorSets(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                            p.layout, 0, 1, &set, 0, nullptr);
    vkCmdDispatch(ctx.cb, 1, 1, 1);
    if (vkEndCommandBuffer(ctx.cb) != VK_SUCCESS) return false;
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &ctx.cb;
    VkResult r = vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE);
    if (submit_result) *submit_result = r;
    if (r != VK_SUCCESS) return true;
    if (vkQueueWaitIdle(ctx.queue) != VK_SUCCESS) return false;
    return true;
}

// ---------------------------------------------------------------------------
// Feature/format/limit queries and VkBufferView validation
// ---------------------------------------------------------------------------
bool test_format_queries_and_views(Ctx& ctx) {
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(ctx.phys, &props);
    EXPECT(props.limits.maxTexelBufferElements == (1u << 20),
           "maxTexelBufferElements advertises the bounded 1M-texel limit");
    VkFormatProperties fp{};
    auto fmt = [&](VkFormat f) {
        vkGetPhysicalDeviceFormatProperties(ctx.phys, f, &fp);
        return fp;
    };
    const VkFormatFeatureFlags kU = VK_FORMAT_FEATURE_UNIFORM_TEXEL_BUFFER_BIT;
    const VkFormatFeatureFlags kS = VK_FORMAT_FEATURE_STORAGE_TEXEL_BUFFER_BIT;
    const VkFormatFeatureFlags kA =
        VK_FORMAT_FEATURE_STORAGE_TEXEL_BUFFER_ATOMIC_BIT;
    const VkFormatFeatureFlags kV = VK_FORMAT_FEATURE_VERTEX_BUFFER_BIT;
    VkFormatProperties p = fmt(VK_FORMAT_R32_SFLOAT);
    EXPECT(p.bufferFeatures == (kU | kS | kA | kV),
           "R32_SFLOAT bufferFeatures = uniform+storage+atomic texel+vertex");
    p = fmt(VK_FORMAT_R32_UINT);
    EXPECT(p.bufferFeatures == (kU | kS | kA | kV),
           "R32_UINT bufferFeatures = uniform+storage+atomic texel+vertex");
    p = fmt(VK_FORMAT_R32_SINT);
    EXPECT(p.bufferFeatures == (kU | kS | kA | kV),
           "R32_SINT bufferFeatures = uniform+storage+atomic texel+vertex");
    p = fmt(VK_FORMAT_R8G8B8A8_UNORM);
    EXPECT(p.bufferFeatures == (kU | kS | kV),
           "RGBA8_UNORM bufferFeatures = uniform+storage texel+vertex");
    p = fmt(VK_FORMAT_R16G16B16A16_SFLOAT);
    EXPECT(p.bufferFeatures == (kU | kS | kV),
           "RGBA16F bufferFeatures = uniform+storage texel+vertex");
    p = fmt(VK_FORMAT_R8G8B8A8_UINT);
    EXPECT(p.bufferFeatures == (kU | kS | kV),
           "RGBA8_UINT bufferFeatures = uniform+storage texel+vertex");
    p = fmt(VK_FORMAT_R8G8B8A8_SINT);
    EXPECT(p.bufferFeatures == (kU | kS | kV),
           "RGBA8_SINT bufferFeatures = uniform+storage texel+vertex");
    p = fmt(VK_FORMAT_R8_UINT);
    EXPECT(p.bufferFeatures == (kU | kV),
           "R8_UINT bufferFeatures = uniform texel+vertex");
    p = fmt(VK_FORMAT_R16G16_UINT);
    EXPECT(p.bufferFeatures == (kU | kV),
           "RG16_UINT bufferFeatures = uniform texel+vertex");
    for (VkFormat f : {VK_FORMAT_R16_UNORM, VK_FORMAT_R16_SNORM,
                       VK_FORMAT_R8_SRGB, VK_FORMAT_D32_SFLOAT}) {
        p = fmt(f);
        const VkFormatFeatureFlags want =
            (f == VK_FORMAT_R16_UNORM || f == VK_FORMAT_R16_SNORM) ? kV : 0;
        EXPECT(p.bufferFeatures == want,
               "vertex-only/non-texel format reports only its required "
               "buffer features");
    }
    p = fmt(VK_FORMAT_R32G32B32A32_SFLOAT);
    EXPECT(p.bufferFeatures == (kU | kS | kV),
           "RGBA32F bufferFeatures = uniform+storage texel+vertex");
    // FormatProperties2/3 mirror the same buffer feature bits.
    {
        VkFormatProperties2 p2{};
        p2.sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2;
        VkFormatProperties3 p3{};
        p3.sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3;
        p2.pNext = &p3;
        vkGetPhysicalDeviceFormatProperties2(ctx.phys, VK_FORMAT_R32_UINT,
                                             &p2);
        EXPECT(p2.formatProperties.bufferFeatures == (kU | kS | kA | kV) &&
                   p3.bufferFeatures == (kU | kS | kA | kV),
               "FormatProperties2/3 mirror texel buffer bufferFeatures");
    }

    // Buffer/view creation positives and range/offset/usage/format negatives.
    Buffer uni{}, sto{}, plain{}, big{};
    EXPECT(make_buffer(ctx, 256, VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT,
                       &uni),
           "uniform texel buffer created");
    EXPECT(make_buffer(ctx, 256, VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT,
                       &sto),
           "storage texel buffer created");
    EXPECT(make_buffer(ctx, 256, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &plain),
           "plain storage buffer created");
    EXPECT(make_buffer(ctx, (1u << 20) * 4u + 16u,
                       VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT, &big),
           "large storage texel buffer created");

    VkBufferView v = VK_NULL_HANDLE;
    EXPECT(create_view(ctx, uni.buffer, VK_FORMAT_R32_UINT, 0,
                       VK_WHOLE_SIZE, &v) == VK_SUCCESS,
           "uniform view WHOLE_SIZE accepted");
    destroy_view(ctx, &v);
    EXPECT(create_view(ctx, sto.buffer, VK_FORMAT_R32_SINT, 16, 64, &v) ==
               VK_SUCCESS,
           "storage view aligned subrange accepted");
    destroy_view(ctx, &v);
    for (VkFormat f : {VK_FORMAT_R8G8B8A8_UNORM,
                       VK_FORMAT_R16G16B16A16_SFLOAT,
                       VK_FORMAT_R32_SFLOAT}) {
        Buffer& b = f == VK_FORMAT_R8G8B8A8_UNORM ||
                            f == VK_FORMAT_R16G16B16A16_SFLOAT
                        ? sto
                        : sto;
        const VkDeviceSize bytes = f == VK_FORMAT_R16G16B16A16_SFLOAT ? 128
                                   : 64;
        EXPECT(create_view(ctx, b.buffer, f, 0, bytes, &v) == VK_SUCCESS,
               "storage texel view format accepted");
        destroy_view(ctx, &v);
    }

    auto expect_create = [&](VkBuffer buffer, VkFormat format,
                             VkDeviceSize offset, VkDeviceSize range,
                             VkResult want, const char* label) {
        VkBufferView out = VK_NULL_HANDLE;
        VkResult r = create_view(ctx, buffer, format, offset, range, &out);
        EXPECT(r == want, label);
        if (out) vkDestroyBufferView(ctx.device, out, nullptr);
    };
    expect_create(uni.buffer, VK_FORMAT_R32_UINT, 2, 64,
                  VK_ERROR_INITIALIZATION_FAILED,
                  "view offset misaligned to texel block rejected");
    expect_create(uni.buffer, VK_FORMAT_R32_UINT, 4, 62,
                  VK_ERROR_INITIALIZATION_FAILED,
                  "view range not multiple of texel block rejected");
    expect_create(uni.buffer, VK_FORMAT_R32_UINT, 0, 0,
                  VK_ERROR_INITIALIZATION_FAILED,
                  "zero-sized view range rejected");
    expect_create(uni.buffer, VK_FORMAT_R32_UINT, 240, 32,
                  VK_ERROR_INITIALIZATION_FAILED,
                  "view range past buffer end rejected");
    expect_create(uni.buffer, VK_FORMAT_R32_UINT, 260, 4,
                  VK_ERROR_INITIALIZATION_FAILED,
                  "view offset past buffer end rejected");
    expect_create(uni.buffer, VK_FORMAT_R16_UNORM, 0, 16,
                  VK_ERROR_FORMAT_NOT_SUPPORTED,
                  "unsupported texel view format rejected");
    expect_create(uni.buffer, VK_FORMAT_R8_SRGB, 0, 4,
                  VK_ERROR_FORMAT_NOT_SUPPORTED,
                  "format without uniform texel support rejected");
    expect_create(plain.buffer, VK_FORMAT_R32_UINT, 0, 16,
                  VK_ERROR_FORMAT_NOT_SUPPORTED,
                  "buffer without texel usage rejected for view");
    expect_create(big.buffer, VK_FORMAT_R32_UINT, 0, VK_WHOLE_SIZE,
                  VK_ERROR_FEATURE_NOT_PRESENT,
                  "view exceeding maxTexelBufferElements rejected");
    {
        VkBufferCreateInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bi.size = 64;
        bi.usage = VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT;
        bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VkBuffer b = VK_NULL_HANDLE;
        EXPECT(vkCreateBuffer(ctx.device, &bi, nullptr, &b) == VK_SUCCESS,
               "unbound storage texel buffer created");
        VkBufferViewCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO;
        ci.buffer = b;
        ci.format = VK_FORMAT_R32_UINT;
        ci.range = VK_WHOLE_SIZE;
        EXPECT(vkCreateBufferView(ctx.device, &ci, nullptr, &v) == VK_SUCCESS,
               "view of unbound buffer created");
        destroy_view(ctx, &v);
        ci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        EXPECT(vkCreateBufferView(ctx.device, &ci, nullptr, &v) ==
                   VK_ERROR_INITIALIZATION_FAILED,
               "view create bad sType rejected");
        ci.sType = VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO;
        ci.pNext = reinterpret_cast<const void*>(&bi);
        EXPECT(vkCreateBufferView(ctx.device, &ci, nullptr, &v) ==
                   VK_ERROR_FEATURE_NOT_PRESENT,
               "view create non-null pNext rejected");
        ci.pNext = nullptr;
        ci.flags = 1;
        EXPECT(vkCreateBufferView(ctx.device, &ci, nullptr, &v) ==
                   VK_ERROR_FEATURE_NOT_PRESENT,
               "view create nonzero flags rejected");
        ci.flags = 0;
        ci.buffer = VK_NULL_HANDLE;
        EXPECT(vkCreateBufferView(ctx.device, &ci, nullptr, &v) ==
                   VK_ERROR_INITIALIZATION_FAILED,
               "view create null buffer rejected");
        vkDestroyBuffer(ctx.device, b, nullptr);
    }

    // Descriptor layout/pool accept texel types; unsupported types stay loud.
    for (VkDescriptorType t : {VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
                               VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER}) {
        VkDescriptorSetLayoutBinding lb{};
        lb.binding = 0;
        lb.descriptorType = t;
        lb.descriptorCount = 2;
        lb.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        VkDescriptorSetLayoutCreateInfo li{};
        li.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        li.bindingCount = 1;
        li.pBindings = &lb;
        VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
        EXPECT(vkCreateDescriptorSetLayout(ctx.device, &li, nullptr, &dsl) ==
                   VK_SUCCESS,
               "texel descriptor layout array accepted");
        if (dsl) vkDestroyDescriptorSetLayout(ctx.device, dsl, nullptr);
        VkDescriptorPoolSize ps{t, 4};
        VkDescriptorPoolCreateInfo pi{};
        pi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        pi.maxSets = 1;
        pi.poolSizeCount = 1;
        pi.pPoolSizes = &ps;
        VkDescriptorPool dp = VK_NULL_HANDLE;
        EXPECT(vkCreateDescriptorPool(ctx.device, &pi, nullptr, &dp) ==
                   VK_SUCCESS,
               "texel descriptor pool type accepted");
        if (dp) vkDestroyDescriptorPool(ctx.device, dp, nullptr);
    }

    destroy_buffer(ctx, &uni);
    destroy_buffer(ctx, &sto);
    destroy_buffer(ctx, &plain);
    destroy_buffer(ctx, &big);
    return true;
}

// ---------------------------------------------------------------------------
// Uniform texel buffers: R32 float/uint/sint fetch + descriptor copies + null
// ---------------------------------------------------------------------------
bool test_uniform_texel(Ctx& ctx, bool record_dump = true) {
    const uint32_t kWordsPerLane = 24;
    const size_t kOutWords = 32 * kWordsPerLane;
    const size_t kOutBytes = kOutWords * 4;
    const uint32_t kBufTexels = 64;
    const size_t kBufBytes = kBufTexels * 4;
    const uint32_t kViewOffsetTexels = 2;
    const uint32_t kViewTexels = 24;

    Buffer bufF{}, bufU{}, bufI{}, out{};
    bool ok = true;
    ok = ok && make_buffer(ctx, kBufBytes,
                           VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT, &bufF);
    ok = ok && make_buffer(ctx, kBufBytes,
                           VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT, &bufU);
    ok = ok && make_buffer(ctx, kBufBytes,
                           VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT, &bufI);
    ok = ok && make_buffer(ctx, kOutBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                           &out);
    std::vector<uint32_t> fWords(kBufTexels), uWords(kBufTexels),
        iWords(kBufTexels);
    for (uint32_t j = 0; j < kBufTexels; ++j) {
        fWords[j] = 0x3f000000u + j * 0x00123456u;
        uWords[j] = 0x10203040u + j * 0x01030507u;
        iWords[j] = 0x80000000u + j * 0x00112233u;
    }
    std::memcpy(bufF.mapped, fWords.data(), kBufBytes);
    std::memcpy(bufU.mapped, uWords.data(), kBufBytes);
    std::memcpy(bufI.mapped, iWords.data(), kBufBytes);

    VkBufferView viewFBad = VK_NULL_HANDLE, viewF = VK_NULL_HANDLE;
    VkBufferView viewU = VK_NULL_HANDLE, viewI = VK_NULL_HANDLE;
    ok = ok && make_view(ctx, bufF, VK_FORMAT_R32_SFLOAT, 0,
                         kViewTexels * 4, &viewFBad);
    ok = ok && make_view(ctx, bufF, VK_FORMAT_R32_SFLOAT,
                         kViewOffsetTexels * 4, kViewTexels * 4, &viewF);
    ok = ok && make_view(ctx, bufU, VK_FORMAT_R32_UINT,
                         kViewOffsetTexels * 4, kViewTexels * 4, &viewU);
    ok = ok && make_view(ctx, bufI, VK_FORMAT_R32_SINT,
                         kViewOffsetTexels * 4, kViewTexels * 4, &viewI);

    Pipeline p{};
    ok = ok && create_pipeline(
                   ctx, &p,
                   {{0, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 2, 0},
                    {1, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 1, 0},
                    {2, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 1, 0},
                    {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, 0}},
                   std::string(AURORA_SPV_DIR) + "/texel_buffer_uniform.spv",
                   2);
    ok = ok && allocate_set(ctx, p, &p.set);
    ok = ok && allocate_set(ctx, p, &p.set2);
    if (ok) {
        // Set A: binding 0 is an array of two views (bad + good).
        write_texel(ctx, p.set, 0, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
                    0, {viewFBad, viewF});
        write_texel(ctx, p.set, 1, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
                    0, {viewU});
        write_texel(ctx, p.set, 2, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
                    0, {viewI});
        write_storage_buffer(ctx, p.set, 3, out.buffer, kOutBytes);
        // Same-set descriptor array copy element 1 -> element 0 selects the
        // good view; cross-set copies populate set B for the dispatch.
        copy_descriptor(ctx, p.set, 0, 1, p.set, 0, 0, 1);
        copy_descriptor(ctx, p.set, 0, 0, p.set2, 0, 0, 1);
        copy_descriptor(ctx, p.set, 1, 0, p.set2, 1, 0, 1);
        copy_descriptor(ctx, p.set, 2, 0, p.set2, 2, 0, 1);
        copy_descriptor(ctx, p.set, 3, 0, p.set2, 3, 0, 1);
        // Invalid copy range crossing into the differently typed storage
        // buffer binding must be rejected without disturbing the data.
        copy_descriptor(ctx, p.set, 2, 0, p.set2, 2, 1, 1);
    }
    bool dispatched = ok && dispatch_only(ctx, p, p.set2);
    EXPECT(dispatched, "uniform texel buffer dispatch succeeded");
    if (dispatched) {
        const uint32_t* got = static_cast<const uint32_t*>(out.mapped);
        std::vector<uint32_t> exp(kOutWords, 0);
        for (uint32_t i = 0; i < 32; ++i) {
            const uint32_t base = i * kWordsPerLane;
            const bool in = i < kViewTexels;
            const uint32_t fword =
                in ? fWords[kViewOffsetTexels + i] : 0u;
            const uint32_t uword =
                in ? uWords[kViewOffsetTexels + i] : 0u;
            const uint32_t iword =
                in ? iWords[kViewOffsetTexels + i] : 0u;
            exp[base + 0] = fword;
            exp[base + 1] = 0;
            exp[base + 2] = 0;
            exp[base + 3] = 0x3F800000u;
            exp[base + 4] = uword;
            exp[base + 5] = 0;
            exp[base + 6] = 0;
            exp[base + 7] = 1u;
            exp[base + 8] = iword;
            exp[base + 9] = 0;
            exp[base + 10] = 0;
            exp[base + 11] = 1u;
            const uint32_t b = base + 12u;
            exp[b + 0] = 0;
            exp[b + 1] = 0;
            exp[b + 2] = 0;
            exp[b + 3] = 0x3F800000u;
            exp[b + 4] = 0;
            exp[b + 5] = 0;
            exp[b + 6] = 0;
            exp[b + 7] = 1u;
            exp[b + 8] = 0;
            exp[b + 9] = 0;
            exp[b + 10] = 0;
            exp[b + 11] = 1u;
        }
        int bad = 0;
        for (size_t i = 0; i < kOutWords; ++i)
            if (got[i] != exp[i]) ++bad;
        EXPECT(bad == 0,
               ("uniform texel fetch model mismatches: " +
                std::to_string(bad))
                   .c_str());
        if (bad == 0)
            std::printf("  uniform texel buffers: R32 float/uint/sint fetch + "
                        "bounds + copy/update x 32 lanes exact\n");
        if (record_dump) append_dump(out.mapped, kOutBytes);
    }

    // Null descriptors (nullDescriptor enabled): every fetch expands to
    // (0,0,0,1) for all three R32 classes.
    if (ok) {
        std::memset(out.mapped, 0xAA, kOutBytes);
        const std::vector<VkBufferView> nulls(2, VK_NULL_HANDLE);
        write_texel(ctx, p.set2, 0,
                    VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 0, nulls);
        write_texel(ctx, p.set2, 1,
                    VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 0,
                    {VK_NULL_HANDLE});
        write_texel(ctx, p.set2, 2,
                    VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 0,
                    {VK_NULL_HANDLE});
        bool nd = dispatch_only(ctx, p, p.set2);
        EXPECT(nd, "null uniform texel buffer dispatch succeeded");
        if (nd) {
            const uint32_t* got = static_cast<const uint32_t*>(out.mapped);
            int bad = 0;
            for (uint32_t i = 0; i < 32; ++i) {
                for (uint32_t g = 0; g < 6; ++g) {
                    const uint32_t b = i * kWordsPerLane + g * 4;
                    const uint32_t expect_w =
                        (g == 0 || g == 3) ? 0x3F800000u : 1u;
                    if (got[b] != 0 || got[b + 1] != 0 || got[b + 2] != 0 ||
                        got[b + 3] != expect_w) {
                        if (bad == 0)
                            std::fprintf(stderr,
                                         "  null uniform mismatch lane %u "
                                         "group %u: %08x %08x %08x %08x\n",
                                         i, g, got[b], got[b + 1],
                                         got[b + 2], got[b + 3]);
                        ++bad;
                    }
                }
            }
            EXPECT(bad == 0, "null uniform texel fetch returns zero R32 words");
            if (bad == 0)
                std::printf("  uniform texel buffers: nullDescriptor fetch "
                            "zero expansion x 32 lanes exact\n");
            if (record_dump) append_dump(out.mapped, kOutBytes);
        }
    }

    destroy_pipeline(ctx, &p);
    destroy_view(ctx, &viewFBad);
    destroy_view(ctx, &viewF);
    destroy_view(ctx, &viewU);
    destroy_view(ctx, &viewI);
    destroy_buffer(ctx, &bufF);
    destroy_buffer(ctx, &bufU);
    destroy_buffer(ctx, &bufI);
    destroy_buffer(ctx, &out);
    return true;
}

// ---------------------------------------------------------------------------
// Storage R32_UINT / R32_SINT texel buffers: load/store/atomics + copies
// ---------------------------------------------------------------------------
struct StorageOutLayout {
    static constexpr uint32_t kLoad = 0;
    static constexpr uint32_t kOld = 128;
    static constexpr uint32_t kFinal = 416;
    static constexpr uint32_t kOobLoad = 448;
    static constexpr uint32_t kOobAtom = 576;
    static constexpr uint32_t kSize = 608;
    static constexpr uint32_t kWords = 640;
};

bool test_storage_r32_texel(Ctx& ctx, bool is_signed, bool use_copy) {
    const char* name = is_signed ? "R32_SINT" : "R32_UINT";
    const VkFormat fmt = is_signed ? VK_FORMAT_R32_SINT : VK_FORMAT_R32_UINT;
    const std::string shader =
        std::string(AURORA_SPV_DIR) +
        (is_signed ? "/texel_buffer_storage_s32.spv"
                   : "/texel_buffer_storage_u32.spv");
    const uint32_t kBufTexels = 64;
    const size_t kBufBytes = kBufTexels * 4;
    const uint32_t kViewOffsetTexels = 4;
    const uint32_t kViewTexels = 16;
    const size_t kOutBytes = StorageOutLayout::kWords * 4;

    Buffer src{}, dst{}, atom{}, out{};
    bool ok = true;
    for (Buffer* b : {&src, &dst, &atom})
        ok = ok && make_buffer(ctx, kBufBytes,
                               VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT, b);
    ok = ok && make_buffer(ctx, kOutBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                           &out);
    std::vector<uint32_t> srcWords(kBufTexels), dstWords(kBufTexels),
        atomWords(kBufTexels);
    for (uint32_t j = 0; j < kBufTexels; ++j) {
        srcWords[j] = is_signed
                          ? (0x90000000u + j * 0x01030507u)
                          : (0x10203040u + j * 0x01030507u);
        dstWords[j] = 0x5a5a5a5au;
        atomWords[j] = is_signed ? (0x80000000u + j * 0x00010203u)
                                 : (0x10000000u + j * 0x01010101u);
    }
    std::memcpy(src.mapped, srcWords.data(), kBufBytes);
    std::memcpy(dst.mapped, dstWords.data(), kBufBytes);
    std::memcpy(atom.mapped, atomWords.data(), kBufBytes);

    VkBufferView vsrc = VK_NULL_HANDLE, vdst = VK_NULL_HANDLE,
                vatom = VK_NULL_HANDLE;
    ok = ok && make_view(ctx, src, fmt, kViewOffsetTexels * 4,
                         kViewTexels * 4, &vsrc);
    ok = ok && make_view(ctx, dst, fmt, kViewOffsetTexels * 4,
                         kViewTexels * 4, &vdst);
    ok = ok && make_view(ctx, atom, fmt, kViewOffsetTexels * 4,
                         kViewTexels * 4, &vatom);

    Pipeline p{};
    ok = ok && create_pipeline(
                   ctx, &p,
                   {{0, VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, 1, 0},
                    {1, VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, 1, 0},
                    {2, VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, 1, 0},
                    {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, 0}},
                   shader, 2);
    if (ok && use_copy) {
        ok = ok && allocate_set(ctx, p, &p.set);
        ok = ok && allocate_set(ctx, p, &p.set2);
        if (ok) {
            write_texel(ctx, p.set, 0,
                        VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, 0, {vsrc});
            write_texel(ctx, p.set, 1,
                        VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, 0, {vdst});
            write_texel(ctx, p.set, 2,
                        VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, 0, {vatom});
            write_storage_buffer(ctx, p.set, 3, out.buffer, kOutBytes);
            copy_descriptor(ctx, p.set, 0, 0, p.set2, 0, 0, 1);
            copy_descriptor(ctx, p.set, 1, 0, p.set2, 1, 0, 1);
            copy_descriptor(ctx, p.set, 2, 0, p.set2, 2, 0, 1);
            copy_descriptor(ctx, p.set, 3, 0, p.set2, 3, 0, 1);
        }
    } else if (ok) {
        ok = ok && allocate_set(ctx, p, &p.set);
        if (ok) {
            write_texel(ctx, p.set, 0,
                        VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, 0, {vsrc});
            write_texel(ctx, p.set, 1,
                        VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, 0, {vdst});
            write_texel(ctx, p.set, 2,
                        VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, 0, {vatom});
            write_storage_buffer(ctx, p.set, 3, out.buffer, kOutBytes);
        }
    }
    VkDescriptorSet use_set = use_copy ? p.set2 : p.set;
    bool dispatched = ok && dispatch_only(ctx, p, use_set);
    EXPECT(dispatched, (std::string(name) + " storage texel dispatch").c_str());
    if (dispatched) {
        const uint32_t* got = static_cast<const uint32_t*>(out.mapped);
        const uint32_t* got_dst = static_cast<const uint32_t*>(dst.mapped);
        const uint32_t* got_atom = static_cast<const uint32_t*>(atom.mapped);
        std::vector<uint32_t> exp_out(StorageOutLayout::kWords, 0);
        std::vector<uint32_t> exp_dst = dstWords;
        std::vector<uint32_t> exp_atom = atomWords;
        for (uint32_t i = 0; i < 32; ++i) {
            const uint32_t load_base = StorageOutLayout::kLoad + i * 4;
            const uint32_t old_base = StorageOutLayout::kOld + i * 9;
            const uint32_t oob_base = StorageOutLayout::kOobLoad + i * 4;
            exp_out[StorageOutLayout::kSize + i] = kViewTexels;
            exp_out[StorageOutLayout::kOobAtom + i] = 0;
            if (i >= kViewTexels) {
                exp_out[load_base + 0] = 0;
                exp_out[load_base + 1] = 0;
                exp_out[load_base + 2] = 0;
                exp_out[load_base + 3] = 1;
                exp_out[oob_base + 0] = 0;
                exp_out[oob_base + 1] = 0;
                exp_out[oob_base + 2] = 0;
                exp_out[oob_base + 3] = 1;
                exp_out[StorageOutLayout::kFinal + i] = 0;
                for (uint32_t k = 0; k < 9; ++k) exp_out[old_base + k] = 0;
                continue;
            }
            const uint32_t g = kViewOffsetTexels + i;
            const uint32_t v = srcWords[g];
            exp_out[load_base + 0] = v;
            exp_out[load_base + 1] = 0;
            exp_out[load_base + 2] = 0;
            exp_out[load_base + 3] = 1;
            exp_out[oob_base + 0] = 0;
            exp_out[oob_base + 1] = 0;
            exp_out[oob_base + 2] = 0;
            exp_out[oob_base + 3] = 1;
            exp_dst[g] = (v ^ 0x11223344u) & 0xFFFFFFFFu;
            uint32_t b = exp_atom[g];
            uint32_t* oldv = &exp_out[old_base];
            oldv[0] = b;
            b = (b + 0x01020304u) & 0xFFFFFFFFu;
            oldv[1] = b;
            b = is_signed ? smin_bits(b, 0x7FFFFFF0u)
                          : std::min(b, 0x7FFFFFF0u);
            oldv[2] = b;
            b = is_signed ? smax_bits(b, 0x80000000u)
                          : std::max(b, 0x80000010u);
            oldv[3] = b;
            b &= is_signed ? 0x70F0F0F0u : 0xF0F0F0F0u;
            oldv[4] = b;
            b |= 0x0F0F0005u;
            oldv[5] = b;
            b ^= is_signed ? 0x05A5000Fu : 0xA5A5000Fu;
            oldv[6] = b;  // old value returned by Exchange
            const uint32_t exval =
                (is_signed ? 0x5EADBEEFu : 0xDEADBEEFu) ^ i;
            b = exval;  // Exchange stores exval
            oldv[7] = b;  // CAS1 returns the value before the swap (= exval)
            if (b == exval) b = (0x12345678u + i) & 0xFFFFFFFFu;
            oldv[8] = b;  // CAS2 returns the post-CAS1 value and fails
            if (b == exval)
                b = is_signed ? 0x7FFFFFFFu : 0xFFFFFFFFu;  // unreachable here
            exp_atom[g] = b;
            exp_out[StorageOutLayout::kFinal + i] = b;
        }
        int bad = 0;
        for (size_t i = 0; i < kBufTexels; ++i) {
            if (got_dst[i] != exp_dst[i]) ++bad;
            if (got_atom[i] != exp_atom[i]) ++bad;
        }
        for (size_t i = 0; i < StorageOutLayout::kWords; ++i)
            if (got[i] != exp_out[i]) ++bad;
        EXPECT(bad == 0,
               (std::string(name) + " storage texel model mismatches: " +
                std::to_string(bad))
                   .c_str());
        if (bad == 0)
            std::printf("  storage texel buffers: %s load/store + atomics + "
                        "bounds x 32 lanes exact\n",
                        name);
        append_dump(out.mapped, kOutBytes);
        append_dump(dst.mapped, kBufBytes);
        append_dump(atom.mapped, kBufBytes);
    }

    // Null storage texel descriptors: reads expand zero, writes/atomics are
    // discarded, imageSize is zero, and backing buffers stay untouched.
    if (ok && !use_copy) {
        std::memset(out.mapped, 0xAA, kOutBytes);
        std::memset(dst.mapped, 0x5A, kBufBytes);
        std::memset(atom.mapped, 0xA5, kBufBytes);
        write_texel(ctx, p.set, 0,
                    VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, 0,
                    {VK_NULL_HANDLE});
        write_texel(ctx, p.set, 1,
                    VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, 0,
                    {VK_NULL_HANDLE});
        write_texel(ctx, p.set, 2,
                    VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, 0,
                    {VK_NULL_HANDLE});
        bool nd = dispatch_only(ctx, p, p.set);
        EXPECT(nd, (std::string(name) + " null storage texel dispatch")
                       .c_str());
        if (nd) {
            const uint32_t* got = static_cast<const uint32_t*>(out.mapped);
            std::vector<uint32_t> exp(StorageOutLayout::kWords, 0);
            for (uint32_t i = 0; i < 32; ++i) {
                const uint32_t lb = StorageOutLayout::kLoad + i * 4;
                const uint32_t ob = StorageOutLayout::kOobLoad + i * 4;
                exp[lb + 3] = 1;
                exp[ob + 3] = 1;
            }
            int bad = 0;
            for (size_t i = 0; i < StorageOutLayout::kWords; ++i)
                if (got[i] != exp[i]) ++bad;
            bool untouched = true;
            const uint8_t* d = static_cast<const uint8_t*>(dst.mapped);
            const uint8_t* a = static_cast<const uint8_t*>(atom.mapped);
            for (size_t i = 0; i < kBufBytes; ++i)
                untouched = untouched && d[i] == 0x5A && a[i] == 0xA5;
            EXPECT(bad == 0 && untouched,
                   "null storage texel read/write/atomic behavior exact");
            if (bad == 0 && untouched)
                std::printf("  storage texel buffers: %s nullDescriptor "
                            "read/write/atomic guards exact\n",
                            name);
            append_dump(out.mapped, kOutBytes);
            append_dump(dst.mapped, kBufBytes);
            append_dump(atom.mapped, kBufBytes);
        }
    }

    destroy_pipeline(ctx, &p);
    destroy_view(ctx, &vsrc);
    destroy_view(ctx, &vdst);
    destroy_view(ctx, &vatom);
    destroy_buffer(ctx, &src);
    destroy_buffer(ctx, &dst);
    destroy_buffer(ctx, &atom);
    destroy_buffer(ctx, &out);
    return true;
}

// ---------------------------------------------------------------------------
// Storage texel buffer format breadth: RGBA8_UNORM / RGBA16F / R32_SFLOAT
// ---------------------------------------------------------------------------
bool test_storage_formats_texel(Ctx& ctx) {
    const uint32_t kWordsPerLane = 8;
    const size_t kOutWords = 32 * kWordsPerLane;
    const size_t kOutBytes = kOutWords * 4;
    const uint32_t kBufTexels = 64;
    const uint32_t kViewOffset = 2;
    const uint32_t kViewTexels = 24;
    struct FmtCase {
        VkFormat vkfmt;
        const char* spv;
        int kind;  // 0 RGBA8_UNORM, 1 RGBA16F, 2 R32_SFLOAT
        uint32_t bytes;
        const char* label;
    };
    const FmtCase cases[3] = {
        {VK_FORMAT_R8G8B8A8_UNORM,
         "/texel_buffer_storage_rgba8.spv", 0, 4, "RGBA8_UNORM"},
        {VK_FORMAT_R16G16B16A16_SFLOAT,
         "/texel_buffer_storage_rgba16f.spv", 1, 8, "RGBA16F"},
        {VK_FORMAT_R32_SFLOAT,
         "/texel_buffer_storage_r32f.spv", 2, 4, "R32_SFLOAT"},
    };
    static const uint16_t kHalfVals[16] = {
        0x3c00, 0xbc00, 0x4000, 0xc000, 0x3800, 0xb800, 0x0001, 0x03ff,
        0x0400, 0x7bff, 0xfbff, 0x3555, 0x3e00, 0x0200, 0x8000, 0x5555};
    const float inv255 = bits_f32(0x3B808081u);
    int format_bad = 0;
    for (const FmtCase& fc : cases) {
        const size_t kBufBytes = kBufTexels * fc.bytes;
        Buffer src{}, dst{}, out{};
        bool ok = true;
        ok = ok && make_buffer(ctx, kBufBytes,
                               VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT,
                               &src);
        ok = ok && make_buffer(ctx, kBufBytes,
                               VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT,
                               &dst);
        ok = ok && make_buffer(ctx, kOutBytes,
                               VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &out);
        std::vector<uint8_t> srcBytes(kBufBytes, 0);
        std::vector<uint8_t> dstInit(kBufBytes, 0xA5);
        std::vector<uint32_t> srcWords(kBufTexels);
        for (uint32_t j = 0; j < kBufTexels; ++j) {
            if (fc.kind == 0) {
                for (uint32_t c = 0; c < 4; ++c)
                    srcBytes[j * 4 + c] = static_cast<uint8_t>(
                        (j * 37 + c * 59 + 11) & 0xFF);
            } else if (fc.kind == 1) {
                for (uint32_t c = 0; c < 4; ++c) {
                    const uint16_t h = kHalfVals[(j * 7 + c * 3) & 15];
                    std::memcpy(&srcBytes[(j * 4 + c) * 2], &h, 2);
                }
            } else {
                srcWords[j] = 0x3f000000u + j * 0x0013579bu;
            }
        }
        if (fc.kind == 2) {
            std::memcpy(src.mapped, srcWords.data(), kBufBytes);
        } else {
            std::memcpy(src.mapped, srcBytes.data(), kBufBytes);
        }
        std::memcpy(dst.mapped, dstInit.data(), kBufBytes);

        VkBufferView vsrc = VK_NULL_HANDLE, vdst = VK_NULL_HANDLE;
        ok = ok && make_view(ctx, src, fc.vkfmt,
                             kViewOffset * fc.bytes,
                             kViewTexels * fc.bytes, &vsrc);
        ok = ok && make_view(ctx, dst, fc.vkfmt,
                             kViewOffset * fc.bytes,
                             kViewTexels * fc.bytes, &vdst);
        Pipeline p{};
        ok = ok && create_pipeline(
                       ctx, &p,
                       {{0, VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, 1, 0},
                        {1, VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, 1, 0},
                        {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, 0}},
                       std::string(AURORA_SPV_DIR) + fc.spv, 2);
        ok = ok && allocate_set(ctx, p, &p.set);
        if (ok) {
            write_texel(ctx, p.set, 0,
                        VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, 0, {vsrc});
            write_texel(ctx, p.set, 1,
                        VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, 0, {vdst});
            write_storage_buffer(ctx, p.set, 2, out.buffer, kOutBytes);
        }
        const bool dispatched = ok && dispatch_only(ctx, p, p.set);
        EXPECT(dispatched,
               (std::string(fc.label) + " storage texel dispatch").c_str());
        if (dispatched) {
            const uint32_t* got = static_cast<const uint32_t*>(out.mapped);
            std::vector<uint32_t> exp(kOutWords, 0);
            std::vector<uint8_t> expDst = dstInit;
            const uint32_t oob_w =
                fc.kind == 2 ? 0x3F800000u : 0u;
            for (uint32_t i = 0; i < 32; ++i) {
                const uint32_t base = i * kWordsPerLane;
                const bool in = i < kViewTexels;
                // Far out-of-range fetch at index 1000+i.
                exp[base + 4] = 0;
                exp[base + 5] = 0;
                exp[base + 6] = 0;
                exp[base + 7] = oob_w;
                if (!in) {
                    // In-range fetch past the view width is also OOB.
                    exp[base + 0] = 0;
                    exp[base + 1] = 0;
                    exp[base + 2] = 0;
                    exp[base + 3] = oob_w;
                    continue;
                }
                const uint32_t g = kViewOffset + i;
                if (fc.kind == 0) {
                    const uint8_t* p8 = &srcBytes[g * 4];
                    for (uint32_t c = 0; c < 4; ++c) {
                        const float f = static_cast<float>(p8[c]) * inv255;
                        exp[base + c] = f32_bits(f);
                        expDst[g * 4 + c] = p8[c];
                    }
                } else if (fc.kind == 1) {
                    const uint16_t* p16 = reinterpret_cast<const uint16_t*>(
                        &srcBytes[g * 8]);
                    uint16_t* d16 =
                        reinterpret_cast<uint16_t*>(&expDst[g * 8]);
                    for (uint32_t c = 0; c < 4; ++c) {
                        const uint32_t fb = ref_f16_to_f32_bits(p16[c]);
                        exp[base + c] = fb;
                        d16[c] = ref_f32_to_f16_bits(fb);
                    }
                } else {
                    exp[base + 0] = srcWords[g];
                    exp[base + 1] = 0;
                    exp[base + 2] = 0;
                    exp[base + 3] = 0x3F800000u;
                    std::memcpy(&expDst[g * 4], &srcWords[g], 4);
                }
            }
            int bad = 0;
            for (size_t i = 0; i < kOutWords; ++i)
                if (got[i] != exp[i]) ++bad;
            const uint8_t* gotDst =
                static_cast<const uint8_t*>(dst.mapped);
            for (size_t i = 0; i < kBufBytes; ++i)
                if (gotDst[i] != expDst[i]) ++bad;
            EXPECT(bad == 0,
                   (std::string(fc.label) +
                    " storage texel model mismatches: " +
                    std::to_string(bad))
                       .c_str());
            format_bad += bad;
            append_dump(out.mapped, kOutBytes);
            append_dump(dst.mapped, kBufBytes);
        }
        destroy_pipeline(ctx, &p);
        destroy_view(ctx, &vsrc);
        destroy_view(ctx, &vdst);
        destroy_buffer(ctx, &src);
        destroy_buffer(ctx, &dst);
        destroy_buffer(ctx, &out);
    }
    if (format_bad == 0)
        std::printf("  storage texel buffers: RGBA8_UNORM/RGBA16F/R32_SFLOAT "
                    "load/store + conversions + bounds exact\n");
    return true;
}

// ---------------------------------------------------------------------------
// Loud negatives: layout mismatch, null descriptor, format mismatch, usage
// ---------------------------------------------------------------------------
void test_pipeline_layout_mismatch(Ctx& ctx) {
    Pipeline bad{};
    const bool made = create_pipeline(
        ctx, &bad,
        {{0, VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, 1, 0},
         {1, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 1, 0},
         {2, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 1, 0},
         {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, 0}},
        std::string(AURORA_SPV_DIR) + "/texel_buffer_uniform.spv", 2, false);
    EXPECT(!made, "uniform texel shader rejects storage texel layout binding");
    destroy_pipeline(ctx, &bad);
    if (!made)
        std::printf("  negative: uniform/storage texel descriptor layout "
                    "mismatch rejected loudly\n");

    Pipeline bad2{};
    const bool made2 = create_pipeline(
        ctx, &bad2,
        {{0, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 1, 0},
         {1, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 1, 0},
         {2, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 1, 0},
         {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, 0}},
        std::string(AURORA_SPV_DIR) + "/texel_buffer_storage_u32.spv", 2,
        false);
    EXPECT(!made2,
           "storage texel shader rejects uniform texel layout binding");
    destroy_pipeline(ctx, &bad2);
}

bool setup_uniform_pipeline_objects(Ctx& ctx, Pipeline* p, Buffer* bufF,
                                    Buffer* bufU, Buffer* bufI, Buffer* out,
                                    VkBufferView* viewF, VkBufferView* viewU,
                                    VkBufferView* viewI) {
    const uint32_t kBufBytes = 64 * 4;
    const size_t kOutBytes = 768 * 4;
    bool ok = true;
    ok = ok && make_buffer(ctx, kBufBytes,
                           VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT, bufF);
    ok = ok && make_buffer(ctx, kBufBytes,
                           VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT, bufU);
    ok = ok && make_buffer(ctx, kBufBytes,
                           VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT, bufI);
    ok = ok && make_buffer(ctx, kOutBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                           out);
    ok = ok && make_view(ctx, *bufF, VK_FORMAT_R32_SFLOAT, 0, 24 * 4, viewF);
    ok = ok && make_view(ctx, *bufU, VK_FORMAT_R32_UINT, 0, 24 * 4, viewU);
    ok = ok && make_view(ctx, *bufI, VK_FORMAT_R32_SINT, 0, 24 * 4, viewI);
    ok = ok && create_pipeline(
                   ctx, p,
                   {{0, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 2, 0},
                    {1, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 1, 0},
                    {2, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 1, 0},
                    {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, 0}},
                   std::string(AURORA_SPV_DIR) + "/texel_buffer_uniform.spv");
    ok = ok && allocate_set(ctx, *p, &p->set);
    return ok;
}

void destroy_uniform_pipeline_objects(Ctx& ctx, Pipeline* p, Buffer* bufF,
                                      Buffer* bufU, Buffer* bufI, Buffer* out,
                                      VkBufferView* viewF,
                                      VkBufferView* viewU,
                                      VkBufferView* viewI) {
    destroy_pipeline(ctx, p);
    destroy_view(ctx, viewF);
    destroy_view(ctx, viewU);
    destroy_view(ctx, viewI);
    destroy_buffer(ctx, bufF);
    destroy_buffer(ctx, bufU);
    destroy_buffer(ctx, bufI);
    destroy_buffer(ctx, out);
}

void test_null_rejected_without_feature() {
    Ctx ctx;
    if (!ctx.init(false)) {
        std::fprintf(stderr, "FAIL: null-negative context setup\n");
        ++g_failures;
        return;
    }
    Pipeline p{};
    Buffer bufF{}, bufU{}, bufI{}, out{};
    VkBufferView vf = VK_NULL_HANDLE, vu = VK_NULL_HANDLE, vi = VK_NULL_HANDLE;
    bool ok = setup_uniform_pipeline_objects(ctx, &p, &bufF, &bufU, &bufI,
                                             &out, &vf, &vu, &vi);
    if (ok) {
        write_texel(ctx, p.set, 0, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 0,
                    {VK_NULL_HANDLE});
        write_texel(ctx, p.set, 1, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 0,
                    {vu});
        write_texel(ctx, p.set, 2, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 0,
                    {vi});
        write_storage_buffer(ctx, p.set, 3, out.buffer, 768 * 4);
        VkResult submit = VK_SUCCESS;
        dispatch_only(ctx, p, p.set, &submit);
        EXPECT(submit != VK_SUCCESS,
               "null uniform texel descriptor without nullDescriptor rejected "
               "at submit");
        if (submit != VK_SUCCESS)
            std::printf("  negative: null texel buffer descriptor without "
                        "nullDescriptor rejected loudly\n");
    }
    destroy_uniform_pipeline_objects(ctx, &p, &bufF, &bufU, &bufI, &out, &vf,
                                     &vu, &vi);
    ctx.destroy();
    EXPECT(aurora_icd_live_objects() == 0,
           "null-negative context leaves no live objects");
}

void test_uniform_format_mismatch() {
    Ctx ctx;
    if (!ctx.init(false)) {
        std::fprintf(stderr, "FAIL: mismatch context setup\n");
        ++g_failures;
        return;
    }
    Pipeline p{};
    Buffer bufF{}, bufU{}, bufI{}, out{};
    VkBufferView vf = VK_NULL_HANDLE, vu = VK_NULL_HANDLE, vi = VK_NULL_HANDLE;
    bool ok = setup_uniform_pipeline_objects(ctx, &p, &bufF, &bufU, &bufI,
                                             &out, &vf, &vu, &vi);
    if (ok) {
        // Bind a R32_UINT view to the float samplerBuffer binding.
        write_texel(ctx, p.set, 0, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 0,
                    {vu});
        write_texel(ctx, p.set, 1, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 0,
                    {vu});
        write_texel(ctx, p.set, 2, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 0,
                    {vi});
        write_storage_buffer(ctx, p.set, 3, out.buffer, 768 * 4);
        VkResult submit = VK_SUCCESS;
        dispatch_only(ctx, p, p.set, &submit);
        EXPECT(submit != VK_SUCCESS,
               "uniform texel descriptor format mismatch rejected at submit");
        if (submit != VK_SUCCESS)
            std::printf("  negative: uniform texel buffer descriptor format "
                        "mismatch rejected loudly\n");
    }
    destroy_uniform_pipeline_objects(ctx, &p, &bufF, &bufU, &bufI, &out, &vf,
                                     &vu, &vi);
    ctx.destroy();
    EXPECT(aurora_icd_live_objects() == 0,
           "uniform mismatch context leaves no live objects");
}

void test_storage_usage_and_format_mismatch() {
    Ctx ctx;
    if (!ctx.init(false)) {
        std::fprintf(stderr, "FAIL: storage mismatch context setup\n");
        ++g_failures;
        return;
    }
    const uint32_t kBufBytes = 64 * 4;
    const size_t kOutBytes = 640 * 4;
    Buffer src{}, dst{}, atom{}, out{}, uni_only{};
    VkBufferView vsrc = VK_NULL_HANDLE, vdst = VK_NULL_HANDLE,
                vatom = VK_NULL_HANDLE, vuni = VK_NULL_HANDLE;
    bool ok = true;
    for (Buffer* b : {&src, &dst, &atom})
        ok = ok && make_buffer(ctx, kBufBytes,
                               VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT, b);
    ok = ok && make_buffer(ctx, kBufBytes,
                           VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT,
                           &uni_only);
    ok = ok && make_buffer(ctx, kOutBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                           &out);
    ok = ok && make_view(ctx, src, VK_FORMAT_R32_UINT, 0, 16 * 4, &vsrc);
    ok = ok && make_view(ctx, dst, VK_FORMAT_R32_UINT, 0, 16 * 4, &vdst);
    ok = ok && make_view(ctx, atom, VK_FORMAT_R32_UINT, 0, 16 * 4, &vatom);
    ok = ok && make_view(ctx, uni_only, VK_FORMAT_R32_UINT, 0, 16 * 4, &vuni);
    Pipeline p{};
    ok = ok && create_pipeline(
                   ctx, &p,
                   {{0, VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, 1, 0},
                    {1, VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, 1, 0},
                    {2, VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, 1, 0},
                    {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, 0}},
                   std::string(AURORA_SPV_DIR) +
                       "/texel_buffer_storage_u32.spv");
    ok = ok && allocate_set(ctx, p, &p.set);
    if (ok) {
        // View from a uniform-usage-only buffer must be rejected for STORAGE.
        write_texel(ctx, p.set, 0,
                    VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, 0, {vuni});
        write_texel(ctx, p.set, 1,
                    VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, 0, {vdst});
        write_texel(ctx, p.set, 2,
                    VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, 0, {vatom});
        write_storage_buffer(ctx, p.set, 3, out.buffer, kOutBytes);
        VkResult submit = VK_SUCCESS;
        dispatch_only(ctx, p, p.set, &submit);
        EXPECT(submit != VK_SUCCESS,
               "storage texel descriptor with uniform-only buffer rejected");
        if (submit != VK_SUCCESS)
            std::printf("  negative: storage texel buffer usage validation "
                        "rejected loudly\n");
    }
    destroy_pipeline(ctx, &p);
    destroy_view(ctx, &vsrc);
    destroy_view(ctx, &vdst);
    destroy_view(ctx, &vatom);
    destroy_view(ctx, &vuni);
    destroy_buffer(ctx, &src);
    destroy_buffer(ctx, &dst);
    destroy_buffer(ctx, &atom);
    destroy_buffer(ctx, &out);
    destroy_buffer(ctx, &uni_only);
    ctx.destroy();
    EXPECT(aurora_icd_live_objects() == 0,
           "storage usage-negative context leaves no live objects");

    // Second fresh context: valid usage + view but wrong shader format.
    Ctx ctx2;
    if (!ctx2.init(false)) {
        std::fprintf(stderr, "FAIL: storage format-mismatch context setup\n");
        ++g_failures;
        return;
    }
    Buffer rs{}, rd{}, ra{}, ro{};
    VkBufferView rvs = VK_NULL_HANDLE, rvd = VK_NULL_HANDLE,
                rva = VK_NULL_HANDLE;
    bool ok2 = true;
    for (Buffer* b : {&rs, &rd, &ra})
        ok2 = ok2 &&
              make_buffer(ctx2, kBufBytes,
                          VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT, b);
    ok2 = ok2 && make_buffer(ctx2, kOutBytes,
                             VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &ro);
    ok2 = ok2 && make_view(ctx2, rs, VK_FORMAT_R8G8B8A8_UNORM, 0, 16 * 4,
                           &rvs);
    ok2 = ok2 && make_view(ctx2, rd, VK_FORMAT_R32_UINT, 0, 16 * 4, &rvd);
    ok2 = ok2 && make_view(ctx2, ra, VK_FORMAT_R32_UINT, 0, 16 * 4, &rva);
    Pipeline p2{};
    ok2 = ok2 && create_pipeline(
                     ctx2, &p2,
                     {{0, VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, 1, 0},
                      {1, VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, 1, 0},
                      {2, VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, 1, 0},
                      {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, 0}},
                     std::string(AURORA_SPV_DIR) +
                         "/texel_buffer_storage_u32.spv");
    ok2 = ok2 && allocate_set(ctx2, p2, &p2.set);
    if (ok2) {
        write_texel(ctx2, p2.set, 0,
                    VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, 0, {rvs});
        write_texel(ctx2, p2.set, 1,
                    VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, 0, {rvd});
        write_texel(ctx2, p2.set, 2,
                    VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, 0, {rva});
        write_storage_buffer(ctx2, p2.set, 3, ro.buffer, kOutBytes);
        VkResult submit = VK_SUCCESS;
        dispatch_only(ctx2, p2, p2.set, &submit);
        EXPECT(submit != VK_SUCCESS,
               "storage texel descriptor format mismatch rejected at submit");
        if (submit != VK_SUCCESS)
            std::printf("  negative: storage texel buffer descriptor format "
                        "mismatch rejected loudly\n");
    }
    destroy_pipeline(ctx2, &p2);
    destroy_view(ctx2, &rvs);
    destroy_view(ctx2, &rvd);
    destroy_view(ctx2, &rva);
    destroy_buffer(ctx2, &rs);
    destroy_buffer(ctx2, &rd);
    destroy_buffer(ctx2, &ra);
    destroy_buffer(ctx2, &ro);
    ctx2.destroy();
    EXPECT(aurora_icd_live_objects() == 0,
           "storage mismatch context leaves no live objects");
}

bool test_texel_buffer_alignment_contract(Ctx& ctx) {
    // VK_EXT_texel_buffer_alignment / Vulkan 1.3 promoted properties:
    // advertisement, feature query, truthful properties, device gating and
    // feature on/off offset validation for uniform/storage texel buffers.
    uint32_t n = 0;
    VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                  nullptr));
    std::vector<VkExtensionProperties> exts(n);
    VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                  exts.data()));
    bool found = false, spec1 = false;
    for (const VkExtensionProperties& e : exts)
        if (std::strcmp(e.extensionName, "VK_EXT_texel_buffer_alignment") ==
            0) {
            found = true;
            spec1 = e.specVersion == 1;
        }
    EXPECT(found && spec1,
           "VK_EXT_texel_buffer_alignment advertised at spec version 1");

    VkPhysicalDeviceTexelBufferAlignmentFeaturesEXT q{};
    q.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TEXEL_BUFFER_ALIGNMENT_FEATURES_EXT;
    VkPhysicalDeviceFeatures2 qf2{};
    qf2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    qf2.pNext = &q;
    vkGetPhysicalDeviceFeatures2(ctx.phys, &qf2);
    EXPECT(q.texelBufferAlignment == VK_TRUE,
           "VK_EXT_texel_buffer_alignment feature advertised true");

    {
        VkPhysicalDeviceTexelBufferAlignmentProperties tbp{};
        tbp.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TEXEL_BUFFER_ALIGNMENT_PROPERTIES;
        VkPhysicalDeviceVulkan13Properties v13p{};
        v13p.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES;
        tbp.pNext = &v13p;
        VkPhysicalDeviceProperties2 props2{};
        props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        props2.pNext = &tbp;
        vkGetPhysicalDeviceProperties2(ctx.phys, &props2);
        EXPECT(tbp.uniformTexelBufferOffsetAlignmentBytes == 16 &&
                   tbp.uniformTexelBufferOffsetSingleTexelAlignment ==
                       VK_TRUE &&
                   tbp.storageTexelBufferOffsetAlignmentBytes == 16 &&
                   tbp.storageTexelBufferOffsetSingleTexelAlignment ==
                       VK_TRUE &&
                   v13p.uniformTexelBufferOffsetAlignmentBytes ==
                       tbp.uniformTexelBufferOffsetAlignmentBytes &&
                   v13p.uniformTexelBufferOffsetSingleTexelAlignment ==
                       tbp.uniformTexelBufferOffsetSingleTexelAlignment &&
                   v13p.storageTexelBufferOffsetAlignmentBytes ==
                       tbp.storageTexelBufferOffsetAlignmentBytes &&
                   v13p.storageTexelBufferOffsetSingleTexelAlignment ==
                       tbp.storageTexelBufferOffsetSingleTexelAlignment,
               "texel-buffer alignment properties truthful and Vulkan13 "
               "aggregate mirrors standalone query");
    }

    auto make_dev =
        [&](const char* ext,
            const VkPhysicalDeviceTexelBufferAlignmentFeaturesEXT* feat,
            bool nested, VkDevice* out) -> VkResult {
        *out = VK_NULL_HANDLE;
        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = 0;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.enabledExtensionCount = ext ? 1u : 0u;
        dci.ppEnabledExtensionNames = ext ? &ext : nullptr;
        VkPhysicalDeviceFeatures2 wrap{};
        if (feat && nested) {
            wrap.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            wrap.pNext = const_cast<VkPhysicalDeviceTexelBufferAlignmentFeaturesEXT*>(
                feat);
            dci.pNext = &wrap;
        } else if (feat) {
            dci.pNext = const_cast<VkPhysicalDeviceTexelBufferAlignmentFeaturesEXT*>(
                feat);
        }
        return vkCreateDevice(ctx.phys, &dci, nullptr, out);
    };

    const char* tba_ext = "VK_EXT_texel_buffer_alignment";
    VkPhysicalDeviceTexelBufferAlignmentFeaturesEXT feat{};
    feat.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TEXEL_BUFFER_ALIGNMENT_FEATURES_EXT;
    feat.texelBufferAlignment = VK_TRUE;
    for (bool nested : {false, true}) {
        VkDevice bad = VK_NULL_HANDLE;
        EXPECT(make_dev(nullptr, &feat, nested, &bad) ==
                       VK_ERROR_FEATURE_NOT_PRESENT &&
                   bad == VK_NULL_HANDLE,
               "texelBufferAlignment feature without extension rejected");
        if (bad) vkDestroyDevice(bad, nullptr);
        VkDevice okay = VK_NULL_HANDLE;
        EXPECT(make_dev(tba_ext, &feat, nested, &okay) == VK_SUCCESS &&
                   okay != VK_NULL_HANDLE,
               "texelBufferAlignment extension+feature device created");
        if (okay) vkDestroyDevice(okay, nullptr);
    }
    feat.texelBufferAlignment = static_cast<VkBool32>(2);
    for (bool nested : {false, true}) {
        VkDevice badval = VK_NULL_HANDLE;
        EXPECT(make_dev(tba_ext, &feat, nested, &badval) ==
                       VK_ERROR_FEATURE_NOT_PRESENT &&
                   badval == VK_NULL_HANDLE,
               "non-boolean texelBufferAlignment feature rejected");
        if (badval) vkDestroyDevice(badval, nullptr);
    }

    VkDevice on_dev = VK_NULL_HANDLE, off_dev = VK_NULL_HANDLE,
             ext_only_dev = VK_NULL_HANDLE;
    VK_CHECK(make_dev(tba_ext, &q, true, &on_dev));
    VK_CHECK(make_dev(nullptr, nullptr, false, &off_dev));
    VK_CHECK(make_dev(tba_ext, nullptr, false, &ext_only_dev));

    auto check_view = [](VkDevice dev, VkBufferUsageFlags usage,
                         VkFormat format, VkDeviceSize offset,
                         VkDeviceSize range, VkResult want,
                         const char* msg) -> bool {
        VkBufferCreateInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bi.size = 64;
        bi.usage = usage;
        bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VkBuffer buf = VK_NULL_HANDLE;
        VkResult br = vkCreateBuffer(dev, &bi, nullptr, &buf);
        if (br != VK_SUCCESS || !buf) {
            EXPECT(false, msg);
            return false;
        }
        VkBufferViewCreateInfo vi{};
        vi.sType = VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO;
        vi.buffer = buf;
        vi.format = format;
        vi.offset = offset;
        vi.range = range;
        VkBufferView view = VK_NULL_HANDLE;
        const VkResult vr = vkCreateBufferView(dev, &vi, nullptr, &view);
        EXPECT(vr == want, msg);
        if (view) vkDestroyBufferView(dev, view, nullptr);
        vkDestroyBuffer(dev, buf, nullptr);
        return vr == want;
    };

    const VkBufferUsageFlags kUniform = VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT;
    const VkBufferUsageFlags kStorage = VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT;
    const VkBufferUsageFlags kBoth = kUniform | kStorage;
    bool ok = true;
    // Feature off: offset alignment is minTexelBufferOffsetAlignment (4).
    ok = check_view(off_dev, kUniform, VK_FORMAT_R32_UINT, 4, 32,
                    VK_SUCCESS,
                    "feature-off uniform R32 4-byte aligned offset accepted") &&
         ok;
    ok = check_view(off_dev, kUniform, VK_FORMAT_R32_UINT, 2, 32,
                    VK_ERROR_INITIALIZATION_FAILED,
                    "feature-off uniform R32 misaligned offset rejected") &&
         ok;
    ok = check_view(off_dev, kUniform, VK_FORMAT_R16_UINT, 4, 32,
                    VK_SUCCESS,
                    "feature-off uniform R16 4-byte aligned offset accepted") &&
         ok;
    ok = check_view(off_dev, kUniform, VK_FORMAT_R16_UINT, 2, 32,
                    VK_ERROR_INITIALIZATION_FAILED,
                    "feature-off uniform R16 2-byte offset rejected by "
                    "minTexelBufferOffsetAlignment") &&
         ok;
    ok = check_view(off_dev, kUniform, VK_FORMAT_R8_UNORM, 1, 32,
                    VK_ERROR_INITIALIZATION_FAILED,
                    "feature-off uniform R8 1-byte offset rejected by "
                    "minTexelBufferOffsetAlignment") &&
         ok;
    ok = check_view(off_dev, kStorage, VK_FORMAT_R16G16B16A16_SFLOAT, 4, 32,
                    VK_SUCCESS,
                    "feature-off storage RGBA16F 4-byte offset accepted") &&
         ok;
    ok = check_view(off_dev, kStorage, VK_FORMAT_R16G16B16A16_SFLOAT, 2, 32,
                    VK_ERROR_INITIALIZATION_FAILED,
                    "feature-off storage RGBA16F 2-byte offset rejected") &&
         ok;
    ok = check_view(off_dev, kStorage, VK_FORMAT_R32_UINT, 4, 32, VK_SUCCESS,
                    "feature-off storage R32 4-byte offset accepted") &&
         ok;
    ok = check_view(off_dev, kStorage, VK_FORMAT_R32_UINT, 2, 32,
                    VK_ERROR_INITIALIZATION_FAILED,
                    "feature-off storage R32 misaligned offset rejected") &&
         ok;
    ok = check_view(off_dev, kBoth, VK_FORMAT_R32_UINT, 4, 32, VK_SUCCESS,
                    "feature-off uniform+storage R32 aligned offset accepted") &&
         ok;
    ok = check_view(off_dev, kBoth, VK_FORMAT_R32_UINT, 2, 32,
                    VK_ERROR_INITIALIZATION_FAILED,
                    "feature-off uniform+storage R32 misaligned offset "
                    "rejected") &&
         ok;
    // Extension-only device keeps the feature disabled.
    ok = check_view(ext_only_dev, kUniform, VK_FORMAT_R16_UINT, 2, 32,
                    VK_ERROR_INITIALIZATION_FAILED,
                    "extension-only device keeps R16 2-byte offset rejected") &&
         ok;
    // Feature on: single-texel alignment applies per format/usage role.
    ok = check_view(on_dev, kUniform, VK_FORMAT_R32_UINT, 4, 32, VK_SUCCESS,
                    "feature-on uniform R32 4-byte offset accepted") &&
         ok;
    ok = check_view(on_dev, kUniform, VK_FORMAT_R32_UINT, 2, 32,
                    VK_ERROR_INITIALIZATION_FAILED,
                    "feature-on uniform R32 misaligned offset rejected") &&
         ok;
    ok = check_view(on_dev, kUniform, VK_FORMAT_R16_UINT, 2, 32, VK_SUCCESS,
                    "feature-on uniform R16 single-texel offset accepted") &&
         ok;
    ok = check_view(on_dev, kUniform, VK_FORMAT_R16_UINT, 1, 32,
                    VK_ERROR_INITIALIZATION_FAILED,
                    "feature-on uniform R16 misaligned offset rejected") &&
         ok;
    ok = check_view(on_dev, kUniform, VK_FORMAT_R8_UNORM, 1, 32, VK_SUCCESS,
                    "feature-on uniform R8 single-texel offset accepted") &&
         ok;
    ok = check_view(on_dev, kStorage, VK_FORMAT_R16G16B16A16_SFLOAT, 8, 32,
                    VK_SUCCESS,
                    "feature-on storage RGBA16F 8-byte texel offset "
                    "accepted") &&
         ok;
    ok = check_view(on_dev, kStorage, VK_FORMAT_R16G16B16A16_SFLOAT, 4, 32,
                    VK_ERROR_INITIALIZATION_FAILED,
                    "feature-on storage RGBA16F sub-texel offset rejected") &&
         ok;
    ok = check_view(on_dev, kStorage, VK_FORMAT_R16G16B16A16_SFLOAT, 2, 32,
                    VK_ERROR_INITIALIZATION_FAILED,
                    "feature-on storage RGBA16F misaligned offset rejected") &&
         ok;
    ok = check_view(on_dev, kStorage, VK_FORMAT_R32_UINT, 4, 32, VK_SUCCESS,
                    "feature-on storage R32 4-byte offset accepted") &&
         ok;
    ok = check_view(on_dev, kStorage, VK_FORMAT_R32_UINT, 2, 32,
                    VK_ERROR_INITIALIZATION_FAILED,
                    "feature-on storage R32 misaligned offset rejected") &&
         ok;
    ok = check_view(on_dev, kStorage, VK_FORMAT_R32G32B32A32_SFLOAT, 16, 32,
                    VK_SUCCESS,
                    "feature-on storage RGBA32F 16-byte texel offset "
                    "accepted") &&
         ok;
    ok = check_view(on_dev, kStorage, VK_FORMAT_R32G32B32A32_SFLOAT, 8, 32,
                    VK_ERROR_INITIALIZATION_FAILED,
                    "feature-on storage RGBA32F sub-texel offset rejected") &&
         ok;
    ok = check_view(on_dev, kBoth, VK_FORMAT_R32_UINT, 4, 32, VK_SUCCESS,
                    "feature-on uniform+storage R32 aligned offset accepted") &&
         ok;
    ok = check_view(on_dev, kBoth, VK_FORMAT_R32_UINT, 2, 32,
                    VK_ERROR_INITIALIZATION_FAILED,
                    "feature-on uniform+storage R32 misaligned offset "
                    "rejected") &&
         ok;
    ok = check_view(on_dev, kUniform, VK_FORMAT_R32_UINT, 0, 1,
                    VK_ERROR_INITIALIZATION_FAILED,
                    "feature-on range not multiple of texel size rejected") &&
         ok;
    ok = check_view(on_dev, kUniform, VK_FORMAT_R16_UNORM, 0, 32,
                    VK_ERROR_FORMAT_NOT_SUPPORTED,
                    "feature-on unsupported uniform texel format rejected") &&
         ok;
    ok = check_view(on_dev, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                    VK_FORMAT_R32_UINT, 0, 32, VK_ERROR_FORMAT_NOT_SUPPORTED,
                    "feature-on non-texel buffer usage rejected") &&
         ok;
    if (off_dev) vkDestroyDevice(off_dev, nullptr);
    if (on_dev) vkDestroyDevice(on_dev, nullptr);
    if (ext_only_dev) vkDestroyDevice(ext_only_dev, nullptr);
    EXPECT(ok, "texel-buffer alignment alignment/gating matrix");
    return ok;
}

}  // namespace

int main() {
    Ctx ctx;
    if (!ctx.init(true)) {
        std::fprintf(stderr, "test_texel_buffers: setup failed\n");
        return 1;
    }
    bool ok = true;
    ok = test_format_queries_and_views(ctx) && ok;
    ok = test_uniform_texel(ctx) && ok;
    ok = test_storage_r32_texel(ctx, false, true) && ok;
    test_pipeline_layout_mismatch(ctx);
    ok = test_storage_r32_texel(ctx, true, false) && ok;
    ok = test_storage_formats_texel(ctx) && ok;
    ok = test_texel_buffer_alignment_contract(ctx) && ok;

    const bool sim_backend = ctx.sim;
    ctx.destroy();
    EXPECT(aurora_icd_live_objects() == 0, "ICD leaves no live objects");

    // Feature-enabled device: descriptor execution must use the same
    // offsets/paths as the default feature-off device on host and RTL.
    {
        Ctx align_ctx;
        if (!align_ctx.init(true, true)) {
            std::fprintf(stderr,
                         "FAIL: feature-on texel alignment context setup\n");
            ++g_failures;
            ok = false;
        } else {
            if (!test_uniform_texel(align_ctx, false)) ok = false;
            align_ctx.destroy();
            EXPECT(aurora_icd_live_objects() == 0,
                   "feature-on alignment context leaves no live objects");
        }
    }

    test_null_rejected_without_feature();
    test_uniform_format_mismatch();
    test_storage_usage_and_format_mismatch();
    EXPECT(aurora_icd_live_objects() == 0,
           "negative texel contexts leave no live objects");

    if (g_failures) {
        std::fprintf(stderr, "test_texel_buffers: %d failure(s)\n",
                     g_failures);
        return 1;
    }
    std::printf("test_texel_buffers: PASS%s\n",
                sim_backend ? " (RTL backend)" : "");
    return 0;
}
