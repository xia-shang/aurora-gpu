// Batch-15 residual G5 compute breadth test (R1-R5):
//   R1 uniform buffer block compute path (std140/std430, dynamic offsets,
//      robustBufferAccess/robustBufferAccess2, read-only/type negatives)
//   R2 R8/R16/RG16 scalar/packed integer and half storage images
//   R3 8/16-bit storage push constants + feature gating
//   R4 8/16-bit subgroup extended types advertisement + execution
//   R5 bounded OpSpecConstantOp scalar constant folding
#include <vulkan/vulkan.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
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

uint32_t bits_of_float(float f) {
    uint32_t b = 0;
    std::memcpy(&b, &f, 4);
    return b;
}
float float_of_bits(uint32_t b) {
    float f = 0;
    std::memcpy(&f, &b, 4);
    return f;
}
void put_u16(uint8_t* p, uint16_t v) {
    p[0] = static_cast<uint8_t>(v & 0xff);
    p[1] = static_cast<uint8_t>(v >> 8);
}
uint16_t get_u16(const uint8_t* p) {
    return static_cast<uint16_t>(p[0] | (uint16_t(p[1]) << 8));
}
uint16_t f32_to_f16_bits(uint32_t x) {
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t exp = (x >> 23) & 0xffu;
    uint32_t mant = x & 0x7fffffu;
    if (exp == 0xffu)
        return static_cast<uint16_t>(sign | 0x7c00u |
                                     (mant ? 0x200u : 0u));
    int e = static_cast<int>(exp) - 112;
    if (e >= 31) return static_cast<uint16_t>(sign | 0x7c00u);
    if (e <= 0) {
        if (e < -10) return static_cast<uint16_t>(sign);
        mant |= 0x800000u;
        const int sh = 14 - e;
        uint32_t half = mant >> sh;
        const uint32_t rem = mant & ((1u << sh) - 1u);
        const uint32_t halfway = 1u << (sh - 1);
        if (rem > halfway || (rem == halfway && (half & 1u))) ++half;
        return static_cast<uint16_t>(sign | half);
    }
    uint32_t half = (static_cast<uint32_t>(e) << 10) | (mant >> 13);
    const uint32_t rem = mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (half & 1u))) ++half;
    return static_cast<uint16_t>(sign | half);
}
uint32_t f16_to_f32_bits(uint16_t h) {
    const uint32_t sign = (h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1f;
    uint32_t mant = h & 0x3ff;
    if (exp == 0) {
        if (mant == 0) return sign;
        int e = -14;
        while ((mant & 0x400u) == 0) {
            mant <<= 1;
            --e;
        }
        mant &= 0x3ff;
        return sign | (static_cast<uint32_t>(e + 127) << 23) |
               (mant << 13);
    }
    if (exp == 31) return sign | 0x7f800000u | (mant << 13);
    return sign | ((exp - 15 + 127) << 23) | (mant << 13);
}
float f16_to_f32(uint16_t h) {
    return float_of_bits(f16_to_f32_bits(h));
}
uint16_t f16_from_f32(float f) {
    return f32_to_f16_bits(bits_of_float(f));
}

const char* kExtensions[] = {
    "VK_KHR_shader_float16_int8",
    "VK_KHR_16bit_storage",
    "VK_KHR_8bit_storage",
    "VK_KHR_storage_buffer_storage_class",
    "VK_KHR_shader_subgroup_extended_types",
    "VK_EXT_robustness2",
    "VK_KHR_map_memory2",
};

struct Ctx {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cb = VK_NULL_HANDLE;
    bool sim = false;
    bool robust2 = false;

    bool init(bool robust_core = false, bool robust_buf2 = false) {
        robust2 = robust_buf2;
        const char* backend = std::getenv("AURORA_VK_BACKEND");
        sim = backend && std::strcmp(backend, "sim") == 0;
        VkApplicationInfo app{};
        app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app.apiVersion = VK_API_VERSION_1_3;
        VkInstanceCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &app;
        VK_CHECK(vkCreateInstance(&ici, nullptr, &instance));
        uint32_t count = 0;
        VK_CHECK(vkEnumeratePhysicalDevices(instance, &count, nullptr));
        VK_CHECK(vkEnumeratePhysicalDevices(instance, &count, &phys));
        EXPECT(count == 1, "one physical device");

        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.features.shaderInt16 = VK_TRUE;
        f2.features.shaderStorageImageExtendedFormats = VK_TRUE;
        if (robust_core) f2.features.robustBufferAccess = VK_TRUE;
        VkPhysicalDeviceShaderFloat16Int8Features f16i8{};
        f16i8.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;
        f16i8.shaderFloat16 = VK_TRUE;
        f16i8.shaderInt8 = VK_TRUE;
        VkPhysicalDevice16BitStorageFeatures s16{};
        s16.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;
        s16.storageBuffer16BitAccess = VK_TRUE;
        s16.uniformAndStorageBuffer16BitAccess = VK_TRUE;
        s16.storagePushConstant16 = VK_TRUE;
        VkPhysicalDevice8BitStorageFeatures s8{};
        s8.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES;
        s8.storageBuffer8BitAccess = VK_TRUE;
        s8.uniformAndStorageBuffer8BitAccess = VK_TRUE;
        s8.storagePushConstant8 = VK_TRUE;
        VkPhysicalDeviceShaderSubgroupExtendedTypesFeatures subsg{};
        subsg.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_EXTENDED_TYPES_FEATURES;
        subsg.shaderSubgroupExtendedTypes = VK_TRUE;
        VkPhysicalDeviceRobustness2FeaturesEXT rob2{};
        rob2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ROBUSTNESS_2_FEATURES_EXT;
        rob2.nullDescriptor = robust_buf2 ? VK_TRUE : VK_FALSE;
        rob2.robustBufferAccess2 = robust_buf2 ? VK_TRUE : VK_FALSE;
        rob2.robustImageAccess2 = robust_buf2 ? VK_TRUE : VK_FALSE;
        f2.pNext = &f16i8;
        f16i8.pNext = &s16;
        s16.pNext = &s8;
        s8.pNext = &subsg;
        subsg.pNext = &rob2;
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
        dci.enabledExtensionCount =
            static_cast<uint32_t>(sizeof(kExtensions) / sizeof(kExtensions[0]));
        dci.ppEnabledExtensionNames = kExtensions;
        dci.pNext = &f2;
        VK_CHECK(vkCreateDevice(phys, &dci, nullptr, &device));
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

struct Image {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    void* mapped = nullptr;
    VkDeviceSize bytes = 0;
};

struct Pipe {
    VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VkDescriptorSet set = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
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
    VkMemoryMapInfoKHR mi{};
    mi.sType = VK_STRUCTURE_TYPE_MEMORY_MAP_INFO_KHR;
    mi.memory = out->memory;
    mi.offset = 0;
    mi.size = VK_WHOLE_SIZE;
    VK_CHECK(vkMapMemory2KHR(ctx.device, &mi, &out->mapped));
    out->size = size;
    std::memset(out->mapped, 0, static_cast<size_t>(size));
    return true;
}
void destroy_buffer(Ctx& ctx, Buffer* b) {
    if (b->mapped) vkUnmapMemory(ctx.device, b->memory);
    if (b->buffer) vkDestroyBuffer(ctx.device, b->buffer, nullptr);
    if (b->memory) vkFreeMemory(ctx.device, b->memory, nullptr);
    *b = Buffer{};
}

VkResult make_image_raw(Ctx& ctx, uint32_t w, uint32_t h, VkFormat format,
                        VkImageUsageFlags usage, VkImageLayout layout,
                        Image* out) {
    VkImageCreateInfo ii{};
    ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ii.imageType = VK_IMAGE_TYPE_2D;
    ii.format = format;
    ii.extent = {w, h, 1};
    ii.mipLevels = 1;
    ii.arrayLayers = 1;
    ii.samples = VK_SAMPLE_COUNT_1_BIT;
    ii.tiling = VK_IMAGE_TILING_LINEAR;
    ii.usage = usage;
    ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ii.initialLayout = layout;
    VkResult r = vkCreateImage(ctx.device, &ii, nullptr, &out->image);
    if (r != VK_SUCCESS) return r;
    VkMemoryRequirements req{};
    vkGetImageMemoryRequirements(ctx.device, out->image, &req);
    VkMemoryAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = 0;
    r = vkAllocateMemory(ctx.device, &ai, nullptr, &out->memory);
    if (r != VK_SUCCESS) return r;
    r = vkBindImageMemory(ctx.device, out->image, out->memory, 0);
    if (r != VK_SUCCESS) return r;
    r = vkMapMemory(ctx.device, out->memory, 0, VK_WHOLE_SIZE, 0,
                    &out->mapped);
    if (r != VK_SUCCESS) return r;
    VkImageViewCreateInfo vi{};
    vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    vi.image = out->image;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = format;
    vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    r = vkCreateImageView(ctx.device, &vi, nullptr, &out->view);
    if (r != VK_SUCCESS) return r;
    out->bytes = req.size;
    return VK_SUCCESS;
}
bool make_image(Ctx& ctx, uint32_t w, uint32_t h, VkFormat format,
                VkImageUsageFlags usage, VkImageLayout layout, Image* out) {
    const VkResult r = make_image_raw(ctx, w, h, format, usage, layout, out);
    if (r != VK_SUCCESS) {
        std::fprintf(stderr, "FAIL: create image fmt=%d usage=0x%x -> %d\n",
                     static_cast<int>(format),
                     static_cast<unsigned>(usage), static_cast<int>(r));
        ++g_failures;
        return false;
    }
    return true;
}
void destroy_image(Ctx& ctx, Image* img) {
    if (img->mapped) vkUnmapMemory(ctx.device, img->memory);
    if (img->view) vkDestroyImageView(ctx.device, img->view, nullptr);
    if (img->image) vkDestroyImage(ctx.device, img->image, nullptr);
    if (img->memory) vkFreeMemory(ctx.device, img->memory, nullptr);
    *img = Image{};
}

bool commit_sync(Ctx& ctx) {
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &ctx.cb;
    if (vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE) != VK_SUCCESS)
        return false;
    return vkQueueWaitIdle(ctx.queue) == VK_SUCCESS;
}

void destroy_pipeline(Ctx& ctx, Pipe* p);

bool create_pipeline(Ctx& ctx, const std::string& spv_path,
                     const std::vector<VkDescriptorType>& types,
                     uint32_t push_size, bool expect_ok, Pipe* p,
                     const char* marker = nullptr) {
    std::vector<VkDescriptorSetLayoutBinding> binds(types.size());
    for (size_t i = 0; i < types.size(); ++i) {
        binds[i].binding = static_cast<uint32_t>(i);
        binds[i].descriptorType = types[i];
        binds[i].descriptorCount = 1;
        binds[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo sli{};
    sli.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    sli.bindingCount = static_cast<uint32_t>(binds.size());
    sli.pBindings = binds.data();
    if (vkCreateDescriptorSetLayout(ctx.device, &sli, nullptr,
                                    &p->set_layout) != VK_SUCCESS) {
        EXPECT(!expect_ok, "descriptor layout creation");
        return !expect_ok;
    }
    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset = 0;
    pcr.size = push_size;
    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &p->set_layout;
    pli.pushConstantRangeCount = push_size ? 1u : 0u;
    pli.pPushConstantRanges = push_size ? &pcr : nullptr;
    if (vkCreatePipelineLayout(ctx.device, &pli, nullptr, &p->layout) !=
        VK_SUCCESS) {
        EXPECT(!expect_ok, "pipeline layout creation");
        return !expect_ok;
    }
    std::vector<VkDescriptorPoolSize> sizes;
    for (VkDescriptorType t : types) {
        bool found = false;
        for (auto& e : sizes)
            if (e.type == t) { e.descriptorCount += 20; found = true; }
        if (!found) sizes.push_back({t, 20});
    }
    VkDescriptorPoolCreateInfo dpi{};
    dpi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpi.maxSets = 4;
    dpi.poolSizeCount = static_cast<uint32_t>(sizes.size());
    dpi.pPoolSizes = sizes.data();
    if (vkCreateDescriptorPool(ctx.device, &dpi, nullptr, &p->pool) !=
        VK_SUCCESS) {
        EXPECT(!expect_ok, "descriptor pool creation");
        return !expect_ok;
    }
    VkDescriptorSetAllocateInfo dai{};
    dai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dai.descriptorPool = p->pool;
    dai.descriptorSetCount = 1;
    dai.pSetLayouts = &p->set_layout;
    if (vkAllocateDescriptorSets(ctx.device, &dai, &p->set) != VK_SUCCESS) {
        EXPECT(!expect_ok, "descriptor set allocation");
        return !expect_ok;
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
    if (vkCreateShaderModule(ctx.device, &smi, nullptr, &module) !=
        VK_SUCCESS) {
        EXPECT(!expect_ok, "shader module creation");
        return !expect_ok;
    }
    VkComputePipelineCreateInfo cpi{};
    cpi.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpi.stage.module = module;
    cpi.stage.pName = "main";
    cpi.layout = p->layout;
    VkResult r = vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1, &cpi,
                                          nullptr, &p->pipeline);
    vkDestroyShaderModule(ctx.device, module, nullptr);
    if (expect_ok) {
        if (r != VK_SUCCESS) {
            std::fprintf(stderr, "FAIL: pipeline %s rejected (%d)\n",
                         spv_path.c_str(), static_cast<int>(r));
            ++g_failures;
            if (p->pipeline) vkDestroyPipeline(ctx.device, p->pipeline, nullptr);
            destroy_pipeline(ctx, p);
            return false;
        }
    } else {
        if (r == VK_SUCCESS) {
            std::fprintf(stderr, "FAIL: negative pipeline %s accepted\n",
                         spv_path.c_str());
            ++g_failures;
            if (p->pipeline) vkDestroyPipeline(ctx.device, p->pipeline, nullptr);
            destroy_pipeline(ctx, p);
            return false;
        }
        EXPECT(r == VK_ERROR_INITIALIZATION_FAILED,
               "negative pipeline returns INITIALIZATION_FAILED");
        if (marker) std::printf("%s\n", marker);
        if (p->pipeline) {
            vkDestroyPipeline(ctx.device, p->pipeline, nullptr);
            p->pipeline = VK_NULL_HANDLE;
        }
        destroy_pipeline(ctx, p);
        return true;
    }
    return true;
}
void destroy_pipeline(Ctx& ctx, Pipe* p) {
    if (p->pool) vkDestroyDescriptorPool(ctx.device, p->pool, nullptr);
    if (p->pipeline) vkDestroyPipeline(ctx.device, p->pipeline, nullptr);
    if (p->layout) vkDestroyPipelineLayout(ctx.device, p->layout, nullptr);
    if (p->set_layout)
        vkDestroyDescriptorSetLayout(ctx.device, p->set_layout, nullptr);
    *p = Pipe{};
}

void write_buffer(Ctx& ctx, Pipe& p, uint32_t binding, VkDescriptorType type,
                  VkBuffer buffer, VkDeviceSize offset, VkDeviceSize range) {
    VkDescriptorBufferInfo bi{buffer, offset, range};
    VkWriteDescriptorSet w{};
    w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w.dstSet = p.set;
    w.dstBinding = binding;
    w.descriptorCount = 1;
    w.descriptorType = type;
    w.pBufferInfo = &bi;
    vkUpdateDescriptorSets(ctx.device, 1, &w, 0, nullptr);
}
void write_image(Ctx& ctx, Pipe& p, uint32_t binding, VkImageView view) {
    VkDescriptorImageInfo ii{};
    ii.imageView = view;
    ii.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
    VkWriteDescriptorSet w{};
    w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w.dstSet = p.set;
    w.dstBinding = binding;
    w.descriptorCount = 1;
    w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    w.pImageInfo = &ii;
    vkUpdateDescriptorSets(ctx.device, 1, &w, 0, nullptr);
}

bool run_dispatch(Ctx& ctx, Pipe& p,
                  const std::vector<uint32_t>& dyn_offsets = {},
                  const void* push = nullptr, uint32_t push_size = 0) {
    const VkCommandBufferBeginInfo bi{
        VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    if (vkResetCommandBuffer(ctx.cb, 0) != VK_SUCCESS) return false;
    if (vkBeginCommandBuffer(ctx.cb, &bi) != VK_SUCCESS) return false;
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
    vkCmdBindDescriptorSets(
        ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout, 0, 1, &p.set,
        static_cast<uint32_t>(dyn_offsets.size()),
        dyn_offsets.empty() ? nullptr : dyn_offsets.data());
    if (push && push_size)
        vkCmdPushConstants(ctx.cb, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                           push_size, push);
    vkCmdDispatch(ctx.cb, 1, 1, 1);
    if (vkEndCommandBuffer(ctx.cb) != VK_SUCCESS) return false;
    return commit_sync(ctx);
}

void dump_bytes(std::vector<uint8_t>* dump, const void* data, size_t n) {
    if (!dump) return;
    const uint8_t* p = static_cast<const uint8_t*>(data);
    dump->insert(dump->end(), p, p + n);
}

// ---- R1 uniform buffer blocks -------------------------------------------
void fill_ubo(uint8_t* p, float s0, float s1, float s2, float s3,
              uint32_t base, bool second_variant) {
    std::memset(p, 0, 208);
    const float scale[4] = {s0, s1, s2, s3};
    for (int i = 0; i < 4; ++i)
        std::memcpy(p + 4 * i, &scale[i], 4);
    std::memcpy(p + 16, &base, 4);
    for (uint32_t i = 0; i < 8; ++i) {
        const float o[4] = {
            second_variant ? 10.0f + static_cast<float>(i)
                           : static_cast<float>(i),
            second_variant ? 20.0f + static_cast<float>(i)
                           : -2.0f * static_cast<float>(i),
            second_variant ? 30.0f + static_cast<float>(i)
                           : static_cast<float>(i) + 0.5f,
            second_variant ? 40.0f + static_cast<float>(i) : 9.0f};
        std::memcpy(p + 80 + 16 * i, o, 16);
    }
}
bool check_ubo_out(const uint32_t* got, const uint8_t* ubo, bool second) {
    (void)second;
    const float* scale = reinterpret_cast<const float*>(ubo);
    uint32_t base = 0;
    std::memcpy(&base, ubo + 16, 4);
    bool ok = true;
    for (uint32_t lane = 0; lane < 32; ++lane) {
        const float* off = reinterpret_cast<const float*>(ubo + 80 + 16 * (lane & 7u));
        for (int c = 0; c < 4; ++c) {
            const float want =
                scale[c] * static_cast<float>(base + lane) + off[c];
            if (got[lane * 4 + c] != bits_of_float(want)) {
                std::fprintf(stderr,
                             "FAIL: uniform lane %u[%d] got %#x want %#x\n",
                             lane, c, got[lane * 4 + c],
                             bits_of_float(want));
                ok = false;
            }
        }
    }
    return ok;
}
bool run_uniform_robust(Ctx& ctx, bool robust2, uint32_t out_words[128]) {
    Pipe p;
    if (!create_pipeline(ctx, std::string(AURORA_SPV_DIR) +
                                   "/uniform_robust.spv",
                         {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                          VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
                         0, true, &p))
        return false;
    Buffer ubo, out;
    if (!make_buffer(ctx, 32, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, &ubo) ||
        !make_buffer(ctx, 32 * 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &out))
        return false;
    const uint32_t init[8] = {1, 2, 3, 4, 0x11, 0x22, 0x33, 0x44};
    std::memcpy(ubo.mapped, init, sizeof init);
    write_buffer(ctx, p, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, ubo.buffer, 0,
                 20);
    write_buffer(ctx, p, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, out.buffer, 0,
                 out.size);
    const bool dispatched = run_dispatch(ctx, p);
    const uint32_t* got = static_cast<const uint32_t*>(out.mapped);
    for (uint32_t lane = 0; lane < 32; ++lane) {
        const bool odd = (lane & 1u) != 0;
        const uint32_t want[4] = {
            1u, robust2 ? (odd ? 2u : 2u) : (odd ? 0u : 2u),
            odd ? 0u : 3u, odd ? 0u : 4u};
        // even lane always reads v[0] = {1,2,3,4}
        for (int c = 0; c < 4; ++c) {
            uint32_t exp;
            if (!odd) {
                const uint32_t v0[4] = {1, 2, 3, 4};
                exp = v0[c];
            } else if (robust2) {
                exp = (c == 0) ? 0x11u : 0u;
            } else {
                exp = 0u;
            }
            if (got[lane * 4 + c] != exp) {
                std::fprintf(stderr,
                             "FAIL: uniform robust%s lane %u[%d] got %#x "
                             "want %#x\n",
                             robust2 ? "2" : "1", lane, c,
                             got[lane * 4 + c], exp);
                ++g_failures;
            }
        }
        (void)want;
    }
    for (int i = 0; i < 128; ++i) out_words[i] = got[i];
    destroy_buffer(ctx, &out);
    destroy_buffer(ctx, &ubo);
    destroy_pipeline(ctx, &p);
    return dispatched;
}

bool test_uniform_blocks(Ctx& ctx, std::vector<uint8_t>* dump) {
    const std::string dir = AURORA_SPV_DIR;
    // Static uniform block.
    Pipe p;
    if (!create_pipeline(ctx, dir + "/uniform_block.spv",
                         {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                          VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
                         0, true, &p))
        return false;
    Buffer ubo, out;
    if (!make_buffer(ctx, 256, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, &ubo) ||
        !make_buffer(ctx, 32 * 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &out))
        return false;
    fill_ubo(static_cast<uint8_t*>(ubo.mapped), 2, 3, 4, 5, 7, false);
    write_buffer(ctx, p, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, ubo.buffer, 0,
                 208);
    write_buffer(ctx, p, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, out.buffer, 0,
                 out.size);
    bool ok = run_dispatch(ctx, p);
    if (ok) ok = check_ubo_out(static_cast<const uint32_t*>(out.mapped),
                               static_cast<const uint8_t*>(ubo.mapped), false);
    EXPECT(ok, "uniform block static read exact");
    if (ok) dump_bytes(dump, out.mapped, 512);
    destroy_buffer(ctx, &out);
    destroy_buffer(ctx, &ubo);
    destroy_pipeline(ctx, &p);
    if (!ok) return false;

    // Dynamic uniform block offsets (block1 at offset 208 = 13*16).
    if (!create_pipeline(ctx, dir + "/uniform_block.spv",
                         {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
                          VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
                         0, true, &p))
        return false;
    if (!make_buffer(ctx, 416, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, &ubo) ||
        !make_buffer(ctx, 32 * 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &out))
        return false;
    fill_ubo(static_cast<uint8_t*>(ubo.mapped) + 208, 1, 1, 1, 1, 3, true);
    write_buffer(ctx, p, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
                 ubo.buffer, 0, 208);
    write_buffer(ctx, p, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, out.buffer, 0,
                 out.size);
    ok = run_dispatch(ctx, p, {208u});
    if (ok) ok = check_ubo_out(static_cast<const uint32_t*>(out.mapped),
                               static_cast<const uint8_t*>(ubo.mapped) + 208,
                               true);
    EXPECT(ok, "uniform block dynamic offset read exact");
    if (ok) dump_bytes(dump, out.mapped, 512);

    // Misaligned dynamic offset must be rejected with no output mutation.
    std::memset(out.mapped, 0xa5, 512);
    const bool bad_dyn = run_dispatch(ctx, p, {8u});
    EXPECT(!bad_dyn, "misaligned uniform dynamic offset rejected");
    if (!bad_dyn)
        std::printf("misaligned uniform dynamic offset rejected\n");
    const uint8_t* ob = static_cast<const uint8_t*>(out.mapped);
    bool untouched = true;
    for (int i = 0; i < 512; ++i) untouched = untouched && (ob[i] == 0xa5);
    EXPECT(untouched, "rejected dynamic offset leaves output untouched");
    destroy_buffer(ctx, &out);
    destroy_buffer(ctx, &ubo);
    destroy_pipeline(ctx, &p);

    // Pipeline-layout descriptor-type mismatch (storage buffer for a uniform
    // block shader) must reject loudly at pipeline creation.
    Pipe bad;
    if (!create_pipeline(ctx, dir + "/uniform_block.spv",
                         {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                          VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
                         0, false, &bad,
                         "uniform block descriptor-type mismatch rejected"))
        return false;
    destroy_pipeline(ctx, &bad);

    std::printf("uniform residual: static/dynamic/type-negative exact\n");
    // The rejected mismatched-dynamic-offset submission marks this device
    // lost (ICD execution error semantics); recreate the base context so the
    // subsequent slices run on a fresh healthy device.
    ctx.destroy();
    if (!ctx.init(false, false)) return false;
    return ok;
}

// ---- R2 storage-image format residual -----------------------------------
struct Sfmt {
    VkFormat vk;
    const char* name;
    uint32_t bpp;
    int kind;  // 0 r8u, 1 r8s, 2 r16u, 3 r16s, 4 r16f, 5 rg16u, 6 rg16s, 7 rg16f
};
const Sfmt kSFmt[8] = {
    {VK_FORMAT_R8_UINT, "R8_UINT", 1, 0},
    {VK_FORMAT_R8_SINT, "R8_SINT", 1, 1},
    {VK_FORMAT_R16_UINT, "R16_UINT", 2, 2},
    {VK_FORMAT_R16_SINT, "R16_SINT", 2, 3},
    {VK_FORMAT_R16_SFLOAT, "R16_SFLOAT", 2, 4},
    {VK_FORMAT_R16G16_UINT, "RG16_UINT", 4, 5},
    {VK_FORMAT_R16G16_SINT, "RG16_SINT", 4, 6},
    {VK_FORMAT_R16G16_SFLOAT, "RG16_SFLOAT", 4, 7},
};
void storage_init_texel(int kind, uint32_t lane, uint8_t* out) {
    std::memset(out, 0, 4);
    switch (kind) {
        case 0:
            out[0] = static_cast<uint8_t>(lane == 31 ? 250 : (lane * 7 + 3) & 0xff);
            break;
        case 1:
            out[0] = static_cast<uint8_t>(static_cast<int8_t>(
                lane == 31 ? -128 : static_cast<int>(lane * 4) - 60));
            break;
        case 2: {
            const uint16_t v = static_cast<uint16_t>(
                lane == 31 ? 60000u : (lane * 1000u + 7u) & 0xffffu);
            put_u16(out, v);
            break;
        }
        case 3: {
            const int16_t v = static_cast<int16_t>(
                lane == 31 ? -32760 : static_cast<int>(lane * 500) - 7000);
            put_u16(out, static_cast<uint16_t>(v));
            break;
        }
        case 4: {
            static const float hv[12] = {-4.0f, -2.25f, -1.5f, -1.0f, -0.5f,
                                         0.0f,  0.5f,   1.0f,  1.5f,  2.0f,
                                         2.25f, 4.0f};
            put_u16(out, f16_from_f32(hv[lane % 12]));
            break;
        }
        case 5: {
            put_u16(out, static_cast<uint16_t>((lane * 100u + 50u) & 0xffffu));
            put_u16(out + 2, static_cast<uint16_t>(
                                  lane == 31 ? 65000u : lane * 200u + 9u));
            break;
        }
        case 6: {
            const int16_t a = static_cast<int16_t>(lane * 300 - 4000);
            const int16_t b = static_cast<int16_t>(
                lane == 31 ? -32768 : (lane == 30 ? 32760 : static_cast<int>(lane * 100) - 2000));
            put_u16(out, static_cast<uint16_t>(a));
            put_u16(out + 2, static_cast<uint16_t>(b));
            break;
        }
        case 7: {
            static const float hv[12] = {-4.0f, -2.25f, -1.5f, -1.0f, -0.5f,
                                         0.0f,  0.5f,   1.0f,  1.5f,  2.0f,
                                         2.25f, 4.0f};
            put_u16(out, f16_from_f32(hv[(lane * 2) % 12]));
            put_u16(out + 2, f16_from_f32(hv[(lane * 2 + 1) % 12]));
            break;
        }
    }
}
void storage_decode_texel(int kind, const uint8_t* in, uint32_t out[4]) {
    out[0] = out[1] = out[2] = out[3] = 0;
    switch (kind) {
        case 0: out[0] = in[0]; out[3] = 1; break;
        case 1: out[0] = static_cast<uint32_t>(static_cast<int32_t>(static_cast<int8_t>(in[0]))); out[3] = 1; break;
        case 2: out[0] = get_u16(in); out[3] = 1; break;
        case 3: out[0] = static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(get_u16(in)))); out[3] = 1; break;
        case 4: out[0] = f16_to_f32_bits(get_u16(in)); out[3] = 0x3f800000u; break;
        case 5: out[0] = get_u16(in); out[1] = get_u16(in + 2); out[3] = 1; break;
        case 6:
            out[0] = static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(get_u16(in))));
            out[1] = static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(get_u16(in + 2))));
            out[3] = 1;
            break;
        case 7:
            out[0] = f16_to_f32_bits(get_u16(in));
            out[1] = f16_to_f32_bits(get_u16(in + 2));
            out[3] = 0x3f800000u;
            break;
    }
}
int32_t clamp_i(int32_t v, uint32_t bits, bool is_signed) {
    if (is_signed) {
        const int32_t hi = (1 << (bits - 1)) - 1;
        const int32_t lo = -(1 << (bits - 1));
        return std::max(lo, std::min(hi, v));
    }
    const int32_t hi = (1 << bits) - 1;
    return std::max(0, std::min(hi, v));
}

bool test_storage_formats(Ctx& ctx, std::vector<uint8_t>* dump) {
    const std::string dir = AURORA_SPV_DIR;
    // Format-property queries and create/usage negatives.
    for (const Sfmt& f : kSFmt) {
        VkFormatProperties fp{};
        vkGetPhysicalDeviceFormatProperties(ctx.phys, f.vk, &fp);
        const VkFormatFeatureFlags need =
            VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT |
            VK_FORMAT_FEATURE_TRANSFER_SRC_BIT |
            VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
        EXPECT((fp.linearTilingFeatures & need) == need,
               (std::string(f.name) + " query storage/transfer bits").c_str());
        EXPECT((fp.linearTilingFeatures &
                (VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
                 VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT)) ==
                   (VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
                    VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT),
               (std::string(f.name) +
                " query advertises mandatory sampled/color features").c_str());
        EXPECT((fp.linearTilingFeatures &
                VK_FORMAT_FEATURE_STORAGE_IMAGE_ATOMIC_BIT) == 0,
               (std::string(f.name) + " query no atomic").c_str());
        Image bad{};
        EXPECT(make_image_raw(ctx, 8, 4, f.vk,
                              VK_IMAGE_USAGE_SAMPLED_BIT |
                                  VK_IMAGE_USAGE_STORAGE_BIT,
                              VK_IMAGE_LAYOUT_GENERAL, &bad) == VK_SUCCESS,
               (std::string(f.name) +
                " combined sampled+storage usage accepted").c_str());
        destroy_image(ctx, &bad);
        EXPECT(make_image_raw(ctx, 8, 4, f.vk,
                              VK_IMAGE_USAGE_STORAGE_BIT |
                                  VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                              VK_IMAGE_LAYOUT_UNDEFINED, &bad) == VK_SUCCESS,
               (std::string(f.name) + " storage image creates").c_str());
        destroy_image(ctx, &bad);
        EXPECT(make_image_raw(ctx, 8, 4, f.vk,
                              VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                  VK_IMAGE_USAGE_STORAGE_BIT,
                              VK_IMAGE_LAYOUT_GENERAL, &bad) == VK_SUCCESS,
               (std::string(f.name) +
                " combined color+storage usage accepted").c_str());
        destroy_image(ctx, &bad);
        // Narrow formats pad the allocation tail so arbitrary dimensions work
        // with the 32-bit word RMW store path.
        if (f.vk == VK_FORMAT_R8_UINT) {
            Image odd{};
            EXPECT(make_image_raw(ctx, 3, 3, f.vk,
                                  VK_IMAGE_USAGE_STORAGE_BIT,
                                  VK_IMAGE_LAYOUT_GENERAL, &odd) == VK_SUCCESS,
                   "odd-byte narrow storage image accepted");
            destroy_image(ctx, &odd);
        }
        // Unsupported formats remain rejected with storage usage.
        const VkFormat unsup[] = {VK_FORMAT_R16G16_UNORM,
                                  VK_FORMAT_R8_SRGB,
                                  VK_FORMAT_R16_UNORM};
        for (VkFormat u : unsup) {
            EXPECT(make_image_raw(ctx, 8, 4, u,
                                  VK_IMAGE_USAGE_STORAGE_BIT |
                                      VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                                  VK_IMAGE_LAYOUT_GENERAL, &bad) != VK_SUCCESS,
                   "unsupported storage format rejected");
            destroy_image(ctx, &bad);
        }
    }
    // Positive 8-format kernel.
    Pipe p;
    if (!create_pipeline(ctx, dir + "/storage_residual.spv",
                         {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                          VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                          VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                          VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                          VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                          VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                          VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                          VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                          VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
                         0, true, &p))
        return false;
    Image imgs[8];
    std::vector<uint8_t> initial[8];
    bool init_ok = true;
    for (int k = 0; k < 8; ++k) {
        init_ok = init_ok && make_image(
            ctx, 8, 4, kSFmt[k].vk,
            VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                VK_IMAGE_USAGE_TRANSFER_DST_BIT,
            VK_IMAGE_LAYOUT_GENERAL, &imgs[k]);
        initial[k].resize(32 * kSFmt[k].bpp);
        for (uint32_t lane = 0; lane < 32; ++lane) {
            uint8_t tex[4];
            storage_init_texel(kSFmt[k].kind, lane, tex);
            std::memcpy(initial[k].data() + lane * kSFmt[k].bpp, tex,
                        kSFmt[k].bpp);
        }
        if (imgs[k].mapped)
            std::memcpy(imgs[k].mapped, initial[k].data(), initial[k].size());
    }
    Buffer out;
    init_ok = init_ok && make_buffer(ctx, (32 * 8 + 16) * 4,
                                     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &out);
    if (!init_ok) return false;
    for (int k = 0; k < 8; ++k) write_image(ctx, p, k, imgs[k].view);
    write_buffer(ctx, p, 8, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, out.buffer, 0,
                 out.size);
    const bool dispatched = run_dispatch(ctx, p);
    EXPECT(dispatched, "storage residual kernel dispatched");

    // Compute expected output + final images.
    std::vector<uint32_t> want_out(32 * 8 + 16, 0);
    std::vector<uint8_t> want_img[8];
    for (int k = 0; k < 8; ++k) want_img[k].resize(32 * kSFmt[k].bpp);
    for (uint32_t lane = 0; lane < 32; ++lane) {
        uint32_t loadv[8][4];
        for (int k = 0; k < 8; ++k)
            storage_decode_texel(kSFmt[k].kind,
                                 initial[k].data() + lane * kSFmt[k].bpp,
                                 loadv[k]);
        want_out[lane * 8 + 0] = loadv[0][0];
        want_out[lane * 8 + 1] = loadv[1][0];
        want_out[lane * 8 + 2] = loadv[2][0];
        want_out[lane * 8 + 3] = loadv[3][0];
        want_out[lane * 8 + 4] = loadv[4][0];
        want_out[lane * 8 + 5] =
            (loadv[5][0] & 0xffffu) | ((loadv[5][1] & 0xffffu) << 16);
        want_out[lane * 8 + 6] =
            static_cast<uint32_t>(loadv[6][0]) +
            (static_cast<uint32_t>(loadv[6][1]) << 16);
        want_out[lane * 8 + 7] =
            loadv[7][0] ^ loadv[7][1];
        // Final image texels.
        uint8_t fin[4] = {};
        {
            const int32_t v = clamp_i(
                static_cast<int32_t>(loadv[0][0]) +
                    static_cast<int32_t>(lane) + 1,
                8, false);
            fin[0] = static_cast<uint8_t>(v);
            std::memcpy(want_img[0].data() + lane * 1, fin, 1);
        }
        {
            const int32_t v = clamp_i(
                static_cast<int32_t>(loadv[1][0]) -
                    static_cast<int32_t>(lane) - 2,
                8, true);
            fin[0] = static_cast<uint8_t>(v);
            std::memcpy(want_img[1].data() + lane * 1, fin, 1);
        }
        {
            const int32_t v = clamp_i(
                static_cast<int32_t>(loadv[2][0]) +
                    static_cast<int32_t>(lane * 3) + 4,
                16, false);
            put_u16(fin, static_cast<uint16_t>(v));
            std::memcpy(want_img[2].data() + lane * 2, fin, 2);
        }
        {
            const int32_t v = clamp_i(
                static_cast<int32_t>(loadv[3][0]) -
                    static_cast<int32_t>(lane * 5) - 6,
                16, true);
            put_u16(fin, static_cast<uint16_t>(v));
            std::memcpy(want_img[3].data() + lane * 2, fin, 2);
        }
        {
            const float v = float_of_bits(loadv[4][0]) + 0.5f;
            put_u16(fin, f16_from_f32(v));
            std::memcpy(want_img[4].data() + lane * 2, fin, 2);
        }
        {
            const int32_t a = clamp_i(
                static_cast<int32_t>(loadv[5][0]) +
                    static_cast<int32_t>(lane),
                16, false);
            const int32_t b = clamp_i(
                static_cast<int32_t>(loadv[5][1]) + 2, 16, false);
            put_u16(fin, static_cast<uint16_t>(a));
            put_u16(fin + 2, static_cast<uint16_t>(b));
            std::memcpy(want_img[5].data() + lane * 4, fin, 4);
        }
        {
            const int32_t a = clamp_i(
                static_cast<int32_t>(loadv[6][0]) -
                    static_cast<int32_t>(lane),
                16, true);
            const int32_t b = clamp_i(
                static_cast<int32_t>(loadv[6][1]) - 3, 16, true);
            put_u16(fin, static_cast<uint16_t>(a));
            put_u16(fin + 2, static_cast<uint16_t>(b));
            std::memcpy(want_img[6].data() + lane * 4, fin, 4);
        }
        {
            const float a = float_of_bits(loadv[7][0]) + 1.5f;
            const float b = float_of_bits(loadv[7][1]) - 2.25f;
            put_u16(fin, f16_from_f32(a));
            put_u16(fin + 2, f16_from_f32(b));
            std::memcpy(want_img[7].data() + lane * 4, fin, 4);
        }
    }
    want_out[256] = 0;
    want_out[257] = 6;
    want_out[258] = bits_of_float(2.0f);
    const uint32_t* got = static_cast<const uint32_t*>(out.mapped);
    bool exact = true;
    for (size_t i = 0; i < want_out.size(); ++i) {
        if (got[i] != want_out[i]) {
            if (exact)
                std::fprintf(stderr,
                             "FAIL: storage out[%zu] got %#x want %#x\n",
                             i, got[i], want_out[i]);
            exact = false;
        }
    }
    EXPECT(exact, "storage residual output exact");
    for (int k = 0; k < 8; ++k) {
        const uint8_t* im = static_cast<const uint8_t*>(imgs[k].mapped);
        const bool eq = std::memcmp(im, want_img[k].data(),
                                    want_img[k].size()) == 0;
        EXPECT(eq, (std::string(kSFmt[k].name) +
                    " final image bytes exact").c_str());
        if (!eq) {
            for (size_t i = 0; i < want_img[k].size(); ++i)
                if (im[i] != want_img[k][i]) {
                    std::fprintf(stderr,
                                 "FAIL: %s byte %zu got %02x want %02x\n",
                                 kSFmt[k].name, i, im[i], want_img[k][i]);
                    break;
                }
        }
        if (dump) dump_bytes(dump, im, want_img[k].size());
    }
    if (dump) dump_bytes(dump, out.mapped, want_out.size() * 4);

    // Format mismatch at dispatch (shader expects R8_UINT at binding 0).
    Buffer sentinel;
    if (!make_buffer(ctx, 32 * 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                     &sentinel))
        return false;
    std::memset(sentinel.mapped, 0x5c, 512);
    Image wrong{};
    if (!make_image(ctx, 8, 4, VK_FORMAT_R8_SINT,
                    VK_IMAGE_USAGE_STORAGE_BIT |
                        VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                    VK_IMAGE_LAYOUT_GENERAL, &wrong))
        return false;
    write_image(ctx, p, 0, wrong.view);
    write_buffer(ctx, p, 8, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                 sentinel.buffer, 0, sentinel.size);
    const bool mismatch_ok = run_dispatch(ctx, p);
    EXPECT(!mismatch_ok, "storage shader/bound format mismatch rejected");
    const uint8_t* sb = static_cast<const uint8_t*>(sentinel.mapped);
    bool sentinel_ok = true;
    for (int i = 0; i < 512; ++i) sentinel_ok = sentinel_ok && (sb[i] == 0x5c);
    EXPECT(sentinel_ok, "mismatched storage dispatch wrote nothing");
    if (!mismatch_ok)
        std::printf("storage shader/bound format mismatch rejected\n");
    if (!mismatch_ok)
        std::printf("storage residual: 8 new formats + guards/query/format "
                    "negatives exact\n");
    destroy_image(ctx, &wrong);
    destroy_buffer(ctx, &sentinel);
    for (int k = 0; k < 8; ++k) destroy_image(ctx, &imgs[k]);
    destroy_buffer(ctx, &out);
    destroy_pipeline(ctx, &p);
    ctx.destroy();
    if (!ctx.init(false, false)) return false;
    return dispatched && exact;
}

// ---- R3 8/16-bit push constants -----------------------------------------
bool test_push_constants(Ctx& ctx, std::vector<uint8_t>* dump) {
    const std::string dir = AURORA_SPV_DIR;
    Pipe p;
    if (!create_pipeline(ctx, dir + "/push_constants.spv",
                         {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}, 12, true, &p))
        return false;
    Buffer out;
    if (!make_buffer(ctx, 32 * 6 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                     &out))
        return false;
    write_buffer(ctx, p, 0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, out.buffer, 0,
                 out.size);
    uint8_t push[12] = {};
    put_u16(push + 0, static_cast<uint16_t>(static_cast<int16_t>(-1000)));
    put_u16(push + 2, 60000);
    push[4] = static_cast<uint8_t>(static_cast<int8_t>(-5));
    push[5] = 250;
    put_u16(push + 6, f16_from_f32(1.5f));
    put_u16(push + 8, static_cast<uint16_t>(static_cast<int16_t>(12345)));
    const bool dispatched = run_dispatch(ctx, p, {}, push, sizeof push);
    EXPECT(dispatched, "push constant kernel dispatched");
    const uint32_t* got = static_cast<const uint32_t*>(out.mapped);
    const int32_t acc = -1000 + 60000 - 5 + 250 + 12345;
    bool exact = true;
    for (uint32_t lane = 0; lane < 32; ++lane) {
        const uint32_t want[6] = {
            static_cast<uint32_t>(acc) + lane,
            static_cast<uint32_t>(static_cast<int32_t>(-1000)),
            60000u,
            static_cast<uint32_t>(static_cast<int32_t>(-5)) |
                (250u << 8),
            static_cast<uint32_t>(f16_from_f32(1.5f)),
            12345u};
        for (int c = 0; c < 6; ++c)
            if (got[lane * 6 + c] != want[c]) {
                if (exact)
                    std::fprintf(stderr,
                                 "FAIL: push lane %u[%d] got %#x want %#x\n",
                                 lane, c, got[lane * 6 + c], want[c]);
                exact = false;
            }
    }
    EXPECT(exact, "8/16-bit push constant results exact");
    if (dump) dump_bytes(dump, out.mapped, out.size);
    if (exact)
        std::printf("push residual: 8/16-bit/f16-bits push constants exact\n");
    destroy_buffer(ctx, &out);
    destroy_pipeline(ctx, &p);

    // storageInputOutput16 is now accepted at device creation (graphics
    // stage-I/O execution coverage lives in test_io16).
    {
        VkPhysicalDevice16BitStorageFeatures s16{};
        s16.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;
        s16.storageBuffer16BitAccess = VK_TRUE;
        s16.uniformAndStorageBuffer16BitAccess = VK_TRUE;
        s16.storagePushConstant16 = VK_TRUE;
        s16.storageInputOutput16 = VK_TRUE;
        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.features.shaderInt16 = VK_TRUE;
        f2.pNext = &s16;
        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.enabledExtensionCount =
            static_cast<uint32_t>(sizeof(kExtensions) / sizeof(kExtensions[0]));
        dci.ppEnabledExtensionNames = kExtensions;
        dci.pNext = &f2;
        VkDevice dev = VK_NULL_HANDLE;
        const VkResult r = vkCreateDevice(ctx.phys, &dci, nullptr, &dev);
        EXPECT(r == VK_SUCCESS,
               "storageInputOutput16 accepted at device creation");
        if (dev) vkDestroyDevice(dev, nullptr);
        if (r == VK_SUCCESS)
            std::printf("feature: storageInputOutput16 accepted\n");
    }
    return dispatched && exact;
}

// ---- push constant range coverage and stage flags -----------------------
bool test_push_constant_validation(Ctx& ctx) {
    const std::string dir = AURORA_SPV_DIR;
    VkDescriptorSetLayoutBinding bind{};
    bind.binding = 0;
    bind.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    bind.descriptorCount = 1;
    bind.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    VkDescriptorSetLayoutCreateInfo sli{};
    sli.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    sli.bindingCount = 1;
    sli.pBindings = &bind;
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorSetLayout(ctx.device, &sli, nullptr, &dsl));

    std::vector<uint8_t> spv = read_file(dir + "/push_constants.spv");
    if (spv.empty()) {
        std::fprintf(stderr, "FAIL: cannot read push_constants.spv\n");
        vkDestroyDescriptorSetLayout(ctx.device, dsl, nullptr);
        return false;
    }
    VkShaderModuleCreateInfo smi{};
    smi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smi.codeSize = spv.size();
    smi.pCode = reinterpret_cast<const uint32_t*>(spv.data());
    VkShaderModule module = VK_NULL_HANDLE;
    VK_CHECK(vkCreateShaderModule(ctx.device, &smi, nullptr, &module));

    auto make_layout = [&](const VkPushConstantRange* ranges,
                           uint32_t count, VkPipelineLayout* out) {
        VkPipelineLayoutCreateInfo pli{};
        pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        pli.setLayoutCount = 1;
        pli.pSetLayouts = &dsl;
        pli.pushConstantRangeCount = count;
        pli.pPushConstantRanges = ranges;
        return vkCreatePipelineLayout(ctx.device, &pli, nullptr, out);
    };
    auto make_pipeline = [&](VkPipelineLayout layout, VkResult* result) {
        VkComputePipelineCreateInfo cpi{};
        cpi.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpi.stage.sType =
            VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpi.stage.module = module;
        cpi.stage.pName = "main";
        cpi.layout = layout;
        VkPipeline pipe = VK_NULL_HANDLE;
        *result = vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1, &cpi,
                                           nullptr, &pipe);
        return pipe;
    };

    // Missing tail, shifted window and wrong stage all fail loudly.
    {
        VkPushConstantRange short_range{VK_SHADER_STAGE_COMPUTE_BIT, 0, 8};
        VkPipelineLayout l = VK_NULL_HANDLE;
        VK_CHECK(make_layout(&short_range, 1, &l));
        VkResult r = VK_SUCCESS;
        VkPipeline p = make_pipeline(l, &r);
        EXPECT(r == VK_ERROR_FEATURE_NOT_PRESENT,
               "compute pipeline rejects layout missing accessed push tail");
        if (p) vkDestroyPipeline(ctx.device, p, nullptr);
        vkDestroyPipelineLayout(ctx.device, l, nullptr);
    }
    {
        VkPushConstantRange shifted{VK_SHADER_STAGE_COMPUTE_BIT, 4, 12};
        VkPipelineLayout l = VK_NULL_HANDLE;
        VK_CHECK(make_layout(&shifted, 1, &l));
        VkResult r = VK_SUCCESS;
        VkPipeline p = make_pipeline(l, &r);
        EXPECT(r == VK_ERROR_FEATURE_NOT_PRESENT,
               "compute pipeline rejects layout not covering offset 0");
        if (p) vkDestroyPipeline(ctx.device, p, nullptr);
        vkDestroyPipelineLayout(ctx.device, l, nullptr);
    }
    {
        VkPushConstantRange wrong_stage{VK_SHADER_STAGE_FRAGMENT_BIT, 0, 12};
        VkPipelineLayout l = VK_NULL_HANDLE;
        VK_CHECK(make_layout(&wrong_stage, 1, &l));
        VkResult r = VK_SUCCESS;
        VkPipeline p = make_pipeline(l, &r);
        EXPECT(r == VK_ERROR_FEATURE_NOT_PRESENT,
               "compute pipeline rejects fragment-only push range");
        if (p) vkDestroyPipeline(ctx.device, p, nullptr);
        vkDestroyPipelineLayout(ctx.device, l, nullptr);
    }

    // Two disjoint compute ranges covering [0, 12) are accepted and the
    // runtime updates split across them exact; incompatible vkCmdPushConstants
    // stage masks/coverage are rejected without overwriting prior values.
    VkPushConstantRange split[2] = {
        {VK_SHADER_STAGE_COMPUTE_BIT, 0, 4},
        {VK_SHADER_STAGE_COMPUTE_BIT, 4, 8}};
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VK_CHECK(make_layout(split, 2, &layout));
    VkResult pres = VK_SUCCESS;
    VkPipeline pipeline = make_pipeline(layout, &pres);
    EXPECT(pres == VK_SUCCESS && pipeline != VK_NULL_HANDLE,
           "disjoint compute push ranges cover shader accesses");

    Pipe p{};
    p.set_layout = dsl;
    p.layout = layout;
    p.pipeline = pipeline;
    VkDescriptorPoolSize psz{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1};
    VkDescriptorPoolCreateInfo dpi{};
    dpi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpi.maxSets = 1;
    dpi.poolSizeCount = 1;
    dpi.pPoolSizes = &psz;
    VK_CHECK(vkCreateDescriptorPool(ctx.device, &dpi, nullptr, &p.pool));
    VkDescriptorSetAllocateInfo dai{};
    dai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dai.descriptorPool = p.pool;
    dai.descriptorSetCount = 1;
    dai.pSetLayouts = &dsl;
    VK_CHECK(vkAllocateDescriptorSets(ctx.device, &dai, &p.set));
    Buffer out{};
    if (!make_buffer(ctx, 32 * 6 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                     &out))
        return false;
    write_buffer(ctx, p, 0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, out.buffer, 0,
                 out.size);

    uint8_t push[12] = {};
    put_u16(push + 0, static_cast<uint16_t>(static_cast<int16_t>(-1000)));
    put_u16(push + 2, 60000);
    push[4] = static_cast<uint8_t>(static_cast<int8_t>(-5));
    push[5] = 250;
    put_u16(push + 6, f16_from_f32(1.5f));
    put_u16(push + 8, static_cast<uint16_t>(static_cast<int16_t>(12345)));
    uint8_t garbage[16];
    for (uint8_t& b : garbage) b = 0x5A;

    const VkCommandBufferBeginInfo bi{
        VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bool dispatched = vkResetCommandBuffer(ctx.cb, 0) == VK_SUCCESS &&
                      vkBeginCommandBuffer(ctx.cb, &bi) == VK_SUCCESS;
    if (dispatched) {
        vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
        vkCmdBindDescriptorSets(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                p.layout, 0, 1, &p.set, 0, nullptr);
        vkCmdPushConstants(ctx.cb, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4,
                           push);
        vkCmdPushConstants(ctx.cb, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 4, 8,
                           push + 4);
        // Wrong stage and out-of-coverage ranges must be ignored.
        vkCmdPushConstants(ctx.cb, p.layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, 4,
                           garbage);
        vkCmdPushConstants(ctx.cb, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 8, 8,
                           garbage);
        vkCmdPushConstants(ctx.cb, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                           16, garbage);
        vkCmdPushConstants(ctx.cb, p.layout, VK_SHADER_STAGE_ALL, 0, 4,
                           garbage);
        vkCmdDispatch(ctx.cb, 1, 1, 1);
        dispatched = vkEndCommandBuffer(ctx.cb) == VK_SUCCESS;
    }
    bool exact = dispatched && commit_sync(ctx);
    EXPECT(exact, "split-range push constant dispatch succeeds");
    if (exact) {
        const uint32_t* got = static_cast<const uint32_t*>(out.mapped);
        const int32_t acc = -1000 + 60000 - 5 + 250 + 12345;
        for (uint32_t lane = 0; lane < 32; ++lane) {
            const uint32_t want[6] = {
                static_cast<uint32_t>(acc) + lane,
                static_cast<uint32_t>(static_cast<int32_t>(-1000)),
                60000u,
                static_cast<uint32_t>(static_cast<int32_t>(-5)) |
                    (250u << 8),
                static_cast<uint32_t>(f16_from_f32(1.5f)),
                12345u};
            for (int c = 0; c < 6; ++c)
                if (got[lane * 6 + c] != want[c]) exact = false;
        }
        EXPECT(exact,
               "invalid push constant stage/range calls did not overwrite");
    }
    destroy_buffer(ctx, &out);
    vkDestroyDescriptorPool(ctx.device, p.pool, nullptr);
    if (pipeline) vkDestroyPipeline(ctx.device, pipeline, nullptr);
    vkDestroyPipelineLayout(ctx.device, layout, nullptr);
    vkDestroyShaderModule(ctx.device, module, nullptr);
    vkDestroyDescriptorSetLayout(ctx.device, dsl, nullptr);
    return exact;
}

// ---- R4 subgroup extended types -----------------------------------------
bool test_subgroup(Ctx& ctx, std::vector<uint8_t>* dump) {
    const std::string dir = AURORA_SPV_DIR;
    Pipe p;
    if (!create_pipeline(ctx, dir + "/subgroup_ext16.spv",
                         {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}, 0, true, &p))
        return false;
    Buffer b;
    if (!make_buffer(ctx, 4096, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &b))
        return false;
    uint8_t* raw = static_cast<uint8_t*>(b.mapped);
    int16_t s16[32];
    uint16_t u16[32];
    int8_t s8[32];
    uint8_t u8[32];
    for (uint32_t l = 0; l < 32; ++l) {
        s16[l] = static_cast<int16_t>(static_cast<int>(l) * 37 - 500);
        u16[l] = static_cast<uint16_t>(l * 100u + 1u);
        s8[l] = static_cast<int8_t>(static_cast<int>(l) * 7 - 100);
        u8[l] = static_cast<uint8_t>(l * 5u + 3u);
        put_u16(raw + 2048 + 2 * l, static_cast<uint16_t>(s16[l]));
        put_u16(raw + 2112 + 2 * l, u16[l]);
        raw[2176 + l] = static_cast<uint8_t>(s8[l]);
        raw[2208 + l] = u8[l];
    }
    write_buffer(ctx, p, 0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, b.buffer, 0,
                 b.size);
    const bool dispatched = run_dispatch(ctx, p);
    EXPECT(dispatched, "subgroup_ext16 kernel dispatched");
    int sum_s16 = 0, sum_u16 = 0, sum_s8 = 0, sum_u8 = 0;
    int min_s16 = 32767, max_u16 = 0, min_s8 = 127, max_u8 = 0;
    for (int l = 0; l < 32; ++l) {
        sum_s16 += s16[l];
        sum_u16 = (sum_u16 + u16[l]) & 0xFFFF;
        sum_s8 += s8[l];
        sum_u8 = (sum_u8 + u8[l]) & 0xFF;
        min_s16 = std::min(min_s16, static_cast<int>(s16[l]));
        max_u16 = std::max(max_u16, static_cast<int>(u16[l]));
        min_s8 = std::min(min_s8, static_cast<int>(s8[l]));
        max_u8 = std::max(max_u8, static_cast<int>(u8[l]));
    }
    auto norm16s = [](int v) -> uint32_t {
        return static_cast<uint32_t>(
            static_cast<int32_t>(static_cast<int16_t>(v & 0xFFFF)));
    };
    auto norm8s = [](int v) -> uint32_t {
        return static_cast<uint32_t>(
            static_cast<int32_t>(static_cast<int8_t>(v & 0xFF)));
    };
    const uint32_t* got = static_cast<const uint32_t*>(b.mapped);
    bool exact = true;
    for (uint32_t l = 0; l < 32; ++l) {
        const uint32_t want[12] = {
            norm16s(sum_s16), static_cast<uint32_t>(sum_u16),
            norm16s(min_s16), static_cast<uint32_t>(max_u16),
            norm8s(sum_s8), static_cast<uint32_t>(sum_u8),
            norm8s(min_s8), static_cast<uint32_t>(max_u8),
            static_cast<uint32_t>(static_cast<int32_t>(s16[0])),
            u16[5], norm8s(s8[l ^ 3]),
            static_cast<uint32_t>(u8[(l & ~3u) | 1u])};
        for (int k = 0; k < 12; ++k)
            if (got[k * 32 + l] != want[k]) {
                if (exact)
                    std::fprintf(stderr,
                                 "FAIL: subgroup lane %u out[%d] got %#x "
                                 "want %#x\n",
                                 l, k, got[k * 32 + l], want[k]);
                exact = false;
            }
    }
    EXPECT(exact, "16/8-bit subgroup extended types exact");
    if (dump) dump_bytes(dump, b.mapped, 12 * 32 * 4);
    if (exact)
        std::printf("subgroup residual: 8/16-bit extended types exact\n");
    destroy_buffer(ctx, &b);
    destroy_pipeline(ctx, &p);

    Pipe bad;
    if (!create_pipeline(ctx, dir + "/subgroup_bad_f64.spv",
                         {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}, 0, false, &bad,
                         "subgroup negative: Float64 forms rejected"))
        return false;
    destroy_pipeline(ctx, &bad);
    if (!create_pipeline(ctx, dir + "/subgroup_clustered.spv",
                         {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}, 0, false, &bad,
                         "subgroup negative: clustered forms rejected"))
        return false;
    destroy_pipeline(ctx, &bad);
    return dispatched && exact;
}

// ---- R5 OpSpecConstantOp -------------------------------------------------
bool test_spec_constants(Ctx& ctx, std::vector<uint8_t>* dump) {
    const std::string dir = AURORA_SPV_DIR;
    Pipe p;
    if (!create_pipeline(ctx, dir + "/spec_const_op.spv",
                         {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}, 0, true, &p))
        return false;
    Buffer out;
    if (!make_buffer(ctx, 32 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &out))
        return false;
    write_buffer(ctx, p, 0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, out.buffer, 0,
                 out.size);
    const bool dispatched = run_dispatch(ctx, p);
    EXPECT(dispatched, "spec constant kernel dispatched");
    const uint32_t* got = static_cast<const uint32_t*>(out.mapped);
    const uint32_t K = 4, SHIFT = 2, M = (K * 3u + 1u) << SHIFT;
    const uint32_t N = K > 2u ? M : 7u;
    bool exact = true;
    for (uint32_t i = 0; i < 32; ++i) {
        const uint32_t want = (i + M) ^ N;
        if (got[i] != want) {
            if (exact)
                std::fprintf(stderr,
                             "FAIL: spec_const[%u] got %u want %u\n", i,
                             got[i], want);
            exact = false;
        }
    }
    EXPECT(exact, "OpSpecConstantOp defaults exact");
    if (dump) dump_bytes(dump, out.mapped, out.size);
    if (exact)
        std::printf("spec residual: OpSpecConstantOp defaults exact\n");
    destroy_buffer(ctx, &out);
    destroy_pipeline(ctx, &p);

    Pipe bad;
    if (!create_pipeline(ctx, dir + "/spec_bad.spv",
                         {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}, 0, false, &bad,
                         "spec negative: unsupported float OpSpecConstantOp "
                         "rejected"))
        return false;
    if (!create_pipeline(ctx, dir + "/uniform_write.spv",
                         {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER}, 0, false, &bad,
                         "uniform negative: read-only store rejected"))
        return false;
    destroy_pipeline(ctx, &bad);
    if (!create_pipeline(ctx, dir + "/uniform_no_block.spv",
                         {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER}, 0, false, &bad,
                         "uniform negative: missing Block decoration "
                         "rejected"))
        return false;
    destroy_pipeline(ctx, &bad);
    return dispatched && exact;
}

bool check_feature_matrix(Ctx& ctx) {
    uint32_t n = 0;
    VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                  nullptr));
    std::vector<VkExtensionProperties> exts(n);
    VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                  exts.data()));
    auto has = [&](const char* name) {
        for (const auto& e : exts)
            if (std::strcmp(e.extensionName, name) == 0) return true;
        return false;
    };
    EXPECT(has("VK_KHR_shader_subgroup_extended_types"),
           "VK_KHR_shader_subgroup_extended_types advertised");
    EXPECT(has("VK_EXT_shader_atomic_float") &&
               has("VK_EXT_shader_atomic_float2"),
           "VK_EXT_shader_atomic_float/2 bounded float32 atomics advertised");
    VkPhysicalDevice16BitStorageFeatures s16{};
    s16.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;
    VkPhysicalDevice8BitStorageFeatures s8{};
    s8.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES;
    VkPhysicalDeviceShaderSubgroupExtendedTypesFeatures subsg{};
    subsg.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_EXTENDED_TYPES_FEATURES;
    VkPhysicalDeviceVulkan12Features v12{};
    v12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    s16.pNext = &s8;
    s8.pNext = &subsg;
    subsg.pNext = &v12;
    VkPhysicalDeviceFeatures2 f2{};
    f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    f2.pNext = &s16;
    vkGetPhysicalDeviceFeatures2(ctx.phys, &f2);
    EXPECT(s16.storagePushConstant16 == VK_TRUE,
           "storagePushConstant16 advertised");
    EXPECT(s16.storageInputOutput16 == VK_TRUE,
           "storageInputOutput16 advertised");
    EXPECT(s8.storagePushConstant8 == VK_TRUE,
           "storagePushConstant8 advertised");
    EXPECT(subsg.shaderSubgroupExtendedTypes == VK_TRUE &&
               v12.shaderSubgroupExtendedTypes == VK_TRUE,
           "shaderSubgroupExtendedTypes advertised");
    EXPECT(f2.features.shaderInt16 == VK_TRUE,
           "shaderInt16 still advertised");
    uint32_t mm2_ver = 0;
    for (const auto& e : exts)
        if (std::strcmp(e.extensionName, "VK_KHR_map_memory2") == 0)
            mm2_ver = e.specVersion;
    EXPECT(mm2_ver == 1, "VK_KHR_map_memory2 advertised at spec version 1");
    return g_failures == 0;
}

}  // namespace

int main() {
    EXPECT(aurora_icd_live_objects() == 0, "ICD starts with live objects");
    Ctx ctx;
    if (!ctx.init(false, false)) {
        std::fprintf(stderr, "test_g5_residual: base setup failed\n");
        return 1;
    }
    check_feature_matrix(ctx);
    std::vector<uint8_t> dump;
    const bool ok1 = test_uniform_blocks(ctx, &dump);
    const bool ok2 = test_storage_formats(ctx, &dump);
    const bool ok3 = test_push_constants(ctx, &dump);
    const bool ok3b = test_push_constant_validation(ctx);
    const bool ok4 = test_subgroup(ctx, &dump);
    const bool ok5 = test_spec_constants(ctx, &dump);
    ctx.destroy();

    bool okr = true;
    {
        Ctx r1;
        if (r1.init(true, false)) {
            uint32_t words1[128];
            const bool ok = run_uniform_robust(r1, false, words1);
            EXPECT(ok, "uniform robustBufferAccess dispatch");
            if (ok) dump_bytes(&dump, words1, sizeof words1);
            okr = ok && okr;
            r1.destroy();
        } else {
            okr = false;
        }
        Ctx r2;
        if (r2.init(true, true)) {
            uint32_t words2[128];
            const bool ok = run_uniform_robust(r2, true, words2);
            EXPECT(ok, "uniform robustBufferAccess2 dispatch");
            if (ok) dump_bytes(&dump, words2, sizeof words2);
            okr = ok && okr;
            r2.destroy();
        } else {
            okr = false;
        }
    }
    EXPECT(okr, "dedicated robust1/robust2 contexts exact");
    if (okr)
        std::printf("uniform residual: robust1 all-or-nothing and robust2 "
                    "component guards exact\n");
    EXPECT(ok1 && ok2 && ok3 && ok3b && ok4 && ok5,
           "all G5 residual slices passed");
    EXPECT(aurora_icd_live_objects() == 0, "ICD leaves no live objects");
    if (const char* path = std::getenv("AURORA_G5_RESIDUAL_DUMP")) {
        std::ofstream f(path, std::ios::binary);
        if (f)
            f.write(reinterpret_cast<const char*>(dump.data()),
                    static_cast<std::streamsize>(dump.size()));
    }
    if (g_failures) {
        std::fprintf(stderr, "test_g5_residual: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_g5_residual: PASS%s (dump %zu bytes)\n",
                ctx.sim ? " (RTL backend)" : "", dump.size());
    return 0;
}
