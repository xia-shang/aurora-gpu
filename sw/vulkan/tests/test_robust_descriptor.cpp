// G5.4 robust buffer access, null descriptors and image descriptor arrays.
//
// Linked directly against libvulkan_aurora.so so the same binary runs on the
// host RefBackend and (via run_robust_descriptor_rtl.sh) the Verilator
// SimBackend.  Covers:
//   * robustBufferAccess storage-buffer array dynamic indexing with scalar,
//     128-bit vector and 32-bit atomic accesses, out-of-range loads returning
//     zero, out-of-range writes/atomics discarded, and null descriptors;
//   * sampled/storage image descriptor arrays with dynamic uniform sampled
//     indexing, per-lane non-uniform storage-image indexing, partial binding,
//     variable descriptor count, update-after-bind and null image descriptors;
//   * exact byte/word output checks on both backends.
#include <vulkan/vulkan.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "spirv_patch.hpp"

extern "C" int aurora_icd_live_objects(void);

namespace {

int g_failures = 0;
std::vector<uint32_t> g_dump;

void dump_words(const void* p, size_t count) {
    const uint32_t* w = static_cast<const uint32_t*>(p);
    for (size_t i = 0; i < count; ++i) g_dump.push_back(w[i]);
}
void dump_bytes(const std::vector<uint8_t>& b) {
    const size_t n = b.size() / 4;
    const uint32_t* w = reinterpret_cast<const uint32_t*>(b.data());
    for (size_t i = 0; i < n; ++i) g_dump.push_back(w[i]);
}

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

struct Ctx {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cb = VK_NULL_HANDLE;
    bool sim = false;
    bool image_robust_ext = false;

    bool init(bool enable_robust2 = false,
              bool enable_image_robustness = false) {
        EXPECT(aurora_icd_live_objects() == 0, "ICD starts with live objects");
        const char* backend = std::getenv("AURORA_VK_BACKEND");
        sim = backend && std::strcmp(backend, "sim") == 0;
        image_robust_ext = enable_image_robustness;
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

        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        f2.features.robustBufferAccess = VK_TRUE;
        f2.features.shaderStorageBufferArrayDynamicIndexing = VK_TRUE;
        f2.features.shaderSampledImageArrayDynamicIndexing = VK_TRUE;
        f2.features.shaderStorageImageArrayDynamicIndexing = VK_TRUE;
        f2.features.shaderInt64 = VK_TRUE;
        VkPhysicalDeviceDescriptorIndexingFeatures di{};
        di.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES;
        di.shaderStorageBufferArrayNonUniformIndexing = VK_TRUE;
        di.shaderStorageImageArrayNonUniformIndexing = VK_TRUE;
        di.descriptorBindingStorageBufferUpdateAfterBind = VK_TRUE;
        di.descriptorBindingSampledImageUpdateAfterBind = VK_TRUE;
        di.descriptorBindingStorageImageUpdateAfterBind = VK_TRUE;
        di.descriptorBindingPartiallyBound = VK_TRUE;
        di.descriptorBindingVariableDescriptorCount = VK_TRUE;
        VkPhysicalDeviceRobustness2FeaturesEXT rob2{};
        rob2.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ROBUSTNESS_2_FEATURES_EXT;
        rob2.nullDescriptor = VK_TRUE;
        if (enable_robust2) {
            rob2.robustBufferAccess2 = VK_TRUE;
            rob2.robustImageAccess2 = VK_TRUE;
        }
        VkPhysicalDeviceImageRobustnessFeaturesEXT ir{};
        ir.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_ROBUSTNESS_FEATURES_EXT;
        ir.robustImageAccess =
            enable_image_robustness ? VK_TRUE : VK_FALSE;
        VkPhysicalDeviceMemoryPriorityFeaturesEXT mp{};
        mp.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PRIORITY_FEATURES_EXT;
        mp.memoryPriority = VK_TRUE;
        f2.pNext = &di;
        di.pNext = &rob2;
        rob2.pNext = &mp;
        if (enable_image_robustness) mp.pNext = &ir;

        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = 0;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        const char* exts[4] = {"VK_EXT_descriptor_indexing",
                               "VK_EXT_robustness2",
                               "VK_EXT_memory_priority",
                               "VK_EXT_image_robustness"};
        uint32_t ext_count = 3;
        if (enable_image_robustness)
            exts[ext_count++] = "VK_EXT_image_robustness";
        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.enabledExtensionCount = ext_count;
        dci.ppEnabledExtensionNames = exts;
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
    VkMemoryPriorityAllocateInfoEXT pri{};
    pri.sType = VK_STRUCTURE_TYPE_MEMORY_PRIORITY_ALLOCATE_INFO_EXT;
    pri.priority = 0.75f;
    VkMemoryAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.pNext = &pri;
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
    if (b->mapped) vkUnmapMemory(ctx.device, b->memory);
    if (b->buffer) vkDestroyBuffer(ctx.device, b->buffer, nullptr);
    if (b->memory) vkFreeMemory(ctx.device, b->memory, nullptr);
    *b = Buffer{};
}

struct Image {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
};

VkResult create_image(Ctx& ctx, uint32_t w, uint32_t h, VkFormat format,
                      VkImageUsageFlags usage, Image* out) {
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
    ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkResult r = vkCreateImage(ctx.device, &ii, nullptr, &out->image);
    if (r != VK_SUCCESS) return r;
    VkMemoryRequirements req{};
    vkGetImageMemoryRequirements(ctx.device, out->image, &req);
    VkMemoryPriorityAllocateInfoEXT pri{};
    pri.sType = VK_STRUCTURE_TYPE_MEMORY_PRIORITY_ALLOCATE_INFO_EXT;
    pri.priority = 0.25f;
    VkMemoryAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.pNext = &pri;
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = 0;
    r = vkAllocateMemory(ctx.device, &ai, nullptr, &out->memory);
    if (r != VK_SUCCESS) return r;
    r = vkBindImageMemory(ctx.device, out->image, out->memory, 0);
    if (r != VK_SUCCESS) return r;
    VkImageViewCreateInfo vi{};
    vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    vi.image = out->image;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = format;
    vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    return vkCreateImageView(ctx.device, &vi, nullptr, &out->view);
}

void destroy_image(Ctx& ctx, Image* img) {
    if (img->view) vkDestroyImageView(ctx.device, img->view, nullptr);
    if (img->image) vkDestroyImage(ctx.device, img->image, nullptr);
    if (img->memory) vkFreeMemory(ctx.device, img->memory, nullptr);
    *img = Image{};
}

void barrier(Ctx& ctx, VkImage image, VkImageLayout from, VkImageLayout to,
             VkAccessFlags src, VkAccessFlags dst) {
    VkImageMemoryBarrier b{};
    b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.oldLayout = from;
    b.newLayout = to;
    b.srcAccessMask = src;
    b.dstAccessMask = dst;
    b.image = image;
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdPipelineBarrier(ctx.cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr,
                         0, nullptr, 1, &b);
}

bool submit(Ctx& ctx) {
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &ctx.cb;
    if (vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE) != VK_SUCCESS)
        return false;
    return vkQueueWaitIdle(ctx.queue) == VK_SUCCESS;
}

bool upload_image(Ctx& ctx, Image* img, const std::vector<uint8_t>& bytes) {
    Buffer up{};
    if (!make_buffer(ctx, bytes.size(), VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                     &up))
        return false;
    std::memcpy(up.mapped, bytes.data(), bytes.size());
    if (vkResetCommandBuffer(ctx.cb, 0) != VK_SUCCESS) return false;
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    if (vkBeginCommandBuffer(ctx.cb, &bi) != VK_SUCCESS) return false;
    barrier(ctx, img->image, VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0,
            VK_ACCESS_TRANSFER_WRITE_BIT);
    VkBufferImageCopy region{};
    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.imageExtent = {8, 8, 1};
    vkCmdCopyBufferToImage(ctx.cb, up.buffer, img->image,
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
    barrier(ctx, img->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    bool ok = vkEndCommandBuffer(ctx.cb) == VK_SUCCESS && submit(ctx);
    destroy_buffer(ctx, &up);
    return ok;
}

bool readback_image(Ctx& ctx, Image* img, std::vector<uint8_t>* bytes) {
    Buffer rb{};
    if (!make_buffer(ctx, bytes->size(), VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                     &rb))
        return false;
    if (vkResetCommandBuffer(ctx.cb, 0) != VK_SUCCESS) return false;
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    if (vkBeginCommandBuffer(ctx.cb, &bi) != VK_SUCCESS) return false;
    barrier(ctx, img->image, VK_IMAGE_LAYOUT_GENERAL,
            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_ACCESS_SHADER_WRITE_BIT,
            VK_ACCESS_TRANSFER_READ_BIT);
    VkBufferImageCopy region{};
    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.imageExtent = {8, 8, 1};
    vkCmdCopyImageToBuffer(ctx.cb, img->image,
                           VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb.buffer, 1,
                           &region);
    bool ok = vkEndCommandBuffer(ctx.cb) == VK_SUCCESS && submit(ctx);
    if (ok) std::memcpy(bytes->data(), rb.mapped, bytes->size());
    destroy_buffer(ctx, &rb);
    // Restore GENERAL so the image matches the descriptor layout if reused.
    if (ok) {
        if (vkResetCommandBuffer(ctx.cb, 0) != VK_SUCCESS) return false;
        if (vkBeginCommandBuffer(ctx.cb, &bi) != VK_SUCCESS) return false;
        barrier(ctx, img->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_TRANSFER_READ_BIT,
                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        if (vkEndCommandBuffer(ctx.cb) != VK_SUCCESS) return false;
        ok = submit(ctx);
    }
    return ok;
}

std::vector<uint8_t> pattern(uint8_t seed) {
    std::vector<uint8_t> out(8 * 8 * 4);
    for (uint32_t y = 0; y < 8; ++y)
        for (uint32_t x = 0; x < 8; ++x)
            for (uint32_t c = 0; c < 4; ++c)
                out[(y * 8 + x) * 4 + c] =
                    static_cast<uint8_t>((seed + 17 * x + 29 * y + 7 * c) &
                                         0xFF);
    return out;
}

uint32_t pixel_byte(const std::vector<uint8_t>& pat, uint32_t x, uint32_t y,
                    uint32_t c) {
    return pat[(y * 8 + x) * 4 + c];
}

bool float_close(float a, float b, float eps = 1e-6f) {
    return std::fabs(a - b) <= eps;
}

bool create_compute_pipeline_blob(Ctx& ctx, VkDescriptorSetLayout set_layout,
                                  VkPipelineLayout* layout,
                                  VkPipeline* pipeline,
                                  const std::vector<uint8_t>& spv,
                                  const std::string& label,
                                  uint32_t push_size = 0) {
    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, push_size};
    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &set_layout;
    pli.pushConstantRangeCount = push_size ? 1u : 0u;
    pli.pPushConstantRanges = push_size ? &pcr : nullptr;
    VK_CHECK(vkCreatePipelineLayout(ctx.device, &pli, nullptr, layout));
    if (spv.empty()) {
        std::fprintf(stderr, "FAIL: %s is empty\n", label.c_str());
        return false;
    }
    VkShaderModuleCreateInfo smi{};
    smi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smi.codeSize = spv.size();
    smi.pCode = reinterpret_cast<const uint32_t*>(spv.data());
    VkShaderModule module = VK_NULL_HANDLE;
    VK_CHECK(vkCreateShaderModule(ctx.device, &smi, nullptr, &module));
    VkComputePipelineCreateInfo cpi{};
    cpi.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpi.stage.module = module;
    cpi.stage.pName = "main";
    cpi.layout = *layout;
    VkResult r = vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1, &cpi,
                                          nullptr, pipeline);
    vkDestroyShaderModule(ctx.device, module, nullptr);
    if (r != VK_SUCCESS) {
        std::fprintf(stderr, "FAIL: pipeline '%s' rejected (%d)\n",
                     label.c_str(), static_cast<int>(r));
        return false;
    }
    return true;
}

bool create_compute_pipeline(Ctx& ctx, VkDescriptorSetLayout set_layout,
                             VkPipelineLayout* layout, VkPipeline* pipeline,
                             const std::string& spv_path,
                             uint32_t push_size = 0) {
    std::vector<uint8_t> spv = read_file(spv_path);
    if (spv.empty()) {
        std::fprintf(stderr, "FAIL: cannot read %s\n", spv_path.c_str());
        return false;
    }
    return create_compute_pipeline_blob(ctx, set_layout, layout, pipeline,
                                        spv, spv_path, push_size);
}

bool create_pool(Ctx& ctx, VkDescriptorPool* pool) {
    VkDescriptorPoolSize sizes[] = {
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 32},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 8},
        {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 8},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 16},
    };
    VkDescriptorPoolCreateInfo pi{};
    pi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    pi.flags = VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT;
    pi.maxSets = 4;
    pi.poolSizeCount = 4;
    pi.pPoolSizes = sizes;
    VK_CHECK(vkCreateDescriptorPool(ctx.device, &pi, nullptr, pool));
    return true;
}

bool create_sampler(Ctx& ctx, VkSampler* out) {
    VkSamplerCreateInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    si.magFilter = VK_FILTER_NEAREST;
    si.minFilter = VK_FILTER_NEAREST;
    si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    si.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    si.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    si.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    si.borderColor = VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
    si.maxLod = 0.0f;
    VK_CHECK(vkCreateSampler(ctx.device, &si, nullptr, out));
    return true;
}

bool test_robust_buffer(Ctx& ctx) {
    const std::string spv =
        std::string(AURORA_SPV_DIR) + "/robust_descriptor.spv";
    VkDescriptorSetLayoutBinding binds[3]{};
    binds[0].binding = 0;
    binds[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    binds[0].descriptorCount = 2;
    binds[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    binds[1].binding = 1;
    binds[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    binds[1].descriptorCount = 1;
    binds[1].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    binds[2].binding = 2;
    binds[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    binds[2].descriptorCount = 1;
    binds[2].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    VkDescriptorBindingFlags flags[3] = {
        VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT |
            VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT,
        0, 0};
    VkDescriptorSetLayoutBindingFlagsCreateInfo fi{};
    fi.sType =
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO;
    fi.bindingCount = 3;
    fi.pBindingFlags = flags;
    VkDescriptorSetLayoutCreateInfo sli{};
    sli.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    sli.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT;
    sli.bindingCount = 3;
    sli.pBindings = binds;
    sli.pNext = &fi;
    VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorSetLayout(ctx.device, &sli, nullptr,
                                         &set_layout));
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    bool ok = create_compute_pipeline(ctx, set_layout, &layout, &pipeline,
                                      spv, 12);
    VkDescriptorPool pool = VK_NULL_HANDLE;
    ok = ok && create_pool(ctx, &pool);
    VkDescriptorSet set = VK_NULL_HANDLE;
    if (ok) {
        VkDescriptorSetAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ai.descriptorPool = pool;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &set_layout;
        ok = vkAllocateDescriptorSets(ctx.device, &ai, &set) == VK_SUCCESS;
    }
    Buffer bufs[3]{};
    ok = ok && make_buffer(ctx, 32, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                           &bufs[0]);
    ok = ok && make_buffer(ctx, 32, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                           &bufs[1]);
    ok = ok && make_buffer(ctx, 48, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                           &bufs[2]);
    if (!ok) {
        destroy_buffer(ctx, &bufs[0]);
        destroy_buffer(ctx, &bufs[1]);
        destroy_buffer(ctx, &bufs[2]);
        if (pool) vkDestroyDescriptorPool(ctx.device, pool, nullptr);
        if (pipeline) vkDestroyPipeline(ctx.device, pipeline, nullptr);
        if (layout) vkDestroyPipelineLayout(ctx.device, layout, nullptr);
        vkDestroyDescriptorSetLayout(ctx.device, set_layout, nullptr);
        return false;
    }
    uint32_t* b0 = static_cast<uint32_t*>(bufs[0].mapped);
    for (uint32_t i = 0; i < 8; ++i) b0[i] = 10 + i;
    uint32_t* vec = static_cast<uint32_t*>(bufs[1].mapped);
    for (uint32_t i = 0; i < 8; ++i) vec[i] = 100 + i;

    VkDescriptorBufferInfo bi[2]{};
    bi[0] = {bufs[0].buffer, 0, VK_WHOLE_SIZE};
    VkWriteDescriptorSet w[3]{};
    // Write element 0 and explicitly null element 1 of the partially-bound
    // array; the null update is legal under VK_EXT_robustness2 nullDescriptor.
    bi[1] = {VK_NULL_HANDLE, 0, VK_WHOLE_SIZE};
    w[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w[0].dstSet = set;
    w[0].dstBinding = 0;
    w[0].dstArrayElement = 0;
    w[0].descriptorCount = 2;
    w[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    w[0].pBufferInfo = bi;
    VkDescriptorBufferInfo bvec{bufs[1].buffer, 0, VK_WHOLE_SIZE};
    w[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w[1].dstSet = set;
    w[1].dstBinding = 1;
    w[1].descriptorCount = 1;
    w[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    w[1].pBufferInfo = &bvec;
    VkDescriptorBufferInfo bout{bufs[2].buffer, 0, VK_WHOLE_SIZE};
    w[2].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w[2].dstSet = set;
    w[2].dstBinding = 2;
    w[2].descriptorCount = 1;
    w[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    w[2].pBufferInfo = &bout;
    vkUpdateDescriptorSets(ctx.device, 3, w, 0, nullptr);

    auto record = [&](uint32_t idx, uint32_t off, uint32_t val) -> bool {
        if (vkResetCommandBuffer(ctx.cb, 0) != VK_SUCCESS) return false;
        VkCommandBufferBeginInfo begin{};
        begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        if (vkBeginCommandBuffer(ctx.cb, &begin) != VK_SUCCESS) return false;
        vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        vkCmdBindDescriptorSets(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                layout, 0, 1, &set, 0, nullptr);
        uint32_t push[3] = {idx, off, val};
        vkCmdPushConstants(ctx.cb, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                           sizeof push, push);
        vkCmdDispatch(ctx.cb, 1, 1, 1);
        return vkEndCommandBuffer(ctx.cb) == VK_SUCCESS;
    };
    auto dispatch = [&](uint32_t idx, uint32_t off, uint32_t val) -> bool {
        return record(idx, off, val) && submit(ctx);
    };

    uint32_t* out = static_cast<uint32_t*>(bufs[2].mapped);
    auto check_out = [&](const uint32_t expect[9], const char* label) {
        for (int i = 0; i < 9; ++i) {
            if (out[i] != expect[i]) {
                std::fprintf(stderr,
                             "  robust %s out[%d] = %u expected %u\n", label,
                             i, out[i], expect[i]);
                ++g_failures;
            }
        }
        dump_words(out, 12);
        dump_words(b0, 8);
        dump_words(vec, 8);
    };
    auto reset_out = [&]() { std::memset(out, 0, 48); };
    auto dispatch_and_check = [&](uint32_t idx, uint32_t off, uint32_t val,
                                  const uint32_t expect[9],
                                  const char* label) {
        reset_out();
        if (!dispatch(idx, off, val)) {
            EXPECT(false, label);
            return;
        }
        check_out(expect, label);
    };
    {
        const uint32_t expect[9] = {10, 100, 101, 102, 103, 10, 5, 6, 9};
        dispatch_and_check(0, 0, 5, expect, "in-range scalar/vector");
        EXPECT(b0[0] == 5, "in-range scalar store/atomic");
        EXPECT(vec[0] == 6 && vec[3] == 9, "in-range vector store");
    }
    {
        const uint32_t expect[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
        dispatch_and_check(0, 8, 7, expect, "oob scalar/vector");
        EXPECT(b0[0] == 5, "oob scalar write discarded");
        EXPECT(vec[0] == 6 && vec[3] == 9, "oob vector write discarded");
    }
    {
        const uint32_t expect[9] = {0, 6, 7, 8, 9, 0, 0, 8, 11};
        dispatch_and_check(1, 0, 7, expect, "null buffer descriptor");
        EXPECT(vec[0] == 8 && vec[3] == 11, "vector binding independent");
    }
    {
        const uint32_t expect[9] = {12, 0, 0, 0, 0, 12, 3, 0, 0};
        dispatch_and_check(0, 2, 3, expect, "oob vector");
        EXPECT(b0[2] == 3, "in-range scalar next to oob vector");
        EXPECT(vec[0] == 8 && vec[3] == 11, "oob vector store discarded");
    }
    {
        const uint32_t expect[9] = {11, 104, 105, 106, 107, 11, 1, 2, 5};
        dispatch_and_check(0, 1, 1, expect, "vector end boundary");
        EXPECT(b0[1] == 1, "scalar second element");
        EXPECT(vec[4] == 2 && vec[7] == 5, "vector second element");
    }
    // Explicit-null update through dstArrayElement=1 for element 1.
    {
        VkDescriptorBufferInfo nul{VK_NULL_HANDLE, 0, VK_WHOLE_SIZE};
        VkWriteDescriptorSet nw{};
        nw.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        nw.dstSet = set;
        nw.dstBinding = 0;
        nw.dstArrayElement = 1;
        nw.descriptorCount = 1;
        nw.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        nw.pBufferInfo = &nul;
        vkUpdateDescriptorSets(ctx.device, 1, &nw, 0, nullptr);
        const uint32_t expect[9] = {0, 8, 9, 10, 11, 0, 0, 10, 13};
        dispatch_and_check(1, 0, 9, expect, "explicit null element");
    }
    // Out-of-range descriptor-array index selects the zero base/range slot
    // and follows the same robust zero/discard policy.
    {
        const uint32_t expect[9] = {0, 10, 11, 12, 13, 0, 0, 6, 9};
        dispatch_and_check(2, 0, 5, expect, "oob descriptor array index");
    }
    // Update-after-bind: record the dispatch, then replace element 0 before
    // submission; the submit-time descriptor view sees the new buffer.
    {
        Buffer nb{};
        ok = make_buffer(ctx, 32, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &nb);
        if (ok) {
            uint32_t* p = static_cast<uint32_t*>(nb.mapped);
            for (uint32_t i = 0; i < 8; ++i) p[i] = 40 + i;
            const uint32_t expect[9] = {42, 0, 0, 0, 0, 42, 7, 0, 0};
            reset_out();
            if (!record(0, 2, 7)) {
                EXPECT(false, "update-after-bind record");
            } else {
                VkDescriptorBufferInfo nbi{nb.buffer, 0, VK_WHOLE_SIZE};
                VkWriteDescriptorSet uw{};
                uw.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                uw.dstSet = set;
                uw.dstBinding = 0;
                uw.dstArrayElement = 0;
                uw.descriptorCount = 1;
                uw.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                uw.pBufferInfo = &nbi;
                vkUpdateDescriptorSets(ctx.device, 1, &uw, 0, nullptr);
                if (!submit(ctx))
                    EXPECT(false, "update-after-bind submit");
                else
                    check_out(expect, "update-after-bind buffer");
            }
        }
        destroy_buffer(ctx, &nb);
    }
    destroy_buffer(ctx, &bufs[0]);
    destroy_buffer(ctx, &bufs[1]);
    destroy_buffer(ctx, &bufs[2]);
    if (pool) vkDestroyDescriptorPool(ctx.device, pool, nullptr);
    if (pipeline) vkDestroyPipeline(ctx.device, pipeline, nullptr);
    if (layout) vkDestroyPipelineLayout(ctx.device, layout, nullptr);
    vkDestroyDescriptorSetLayout(ctx.device, set_layout, nullptr);
    return ok;
}

bool test_image_arrays(Ctx& ctx) {
    const std::string spv =
        std::string(AURORA_SPV_DIR) + "/image_arrays.spv";
    VkDescriptorSetLayoutBinding binds[8]{};
    binds[0].binding = 0;
    binds[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    binds[0].descriptorCount = 2;
    binds[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    binds[1].binding = 1;
    binds[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    binds[1].descriptorCount = 2;
    binds[1].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    for (uint32_t i = 2; i <= 6; ++i) {
        binds[i].binding = i;
        binds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        binds[i].descriptorCount = 1;
        binds[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    binds[7].binding = 7;
    binds[7].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    binds[7].descriptorCount = 2;
    binds[7].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    VkDescriptorBindingFlags flags[8] = {};
    flags[0] = VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT |
               VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT;
    flags[1] = VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT |
               VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT;
    flags[7] = VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT |
               VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT |
               VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT;
    VkDescriptorSetLayoutBindingFlagsCreateInfo fi{};
    fi.sType =
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO;
    fi.bindingCount = 8;
    fi.pBindingFlags = flags;
    VkDescriptorSetLayoutCreateInfo sli{};
    sli.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    sli.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT;
    sli.bindingCount = 8;
    sli.pBindings = binds;
    sli.pNext = &fi;
    VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorSetLayout(ctx.device, &sli, nullptr,
                                         &set_layout));
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    bool ok = create_compute_pipeline(ctx, set_layout, &layout, &pipeline,
                                      spv, 16);
    VkDescriptorPool pool = VK_NULL_HANDLE;
    ok = ok && create_pool(ctx, &pool);
    VkDescriptorSet set = VK_NULL_HANDLE;
    if (ok) {
        uint32_t var_count = 1;
        VkDescriptorSetVariableDescriptorCountAllocateInfo vi{};
        vi.sType =
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_ALLOCATE_INFO;
        vi.descriptorSetCount = 1;
        vi.pDescriptorCounts = &var_count;
        VkDescriptorSetAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ai.descriptorPool = pool;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &set_layout;
        ai.pNext = &vi;
        ok = vkAllocateDescriptorSets(ctx.device, &ai, &set) == VK_SUCCESS;
    }
    VkSampler sampler = VK_NULL_HANDLE;
    ok = ok && create_sampler(ctx, &sampler);
    const VkImageUsageFlags sampled_usage =
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
        VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    const VkImageUsageFlags storage_usage =
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
        VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    Image sampleA{}, sampleB{}, imgA[2]{}, imgB0{};
    ok = ok && create_image(ctx, 8, 8, VK_FORMAT_R8G8B8A8_UNORM,
                            sampled_usage, &sampleA) == VK_SUCCESS;
    ok = ok && create_image(ctx, 8, 8, VK_FORMAT_R8G8B8A8_UNORM,
                            sampled_usage, &sampleB) == VK_SUCCESS;
    ok = ok && create_image(ctx, 8, 8, VK_FORMAT_R8G8B8A8_UNORM,
                            storage_usage, &imgA[0]) == VK_SUCCESS;
    ok = ok && create_image(ctx, 8, 8, VK_FORMAT_R8G8B8A8_UNORM,
                            storage_usage, &imgA[1]) == VK_SUCCESS;
    ok = ok && create_image(ctx, 8, 8, VK_FORMAT_R8G8B8A8_UNORM,
                            storage_usage, &imgB0) == VK_SUCCESS;
    const std::vector<uint8_t> patA = pattern(3),
                               patB = pattern(41),
                               patA0 = pattern(77),
                               patA1 = pattern(101),
                               patB0 = pattern(131);
    ok = ok && upload_image(ctx, &sampleA, patA);
    ok = ok && upload_image(ctx, &sampleB, patB);
    ok = ok && upload_image(ctx, &imgA[0], patA0);
    ok = ok && upload_image(ctx, &imgA[1], patA1);
    ok = ok && upload_image(ctx, &imgB0, patB0);
    Buffer outc{}, outva{}, outsa{}, outvb{}, outsb{};
    ok = ok && make_buffer(ctx, 6 * 16,
                           VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &outc);
    ok = ok && make_buffer(ctx, 2 * 16,
                           VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &outva);
    ok = ok && make_buffer(ctx, 2 * 8,
                           VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &outsa);
    ok = ok && make_buffer(ctx, 2 * 16,
                           VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &outvb);
    ok = ok && make_buffer(ctx, 2 * 8,
                           VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &outsb);
    if (!ok) {
        std::fprintf(stderr, "test_image_arrays: setup failed\n");
        return false;
    }
    VkDescriptorImageInfo info[2]{};
    info[0].sampler = sampler;
    info[0].imageView = sampleA.view;
    info[0].imageLayout = VK_IMAGE_LAYOUT_GENERAL;
    VkWriteDescriptorSet writes[8]{};
    writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[0].dstSet = set;
    writes[0].dstBinding = 0;
    writes[0].dstArrayElement = 0;
    writes[0].descriptorCount = 1;
    writes[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    writes[0].pImageInfo = &info[0];
    VkDescriptorImageInfo ainfo[2]{};
    for (int i = 0; i < 2; ++i) {
        ainfo[i].imageView = imgA[i].view;
        ainfo[i].imageLayout = VK_IMAGE_LAYOUT_GENERAL;
    }
    writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[1].dstSet = set;
    writes[1].dstBinding = 1;
    writes[1].descriptorCount = 2;
    writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    writes[1].pImageInfo = ainfo;
    VkDescriptorBufferInfo obi[5] = {
        {outc.buffer, 0, VK_WHOLE_SIZE},
        {outva.buffer, 0, VK_WHOLE_SIZE},
        {outsa.buffer, 0, VK_WHOLE_SIZE},
        {outvb.buffer, 0, VK_WHOLE_SIZE},
        {outsb.buffer, 0, VK_WHOLE_SIZE},
    };
    for (int i = 0; i < 5; ++i) {
        writes[2 + i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[2 + i].dstSet = set;
        writes[2 + i].dstBinding = static_cast<uint32_t>(2 + i);
        writes[2 + i].descriptorCount = 1;
        writes[2 + i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[2 + i].pBufferInfo = &obi[i];
    }
    VkDescriptorImageInfo binfo{};
    binfo.imageView = imgB0.view;
    binfo.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
    writes[7].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[7].dstSet = set;
    writes[7].dstBinding = 7;
    writes[7].descriptorCount = 1;
    writes[7].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    writes[7].pImageInfo = &binfo;
    vkUpdateDescriptorSets(ctx.device, 8, writes, 0, nullptr);

    // Record the dispatch with sampleA bound, then update element 0 to
    // sampleB before submission (update-after-bind).
    if (vkResetCommandBuffer(ctx.cb, 0) != VK_SUCCESS) return false;
    VkCommandBufferBeginInfo begin{};
    begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    if (vkBeginCommandBuffer(ctx.cb, &begin) != VK_SUCCESS) return false;
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    vkCmdBindDescriptorSets(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0,
                            1, &set, 0, nullptr);
    struct {
        uint32_t si, pad;
        int32_t x, y;
    } push = {0, 0, 1, 2};
    vkCmdPushConstants(ctx.cb, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                       sizeof push, &push);
    vkCmdDispatch(ctx.cb, 1, 1, 1);
    if (vkEndCommandBuffer(ctx.cb) != VK_SUCCESS) return false;
    VkDescriptorImageInfo bimg{};
    bimg.sampler = sampler;
    bimg.imageView = sampleB.view;
    bimg.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
    VkWriteDescriptorSet uw{};
    uw.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    uw.dstSet = set;
    uw.dstBinding = 0;
    uw.dstArrayElement = 0;
    uw.descriptorCount = 1;
    uw.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    uw.pImageInfo = &bimg;
    vkUpdateDescriptorSets(ctx.device, 1, &uw, 0, nullptr);
    ok = submit(ctx);
    if (!ok) {
        std::fprintf(stderr, "test_image_arrays: dispatch failed\n");
        return false;
    }

    auto as_u32 = [](const void* p, size_t i) -> uint32_t {
        return static_cast<const uint32_t*>(p)[i];
    };
    auto as_f32 = [&](const void* p, size_t f, size_t c) -> float {
        const uint32_t bits = as_u32(p, f * 4 + c);
        float v = 0.0f;
        std::memcpy(&v, &bits, 4);
        return v;
    };
    auto expect_f = [&](const void* base, size_t idx, size_t c, uint32_t byte,
                        const char* what) {
        const float got = as_f32(base, idx, c);
        const float want = static_cast<float>(byte) / 255.0f;
        if (!float_close(got, want)) {
            std::fprintf(stderr, "FAIL: %s idx=%zu c=%zu got %.8f want %.8f\n",
                         what, idx, c, got, want);
            ++g_failures;
        }
    };
    // outc.c has 6 vec4: [dyn, sample0, sample1] per lane.
    for (size_t lane = 0; lane < 2; ++lane) {
        for (size_t c = 0; c < 4; ++c) {
            expect_f(outc.mapped, lane * 3 + 0, c,
                     pixel_byte(patB, 1, 2, static_cast<uint32_t>(c)),
                     "sampled null/dynamic array");
            expect_f(outc.mapped, lane * 3 + 1, c,
                     pixel_byte(patB, 1, 2, static_cast<uint32_t>(c)),
                     "sampled update-after-bind element 0");
            EXPECT(as_f32(outc.mapped, lane * 3 + 2, c) == 0.0f,
                   "sampled null element 1 returns zero");
        }
    }
    // Storage image A both elements valid, non-uniform lane index.
    for (size_t lane = 0; lane < 2; ++lane) {
        const std::vector<uint8_t>& pat = lane == 0 ? patA0 : patA1;
        for (size_t c = 0; c < 4; ++c)
            expect_f(outva.mapped, lane, c,
                     pixel_byte(pat, 1, 2, static_cast<uint32_t>(c)),
                     "storage array initial load");
        EXPECT(as_u32(outsa.mapped, lane * 2) == 8 &&
                   as_u32(outsa.mapped, lane * 2 + 1) == 8,
               "storage array imageSize is 8x8");
    }
    // Storage image B variable count = 1: lane0 valid, lane1 null.
    for (size_t c = 0; c < 4; ++c) {
        expect_f(outvb.mapped, 0, c,
                 pixel_byte(patB0, 1, 2, static_cast<uint32_t>(c)),
                 "variable storage array element 0 load");
        EXPECT(as_f32(outvb.mapped, 1, c) == 0.0f,
               "variable storage array null element 1 reads zero");
    }
    EXPECT(as_u32(outsb.mapped, 0) == 8 && as_u32(outsb.mapped, 1) == 8,
           "variable storage array element 0 size");
    EXPECT(as_u32(outsb.mapped, 2) == 0 && as_u32(outsb.mapped, 3) == 0,
           "null storage image size is zero");

    // Read back the storage images and check the lane-dependent stores.
    std::vector<uint8_t> got(8 * 8 * 4);
    auto check_pixel = [&](Image& img, uint8_t b, uint8_t g, uint8_t r,
                           uint8_t a, const char* what) {
        std::fill(got.begin(), got.end(), 0);
        if (!readback_image(ctx, &img, &got)) {
            EXPECT(false, what);
            return;
        }
        const size_t off = (2 * 8 + 1) * 4;
        if (got[off + 0] != b || got[off + 1] != g || got[off + 2] != r ||
            got[off + 3] != a) {
            std::fprintf(stderr,
                         "FAIL: %s pixel = (%u,%u,%u,%u) expected "
                         "(%u,%u,%u,%u)\n",
                         what, got[off], got[off + 1], got[off + 2],
                         got[off + 3], b, g, r, a);
            ++g_failures;
        }
    };
    check_pixel(imgA[0], 64, 128, 191, 255, "storage array lane0 write");
    check_pixel(imgA[1], 128, 128, 191, 255, "storage array lane1 write");
    check_pixel(imgB0, 255, 128, 64, 255, "variable storage array lane0 write");

    dump_words(outc.mapped, 6 * 4);
    dump_words(outva.mapped, 2 * 4);
    dump_words(outsa.mapped, 2 * 2);
    dump_words(outvb.mapped, 2 * 4);
    dump_words(outsb.mapped, 2 * 2);
    {
        std::vector<uint8_t> d0(8 * 8 * 4), d1(8 * 8 * 4), d2(8 * 8 * 4);
        if (readback_image(ctx, &imgA[0], &d0)) dump_bytes(d0);
        if (readback_image(ctx, &imgA[1], &d1)) dump_bytes(d1);
        if (readback_image(ctx, &imgB0, &d2)) dump_bytes(d2);
    }

    destroy_image(ctx, &sampleA);
    destroy_image(ctx, &sampleB);
    destroy_image(ctx, &imgA[0]);
    destroy_image(ctx, &imgA[1]);
    destroy_image(ctx, &imgB0);
    destroy_buffer(ctx, &outc);
    destroy_buffer(ctx, &outva);
    destroy_buffer(ctx, &outsa);
    destroy_buffer(ctx, &outvb);
    destroy_buffer(ctx, &outsb);
    if (pool) vkDestroyDescriptorPool(ctx.device, pool, nullptr);
    if (pipeline) vkDestroyPipeline(ctx.device, pipeline, nullptr);
    if (layout) vkDestroyPipelineLayout(ctx.device, layout, nullptr);
    if (sampler) vkDestroySampler(ctx.device, sampler, nullptr);
    vkDestroyDescriptorSetLayout(ctx.device, set_layout, nullptr);
    return true;
}

// G5.4.2: bounded runtime-sized descriptor arrays (buffer, sampled image,
// storage image and a variable-count runtime buffer) compiled from
// OpTypeRuntimeArray SPIR-V with layout descriptorCount=4, plus partial and
// variable-count null tails on both RefBackend and RTL.
bool test_runtime_arrays(Ctx& ctx) {
    const std::string base =
        std::string(AURORA_SPV_DIR) + "/runtime_arrays.spv";
    std::vector<uint8_t> blob =
        patch_descriptor_arrays_to_runtime(read_file(base));
    if (blob.empty()) {
        std::fprintf(stderr, "FAIL: cannot patch runtime_arrays.spv\n");
        return false;
    }
    VkDescriptorSetLayoutBinding binds[8]{};
    const uint32_t buf_bindings[4] = {0, 3, 4, 5};
    for (uint32_t b : buf_bindings) {
        binds[b].binding = b;
        binds[b].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        binds[b].descriptorCount = (b == 0) ? 4 : 1;
        binds[b].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    binds[6].binding = 6;
    binds[6].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    binds[6].descriptorCount = 1;
    binds[6].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    binds[1].binding = 1;
    binds[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    binds[1].descriptorCount = 4;
    binds[1].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    binds[2].binding = 2;
    binds[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    binds[2].descriptorCount = 4;
    binds[2].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    binds[7].binding = 7;
    binds[7].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    binds[7].descriptorCount = 4;
    binds[7].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    VkDescriptorBindingFlags flags[8] = {};
    const VkDescriptorBindingFlags array_flags =
        VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT |
        VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT;
    flags[0] = array_flags;
    flags[1] = array_flags;
    flags[2] = array_flags;
    flags[7] = array_flags |
               VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT;
    VkDescriptorSetLayoutBindingFlagsCreateInfo fi{};
    fi.sType =
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO;
    fi.bindingCount = 8;
    fi.pBindingFlags = flags;
    VkDescriptorSetLayoutCreateInfo sli{};
    sli.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    sli.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT;
    sli.bindingCount = 8;
    sli.pBindings = binds;
    sli.pNext = &fi;
    VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorSetLayout(ctx.device, &sli, nullptr,
                                         &set_layout));
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    bool ok = create_compute_pipeline_blob(
        ctx, set_layout, &layout, &pipeline, blob, base, 24);
    VkDescriptorPool pool = VK_NULL_HANDLE;
    ok = ok && create_pool(ctx, &pool);
    VkDescriptorSet set = VK_NULL_HANDLE;
    if (ok) {
        uint32_t var_count = 2;
        VkDescriptorSetVariableDescriptorCountAllocateInfo vi{};
        vi.sType =
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_ALLOCATE_INFO;
        vi.descriptorSetCount = 1;
        vi.pDescriptorCounts = &var_count;
        VkDescriptorSetAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ai.descriptorPool = pool;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &set_layout;
        ai.pNext = &vi;
        ok = vkAllocateDescriptorSets(ctx.device, &ai, &set) == VK_SUCCESS;
    }
    VkSampler sampler = VK_NULL_HANDLE;
    ok = ok && create_sampler(ctx, &sampler);
    const VkImageUsageFlags sampled_usage =
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
        VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    const VkImageUsageFlags storage_usage =
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
        VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    Image sample[4]{};
    Image simg[2]{};
    Image dead_images[2]{};
    const uint8_t sample_seeds[4] = {3, 41, 77, 101};
    const uint8_t storage_seeds[2] = {11, 29};
    for (int i = 0; i < 4 && ok; ++i) {
        ok = create_image(ctx, 8, 8, VK_FORMAT_R8G8B8A8_UNORM, sampled_usage,
                          &sample[i]) == VK_SUCCESS &&
             upload_image(ctx, &sample[i], pattern(sample_seeds[i]));
    }
    for (int i = 0; i < 2 && ok; ++i) {
        ok = create_image(ctx, 8, 8, VK_FORMAT_R8G8B8A8_UNORM, storage_usage,
                          &simg[i]) == VK_SUCCESS &&
             upload_image(ctx, &simg[i], pattern(storage_seeds[i]));
        ok = ok && create_image(ctx, 8, 8, VK_FORMAT_R8G8B8A8_UNORM,
                                storage_usage, &dead_images[i]) == VK_SUCCESS;
    }
    Buffer bufs[4]{}, vbufs[2]{}, outc{}, outv{}, outs{}, outb{};
    for (int i = 0; i < 4 && ok; ++i) {
        ok = make_buffer(ctx, 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                         &bufs[i]);
        if (ok) {
            uint32_t* p = static_cast<uint32_t*>(bufs[i].mapped);
            for (uint32_t j = 0; j < 4; ++j)
                p[j] = 100u * static_cast<uint32_t>(i + 1) + j;
        }
    }
    for (int i = 0; i < 2 && ok; ++i) {
        ok = make_buffer(ctx, 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                         &vbufs[i]);
        if (ok) {
            uint32_t* p = static_cast<uint32_t*>(vbufs[i].mapped);
            for (uint32_t j = 0; j < 4; ++j)
                p[j] = 700u + static_cast<uint32_t>(i) * 10u + j;
        }
    }
    ok = ok && make_buffer(ctx, 32, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                           &outc);
    ok = ok && make_buffer(ctx, 32, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                           &outv);
    ok = ok && make_buffer(ctx, 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                           &outs);
    ok = ok && make_buffer(ctx, 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                           &outb);
    if (!ok) {
        std::fprintf(stderr, "test_runtime_arrays: setup failed\n");
        return false;
    }

    VkDescriptorBufferInfo bi_bufs[4]{};
    for (int i = 0; i < 4; ++i)
        bi_bufs[i] = {bufs[i].buffer, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo bi_vbufs[2]{};
    for (int i = 0; i < 2; ++i)
        bi_vbufs[i] = {vbufs[i].buffer, 0, VK_WHOLE_SIZE};
    VkDescriptorImageInfo si[4]{};
    for (int i = 0; i < 4; ++i) {
        si[i].sampler = sampler;
        si[i].imageView = sample[i].view;
        si[i].imageLayout = VK_IMAGE_LAYOUT_GENERAL;
    }
    VkDescriptorImageInfo ii[2]{};
    for (int i = 0; i < 2; ++i) {
        ii[i].imageView = simg[i].view;
        ii[i].imageLayout = VK_IMAGE_LAYOUT_GENERAL;
    }
    VkDescriptorBufferInfo bo[4] = {
        {outc.buffer, 0, VK_WHOLE_SIZE},
        {outv.buffer, 0, VK_WHOLE_SIZE},
        {outs.buffer, 0, VK_WHOLE_SIZE},
        {outb.buffer, 0, VK_WHOLE_SIZE},
    };
    VkWriteDescriptorSet w[8]{};
    for (int i = 0; i < 8; ++i) {
        w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[i].dstSet = set;
        w[i].dstBinding = static_cast<uint32_t>(i);
        w[i].descriptorCount = 1;
    }
    w[0].descriptorCount = 4;
    w[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    w[0].pBufferInfo = bi_bufs;
    w[1].descriptorCount = 4;
    w[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    w[1].pImageInfo = si;
    w[2].descriptorCount = 2;
    w[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    w[2].pImageInfo = ii;
    for (int i = 0; i < 4; ++i) {
        w[3 + i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w[3 + i].pBufferInfo = &bo[i];
    }
    w[7].descriptorCount = 2;
    w[7].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    w[7].pBufferInfo = bi_vbufs;
    vkUpdateDescriptorSets(ctx.device, 8, w, 0, nullptr);

    // Descriptor lifetime: elements 2..3 of the partially-bound storage-image
    // binding are written with a temporary image, then that image/view is
    // destroyed before submission.  The shader indexes only elements 0..1, so
    // destroying the dynamically unused descriptor's resource is valid and
    // the implementation must not dereference the freed host objects.
    {
        VkDescriptorImageInfo dead_info[2]{};
        for (int i = 0; i < 2; ++i) {
            dead_info[i].imageView = dead_images[i].view;
            dead_info[i].imageLayout = VK_IMAGE_LAYOUT_GENERAL;
        }
        VkWriteDescriptorSet dw{};
        dw.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        dw.dstSet = set;
        dw.dstBinding = 2;
        dw.dstArrayElement = 2;
        dw.descriptorCount = 2;
        dw.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        dw.pImageInfo = dead_info;
        vkUpdateDescriptorSets(ctx.device, 1, &dw, 0, nullptr);
        destroy_image(ctx, &dead_images[0]);
        destroy_image(ctx, &dead_images[1]);
    }

    struct Push {
        uint32_t si, bi, vbi, vi;
        int32_t x, y;
    };
    auto dispatch = [&](const Push& push) -> bool {
        if (vkResetCommandBuffer(ctx.cb, 0) != VK_SUCCESS) return false;
        VkCommandBufferBeginInfo begin{};
        begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        if (vkBeginCommandBuffer(ctx.cb, &begin) != VK_SUCCESS) return false;
        vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        vkCmdBindDescriptorSets(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                layout, 0, 1, &set, 0, nullptr);
        vkCmdPushConstants(ctx.cb, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                           sizeof push, &push);
        vkCmdDispatch(ctx.cb, 1, 1, 1);
        return vkEndCommandBuffer(ctx.cb) == VK_SUCCESS && submit(ctx);
    };
    auto expect_f = [&](const void* base, size_t idx, uint8_t byte,
                        const char* what) {
        const uint32_t bits =
            static_cast<const uint32_t*>(base)[idx];
        float got = 0.0f;
        std::memcpy(&got, &bits, 4);
        const float want = static_cast<float>(byte) / 255.0f;
        if (!float_close(got, want)) {
            std::fprintf(stderr, "FAIL: %s[%zu] got %.8f want %.8f\n", what,
                         idx, got, want);
            ++g_failures;
        }
    };
    auto expect_u = [&](const void* base, size_t idx, uint32_t want,
                        const char* what) {
        const uint32_t got = static_cast<const uint32_t*>(base)[idx];
        if (got != want) {
            std::fprintf(stderr, "FAIL: %s[%zu] = %u expected %u\n", what,
                         idx, got, want);
            ++g_failures;
        }
    };
    auto check_outputs = [&](const uint8_t* samp_bytes,
                             const uint8_t* img0_bytes,
                             const uint8_t* img1_bytes,
                             const uint32_t outb_vals[4],
                             const char* label) {
        for (size_t lane = 0; lane < 2; ++lane)
            for (size_t c = 0; c < 4; ++c) {
                expect_f(outc.mapped, lane * 4 + c, samp_bytes[c], label);
                expect_f(outv.mapped, lane * 4 + c,
                         lane == 0 ? img0_bytes[c] : img1_bytes[c], label);
            }
        expect_u(outs.mapped, 0, 8, label);
        expect_u(outs.mapped, 1, 8, label);
        expect_u(outs.mapped, 2, 8, label);
        expect_u(outs.mapped, 3, 8, label);
        for (int i = 0; i < 4; ++i)
            expect_u(outb.mapped, i, outb_vals[i], label);
    };

    if (!dispatch({0, 2, 1, 1, 1, 2})) {
        EXPECT(false, "runtime arrays dispatch 1");
        return false;
    }
    const uint8_t s0[4] = {78, 85, 92, 99};
    const uint8_t im0a[4] = {86, 93, 100, 107};
    const uint8_t im1a[4] = {104, 111, 118, 125};
    const uint32_t ob0[4] = {301, 302, 711, 78};
    check_outputs(s0, im0a, im1a, ob0, "runtime arrays dispatch 1");
    dump_words(outc.mapped, 8);
    dump_words(outv.mapped, 8);
    dump_words(outs.mapped, 4);
    dump_words(outb.mapped, 4);

    if (!dispatch({3, 3, 3, 0, 2, 3})) {
        EXPECT(false, "runtime arrays dispatch 2");
        return false;
    }
    const uint8_t s3[4] = {222, 229, 236, 243};
    const uint8_t im0b[4] = {132, 139, 146, 153};
    const uint8_t im1b[4] = {150, 157, 164, 171};
    const uint32_t ob1[4] = {400, 401, 0, 222};
    check_outputs(s3, im0b, im1b, ob1, "runtime arrays dispatch 2");
    dump_words(outc.mapped, 8);
    dump_words(outv.mapped, 8);
    dump_words(outs.mapped, 4);
    dump_words(outb.mapped, 4);

    std::vector<uint8_t> got(8 * 8 * 4);
    auto check_pixel = [&](Image& img, uint32_t x, uint32_t y, uint8_t b,
                           uint8_t g, uint8_t r, uint8_t a,
                           const char* what) {
        std::fill(got.begin(), got.end(), 0);
        if (!readback_image(ctx, &img, &got)) {
            EXPECT(false, what);
            return;
        }
        const size_t off = (y * 8 + x) * 4;
        if (got[off] != b || got[off + 1] != g || got[off + 2] != r ||
            got[off + 3] != a) {
            std::fprintf(stderr,
                         "FAIL: %s pixel(%u,%u)=(%u,%u,%u,%u) expected "
                         "(%u,%u,%u,%u)\n",
                         what, x, y, got[off], got[off + 1], got[off + 2],
                         got[off + 3], b, g, r, a);
            ++g_failures;
        }
    };
    check_pixel(simg[0], 1, 2, 64, 128, 191, 255, "runtime storage lane0");
    check_pixel(simg[1], 1, 2, 128, 128, 191, 255, "runtime storage lane1");
    check_pixel(simg[0], 2, 3, 64, 128, 191, 255, "runtime storage lane0 b");
    check_pixel(simg[1], 2, 3, 128, 128, 191, 255,
                "runtime storage lane1 b");
    {
        std::vector<uint8_t> d0(8 * 8 * 4), d1(8 * 8 * 4);
        if (readback_image(ctx, &simg[0], &d0)) dump_bytes(d0);
        if (readback_image(ctx, &simg[1], &d1)) dump_bytes(d1);
    }

    for (int i = 0; i < 4; ++i) {
        destroy_image(ctx, &sample[i]);
        destroy_buffer(ctx, &bufs[i]);
    }
    for (int i = 0; i < 2; ++i) {
        destroy_image(ctx, &simg[i]);
        destroy_image(ctx, &dead_images[i]);
        destroy_buffer(ctx, &vbufs[i]);
    }
    destroy_buffer(ctx, &outc);
    destroy_buffer(ctx, &outv);
    destroy_buffer(ctx, &outs);
    destroy_buffer(ctx, &outb);
    if (sampler) vkDestroySampler(ctx.device, sampler, nullptr);
    if (pool) vkDestroyDescriptorPool(ctx.device, pool, nullptr);
    if (pipeline) vkDestroyPipeline(ctx.device, pipeline, nullptr);
    if (layout) vkDestroyPipelineLayout(ctx.device, layout, nullptr);
    vkDestroyDescriptorSetLayout(ctx.device, set_layout, nullptr);
    return true;
}

// G5.4.2 negative: a runtime image descriptor array paired with layout
// descriptorCount=1 is outside the bounded 2..32 element image-array range
// and must fail pipeline creation loudly (no device loss).
bool test_runtime_bad_image(Ctx& ctx) {
    const std::string path =
        std::string(AURORA_SPV_DIR) + "/runtime_bad_image.spv";
    std::vector<uint8_t> blob =
        patch_descriptor_arrays_to_runtime(read_file(path));
    if (blob.empty()) {
        EXPECT(false, "patch runtime_bad_image.spv");
        return false;
    }
    VkDescriptorSetLayoutBinding bind{};
    bind.binding = 0;
    bind.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    bind.descriptorCount = 1;
    bind.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    VkDescriptorSetLayoutCreateInfo sli{};
    sli.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    sli.bindingCount = 1;
    sli.pBindings = &bind;
    VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorSetLayout(ctx.device, &sli, nullptr,
                                         &set_layout));
    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &set_layout;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VK_CHECK(vkCreatePipelineLayout(ctx.device, &pli, nullptr, &layout));
    VkShaderModuleCreateInfo smi{};
    smi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smi.codeSize = blob.size();
    smi.pCode = reinterpret_cast<const uint32_t*>(blob.data());
    VkShaderModule module = VK_NULL_HANDLE;
    VK_CHECK(vkCreateShaderModule(ctx.device, &smi, nullptr, &module));
    VkComputePipelineCreateInfo cpi{};
    cpi.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpi.stage.module = module;
    cpi.stage.pName = "main";
    cpi.layout = layout;
    VkPipeline pipeline = VK_NULL_HANDLE;
    const VkResult r = vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1,
                                                &cpi, nullptr, &pipeline);
    EXPECT(r != VK_SUCCESS, "runtime image array layout count 1 rejected");
    if (pipeline) vkDestroyPipeline(ctx.device, pipeline, nullptr);
    vkDestroyShaderModule(ctx.device, module, nullptr);
    vkDestroyPipelineLayout(ctx.device, layout, nullptr);
    vkDestroyDescriptorSetLayout(ctx.device, set_layout, nullptr);
    return r != VK_SUCCESS;
}

// G5.4.2: non-zero dynamic descriptor offsets for an array of dynamic storage
// buffers plus a scalar dynamic output buffer.  Dynamic offsets are applied
// to the descriptor's base offset and range and checked at submit time.
bool test_dynamic_offsets(Ctx& ctx) {
    const std::string spv =
        std::string(AURORA_SPV_DIR) + "/dynamic_offsets.spv";
    VkDescriptorSetLayoutBinding binds[2]{};
    binds[0].binding = 0;
    binds[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC;
    binds[0].descriptorCount = 2;
    binds[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    binds[1].binding = 1;
    binds[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC;
    binds[1].descriptorCount = 1;
    binds[1].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    VkDescriptorSetLayoutCreateInfo sli{};
    sli.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    sli.bindingCount = 2;
    sli.pBindings = binds;
    VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorSetLayout(ctx.device, &sli, nullptr,
                                         &set_layout));
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    bool ok = create_compute_pipeline(ctx, set_layout, &layout, &pipeline,
                                      spv, 12);
    VkDescriptorPoolSize ps{};
    ps.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC;
    ps.descriptorCount = 16;
    VkDescriptorPoolCreateInfo pi{};
    pi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    pi.flags = VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT;
    pi.maxSets = 1;
    pi.poolSizeCount = 1;
    pi.pPoolSizes = &ps;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    ok = ok && vkCreateDescriptorPool(ctx.device, &pi, nullptr, &pool) ==
                   VK_SUCCESS;
    VkDescriptorSet set = VK_NULL_HANDLE;
    if (ok) {
        VkDescriptorSetAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ai.descriptorPool = pool;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &set_layout;
        ok = vkAllocateDescriptorSets(ctx.device, &ai, &set) == VK_SUCCESS;
    }
    Buffer in0{}, in1{}, inA{}, out{};
    ok = ok && make_buffer(ctx, 128, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                           &in0);
    ok = ok && make_buffer(ctx, 128, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                           &in1);
    ok = ok && make_buffer(ctx, 128, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                           &inA);
    ok = ok && make_buffer(ctx, 128, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                           &out);
    if (!ok) {
        std::fprintf(stderr, "test_dynamic_offsets: setup failed\n");
        return false;
    }
    uint32_t* p0 = static_cast<uint32_t*>(in0.mapped);
    uint32_t* p1 = static_cast<uint32_t*>(in1.mapped);
    uint32_t* pA = static_cast<uint32_t*>(inA.mapped);
    for (uint32_t i = 0; i < 32; ++i) {
        p0[i] = 100 + i;
        p1[i] = 200 + i;
        pA[i] = 1000 + i;
    }
    VkDescriptorBufferInfo infos[2] = {
        {in0.buffer, 0, 64},
        {in1.buffer, 0, 64},
    };
    VkDescriptorBufferInfo out_info{out.buffer, 16, 64};
    VkWriteDescriptorSet w[2]{};
    w[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w[0].dstSet = set;
    w[0].dstBinding = 0;
    w[0].descriptorCount = 2;
    w[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC;
    w[0].pBufferInfo = infos;
    w[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w[1].dstSet = set;
    w[1].dstBinding = 1;
    w[1].descriptorCount = 1;
    w[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC;
    w[1].pBufferInfo = &out_info;
    vkUpdateDescriptorSets(ctx.device, 2, w, 0, nullptr);

    struct DynPush {
        uint32_t idx, off, val;
    };
    auto record = [&](const uint32_t offsets[3], const DynPush& push,
                      bool bind_valid_before = false,
                      const uint32_t* bad_offsets = nullptr,
                      uint32_t bad_count = 0) -> bool {
        if (vkResetCommandBuffer(ctx.cb, 0) != VK_SUCCESS) return false;
        VkCommandBufferBeginInfo begin{};
        begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        if (vkBeginCommandBuffer(ctx.cb, &begin) != VK_SUCCESS) return false;
        vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        if (bind_valid_before)
            vkCmdBindDescriptorSets(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                    layout, 0, 1, &set, 3, offsets);
        if (bad_offsets) {
            vkCmdBindDescriptorSets(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                    layout, 0, 1, &set, bad_count,
                                    bad_offsets);
        } else {
            vkCmdBindDescriptorSets(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                    layout, 0, 1, &set, 3, offsets);
        }
        vkCmdPushConstants(ctx.cb, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                           sizeof push, &push);
        vkCmdDispatch(ctx.cb, 1, 1, 1);
        return vkEndCommandBuffer(ctx.cb) == VK_SUCCESS;
    };
    auto run = [&](const uint32_t offsets[3], const DynPush& push) -> bool {
        return record(offsets, push) && submit(ctx);
    };
    const uint32_t* outw = static_cast<const uint32_t*>(out.mapped);
    auto expect_out = [&](uint32_t word, uint32_t want, const char* what) {
        if (outw[word] != want) {
            std::fprintf(stderr, "FAIL: %s out[%u] = %u expected %u\n", what,
                         word, outw[word], want);
            ++g_failures;
        }
    };

    {
        const uint32_t offsets[3] = {16, 48, 32};
        if (!run(offsets, {1, 2, 777})) {
            EXPECT(false, "dynamic offsets dispatch 1");
            return false;
        }
        expect_out(12, 214, "dynamic array element1");
        expect_out(13, 777, "dynamic array element1 write");
        expect_out(14, 215, "dynamic array element1 +1");
        expect_out(15, 216, "dynamic array element1 +2");
        EXPECT(p1[14] == 777, "dynamic array element1 buffer write");
        dump_words(out.mapped, 32);
    }
    {
        const uint32_t offsets[3] = {0, 16, 0};
        if (!run(offsets, {0, 1, 555})) {
            EXPECT(false, "dynamic offsets dispatch 2");
            return false;
        }
        expect_out(4, 101, "dynamic array element0");
        expect_out(5, 555, "dynamic array element0 write");
        expect_out(6, 102, "dynamic array element0 +1");
        expect_out(7, 103, "dynamic array element0 +2");
        EXPECT(p0[1] == 555, "dynamic array element0 buffer write");
        dump_words(out.mapped, 32);
    }
    // Update-after-bind with dynamic offsets: record with element0 -> in0,
    // then replace element0 with inA before submission; the recorded dynamic
    // offset still applies to the updated descriptor.
    {
        const uint32_t offsets[3] = {16, 48, 32};
        if (!record(offsets, {0, 2, 888})) {
            EXPECT(false, "dynamic update-after-bind record");
            return false;
        }
        VkDescriptorBufferInfo upd{inA.buffer, 0, 64};
        VkWriteDescriptorSet uw{};
        uw.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        uw.dstSet = set;
        uw.dstBinding = 0;
        uw.dstArrayElement = 0;
        uw.descriptorCount = 1;
        uw.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC;
        uw.pBufferInfo = &upd;
        vkUpdateDescriptorSets(ctx.device, 1, &uw, 0, nullptr);
        if (!submit(ctx)) {
            EXPECT(false, "dynamic update-after-bind submit");
            return false;
        }
        expect_out(12, 1006, "dynamic update-after-bind old value");
        expect_out(13, 888, "dynamic update-after-bind write");
        expect_out(14, 1007, "dynamic update-after-bind +1");
        expect_out(15, 1008, "dynamic update-after-bind +2");
        EXPECT(pA[6] == 888, "dynamic update-after-bind buffer write");
        dump_words(out.mapped, 32);
        // Restore element 0 to in0 for the rejection checks below.
        VkDescriptorBufferInfo restore{in0.buffer, 0, 64};
        uw.pBufferInfo = &restore;
        vkUpdateDescriptorSets(ctx.device, 1, &uw, 0, nullptr);
    }
    // Wrong dynamicOffsetCount and misaligned offsets are rejected at bind
    // time without replacing the already-valid binding in the command buffer;
    // the dispatch then still uses the first valid binding.
    {
        const uint32_t valid[3] = {0, 16, 0};
        const uint32_t too_few[2] = {0, 16};
        const uint32_t too_many[4] = {0, 16, 0, 0};
        const uint32_t misaligned[3] = {0, 8, 0};
        const uint32_t* bad[3] = {too_few, too_many, misaligned};
        const uint32_t bad_count[3] = {2, 4, 3};
        const uint32_t vals[3] = {611, 622, 633};
        for (int i = 0; i < 3; ++i) {
            const uint32_t old = p0[1];
            if (!record(valid, {0, 1, vals[i]}, true, bad[i], bad_count[i]) ||
                !submit(ctx)) {
                EXPECT(false, "dynamic bad-bind rejection test");
                return false;
            }
            expect_out(4, old, "dynamic bad-bind valid output[0]");
            expect_out(5, vals[i], "dynamic bad-bind valid output[1]");
            expect_out(6, p0[2], "dynamic bad-bind valid output[2]");
            expect_out(7, p0[3], "dynamic bad-bind valid output[3]");
        }
        dump_words(out.mapped, 32);
    }
    destroy_buffer(ctx, &in0);
    destroy_buffer(ctx, &in1);
    destroy_buffer(ctx, &inA);
    destroy_buffer(ctx, &out);
    if (pool) vkDestroyDescriptorPool(ctx.device, pool, nullptr);
    if (pipeline) vkDestroyPipeline(ctx.device, pipeline, nullptr);
    if (layout) vkDestroyPipelineLayout(ctx.device, layout, nullptr);
    vkDestroyDescriptorSetLayout(ctx.device, set_layout, nullptr);
    return true;
}

// G5.4.2 negative on a fresh device (the failing vkQueueSubmit marks the
// device lost, matching the ICD's loud-error contract): a dynamic offset that
// pushes the descriptor base+offset+range past the buffer end is rejected
// before any shader executes.
bool test_dynamic_offset_range_rejection(Ctx& ctx) {
    const std::string spv =
        std::string(AURORA_SPV_DIR) + "/dynamic_offsets.spv";
    VkDescriptorSetLayoutBinding binds[2]{};
    binds[0].binding = 0;
    binds[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC;
    binds[0].descriptorCount = 2;
    binds[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    binds[1].binding = 1;
    binds[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC;
    binds[1].descriptorCount = 1;
    binds[1].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    VkDescriptorSetLayoutCreateInfo sli{};
    sli.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    sli.bindingCount = 2;
    sli.pBindings = binds;
    VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorSetLayout(ctx.device, &sli, nullptr,
                                         &set_layout));
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    bool ok = create_compute_pipeline(ctx, set_layout, &layout, &pipeline,
                                      spv, 12);
    VkDescriptorPoolSize ps{};
    ps.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC;
    ps.descriptorCount = 4;
    VkDescriptorPoolCreateInfo pi{};
    pi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    pi.maxSets = 1;
    pi.poolSizeCount = 1;
    pi.pPoolSizes = &ps;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    ok = ok && vkCreateDescriptorPool(ctx.device, &pi, nullptr, &pool) ==
                   VK_SUCCESS;
    VkDescriptorSet set = VK_NULL_HANDLE;
    if (ok) {
        VkDescriptorSetAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ai.descriptorPool = pool;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &set_layout;
        ok = vkAllocateDescriptorSets(ctx.device, &ai, &set) == VK_SUCCESS;
    }
    Buffer in{}, out{};
    ok = ok && make_buffer(ctx, 128, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &in);
    ok = ok && make_buffer(ctx, 128, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                           &out);
    if (!ok) return false;
    VkDescriptorBufferInfo infos[2] = {
        {in.buffer, 0, 64},
        {in.buffer, 0, 64},
    };
    VkDescriptorBufferInfo out_info{out.buffer, 0, 64};
    VkWriteDescriptorSet w[2]{};
    w[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w[0].dstSet = set;
    w[0].dstBinding = 0;
    w[0].descriptorCount = 2;
    w[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC;
    w[0].pBufferInfo = infos;
    w[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w[1].dstSet = set;
    w[1].dstBinding = 1;
    w[1].descriptorCount = 1;
    w[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC;
    w[1].pBufferInfo = &out_info;
    vkUpdateDescriptorSets(ctx.device, 2, w, 0, nullptr);
    bool rejected = false;
    if (vkResetCommandBuffer(ctx.cb, 0) == VK_SUCCESS) {
        VkCommandBufferBeginInfo begin{};
        begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        if (vkBeginCommandBuffer(ctx.cb, &begin) == VK_SUCCESS) {
            vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                              pipeline);
            const uint32_t offsets[3] = {80, 0, 0};  // 80 + 64 > 128 bytes
            vkCmdBindDescriptorSets(ctx.cb,
                                    VK_PIPELINE_BIND_POINT_COMPUTE, layout,
                                    0, 1, &set, 3, offsets);
            struct DynPush {
                uint32_t idx, off, val;
            } push{0, 0, 1234};
            vkCmdPushConstants(ctx.cb, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                               sizeof push, &push);
            vkCmdDispatch(ctx.cb, 1, 1, 1);
            if (vkEndCommandBuffer(ctx.cb) == VK_SUCCESS) {
                VkSubmitInfo si{};
                si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
                si.commandBufferCount = 1;
                si.pCommandBuffers = &ctx.cb;
                const VkResult r =
                    vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE);
                rejected = r != VK_SUCCESS;
                EXPECT(rejected,
                       "out-of-range dynamic offset submit rejected");
                const uint32_t* outw =
                    static_cast<const uint32_t*>(out.mapped);
                EXPECT(outw[0] == 0,
                       "rejected dynamic dispatch produced no output");
            }
        }
    }
    destroy_buffer(ctx, &in);
    destroy_buffer(ctx, &out);
    if (pool) vkDestroyDescriptorPool(ctx.device, pool, nullptr);
    if (pipeline) vkDestroyPipeline(ctx.device, pipeline, nullptr);
    if (layout) vkDestroyPipelineLayout(ctx.device, layout, nullptr);
    vkDestroyDescriptorSetLayout(ctx.device, set_layout, nullptr);
    return rejected;
}

}  // namespace


// S6.4 robustBufferAccess2: per-component partial 128-bit vector guards.
// The vec descriptor range is 24 bytes, so q[1] at byte offset 16 has R,G
// in range (bytes 16..23) and B,A out of range (bytes 24..31).
bool test_robust2_partial(Ctx& ctx) {
    const std::string spv =
        std::string(AURORA_SPV_DIR) + "/robust_descriptor.spv";
    VkDescriptorSetLayoutBinding binds[3]{};
    binds[0].binding = 0;
    binds[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    binds[0].descriptorCount = 2;
    binds[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    binds[1].binding = 1;
    binds[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    binds[1].descriptorCount = 1;
    binds[1].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    binds[2].binding = 2;
    binds[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    binds[2].descriptorCount = 1;
    binds[2].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    VkDescriptorBindingFlags flags[3] = {
        VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT |
            VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT,
        0, 0};
    VkDescriptorSetLayoutBindingFlagsCreateInfo fi{};
    fi.sType =
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO;
    fi.bindingCount = 3;
    fi.pBindingFlags = flags;
    VkDescriptorSetLayoutCreateInfo sli{};
    sli.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    sli.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT;
    sli.bindingCount = 3;
    sli.pBindings = binds;
    sli.pNext = &fi;
    VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorSetLayout(ctx.device, &sli, nullptr,
                                         &set_layout));
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    bool ok = create_compute_pipeline(ctx, set_layout, &layout, &pipeline,
                                      spv, 12);
    VkDescriptorPool pool = VK_NULL_HANDLE;
    ok = ok && create_pool(ctx, &pool);
    VkDescriptorSet set = VK_NULL_HANDLE;
    if (ok) {
        VkDescriptorSetAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ai.descriptorPool = pool;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &set_layout;
        ok = vkAllocateDescriptorSets(ctx.device, &ai, &set) == VK_SUCCESS;
    }
    Buffer b0{}, vec{}, out{};
    ok = ok && make_buffer(ctx, 32, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &b0);
    ok = ok && make_buffer(ctx, 32, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &vec);
    ok = ok && make_buffer(ctx, 48, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &out);
    if (!ok) {
        destroy_buffer(ctx, &b0);
        destroy_buffer(ctx, &vec);
        destroy_buffer(ctx, &out);
        if (pool) vkDestroyDescriptorPool(ctx.device, pool, nullptr);
        if (pipeline) vkDestroyPipeline(ctx.device, pipeline, nullptr);
        if (layout) vkDestroyPipelineLayout(ctx.device, layout, nullptr);
        vkDestroyDescriptorSetLayout(ctx.device, set_layout, nullptr);
        return false;
    }
    uint32_t* bwords = static_cast<uint32_t*>(b0.mapped);
    for (uint32_t i = 0; i < 8; ++i) bwords[i] = 10 + i;
    uint32_t* vwords = static_cast<uint32_t*>(vec.mapped);
    for (uint32_t i = 0; i < 8; ++i) vwords[i] = 100 + i;
    std::memset(out.mapped, 0, 48);
    VkDescriptorBufferInfo bi0{b0.buffer, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo bi1{vec.buffer, 0, 24};  // partial 24-byte range
    VkDescriptorBufferInfo bi2{out.buffer, 0, VK_WHOLE_SIZE};
    VkWriteDescriptorSet w[3]{};
    for (int i = 0; i < 3; ++i) {
        w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[i].dstSet = set;
        w[i].dstBinding = static_cast<uint32_t>(i);
        w[i].descriptorCount = 1;
        w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    }
    w[0].pBufferInfo = &bi0;
    w[1].pBufferInfo = &bi1;
    w[2].pBufferInfo = &bi2;
    vkUpdateDescriptorSets(ctx.device, 3, w, 0, nullptr);
    ok = vkResetCommandBuffer(ctx.cb, 0) == VK_SUCCESS;
    VkCommandBufferBeginInfo begin{};
    begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    ok = ok && vkBeginCommandBuffer(ctx.cb, &begin) == VK_SUCCESS;
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    vkCmdBindDescriptorSets(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0,
                            1, &set, 0, nullptr);
    uint32_t push[3] = {0, 1, 5};
    vkCmdPushConstants(ctx.cb, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                       sizeof push, push);
    vkCmdDispatch(ctx.cb, 1, 1, 1);
    ok = ok && vkEndCommandBuffer(ctx.cb) == VK_SUCCESS && submit(ctx);
    const uint32_t want[9] = {11, 104, 105, 0, 0, 11, 5, 6, 0};
    if (ok) {
        const uint32_t* o = static_cast<const uint32_t*>(out.mapped);
        for (int i = 0; i < 9; ++i)
            if (o[i] != want[i]) {
                std::fprintf(stderr,
                             "  robust2 partial out[%d]=%u expected=%u\n",
                             i, o[i], want[i]);
                ok = false;
            }
        // Component-wise store: x,y of q[1] written; z,w untouched.
        ok = ok && vwords[4] == 6 && vwords[5] == 7 &&
             vwords[6] == 106 && vwords[7] == 107;
        EXPECT(ok, "robustBufferAccess2 partial 128-bit vector guard exact");
        if (ok) {
            dump_words(out.mapped, 12);
            dump_words(vec.mapped, 8);
            std::printf("robustBufferAccess2: partial 128-bit vector exact%s\n",
                        ctx.sim ? " (RTL backend)" : "");
        }
    }
    destroy_buffer(ctx, &b0);
    destroy_buffer(ctx, &vec);
    destroy_buffer(ctx, &out);
    if (pool) vkDestroyDescriptorPool(ctx.device, pool, nullptr);
    if (pipeline) vkDestroyPipeline(ctx.device, pipeline, nullptr);
    if (layout) vkDestroyPipelineLayout(ctx.device, layout, nullptr);
    vkDestroyDescriptorSetLayout(ctx.device, set_layout, nullptr);
    return ok;
}

// S6.4 robustImageAccess2: out-of-range storage-image read returns zero and
// out-of-range write is discarded under the enabled feature.
bool test_robust_image_access2(Ctx& ctx) {
    const std::string spv =
        std::string(AURORA_SPV_DIR) + "/storage_image_robust.spv";
    const VkImageUsageFlags usage = VK_IMAGE_USAGE_STORAGE_BIT |
                                    VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                    VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    VkDescriptorSetLayoutBinding binds[2]{};
    for (int i = 0; i < 2; ++i) {
        binds[i].binding = static_cast<uint32_t>(i);
        binds[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        binds[i].descriptorCount = 1;
        binds[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo sli{};
    sli.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    sli.bindingCount = 2;
    sli.pBindings = binds;
    VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorSetLayout(ctx.device, &sli, nullptr,
                                         &set_layout));
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    bool ok = create_compute_pipeline(ctx, set_layout, &layout, &pipeline,
                                      spv);
    VkDescriptorPool pool = VK_NULL_HANDLE;
    ok = ok && create_pool(ctx, &pool);
    VkDescriptorSet set = VK_NULL_HANDLE;
    if (ok) {
        VkDescriptorSetAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ai.descriptorPool = pool;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &set_layout;
        ok = vkAllocateDescriptorSets(ctx.device, &ai, &set) == VK_SUCCESS;
    }
    Image src{}, dst{};
    ok = ok &&
         create_image(ctx, 8, 8, VK_FORMAT_R8G8B8A8_UNORM, usage, &src) ==
             VK_SUCCESS;
    ok = ok &&
         create_image(ctx, 8, 8, VK_FORMAT_R8G8B8A8_UNORM, usage, &dst) ==
             VK_SUCCESS;
    const std::vector<uint8_t> pat = pattern(9);
    ok = ok && upload_image(ctx, &src, pat);
    std::vector<uint8_t> dpat(8 * 8 * 4, 0x5a);
    ok = ok && upload_image(ctx, &dst, dpat);
    if (ok) {
        VkDescriptorImageInfo si1{};
        si1.imageView = src.view;
        si1.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
        VkDescriptorImageInfo si2{};
        si2.imageView = dst.view;
        si2.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
        VkWriteDescriptorSet w[2]{};
        for (int i = 0; i < 2; ++i) {
            w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w[i].dstSet = set;
            w[i].dstBinding = static_cast<uint32_t>(i);
            w[i].descriptorCount = 1;
            w[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        }
        w[0].pImageInfo = &si1;
        w[1].pImageInfo = &si2;
        vkUpdateDescriptorSets(ctx.device, 2, w, 0, nullptr);
        ok = vkResetCommandBuffer(ctx.cb, 0) == VK_SUCCESS;
        VkCommandBufferBeginInfo begin{};
        begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        ok = ok && vkBeginCommandBuffer(ctx.cb, &begin) == VK_SUCCESS;
        vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        vkCmdBindDescriptorSets(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                layout, 0, 1, &set, 0, nullptr);
        vkCmdDispatch(ctx.cb, 1, 1, 1);
        ok = ok && vkEndCommandBuffer(ctx.cb) == VK_SUCCESS && submit(ctx);
    }
    std::vector<uint8_t> got(8 * 8 * 4);
    ok = ok && readback_image(ctx, &dst, &got);
    if (ok) {
        // Out-of-range write discarded (all other dst texels stay 0x5a) and
        // out-of-range read returns zero so texel (0,0) becomes zero.
        bool match = true;
        for (size_t i = 0; i < 4; ++i) match = match && got[i] == 0;
        for (size_t i = 4; i < got.size(); ++i)
            match = match && got[i] == 0x5a;
        const std::string label = ctx.image_robust_ext
                                      ? "VK_EXT_image_robustness"
                                      : "robustImageAccess2";
        EXPECT(match, (label + " OOB zero/discard exact").c_str());
        if (match) {
            dump_bytes(got);
            std::printf("%s: OOB zero/discard exact%s\n", label.c_str(),
                        ctx.sim ? " (RTL backend)" : "");
        } else {
            ok = false;
        }
    }
    destroy_image(ctx, &src);
    destroy_image(ctx, &dst);
    if (pool) vkDestroyDescriptorPool(ctx.device, pool, nullptr);
    if (pipeline) vkDestroyPipeline(ctx.device, pipeline, nullptr);
    if (layout) vkDestroyPipelineLayout(ctx.device, layout, nullptr);
    vkDestroyDescriptorSetLayout(ctx.device, set_layout, nullptr);
    return ok;
}

int main() {
    Ctx ctx;
    if (!ctx.init()) {
        std::fprintf(stderr, "test_robust_descriptor: setup failed\n");
        return 1;
    }
    bool ok = test_robust_buffer(ctx);
    ok = test_image_arrays(ctx) && ok;
    ok = test_runtime_arrays(ctx) && ok;
    ok = test_runtime_bad_image(ctx) && ok;
    ok = test_dynamic_offsets(ctx) && ok;
    ctx.destroy();
    // A rejected dynamic-offset submission marks that device lost; verify it
    // on a fresh device after the payload/dump device is gone.
    Ctx neg;
    if (!neg.init()) {
        std::fprintf(stderr, "test_robust_descriptor: negative setup failed\n");
        return 1;
    }
    ok = test_dynamic_offset_range_rejection(neg) && ok;
    neg.destroy();
    Ctx r2;
    if (!r2.init(true)) {
        std::fprintf(stderr, "test_robust_descriptor: robust2 setup failed\n");
        return 1;
    }
    ok = test_robust2_partial(r2) && ok;
    ok = test_robust_image_access2(r2) && ok;
    r2.destroy();
    // VK_EXT_image_robustness extension + nested robustImageAccess feature
    // path with the same out-of-range storage-image semantics (no *2 bits).
    Ctx ir;
    if (!ir.init(false, true)) {
        std::fprintf(stderr, "test_robust_descriptor: image robustness setup "
                             "failed\n");
        return 1;
    }
    ok = test_robust_image_access2(ir) && ok;
    ir.destroy();
    if (const char* dump = std::getenv("AURORA_ROBUST_DUMP")) {
        std::ofstream f(dump, std::ios::binary);
        if (f) {
            f.write(reinterpret_cast<const char*>(g_dump.data()),
                    static_cast<std::streamsize>(g_dump.size() * 4));
        }
    }
    EXPECT(aurora_icd_live_objects() == 0, "ICD leaves no live objects");
    if (g_failures || !ok) {
        std::fprintf(stderr, "test_robust_descriptor: %d failure(s)\n",
                     g_failures);
        return 1;
    }
    std::printf("test_robust_descriptor: PASS%s\n",
                ctx.sim ? " (RTL backend)" : "");
    return 0;
}
