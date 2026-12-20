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

    bool init() {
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
        f2.pNext = &di;
        di.pNext = &rob2;

        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = 0;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        const char* exts[] = {"VK_EXT_descriptor_indexing",
                              "VK_EXT_robustness2"};
        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.enabledExtensionCount = 2;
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
    VkMemoryAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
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

bool create_compute_pipeline(Ctx& ctx, VkDescriptorSetLayout set_layout,
                             VkPipelineLayout* layout, VkPipeline* pipeline,
                             const std::string& spv_path) {
    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &set_layout;
    VK_CHECK(vkCreatePipelineLayout(ctx.device, &pli, nullptr, layout));
    std::vector<uint8_t> spv = read_file(spv_path);
    if (spv.empty()) {
        std::fprintf(stderr, "FAIL: cannot read %s\n", spv_path.c_str());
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
                     spv_path.c_str(), static_cast<int>(r));
        return false;
    }
    return true;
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
    sli.bindingCount = 3;
    sli.pBindings = binds;
    sli.pNext = &fi;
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
    bi[1] = {VK_NULL_HANDLE, 0, 0};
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
        VkDescriptorBufferInfo nul{VK_NULL_HANDLE, 0, 0};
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
    sli.bindingCount = 8;
    sli.pBindings = binds;
    sli.pNext = &fi;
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

}  // namespace

int main() {
    Ctx ctx;
    if (!ctx.init()) {
        std::fprintf(stderr, "test_robust_descriptor: setup failed\n");
        return 1;
    }
    bool ok = test_robust_buffer(ctx);
    ok = test_image_arrays(ctx) && ok;
    ctx.destroy();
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
