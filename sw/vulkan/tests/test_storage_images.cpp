// Storage-image tests for the Aurora ICD, linked directly against
// libvulkan_aurora.so.
//
// Covers the G5 general-compute storage-image increment:
//   * VK_IMAGE_USAGE_STORAGE_BIT image + view + STORAGE_IMAGE descriptor and
//     pipeline-layout/descriptor-type validation;
//   * a compute shader that reads one RGBA8 storage image and writes another
//     through the AISA LDG/STG path (OpImageRead/OpImageWrite/OpImageQuerySize),
//     with an exact byte comparison after vkCmdCopyImageToBuffer;
//   * loud rejection of unsupported formats (RGBA32F), mipmapped storage
//     images, a STORAGE_IMAGE descriptor over an image without STORAGE usage,
//     and a shader/layout descriptor-type mismatch.
//
// The shader is the 1-D variant so the same binary runs on the RefBackend and
// on the RTL SimBackend (whose host-launch path is Nx1x1).
#include <vulkan/vulkan.h>

#include <algorithm>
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

constexpr uint32_t kW = 8;
constexpr uint32_t kH = 8;
constexpr size_t kBytes = kW * kH * 4;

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
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(phys, &props);
        EXPECT(props.limits.maxPerStageDescriptorStorageImages >= 1,
               "storage images are advertised per stage");
        EXPECT(props.limits.storageImageSampleCounts == VK_SAMPLE_COUNT_1_BIT,
               "storageImageSampleCounts is 1x only");
        VkPhysicalDeviceFeatures feats{};
        vkGetPhysicalDeviceFeatures(phys, &feats);
        EXPECT(feats.shaderStorageImageExtendedFormats == VK_TRUE,
               "shaderStorageImageExtendedFormats advertised for R32_UINT");
        EXPECT(feats.fragmentStoresAndAtomics == VK_TRUE &&
                   feats.vertexPipelineStoresAndAtomics == VK_TRUE,
               "graphics-stage storage/atomic core features advertised");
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
        VkPhysicalDeviceShaderAtomicFloatFeaturesEXT atomic_f32{};
        atomic_f32.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT;
        atomic_f32.shaderBufferFloat32Atomics = VK_TRUE;
        atomic_f32.shaderBufferFloat32AtomicAdd = VK_TRUE;
        atomic_f32.shaderSharedFloat32Atomics = VK_TRUE;
        atomic_f32.shaderSharedFloat32AtomicAdd = VK_TRUE;
        atomic_f32.shaderImageFloat32Atomics = VK_TRUE;
        atomic_f32.shaderImageFloat32AtomicAdd = VK_TRUE;
        VkPhysicalDeviceShaderAtomicFloat2FeaturesEXT atomic_f32_2{};
        atomic_f32_2.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_2_FEATURES_EXT;
        atomic_f32_2.shaderBufferFloat32AtomicMinMax = VK_TRUE;
        atomic_f32_2.shaderSharedFloat32AtomicMinMax = VK_TRUE;
        atomic_f32_2.shaderImageFloat32AtomicMinMax = VK_TRUE;
        atomic_f32.pNext = &atomic_f32_2;
        const char* atomic_exts[] = {"VK_EXT_shader_atomic_float",
                                     "VK_EXT_shader_atomic_float2"};
        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.pEnabledFeatures = &enabled;
        dci.enabledExtensionCount = 2;
        dci.ppEnabledExtensionNames = atomic_exts;
        dci.pNext = &atomic_f32;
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

struct Image {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
};

struct Buffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    void* mapped = nullptr;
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
    return true;
}

void destroy_buffer(Ctx& ctx, Buffer* b) {
    if (b->mapped) vkUnmapMemory(ctx.device, b->memory);
    if (b->buffer) vkDestroyBuffer(ctx.device, b->buffer, nullptr);
    if (b->memory) vkFreeMemory(ctx.device, b->memory, nullptr);
    *b = Buffer{};
}

// Returns the VkResult so negative tests can assert rejection without
// aborting the harness.
VkResult create_image(Ctx& ctx, uint32_t w, uint32_t h, VkFormat format,
                      VkImageUsageFlags usage, uint32_t mips, Image* out) {
    VkImageCreateInfo ii{};
    ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ii.imageType = VK_IMAGE_TYPE_2D;
    ii.format = format;
    ii.extent = {w, h, 1};
    ii.mipLevels = mips;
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
    vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, mips, 0, 1};
    r = vkCreateImageView(ctx.device, &vi, nullptr, &out->view);
    return r;
}

void destroy_image(Ctx& ctx, Image* img) {
    if (img->view) vkDestroyImageView(ctx.device, img->view, nullptr);
    if (img->image) vkDestroyImage(ctx.device, img->image, nullptr);
    if (img->memory) vkFreeMemory(ctx.device, img->memory, nullptr);
    *img = Image{};
}

void barrier(VkCommandBuffer cb, VkImage image, VkImageLayout from,
             VkImageLayout to, VkAccessFlags src, VkAccessFlags dst) {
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
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0,
                         nullptr, 1, &b);
}

bool submit(Ctx& ctx) {
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &ctx.cb;
    VkResult r = vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE);
    if (r != VK_SUCCESS) return false;
    return vkQueueWaitIdle(ctx.queue) == VK_SUCCESS;
}

struct Pipeline {
    VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VkDescriptorSet set = VK_NULL_HANDLE;
};

bool create_pipeline(Ctx& ctx, Pipeline* p, VkDescriptorType binding0,
                     const std::string& spv_path) {
    VkDescriptorSetLayoutBinding binds[2]{};
    binds[0].binding = 0;
    binds[0].descriptorType = binding0;
    binds[0].descriptorCount = 1;
    binds[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    binds[1].binding = 1;
    binds[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    binds[1].descriptorCount = 1;
    binds[1].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    VkDescriptorSetLayoutCreateInfo sli{};
    sli.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    sli.bindingCount = 2;
    sli.pBindings = binds;
    VK_CHECK(vkCreateDescriptorSetLayout(ctx.device, &sli, nullptr,
                                         &p->set_layout));
    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &p->set_layout;
    VK_CHECK(vkCreatePipelineLayout(ctx.device, &pli, nullptr, &p->layout));

    VkDescriptorPoolSize sizes[2]{};
    sizes[0].type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    sizes[0].descriptorCount = 4;
    sizes[1].type = binding0;
    sizes[1].descriptorCount = 4;
    VkDescriptorPoolCreateInfo dpi{};
    dpi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpi.maxSets = 2;
    dpi.poolSizeCount = 2;
    dpi.pPoolSizes = sizes;
    VK_CHECK(vkCreateDescriptorPool(ctx.device, &dpi, nullptr, &p->pool));
    VkDescriptorSetAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ai.descriptorPool = p->pool;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &p->set_layout;
    VK_CHECK(vkAllocateDescriptorSets(ctx.device, &ai, &p->set));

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
    cpi.layout = p->layout;
    VkResult r = vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1,
                                          &cpi, nullptr, &p->pipeline);
    vkDestroyShaderModule(ctx.device, module, nullptr);
    return r == VK_SUCCESS;
}

void destroy_pipeline(Ctx& ctx, Pipeline* p) {
    if (p->pipeline) vkDestroyPipeline(ctx.device, p->pipeline, nullptr);
    if (p->pool) vkDestroyDescriptorPool(ctx.device, p->pool, nullptr);
    if (p->layout) vkDestroyPipelineLayout(ctx.device, p->layout, nullptr);
    if (p->set_layout)
        vkDestroyDescriptorSetLayout(ctx.device, p->set_layout, nullptr);
    *p = Pipeline{};
}

void write_storage_impl(Ctx& ctx, Pipeline& p, uint32_t binding,
                        VkImageView view, VkSampler sampler) {
    VkDescriptorImageInfo ii{};
    ii.sampler = sampler;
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
void write_storage(Ctx& ctx, Pipeline& p, uint32_t binding,
                   VkImageView view) {
    write_storage_impl(ctx, p, binding, view, VK_NULL_HANDLE);
}

void write_storage_buffer(Ctx& ctx, Pipeline& p, uint32_t binding,
                          VkBuffer buffer, VkDeviceSize range) {
    VkDescriptorBufferInfo bi{};
    bi.buffer = buffer;
    bi.offset = 0;
    bi.range = range;
    VkWriteDescriptorSet w{};
    w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w.dstSet = p.set;
    w.dstBinding = binding;
    w.descriptorCount = 1;
    w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    w.pBufferInfo = &bi;
    vkUpdateDescriptorSets(ctx.device, 1, &w, 0, nullptr);
}

// G5.xa R32_UINT storage-image pipeline: three storage images (src/dst/atom)
// and two storage buffers (deterministic output and contention old values).
bool create_r32_pipeline(Ctx& ctx, Pipeline* p, const std::string& spv_path) {
    VkDescriptorSetLayoutBinding binds[5]{};
    for (uint32_t i = 0; i < 5; ++i) {
        binds[i].binding = i;
        binds[i].descriptorType = i < 3 ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
                                       : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        binds[i].descriptorCount = 1;
        binds[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo sli{};
    sli.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    sli.bindingCount = 5;
    sli.pBindings = binds;
    if (vkCreateDescriptorSetLayout(ctx.device, &sli, nullptr,
                                    &p->set_layout) != VK_SUCCESS)
        return false;
    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &p->set_layout;
    if (vkCreatePipelineLayout(ctx.device, &pli, nullptr, &p->layout) !=
        VK_SUCCESS)
        return false;
    VkDescriptorPoolSize sizes[2]{};
    sizes[0].type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    sizes[0].descriptorCount = 4;
    sizes[1].type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    sizes[1].descriptorCount = 4;
    VkDescriptorPoolCreateInfo dpi{};
    dpi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpi.maxSets = 2;
    dpi.poolSizeCount = 2;
    dpi.pPoolSizes = sizes;
    if (vkCreateDescriptorPool(ctx.device, &dpi, nullptr, &p->pool) !=
        VK_SUCCESS)
        return false;
    VkDescriptorSetAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ai.descriptorPool = p->pool;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &p->set_layout;
    if (vkAllocateDescriptorSets(ctx.device, &ai, &p->set) != VK_SUCCESS)
        return false;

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
    if (vkCreateShaderModule(ctx.device, &smi, nullptr, &module) !=
        VK_SUCCESS)
        return false;
    VkComputePipelineCreateInfo cpi{};
    cpi.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpi.stage.module = module;
    cpi.stage.pName = "main";
    cpi.layout = p->layout;
    VkResult r = vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1,
                                          &cpi, nullptr, &p->pipeline);
    vkDestroyShaderModule(ctx.device, module, nullptr);
    return r == VK_SUCCESS;
}

// Generic compute pipeline for the bounded storage-image formats: the
// descriptor set layout mirrors the exact binding-type vector used by the
// shader (storage images followed by storage buffers).
bool create_pipeline_with_types(Ctx& ctx, Pipeline* p,
                                const std::vector<VkDescriptorType>& types,
                                const std::string& spv_path) {
    std::vector<VkDescriptorSetLayoutBinding> binds(types.size());
    for (uint32_t i = 0; i < types.size(); ++i) {
        binds[i].binding = i;
        binds[i].descriptorType = types[i];
        binds[i].descriptorCount = 1;
        binds[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo sli{};
    sli.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    sli.bindingCount = static_cast<uint32_t>(types.size());
    sli.pBindings = binds.data();
    if (vkCreateDescriptorSetLayout(ctx.device, &sli, nullptr,
                                    &p->set_layout) != VK_SUCCESS)
        return false;
    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &p->set_layout;
    if (vkCreatePipelineLayout(ctx.device, &pli, nullptr, &p->layout) !=
        VK_SUCCESS)
        return false;
    VkDescriptorPoolSize sizes[2]{};
    sizes[0].type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    sizes[0].descriptorCount = 8;
    sizes[1].type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    sizes[1].descriptorCount = 8;
    VkDescriptorPoolCreateInfo dpi{};
    dpi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpi.maxSets = 2;
    dpi.poolSizeCount = 2;
    dpi.pPoolSizes = sizes;
    if (vkCreateDescriptorPool(ctx.device, &dpi, nullptr, &p->pool) !=
        VK_SUCCESS)
        return false;
    VkDescriptorSetAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ai.descriptorPool = p->pool;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &p->set_layout;
    if (vkAllocateDescriptorSets(ctx.device, &ai, &p->set) != VK_SUCCESS)
        return false;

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
    if (vkCreateShaderModule(ctx.device, &smi, nullptr, &module) !=
        VK_SUCCESS)
        return false;
    VkComputePipelineCreateInfo cpi{};
    cpi.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpi.stage.module = module;
    cpi.stage.pName = "main";
    cpi.layout = p->layout;
    VkResult r = vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1,
                                          &cpi, nullptr, &p->pipeline);
    vkDestroyShaderModule(ctx.device, module, nullptr);
    return r == VK_SUCCESS;
}

// Records and submits just the dispatch.  Kept separate from the readback
// barrier so the dispatch observes the pre-copy layout; the ICD applies image
// layout transitions in command-stream order at execution time.
bool dispatch_only(Ctx& ctx, Pipeline& p, VkResult* submit_result = nullptr) {
    if (vkResetCommandBuffer(ctx.cb, 0) != VK_SUCCESS) return false;
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    if (vkBeginCommandBuffer(ctx.cb, &bi) != VK_SUCCESS) return false;
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
    vkCmdBindDescriptorSets(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout,
                            0, 1, &p.set, 0, nullptr);
    vkCmdDispatch(ctx.cb, 1, 1, 1);
    if (vkEndCommandBuffer(ctx.cb) != VK_SUCCESS) return false;
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &ctx.cb;
    VkResult r = vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE);
    if (submit_result) *submit_result = r;
    if (r != VK_SUCCESS) return true;
    return vkQueueWaitIdle(ctx.queue) == VK_SUCCESS;
}

bool copy_out(Ctx& ctx, Image& dst, Buffer& readback) {
    if (vkResetCommandBuffer(ctx.cb, 0) != VK_SUCCESS) return false;
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    if (vkBeginCommandBuffer(ctx.cb, &bi) != VK_SUCCESS) return false;
    barrier(ctx.cb, dst.image, VK_IMAGE_LAYOUT_GENERAL,
            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
    VkBufferImageCopy region{};
    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.imageExtent = {kW, kH, 1};
    vkCmdCopyImageToBuffer(ctx.cb, dst.image,
                           VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           readback.buffer, 1, &region);
    if (vkEndCommandBuffer(ctx.cb) != VK_SUCCESS) return false;
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &ctx.cb;
    if (vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE) != VK_SUCCESS)
        return false;
    return vkQueueWaitIdle(ctx.queue) == VK_SUCCESS;
}

// Independent CPU reference for the bounded R32_UINT image contract:
// little-endian 32-bit texels, out-of-range reads return raw zero (which the
// shader expands to (0,0,0,1)), stores/atomics discard out-of-range accesses,
// and atomics implement the eight unsigned 32-bit RMW selectors.
uint32_t r32_load(const std::vector<uint32_t>& image, uint32_t w, uint32_t h,
                  int x, int y) {
    if (x < 0 || y < 0 || static_cast<uint32_t>(x) >= w ||
        static_cast<uint32_t>(y) >= h)
        return 0;
    return image[static_cast<uint32_t>(y) * w +
                 static_cast<uint32_t>(x)];
}

// selector matches aisa::atom: 0 ADD, 1 MIN, 2 MAX, 3 AND, 4 OR, 5 XOR,
// 6 EXCH, 7 CAS.
uint32_t r32_atomic(std::vector<uint32_t>& image, uint32_t w, uint32_t h,
                    int x, int y, unsigned selector, uint32_t v,
                    uint32_t cmp) {
    if (x < 0 || y < 0 || static_cast<uint32_t>(x) >= w ||
        static_cast<uint32_t>(y) >= h)
        return 0;
    const size_t off = static_cast<uint32_t>(y) * w +
                       static_cast<uint32_t>(x);
    const uint32_t old = image[off];
    uint32_t next = old;
    switch (selector) {
        case 0: next = old + v; break;
        case 1: next = std::min(old, v); break;
        case 2: next = std::max(old, v); break;
        case 3: next = old & v; break;
        case 4: next = old | v; break;
        case 5: next = old ^ v; break;
        case 6: next = v; break;
        case 7: next = old == cmp ? v : old; break;
        default: break;
    }
    image[off] = next;
    return old;
}

constexpr uint32_t kR32W = 8;
constexpr uint32_t kR32H = 5;
constexpr size_t kR32Texels = kR32W * kR32H;
constexpr size_t kR32ImageBytes = kR32Texels * 4;
constexpr uint32_t kR32Lanes = 32;
constexpr size_t kR32OutWords = 640;
constexpr size_t kR32OutBytes = kR32OutWords * 4;
constexpr size_t kR32ContWords = 32;
constexpr size_t kR32ContBytes = kR32ContWords * 4;
constexpr size_t kR32DumpBytes = kR32ImageBytes * 2 + kR32OutBytes;

// Independent CPU reference conversions for the G5.xc RGBA16F storage slice.
// IEEE binary16 <-> binary32 with round-to-nearest-even, subnormal support,
// overflow to infinity and canonical quiet NaN (sign preserved, payload 0x200).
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

constexpr uint32_t kS32W = 8;
constexpr uint32_t kS32H = 4;
constexpr uint32_t kS32Lanes = 32;
constexpr size_t kS32Texels = kS32W * kS32H;
constexpr size_t kS32ImageBytes = kS32Texels * 4;
constexpr size_t kS32OutWords = 320;
constexpr size_t kS32OutBytes = kS32OutWords * 4;
constexpr size_t kS32DumpBytes = kS32ImageBytes + kS32OutBytes;

constexpr uint32_t kF16W = 8;
constexpr uint32_t kF16H = 4;
constexpr uint32_t kF16Lanes = 32;
constexpr size_t kF16Texels = kF16W * kF16H;
constexpr size_t kF16ImageBytes = kF16Texels * 8;
constexpr size_t kF16InWords = 128;
constexpr size_t kF16InBytes = kF16InWords * 4;
constexpr size_t kF16OutWords = 320;
constexpr size_t kF16OutBytes = kF16OutWords * 4;
constexpr size_t kF16DumpBytes = kF16ImageBytes + kF16OutBytes;

// Feature/usage visibility for a storage-image-only format plus the common
// create matrix (transfer-only accepted as a size-compatible copy endpoint;
// sampled/mipmapped/colour-attachment usage rejected).
void check_storage_only_format(Ctx& ctx, VkFormat fmt, const char* name,
                               bool atomic, VkImageUsageFlags usage,
                               bool sampled_path = false) {
    VkFormatProperties fp{};
    vkGetPhysicalDeviceFormatProperties(ctx.phys, fmt, &fp);
    const VkFormatFeatureFlags need =
        VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT |
        VK_FORMAT_FEATURE_TRANSFER_SRC_BIT |
        VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
    EXPECT((fp.linearTilingFeatures & need) == need,
           (std::string(name) + " advertises storage/transfer features")
               .c_str());
    EXPECT(((fp.linearTilingFeatures &
             VK_FORMAT_FEATURE_STORAGE_IMAGE_ATOMIC_BIT) != 0) == atomic,
           (std::string(name) + " atomic feature claim matches slice")
               .c_str());
    EXPECT((fp.linearTilingFeatures &
            VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT) != 0,
           (std::string(name) +
            " advertises mandatory colour-attachment features")
               .c_str());
    EXPECT((fp.linearTilingFeatures &
            VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) != 0,
           (std::string(name) +
            " advertises mandatory sampled-image features")
               .c_str());
    (void)sampled_path;
    VkImageFormatProperties ifp{};
    EXPECT(vkGetPhysicalDeviceImageFormatProperties(
               ctx.phys, fmt, VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_LINEAR,
               usage, 0, &ifp) == VK_SUCCESS,
           (std::string(name) + " storage image format query succeeds")
               .c_str());
    EXPECT(ifp.maxMipLevels == 1 && ifp.maxArrayLayers == 1 &&
               (ifp.sampleCounts & VK_SAMPLE_COUNT_1_BIT) != 0,
           (std::string(name) +
            " query reports one mip, one layer, 1x only")
               .c_str());
    {
        Image bad{};
        EXPECT(create_image(ctx, kS32W, kS32H, fmt,
                            VK_IMAGE_USAGE_SAMPLED_BIT | usage, 1,
                            &bad) == VK_SUCCESS,
               (std::string(name) +
                " combined SAMPLED+storage usage is accepted")
                   .c_str());
        destroy_image(ctx, &bad);
    }
    {
        Image img{};
        const VkResult r = create_image(
            ctx, kS32W, kS32H, fmt,
            VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
            1, &img);
        EXPECT(r == VK_SUCCESS,
               (std::string(name) +
                " transfer-only usage is accepted (size-compatible copy "
                "endpoint)")
                   .c_str());
        destroy_image(ctx, &img);
    }
    {
        Image bad{};
        const VkResult r = create_image(ctx, kS32W, kS32H, fmt, usage, 2,
                                        &bad);
        EXPECT(r != VK_SUCCESS,
               (std::string(name) + " mipmapped storage image is rejected")
                   .c_str());
        destroy_image(ctx, &bad);
    }
    {
        Image bad{};
        EXPECT(create_image(ctx, kS32W, kS32H, fmt,
                            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | usage, 1,
                            &bad) == VK_SUCCESS,
               (std::string(name) +
                " combined colour-attachment+storage usage is accepted")
                   .c_str());
        destroy_image(ctx, &bad);
    }
}

bool test_r32_storage_images(Ctx& ctx) {
    const std::string spv =
        std::string(AURORA_SPV_DIR) + "/storage_image_r32.spv";
    const std::string bad_spv =
        std::string(AURORA_SPV_DIR) + "/storage_image_r32_bad_format.spv";
    const VkImageUsageFlags usage = VK_IMAGE_USAGE_STORAGE_BIT |
                                    VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                    VK_IMAGE_USAGE_TRANSFER_DST_BIT;

    // ---- feature / format queries ---------------------------------------
    VkFormatProperties fp{};
    vkGetPhysicalDeviceFormatProperties(ctx.phys, VK_FORMAT_R32_UINT, &fp);
    const VkFormatFeatureFlags r32_need =
        VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT |
        VK_FORMAT_FEATURE_STORAGE_IMAGE_ATOMIC_BIT |
        VK_FORMAT_FEATURE_TRANSFER_SRC_BIT |
        VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
    EXPECT((fp.linearTilingFeatures & r32_need) == r32_need,
           "R32_UINT advertises storage/atomic/transfer features");
    EXPECT((fp.linearTilingFeatures &
            (VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
             VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT)) ==
               (VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
                VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT),
           "R32_UINT advertises mandatory sampled and colour-attachment "
           "features");
    VkImageFormatProperties ifp{};
    EXPECT(vkGetPhysicalDeviceImageFormatProperties(
               ctx.phys, VK_FORMAT_R32_UINT, VK_IMAGE_TYPE_2D,
               VK_IMAGE_TILING_LINEAR, usage, 0, &ifp) == VK_SUCCESS,
           "R32_UINT storage image format query succeeds");
    EXPECT(ifp.maxMipLevels == 1 && ifp.maxArrayLayers == 1 &&
               (ifp.sampleCounts & VK_SAMPLE_COUNT_1_BIT) != 0,
           "R32_UINT query reports one mip, one layer, 1x only");

    // ---- negative create/usage matrix -----------------------------------
    {
        Image bad{};
        EXPECT(create_image(ctx, kR32W, kR32H, VK_FORMAT_R32_UINT,
                            VK_IMAGE_USAGE_SAMPLED_BIT | usage, 1,
                            &bad) == VK_SUCCESS,
               "R32_UINT with SAMPLED usage accepted (mandatory format)");
        destroy_image(ctx, &bad);
    }
    {
        Image xfer{};
        EXPECT(create_image(ctx, kR32W, kR32H, VK_FORMAT_R32_UINT,
                            VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                            1, &xfer) == VK_SUCCESS,
               "R32_UINT transfer-only image accepted for size-compatible "
               "copies");
        destroy_image(ctx, &xfer);
    }
    {
        Image bad{};
        EXPECT(create_image(ctx, kR32W, kR32H, VK_FORMAT_R32_UINT, usage, 2,
                            &bad) != VK_SUCCESS,
               "mipmapped R32_UINT storage image is rejected");
        destroy_image(ctx, &bad);
    }
    {
        Image bad{};
        EXPECT(create_image(ctx, kR32W, kR32H, VK_FORMAT_R32_UINT,
                            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | usage, 1,
                            &bad) == VK_SUCCESS,
               "R32_UINT colour-attachment usage accepted (mandatory format)");
        destroy_image(ctx, &bad);
    }
    {
        Pipeline bad{};
        const bool made = create_r32_pipeline(ctx, &bad, bad_spv);
        EXPECT(!made, "R32f storage-image shader is rejected loudly");
        destroy_pipeline(ctx, &bad);
    }

    // ---- positive load/store/atomic round trip --------------------------
    Image src{}, dst{}, atom{};
    Buffer src_upload{}, dst_upload{}, atom_upload{}, dst_read{}, atom_read{},
        out_buf{}, cont_buf{};
    bool setup = true;
    setup = setup &&
            create_image(ctx, kR32W, kR32H, VK_FORMAT_R32_UINT, usage, 1,
                         &src) == VK_SUCCESS;
    setup = setup &&
            create_image(ctx, kR32W, kR32H, VK_FORMAT_R32_UINT, usage, 1,
                         &dst) == VK_SUCCESS;
    setup = setup &&
            create_image(ctx, kR32W, kR32H, VK_FORMAT_R32_UINT, usage, 1,
                         &atom) == VK_SUCCESS;
    setup = setup &&
            make_buffer(ctx, kR32ImageBytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                        &src_upload);
    setup = setup &&
            make_buffer(ctx, kR32ImageBytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                        &dst_upload);
    setup = setup &&
            make_buffer(ctx, kR32ImageBytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                        &atom_upload);
    setup = setup &&
            make_buffer(ctx, kR32ImageBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                        &dst_read);
    setup = setup &&
            make_buffer(ctx, kR32ImageBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                        &atom_read);
    setup = setup &&
            make_buffer(ctx, kR32OutBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                        &out_buf);
    setup = setup &&
            make_buffer(ctx, kR32ContBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                        &cont_buf);
    EXPECT(setup, "R32 storage-image test resources created");
    if (!setup) return false;

    std::vector<uint32_t> src_words(kR32Texels), dst_words(kR32Texels),
        atom_words(kR32Texels);
    for (uint32_t i = 0; i < kR32Texels; ++i) {
        src_words[i] = 0x10203040u + i * 0x01030507u;
        dst_words[i] = 0xCCCC0000u + i;
        if (i < kR32Lanes)
            atom_words[i] = 0x80000000u + i;
        else if (i == kR32Lanes)
            atom_words[i] = 0;  // contention texel (0,4)
        else
            atom_words[i] = 0xDEAD0000u + i;
    }
    std::memcpy(src_upload.mapped, src_words.data(), kR32ImageBytes);
    std::memcpy(dst_upload.mapped, dst_words.data(), kR32ImageBytes);
    std::memcpy(atom_upload.mapped, atom_words.data(), kR32ImageBytes);
    std::memset(out_buf.mapped, 0, kR32OutBytes);
    std::memset(cont_buf.mapped, 0, kR32ContBytes);
    std::memset(dst_read.mapped, 0, kR32ImageBytes);
    std::memset(atom_read.mapped, 0, kR32ImageBytes);

    // Upload all three images and transition to GENERAL.
    bool upload_ok = vkResetCommandBuffer(ctx.cb, 0) == VK_SUCCESS;
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    upload_ok = upload_ok && vkBeginCommandBuffer(ctx.cb, &bi) == VK_SUCCESS;
    if (upload_ok) {
        Image* imgs[3] = {&src, &dst, &atom};
        for (Image* im : imgs)
            barrier(ctx.cb, im->image, VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0,
                    VK_ACCESS_TRANSFER_WRITE_BIT);
        Buffer* ups[3] = {&src_upload, &dst_upload, &atom_upload};
        for (size_t i = 0; i < 3; ++i) {
            VkBufferImageCopy r{};
            r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            r.imageExtent = {kR32W, kR32H, 1};
            vkCmdCopyBufferToImage(ctx.cb, ups[i]->buffer, imgs[i]->image,
                                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1,
                                   &r);
        }
        barrier(ctx.cb, src.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_ACCESS_SHADER_READ_BIT);
        barrier(ctx.cb, dst.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_ACCESS_SHADER_WRITE_BIT);
        barrier(ctx.cb, atom.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        upload_ok = upload_ok && vkEndCommandBuffer(ctx.cb) == VK_SUCCESS;
    }
    EXPECT(upload_ok && submit(ctx), "R32 storage-image upload submitted");

    Pipeline pipe{};
    const bool pipe_ok = create_r32_pipeline(ctx, &pipe, spv);
    EXPECT(pipe_ok, "R32 storage-image pipeline created");
    bool dispatch_ok = pipe_ok;
    if (pipe_ok) {
        write_storage(ctx, pipe, 0, src.view);
        write_storage(ctx, pipe, 1, dst.view);
        write_storage(ctx, pipe, 2, atom.view);
        write_storage_buffer(ctx, pipe, 3, out_buf.buffer, kR32OutBytes);
        write_storage_buffer(ctx, pipe, 4, cont_buf.buffer, kR32ContBytes);
        dispatch_ok = dispatch_only(ctx, pipe);
    }
    EXPECT(dispatch_ok, "R32 storage-image atomic dispatch succeeded");

    // Read back both images through the transfer path.
    bool rb_ok = vkResetCommandBuffer(ctx.cb, 0) == VK_SUCCESS;
    if (rb_ok)
        rb_ok = vkBeginCommandBuffer(ctx.cb, &bi) == VK_SUCCESS;
    if (rb_ok) {
        barrier(ctx.cb, dst.image, VK_IMAGE_LAYOUT_GENERAL,
                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
        barrier(ctx.cb, atom.image, VK_IMAGE_LAYOUT_GENERAL,
                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
        VkBufferImageCopy r{};
        r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        r.imageExtent = {kR32W, kR32H, 1};
        vkCmdCopyImageToBuffer(ctx.cb, dst.image,
                               VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               dst_read.buffer, 1, &r);
        vkCmdCopyImageToBuffer(ctx.cb, atom.image,
                               VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               atom_read.buffer, 1, &r);
        rb_ok = rb_ok && vkEndCommandBuffer(ctx.cb) == VK_SUCCESS;
    }
    EXPECT(rb_ok && submit(ctx), "R32 storage-image readback submitted");

    if (dispatch_ok && rb_ok && pipe_ok) {
        const uint32_t* out_words =
            static_cast<const uint32_t*>(out_buf.mapped);
        const uint32_t* cont_words =
            static_cast<const uint32_t*>(cont_buf.mapped);
        const uint32_t* got_dst =
            static_cast<const uint32_t*>(dst_read.mapped);
        const uint32_t* got_atom =
            static_cast<const uint32_t*>(atom_read.mapped);

        std::vector<uint32_t> exp_dst = dst_words;
        std::vector<uint32_t> exp_atom = atom_words;
        std::vector<uint32_t> exp_old(kR32Lanes * 9, 0);
        std::vector<uint32_t> exp_final(kR32Lanes, 0);
        for (uint32_t i = 0; i < kR32Lanes; ++i) {
            const int x = static_cast<int>(i & 7u);
            const int y = static_cast<int>(i >> 3u);
            exp_dst[i] = src_words[i] ^ 0x11223344u;
            uint32_t* o = &exp_old[i * 9];
            o[0] = r32_atomic(exp_atom, kR32W, kR32H, x, y, 0,
                              0x01020304u, 0);
            o[1] = r32_atomic(exp_atom, kR32W, kR32H, x, y, 1,
                              0x7FFFFFF0u, 0);
            o[2] = r32_atomic(exp_atom, kR32W, kR32H, x, y, 2,
                              0x80000010u, 0);
            o[3] = r32_atomic(exp_atom, kR32W, kR32H, x, y, 3,
                              0xF0F0F0F0u, 0);
            o[4] = r32_atomic(exp_atom, kR32W, kR32H, x, y, 4,
                              0x0F0F0005u, 0);
            o[5] = r32_atomic(exp_atom, kR32W, kR32H, x, y, 5,
                              0xA5A5000Fu, 0);
            o[6] = r32_atomic(exp_atom, kR32W, kR32H, x, y, 6,
                              0xDEADBEEFu ^ i, 0);
            o[7] = r32_atomic(exp_atom, kR32W, kR32H, x, y, 7,
                              0x12345678u + i, 0xDEADBEEFu ^ i);
            o[8] = r32_atomic(exp_atom, kR32W, kR32H, x, y, 7,
                              0xFFFFFFFFu, 0xDEADBEEFu ^ i);
            exp_final[i] =
                r32_load(exp_atom, kR32W, kR32H, x, y);
        }
        for (uint32_t k = 0; k < kR32Lanes; ++k)
            (void)r32_atomic(exp_atom, kR32W, kR32H, 0, 4, 0, 1u, 0);
        // Contention lane observations are order-free; the final counter is
        // deterministic (32 lanes each add 1 to the initially zero texel).
        std::vector<uint32_t> cont_old(cont_words, cont_words + kR32Lanes);
        std::sort(cont_old.begin(), cont_old.end());
        bool cont_ok = true;
        for (uint32_t i = 0; i < kR32Lanes; ++i)
            if (cont_old[i] != i) cont_ok = false;
        for (uint32_t i = 0; i < kR32Lanes; ++i)
            if (out_words[608 + i] != kR32Lanes) cont_ok = false;
        EXPECT(cont_ok, "R32 contended atomicAdd old values/final counter");

        int bad = 0;
        for (uint32_t i = 0; i < kR32Lanes; ++i) {
            if (out_words[i * 4 + 0] != src_words[i] ||
                out_words[i * 4 + 1] != 0 || out_words[i * 4 + 2] != 0 ||
                out_words[i * 4 + 3] != 1)
                ++bad;
            if (out_words[448 + i * 4 + 0] != 0 ||
                out_words[448 + i * 4 + 1] != 0 ||
                out_words[448 + i * 4 + 2] != 0 ||
                out_words[448 + i * 4 + 3] != 1)
                ++bad;
            for (uint32_t k = 0; k < 9; ++k)
                if (out_words[128 + i * 9 + k] != exp_old[i * 9 + k])
                    ++bad;
            if (out_words[416 + i] != exp_final[i]) ++bad;
            if (out_words[576 + i] != 0) ++bad;
            if (got_dst[i] != exp_dst[i]) ++bad;
            if (got_atom[i] != exp_atom[i]) ++bad;
        }
        for (uint32_t i = kR32Lanes; i < kR32Texels; ++i) {
            if (got_dst[i] != exp_dst[i]) ++bad;
            if (got_atom[i] != exp_atom[i]) ++bad;
        }
        EXPECT(bad == 0, ("R32 storage-image model mismatches: " +
                          std::to_string(bad)).c_str());
        if (bad == 0) {
            std::printf("  R32 storage images: load/store + 8 atomics x %u "
                        "lanes exact\n", kR32Lanes);
        }
        if (const char* dump = std::getenv("AURORA_VK_STORAGE_OUT")) {
            if (dump[0]) {
                std::ofstream f(dump, std::ios::binary);
                f.write(reinterpret_cast<const char*>(dst_read.mapped),
                        kR32ImageBytes);
                f.write(reinterpret_cast<const char*>(atom_read.mapped),
                        kR32ImageBytes);
                f.write(reinterpret_cast<const char*>(out_buf.mapped),
                        kR32OutBytes);
                EXPECT(f.good(), "R32 storage-image dump written");
            }
        }
        (void)kR32DumpBytes;
    }

    destroy_pipeline(ctx, &pipe);
    destroy_image(ctx, &src);
    destroy_image(ctx, &dst);
    destroy_image(ctx, &atom);
    destroy_buffer(ctx, &src_upload);
    destroy_buffer(ctx, &dst_upload);
    destroy_buffer(ctx, &atom_upload);
    destroy_buffer(ctx, &dst_read);
    destroy_buffer(ctx, &atom_read);
    destroy_buffer(ctx, &out_buf);
    destroy_buffer(ctx, &cont_buf);
    return true;
}

bool test_r32sint_storage_images(Ctx& ctx) {
    const std::string spv =
        std::string(AURORA_SPV_DIR) + "/storage_image_r32sint.spv";
    const std::string atomic_spv =
        std::string(AURORA_SPV_DIR) + "/storage_image_r32sint_atomic.spv";
    const VkImageUsageFlags usage = VK_IMAGE_USAGE_STORAGE_BIT |
                                    VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                    VK_IMAGE_USAGE_TRANSFER_DST_BIT;

    check_storage_only_format(ctx, VK_FORMAT_R32_SINT, "R32_SINT", true,
                              usage);
    {
        Pipeline good{};
        const bool made = create_pipeline_with_types(
            ctx, &good,
            {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
             VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
             VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
             VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
            atomic_spv);
        EXPECT(made, "R32_SINT image atomics pipeline created");
        destroy_pipeline(ctx, &good);
    }

    Image src{}, dst{};
    Buffer src_upload{}, dst_upload{}, dst_read{}, out_buf{};
    bool setup = true;
    setup = setup &&
            create_image(ctx, kS32W, kS32H, VK_FORMAT_R32_SINT, usage, 1,
                         &src) == VK_SUCCESS;
    setup = setup &&
            create_image(ctx, kS32W, kS32H, VK_FORMAT_R32_SINT, usage, 1,
                         &dst) == VK_SUCCESS;
    setup = setup &&
            make_buffer(ctx, kS32ImageBytes,
                        VK_BUFFER_USAGE_TRANSFER_SRC_BIT, &src_upload);
    setup = setup &&
            make_buffer(ctx, kS32ImageBytes,
                        VK_BUFFER_USAGE_TRANSFER_SRC_BIT, &dst_upload);
    setup = setup &&
            make_buffer(ctx, kS32ImageBytes,
                        VK_BUFFER_USAGE_TRANSFER_DST_BIT, &dst_read);
    setup = setup &&
            make_buffer(ctx, kS32OutBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                        &out_buf);
    EXPECT(setup, "R32_SINT storage-image test resources created");
    if (!setup) return false;

    std::vector<uint32_t> src_words(kS32Texels), dst_words(kS32Texels);
    for (uint32_t i = 0; i < kS32Texels; ++i) {
        src_words[i] = (i & 1u)
                           ? 0xFF000000u + i * 0x01020304u
                           : 0x80000000u + i * 0x0F0F0F0Fu;
        dst_words[i] = 0xCCCC0000u + i;
    }
    std::memcpy(src_upload.mapped, src_words.data(), kS32ImageBytes);
    std::memcpy(dst_upload.mapped, dst_words.data(), kS32ImageBytes);
    std::memset(dst_read.mapped, 0, kS32ImageBytes);
    std::memset(out_buf.mapped, 0, kS32OutBytes);

    bool upload_ok = vkResetCommandBuffer(ctx.cb, 0) == VK_SUCCESS;
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    upload_ok = upload_ok && vkBeginCommandBuffer(ctx.cb, &bi) == VK_SUCCESS;
    if (upload_ok) {
        barrier(ctx.cb, src.image, VK_IMAGE_LAYOUT_UNDEFINED,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0,
                VK_ACCESS_TRANSFER_WRITE_BIT);
        barrier(ctx.cb, dst.image, VK_IMAGE_LAYOUT_UNDEFINED,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0,
                VK_ACCESS_TRANSFER_WRITE_BIT);
        VkBufferImageCopy r{};
        r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        r.imageExtent = {kS32W, kS32H, 1};
        vkCmdCopyBufferToImage(ctx.cb, src_upload.buffer, src.image,
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &r);
        vkCmdCopyBufferToImage(ctx.cb, dst_upload.buffer, dst.image,
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &r);
        barrier(ctx.cb, src.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_ACCESS_SHADER_READ_BIT);
        barrier(ctx.cb, dst.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_ACCESS_SHADER_WRITE_BIT);
        upload_ok = upload_ok && vkEndCommandBuffer(ctx.cb) == VK_SUCCESS;
    }
    EXPECT(upload_ok && submit(ctx), "R32_SINT storage-image upload submitted");

    Pipeline pipe{};
    const bool pipe_ok = create_pipeline_with_types(
        ctx, &pipe,
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
         VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
        spv);
    EXPECT(pipe_ok, "R32_SINT storage-image pipeline created");
    bool dispatch_ok = pipe_ok;
    if (pipe_ok) {
        write_storage(ctx, pipe, 0, src.view);
        write_storage(ctx, pipe, 1, dst.view);
        write_storage_buffer(ctx, pipe, 2, out_buf.buffer, kS32OutBytes);
        dispatch_ok = dispatch_only(ctx, pipe);
    }
    EXPECT(dispatch_ok, "R32_SINT storage-image dispatch succeeded");

    bool rb_ok = vkResetCommandBuffer(ctx.cb, 0) == VK_SUCCESS;
    if (rb_ok) rb_ok = vkBeginCommandBuffer(ctx.cb, &bi) == VK_SUCCESS;
    if (rb_ok) {
        barrier(ctx.cb, dst.image, VK_IMAGE_LAYOUT_GENERAL,
                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
        VkBufferImageCopy r{};
        r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        r.imageExtent = {kS32W, kS32H, 1};
        vkCmdCopyImageToBuffer(ctx.cb, dst.image,
                               VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               dst_read.buffer, 1, &r);
        rb_ok = rb_ok && vkEndCommandBuffer(ctx.cb) == VK_SUCCESS;
    }
    EXPECT(rb_ok && submit(ctx), "R32_SINT storage-image readback submitted");

    if (dispatch_ok && rb_ok && pipe_ok) {
        const uint32_t* out_words =
            static_cast<const uint32_t*>(out_buf.mapped);
        const uint32_t* got_dst =
            static_cast<const uint32_t*>(dst_read.mapped);
        int bad = 0;
        for (uint32_t i = 0; i < kS32Lanes; ++i) {
            if (out_words[i * 4 + 0] != src_words[i] ||
                out_words[i * 4 + 1] != 0 || out_words[i * 4 + 2] != 0 ||
                out_words[i * 4 + 3] != 1)
                ++bad;
            if (out_words[128 + i * 4 + 0] != 0 ||
                out_words[128 + i * 4 + 1] != 0 ||
                out_words[128 + i * 4 + 2] != 0 ||
                out_words[128 + i * 4 + 3] != 1)
                ++bad;
            if (out_words[256 + i * 2 + 0] != kS32W ||
                out_words[256 + i * 2 + 1] != kS32H)
                ++bad;
            const uint32_t expect_dst = src_words[i] + i;
            if (got_dst[i] != expect_dst) ++bad;
        }
        EXPECT(bad == 0, ("R32_SINT storage-image model mismatches: " +
                          std::to_string(bad)).c_str());
        if (bad == 0) {
            std::printf("  R32_SINT storage images: load/store + imageSize "
                        "x %u lanes exact\n", kS32Lanes);
        }
        if (const char* dump = std::getenv("AURORA_VK_STORAGE_OUT")) {
            if (dump[0]) {
                std::ofstream f(dump, std::ios::binary | std::ios::app);
                f.write(reinterpret_cast<const char*>(dst_read.mapped),
                        kS32ImageBytes);
                f.write(reinterpret_cast<const char*>(out_buf.mapped),
                        kS32OutBytes);
                EXPECT(f.good(), "R32_SINT storage-image dump appended");
            }
        }
    }

    destroy_pipeline(ctx, &pipe);
    destroy_image(ctx, &src);
    destroy_image(ctx, &dst);
    destroy_buffer(ctx, &src_upload);
    destroy_buffer(ctx, &dst_upload);
    destroy_buffer(ctx, &dst_read);
    destroy_buffer(ctx, &out_buf);
    return true;
}


// S6.1 signed R32_SINT image atomics: independent CPU reference helpers.
int32_t u32_signed(uint32_t u) {
    int32_t v = 0;
    std::memcpy(&v, &u, 4);
    return v;
}
uint32_t smin_bits(uint32_t a, uint32_t b) {
    return u32_signed(a) < u32_signed(b) ? a : b;
}
uint32_t smax_bits(uint32_t a, uint32_t b) {
    return u32_signed(a) > u32_signed(b) ? a : b;
}

constexpr uint32_t kS32AW = 8;
constexpr uint32_t kS32AH = 4;
constexpr uint32_t kS32ALanes = 32;
constexpr size_t kS32ATexels = kS32AW * kS32AH;
constexpr size_t kS32AImageBytes = kS32ATexels * 4;
constexpr size_t kS32AOutWords = 608;
constexpr size_t kS32AOutBytes = kS32AOutWords * 4;
constexpr size_t kS32ADumpBytes =
    kS32AImageBytes * 2 + kS32AOutBytes;

bool test_r32sint_atomic_images(Ctx& ctx) {
    const std::string spv =
        std::string(AURORA_SPV_DIR) + "/storage_image_r32sint_atomic.spv";
    const VkImageUsageFlags usage = VK_IMAGE_USAGE_STORAGE_BIT |
                                    VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                    VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    Image src{}, dst{}, atom{};
    Buffer src_upload{}, dst_upload{}, atom_upload{}, dst_read{},
        atom_read{}, out_buf{};
    bool setup = true;
    setup = setup &&
            create_image(ctx, kS32AW, kS32AH, VK_FORMAT_R32_SINT, usage, 1,
                         &src) == VK_SUCCESS;
    setup = setup &&
            create_image(ctx, kS32AW, kS32AH, VK_FORMAT_R32_SINT, usage, 1,
                         &dst) == VK_SUCCESS;
    setup = setup &&
            create_image(ctx, kS32AW, kS32AH, VK_FORMAT_R32_SINT, usage, 1,
                         &atom) == VK_SUCCESS;
    setup = setup &&
            make_buffer(ctx, kS32AImageBytes,
                        VK_BUFFER_USAGE_TRANSFER_SRC_BIT, &src_upload);
    setup = setup &&
            make_buffer(ctx, kS32AImageBytes,
                        VK_BUFFER_USAGE_TRANSFER_SRC_BIT, &dst_upload);
    setup = setup &&
            make_buffer(ctx, kS32AImageBytes,
                        VK_BUFFER_USAGE_TRANSFER_SRC_BIT, &atom_upload);
    setup = setup &&
            make_buffer(ctx, kS32AImageBytes,
                        VK_BUFFER_USAGE_TRANSFER_DST_BIT, &dst_read);
    setup = setup &&
            make_buffer(ctx, kS32AImageBytes,
                        VK_BUFFER_USAGE_TRANSFER_DST_BIT, &atom_read);
    setup = setup &&
            make_buffer(ctx, kS32AOutBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                        &out_buf);
    EXPECT(setup, "R32_SINT atomic resources created");
    if (!setup) return false;

    std::vector<uint32_t> src_words(kS32ATexels), dst_words(kS32ATexels),
        atom_words(kS32ATexels);
    for (uint32_t i = 0; i < kS32ATexels; ++i) {
        src_words[i] = (0x10203040u + i * 0x01030507u) & 0xFFFFFFFFu;
        dst_words[i] = (0xCCCC0000u + i) & 0xFFFFFFFFu;
        atom_words[i] = i < kS32ALanes ? (0x80000000u + i) & 0xFFFFFFFFu
                                       : (0xDEAD0000u + i) & 0xFFFFFFFFu;
    }
    std::memcpy(src_upload.mapped, src_words.data(), kS32AImageBytes);
    std::memcpy(dst_upload.mapped, dst_words.data(), kS32AImageBytes);
    std::memcpy(atom_upload.mapped, atom_words.data(), kS32AImageBytes);
    std::memset(out_buf.mapped, 0, kS32AOutBytes);

    bool upload_ok = vkResetCommandBuffer(ctx.cb, 0) == VK_SUCCESS;
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    upload_ok = upload_ok && vkBeginCommandBuffer(ctx.cb, &bi) == VK_SUCCESS;
    if (upload_ok) {
        Image* imgs[3] = {&src, &dst, &atom};
        Buffer* srcs[3] = {&src_upload, &dst_upload, &atom_upload};
        for (int k = 0; k < 3; ++k) {
            barrier(ctx.cb, imgs[k]->image, VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0,
                    VK_ACCESS_TRANSFER_WRITE_BIT);
            VkBufferImageCopy r{};
            r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            r.imageExtent = {kS32AW, kS32AH, 1};
            vkCmdCopyBufferToImage(ctx.cb, srcs[k]->buffer, imgs[k]->image,
                                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1,
                                   &r);
        }
        barrier(ctx.cb, src.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_ACCESS_SHADER_READ_BIT);
        for (int k = 1; k < 3; ++k)
            barrier(ctx.cb, imgs[k]->image,
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_TRANSFER_WRITE_BIT,
                    VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT);
        upload_ok = upload_ok && vkEndCommandBuffer(ctx.cb) == VK_SUCCESS;
    }
    EXPECT(upload_ok && submit(ctx), "R32_SINT atomic upload submitted");

    Pipeline pipe{};
    const bool pipe_ok = create_pipeline_with_types(
        ctx, &pipe,
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
         VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
         VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
        spv);
    EXPECT(pipe_ok, "R32_SINT atomic pipeline created");
    bool dispatch_ok = pipe_ok;
    if (pipe_ok) {
        write_storage(ctx, pipe, 0, src.view);
        write_storage(ctx, pipe, 1, dst.view);
        write_storage(ctx, pipe, 2, atom.view);
        write_storage_buffer(ctx, pipe, 3, out_buf.buffer, kS32AOutBytes);
        dispatch_ok = dispatch_only(ctx, pipe);
    }
    EXPECT(dispatch_ok, "R32_SINT atomic dispatch succeeded");

    bool rb_ok = vkResetCommandBuffer(ctx.cb, 0) == VK_SUCCESS;
    if (rb_ok) rb_ok = vkBeginCommandBuffer(ctx.cb, &bi) == VK_SUCCESS;
    if (rb_ok) {
        Image* imgs[2] = {&dst, &atom};
        Buffer* dsts[2] = {&dst_read, &atom_read};
        for (int k = 0; k < 2; ++k) {
            barrier(ctx.cb, imgs[k]->image, VK_IMAGE_LAYOUT_GENERAL,
                    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
            VkBufferImageCopy r{};
            r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            r.imageExtent = {kS32AW, kS32AH, 1};
            vkCmdCopyImageToBuffer(ctx.cb, imgs[k]->image,
                                   VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   dsts[k]->buffer, 1, &r);
        }
        rb_ok = rb_ok && vkEndCommandBuffer(ctx.cb) == VK_SUCCESS;
    }
    EXPECT(rb_ok && submit(ctx), "R32_SINT atomic readback submitted");

    if (dispatch_ok && rb_ok && pipe_ok) {
        const uint32_t* out_words =
            static_cast<const uint32_t*>(out_buf.mapped);
        const uint32_t* got_dst =
            static_cast<const uint32_t*>(dst_read.mapped);
        const uint32_t* got_atom =
            static_cast<const uint32_t*>(atom_read.mapped);
        std::vector<uint32_t> exp_dst = dst_words;
        std::vector<uint32_t> exp_atom = atom_words;
        std::vector<uint32_t> exp_out(kS32AOutWords, 0);
        for (uint32_t i = 0; i < kS32ALanes; ++i) {
            uint32_t v = src_words[i];
            exp_out[i * 4 + 0] = v;
            exp_out[i * 4 + 1] = 0;
            exp_out[i * 4 + 2] = 0;
            exp_out[i * 4 + 3] = 1;
            exp_out[448 + i * 4 + 0] = 0;
            exp_out[448 + i * 4 + 1] = 0;
            exp_out[448 + i * 4 + 2] = 0;
            exp_out[448 + i * 4 + 3] = 1;
            exp_dst[i] = (v ^ 0x11223344u) & 0xFFFFFFFFu;
            uint32_t* oldv = &exp_out[128 + i * 9];
            oldv[0] = exp_atom[i];
            exp_atom[i] = (exp_atom[i] + 0x01020304u) & 0xFFFFFFFFu;
            oldv[1] = exp_atom[i];
            exp_atom[i] = smin_bits(exp_atom[i], 0x7FFFFFF0u);
            oldv[2] = exp_atom[i];
            exp_atom[i] = smax_bits(exp_atom[i], 0x80000000u);
            oldv[3] = exp_atom[i];
            exp_atom[i] &= 0x70F0F0F0u;
            oldv[4] = exp_atom[i];
            exp_atom[i] |= 0x0F0F0005u;
            oldv[5] = exp_atom[i];
            exp_atom[i] ^= 0x05A5000Fu;
            oldv[6] = exp_atom[i];
            const uint32_t exval = (0x5EADBEEFu ^ i) & 0xFFFFFFFFu;
            exp_atom[i] = exval;
            oldv[7] = exp_atom[i];
            if (exp_atom[i] == exval)
                exp_atom[i] = (0x12345678u + i) & 0xFFFFFFFFu;
            oldv[8] = exp_atom[i];
            if (exp_atom[i] == exval) exp_atom[i] = 0x7FFFFFFFu;
            exp_out[416 + i] = exp_atom[i];
            exp_out[576 + i] = 0;
        }
        int bad = 0;
        for (size_t i = 0; i < kS32ATexels; ++i) {
            if (got_dst[i] != exp_dst[i]) ++bad;
            if (got_atom[i] != exp_atom[i]) ++bad;
        }
        for (size_t i = 0; i < kS32AOutWords; ++i)
            if (out_words[i] != exp_out[i]) ++bad;
        EXPECT(bad == 0, ("R32_SINT atomic model mismatches: " +
                          std::to_string(bad)).c_str());
        if (bad == 0)
            std::printf("  R32_SINT storage images: signed atomics x %u "
                        "lanes exact\n", kS32ALanes);
        if (const char* dump = std::getenv("AURORA_VK_STORAGE_OUT")) {
            if (dump[0]) {
                std::ofstream f(dump, std::ios::binary | std::ios::app);
                f.write(reinterpret_cast<const char*>(dst_read.mapped),
                        kS32AImageBytes);
                f.write(reinterpret_cast<const char*>(atom_read.mapped),
                        kS32AImageBytes);
                f.write(reinterpret_cast<const char*>(out_buf.mapped),
                        kS32AOutBytes);
                EXPECT(f.good(), "R32_SINT atomic dump appended");
            }
        }
        (void)kS32ADumpBytes;
    }

    destroy_pipeline(ctx, &pipe);
    destroy_image(ctx, &src);
    destroy_image(ctx, &dst);
    destroy_image(ctx, &atom);
    destroy_buffer(ctx, &src_upload);
    destroy_buffer(ctx, &dst_upload);
    destroy_buffer(ctx, &atom_upload);
    destroy_buffer(ctx, &dst_read);
    destroy_buffer(ctx, &atom_read);
    destroy_buffer(ctx, &out_buf);
    return true;
}

constexpr uint32_t kR8W = 8;
constexpr uint32_t kR8H = 4;
constexpr uint32_t kR8Lanes = 32;
constexpr size_t kR8Texels = kR8W * kR8H;
constexpr size_t kR8ImageBytes = kR8Texels * 4;
constexpr size_t kR8OutWords = 320;
constexpr size_t kR8OutBytes = kR8OutWords * 4;
constexpr size_t kR8DumpBytes = kR8ImageBytes + kR8OutBytes;

int clamp_s8(int v) { return std::max(-128, std::min(127, v)); }
int clamp_u8(int v) { return std::max(0, std::min(255, v)); }

uint8_t byte_at(uint32_t word, int c) {
    return static_cast<uint8_t>((word >> (8 * c)) & 0xFFu);
}
int unpack_component(uint32_t word, int c, bool is_signed) {
    uint8_t b = byte_at(word, c);
    if (is_signed && (b & 0x80u)) return static_cast<int>(b) - 256;
    return static_cast<int>(b);
}
uint32_t pack_components(int c0, int c1, int c2, int c3, bool is_signed) {
    int vals[4] = {c0, c1, c2, c3};
    uint32_t word = 0;
    for (int c = 0; c < 4; ++c) {
        int v = vals[c];
        if (is_signed) {
            v = clamp_s8(v);
            if (v < 0) v += 256;
        } else {
            v = clamp_u8(v);
        }
        word |= (static_cast<uint32_t>(v) & 0xFFu) << (8 * c);
    }
    return word;
}

bool test_rgba8_int_storage_images(Ctx& ctx, bool is_signed) {
    const char* name = is_signed ? "RGBA8_SINT" : "RGBA8_UINT";
    const VkFormat fmt = is_signed ? VK_FORMAT_R8G8B8A8_SINT
                                   : VK_FORMAT_R8G8B8A8_UINT;
    const std::string spv = std::string(AURORA_SPV_DIR) +
        (is_signed ? "/storage_image_rgba8_sint.spv"
                   : "/storage_image_rgba8_uint.spv");
    const VkImageUsageFlags usage = VK_IMAGE_USAGE_STORAGE_BIT |
                                    VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                    VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    check_storage_only_format(ctx, fmt, name, false, usage, true);
    // The same RGBA8 integer format remains valid on the sampled path
    // without STORAGE usage (the format/usage echo is bidirectional).
    {
        Image sampled{};
        const VkResult sr = create_image(
            ctx, kR8W, kR8H, fmt,
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                VK_IMAGE_USAGE_TRANSFER_DST_BIT,
            1, &sampled);
        EXPECT(sr == VK_SUCCESS,
               (std::string(name) + " sampled-only usage remains accepted")
                   .c_str());
        destroy_image(ctx, &sampled);
    }

    Image src{}, dst{};
    Buffer src_upload{}, dst_upload{}, dst_read{}, out_buf{};
    bool setup = true;
    setup = setup &&
            create_image(ctx, kR8W, kR8H, fmt, usage, 1, &src) == VK_SUCCESS;
    setup = setup &&
            create_image(ctx, kR8W, kR8H, fmt, usage, 1, &dst) == VK_SUCCESS;
    setup = setup &&
            make_buffer(ctx, kR8ImageBytes,
                        VK_BUFFER_USAGE_TRANSFER_SRC_BIT, &src_upload);
    setup = setup &&
            make_buffer(ctx, kR8ImageBytes,
                        VK_BUFFER_USAGE_TRANSFER_SRC_BIT, &dst_upload);
    setup = setup &&
            make_buffer(ctx, kR8ImageBytes,
                        VK_BUFFER_USAGE_TRANSFER_DST_BIT, &dst_read);
    setup = setup &&
            make_buffer(ctx, kR8OutBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                        &out_buf);
    EXPECT(setup, (std::string(name) + " resources created").c_str());
    if (!setup) return false;

    std::vector<uint32_t> src_words(kR8Texels), dst_words(kR8Texels);
    for (uint32_t i = 0; i < kR8Texels; ++i) {
        src_words[i] = (0x10203040u + i * 0x01030507u) & 0xFFFFFFFFu;
        dst_words[i] = 0xCCCCCCCCu;
    }
    std::memcpy(src_upload.mapped, src_words.data(), kR8ImageBytes);
    std::memcpy(dst_upload.mapped, dst_words.data(), kR8ImageBytes);
    std::memset(out_buf.mapped, 0, kR8OutBytes);

    bool upload_ok = vkResetCommandBuffer(ctx.cb, 0) == VK_SUCCESS;
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    upload_ok = upload_ok && vkBeginCommandBuffer(ctx.cb, &bi) == VK_SUCCESS;
    if (upload_ok) {
        barrier(ctx.cb, src.image, VK_IMAGE_LAYOUT_UNDEFINED,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0,
                VK_ACCESS_TRANSFER_WRITE_BIT);
        barrier(ctx.cb, dst.image, VK_IMAGE_LAYOUT_UNDEFINED,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0,
                VK_ACCESS_TRANSFER_WRITE_BIT);
        VkBufferImageCopy r{};
        r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        r.imageExtent = {kR8W, kR8H, 1};
        vkCmdCopyBufferToImage(ctx.cb, src_upload.buffer, src.image,
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &r);
        vkCmdCopyBufferToImage(ctx.cb, dst_upload.buffer, dst.image,
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &r);
        barrier(ctx.cb, src.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_ACCESS_SHADER_READ_BIT);
        barrier(ctx.cb, dst.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_ACCESS_SHADER_WRITE_BIT);
        upload_ok = upload_ok && vkEndCommandBuffer(ctx.cb) == VK_SUCCESS;
    }
    EXPECT(upload_ok && submit(ctx),
           (std::string(name) + " upload submitted").c_str());

    Pipeline pipe{};
    const bool pipe_ok = create_pipeline_with_types(
        ctx, &pipe,
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
         VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
        spv);
    EXPECT(pipe_ok, (std::string(name) + " pipeline created").c_str());
    bool dispatch_ok = pipe_ok;
    if (pipe_ok) {
        write_storage(ctx, pipe, 0, src.view);
        write_storage(ctx, pipe, 1, dst.view);
        write_storage_buffer(ctx, pipe, 2, out_buf.buffer, kR8OutBytes);
        dispatch_ok = dispatch_only(ctx, pipe);
    }
    EXPECT(dispatch_ok, (std::string(name) + " dispatch succeeded").c_str());

    bool rb_ok = vkResetCommandBuffer(ctx.cb, 0) == VK_SUCCESS;
    if (rb_ok) rb_ok = vkBeginCommandBuffer(ctx.cb, &bi) == VK_SUCCESS;
    if (rb_ok) {
        barrier(ctx.cb, dst.image, VK_IMAGE_LAYOUT_GENERAL,
                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
        VkBufferImageCopy r{};
        r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        r.imageExtent = {kR8W, kR8H, 1};
        vkCmdCopyImageToBuffer(ctx.cb, dst.image,
                               VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               dst_read.buffer, 1, &r);
        rb_ok = rb_ok && vkEndCommandBuffer(ctx.cb) == VK_SUCCESS;
    }
    EXPECT(rb_ok && submit(ctx),
           (std::string(name) + " readback submitted").c_str());

    if (dispatch_ok && rb_ok && pipe_ok) {
        const uint32_t* out_words =
            static_cast<const uint32_t*>(out_buf.mapped);
        const uint32_t* got_dst =
            static_cast<const uint32_t*>(dst_read.mapped);
        std::vector<uint32_t> exp_dst = dst_words;
        std::vector<uint32_t> exp_out(kR8OutWords, 0);
        for (uint32_t i = 0; i < kR8Lanes; ++i) {
            uint32_t sw = src_words[i];
            int c[4];
            for (int k = 0; k < 4; ++k) {
                c[k] = unpack_component(sw, k, is_signed);
                exp_out[i * 4 + k] = static_cast<uint32_t>(c[k]);
            }
            for (uint32_t k = 0; k < 4; ++k)
                exp_out[128 + i * 4 + k] = 0;
            exp_out[256 + i * 2 + 0] = kR8W;
            exp_out[256 + i * 2 + 1] = kR8H;
            if (is_signed) {
                exp_dst[i] = pack_components(
                    c[0] - static_cast<int>(i), -c[1],
                    300 - static_cast<int>(i), -300 - static_cast<int>(i),
                    true);
            } else {
                exp_dst[i] = pack_components(
                    c[0] + static_cast<int>(i), c[1] ^ 0xFF,
                    300 + static_cast<int>(i), 0x7FFFFFFF, false);
            }
        }
        int bad = 0;
        for (size_t i = 0; i < kR8Texels; ++i)
            if (got_dst[i] != exp_dst[i]) ++bad;
        for (size_t i = 0; i < kR8OutWords; ++i)
            if (out_words[i] != exp_out[i]) ++bad;
        EXPECT(bad == 0, (std::string(name) +
                          " model mismatches: " + std::to_string(bad))
                             .c_str());
        if (bad == 0)
            std::printf("  %s storage images: packed component load/store "
                        "x %u lanes exact\n", name, kR8Lanes);
        if (const char* dump = std::getenv("AURORA_VK_STORAGE_OUT")) {
            if (dump[0]) {
                std::ofstream f(dump, std::ios::binary | std::ios::app);
                f.write(reinterpret_cast<const char*>(dst_read.mapped),
                        kR8ImageBytes);
                f.write(reinterpret_cast<const char*>(out_buf.mapped),
                        kR8OutBytes);
                EXPECT(f.good(),
                       (std::string(name) + " dump appended").c_str());
            }
        }
        (void)kR8DumpBytes;
    }

    destroy_pipeline(ctx, &pipe);
    destroy_image(ctx, &src);
    destroy_image(ctx, &dst);
    destroy_buffer(ctx, &src_upload);
    destroy_buffer(ctx, &dst_upload);
    destroy_buffer(ctx, &dst_read);
    destroy_buffer(ctx, &out_buf);
    return true;
}

bool test_rgba16f_storage_images(Ctx& ctx) {
    const std::string spv =
        std::string(AURORA_SPV_DIR) + "/storage_image_rgba16f.spv";
    const std::string atomic_spv =
        std::string(AURORA_SPV_DIR) +
        "/storage_image_rgba16f_float_atomic.spv";
    const VkImageUsageFlags usage = VK_IMAGE_USAGE_STORAGE_BIT |
                                    VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                    VK_IMAGE_USAGE_TRANSFER_DST_BIT;

    check_storage_only_format(ctx, VK_FORMAT_R16G16B16A16_SFLOAT, "RGBA16F",
                              false, usage);
    {
        Pipeline bad{};
        const bool made = create_pipeline_with_types(
            ctx, &bad,
            {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
             VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
             VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
             VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
            atomic_spv);
        EXPECT(!made, "RGBA16F float image atomics are rejected loudly");
        destroy_pipeline(ctx, &bad);
    }

    Image src{}, dst{};
    Buffer src_upload{}, dst_upload{}, dst_read{}, out_buf{}, in_buf{};
    bool setup = true;
    setup = setup &&
            create_image(ctx, kF16W, kF16H,
                         VK_FORMAT_R16G16B16A16_SFLOAT, usage, 1,
                         &src) == VK_SUCCESS;
    setup = setup &&
            create_image(ctx, kF16W, kF16H,
                         VK_FORMAT_R16G16B16A16_SFLOAT, usage, 1,
                         &dst) == VK_SUCCESS;
    setup = setup &&
            make_buffer(ctx, kF16ImageBytes,
                        VK_BUFFER_USAGE_TRANSFER_SRC_BIT, &src_upload);
    setup = setup &&
            make_buffer(ctx, kF16ImageBytes,
                        VK_BUFFER_USAGE_TRANSFER_SRC_BIT, &dst_upload);
    setup = setup &&
            make_buffer(ctx, kF16ImageBytes,
                        VK_BUFFER_USAGE_TRANSFER_DST_BIT, &dst_read);
    setup = setup &&
            make_buffer(ctx, kF16OutBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                        &out_buf);
    setup = setup &&
            make_buffer(ctx, kF16InBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                        &in_buf);
    EXPECT(setup, "RGBA16F storage-image test resources created");
    if (!setup) return false;

    static const uint16_t kHalfPatterns[] = {
        0x0000, 0x8000, 0x0001, 0x03ff, 0x0400, 0x3c00, 0xbc00, 0x3c01,
        0x7bff, 0xfbff, 0x7c00, 0xfc00, 0x7e00, 0xfe00, 0x3555, 0x3e00,
        0x0401};
    static const uint32_t kF32Patterns[] = {
        0x00000000u, 0x80000000u, 0x00000001u, 0x007fffffu, 0x00800000u,
        0x33000000u, 0x33000001u, 0x33800000u, 0x387fc000u, 0x387fe000u,
        0x38800000u, 0x3f800000u, 0xbf800000u, 0x3f801000u, 0x3f803000u,
        0x477fe000u, 0x477ff000u, 0x47800000u, 0x7f7fffffu, 0xff800000u,
        0x7fc00000u, 0x7f800001u, 0xffc12345u, 0x00000002u, 0x00400000u,
        0x3eaaaaabu, 0x3eaaaaaau, 0x40490fdbu, 0x7f000000u, 0xff000000u};
    constexpr size_t kHalfCount = sizeof(kHalfPatterns) /
                                  sizeof(kHalfPatterns[0]);
    constexpr size_t kF32Count = sizeof(kF32Patterns) /
                                 sizeof(kF32Patterns[0]);
    std::vector<uint16_t> src_half(kF16Texels * 4), dst_half(kF16Texels * 4);
    std::vector<uint32_t> in_bits(kF16Texels * 4);
    for (size_t k = 0; k < src_half.size(); ++k) {
        src_half[k] = kHalfPatterns[(k * 7 + 3) % kHalfCount];
        dst_half[k] = 0xAAAAu;
        in_bits[k] = kF32Patterns[(k * 11 + 5) % kF32Count];
    }
    std::vector<uint8_t> src_bytes(kF16ImageBytes),
        dst_bytes(kF16ImageBytes, 0xEE);
    for (size_t k = 0; k < src_half.size(); ++k) {
        std::memcpy(src_bytes.data() + k * 2, &src_half[k], 2);
        std::memcpy(dst_bytes.data() + k * 2, &dst_half[k], 2);
    }
    std::memcpy(src_upload.mapped, src_bytes.data(), kF16ImageBytes);
    std::memcpy(dst_upload.mapped, dst_bytes.data(), kF16ImageBytes);
    std::memcpy(in_buf.mapped, in_bits.data(), kF16InBytes);
    std::memset(dst_read.mapped, 0, kF16ImageBytes);
    std::memset(out_buf.mapped, 0, kF16OutBytes);

    bool upload_ok = vkResetCommandBuffer(ctx.cb, 0) == VK_SUCCESS;
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    upload_ok = upload_ok && vkBeginCommandBuffer(ctx.cb, &bi) == VK_SUCCESS;
    if (upload_ok) {
        barrier(ctx.cb, src.image, VK_IMAGE_LAYOUT_UNDEFINED,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0,
                VK_ACCESS_TRANSFER_WRITE_BIT);
        barrier(ctx.cb, dst.image, VK_IMAGE_LAYOUT_UNDEFINED,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0,
                VK_ACCESS_TRANSFER_WRITE_BIT);
        VkBufferImageCopy r{};
        r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        r.imageExtent = {kF16W, kF16H, 1};
        vkCmdCopyBufferToImage(ctx.cb, src_upload.buffer, src.image,
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &r);
        vkCmdCopyBufferToImage(ctx.cb, dst_upload.buffer, dst.image,
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &r);
        barrier(ctx.cb, src.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_ACCESS_SHADER_READ_BIT);
        barrier(ctx.cb, dst.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_ACCESS_SHADER_WRITE_BIT);
        upload_ok = upload_ok && vkEndCommandBuffer(ctx.cb) == VK_SUCCESS;
    }
    EXPECT(upload_ok && submit(ctx), "RGBA16F storage-image upload submitted");

    Pipeline pipe{};
    const bool pipe_ok = create_pipeline_with_types(
        ctx, &pipe,
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
         VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
        spv);
    EXPECT(pipe_ok, "RGBA16F storage-image pipeline created");
    bool dispatch_ok = pipe_ok;
    if (pipe_ok) {
        write_storage(ctx, pipe, 0, src.view);
        write_storage(ctx, pipe, 1, dst.view);
        write_storage_buffer(ctx, pipe, 2, out_buf.buffer, kF16OutBytes);
        write_storage_buffer(ctx, pipe, 3, in_buf.buffer, kF16InBytes);
        dispatch_ok = dispatch_only(ctx, pipe);
    }
    EXPECT(dispatch_ok, "RGBA16F storage-image dispatch succeeded");

    bool rb_ok = vkResetCommandBuffer(ctx.cb, 0) == VK_SUCCESS;
    if (rb_ok) rb_ok = vkBeginCommandBuffer(ctx.cb, &bi) == VK_SUCCESS;
    if (rb_ok) {
        barrier(ctx.cb, dst.image, VK_IMAGE_LAYOUT_GENERAL,
                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
        VkBufferImageCopy r{};
        r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        r.imageExtent = {kF16W, kF16H, 1};
        vkCmdCopyImageToBuffer(ctx.cb, dst.image,
                               VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               dst_read.buffer, 1, &r);
        rb_ok = rb_ok && vkEndCommandBuffer(ctx.cb) == VK_SUCCESS;
    }
    EXPECT(rb_ok && submit(ctx), "RGBA16F storage-image readback submitted");

    if (dispatch_ok && rb_ok && pipe_ok) {
        const uint32_t* out_words =
            static_cast<const uint32_t*>(out_buf.mapped);
        const uint8_t* got_dst =
            static_cast<const uint8_t*>(dst_read.mapped);
        int bad = 0;
        for (uint32_t i = 0; i < kF16Lanes; ++i) {
            for (uint32_t c = 0; c < 4; ++c) {
                const size_t k = i * 4 + c;
                if (out_words[k] != ref_f16_to_f32_bits(src_half[k]))
                    ++bad;
                if (out_words[128 + k] != 0) ++bad;
            }
            if (out_words[256 + i * 2 + 0] != kF16W ||
                out_words[256 + i * 2 + 1] != kF16H)
                ++bad;
        }
        std::vector<uint8_t> exp_bytes(kF16ImageBytes);
        for (size_t k = 0; k < dst_half.size(); ++k) {
            const uint16_t h = ref_f32_to_f16_bits(in_bits[k]);
            std::memcpy(exp_bytes.data() + k * 2, &h, 2);
        }
        if (std::memcmp(got_dst, exp_bytes.data(), kF16ImageBytes) != 0) {
            for (size_t k = 0; k < exp_bytes.size(); ++k)
                if (got_dst[k] != exp_bytes[k]) {
                    std::fprintf(stderr,
                                 "  RGBA16F first dst byte mismatch at %zu: "
                                 "%02x != %02x\n",
                                 k, got_dst[k], exp_bytes[k]);
                    break;
                }
            ++bad;
        }
        EXPECT(bad == 0, ("RGBA16F storage-image model mismatches: " +
                          std::to_string(bad)).c_str());
        if (bad == 0) {
            std::printf("  RGBA16F storage images: load/store conversions + "
                        "imageSize x %u lanes exact\n", kF16Lanes);
        }
        if (const char* dump = std::getenv("AURORA_VK_STORAGE_OUT")) {
            if (dump[0]) {
                std::ofstream f(dump, std::ios::binary | std::ios::app);
                f.write(reinterpret_cast<const char*>(dst_read.mapped),
                        kF16ImageBytes);
                f.write(reinterpret_cast<const char*>(out_buf.mapped),
                        kF16OutBytes);
                EXPECT(f.good(), "RGBA16F storage-image dump appended");
            }
        }
    }

    destroy_pipeline(ctx, &pipe);
    destroy_image(ctx, &src);
    destroy_image(ctx, &dst);
    destroy_buffer(ctx, &src_upload);
    destroy_buffer(ctx, &dst_upload);
    destroy_buffer(ctx, &dst_read);
    destroy_buffer(ctx, &out_buf);
    destroy_buffer(ctx, &in_buf);
    return true;
}

// Each descriptor-format mismatch intentionally makes vkQueueSubmit fail, so
// each runs on a fresh device (the ICD marks the device lost on submit error).
void test_r32_descriptor_mismatch(bool r32_shader) {
    Ctx t;
    if (!t.init()) return;
    const std::string r32spv =
        std::string(AURORA_SPV_DIR) + "/storage_image_r32.spv";
    const std::string rg8spv =
        std::string(AURORA_SPV_DIR) + "/storage_image_rtl.spv";
    const VkImageUsageFlags usage = VK_IMAGE_USAGE_STORAGE_BIT |
                                    VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                    VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    Image r32a{}, r32b{}, r32c{}, rg8a{};
    Buffer outb{}, contb{};
    Pipeline p{};
    bool setup = true;
    if (r32_shader) {
        setup = setup &&
                create_image(t, kR32W, kR32H, VK_FORMAT_R32_UINT, usage, 1,
                             &r32a) == VK_SUCCESS;
        setup = setup &&
                create_image(t, kR32W, kR32H, VK_FORMAT_R32_UINT, usage, 1,
                             &r32b) == VK_SUCCESS;
        setup = setup &&
                create_image(t, kR32W, kR32H, VK_FORMAT_R32_UINT, usage, 1,
                             &r32c) == VK_SUCCESS;
        setup = setup &&
                create_image(t, kR32W, kR32H, VK_FORMAT_R8G8B8A8_UNORM, usage,
                             1, &rg8a) == VK_SUCCESS;
        setup = setup &&
                make_buffer(t, kR32OutBytes,
                            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &outb);
        setup = setup &&
                make_buffer(t, kR32ContBytes,
                            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &contb);
        setup = setup && create_r32_pipeline(t, &p, r32spv);
        if (setup) {
            // Binding 0 is RGBA8 while the shader requires R32_UINT.
            write_storage(t, p, 0, rg8a.view);
            write_storage(t, p, 1, r32b.view);
            write_storage(t, p, 2, r32c.view);
            write_storage_buffer(t, p, 3, outb.buffer, kR32OutBytes);
            write_storage_buffer(t, p, 4, contb.buffer, kR32ContBytes);
        }
    } else {
        setup = setup &&
                create_image(t, kR32W, kR32H, VK_FORMAT_R32_UINT, usage, 1,
                             &r32a) == VK_SUCCESS;
        setup = setup &&
                create_image(t, kR32W, kR32H, VK_FORMAT_R32_UINT, usage, 1,
                             &r32b) == VK_SUCCESS;
        setup = setup &&
                create_image(t, kR32W, kR32H, VK_FORMAT_R8G8B8A8_UNORM, usage,
                             1, &rg8a) == VK_SUCCESS;
        setup = setup && create_pipeline(
                             t, &p, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, rg8spv);
        if (setup) {
            // Binding 0 is R32_UINT while the shader requires RGBA8_UNORM.
            write_storage(t, p, 0, r32a.view);
            write_storage(t, p, 1, r32b.view);
        }
    }
    EXPECT(setup, r32_shader
                      ? "R32 descriptor-mismatch setup (R32 shader)"
                      : "R32 descriptor-mismatch setup (RGBA8 shader)");
    if (setup) {
        // The format mismatch is checked at dispatch submit time; images must
        // first be tracked in GENERAL so the failure names the format rather
        // than the layout.
        Image* to_general[] = {&r32a, &r32b, &r32c, &rg8a};
        bool lay_ok = vkResetCommandBuffer(t.cb, 0) == VK_SUCCESS;
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        lay_ok = lay_ok && vkBeginCommandBuffer(t.cb, &bi) == VK_SUCCESS;
        if (lay_ok) {
            for (Image* im : to_general)
                if (im->image)
                    barrier(t.cb, im->image, VK_IMAGE_LAYOUT_UNDEFINED,
                            VK_IMAGE_LAYOUT_GENERAL, 0,
                            VK_ACCESS_SHADER_READ_BIT |
                                VK_ACCESS_SHADER_WRITE_BIT);
            lay_ok = lay_ok && vkEndCommandBuffer(t.cb) == VK_SUCCESS;
        }
        EXPECT(lay_ok && submit(t),
               "R32 mismatch images transitioned to GENERAL");
    }
    if (setup) {
        VkResult submit_result = VK_SUCCESS;
        dispatch_only(t, p, &submit_result);
        EXPECT(submit_result != VK_SUCCESS,
               r32_shader
                   ? "R32 shader over an RGBA8 image view fails loudly"
                   : "RGBA8 shader over an R32_UINT image view fails loudly");
    }
    destroy_pipeline(t, &p);
    destroy_image(t, &r32a);
    destroy_image(t, &r32b);
    destroy_image(t, &r32c);
    destroy_image(t, &rg8a);
    destroy_buffer(t, &outb);
    destroy_buffer(t, &contb);
    t.destroy();
    EXPECT(aurora_icd_live_objects() == 0,
           "R32 mismatch context leaves no live objects");
}

// G5.xc ICD format validation: signed R32_SINT and RGBA16F shaders each
// reject a descriptor bound to a different storage-image format on a fresh
// device (the failed submit marks that device lost).
void test_r32sint_descriptor_mismatch() {
    Ctx t;
    if (!t.init()) return;
    const std::string spv =
        std::string(AURORA_SPV_DIR) + "/storage_image_r32sint.spv";
    const VkImageUsageFlags usage = VK_IMAGE_USAGE_STORAGE_BIT |
                                    VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                    VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    Image wrong{}, good{};
    Buffer outb{};
    Pipeline p{};
    bool setup = true;
    setup = setup &&
            create_image(t, kS32W, kS32H, VK_FORMAT_R32_UINT, usage, 1,
                         &wrong) == VK_SUCCESS;
    setup = setup &&
            create_image(t, kS32W, kS32H, VK_FORMAT_R32_SINT, usage, 1,
                         &good) == VK_SUCCESS;
    setup = setup &&
            make_buffer(t, kS32OutBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                        &outb);
    if (setup)
        setup = create_pipeline_with_types(
            t, &p,
            {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
             VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
             VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
            spv);
    EXPECT(setup, "R32_SINT mismatch setup");
    if (setup) {
        write_storage(t, p, 0, wrong.view);
        write_storage(t, p, 1, good.view);
        write_storage_buffer(t, p, 2, outb.buffer, kS32OutBytes);
        bool lay_ok = vkResetCommandBuffer(t.cb, 0) == VK_SUCCESS;
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        lay_ok = lay_ok && vkBeginCommandBuffer(t.cb, &bi) == VK_SUCCESS;
        if (lay_ok) {
            barrier(t.cb, wrong.image, VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_GENERAL, 0,
                    VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
            barrier(t.cb, good.image, VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_GENERAL, 0,
                    VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
            lay_ok = lay_ok && vkEndCommandBuffer(t.cb) == VK_SUCCESS;
        }
        EXPECT(lay_ok && submit(t), "R32_SINT mismatch images in GENERAL");
    }
    if (setup) {
        VkResult submit_result = VK_SUCCESS;
        dispatch_only(t, p, &submit_result);
        EXPECT(submit_result != VK_SUCCESS,
               "R32_SINT shader over an R32_UINT image fails loudly");
    }
    destroy_pipeline(t, &p);
    destroy_image(t, &wrong);
    destroy_image(t, &good);
    destroy_buffer(t, &outb);
    t.destroy();
    EXPECT(aurora_icd_live_objects() == 0,
           "R32_SINT mismatch context leaves no live objects");
}

void test_rgba16f_descriptor_mismatch() {
    Ctx t;
    if (!t.init()) return;
    const std::string spv =
        std::string(AURORA_SPV_DIR) + "/storage_image_rgba16f.spv";
    const VkImageUsageFlags usage = VK_IMAGE_USAGE_STORAGE_BIT |
                                    VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                    VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    Image wrong{}, good{};
    Buffer outb{}, inb{};
    Pipeline p{};
    bool setup = true;
    setup = setup &&
            create_image(t, kF16W, kF16H, VK_FORMAT_R32_SINT, usage, 1,
                         &wrong) == VK_SUCCESS;
    setup = setup &&
            create_image(t, kF16W, kF16H,
                         VK_FORMAT_R16G16B16A16_SFLOAT, usage, 1,
                         &good) == VK_SUCCESS;
    setup = setup &&
            make_buffer(t, kF16OutBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                        &outb);
    setup = setup &&
            make_buffer(t, kF16InBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                        &inb);
    if (setup)
        setup = create_pipeline_with_types(
            t, &p,
            {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
             VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
             VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
             VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
            spv);
    EXPECT(setup, "RGBA16F mismatch setup");
    if (setup) {
        write_storage(t, p, 0, wrong.view);
        write_storage(t, p, 1, good.view);
        write_storage_buffer(t, p, 2, outb.buffer, kF16OutBytes);
        write_storage_buffer(t, p, 3, inb.buffer, kF16InBytes);
        bool lay_ok = vkResetCommandBuffer(t.cb, 0) == VK_SUCCESS;
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        lay_ok = lay_ok && vkBeginCommandBuffer(t.cb, &bi) == VK_SUCCESS;
        if (lay_ok) {
            barrier(t.cb, wrong.image, VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_GENERAL, 0,
                    VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
            barrier(t.cb, good.image, VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_GENERAL, 0,
                    VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
            lay_ok = lay_ok && vkEndCommandBuffer(t.cb) == VK_SUCCESS;
        }
        EXPECT(lay_ok && submit(t), "RGBA16F mismatch images in GENERAL");
    }
    if (setup) {
        VkResult submit_result = VK_SUCCESS;
        dispatch_only(t, p, &submit_result);
        EXPECT(submit_result != VK_SUCCESS,
               "RGBA16F shader over an R32_SINT image fails loudly");
    }
    destroy_pipeline(t, &p);
    destroy_image(t, &wrong);
    destroy_image(t, &good);
    destroy_buffer(t, &outb);
    destroy_buffer(t, &inb);
    t.destroy();
    EXPECT(aurora_icd_live_objects() == 0,
           "RGBA16F mismatch context leaves no live objects");
}

// Scalar binary32 floating-point atomics: storage-buffer, Workgroup and
// R32_SFLOAT storage-image add/exchange/min/max against an independent CPU
// model.  Every input is a finite exact binary32 value so bit-exact results
// are deterministic on RefBackend and RTL.
constexpr uint32_t kFatW = 32;
constexpr uint32_t kFatH = 4;
constexpr uint32_t kFatLanes = 32;
constexpr size_t kFatImageBytes = kFatW * kFatH * 4;
constexpr size_t kFatDataFloats = 128;
constexpr size_t kFatDataBytes = kFatDataFloats * 4;
constexpr size_t kFatOutFloats = 293;
constexpr size_t kFatOutBytes = kFatOutFloats * 4;

uint32_t f32_bits(float f) {
    uint32_t b = 0;
    std::memcpy(&b, &f, 4);
    return b;
}
float bits_f32(uint32_t b) {
    float f = 0.0f;
    std::memcpy(&f, &b, 4);
    return f;
}
uint32_t f32_add_bits(uint32_t a, uint32_t b) {
    return f32_bits(bits_f32(a) + bits_f32(b));
}
uint32_t f32_min_bits(uint32_t a_bits, uint32_t b_bits) {
    const float a = bits_f32(a_bits);
    const float b = bits_f32(b_bits);
    if (std::isnan(a)) return b_bits;
    if (std::isnan(b)) return a_bits;
    const bool az = (a_bits & 0x7FFFFFFFu) == 0;
    const bool bz = (b_bits & 0x7FFFFFFFu) == 0;
    if (az && bz)
        return ((a_bits | b_bits) & 0x80000000u) ? 0x80000000u : 0u;
    return (a < b) ? a_bits : b_bits;
}
uint32_t f32_max_bits(uint32_t a_bits, uint32_t b_bits) {
    const float a = bits_f32(a_bits);
    const float b = bits_f32(b_bits);
    if (std::isnan(a)) return b_bits;
    if (std::isnan(b)) return a_bits;
    const bool az = (a_bits & 0x7FFFFFFFu) == 0;
    const bool bz = (b_bits & 0x7FFFFFFFu) == 0;
    if (az && bz)
        return ((a_bits & b_bits) & 0x80000000u) ? 0x80000000u : 0u;
    return (a > b) ? a_bits : b_bits;
}

bool test_r32f_float_atomics(Ctx& ctx) {
    const std::string spv =
        std::string(AURORA_SPV_DIR) + "/atomic_float.spv";
    const VkImageUsageFlags usage = VK_IMAGE_USAGE_STORAGE_BIT |
                                    VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                    VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    VkFormatProperties fp{};
    vkGetPhysicalDeviceFormatProperties(ctx.phys, VK_FORMAT_R32_SFLOAT, &fp);
    EXPECT((fp.linearTilingFeatures &
            VK_FORMAT_FEATURE_STORAGE_IMAGE_ATOMIC_BIT) != 0,
           "R32_SFLOAT storage-image atomic feature advertised");
    EXPECT((fp.bufferFeatures &
            VK_FORMAT_FEATURE_STORAGE_TEXEL_BUFFER_ATOMIC_BIT) != 0,
           "R32_SFLOAT storage-texel atomic feature advertised");

    Image img{};
    Buffer data{}, out{}, upload{}, readback{};
    bool setup = true;
    setup = setup &&
            create_image(ctx, kFatW, kFatH, VK_FORMAT_R32_SFLOAT, usage, 1,
                         &img) == VK_SUCCESS;
    setup = setup &&
            make_buffer(ctx, kFatImageBytes,
                        VK_BUFFER_USAGE_TRANSFER_SRC_BIT, &upload);
    setup = setup &&
            make_buffer(ctx, kFatImageBytes,
                        VK_BUFFER_USAGE_TRANSFER_DST_BIT, &readback);
    setup = setup &&
            make_buffer(ctx, kFatDataBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                        &data);
    setup = setup &&
            make_buffer(ctx, kFatOutBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                        &out);
    EXPECT(setup, "R32_SFLOAT float atomic resources created");
    if (!setup) return false;

    std::vector<uint32_t> init_img(kFatW * kFatH, 0);
    std::vector<uint32_t> init_data(kFatDataFloats, 0);
    for (uint32_t x = 0; x < kFatLanes; ++x) {
        init_img[x + 0 * kFatW] = f32_bits(1.0f + float(x) * 0.25f);
        init_img[x + 1 * kFatW] = f32_bits(3.0f - float(x) * 0.125f);
        init_img[x + 2 * kFatW] = f32_bits(8.0f - float(x) * 0.5f);
        init_img[x + 3 * kFatW] = f32_bits(-3.0f + float(x) * 0.25f);
        init_data[x] = f32_bits(1.0f + float(x) * 0.25f);
        init_data[32 + x] = f32_bits(3.0f - float(x) * 0.125f);
        init_data[64 + x] = f32_bits(8.0f - float(x) * 0.5f);
        init_data[96 + x] = f32_bits(-3.0f + float(x) * 0.25f);
    }
    std::memcpy(upload.mapped, init_img.data(), kFatImageBytes);
    std::memcpy(data.mapped, init_data.data(), kFatDataBytes);
    std::memset(out.mapped, 0, kFatOutBytes);
    std::memset(readback.mapped, 0, kFatImageBytes);

    bool upload_ok = vkResetCommandBuffer(ctx.cb, 0) == VK_SUCCESS;
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    upload_ok = upload_ok && vkBeginCommandBuffer(ctx.cb, &bi) == VK_SUCCESS;
    if (upload_ok) {
        barrier(ctx.cb, img.image, VK_IMAGE_LAYOUT_UNDEFINED,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0,
                VK_ACCESS_TRANSFER_WRITE_BIT);
        VkBufferImageCopy r{};
        r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        r.imageExtent = {kFatW, kFatH, 1};
        vkCmdCopyBufferToImage(ctx.cb, upload.buffer, img.image,
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &r);
        barrier(ctx.cb, img.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        upload_ok = upload_ok && vkEndCommandBuffer(ctx.cb) == VK_SUCCESS;
    }
    EXPECT(upload_ok && submit(ctx), "R32_SFLOAT atomic upload submitted");
    Pipeline pipe{};
    const bool pipe_ok = create_pipeline_with_types(
        ctx, &pipe,
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
         VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},
        spv);
    EXPECT(pipe_ok, "R32_SFLOAT float atomic pipeline created");
    bool dispatch_ok = pipe_ok;
    if (pipe_ok) {
        write_storage_buffer(ctx, pipe, 0, data.buffer, kFatDataBytes);
        write_storage_buffer(ctx, pipe, 1, out.buffer, kFatOutBytes);
        write_storage(ctx, pipe, 2, img.view);
        dispatch_ok = dispatch_only(ctx, pipe);
    }
    EXPECT(dispatch_ok, "R32_SFLOAT float atomic dispatch succeeded");

    bool rb_ok = vkResetCommandBuffer(ctx.cb, 0) == VK_SUCCESS;
    if (rb_ok) rb_ok = vkBeginCommandBuffer(ctx.cb, &bi) == VK_SUCCESS;
    if (rb_ok) {
        barrier(ctx.cb, img.image, VK_IMAGE_LAYOUT_GENERAL,
                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT);
        VkBufferImageCopy r{};
        r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        r.imageExtent = {kFatW, kFatH, 1};
        vkCmdCopyImageToBuffer(ctx.cb, img.image,
                               VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               readback.buffer, 1, &r);
        rb_ok = rb_ok && vkEndCommandBuffer(ctx.cb) == VK_SUCCESS;
    }
    EXPECT(rb_ok && submit(ctx), "R32_SFLOAT atomic readback submitted");

    if (dispatch_ok && rb_ok && pipe_ok) {
        const uint32_t* got_data =
            static_cast<const uint32_t*>(data.mapped);
        const uint32_t* got_out = static_cast<const uint32_t*>(out.mapped);
        const uint32_t* got_img =
            static_cast<const uint32_t*>(readback.mapped);
        std::vector<uint32_t> exp_data = init_data;
        std::vector<uint32_t> exp_img = init_img;
        std::vector<uint32_t> exp_out(kFatOutFloats, 0);
        for (uint32_t x = 0; x < kFatLanes; ++x) {
            const float fx = float(x);
            // Storage buffer.
            exp_out[x] = exp_data[x];
            exp_data[x] = f32_add_bits(exp_data[x], f32_bits(1.5f));
            exp_out[32 + x] = exp_data[32 + x];
            exp_data[32 + x] = f32_bits(-fx - 0.25f);
            exp_out[64 + x] = exp_data[64 + x];
            exp_data[64 + x] =
                f32_min_bits(exp_data[64 + x], f32_bits(-fx + 0.5f));
            exp_out[96 + x] = exp_data[96 + x];
            exp_data[96 + x] =
                f32_max_bits(exp_data[96 + x], f32_bits(fx - 0.5f));
            // Storage image.
            const size_t add_i = x + 0 * kFatW;
            const size_t ex_i = x + 1 * kFatW;
            const size_t min_i = x + 2 * kFatW;
            const size_t max_i = x + 3 * kFatW;
            exp_out[128 + x] = exp_img[add_i];
            exp_img[add_i] = f32_add_bits(exp_img[add_i], f32_bits(1.5f));
            exp_out[160 + x] = exp_img[ex_i];
            exp_img[ex_i] = f32_bits(-fx - 0.25f);
            exp_out[192 + x] = exp_img[min_i];
            exp_img[min_i] =
                f32_min_bits(exp_img[min_i], f32_bits(-fx + 0.5f));
            exp_out[224 + x] = exp_img[max_i];
            exp_img[max_i] =
                f32_max_bits(exp_img[max_i], f32_bits(fx - 0.5f));
            // Shared array slot (initial x*0.5, add 2.0).
            exp_out[256 + x] = f32_bits(fx * 0.5f);
        }
        exp_out[288] = f32_bits(1.5f + 32.0f * 0.5f);
        exp_out[289] = f32_bits(-31.0f);
        exp_out[290] = f32_bits(31.0f);
        exp_out[291] = f32_bits(2.0f);
        exp_out[292] = f32_bits(3.5f);
        int bad = 0;
        for (size_t i = 0; i < kFatDataFloats; ++i)
            if (got_data[i] != exp_data[i]) ++bad;
        for (size_t i = 0; i < kFatW * kFatH; ++i)
            if (got_img[i] != exp_img[i]) ++bad;
        for (size_t i = 0; i < kFatOutFloats; ++i)
            if (got_out[i] != exp_out[i]) ++bad;
        EXPECT(bad == 0, ("R32_SFLOAT float atomic model mismatches: " +
                          std::to_string(bad)).c_str());
        if (bad == 0)
            std::printf("  R32_SFLOAT float atomics: buffer/shared/image "
                        "add/exchange/min/max x %u lanes exact\n",
                        kFatLanes);
        if (const char* dump = std::getenv("AURORA_VK_STORAGE_OUT")) {
            if (dump[0]) {
                std::ofstream f(dump, std::ios::binary | std::ios::app);
                f.write(reinterpret_cast<const char*>(readback.mapped),
                        kFatImageBytes);
                f.write(reinterpret_cast<const char*>(data.mapped),
                        kFatDataBytes);
                f.write(reinterpret_cast<const char*>(out.mapped),
                        kFatOutBytes);
                EXPECT(f.good(), "R32_SFLOAT float atomic dump appended");
            }
        }
    }
    destroy_pipeline(ctx, &pipe);
    destroy_image(ctx, &img);
    destroy_buffer(ctx, &upload);
    destroy_buffer(ctx, &readback);
    destroy_buffer(ctx, &data);
    destroy_buffer(ctx, &out);
    return true;
}

}  // namespace

int main() {
    Ctx ctx;
    if (!ctx.init()) {
        std::fprintf(stderr, "test_storage_images: setup failed\n");
        return 1;
    }
    const std::string spv = std::string(AURORA_SPV_DIR) + "/storage_image_rtl.spv";
    bool ok = true;

    Buffer upload{}, readback{};
    if (!make_buffer(ctx, kBytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, &upload) ||
        !make_buffer(ctx, kBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, &readback)) {
        std::fprintf(stderr, "test_storage_images: buffer setup failed\n");
        return 1;
    }
    std::vector<uint8_t> pattern(kBytes);
    for (size_t i = 0; i < kBytes; ++i)
        pattern[i] = static_cast<uint8_t>((i * 53 + 17) & 0xFF);
    std::memcpy(upload.mapped, pattern.data(), kBytes);
    std::memset(readback.mapped, 0, kBytes);

    Image src{}, dst{};
    const VkImageUsageFlags usage = VK_IMAGE_USAGE_STORAGE_BIT |
                                    VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                    VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    ok = ok && create_image(ctx, kW, kH, VK_FORMAT_R8G8B8A8_UNORM, usage, 1,
                            &src) == VK_SUCCESS;
    ok = ok && create_image(ctx, kW, kH, VK_FORMAT_R8G8B8A8_UNORM, usage, 1,
                            &dst) == VK_SUCCESS;

    // Upload src and put both images in GENERAL.
    if (ok) {
        if (vkResetCommandBuffer(ctx.cb, 0) != VK_SUCCESS) ok = false;
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        if (ok && vkBeginCommandBuffer(ctx.cb, &bi) != VK_SUCCESS) ok = false;
        if (ok) {
            barrier(ctx.cb, src.image, VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0,
                    VK_ACCESS_TRANSFER_WRITE_BIT);
            barrier(ctx.cb, dst.image, VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0,
                    VK_ACCESS_TRANSFER_WRITE_BIT);
            VkBufferImageCopy region{};
            region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            region.imageExtent = {kW, kH, 1};
            vkCmdCopyBufferToImage(ctx.cb, upload.buffer, src.image,
                                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1,
                                   &region);
            barrier(ctx.cb, src.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_TRANSFER_WRITE_BIT,
                    VK_ACCESS_SHADER_READ_BIT);
            barrier(ctx.cb, dst.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_TRANSFER_WRITE_BIT,
                    VK_ACCESS_SHADER_WRITE_BIT);
            if (vkEndCommandBuffer(ctx.cb) != VK_SUCCESS) ok = false;
        }
        ok = ok && submit(ctx);
    }

    Pipeline pipe{};
    ok = ok && create_pipeline(ctx, &pipe, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                               spv);
    VkSampler ignore_sampler = VK_NULL_HANDLE;
    if (ok) {
        VkSamplerCreateInfo sci{};
        sci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        sci.magFilter = VK_FILTER_NEAREST;
        sci.minFilter = VK_FILTER_NEAREST;
        sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.maxAnisotropy = 1.0f;
        if (vkCreateSampler(ctx.device, &sci, nullptr, &ignore_sampler) !=
            VK_SUCCESS) {
            EXPECT(false, "sampler for storage-image ignore test created");
            ignore_sampler = VK_NULL_HANDLE;
        }
        // Vulkan ignores VkDescriptorImageInfo::sampler for STORAGE_IMAGE
        // descriptors; a non-null sampler must not reject or drop the binding.
        write_storage_impl(ctx, pipe, 0, src.view, ignore_sampler);
        write_storage_impl(ctx, pipe, 1, dst.view, ignore_sampler);
        ok = ok && dispatch_only(ctx, pipe);
        ok = ok && copy_out(ctx, dst, readback);
        if (ok) {
            const uint8_t* got = static_cast<const uint8_t*>(readback.mapped);
            bool same = std::memcmp(got, pattern.data(), kBytes) == 0;
            EXPECT(same, "storage image copy matches byte for byte");
            if (!same) {
                size_t first = 0;
                while (first < kBytes && got[first] == pattern[first]) ++first;
                std::fprintf(stderr, "  first mismatch at byte %zu: %u != %u\n",
                             first, got[first], pattern[first]);
            }
        }
    }

    // ---- RGBA32F now supports the mandatory storage-image feature -------
    {
        Image r32f{};
        VkResult r = create_image(ctx, kW, kH, VK_FORMAT_R32G32B32A32_SFLOAT,
                                  usage, 1, &r32f);
        EXPECT(r == VK_SUCCESS, "RGBA32F storage image is accepted");
        destroy_image(ctx, &r32f);
    }
    // ---- negative: mipmapped storage image is rejected ------------------
    {
        Image bad{};
        VkResult r = create_image(ctx, kW, kH, VK_FORMAT_R8G8B8A8_UNORM,
                                  usage, 2, &bad);
        EXPECT(r == VK_ERROR_FORMAT_NOT_SUPPORTED,
               "mipmapped storage image is rejected");
        destroy_image(ctx, &bad);
    }

    // G5.xa/G5.xc storage-image slices (positive, conversions, guards and
    // create/format negatives) run before any intentionally failing submit
    // marks the device lost.
    ok = test_r32_storage_images(ctx) && ok;
    ok = test_r32sint_storage_images(ctx) && ok;
    ok = test_r32sint_atomic_images(ctx) && ok;
    ok = test_rgba8_int_storage_images(ctx, false) && ok;
    ok = test_rgba8_int_storage_images(ctx, true) && ok;
    ok = test_rgba16f_storage_images(ctx) && ok;
    ok = test_r32f_float_atomics(ctx) && ok;

    // ---- negative: STORAGE_IMAGE descriptor over a non-STORAGE image ----
    {
        Image sampled_only{};
        VkResult r = create_image(ctx, kW, kH, VK_FORMAT_R8G8B8A8_UNORM,
                                  VK_IMAGE_USAGE_SAMPLED_BIT |
                                      VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                                  1, &sampled_only);
        if (r == VK_SUCCESS) {
            Pipeline bad{};
            bool made = create_pipeline(ctx, &bad,
                                        VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, spv);
            if (made) {
                write_storage(ctx, bad, 0, src.view);
                write_storage(ctx, bad, 1, sampled_only.view);
                VkResult submit_result = VK_SUCCESS;
                dispatch_only(ctx, bad, &submit_result);
                EXPECT(submit_result != VK_SUCCESS,
                       "STORAGE_IMAGE over a non-STORAGE image fails loudly");
                destroy_pipeline(ctx, &bad);
            }
            destroy_image(ctx, &sampled_only);
        }
    }
    // ---- negative: shader/layout descriptor-type mismatch ---------------
    {
        Pipeline mismatch{};
        bool made = create_pipeline(ctx, &mismatch,
                                    VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                    spv);
        EXPECT(!made,
               "storage-image shader with a sampled-image layout is rejected");
        destroy_pipeline(ctx, &mismatch);
    }

    destroy_pipeline(ctx, &pipe);
    if (ignore_sampler) vkDestroySampler(ctx.device, ignore_sampler, nullptr);
    destroy_image(ctx, &src);
    destroy_image(ctx, &dst);
    destroy_buffer(ctx, &upload);
    destroy_buffer(ctx, &readback);
    ctx.destroy();
    EXPECT(aurora_icd_live_objects() == 0, "ICD leaves no live objects");
    test_r32_descriptor_mismatch(true);
    test_r32_descriptor_mismatch(false);
    test_r32sint_descriptor_mismatch();
    test_rgba16f_descriptor_mismatch();
    EXPECT(aurora_icd_live_objects() == 0,
           "descriptor-mismatch contexts leave no live objects");
    if (g_failures) {
        std::fprintf(stderr, "test_storage_images: %d failure(s)\n",
                     g_failures);
        return 1;
    }
    std::printf("test_storage_images: PASS%s\n",
                ctx.sim ? " (RTL backend)" : "");
    return 0;
}
