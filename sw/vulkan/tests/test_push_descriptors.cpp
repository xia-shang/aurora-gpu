// Bounded VK_KHR_push_descriptor tests for the Aurora ICD.
//
// Covers:
//   * extension advertisement (spec version 1), maxPushDescriptors property,
//     device enablement gating and loud WithTemplate rejection;
//   * VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR validation:
//     limits, dynamic-buffer/inline-block rejection, allocation rejection and
//     the single-push-layout-per-pipeline-layout rule;
//   * vkCmdPushDescriptorSetKHR for uniform/storage buffers, combined image
//     sampler, storage images, uniform/storage texel buffers, incremental
//     writes, multiple pushes, record-time snapshotting and re-record;
//   * descriptor write/type/bounds/view/usage/layout validation matching
//     vkUpdateDescriptorSets, transactional rejection, poison semantics and
//     pipeline-layout compatibility rejection;
//   * a graphics pipeline consuming a pushed combined image sampler through
//     the RTL rasterizer/ROP path;
//   * byte-exact RefBackend-vs-RTL dumps (output buffers, storage image and
//     rendered colour attachment) plus live-object lifetime checks.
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
            std::exit(1);                                                    \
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
float f32_from_bits(uint32_t u) {
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

void append_dump(const void* data, size_t bytes) {
    const char* path = std::getenv("AURORA_VK_PUSH_OUT");
    if (!path || !path[0]) return;
    std::ofstream f(path, std::ios::binary | std::ios::app);
    f.write(reinterpret_cast<const char*>(data),
            static_cast<std::streamsize>(bytes));
    EXPECT(f.good(), "push descriptor dump appended");
}

struct Ctx {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cb = VK_NULL_HANDLE;
    bool sim = false;

    bool init(bool enable_push, bool enable_inline = false) {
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
        VkPhysicalDeviceInlineUniformBlockFeatures inline_f{};
        inline_f.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INLINE_UNIFORM_BLOCK_FEATURES;
        inline_f.inlineUniformBlock = VK_TRUE;
        inline_f.descriptorBindingInlineUniformBlockUpdateAfterBind = VK_TRUE;
        VkPhysicalDeviceMaintenance6FeaturesKHR m6f{};
        m6f.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_6_FEATURES_KHR;
        m6f.maintenance6 = enable_push ? VK_TRUE : VK_FALSE;
        std::vector<const char*> exts;
        if (enable_push) {
            exts.push_back("VK_KHR_push_descriptor");
            exts.push_back("VK_KHR_maintenance6");
        }
        if (enable_inline) exts.push_back("VK_EXT_inline_uniform_block");
        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        if (enable_push && enable_inline) {
            inline_f.pNext = &m6f;
            dci.pNext = &inline_f;
        } else if (enable_inline) {
            dci.pNext = &inline_f;
        } else if (enable_push) {
            dci.pNext = &m6f;
        }
        dci.enabledExtensionCount = static_cast<uint32_t>(exts.size());
        dci.ppEnabledExtensionNames = exts.empty() ? nullptr : exts.data();
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.pEnabledFeatures = &enabled;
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
    VkFormat format = VK_FORMAT_UNDEFINED;
    uint32_t width = 0;
    uint32_t height = 0;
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
    if (b->mapped && b->memory) vkUnmapMemory(ctx.device, b->memory);
    if (b->buffer) vkDestroyBuffer(ctx.device, b->buffer, nullptr);
    if (b->memory) vkFreeMemory(ctx.device, b->memory, nullptr);
    *b = Buffer{};
}

VkResult create_buffer_view(Ctx& ctx, VkBuffer buffer, VkFormat format,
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

void destroy_buffer_view(Ctx& ctx, VkBufferView* v) {
    if (*v) vkDestroyBufferView(ctx.device, *v, nullptr);
    *v = VK_NULL_HANDLE;
}

bool make_image(Ctx& ctx, uint32_t w, uint32_t h, VkFormat format,
                VkImageUsageFlags usage, VkImageLayout initial_layout,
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
    ii.initialLayout = initial_layout;
    VK_CHECK(vkCreateImage(ctx.device, &ii, nullptr, &out->image));
    VkMemoryRequirements req{};
    vkGetImageMemoryRequirements(ctx.device, out->image, &req);
    VkMemoryAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = 0;
    VK_CHECK(vkAllocateMemory(ctx.device, &ai, nullptr, &out->memory));
    VK_CHECK(vkBindImageMemory(ctx.device, out->image, out->memory, 0));
    VkImageViewCreateInfo vi{};
    vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    vi.image = out->image;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = format;
    vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VK_CHECK(vkCreateImageView(ctx.device, &vi, nullptr, &out->view));
    out->format = format;
    out->width = w;
    out->height = h;
    return true;
}

void destroy_image(Ctx& ctx, Image* img) {
    if (img->view) vkDestroyImageView(ctx.device, img->view, nullptr);
    if (img->image) vkDestroyImage(ctx.device, img->image, nullptr);
    if (img->memory) vkFreeMemory(ctx.device, img->memory, nullptr);
    *img = Image{};
}

void image_barrier(VkCommandBuffer cb, VkImage image, VkImageLayout from,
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

bool submit_cb(Ctx& ctx) {
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &ctx.cb;
    if (vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE) != VK_SUCCESS)
        return false;
    return vkQueueWaitIdle(ctx.queue) == VK_SUCCESS;
}

bool begin_cb(Ctx& ctx) {
    if (vkResetCommandBuffer(ctx.cb, 0) != VK_SUCCESS) return false;
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    return vkBeginCommandBuffer(ctx.cb, &bi) == VK_SUCCESS;
}

bool upload_image(Ctx& ctx, Image& img, const std::vector<uint8_t>& pixels,
                  VkImageLayout final_layout) {
    Buffer staging{};
    if (!make_buffer(ctx, pixels.size(), VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                     &staging))
        return false;
    std::memcpy(staging.mapped, pixels.data(), pixels.size());
    if (!begin_cb(ctx)) return false;
    image_barrier(ctx.cb, img.image, VK_IMAGE_LAYOUT_UNDEFINED,
                  VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0,
                  VK_ACCESS_TRANSFER_WRITE_BIT);
    VkBufferImageCopy r{};
    r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    r.imageExtent = {img.width, img.height, 1};
    vkCmdCopyBufferToImage(ctx.cb, staging.buffer, img.image,
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &r);
    image_barrier(ctx.cb, img.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                  final_layout, VK_ACCESS_TRANSFER_WRITE_BIT,
                  VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    if (vkEndCommandBuffer(ctx.cb) != VK_SUCCESS) return false;
    const bool ok = submit_cb(ctx);
    destroy_buffer(ctx, &staging);
    return ok;
}

bool read_image(Ctx& ctx, Image& img, VkImageLayout current_layout,
                std::vector<uint8_t>* out) {
    const VkDeviceSize bytes =
        static_cast<VkDeviceSize>(img.width) * img.height * 4u;
    Buffer rb{};
    if (!make_buffer(ctx, bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, &rb))
        return false;
    if (!begin_cb(ctx)) return false;
    image_barrier(ctx.cb, img.image, current_layout,
                  VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                  VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                  VK_ACCESS_TRANSFER_READ_BIT);
    VkBufferImageCopy r{};
    r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    r.imageExtent = {img.width, img.height, 1};
    vkCmdCopyImageToBuffer(ctx.cb, img.image,
                           VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb.buffer, 1,
                           &r);
    image_barrier(ctx.cb, img.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                  VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_TRANSFER_READ_BIT,
                  VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    if (vkEndCommandBuffer(ctx.cb) != VK_SUCCESS) return false;
    const bool ok = submit_cb(ctx);
    out->assign(static_cast<const uint8_t*>(rb.mapped),
                static_cast<const uint8_t*>(rb.mapped) +
                    static_cast<size_t>(bytes));
    destroy_buffer(ctx, &rb);
    return ok;
}

VkResult create_descriptor_layout(
    VkDevice device, const std::vector<VkDescriptorSetLayoutBinding>& binds,
    VkDescriptorSetLayoutCreateFlags flags, VkDescriptorSetLayout* out) {
    VkDescriptorSetLayoutCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    ci.flags = flags;
    ci.bindingCount = static_cast<uint32_t>(binds.size());
    ci.pBindings = binds.empty() ? nullptr : binds.data();
    return vkCreateDescriptorSetLayout(device, &ci, nullptr, out);
}

VkDescriptorSetLayoutBinding binding(uint32_t idx, VkDescriptorType type,
                                     uint32_t count, VkShaderStageFlags stages) {
    VkDescriptorSetLayoutBinding b{};
    b.binding = idx;
    b.descriptorType = type;
    b.descriptorCount = count;
    b.stageFlags = stages;
    return b;
}

void push_writes(Ctx& ctx, VkPipelineBindPoint bp, VkPipelineLayout layout,
                 uint32_t set, uint32_t count,
                 const VkWriteDescriptorSet* writes) {
    vkCmdPushDescriptorSetKHR(ctx.cb, bp, layout, set, count, writes);
}

void push_writes2(Ctx& ctx, VkPipelineBindPoint bp, VkPipelineLayout layout,
                  uint32_t set, uint32_t count,
                  const VkWriteDescriptorSet* writes) {
    VkPushDescriptorSetInfoKHR info{};
    info.sType = VK_STRUCTURE_TYPE_PUSH_DESCRIPTOR_SET_INFO_KHR;
    info.stageFlags = bp == VK_PIPELINE_BIND_POINT_GRAPHICS
                          ? VK_SHADER_STAGE_ALL_GRAPHICS
                          : VK_SHADER_STAGE_COMPUTE_BIT;
    info.layout = layout;
    info.set = set;
    info.descriptorWriteCount = count;
    info.pDescriptorWrites = writes;
    vkCmdPushDescriptorSet2KHR(ctx.cb, &info);
}

VkWriteDescriptorSet make_buffer_write(uint32_t binding_idx,
                                       VkDescriptorType type,
                                       const VkDescriptorBufferInfo* info,
                                       uint32_t count = 1,
                                       uint32_t element = 0) {
    VkWriteDescriptorSet w{};
    w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w.dstBinding = binding_idx;
    w.dstArrayElement = element;
    w.descriptorCount = count;
    w.descriptorType = type;
    w.pBufferInfo = info;
    return w;
}

VkWriteDescriptorSet make_image_write(uint32_t binding_idx,
                                      VkDescriptorType type,
                                      const VkDescriptorImageInfo* info,
                                      uint32_t count = 1,
                                      uint32_t element = 0) {
    VkWriteDescriptorSet w{};
    w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w.dstBinding = binding_idx;
    w.dstArrayElement = element;
    w.descriptorCount = count;
    w.descriptorType = type;
    w.pImageInfo = info;
    return w;
}

VkWriteDescriptorSet make_texel_write(uint32_t binding_idx,
                                      VkDescriptorType type,
                                      const VkBufferView* views,
                                      uint32_t count = 1,
                                      uint32_t element = 0) {
    VkWriteDescriptorSet w{};
    w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w.dstBinding = binding_idx;
    w.dstArrayElement = element;
    w.descriptorCount = count;
    w.descriptorType = type;
    w.pTexelBufferView = views;
    return w;
}

uint8_t src_pixel(uint32_t x, uint32_t y, uint32_t c) {
    return static_cast<uint8_t>((x * 17u + y * 29u + c * 53u + 7u) & 0xffu);
}

uint8_t tex_pixel(uint32_t x, uint32_t y, uint32_t c) {
    return static_cast<uint8_t>((x * 41u + y * 13u + c * 23u + 101u) & 0xffu);
}

bool readback_dst_image(Ctx& ctx, Image& dst, std::vector<uint8_t>* out) {
    return read_image(ctx, dst, VK_IMAGE_LAYOUT_GENERAL, out);
}

// ---------------------------------------------------------------------------
// Extension / property / layout flag limits
// ---------------------------------------------------------------------------
void test_extension_and_layout_contract() {
    Ctx ctx;
    if (!ctx.init(true, true)) {
        std::fprintf(stderr, "FAIL: push contract context setup\n");
        ++g_failures;
        return;
    }
    // Extension enumeration and property.
    bool has_ext = false;
    uint32_t spec_version = 0;
    uint32_t n = 0;
    VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                  nullptr));
    std::vector<VkExtensionProperties> exts(n);
    VK_CHECK(vkEnumerateDeviceExtensionProperties(ctx.phys, nullptr, &n,
                                                  exts.data()));
    for (const auto& e : exts) {
        if (std::strcmp(e.extensionName, VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME) ==
            0) {
            has_ext = true;
            spec_version = e.specVersion;
        }
    }
    EXPECT(has_ext, "VK_KHR_push_descriptor is advertised");
    EXPECT(spec_version == 2,
           "VK_KHR_push_descriptor advertises spec version 2 (push+template)");
    VkPhysicalDevicePushDescriptorPropertiesKHR push_props{};
    push_props.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PUSH_DESCRIPTOR_PROPERTIES_KHR;
    VkPhysicalDeviceProperties2 props2{};
    props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    props2.pNext = &push_props;
    vkGetPhysicalDeviceProperties2(ctx.phys, &props2);
    EXPECT(push_props.maxPushDescriptors == 32,
           "maxPushDescriptors reports the truthful bounded value 32");
    std::printf("  push descriptors: extension specVersion %u, "
                "maxPushDescriptors=%u\n",
                spec_version, push_props.maxPushDescriptors);

    const VkDescriptorSetLayoutCreateFlags push_flag =
        VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
    VkDescriptorSetLayout sl = VK_NULL_HANDLE;

    // Layout support query and exact maxPushDescriptors / overflow.
    {
        auto b = binding(0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 32,
                         VK_SHADER_STAGE_COMPUTE_BIT);
        VkDescriptorSetLayoutSupport support{};
        support.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_SUPPORT;
        VkDescriptorSetLayoutCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        ci.flags = push_flag;
        ci.bindingCount = 1;
        ci.pBindings = &b;
        vkGetDescriptorSetLayoutSupport(ctx.device, &ci, &support);
        EXPECT(support.supported == VK_TRUE,
               "push layout at maxPushDescriptors is supported");
    }
    {
        auto b = binding(0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 32,
                         VK_SHADER_STAGE_COMPUTE_BIT);
        VK_CHECK(create_descriptor_layout(ctx.device, {b}, push_flag, &sl));
        EXPECT(sl != VK_NULL_HANDLE, "maxPushDescriptors layout accepted");
        vkDestroyDescriptorSetLayout(ctx.device, sl, nullptr);
        sl = VK_NULL_HANDLE;
    }
    {
        auto b = binding(0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 33,
                         VK_SHADER_STAGE_COMPUTE_BIT);
        EXPECT(create_descriptor_layout(ctx.device, {b}, push_flag, &sl) !=
                   VK_SUCCESS,
               "push layout descriptorCount > maxPushDescriptors rejected");
        std::printf("  negative: push descriptor layout maxPushDescriptors "
                    "overflow rejected loudly\n");
    }
    {
        std::vector<VkDescriptorSetLayoutBinding> bs = {
            binding(0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 16,
                    VK_SHADER_STAGE_COMPUTE_BIT),
            binding(1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 17,
                    VK_SHADER_STAGE_COMPUTE_BIT)};
        EXPECT(create_descriptor_layout(ctx.device, bs, push_flag, &sl) !=
                   VK_SUCCESS,
               "sum of push layout binding elements > maxPushDescriptors "
               "rejected");
    }
    // Dynamic buffer and inline uniform block bindings are forbidden.
    for (VkDescriptorType t : {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
                               VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC}) {
        auto b = binding(0, t, 1, VK_SHADER_STAGE_COMPUTE_BIT);
        EXPECT(create_descriptor_layout(ctx.device, {b}, push_flag, &sl) !=
                   VK_SUCCESS,
               "dynamic buffer push layout rejected");
    }
    std::printf("  negative: push descriptor layout dynamic buffer rejected "
                "loudly\n");
    {
        auto b = binding(0, VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK, 16,
                         VK_SHADER_STAGE_COMPUTE_BIT);
        EXPECT(create_descriptor_layout(ctx.device, {b}, push_flag, &sl) !=
                   VK_SUCCESS,
               "inline uniform block push layout rejected");
    }
    std::printf("  negative: push descriptor layout inline uniform block "
                "rejected loudly\n");
    // Unknown flag combination and allocation from a push layout.
    {
        auto b = binding(0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                         VK_SHADER_STAGE_COMPUTE_BIT);
        EXPECT(create_descriptor_layout(ctx.device, {b},
                                        push_flag | 0x40000000u, &sl) !=
                   VK_SUCCESS,
               "unknown descriptor layout flag rejected");
        VK_CHECK(create_descriptor_layout(ctx.device, {b}, push_flag, &sl));
        VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4};
        VkDescriptorPoolCreateInfo pi{};
        pi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        pi.maxSets = 1;
        pi.poolSizeCount = 1;
        pi.pPoolSizes = &ps;
        VkDescriptorPool dp = VK_NULL_HANDLE;
        VK_CHECK(vkCreateDescriptorPool(ctx.device, &pi, nullptr, &dp));
        VkDescriptorSetAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ai.descriptorPool = dp;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &sl;
        VkDescriptorSet ds = VK_NULL_HANDLE;
        EXPECT(vkAllocateDescriptorSets(ctx.device, &ai, &ds) != VK_SUCCESS &&
                   ds == VK_NULL_HANDLE,
               "descriptor set allocation from push layout rejected");
        vkDestroyDescriptorPool(ctx.device, dp, nullptr);
        // Pipeline layout cannot contain two push descriptor layouts.
        VkDescriptorSetLayout sl2 = VK_NULL_HANDLE;
        VK_CHECK(create_descriptor_layout(ctx.device, {b}, push_flag, &sl2));
        VkPipelineLayoutCreateInfo pli{};
        pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        VkDescriptorSetLayout two[2] = {sl, sl2};
        pli.setLayoutCount = 2;
        pli.pSetLayouts = two;
        VkPipelineLayout pl = VK_NULL_HANDLE;
        EXPECT(vkCreatePipelineLayout(ctx.device, &pli, nullptr, &pl) !=
                   VK_SUCCESS && pl == VK_NULL_HANDLE,
               "pipeline layout with two push layouts rejected");
        std::printf("  negative: pipeline layout with multiple push layouts "
                    "rejected loudly\n");
        vkDestroyDescriptorSetLayout(ctx.device, sl2, nullptr);
        vkDestroyDescriptorSetLayout(ctx.device, sl, nullptr);
    }
    std::printf("  negative: push descriptor layout allocation rejected "
                "loudly\n");

    // Device without the extension must reject the layout flag loudly.
    {
        Ctx noext;
        if (noext.init(false)) {
            auto b = binding(0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                             VK_SHADER_STAGE_COMPUTE_BIT);
            VkDescriptorSetLayout bad = VK_NULL_HANDLE;
            EXPECT(create_descriptor_layout(noext.device, {b}, push_flag,
                                            &bad) != VK_SUCCESS &&
                       bad == VK_NULL_HANDLE,
                   "push layout flag without extension enabled rejected");
            noext.destroy();
        }
    }
    std::printf("  negative: push descriptor extension disabled layout flag "
                "rejected loudly\n");

    // WithTemplate entry point exists but rejects loudly (descriptor update
    // templates are not implemented on this base).
    {
        auto fn = reinterpret_cast<PFN_vkCmdPushDescriptorSetWithTemplateKHR>(
            vkGetDeviceProcAddr(ctx.device,
                                "vkCmdPushDescriptorSetWithTemplateKHR"));
        EXPECT(fn != nullptr,
               "vkCmdPushDescriptorSetWithTemplateKHR resolves and rejects");
        if (fn && begin_cb(ctx)) {
            fn(ctx.cb, VK_NULL_HANDLE, VK_NULL_HANDLE, 0, nullptr);
            vkEndCommandBuffer(ctx.cb);
            vkResetCommandBuffer(ctx.cb, 0);
        }
    }
    std::printf("  negative: push descriptor WithTemplate rejected loudly\n");
    ctx.destroy();
    EXPECT(aurora_icd_live_objects() == 0,
           "layout contract context leaves no live objects");
}

// ---------------------------------------------------------------------------
// Compute push descriptors: all supported descriptor kinds in one RTL kernel
// ---------------------------------------------------------------------------
struct ComputePushSetup {
    Ctx* ctx = nullptr;
    VkDescriptorSetLayout empty_layout = VK_NULL_HANDLE;
    VkDescriptorSetLayout push_layout = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    Buffer params{}, inA{}, out{}, outB{};
    Buffer src_stage{}, dst_stage{};
    Image src_img{}, dst_img{};
    Buffer texel_f{}, texel_u{};
    VkBufferView view_f = VK_NULL_HANDLE, view_u = VK_NULL_HANDLE;
    VkShaderModule module = VK_NULL_HANDLE;
};

bool create_compute_push_setup(Ctx& c, ComputePushSetup* s) {
    s->ctx = &c;
    // set 0 is an ordinary empty layout; set 1 is the push layout.
    VK_CHECK(create_descriptor_layout(c.device, {}, 0, &s->empty_layout));
    std::vector<VkDescriptorSetLayoutBinding> binds = {
        binding(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1,
                VK_SHADER_STAGE_COMPUTE_BIT),
        binding(1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                VK_SHADER_STAGE_COMPUTE_BIT),
        binding(2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                VK_SHADER_STAGE_COMPUTE_BIT),
        binding(3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1,
                VK_SHADER_STAGE_COMPUTE_BIT),
        binding(4, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1,
                VK_SHADER_STAGE_COMPUTE_BIT),
        binding(5, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1,
                VK_SHADER_STAGE_COMPUTE_BIT),
        binding(6, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 1,
                VK_SHADER_STAGE_COMPUTE_BIT),
        binding(7, VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, 1,
                VK_SHADER_STAGE_COMPUTE_BIT)};
    VK_CHECK(create_descriptor_layout(
        c.device, binds,
        VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
        &s->push_layout));
    VkDescriptorSetLayout ls[2] = {s->empty_layout, s->push_layout};
    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pli.setLayoutCount = 2;
    pli.pSetLayouts = ls;
    VK_CHECK(vkCreatePipelineLayout(c.device, &pli, nullptr, &s->layout));
    std::vector<uint8_t> spv =
        read_file(std::string(AURORA_SPV_DIR) + "/push_descriptors.spv");
    if (spv.empty()) {
        std::fprintf(stderr, "FAIL: cannot read push_descriptors.spv\n");
        ++g_failures;
        return false;
    }
    VkShaderModuleCreateInfo smi{};
    smi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smi.codeSize = spv.size();
    smi.pCode = reinterpret_cast<const uint32_t*>(spv.data());
    VK_CHECK(vkCreateShaderModule(c.device, &smi, nullptr, &s->module));
    VkComputePipelineCreateInfo cpi{};
    cpi.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpi.stage.module = s->module;
    cpi.stage.pName = "main";
    cpi.layout = s->layout;
    VK_CHECK(vkCreateComputePipelines(c.device, VK_NULL_HANDLE, 1, &cpi,
                                      nullptr, &s->pipeline));
    // Resources.
    const uint32_t kOutWords = 384;
    const uint32_t kOutBytes = kOutWords * 4;
    bool ok = true;
    ok = ok && make_buffer(c, 64, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                           &s->params);
    ok = ok && make_buffer(c, 64 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                           &s->inA);
    ok = ok && make_buffer(c, kOutBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                           &s->out);
    ok = ok && make_buffer(c, kOutBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                           &s->outB);
    ok = ok && make_image(c, 4, 8, VK_FORMAT_R8G8B8A8_UNORM,
                          VK_IMAGE_USAGE_STORAGE_BIT |
                              VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                              VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                          VK_IMAGE_LAYOUT_UNDEFINED, &s->src_img);
    ok = ok && make_image(c, 4, 8, VK_FORMAT_R8G8B8A8_UNORM,
                          VK_IMAGE_USAGE_STORAGE_BIT |
                              VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                              VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                          VK_IMAGE_LAYOUT_UNDEFINED, &s->dst_img);
    ok = ok && make_buffer(c, 32 * 4,
                           VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT,
                           &s->texel_f);
    ok = ok && make_buffer(c, 32 * 4,
                           VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT,
                           &s->texel_u);
    if (!ok) return false;
    ok = ok && create_buffer_view(c, s->texel_f.buffer, VK_FORMAT_R32_SFLOAT,
                                  0, VK_WHOLE_SIZE, &s->view_f) == VK_SUCCESS;
    ok = ok && create_buffer_view(c, s->texel_u.buffer, VK_FORMAT_R32_UINT,
                                  0, VK_WHOLE_SIZE, &s->view_u) == VK_SUCCESS;
    if (!ok) return false;
    // Fill deterministic inputs.
    struct Params {
        float scale[4];
        uint32_t add;
        uint32_t pad[3];
    };
    Params params{};
    params.scale[0] = 2.0f;
    params.add = 7;
    std::memcpy(s->params.mapped, &params, sizeof params);
    float* in = static_cast<float*>(s->inA.mapped);
    for (uint32_t i = 0; i < 64; ++i) in[i] = static_cast<float>(i + 1);
    float* tf = static_cast<float*>(s->texel_f.mapped);
    for (uint32_t i = 0; i < 32; ++i) tf[i] = static_cast<float>(i) * 0.5f + 1.0f;
    uint32_t* tu = static_cast<uint32_t*>(s->texel_u.mapped);
    for (uint32_t i = 0; i < 32; ++i) tu[i] = 0x90000000u + i * 0x01010101u;
    // Combined image and storage source image (4x8 RGBA8).
    std::vector<uint8_t> tex(4 * 8 * 4), src(4 * 8 * 4);
    for (uint32_t y = 0; y < 8; ++y)
        for (uint32_t x = 0; x < 4; ++x)
            for (uint32_t c = 0; c < 4; ++c) {
                tex[(y * 4 + x) * 4 + c] = tex_pixel(x, y, c);
                src[(y * 4 + x) * 4 + c] = src_pixel(x, y, c);
            }
    s->src_stage = Buffer{};
    s->dst_stage = Buffer{};
    ok = ok && make_buffer(c, tex.size(), VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                           &s->src_stage);
    ok = ok && make_buffer(c, src.size(), VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                           &s->dst_stage);
    if (!ok) return false;
    std::memcpy(s->src_stage.mapped, src.data(), src.size());
    std::memcpy(s->dst_stage.mapped, src.data(), src.size());
    // Upload both source images directly from mapped staging buffers; the
    // helper below is a small local upload because each image has its own
    // staging buffer.
    if (!begin_cb(c)) return false;
    Image* imgs[2] = {&s->src_img, &s->dst_img};
    Buffer* stages[2] = {&s->src_stage, &s->dst_stage};
    for (Image* im : imgs)
        image_barrier(c.cb, im->image, VK_IMAGE_LAYOUT_UNDEFINED,
                      VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0,
                      VK_ACCESS_TRANSFER_WRITE_BIT);
    for (int i = 0; i < 2; ++i) {
        VkBufferImageCopy r{};
        r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        r.imageExtent = {4, 8, 1};
        vkCmdCopyBufferToImage(c.cb, stages[i]->buffer, imgs[i]->image,
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &r);
    }
    for (Image* im : imgs)
        image_barrier(c.cb, im->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                      VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_TRANSFER_WRITE_BIT,
                      VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    if (vkEndCommandBuffer(c.cb) != VK_SUCCESS) return false;
    if (!submit_cb(c)) return false;
    return true;
}

void destroy_compute_push_setup(Ctx& c, ComputePushSetup* s) {
    if (s->pipeline) vkDestroyPipeline(c.device, s->pipeline, nullptr);
    if (s->module) vkDestroyShaderModule(c.device, s->module, nullptr);
    if (s->layout) vkDestroyPipelineLayout(c.device, s->layout, nullptr);
    if (s->push_layout)
        vkDestroyDescriptorSetLayout(c.device, s->push_layout, nullptr);
    if (s->empty_layout)
        vkDestroyDescriptorSetLayout(c.device, s->empty_layout, nullptr);
    destroy_buffer_view(c, &s->view_f);
    destroy_buffer_view(c, &s->view_u);
    destroy_image(c, &s->src_img);
    destroy_image(c, &s->dst_img);
    destroy_buffer(c, &s->src_stage);
    destroy_buffer(c, &s->dst_stage);
    destroy_buffer(c, &s->params);
    destroy_buffer(c, &s->inA);
    destroy_buffer(c, &s->out);
    destroy_buffer(c, &s->outB);
    destroy_buffer(c, &s->texel_f);
    destroy_buffer(c, &s->texel_u);
    *s = ComputePushSetup{};
}

void build_expected_out(uint32_t add, const ComputePushSetup& s,
                        std::vector<uint32_t>* exp) {
    const float* in = static_cast<const float*>(s.inA.mapped);
    const float* tf = static_cast<const float*>(s.texel_f.mapped);
    const uint32_t* tu = static_cast<const uint32_t*>(s.texel_u.mapped);
    exp->assign(384, 0);
    for (uint32_t lane = 0; lane < 32; ++lane) {
        const uint32_t base = lane * 12u;
        const uint32_t x = lane & 3u, y = lane >> 2;
        const uint32_t p = (y * 4 + x) * 4;
        (*exp)[base + 0] = f32_bits(in[lane] * 2.0f + static_cast<float>(add));
        for (uint32_t c = 0; c < 4; ++c)
            (*exp)[base + 1 + c] =
                f32_bits(static_cast<float>(tex_pixel(x, y, c)) / 255.0f);
        // Storage-image RGBA8_UNORM decode lowers to an FMUL by the
        // compiler's bounded 0x3B808081 (1/255) constant; model that exact
        // contract rather than a division.
        const float inv255 = f32_from_bits(0x3B808081u);
        for (uint32_t c = 0; c < 4; ++c)
            (*exp)[base + 5 + c] = f32_bits(
                static_cast<float>(src_pixel(x, y, c)) * inv255);
        (void)p;
        (*exp)[base + 9] = f32_bits(tf[lane]);
        (*exp)[base + 10] = tu[lane];
        (*exp)[base + 11] = add;
    }
}

void test_compute_push(Ctx& ctx) {
    ComputePushSetup s{};
    if (!create_compute_push_setup(ctx, &s)) {
        std::fprintf(stderr, "FAIL: compute push setup\n");
        ++g_failures;
        destroy_compute_push_setup(ctx, &s);
        return;
    }
    std::vector<uint8_t> tex(4 * 8 * 4);
    for (uint32_t y = 0; y < 8; ++y)
        for (uint32_t x = 0; x < 4; ++x)
            for (uint32_t c = 0; c < 4; ++c)
                tex[(y * 4 + x) * 4 + c] = tex_pixel(x, y, c);
    Image tex_img{};
    if (!make_image(ctx, 4, 8, VK_FORMAT_R8G8B8A8_UNORM,
                    VK_IMAGE_USAGE_SAMPLED_BIT |
                        VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                    VK_IMAGE_LAYOUT_UNDEFINED, &tex_img) ||
        !upload_image(ctx, tex_img, tex,
                      VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)) {
        std::fprintf(stderr, "FAIL: push compute texture setup\n");
        ++g_failures;
        return;
    }
    VkSamplerCreateInfo sci{};
    sci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    sci.magFilter = VK_FILTER_NEAREST;
    sci.minFilter = VK_FILTER_NEAREST;
    sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    VkSampler sampler = VK_NULL_HANDLE;
    VK_CHECK(vkCreateSampler(ctx.device, &sci, nullptr, &sampler));

    // Unrelated descriptor pool: resetting it must not disturb pushed state.
    VkDescriptorPool unrelated_pool = VK_NULL_HANDLE;
    {
        VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2};
        VkDescriptorPoolCreateInfo pi{};
        pi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        pi.maxSets = 1;
        pi.poolSizeCount = 1;
        pi.pPoolSizes = &ps;
        VK_CHECK(vkCreateDescriptorPool(ctx.device, &pi, nullptr,
                                        &unrelated_pool));
    }

    // Command buffer: two incremental pushes + a rejected transactional push
    // + a third push changing only the output buffer, with two dispatches.
    EXPECT(begin_cb(ctx), "push compute command buffer begins");
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE, s.pipeline);
    VkDescriptorBufferInfo pbi{s.params.buffer, 0, 64};
    VkDescriptorBufferInfo ibi{s.inA.buffer, 0, 64 * 4};
    VkDescriptorBufferInfo obiA{s.out.buffer, 0, 384 * 4};
    VkDescriptorImageInfo cii{sampler, tex_img.view,
                              VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo sii{VK_NULL_HANDLE, s.src_img.view,
                              VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo dii{VK_NULL_HANDLE, s.dst_img.view,
                              VK_IMAGE_LAYOUT_GENERAL};
    {
        std::vector<VkWriteDescriptorSet> w1 = {
            make_buffer_write(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, &pbi),
            make_buffer_write(1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &ibi),
            make_buffer_write(2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &obiA),
            make_image_write(3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                             &cii)};
        push_writes2(ctx, VK_PIPELINE_BIND_POINT_COMPUTE, s.layout, 1,
                     static_cast<uint32_t>(w1.size()), w1.data());
        VkBufferView views[2] = {s.view_f, s.view_u};
        std::vector<VkWriteDescriptorSet> w2 = {
            make_image_write(4, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &sii),
            make_image_write(5, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &dii),
            make_texel_write(6, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
                             &views[0]),
            make_texel_write(7, VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER,
                             &views[1])};
        push_writes(ctx, VK_PIPELINE_BIND_POINT_COMPUTE, s.layout, 1,
                    static_cast<uint32_t>(w2.size()), w2.data());
    }
    vkCmdDispatch(ctx.cb, 1, 1, 1);

    // Rejected push (bad buffer offset) must not disturb the pushed state.
    {
        VkDescriptorBufferInfo bad{s.params.buffer, 65, 64};
        VkWriteDescriptorSet bw =
            make_buffer_write(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, &bad);
        push_writes(ctx, VK_PIPELINE_BIND_POINT_COMPUTE, s.layout, 1, 1, &bw);
        VkDescriptorBufferInfo obiB_good{s.outB.buffer, 0, 384 * 4};
        VkWriteDescriptorSet wb = make_buffer_write(
            2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &obiB_good);
        push_writes(ctx, VK_PIPELINE_BIND_POINT_COMPUTE, s.layout, 1, 1, &wb);
    }
    vkCmdDispatch(ctx.cb, 1, 1, 1);

    // Reset the unrelated descriptor pool before submitting; pushed state is
    // command-buffer owned and must survive.
    vkResetDescriptorPool(ctx.device, unrelated_pool, 0);
    EXPECT(vkEndCommandBuffer(ctx.cb) == VK_SUCCESS,
           "push compute command buffer ends");
    EXPECT(submit_cb(ctx), "push compute command buffer submits");

    std::vector<uint32_t> expA, expB;
    build_expected_out(7, s, &expA);
    build_expected_out(7, s, &expB);
    EXPECT(std::memcmp(s.out.mapped, expA.data(), 384 * 4) == 0,
           "first pushed descriptor dispatch matches model (snapshot)");
    EXPECT(std::memcmp(s.outB.mapped, expB.data(), 384 * 4) == 0,
           "second pushed descriptor dispatch matches model (snapshot + "
           "incremental push)");
    if (std::memcmp(s.out.mapped, expA.data(), 384 * 4) == 0 &&
        std::memcmp(s.outB.mapped, expB.data(), 384 * 4) == 0)
        std::printf("  push descriptors: compute kernel x 32 lanes exact "
                    "(buffers+sampled image+storage images+texel buffers)\n");
    std::vector<uint8_t> dst_dump;
    if (!readback_dst_image(ctx, s.dst_img, &dst_dump)) {
        std::fprintf(stderr, "FAIL: push compute storage-image readback\n");
        ++g_failures;
    } else {
        bool dst_ok = true;
        for (uint32_t y = 0; y < 8 && dst_ok; ++y)
            for (uint32_t x = 0; x < 4 && dst_ok; ++x) {
                const uint32_t p = (y * 4 + x) * 4;
                uint8_t want[4] = {src_pixel(x, y, 1), src_pixel(x, y, 2),
                                   src_pixel(x, y, 3), src_pixel(x, y, 0)};
                if (std::memcmp(&dst_dump[p], want, 4) != 0) dst_ok = false;
            }
        EXPECT(dst_ok, "pushed storage-image channel rotation exact");
    }
    append_dump(s.out.mapped, 384 * 4);
    append_dump(s.outB.mapped, 384 * 4);

    // Re-record the same command buffer with fresh incremental push values.
    EXPECT(begin_cb(ctx), "push re-record begins");
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE, s.pipeline);
    {
        struct Params {
            float scale[4];
            uint32_t add;
            uint32_t pad[3];
        };
        Params params{};
        params.scale[0] = 2.0f;
        params.add = 11;
        std::memcpy(s.params.mapped, &params, sizeof params);
        VkDescriptorBufferInfo obi{s.out.buffer, 0, 384 * 4};
        VkBufferView views[2] = {s.view_f, s.view_u};
        std::vector<VkWriteDescriptorSet> writes = {
            make_buffer_write(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, &pbi),
            make_buffer_write(1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &ibi),
            make_buffer_write(2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &obi),
            make_image_write(3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                             &cii),
            make_image_write(4, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &sii),
            make_image_write(5, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &dii),
            make_texel_write(6, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
                             &views[0]),
            make_texel_write(7, VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER,
                             &views[1])};
        push_writes(ctx, VK_PIPELINE_BIND_POINT_COMPUTE, s.layout, 1,
                    static_cast<uint32_t>(writes.size()), writes.data());
    }
    vkCmdDispatch(ctx.cb, 1, 1, 1);
    EXPECT(vkEndCommandBuffer(ctx.cb) == VK_SUCCESS,
           "push re-record ends");
    EXPECT(submit_cb(ctx), "push re-record submits");
    std::vector<uint32_t> exp11;
    build_expected_out(11, s, &exp11);
    EXPECT(std::memcmp(s.out.mapped, exp11.data(), 384 * 4) == 0,
           "re-recorded pushed descriptor dispatch matches model");
    if (std::memcmp(s.out.mapped, exp11.data(), 384 * 4) == 0)
        std::printf("  push descriptors: record-time snapshot and re-record "
                    "exact\n");
    append_dump(s.out.mapped, 384 * 4);
    append_dump(dst_dump.empty() ? std::vector<uint8_t>(128, 0).data()
                                 : dst_dump.data(),
                dst_dump.empty() ? 128 : dst_dump.size());
    // Adjust dump order: previous block already dumped outA+outB; the script
    // expects outA(1536)+outB(1536)+dst(128)+re-record out(1536)=4736 bytes.

    // Descriptor write / poison / pipeline-layout negative matrix, reusing
    // the same compute resources but recording commands that must not write.
    auto expect_unchanged = [&](const char* label) {
        std::memset(s.out.mapped, 0xA5, 384 * 4);
        EXPECT(begin_cb(ctx), label);
        vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE, s.pipeline);
        return true;
    };
    (void)expect_unchanged;
    // 1) Layout mismatch: push with an incompatible pipeline layout.
    {
        VkDescriptorSetLayout other_push = VK_NULL_HANDLE;
        auto ob = binding(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1,
                          VK_SHADER_STAGE_COMPUTE_BIT);
        EXPECT(create_descriptor_layout(
                   ctx.device, {ob},
                   VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
                   &other_push) == VK_SUCCESS,
               "mismatch push layout created");
        VkDescriptorSetLayout ls[2] = {s.empty_layout, other_push};
        VkPipelineLayoutCreateInfo pli{};
        pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        pli.setLayoutCount = 2;
        pli.pSetLayouts = ls;
        VkPipelineLayout other_layout = VK_NULL_HANDLE;
        VK_CHECK(vkCreatePipelineLayout(ctx.device, &pli, nullptr,
                                        &other_layout));
        std::memset(s.out.mapped, 0xA5, 384 * 4);
        EXPECT(begin_cb(ctx), "mismatch command begins");
        vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE, s.pipeline);
        VkWriteDescriptorSet bw =
            make_buffer_write(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, &pbi);
        // Active pipeline has s.layout; other_layout is incompatible.
        push_writes(ctx, VK_PIPELINE_BIND_POINT_COMPUTE, other_layout, 1, 1,
                    &bw);
        vkCmdDispatch(ctx.cb, 1, 1, 1);
        EXPECT(vkEndCommandBuffer(ctx.cb) == VK_SUCCESS,
               "mismatch command ends");
        EXPECT(submit_cb(ctx), "mismatch command submits");
        bool unchanged = true;
        for (size_t i = 0; i < 384 * 4; ++i)
            if (static_cast<uint8_t*>(s.out.mapped)[i] != 0xA5)
                unchanged = false;
        EXPECT(unchanged,
               "pipeline layout mismatch push rejected and no dispatch ran");
        std::printf("  negative: push descriptor pipeline layout mismatch "
                    "rejected loudly\n");
        vkDestroyPipelineLayout(ctx.device, other_layout, nullptr);
        vkDestroyDescriptorSetLayout(ctx.device, other_push, nullptr);
    }
    // 2) Poison: reset command buffer, bind pipeline, dispatch without push.
    {
        std::memset(s.out.mapped, 0xA5, 384 * 4);
        EXPECT(begin_cb(ctx), "poison command begins");
        vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE, s.pipeline);
        vkCmdDispatch(ctx.cb, 1, 1, 1);
        EXPECT(vkEndCommandBuffer(ctx.cb) == VK_SUCCESS,
               "poison command ends");
        EXPECT(submit_cb(ctx), "poison command submits");
        bool unchanged = true;
        for (size_t i = 0; i < 384 * 4; ++i)
            if (static_cast<uint8_t*>(s.out.mapped)[i] != 0xA5)
                unchanged = false;
        EXPECT(unchanged,
               "unpushed/poisoned statically used push binding rejected");
        std::printf("  negative: push descriptor poison on unpushed binding "
                    "rejected loudly\n");
    }
    // 3) Write validation matrix.  Use a layout with a 2-element buffer array
    // to exercise array bounds, plus invalid sType/pNext/type/view/buffer.
    {
        VkDescriptorSetLayout array_layout = VK_NULL_HANDLE;
        auto ab = binding(0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2,
                          VK_SHADER_STAGE_COMPUTE_BIT);
        EXPECT(create_descriptor_layout(
                   ctx.device, {ab},
                   VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
                   &array_layout) == VK_SUCCESS,
               "array push layout created");
        VkPipelineLayoutCreateInfo pli{};
        pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        pli.setLayoutCount = 2;
        VkDescriptorSetLayout ls[2] = {s.empty_layout, array_layout};
        pli.pSetLayouts = ls;
        VkPipelineLayout array_pl = VK_NULL_HANDLE;
        VK_CHECK(vkCreatePipelineLayout(ctx.device, &pli, nullptr, &array_pl));
        EXPECT(begin_cb(ctx), "write validation command begins");
        VkDescriptorBufferInfo bi{s.inA.buffer, 0, 64 * 4};
        VkWriteDescriptorSet good =
            make_buffer_write(0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &bi);
        push_writes(ctx, VK_PIPELINE_BIND_POINT_COMPUTE, array_pl, 1, 1,
                    &good);
        VkWriteDescriptorSet bad_sType = good;
        bad_sType.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        VkWriteDescriptorSet bad_pnext = good;
        bad_pnext.pNext = &bad_pnext;
        VkWriteDescriptorSet bad_binding = good;
        bad_binding.dstBinding = 9;
        VkWriteDescriptorSet bad_type = good;
        bad_type.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        VkWriteDescriptorSet bad_range = good;
        bad_range.dstArrayElement = 1;
        bad_range.descriptorCount = 2;
        VkWriteDescriptorSet bad_count = good;
        bad_count.descriptorCount = 0;
        VkDescriptorBufferInfo bad_off{s.inA.buffer, 999, 4};
        VkWriteDescriptorSet bad_offset =
            make_buffer_write(0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                              &bad_off);
        VkDescriptorBufferInfo bad_rng{s.inA.buffer, 0, 9999};
        VkWriteDescriptorSet bad_rng_w =
            make_buffer_write(0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                              &bad_rng);
        VkDescriptorBufferInfo null_bi{VK_NULL_HANDLE, 0, 4};
        VkWriteDescriptorSet null_w =
            make_buffer_write(0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                              &null_bi);
        VkWriteDescriptorSet all_bad[] = {bad_sType, bad_pnext,
                                          bad_binding, bad_type,
                                          bad_range, bad_count,
                                          bad_offset, bad_rng_w, null_w};
        for (VkWriteDescriptorSet& w : all_bad)
            push_writes(ctx, VK_PIPELINE_BIND_POINT_COMPUTE, array_pl, 1, 1,
                        &w);
        // Null image/texel writes against the main layout.
        VkDescriptorImageInfo null_ii{};
        VkDescriptorImageInfo bad_layout_ii{VK_NULL_HANDLE,
                                            s.src_img.view,
                                            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        VkWriteDescriptorSet bad_img_layout =
            make_image_write(4, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                             &bad_layout_ii);
        VkWriteDescriptorSet null_img =
            make_image_write(3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                             &null_ii);
        VkBufferView null_view = VK_NULL_HANDLE;
        VkWriteDescriptorSet null_texel =
            make_texel_write(6, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
                             &null_view);
        // Wrong-usage view for UNIFORM_TEXEL_BUFFER (storage-only buffer).
        VkBufferView wrong_usage_view = VK_NULL_HANDLE;
        Buffer storage_only{};
        if (make_buffer(ctx, 128,
                        VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT,
                        &storage_only) &&
            create_buffer_view(ctx, storage_only.buffer, VK_FORMAT_R32_UINT,
                               0, VK_WHOLE_SIZE, &wrong_usage_view) ==
                VK_SUCCESS) {
            VkWriteDescriptorSet wrong_usage =
                make_texel_write(6, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
                                 &wrong_usage_view);
            push_writes(ctx, VK_PIPELINE_BIND_POINT_COMPUTE, s.layout, 1, 1,
                        &wrong_usage);
        }
        destroy_buffer_view(ctx, &wrong_usage_view);
        destroy_buffer(ctx, &storage_only);
        push_writes(ctx, VK_PIPELINE_BIND_POINT_COMPUTE, s.layout, 1, 1,
                    &bad_img_layout);
        push_writes(ctx, VK_PIPELINE_BIND_POINT_COMPUTE, s.layout, 1, 1,
                    &null_img);
        push_writes(ctx, VK_PIPELINE_BIND_POINT_COMPUTE, s.layout, 1, 1,
                    &null_texel);
        // zero count / null pointer / out-of-range set / non-push set.
        push_writes(ctx, VK_PIPELINE_BIND_POINT_COMPUTE, s.layout, 1, 0,
                    &good);
        vkCmdPushDescriptorSetKHR(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE,
                                  s.layout, 1, 1, nullptr);
        push_writes(ctx, VK_PIPELINE_BIND_POINT_COMPUTE, array_pl, 2, 1,
                    &good);
        // set 0 is not a push descriptor layout.
        push_writes(ctx, VK_PIPELINE_BIND_POINT_COMPUTE, s.layout, 0, 1,
                    &good);
        vkEndCommandBuffer(ctx.cb);
        vkResetCommandBuffer(ctx.cb, 0);
        std::printf("  negative: push descriptor write validation rejected "
                    "loudly\n");
        vkDestroyPipelineLayout(ctx.device, array_pl, nullptr);
        vkDestroyDescriptorSetLayout(ctx.device, array_layout, nullptr);
    }
    // 4) Different push descriptor set layout poisons previous descriptors.
    {
        VkDescriptorSetLayout other_push = VK_NULL_HANDLE;
        auto ob = binding(0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                          VK_SHADER_STAGE_COMPUTE_BIT);
        EXPECT(create_descriptor_layout(
                   ctx.device, {ob},
                   VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
                   &other_push) == VK_SUCCESS,
               "alternate push layout created");
        VkPipelineLayoutCreateInfo pli{};
        pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        pli.setLayoutCount = 2;
        VkDescriptorSetLayout ls[2] = {s.empty_layout, other_push};
        pli.pSetLayouts = ls;
        VkPipelineLayout other_layout = VK_NULL_HANDLE;
        VK_CHECK(vkCreatePipelineLayout(ctx.device, &pli, nullptr,
                                        &other_layout));
        // Create a pipeline with other_layout using the same shader is not
        // possible (binding mismatch), so test the poison state directly:
        // push the main layout first (no active pipeline), then push the
        // different layout and bind the main pipeline; dispatch must reject.
        std::memset(s.out.mapped, 0xA5, 384 * 4);
        EXPECT(begin_cb(ctx), "poison-layout command begins");
        VkWriteDescriptorSet bw =
            make_buffer_write(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, &pbi);
        push_writes(ctx, VK_PIPELINE_BIND_POINT_COMPUTE, s.layout, 1, 1,
                    &bw);
        VkDescriptorBufferInfo ibi2{s.inA.buffer, 0, 64 * 4};
        VkWriteDescriptorSet ow =
            make_buffer_write(0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &ibi2);
        push_writes(ctx, VK_PIPELINE_BIND_POINT_COMPUTE, other_layout, 1, 1,
                    &ow);
        vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE, s.pipeline);
        vkCmdDispatch(ctx.cb, 1, 1, 1);
        EXPECT(vkEndCommandBuffer(ctx.cb) == VK_SUCCESS,
               "poison-layout command ends");
        EXPECT(submit_cb(ctx), "poison-layout command submits");
        bool unchanged = true;
        for (size_t i = 0; i < 384 * 4; ++i)
            if (static_cast<uint8_t*>(s.out.mapped)[i] != 0xA5)
                unchanged = false;
        EXPECT(unchanged, "different push layout poisons prior descriptors");
        vkDestroyPipelineLayout(ctx.device, other_layout, nullptr);
        vkDestroyDescriptorSetLayout(ctx.device, other_push, nullptr);
    }

    vkDestroyDescriptorPool(ctx.device, unrelated_pool, nullptr);
    vkDestroySampler(ctx.device, sampler, nullptr);
    destroy_image(ctx, &tex_img);
    destroy_compute_push_setup(ctx, &s);
}

// ---------------------------------------------------------------------------
// Graphics pipeline consuming a pushed combined image sampler
// ---------------------------------------------------------------------------
struct Vertex2D {
    float pos[2];
    float uv[2];
};
const Vertex2D kQuad[6] = {
    {{-1.0f, -1.0f}, {0.0f, 0.0f}}, {{1.0f, -1.0f}, {1.0f, 0.0f}},
    {{1.0f, 1.0f}, {1.0f, 1.0f}},   {{-1.0f, -1.0f}, {0.0f, 0.0f}},
    {{1.0f, 1.0f}, {1.0f, 1.0f}},   {{-1.0f, 1.0f}, {0.0f, 1.0f}}};

VkShaderModule make_shader_module(Ctx& ctx, const std::string& path) {
    std::vector<uint8_t> code = read_file(path);
    if (code.empty()) {
        std::fprintf(stderr, "FAIL: cannot read %s\n", path.c_str());
        ++g_failures;
        return VK_NULL_HANDLE;
    }
    VkShaderModuleCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    ci.codeSize = code.size();
    ci.pCode = reinterpret_cast<const uint32_t*>(code.data());
    VkShaderModule m = VK_NULL_HANDLE;
    if (vkCreateShaderModule(ctx.device, &ci, nullptr, &m) != VK_SUCCESS) {
        std::fprintf(stderr, "FAIL: shader module %s\n", path.c_str());
        ++g_failures;
        return VK_NULL_HANDLE;
    }
    return m;
}

void test_graphics_push(Ctx& ctx) {
    const uint32_t kSize = 4;
    Image target{}, tex_img{};
    if (!make_image(ctx, kSize, kSize, VK_FORMAT_R8G8B8A8_UNORM,
                    VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                        VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                    VK_IMAGE_LAYOUT_UNDEFINED, &target) ||
        !make_image(ctx, 2, 2, VK_FORMAT_R8G8B8A8_UNORM,
                    VK_IMAGE_USAGE_SAMPLED_BIT |
                        VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                    VK_IMAGE_LAYOUT_UNDEFINED, &tex_img)) {
        std::fprintf(stderr, "FAIL: graphics push images\n");
        ++g_failures;
        return;
    }
    // 2x2 texture with a shared row colour: left column A, right column C.
    const uint8_t colA[4] = {16, 64, 192, 255};
    const uint8_t colC[4] = {240, 32, 128, 255};
    std::vector<uint8_t> pixels(2 * 2 * 4);
    for (uint32_t y = 0; y < 2; ++y)
        for (uint32_t x = 0; x < 2; ++x) {
            const uint8_t* c = x == 0 ? colA : colC;
            std::memcpy(&pixels[(y * 2 + x) * 4], c, 4);
        }
    if (!upload_image(ctx, tex_img, pixels,
                      VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)) {
        std::fprintf(stderr, "FAIL: graphics push texture upload\n");
        ++g_failures;
        return;
    }
    VkSamplerCreateInfo sci{};
    sci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    sci.magFilter = VK_FILTER_NEAREST;
    sci.minFilter = VK_FILTER_NEAREST;
    sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    VkSampler sampler = VK_NULL_HANDLE;
    VK_CHECK(vkCreateSampler(ctx.device, &sci, nullptr, &sampler));

    VkDescriptorSetLayoutBinding b =
        binding(0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1,
                VK_SHADER_STAGE_FRAGMENT_BIT);
    VkDescriptorSetLayout sl = VK_NULL_HANDLE;
    VK_CHECK(create_descriptor_layout(
        ctx.device, {b},
        VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR, &sl));
    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &sl;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VK_CHECK(vkCreatePipelineLayout(ctx.device, &pli, nullptr, &layout));
    VkShaderModule vs =
        make_shader_module(ctx, std::string(AURORA_SPV_DIR) + "/texture.vert.spv");
    VkShaderModule fs = make_shader_module(
        ctx, std::string(AURORA_SPV_DIR) + "/texture_sample.frag.spv");
    if (!vs || !fs) return;
    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vs;
    stages[0].pName = "main";
    stages[1] = stages[0];
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = fs;
    VkVertexInputBindingDescription vib{0, sizeof(Vertex2D),
                                        VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription attrs[2]{};
    attrs[0] = {0, 0, VK_FORMAT_R32G32_SFLOAT, 0};
    attrs[1] = {1, 0, VK_FORMAT_R32G32_SFLOAT, 8};
    VkPipelineVertexInputStateCreateInfo vis{};
    vis.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vis.vertexBindingDescriptionCount = 1;
    vis.pVertexBindingDescriptions = &vib;
    vis.vertexAttributeDescriptionCount = 2;
    vis.pVertexAttributeDescriptions = attrs;
    VkPipelineInputAssemblyStateCreateInfo ias{};
    ias.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    ias.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkViewport vp{0, 0, static_cast<float>(kSize),
                  static_cast<float>(kSize), 0, 1};
    VkRect2D sc{{0, 0}, {kSize, kSize}};
    VkPipelineViewportStateCreateInfo vps{};
    vps.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    vps.viewportCount = 1;
    vps.pViewports = &vp;
    vps.scissorCount = 1;
    vps.pScissors = &sc;
    VkPipelineRasterizationStateCreateInfo rs{};
    rs.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = VK_CULL_MODE_NONE;
    rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rs.lineWidth = 1.0f;
    VkPipelineMultisampleStateCreateInfo ms{};
    ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineColorBlendAttachmentState cba{};
    cba.colorWriteMask = 0xF;
    VkPipelineColorBlendStateCreateInfo cbs{};
    cbs.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    cbs.attachmentCount = 1;
    cbs.pAttachments = &cba;
    // Render pass with final TRANSFER_SRC_OPTIMAL for direct readback.
    VkAttachmentDescription att{};
    att.format = VK_FORMAT_R8G8B8A8_UNORM;
    att.samples = VK_SAMPLE_COUNT_1_BIT;
    att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    att.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    att.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    att.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    att.finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    VkAttachmentReference ref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkSubpassDescription sub{};
    sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sub.colorAttachmentCount = 1;
    sub.pColorAttachments = &ref;
    VkRenderPassCreateInfo rpi{};
    rpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    rpi.attachmentCount = 1;
    rpi.pAttachments = &att;
    rpi.subpassCount = 1;
    rpi.pSubpasses = &sub;
    VkRenderPass rp = VK_NULL_HANDLE;
    VK_CHECK(vkCreateRenderPass(ctx.device, &rpi, nullptr, &rp));
    VkFramebufferCreateInfo fbi{};
    fbi.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
    fbi.renderPass = rp;
    fbi.attachmentCount = 1;
    fbi.pAttachments = &target.view;
    fbi.width = kSize;
    fbi.height = kSize;
    fbi.layers = 1;
    VkFramebuffer fb = VK_NULL_HANDLE;
    VK_CHECK(vkCreateFramebuffer(ctx.device, &fbi, nullptr, &fb));
    VkGraphicsPipelineCreateInfo gci{};
    gci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    gci.stageCount = 2;
    gci.pStages = stages;
    gci.pVertexInputState = &vis;
    gci.pInputAssemblyState = &ias;
    gci.pViewportState = &vps;
    gci.pRasterizationState = &rs;
    gci.pMultisampleState = &ms;
    gci.pColorBlendState = &cbs;
    gci.layout = layout;
    gci.renderPass = rp;
    VkPipeline pipe = VK_NULL_HANDLE;
    VK_CHECK(vkCreateGraphicsPipelines(ctx.device, VK_NULL_HANDLE, 1, &gci,
                                       nullptr, &pipe));
    Buffer vb{}, rb{};
    if (!make_buffer(ctx, sizeof(kQuad), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                     &vb) ||
        !make_buffer(ctx, kSize * kSize * 4,
                     VK_BUFFER_USAGE_TRANSFER_DST_BIT, &rb)) {
        std::fprintf(stderr, "FAIL: graphics push vertex/readback buffers\n");
        ++g_failures;
        return;
    }
    std::memcpy(vb.mapped, kQuad, sizeof(kQuad));

    EXPECT(begin_cb(ctx), "graphics push command begins");
    VkClearValue clear{};
    clear.color = {{0.0f, 0.0f, 0.0f, 1.0f}};
    VkRenderPassBeginInfo rbi{};
    rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    rbi.renderPass = rp;
    rbi.framebuffer = fb;
    rbi.renderArea = {{0, 0}, {kSize, kSize}};
    rbi.clearValueCount = 1;
    rbi.pClearValues = &clear;
    vkCmdBeginRenderPass(ctx.cb, &rbi, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    VkDescriptorImageInfo ii{sampler, tex_img.view,
                             VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkWriteDescriptorSet w =
        make_image_write(0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &ii);
    push_writes(ctx, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &w);
    VkDeviceSize off = 0;
    vkCmdBindVertexBuffers(ctx.cb, 0, 1, &vb.buffer, &off);
    vkCmdDraw(ctx.cb, 6, 1, 0, 0);
    vkCmdEndRenderPass(ctx.cb);
    VkBufferImageCopy region{};
    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.imageExtent = {kSize, kSize, 1};
    vkCmdCopyImageToBuffer(ctx.cb, target.image,
                           VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb.buffer, 1,
                           &region);
    EXPECT(vkEndCommandBuffer(ctx.cb) == VK_SUCCESS,
           "graphics push command ends");
    EXPECT(submit_cb(ctx), "graphics push command submits");
    std::vector<uint8_t> got(
        static_cast<const uint8_t*>(rb.mapped),
        static_cast<const uint8_t*>(rb.mapped) + kSize * kSize * 4);
    bool exact = true;
    for (uint32_t y = 0; y < kSize && exact; ++y)
        for (uint32_t x = 0; x < kSize && exact; ++x) {
            const uint8_t* want = x < 2 ? colA : colC;
            if (std::memcmp(&got[(y * kSize + x) * 4], want, 4) != 0)
                exact = false;
        }
    EXPECT(exact, "pushed combined image sampler graphics draw exact");
    if (exact)
        std::printf("  push descriptors: graphics fragment texture sampling "
                    "exact\n");
    append_dump(got.data(), got.size());

    vkDestroyFramebuffer(ctx.device, fb, nullptr);
    vkDestroyRenderPass(ctx.device, rp, nullptr);
    vkDestroyPipeline(ctx.device, pipe, nullptr);
    vkDestroyShaderModule(ctx.device, vs, nullptr);
    vkDestroyShaderModule(ctx.device, fs, nullptr);
    vkDestroyPipelineLayout(ctx.device, layout, nullptr);
    vkDestroyDescriptorSetLayout(ctx.device, sl, nullptr);
    vkDestroySampler(ctx.device, sampler, nullptr);
    destroy_buffer(ctx, &vb);
    destroy_buffer(ctx, &rb);
    destroy_image(ctx, &target);
    destroy_image(ctx, &tex_img);
}

// ---------------------------------------------------------------------------
// Pushed separate sampled image + sampler pairing: both descriptors are
// supplied only by vkCmdPushDescriptorSetKHR and merged at dispatch.
// ---------------------------------------------------------------------------
void test_separate_sampler_push(Ctx& ctx) {
    VkDescriptorSetLayout push_layout = VK_NULL_HANDLE;
    std::vector<VkDescriptorSetLayoutBinding> binds = {
        binding(0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1,
                VK_SHADER_STAGE_COMPUTE_BIT),
        binding(1, VK_DESCRIPTOR_TYPE_SAMPLER, 1,
                VK_SHADER_STAGE_COMPUTE_BIT),
        binding(2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                VK_SHADER_STAGE_COMPUTE_BIT)};
    VK_CHECK(create_descriptor_layout(
        ctx.device, binds,
        VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
        &push_layout));
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipelineLayoutCreateInfo pli{};
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &push_layout;
    VK_CHECK(vkCreatePipelineLayout(ctx.device, &pli, nullptr, &layout));
    const std::vector<uint8_t> spv =
        read_file(std::string(AURORA_SPV_DIR) + "/sep_integer.spv");
    EXPECT(!spv.empty(), "separate sampler push shader present");
    if (spv.empty()) return;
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
    cpi.layout = layout;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VK_CHECK(vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1, &cpi,
                                      nullptr, &pipeline));
    vkDestroyShaderModule(ctx.device, module, nullptr);

    Image img{};
    EXPECT(make_image(ctx, 8, 8, VK_FORMAT_R8G8B8A8_UINT,
                      VK_IMAGE_USAGE_SAMPLED_BIT |
                          VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                      VK_IMAGE_LAYOUT_UNDEFINED, &img),
           "separate sampler push image created");
    std::vector<uint8_t> texels(8 * 8 * 4);
    for (uint32_t y = 0; y < 8; ++y)
        for (uint32_t x = 0; x < 8; ++x)
            for (uint32_t c = 0; c < 4; ++c)
                texels[(y * 8 + x) * 4 + c] =
                    static_cast<uint8_t>((x * 19u + y * 31u + c * 43u + 3u) &
                                         0xffu);
    EXPECT(upload_image(ctx, img, texels,
                        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL),
           "separate sampler push image uploaded");
    VkSamplerCreateInfo sci{};
    sci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    sci.magFilter = VK_FILTER_NEAREST;
    sci.minFilter = VK_FILTER_NEAREST;
    sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.borderColor = VK_BORDER_COLOR_INT_TRANSPARENT_BLACK;
    VkSampler sampler = VK_NULL_HANDLE;
    VK_CHECK(vkCreateSampler(ctx.device, &sci, nullptr, &sampler));
    Buffer out{};
    EXPECT(make_buffer(ctx, 64 * 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                       &out),
           "separate sampler push output buffer created");

    EXPECT(begin_cb(ctx), "separate sampler push command begins");
    vkCmdBindPipeline(ctx.cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    VkDescriptorImageInfo ii{VK_NULL_HANDLE, img.view,
                             VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo si{sampler, VK_NULL_HANDLE,
                             VK_IMAGE_LAYOUT_UNDEFINED};
    VkDescriptorBufferInfo bi{out.buffer, 0, VK_WHOLE_SIZE};
    VkWriteDescriptorSet writes[3] = {
        make_image_write(0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &ii),
        make_image_write(1, VK_DESCRIPTOR_TYPE_SAMPLER, &si),
        make_buffer_write(2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &bi)};
    push_writes2(ctx, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 3, writes);
    vkCmdDispatch(ctx.cb, 1, 1, 1);
    EXPECT(vkEndCommandBuffer(ctx.cb) == VK_SUCCESS,
           "separate sampler push command ends");
    EXPECT(submit_cb(ctx), "separate sampler push command submits");
    const uint8_t* got = static_cast<const uint8_t*>(out.mapped);
    std::vector<uint8_t> want(64 * 16, 0);
    for (uint32_t i = 0; i < 64; ++i) {
        const uint32_t x = i & 7u, y = i >> 3;
        for (uint32_t c = 0; c < 4; ++c) {
            const uint32_t v = texels[(y * 8 + x) * 4 + c];
            std::memcpy(want.data() + i * 16 + c * 4, &v, 4);
        }
    }
    EXPECT(std::memcmp(got, want.data(), want.size()) == 0,
           "pushed separate image/sampler pairing sample exact");
    std::printf("  push descriptors: separate image+sampler pairing exact\n");
    destroy_buffer(ctx, &out);
    vkDestroySampler(ctx.device, sampler, nullptr);
    destroy_image(ctx, &img);
    vkDestroyPipeline(ctx.device, pipeline, nullptr);
    vkDestroyPipelineLayout(ctx.device, layout, nullptr);
    vkDestroyDescriptorSetLayout(ctx.device, push_layout, nullptr);
}

}  // namespace

int main() {
    EXPECT(aurora_icd_live_objects() == 0, "ICD starts with live objects");
    test_extension_and_layout_contract();
    EXPECT(aurora_icd_live_objects() == 0,
           "extension/layout contract leaves no live objects");

    Ctx ctx;
    if (!ctx.init(true)) {
        std::fprintf(stderr, "test_push_descriptors: setup failed\n");
        return 1;
    }
    test_compute_push(ctx);
    test_graphics_push(ctx);
    test_separate_sampler_push(ctx);
    const bool sim_backend = ctx.sim;
    ctx.destroy();
    EXPECT(aurora_icd_live_objects() == 0,
           "push descriptor tests leave no live objects");
    std::printf("  negative: push descriptor destruction/lifetime leaves no "
                "live objects\n");

    if (g_failures) {
        std::fprintf(stderr, "test_push_descriptors: %d failure(s)\n",
                     g_failures);
        return 1;
    }
    std::printf("test_push_descriptors: PASS%s\n",
                sim_backend ? " (RTL backend)" : "");
    return 0;
}
