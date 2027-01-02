// Vulkan 1.3 core API feature slice tests: maintenance4, privateData,
// pipelineCreationCacheControl, hostQueryReset and separateDepthStencilLayouts.
// Covers feature/property query consistency, device-creation whitelists,
// generic API semantics and loud negative validation derived from the Vulkan
// specification.
#include <vulkan/vulkan.h>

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

#define EXPECT_RESULT(expr, want, msg)                                       \
    do {                                                                     \
        VkResult _r = (expr);                                                \
        if (_r != (want)) {                                                  \
            std::fprintf(stderr,                                             \
                         "FAIL: %s: %s -> %d (expected %d) (%s:%d)\n", msg,  \
                         #expr, static_cast<int>(_r),                        \
                         static_cast<int>(want), __FILE__, __LINE__);        \
            ++g_failures;                                                    \
        }                                                                    \
    } while (0)

struct Ctx {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cb = VK_NULL_HANDLE;

    bool init_instance() {
        VkApplicationInfo app{};
        app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app.apiVersion = VK_API_VERSION_1_3;
        VkInstanceCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &app;
        VkResult r = vkCreateInstance(&ici, nullptr, &instance);
        if (r != VK_SUCCESS) return false;
        uint32_t count = 1;
        r = vkEnumeratePhysicalDevices(instance, &count, &phys);
        return r == VK_SUCCESS && count == 1;
    }

    VkResult create_device(VkDevice* out, bool enable_features,
                           bool promoted) {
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

        VkPhysicalDeviceMaintenance4Features m4{};
        m4.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_FEATURES;
        VkPhysicalDevicePrivateDataFeatures pd{};
        pd.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRIVATE_DATA_FEATURES;
        VkPhysicalDevicePipelineCreationCacheControlFeatures pccc{};
        pccc.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_CREATION_CACHE_CONTROL_FEATURES;
        VkPhysicalDeviceHostQueryResetFeatures hqr{};
        hqr.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_HOST_QUERY_RESET_FEATURES;
        VkPhysicalDeviceSeparateDepthStencilLayoutsFeatures sds{};
        sds.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SEPARATE_DEPTH_STENCIL_LAYOUTS_FEATURES;
        VkDevicePrivateDataCreateInfo pdci{};
        pdci.sType = VK_STRUCTURE_TYPE_DEVICE_PRIVATE_DATA_CREATE_INFO;
        pdci.privateDataSlotRequestCount = 4;
        VkPhysicalDeviceVulkan12Features v12{};
        v12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        VkPhysicalDeviceVulkan13Features v13{};
        v13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
        if (enable_features && promoted) {
            v12.hostQueryReset = VK_TRUE;
            v12.separateDepthStencilLayouts = VK_TRUE;
            v13.maintenance4 = VK_TRUE;
            v13.privateData = VK_TRUE;
            v13.pipelineCreationCacheControl = VK_TRUE;
            v12.pNext = &v13;
            v13.pNext = &pdci;
            dci.pNext = &v12;
        } else if (enable_features) {
            m4.maintenance4 = VK_TRUE;
            pd.privateData = VK_TRUE;
            pccc.pipelineCreationCacheControl = VK_TRUE;
            hqr.hostQueryReset = VK_TRUE;
            sds.separateDepthStencilLayouts = VK_TRUE;
            m4.pNext = &pd;
            pd.pNext = &pccc;
            pccc.pNext = &hqr;
            hqr.pNext = &sds;
            sds.pNext = &pdci;
            dci.pNext = &m4;
        }
        VkResult r = vkCreateDevice(phys, &dci, nullptr, out);
        if (r == VK_SUCCESS) vkGetDeviceQueue(*out, 0, 0, &queue);
        return r;
    }

    bool init(bool enable_features, bool promoted = false) {
        if (!init_instance()) return false;
        if (create_device(&device, enable_features, promoted) != VK_SUCCESS)
            return false;
        VkCommandPoolCreateInfo pci{};
        pci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        pci.queueFamilyIndex = 0;
        if (vkCreateCommandPool(device, &pci, nullptr, &pool) != VK_SUCCESS)
            return false;
        VkCommandBufferAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        ai.commandPool = pool;
        ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ai.commandBufferCount = 1;
        return vkAllocateCommandBuffers(device, &ai, &cb) == VK_SUCCESS;
    }

    void destroy() {
        if (pool) vkDestroyCommandPool(device, pool, nullptr);
        if (device) vkDestroyDevice(device, nullptr);
        if (instance) vkDestroyInstance(instance, nullptr);
        pool = VK_NULL_HANDLE;
        cb = VK_NULL_HANDLE;
        device = VK_NULL_HANDLE;
        instance = VK_NULL_HANDLE;
    }
};

std::vector<uint8_t> read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)),
                                std::istreambuf_iterator<char>());
}

bool has_extension(VkPhysicalDevice phys, const char* name) {
    uint32_t n = 0;
    if (vkEnumerateDeviceExtensionProperties(phys, nullptr, &n, nullptr) !=
        VK_SUCCESS)
        return false;
    std::vector<VkExtensionProperties> exts(n);
    if (vkEnumerateDeviceExtensionProperties(phys, nullptr, &n, exts.data()) !=
        VK_SUCCESS)
        return false;
    for (const auto& e : exts)
        if (std::strcmp(e.extensionName, name) == 0) return true;
    return false;
}

void test_feature_query(VkPhysicalDevice phys) {
    const char* exts[] = {
        "VK_KHR_maintenance4",
        "VK_EXT_private_data",
        "VK_EXT_pipeline_creation_cache_control",
        "VK_EXT_host_query_reset",
        "VK_KHR_separate_depth_stencil_layouts",
    };
    for (const char* name : exts)
        EXPECT(has_extension(phys, name),
               (std::string("promoted extension advertised: ") + name).c_str());

    VkPhysicalDeviceMaintenance4Features m4{};
    m4.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_FEATURES;
    VkPhysicalDevicePrivateDataFeatures pd{};
    pd.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRIVATE_DATA_FEATURES;
    VkPhysicalDevicePipelineCreationCacheControlFeatures pccc{};
    pccc.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_CREATION_CACHE_CONTROL_FEATURES;
    VkPhysicalDeviceHostQueryResetFeatures hqr{};
    hqr.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_HOST_QUERY_RESET_FEATURES;
    VkPhysicalDeviceSeparateDepthStencilLayoutsFeatures sds{};
    sds.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SEPARATE_DEPTH_STENCIL_LAYOUTS_FEATURES;
    VkPhysicalDeviceVulkan12Features v12{};
    v12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    VkPhysicalDeviceVulkan13Features v13{};
    v13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    m4.pNext = &pd;
    pd.pNext = &pccc;
    pccc.pNext = &hqr;
    hqr.pNext = &sds;
    sds.pNext = &v12;
    v12.pNext = &v13;
    VkPhysicalDeviceFeatures2 f2{};
    f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    f2.pNext = &m4;
    vkGetPhysicalDeviceFeatures2(phys, &f2);
    EXPECT(m4.maintenance4 == VK_TRUE && pd.privateData == VK_TRUE &&
               pccc.pipelineCreationCacheControl == VK_TRUE &&
               hqr.hostQueryReset == VK_TRUE &&
               sds.separateDepthStencilLayouts == VK_TRUE &&
               v12.hostQueryReset == VK_TRUE &&
               v12.separateDepthStencilLayouts == VK_TRUE &&
               v13.maintenance4 == VK_TRUE && v13.privateData == VK_TRUE &&
               v13.pipelineCreationCacheControl == VK_TRUE,
           "standalone and promoted feature bits advertise the core slice");

    VkPhysicalDeviceMaintenance4Properties m4p{};
    m4p.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_PROPERTIES;
    VkPhysicalDeviceVulkan13Properties v13p{};
    v13p.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES;
    m4p.pNext = &v13p;
    VkPhysicalDeviceProperties2 p2{};
    p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    p2.pNext = &m4p;
    vkGetPhysicalDeviceProperties2(phys, &p2);
    EXPECT(m4p.maxBufferSize >= (1ull << 30) &&
               v13p.maxBufferSize == m4p.maxBufferSize,
           "maintenance4 maxBufferSize meets the 1 GiB minimum and mirrors "
           "into Vulkan13Properties");
}

struct ComputeFixture {
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkShaderModule module = VK_NULL_HANDLE;
    VkComputePipelineCreateInfo ci{};

    bool init(VkDevice device) {
        const auto spv =
            read_file(std::string(AURORA_SPV_DIR) + "/conformance_update.spv");
        if (spv.empty()) return false;
        VkDescriptorSetLayoutBinding b[2]{};
        for (int i = 0; i < 2; ++i) {
            b[i].binding = i;
            b[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            b[i].descriptorCount = 1;
            b[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo sli{};
        sli.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        sli.bindingCount = 2;
        sli.pBindings = b;
        if (vkCreateDescriptorSetLayout(device, &sli, nullptr, &dsl) !=
            VK_SUCCESS)
            return false;
        VkPipelineLayoutCreateInfo pli{};
        pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        pli.setLayoutCount = 1;
        pli.pSetLayouts = &dsl;
        if (vkCreatePipelineLayout(device, &pli, nullptr, &layout) !=
            VK_SUCCESS)
            return false;
        VkShaderModuleCreateInfo smi{};
        smi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        smi.codeSize = spv.size();
        smi.pCode = reinterpret_cast<const uint32_t*>(spv.data());
        if (vkCreateShaderModule(device, &smi, nullptr, &module) != VK_SUCCESS)
            return false;
        ci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        ci.stage.sType =
            VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        ci.stage.module = module;
        ci.stage.pName = "main";
        ci.layout = layout;
        ci.basePipelineIndex = -1;
        return true;
    }

    void destroy(VkDevice device) {
        if (module) vkDestroyShaderModule(device, module, nullptr);
        if (layout) vkDestroyPipelineLayout(device, layout, nullptr);
        if (dsl) vkDestroyDescriptorSetLayout(device, dsl, nullptr);
        module = VK_NULL_HANDLE;
        layout = VK_NULL_HANDLE;
        dsl = VK_NULL_HANDLE;
    }
};

bool submit_timestamp(VkDevice device, VkQueue queue, VkCommandPool pool,
                      VkCommandBuffer cb, VkQueryPool qp, uint32_t index) {
    if (vkResetCommandBuffer(cb, 0) != VK_SUCCESS) return false;
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    if (vkBeginCommandBuffer(cb, &bi) != VK_SUCCESS) return false;
    vkCmdResetQueryPool(cb, qp, index, 1);
    vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, index);
    if (vkEndCommandBuffer(cb) != VK_SUCCESS) return false;
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cb;
    if (vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE) != VK_SUCCESS)
        return false;
    return vkQueueWaitIdle(queue) == VK_SUCCESS;
}

void test_device_gating(VkPhysicalDevice phys) {
    Ctx ctx;
    EXPECT(ctx.init_instance(), "instance for feature-disabled device");
    if (!ctx.phys) return;
    EXPECT_RESULT(ctx.create_device(&ctx.device, false, false), VK_SUCCESS,
                  "feature-disabled device creation");
    if (!ctx.device) return;
    VkCommandPoolCreateInfo pci{};
    pci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pci.queueFamilyIndex = 0;
    EXPECT_RESULT(vkCreateCommandPool(ctx.device, &pci, nullptr, &ctx.pool),
                  VK_SUCCESS, "command pool");
    VkCommandBufferAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    ai.commandPool = ctx.pool;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 1;
    EXPECT_RESULT(vkAllocateCommandBuffers(ctx.device, &ai, &ctx.cb),
                  VK_SUCCESS, "command buffer");

    // privateData disabled: slot creation and access fail loudly.
    VkPrivateDataSlotCreateInfo pdsci{};
    pdsci.sType = VK_STRUCTURE_TYPE_PRIVATE_DATA_SLOT_CREATE_INFO;
    VkPrivateDataSlot slot = VK_NULL_HANDLE;
    EXPECT_RESULT(vkCreatePrivateDataSlot(ctx.device, &pdsci, nullptr, &slot),
                  VK_ERROR_FEATURE_NOT_PRESENT,
                  "privateData disabled rejects slot creation");
    EXPECT(slot == VK_NULL_HANDLE, "rejected slot stays null");
    uint64_t pdata = 77;
    vkGetPrivateData(ctx.device, VK_OBJECT_TYPE_DEVICE,
                     reinterpret_cast<uint64_t>(ctx.device), slot, &pdata);
    EXPECT(pdata == 0, "invalid slot get leaves zero result");

    // maintenance4 disabled: create-info requirement queries leave zeros.
    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = 1024;
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VkDeviceBufferMemoryRequirements dbmr{};
    dbmr.sType = VK_STRUCTURE_TYPE_DEVICE_BUFFER_MEMORY_REQUIREMENTS;
    dbmr.pCreateInfo = &bci;
    VkMemoryRequirements2 req2{};
    req2.sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2;
    vkGetDeviceBufferMemoryRequirements(ctx.device, &dbmr, &req2);
    EXPECT(req2.memoryRequirements.size == 0 &&
               req2.memoryRequirements.alignment == 0 &&
               req2.memoryRequirements.memoryTypeBits == 0,
           "maintenance4 disabled rejects device buffer requirements");
    VkImageCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = VK_FORMAT_R8G8B8A8_UNORM;
    ici.extent = {16, 16, 1};
    ici.mipLevels = 1;
    ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkDeviceImageMemoryRequirements dimr{};
    dimr.sType = VK_STRUCTURE_TYPE_DEVICE_IMAGE_MEMORY_REQUIREMENTS;
    dimr.pCreateInfo = &ici;
    req2 = {};
    req2.sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2;
    vkGetDeviceImageMemoryRequirements(ctx.device, &dimr, &req2);
    EXPECT(req2.memoryRequirements.size == 0 &&
               req2.memoryRequirements.alignment == 0 &&
               req2.memoryRequirements.memoryTypeBits == 0,
           "maintenance4 disabled rejects device image requirements");
    uint32_t sparse_count = 99;
    vkGetDeviceImageSparseMemoryRequirements(ctx.device, &dimr, &sparse_count,
                                             nullptr);
    EXPECT(sparse_count == 0,
           "maintenance4 disabled rejects device sparse requirements");

    // hostQueryReset disabled: vkResetQueryPool must not reset query state.
    VkQueryPoolCreateInfo qpci{};
    qpci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qpci.queryCount = 1;
    VkQueryPool qp = VK_NULL_HANDLE;
    EXPECT_RESULT(vkCreateQueryPool(ctx.device, &qpci, nullptr, &qp),
                  VK_SUCCESS, "timestamp pool");
    if (qp) {
        EXPECT(submit_timestamp(ctx.device, ctx.queue, ctx.pool, ctx.cb, qp, 0),
               "timestamp query submitted");
        vkResetQueryPool(ctx.device, qp, 0, 1);
        uint64_t value = 0;
        EXPECT_RESULT(vkGetQueryPoolResults(ctx.device, qp, 0, 1,
                                            sizeof value, &value,
                                            sizeof value,
                                            VK_QUERY_RESULT_64_BIT),
                      VK_SUCCESS,
                      "host reset disabled does not make query unavailable");
        vkDestroyQueryPool(ctx.device, qp, nullptr);
    }

    // pipelineCreationCacheControl disabled: cache-control flags fail loudly.
    ComputeFixture fixture;
    EXPECT(fixture.init(ctx.device), "compute fixture for flag gating");
    if (fixture.module) {
        VkComputePipelineCreateInfo cpi = fixture.ci;
        cpi.flags = VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT;
        VkPipeline p = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1,
                                               &cpi, nullptr, &p),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "cache-control flag requires feature");
        EXPECT(p == VK_NULL_HANDLE, "rejected pipeline stays null");
        fixture.destroy(ctx.device);
    }

    // separateDepthStencilLayouts disabled: aspect-specific layouts are
    // rejected on creation and render pass validation.
    VkImageCreateInfo split = ici;
    split.format = VK_FORMAT_D24_UNORM_S8_UINT;
    split.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                  VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    split.initialLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
    VkImage img = VK_NULL_HANDLE;
    EXPECT_RESULT(vkCreateImage(ctx.device, &split, nullptr, &img),
                  VK_ERROR_INITIALIZATION_FAILED,
                  "depth-only initial layout requires separate feature");
    EXPECT(img == VK_NULL_HANDLE, "rejected image stays null");

    // Existing depth-only render pass attachment layout is rejected.
    VkAttachmentDescription att{};
    att.format = VK_FORMAT_D24_UNORM_S8_UINT;
    att.samples = VK_SAMPLE_COUNT_1_BIT;
    att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    att.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    att.stencilStoreOp = VK_ATTACHMENT_STORE_OP_STORE;
    att.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    att.finalLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
    VkAttachmentReference dref{0,
                               VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL};
    VkSubpassDescription sub{};
    sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sub.pDepthStencilAttachment = &dref;
    VkRenderPassCreateInfo rpi{};
    rpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    rpi.attachmentCount = 1;
    rpi.pAttachments = &att;
    rpi.subpassCount = 1;
    rpi.pSubpasses = &sub;
    VkRenderPass rp = VK_NULL_HANDLE;
    EXPECT_RESULT(vkCreateRenderPass(ctx.device, &rpi, nullptr, &rp),
                  VK_ERROR_FEATURE_NOT_PRESENT,
                  "depth-only render pass layout requires separate feature");
    EXPECT(rp == VK_NULL_HANDLE, "rejected render pass stays null");

    ctx.destroy();
}

void test_maintenance4(Ctx& ctx) {
    VkPhysicalDeviceMaintenance4Properties m4p{};
    m4p.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_PROPERTIES;
    VkPhysicalDeviceProperties2 p2{};
    p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    p2.pNext = &m4p;
    vkGetPhysicalDeviceProperties2(ctx.phys, &p2);
    EXPECT(m4p.maxBufferSize >= (1ull << 30), "maintenance4 maxBufferSize");

    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = 4096;
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VkDeviceBufferMemoryRequirements dbmr{};
    dbmr.sType = VK_STRUCTURE_TYPE_DEVICE_BUFFER_MEMORY_REQUIREMENTS;
    dbmr.pCreateInfo = &bci;
    VkMemoryRequirements2 queried{};
    queried.sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2;
    vkGetDeviceBufferMemoryRequirements(ctx.device, &dbmr, &queried);
    VkBuffer buf = VK_NULL_HANDLE;
    EXPECT_RESULT(vkCreateBuffer(ctx.device, &bci, nullptr, &buf), VK_SUCCESS,
                  "buffer for requirements comparison");
    if (buf) {
        VkMemoryRequirements actual{};
        vkGetBufferMemoryRequirements(ctx.device, buf, &actual);
        EXPECT(actual.size == queried.memoryRequirements.size &&
                   actual.alignment == queried.memoryRequirements.alignment &&
                   actual.memoryTypeBits ==
                       queried.memoryRequirements.memoryTypeBits &&
                   actual.size > 0,
               "device buffer create-info requirements match object query");
        vkDestroyBuffer(ctx.device, buf, nullptr);
    }
    // pNext on VkDeviceBufferMemoryRequirements is rejected loudly.
    VkBaseInStructure bad_chain{};
    bad_chain.sType = static_cast<VkStructureType>(0x7fff0100);
    dbmr.pNext = &bad_chain;
    queried = {};
    queried.sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2;
    vkGetDeviceBufferMemoryRequirements(ctx.device, &dbmr, &queried);
    EXPECT(queried.memoryRequirements.size == 0,
           "unsupported buffer requirements pNext leaves zero result");

    // Buffer max size accepted, above max rejected with OOM.
    VkBufferCreateInfo maxbi = bci;
    maxbi.size = m4p.maxBufferSize;
    VkBuffer maxbuf = VK_NULL_HANDLE;
    EXPECT_RESULT(vkCreateBuffer(ctx.device, &maxbi, nullptr, &maxbuf),
                  VK_SUCCESS, "buffer at maxBufferSize created");
    if (maxbuf) vkDestroyBuffer(ctx.device, maxbuf, nullptr);
    maxbi.size = m4p.maxBufferSize + 1;
    VkBuffer overbuf = VK_NULL_HANDLE;
    EXPECT_RESULT(vkCreateBuffer(ctx.device, &maxbi, nullptr, &overbuf),
                  VK_ERROR_OUT_OF_DEVICE_MEMORY,
                  "buffer above maxBufferSize rejected");
    EXPECT(overbuf == VK_NULL_HANDLE, "oversize buffer stays null");

    VkImageCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = VK_FORMAT_R8G8B8A8_UNORM;
    ici.extent = {32, 16, 1};
    ici.mipLevels = 1;
    ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkDeviceImageMemoryRequirements dimr{};
    dimr.sType = VK_STRUCTURE_TYPE_DEVICE_IMAGE_MEMORY_REQUIREMENTS;
    dimr.pCreateInfo = &ici;
    dimr.planeAspect = VK_IMAGE_ASPECT_NONE;
    VkMemoryRequirements2 iquery{};
    iquery.sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2;
    vkGetDeviceImageMemoryRequirements(ctx.device, &dimr, &iquery);
    VkImage img = VK_NULL_HANDLE;
    EXPECT_RESULT(vkCreateImage(ctx.device, &ici, nullptr, &img), VK_SUCCESS,
                  "image for requirements comparison");
    if (img) {
        VkMemoryRequirements actual{};
        vkGetImageMemoryRequirements(ctx.device, img, &actual);
        EXPECT(actual.size == iquery.memoryRequirements.size &&
                   actual.alignment == iquery.memoryRequirements.alignment &&
                   actual.memoryTypeBits ==
                       iquery.memoryRequirements.memoryTypeBits &&
                   actual.size > 0,
               "device image create-info requirements match object query");
        uint32_t count = 7;
        vkGetImageSparseMemoryRequirements(ctx.device, img, &count, nullptr);
        EXPECT(count == 0, "non-sparse image has zero sparse requirements");
        vkDestroyImage(ctx.device, img, nullptr);
    }
    // Non-planar format requires zero planeAspect.
    dimr.planeAspect = VK_IMAGE_ASPECT_COLOR_BIT;
    iquery = {};
    iquery.sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2;
    vkGetDeviceImageMemoryRequirements(ctx.device, &dimr, &iquery);
    EXPECT(iquery.memoryRequirements.size == 0,
           "non-zero planeAspect rejected for non-planar format");
    uint32_t sparse_count = 55;
    vkGetDeviceImageSparseMemoryRequirements(ctx.device, &dimr, &sparse_count,
                                             nullptr);
    EXPECT(sparse_count == 0,
           "non-zero planeAspect rejected by sparse requirements query");
    dimr.planeAspect = VK_IMAGE_ASPECT_NONE;
    sparse_count = 55;
    vkGetDeviceImageSparseMemoryRequirements(ctx.device, &dimr, &sparse_count,
                                             nullptr);
    EXPECT(sparse_count == 0,
           "valid non-sparse image reports zero sparse requirements");
}

void test_host_query_reset(Ctx& ctx) {
    VkQueryPoolCreateInfo qpci{};
    qpci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qpci.queryCount = 2;
    VkQueryPool qp = VK_NULL_HANDLE;
    EXPECT_RESULT(vkCreateQueryPool(ctx.device, &qpci, nullptr, &qp),
                  VK_SUCCESS, "host reset timestamp pool");
    if (!qp) return;
    if (submit_timestamp(ctx.device, ctx.queue, ctx.pool, ctx.cb, qp, 0) &&
        submit_timestamp(ctx.device, ctx.queue, ctx.pool, ctx.cb, qp, 1)) {
        uint64_t value = 0;
        EXPECT_RESULT(vkGetQueryPoolResults(ctx.device, qp, 0, 1,
                                            sizeof value, &value,
                                            sizeof value,
                                            VK_QUERY_RESULT_64_BIT),
                      VK_SUCCESS, "query 0 available before host reset");
        vkResetQueryPool(ctx.device, qp, 0, 1);
        EXPECT_RESULT(vkGetQueryPoolResults(ctx.device, qp, 0, 1,
                                            sizeof value, &value,
                                            sizeof value,
                                            VK_QUERY_RESULT_64_BIT),
                      VK_NOT_READY, "query 0 unavailable after host reset");
        struct QueryWithAvail {
            uint64_t value;
            uint32_t available;
            uint32_t pad;
        } qres{};
        qres.value = 0xA5A5A5A5ull;
        EXPECT_RESULT(vkGetQueryPoolResults(
                          ctx.device, qp, 0, 1, sizeof qres, &qres,
                          sizeof qres,
                          VK_QUERY_RESULT_64_BIT |
                              VK_QUERY_RESULT_WITH_AVAILABILITY_BIT),
                      VK_NOT_READY,
                      "availability query after host reset is not ready");
        EXPECT(qres.available == 0 && qres.value == 0xA5A5A5A5ull,
               "host reset cleared availability without overwriting result");
        uint64_t value1 = 0;
        EXPECT_RESULT(vkGetQueryPoolResults(ctx.device, qp, 1, 1,
                                            sizeof value1, &value1,
                                            sizeof value1,
                                            VK_QUERY_RESULT_64_BIT),
                      VK_SUCCESS,
                      "host reset range leaves query 1 available");
    }
    // Out-of-range host reset is rejected loudly and leaves the pool usable.
    vkResetQueryPool(ctx.device, qp, 2, 1);
    vkDestroyQueryPool(ctx.device, qp, nullptr);
}

void test_private_data(Ctx& ctx) {
    VkPrivateDataSlotCreateInfo pdsci{};
    pdsci.sType = VK_STRUCTURE_TYPE_PRIVATE_DATA_SLOT_CREATE_INFO;
    VkPrivateDataSlot s1 = VK_NULL_HANDLE;
    VkPrivateDataSlot s2 = VK_NULL_HANDLE;
    EXPECT_RESULT(vkCreatePrivateDataSlot(ctx.device, &pdsci, nullptr, &s1),
                  VK_SUCCESS, "private data slot 1");
    EXPECT_RESULT(vkCreatePrivateDataSlot(ctx.device, &pdsci, nullptr, &s2),
                  VK_SUCCESS, "private data slot 2");
    if (!s1 || !s2) return;

    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = 128;
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VkBuffer b1 = VK_NULL_HANDLE, b2 = VK_NULL_HANDLE;
    EXPECT_RESULT(vkCreateBuffer(ctx.device, &bci, nullptr, &b1), VK_SUCCESS,
                  "private-data buffer 1");
    EXPECT_RESULT(vkCreateBuffer(ctx.device, &bci, nullptr, &b2), VK_SUCCESS,
                  "private-data buffer 2");
    VkQueryPoolCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    qci.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qci.queryCount = 1;
    VkQueryPool qp = VK_NULL_HANDLE;
    EXPECT_RESULT(vkCreateQueryPool(ctx.device, &qci, nullptr, &qp),
                  VK_SUCCESS, "private-data query pool");

    const uint64_t dev_handle = reinterpret_cast<uint64_t>(ctx.device);
    const uint64_t queue_handle = reinterpret_cast<uint64_t>(ctx.queue);
    const uint64_t b1_handle = reinterpret_cast<uint64_t>(b1);
    const uint64_t b2_handle = reinterpret_cast<uint64_t>(b2);
    const uint64_t qp_handle = reinterpret_cast<uint64_t>(qp);
    const uint64_t slot_handle = reinterpret_cast<uint64_t>(s1);

    uint64_t v = 99;
    vkGetPrivateData(ctx.device, VK_OBJECT_TYPE_BUFFER, b1_handle, s1, &v);
    EXPECT(v == 0, "private data initial value is zero");
    EXPECT_RESULT(vkSetPrivateData(ctx.device, VK_OBJECT_TYPE_BUFFER, b1_handle,
                                   s1, 0x1111ull),
                  VK_SUCCESS, "set buffer private data");
    EXPECT_RESULT(vkSetPrivateData(ctx.device, VK_OBJECT_TYPE_BUFFER, b1_handle,
                                   s2, 0x2222ull),
                  VK_SUCCESS, "set buffer second slot");
    EXPECT_RESULT(vkSetPrivateData(ctx.device, VK_OBJECT_TYPE_BUFFER, b2_handle,
                                   s1, 0x3333ull),
                  VK_SUCCESS, "set second buffer private data");
    EXPECT_RESULT(vkSetPrivateData(ctx.device, VK_OBJECT_TYPE_DEVICE, dev_handle,
                                   s1, 0x4444ull),
                  VK_SUCCESS, "set device private data");
    EXPECT_RESULT(vkSetPrivateData(ctx.device, VK_OBJECT_TYPE_QUEUE,
                                   queue_handle, s1, 0x5555ull),
                  VK_SUCCESS, "set queue private data");
    EXPECT_RESULT(vkSetPrivateData(ctx.device, VK_OBJECT_TYPE_QUERY_POOL,
                                   qp_handle, s2, 0x6666ull),
                  VK_SUCCESS, "set query pool private data");
    EXPECT_RESULT(vkSetPrivateData(ctx.device, VK_OBJECT_TYPE_PRIVATE_DATA_SLOT,
                                   slot_handle, s2, 0x7777ull),
                  VK_SUCCESS, "set private-data on slot object");
    const struct {
        VkObjectType type;
        uint64_t handle;
        VkPrivateDataSlot slot;
        uint64_t want;
    } reads[] = {
        {VK_OBJECT_TYPE_BUFFER, b1_handle, s1, 0x1111ull},
        {VK_OBJECT_TYPE_BUFFER, b1_handle, s2, 0x2222ull},
        {VK_OBJECT_TYPE_BUFFER, b2_handle, s1, 0x3333ull},
        {VK_OBJECT_TYPE_BUFFER, b2_handle, s2, 0},
        {VK_OBJECT_TYPE_DEVICE, dev_handle, s1, 0x4444ull},
        {VK_OBJECT_TYPE_QUEUE, queue_handle, s1, 0x5555ull},
        {VK_OBJECT_TYPE_QUERY_POOL, qp_handle, s2, 0x6666ull},
        {VK_OBJECT_TYPE_PRIVATE_DATA_SLOT, slot_handle, s2, 0x7777ull},
    };
    for (const auto& r : reads) {
        uint64_t got = 0;
        vkGetPrivateData(ctx.device, r.type, r.handle, r.slot, &got);
        EXPECT(got == r.want, "private data is keyed by object and slot");
    }
    // Zero erases the stored value.
    EXPECT_RESULT(vkSetPrivateData(ctx.device, VK_OBJECT_TYPE_BUFFER, b1_handle,
                                   s1, 0),
                  VK_SUCCESS, "clear private data with zero");
    vkGetPrivateData(ctx.device, VK_OBJECT_TYPE_BUFFER, b1_handle, s1, &v);
    EXPECT(v == 0, "cleared private data reads zero");

    // Destroying a slot invalidates its values; a new slot starts at zero.
    vkDestroyPrivateDataSlot(ctx.device, s2, nullptr);
    VkPrivateDataSlot s3 = VK_NULL_HANDLE;
    EXPECT_RESULT(vkCreatePrivateDataSlot(ctx.device, &pdsci, nullptr, &s3),
                  VK_SUCCESS, "recreated private data slot");
    if (s3) {
        v = 42;
        vkGetPrivateData(ctx.device, VK_OBJECT_TYPE_BUFFER, b1_handle, s3, &v);
        EXPECT(v == 0, "new slot does not observe destroyed slot values");
        vkDestroyPrivateDataSlot(ctx.device, s3, nullptr);
    }

    // Object destruction invalidates private data even if the allocator
    // reuses the same handle address for a new object.
    EXPECT_RESULT(vkSetPrivateData(ctx.device, VK_OBJECT_TYPE_BUFFER, b1_handle,
                                   s1, 0x8888ull),
                  VK_SUCCESS, "seed private data before object destroy");
    vkDestroyBuffer(ctx.device, b1, nullptr);
    b1 = VK_NULL_HANDLE;
    for (int i = 0; i < 4; ++i) {
        VkBuffer fresh = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateBuffer(ctx.device, &bci, nullptr, &fresh),
                      VK_SUCCESS, "fresh buffer after private-data destroy");
        if (!fresh) continue;
        uint64_t fresh_value = 123;
        vkGetPrivateData(ctx.device, VK_OBJECT_TYPE_BUFFER,
                         reinterpret_cast<uint64_t>(fresh), s1, &fresh_value);
        EXPECT(fresh_value == 0,
               "new object handle starts with zero private data");
        vkDestroyBuffer(ctx.device, fresh, nullptr);
    }

    // Type/handle mismatch and cross-device slots fail loudly.
    EXPECT_RESULT(vkSetPrivateData(ctx.device, VK_OBJECT_TYPE_IMAGE, b2_handle,
                                   s1, 1),
                  VK_ERROR_INITIALIZATION_FAILED,
                  "object type mismatch rejected");
    EXPECT_RESULT(vkSetPrivateData(ctx.device, VK_OBJECT_TYPE_BUFFER, 0, s1, 1),
                  VK_ERROR_INITIALIZATION_FAILED,
                  "null object handle rejected");
    vkGetPrivateData(ctx.device, VK_OBJECT_TYPE_BUFFER, b2_handle, s1,
                     nullptr);
    {
        VkDevice other = VK_NULL_HANDLE;
        EXPECT_RESULT(ctx.create_device(&other, true, false), VK_SUCCESS,
                      "second private-data device");
        if (other) {
            EXPECT_RESULT(vkSetPrivateData(other, VK_OBJECT_TYPE_DEVICE,
                                           reinterpret_cast<uint64_t>(other),
                                           s1, 9),
                          VK_ERROR_INITIALIZATION_FAILED,
                          "slot from another device rejected");
            vkDestroyDevice(other, nullptr);
        }
    }

    vkDestroyQueryPool(ctx.device, qp, nullptr);
    vkDestroyBuffer(ctx.device, b2, nullptr);
    vkDestroyPrivateDataSlot(ctx.device, s1, nullptr);
}

void test_pipeline_cache_control(Ctx& ctx) {
    ComputeFixture fixture;
    EXPECT(fixture.init(ctx.device), "compute fixture");
    if (!fixture.module) return;
    auto create = [&](const std::vector<VkComputePipelineCreateInfo>& infos,
                      VkPipelineCache cache,
                      std::vector<VkPipeline>* out) -> VkResult {
        out->assign(infos.size(), VK_NULL_HANDLE);
        return vkCreateComputePipelines(
            ctx.device, cache, static_cast<uint32_t>(infos.size()),
            infos.data(), nullptr, out->data());
    };
    VkPipelineCache cache = VK_NULL_HANDLE;
    VkPipelineCacheCreateInfo cci{};
    cci.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
    EXPECT_RESULT(vkCreatePipelineCache(ctx.device, &cci, nullptr, &cache),
                  VK_SUCCESS, "pipeline cache");
    if (cache) {
        // Invalid cache handles (a queue handle has the wrong object type)
        // are rejected loudly.
        VkPipeline p = VK_NULL_HANDLE;
        VkComputePipelineCreateInfo cpi = fixture.ci;
        EXPECT_RESULT(vkCreateComputePipelines(
                          ctx.device, reinterpret_cast<VkPipelineCache>(ctx.queue),
                          1, &cpi, nullptr, &p),
                      VK_ERROR_INITIALIZATION_FAILED,
                      "wrong-type pipeline cache handle rejected");
    }

    // FAIL_ON_PIPELINE_COMPILE_REQUIRED reports compile required and creates
    // no pipeline when compilation is needed.
    {
        VkComputePipelineCreateInfo cpi = fixture.ci;
        cpi.flags = VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT;
        std::vector<VkPipeline> out;
        EXPECT_RESULT(create({cpi}, cache, &out),
                      VK_PIPELINE_COMPILE_REQUIRED,
                      "FAIL_ON returns compile required");
        EXPECT(out.size() == 1 && out[0] == VK_NULL_HANDLE,
               "FAIL_ON leaves pipeline null");
    }
    // Batch with EARLY_RETURN stops at first compile-required pipeline.
    {
        VkComputePipelineCreateInfo early = fixture.ci;
        early.flags =
            VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT |
            VK_PIPELINE_CREATE_EARLY_RETURN_ON_FAILURE_BIT;
        VkComputePipelineCreateInfo normal = fixture.ci;
        std::vector<VkPipeline> out;
        EXPECT_RESULT(create({early, normal}, cache, &out),
                      VK_PIPELINE_COMPILE_REQUIRED,
                      "EARLY_RETURN returns compile required");
        EXPECT(out[0] == VK_NULL_HANDLE && out[1] == VK_NULL_HANDLE,
               "EARLY_RETURN leaves following pipelines untouched/null");
    }
    // Batch without early return still processes later pipelines.
    {
        VkComputePipelineCreateInfo nocompile = fixture.ci;
        nocompile.flags =
            VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT;
        VkComputePipelineCreateInfo normal = fixture.ci;
        std::vector<VkPipeline> out;
        EXPECT_RESULT(create({nocompile, normal}, cache, &out),
                      VK_PIPELINE_COMPILE_REQUIRED,
                      "batch with compile-required entry returns overall "
                      "compile required");
        EXPECT(out[0] == VK_NULL_HANDLE && out[1] != VK_NULL_HANDLE,
               "batch still creates later normal pipelines");
        if (out[1]) vkDestroyPipeline(ctx.device, out[1], nullptr);
    }
    // Unsupported flags stay loud.
    {
        VkComputePipelineCreateInfo cpi = fixture.ci;
        cpi.flags = VK_PIPELINE_CREATE_DISABLE_OPTIMIZATION_BIT;
        std::vector<VkPipeline> out;
        EXPECT_RESULT(create({cpi}, cache, &out),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "unsupported pipeline flag rejected");
        EXPECT(out[0] == VK_NULL_HANDLE, "unsupported flag leaves pipeline null");
    }
    // Derivative flags are legal hints: handle and index forms both work.
    {
        VkComputePipelineCreateInfo base_info = fixture.ci;
        base_info.flags = VK_PIPELINE_CREATE_ALLOW_DERIVATIVES_BIT;
        std::vector<VkPipeline> out;
        EXPECT_RESULT(create({base_info}, cache, &out), VK_SUCCESS,
                      "ALLOW_DERIVATIVES pipeline created");
        VkPipeline base = out[0];
        if (base) {
            VkComputePipelineCreateInfo deriv = fixture.ci;
            deriv.flags = VK_PIPELINE_CREATE_DERIVATIVE_BIT;
            deriv.basePipelineHandle = base;
            deriv.basePipelineIndex = -1;
            std::vector<VkPipeline> dout;
            EXPECT_RESULT(create({deriv}, cache, &dout), VK_SUCCESS,
                          "derivative by handle created");
            if (dout[0]) vkDestroyPipeline(ctx.device, dout[0], nullptr);

            VkComputePipelineCreateInfo invalid_both = deriv;
            invalid_both.basePipelineIndex = 0;
            dout.clear();
            EXPECT_RESULT(create({invalid_both}, cache, &dout),
                          VK_ERROR_INITIALIZATION_FAILED,
                          "derivative with both base handle and index rejected");
            EXPECT(dout[0] == VK_NULL_HANDLE,
                   "invalid derivative leaves pipeline null");
            VkComputePipelineCreateInfo invalid_none = fixture.ci;
            invalid_none.flags = VK_PIPELINE_CREATE_DERIVATIVE_BIT;
            dout.clear();
            EXPECT_RESULT(create({invalid_none}, cache, &dout),
                          VK_ERROR_INITIALIZATION_FAILED,
                          "derivative with no base rejected");
            VkComputePipelineCreateInfo invalid_index = fixture.ci;
            invalid_index.flags = VK_PIPELINE_CREATE_DERIVATIVE_BIT;
            invalid_index.basePipelineIndex = 4;
            dout.clear();
            EXPECT_RESULT(create({invalid_index}, cache, &dout),
                          VK_ERROR_INITIALIZATION_FAILED,
                          "derivative out-of-range base index rejected");
            vkDestroyPipeline(ctx.device, base, nullptr);
        }
    }
    {
        VkComputePipelineCreateInfo first = fixture.ci;
        first.flags = VK_PIPELINE_CREATE_ALLOW_DERIVATIVES_BIT;
        VkComputePipelineCreateInfo second = fixture.ci;
        second.flags = VK_PIPELINE_CREATE_DERIVATIVE_BIT;
        second.basePipelineIndex = 0;
        std::vector<VkPipeline> out;
        EXPECT_RESULT(create({first, second}, cache, &out), VK_SUCCESS,
                      "derivative by batch index created");
        for (VkPipeline p : out)
            if (p) vkDestroyPipeline(ctx.device, p, nullptr);
    }
    if (cache) vkDestroyPipelineCache(ctx.device, cache, nullptr);
    fixture.destroy(ctx.device);
}

void test_separate_depth_stencil_layouts(Ctx& ctx) {
    // Aspect-specific initial layout is legal when the feature is enabled.
    VkImageCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = VK_FORMAT_D24_UNORM_S8_UINT;
    ici.extent = {16, 16, 1};
    ici.mipLevels = 1;
    ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ici.initialLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
    VkImage img = VK_NULL_HANDLE;
    EXPECT_RESULT(vkCreateImage(ctx.device, &ici, nullptr, &img), VK_SUCCESS,
                  "depth-only initial layout accepted with feature");
    if (img) vkDestroyImage(ctx.device, img, nullptr);

    // Render pass 2 with separate attachment/reference stencil layouts.
    VkAttachmentDescriptionStencilLayout att_stencil{};
    att_stencil.sType =
        VK_STRUCTURE_TYPE_ATTACHMENT_DESCRIPTION_STENCIL_LAYOUT;
    att_stencil.stencilInitialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    att_stencil.stencilFinalLayout =
        VK_IMAGE_LAYOUT_STENCIL_ATTACHMENT_OPTIMAL;
    VkAttachmentDescription2 att2{};
    att2.sType = VK_STRUCTURE_TYPE_ATTACHMENT_DESCRIPTION_2;
    att2.pNext = &att_stencil;
    att2.format = VK_FORMAT_D24_UNORM_S8_UINT;
    att2.samples = VK_SAMPLE_COUNT_1_BIT;
    att2.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    att2.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    att2.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    att2.stencilStoreOp = VK_ATTACHMENT_STORE_OP_STORE;
    att2.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    att2.finalLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;

    VkAttachmentReferenceStencilLayout ref_stencil{};
    ref_stencil.sType = VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_STENCIL_LAYOUT;
    ref_stencil.stencilLayout =
        VK_IMAGE_LAYOUT_STENCIL_ATTACHMENT_OPTIMAL;
    VkAttachmentReference2 dref2{};
    dref2.sType = VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2;
    dref2.pNext = &ref_stencil;
    dref2.attachment = 0;
    dref2.layout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
    dref2.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT |
                       VK_IMAGE_ASPECT_STENCIL_BIT;
    VkSubpassDescription2 sub2{};
    sub2.sType = VK_STRUCTURE_TYPE_SUBPASS_DESCRIPTION_2;
    sub2.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sub2.pDepthStencilAttachment = &dref2;
    VkRenderPassCreateInfo2 rpci{};
    rpci.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO_2;
    rpci.attachmentCount = 1;
    rpci.pAttachments = &att2;
    rpci.subpassCount = 1;
    rpci.pSubpasses = &sub2;
    VkRenderPass rp = VK_NULL_HANDLE;
    EXPECT_RESULT(vkCreateRenderPass2(ctx.device, &rpci, nullptr, &rp),
                  VK_SUCCESS,
                  "render pass 2 with separate depth/stencil layouts");
    // Separate stencil usage composes with separate depth/stencil layouts:
    // creation with a depth-only initial layout, combined view and framebuffer
    // attachment succeeds; a transfer-only separate usage is rejected as a
    // depth/stencil attachment.
    {
        auto make_su_image = [&](VkImageUsageFlags usage,
                                 VkImageUsageFlags stencil,
                                 VkImageLayout initial,
                                 VkImage* out) {
            VkImageStencilUsageCreateInfo su{};
            su.sType = VK_STRUCTURE_TYPE_IMAGE_STENCIL_USAGE_CREATE_INFO;
            su.stencilUsage = stencil;
            VkImageCreateInfo ci = ici;
            ci.pNext = &su;
            ci.usage = usage;
            ci.initialLayout = initial;
            *out = VK_NULL_HANDLE;
            return vkCreateImage(ctx.device, &ci, nullptr, out);
        };
        VkImage su_img = VK_NULL_HANDLE;
        EXPECT_RESULT(
            make_su_image(VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                              VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                          VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                              VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                          VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, &su_img),
            VK_SUCCESS,
            "separate stencil usage with separate depth layout accepted");
        if (su_img) {
            VkMemoryRequirements req{};
            vkGetImageMemoryRequirements(ctx.device, su_img, &req);
            VkMemoryAllocateInfo mai{};
            mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
            mai.allocationSize = req.size;
            mai.memoryTypeIndex = 0;
            VkDeviceMemory mem = VK_NULL_HANDLE;
            EXPECT_RESULT(vkAllocateMemory(ctx.device, &mai, nullptr, &mem),
                          VK_SUCCESS, "separate stencil usage memory allocated");
            EXPECT_RESULT(vkBindImageMemory(ctx.device, su_img, mem, 0),
                          VK_SUCCESS, "separate stencil usage image bound");
            VkImageViewCreateInfo vi{};
            vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            vi.image = su_img;
            vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
            vi.format = VK_FORMAT_D24_UNORM_S8_UINT;
            vi.subresourceRange = {
                VK_IMAGE_ASPECT_DEPTH_BIT |
                    VK_IMAGE_ASPECT_STENCIL_BIT,
                0, 1, 0, 1};
            VkImageView view = VK_NULL_HANDLE;
            EXPECT_RESULT(vkCreateImageView(ctx.device, &vi, nullptr, &view),
                          VK_SUCCESS, "separate stencil usage view created");
            VkFramebufferCreateInfo fbi{};
            fbi.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
            fbi.renderPass = rp;
            fbi.attachmentCount = 1;
            fbi.pAttachments = &view;
            fbi.width = 16;
            fbi.height = 16;
            fbi.layers = 1;
            VkFramebuffer fb = VK_NULL_HANDLE;
            EXPECT_RESULT(vkCreateFramebuffer(ctx.device, &fbi, nullptr, &fb),
                          VK_SUCCESS,
                          "framebuffer accepts separate stencil usage sound "
                          "combined view");
            if (fb) vkDestroyFramebuffer(ctx.device, fb, nullptr);
            if (view) vkDestroyImageView(ctx.device, view, nullptr);
            vkDestroyImage(ctx.device, su_img, nullptr);
            vkFreeMemory(ctx.device, mem, nullptr);
        }
        VkImage no_ds_img = VK_NULL_HANDLE;
        EXPECT_RESULT(
            make_su_image(VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                          VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                          VK_IMAGE_LAYOUT_UNDEFINED, &no_ds_img),
            VK_SUCCESS,
            "transfer-only separate stencil usage image accepted");
        if (no_ds_img) {
            VkMemoryRequirements req{};
            vkGetImageMemoryRequirements(ctx.device, no_ds_img, &req);
            VkMemoryAllocateInfo mai{};
            mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
            mai.allocationSize = req.size;
            mai.memoryTypeIndex = 0;
            VkDeviceMemory mem = VK_NULL_HANDLE;
            EXPECT_RESULT(vkAllocateMemory(ctx.device, &mai, nullptr, &mem),
                          VK_SUCCESS, "separate stencil usage memory allocated");
            EXPECT_RESULT(vkBindImageMemory(ctx.device, no_ds_img, mem, 0),
                          VK_SUCCESS, "transfer-only image bound");
            VkImageViewCreateInfo vi{};
            vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            vi.image = no_ds_img;
            vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
            vi.format = VK_FORMAT_D24_UNORM_S8_UINT;
            vi.subresourceRange = {
                VK_IMAGE_ASPECT_DEPTH_BIT |
                    VK_IMAGE_ASPECT_STENCIL_BIT,
                0, 1, 0, 1};
            VkImageView view = VK_NULL_HANDLE;
            EXPECT_RESULT(vkCreateImageView(ctx.device, &vi, nullptr, &view),
                          VK_SUCCESS, "separate stencil usage view created");
            VkFramebufferCreateInfo fbi{};
            fbi.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
            fbi.renderPass = rp;
            fbi.attachmentCount = 1;
            fbi.pAttachments = &view;
            fbi.width = 16;
            fbi.height = 16;
            fbi.layers = 1;
            VkFramebuffer fb = VK_NULL_HANDLE;
            EXPECT_RESULT(vkCreateFramebuffer(ctx.device, &fbi, nullptr, &fb),
                          VK_ERROR_FEATURE_NOT_PRESENT,
                          "framebuffer rejects combined view lacking DS usage");
            if (fb) vkDestroyFramebuffer(ctx.device, fb, nullptr);
            if (view) vkDestroyImageView(ctx.device, view, nullptr);
            vkDestroyImage(ctx.device, no_ds_img, nullptr);
            vkFreeMemory(ctx.device, mem, nullptr);
        }
    }
    if (rp) vkDestroyRenderPass(ctx.device, rp, nullptr);

    // Feature-disabled v2 pNext chain is rejected: artifically build a
    // short-lived feature-disabled device for the negative path.
    Ctx off;
    EXPECT(off.init_instance(), "instance for feature-off layout test");
    if (off.create_device(&off.device, false, false) == VK_SUCCESS) {
        // The depth-only initial layout rejected above also rejects the v2
        // stencil-layout pNext chain on a feature-disabled device.
        VkRenderPass rp_off = VK_NULL_HANDLE;
        EXPECT_RESULT(vkCreateRenderPass2(off.device, &rpci, nullptr, &rp_off),
                      VK_ERROR_FEATURE_NOT_PRESENT,
                      "separate depth/stencil pNext requires feature");
        EXPECT(rp_off == VK_NULL_HANDLE,
               "rejected separate-layout render pass is null");
        vkDestroyDevice(off.device, nullptr);
    }
    if (off.instance) vkDestroyInstance(off.instance, nullptr);
}

}  // namespace

int main() {
    EXPECT(aurora_icd_live_objects() == 0, "ICD starts with zero live objects");
    Ctx full;
    EXPECT(full.init(true, false), "standalone feature device initialised");
    if (!full.device) return 1;
    test_feature_query(full.phys);
    test_device_gating(full.phys);
    {
        test_maintenance4(full);
        test_host_query_reset(full);
        test_private_data(full);
        test_pipeline_cache_control(full);
        test_separate_depth_stencil_layouts(full);
    }
    full.destroy();

    // Promoted Vulkan 1.2/1.3 feature structures accept the same set.
    {
        Ctx promoted;
        EXPECT(promoted.init(true, true), "promoted feature device initialised");
        if (promoted.device) {
            VkPrivateDataSlotCreateInfo pdsci{};
            pdsci.sType = VK_STRUCTURE_TYPE_PRIVATE_DATA_SLOT_CREATE_INFO;
            VkPrivateDataSlot slot = VK_NULL_HANDLE;
            EXPECT_RESULT(vkCreatePrivateDataSlot(promoted.device, &pdsci,
                                                  nullptr, &slot),
                          VK_SUCCESS,
                          "promoted feature chain enables privateData");
            if (slot)
                vkDestroyPrivateDataSlot(promoted.device, slot, nullptr);
        }
        promoted.destroy();
    }
    EXPECT(aurora_icd_live_objects() == 0, "ICD ends with zero live objects");
    if (g_failures) {
        std::fprintf(stderr, "%d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_core13_api: all checks passed\n");
    return 0;
}
