// ICD object-lifetime and failure-mode tests.  Links directly against
// libvulkan_aurora.so (not the loader) so the ICD's object accounting can be
// inspected via the aurora_icd_live_objects() test hook.
#include <vulkan/vulkan.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>

extern "C" int aurora_icd_live_objects(void);

namespace {

int g_failures = 0;

#define EXPECT(cond, msg)                                                   \
    do {                                                                    \
        if (!(cond)) {                                                      \
            std::fprintf(stderr, "FAIL: %s (%s:%d)\n", msg, __FILE__,        \
                         __LINE__);                                         \
            ++g_failures;                                                   \
        }                                                                   \
    } while (0)

#define VK_CHECK(expr)                                                      \
    do {                                                                    \
        VkResult _r = (expr);                                               \
        if (_r != VK_SUCCESS) {                                             \
            std::fprintf(stderr, "FAIL: %s -> %d (%s:%d)\n", #expr,         \
                         static_cast<int>(_r), __FILE__, __LINE__);         \
            ++g_failures;                                                   \
        }                                                                   \
    } while (0)

std::vector<uint8_t> read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)),
                                std::istreambuf_iterator<char>());
}

VkPhysicalDeviceMemoryBudgetPropertiesEXT query_budget(VkPhysicalDevice phys) {
    VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{};
    budget.sType =
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
    VkPhysicalDeviceProperties2 props2{};
    props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    props2.pNext = &budget;
    vkGetPhysicalDeviceProperties2(phys, &props2);
    return budget;
}

}  // namespace

int main() {
    EXPECT(aurora_icd_live_objects() == 0, "ICD starts with live objects");

    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    VkInstance inst = VK_NULL_HANDLE;
    VK_CHECK(vkCreateInstance(&ici, nullptr, &inst));
    EXPECT(inst != VK_NULL_HANDLE, "instance created");

    uint32_t count = 0;
    VK_CHECK(vkEnumeratePhysicalDevices(inst, &count, nullptr));
    EXPECT(count == 1, "exactly one physical device");
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VK_CHECK(vkEnumeratePhysicalDevices(inst, &count, &phys));
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(phys, &props);
    EXPECT(std::strstr(props.deviceName, "Aurora") != nullptr,
           "device name mentions Aurora");
    EXPECT(VK_VERSION_MAJOR(props.apiVersion) == 1 &&
               VK_VERSION_MINOR(props.apiVersion) >= 3,
           "device reports Vulkan 1.3");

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
    VkDevice dev = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDevice(phys, &dci, nullptr, &dev));
    EXPECT(dev != VK_NULL_HANDLE, "device created");

    // Initial VK_EXT_memory_budget state on the single 256 MiB UMA heap.
    const VkDeviceSize kExpectedHeapSize = 256ull * 1024 * 1024;
    VkPhysicalDeviceMemoryProperties mem_props{};
    vkGetPhysicalDeviceMemoryProperties(phys, &mem_props);
    EXPECT(mem_props.memoryHeapCount == 1 &&
               mem_props.memoryHeaps[0].size == kExpectedHeapSize &&
               mem_props.memoryTypeCount == 2 &&
               mem_props.memoryTypes[0].heapIndex == 0 &&
               mem_props.memoryTypes[1].heapIndex == 0,
           "single 256 MiB UMA heap and two memory types unchanged");
    {
        const VkPhysicalDeviceMemoryBudgetPropertiesEXT b = query_budget(phys);
        EXPECT(b.heapBudget[0] == kExpectedHeapSize && b.heapUsage[0] == 0,
               "initial memory budget advertises full heap and zero usage");
        bool unused_zero = true;
        for (uint32_t i = 1; i < VK_MAX_MEMORY_HEAPS; ++i)
            if (b.heapBudget[i] != 0 || b.heapUsage[i] != 0) unused_zero = false;
        EXPECT(unused_zero, "unsupported heap indices report zero");
    }

    // Optimal tiling is accepted as an alias of the linear device layout.
    {
        VkImageCreateInfo ii{};
        ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ii.imageType = VK_IMAGE_TYPE_2D;
        ii.format = VK_FORMAT_R8G8B8A8_UNORM;
        ii.extent = {8, 8, 1};
        ii.mipLevels = 1;
        ii.arrayLayers = 1;
        ii.samples = VK_SAMPLE_COUNT_1_BIT;
        ii.tiling = VK_IMAGE_TILING_OPTIMAL;
        ii.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
        VkImage img = VK_NULL_HANDLE;
        EXPECT(vkCreateImage(dev, &ii, nullptr, &img) == VK_SUCCESS,
               "vkCreateImage accepts optimal tiling");
        if (img) vkDestroyImage(dev, img, nullptr);
    }

    // Requesting an unimplemented optional feature is rejected explicitly
    // (robustBufferAccess is implemented and accepted; geometryShader is not).
    {
        VkPhysicalDeviceFeatures f{};
        f.geometryShader = VK_TRUE;
        VkDeviceCreateInfo d2 = dci;
        d2.pEnabledFeatures = &f;
        VkDevice dev2 = VK_NULL_HANDLE;
        const VkResult r = vkCreateDevice(phys, &d2, nullptr, &dev2);
        EXPECT(r == VK_ERROR_FEATURE_NOT_PRESENT,
               "unsupported feature returns VK_ERROR_FEATURE_NOT_PRESENT");
        EXPECT(dev2 == VK_NULL_HANDLE, "failed device creation returns null");
    }

    // Buffer + memory + map/unmap.
    VkBufferCreateInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bi.size = 256;
    bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    VkBuffer buf = VK_NULL_HANDLE;
    VK_CHECK(vkCreateBuffer(dev, &bi, nullptr, &buf));
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(dev, buf, &req);
    EXPECT(req.size >= 256 && req.memoryTypeBits == 1, "buffer requirements");
    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = 0;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateMemory(dev, &mai, nullptr, &mem));
    {
        const VkPhysicalDeviceMemoryBudgetPropertiesEXT b = query_budget(phys);
        EXPECT(b.heapUsage[0] == req.size &&
                   b.heapUsage[0] <= b.heapBudget[0],
               "vkAllocateMemory increases reported heap usage exactly");
    }
    VK_CHECK(vkBindBufferMemory(dev, buf, mem, 0));
    void* mapped = nullptr;
    VK_CHECK(vkMapMemory(dev, mem, 0, VK_WHOLE_SIZE, 0, &mapped));
    EXPECT(mapped != nullptr, "map returns a host pointer");
    std::memset(mapped, 0x5A, 256);
    vkUnmapMemory(dev, mem);
    void* mapped2 = nullptr;
    VK_CHECK(vkMapMemory(dev, mem, 0, 256, 0, &mapped2));
    EXPECT(mapped2 && static_cast<uint8_t*>(mapped2)[0] == 0x5A &&
               static_cast<uint8_t*>(mapped2)[255] == 0x5A,
           "mapped writes persist");
    vkUnmapMemory(dev, mem);

    // Fences.
    VkFenceCreateInfo fi{};
    fi.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    VkFence fence = VK_NULL_HANDLE;
    VK_CHECK(vkCreateFence(dev, &fi, nullptr, &fence));
    EXPECT(vkGetFenceStatus(dev, fence) == VK_NOT_READY, "new fence unsignaled");
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(dev, 0, 0, &queue);
    EXPECT(queue != VK_NULL_HANDLE, "queue retrieved");
    VK_CHECK(vkQueueSubmit(queue, 1, &si, fence));
    EXPECT(vkGetFenceStatus(dev, fence) == VK_SUCCESS,
           "fence signaled after submit");
    VK_CHECK(vkResetFences(dev, 1, &fence));
    EXPECT(vkGetFenceStatus(dev, fence) == VK_NOT_READY, "fence reset");
    EXPECT(vkWaitForFences(dev, 1, &fence, VK_TRUE, 0) == VK_TIMEOUT,
           "wait on unsignaled fence times out");

    // Descriptor layout with an unsupported type fails.  Texel buffers are
    // supported by the bounded texel-buffer increment, so use an unknown type.
    {
        VkDescriptorSetLayoutBinding lb{};
        lb.binding = 0;
        lb.descriptorType = static_cast<VkDescriptorType>(0x7fffffff);
        lb.descriptorCount = 1;
        lb.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        VkDescriptorSetLayoutCreateInfo li{};
        li.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        li.bindingCount = 1;
        li.pBindings = &lb;
        VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
        EXPECT(vkCreateDescriptorSetLayout(dev, &li, nullptr, &dsl) ==
                   VK_ERROR_FEATURE_NOT_PRESENT,
               "unsupported descriptor type rejected");
    }

    // STORAGE_IMAGE descriptor layouts are accepted by the G5 increment.
    {
        VkDescriptorSetLayoutBinding lb{};
        lb.binding = 0;
        lb.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        lb.descriptorCount = 1;
        lb.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        VkDescriptorSetLayoutCreateInfo li{};
        li.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        li.bindingCount = 1;
        li.pBindings = &lb;
        VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
        EXPECT(vkCreateDescriptorSetLayout(dev, &li, nullptr, &dsl) ==
                   VK_SUCCESS,
               "storage image descriptor layout accepted");
        if (dsl != VK_NULL_HANDLE)
            vkDestroyDescriptorSetLayout(dev, dsl, nullptr);
    }

    // Full compute pipeline creation from the demo shader.
    {
        const std::vector<uint8_t> spv =
            read_file(std::string(AURORA_SPV_DIR) + "/vecadd.spv");
        EXPECT(!spv.empty(), "read vecadd.spv");
        VkShaderModuleCreateInfo smi{};
        smi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        smi.codeSize = spv.size();
        smi.pCode = reinterpret_cast<const uint32_t*>(spv.data());
        VkShaderModule mod = VK_NULL_HANDLE;
        VK_CHECK(vkCreateShaderModule(dev, &smi, nullptr, &mod));

        VkDescriptorSetLayoutBinding lbs[3]{};
        for (uint32_t i = 0; i < 3; ++i) {
            lbs[i].binding = i;
            lbs[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            lbs[i].descriptorCount = 1;
            lbs[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo dli{};
        dli.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dli.bindingCount = 3;
        dli.pBindings = lbs;
        VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
        VK_CHECK(vkCreateDescriptorSetLayout(dev, &dli, nullptr, &dsl));
        VkPushConstantRange pc{};
        pc.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        pc.offset = 0;
        pc.size = 8;
        VkPipelineLayoutCreateInfo pli{};
        pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        pli.setLayoutCount = 1;
        pli.pSetLayouts = &dsl;
        pli.pushConstantRangeCount = 1;
        pli.pPushConstantRanges = &pc;
        VkPipelineLayout pl = VK_NULL_HANDLE;
        VK_CHECK(vkCreatePipelineLayout(dev, &pli, nullptr, &pl));

        VkComputePipelineCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        ci.stage.module = mod;
        ci.stage.pName = "main";
        ci.layout = pl;
        VkPipeline pipeline = VK_NULL_HANDLE;
        VK_CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &ci, nullptr,
                                          &pipeline));
        EXPECT(pipeline != VK_NULL_HANDLE, "compute pipeline created");

        // Graphics pipelines are not supported.
        {
            VkGraphicsPipelineCreateInfo gci{};
            gci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
            gci.layout = pl;
            VkPipeline gp = VK_NULL_HANDLE;
            EXPECT(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gci,
                                             nullptr, &gp) ==
                       VK_ERROR_FEATURE_NOT_PRESENT,
                   "graphics pipeline rejected");
        }

        vkDestroyPipeline(dev, pipeline, nullptr);
        vkDestroyPipelineLayout(dev, pl, nullptr);
        vkDestroyDescriptorSetLayout(dev, dsl, nullptr);
        vkDestroyShaderModule(dev, mod, nullptr);
    }

    vkDestroyFence(dev, fence, nullptr);
    vkDestroyBuffer(dev, buf, nullptr);
    vkFreeMemory(dev, mem, nullptr);
    {
        const VkPhysicalDeviceMemoryBudgetPropertiesEXT b = query_budget(phys);
        EXPECT(b.heapUsage[0] == 0,
               "vkFreeMemory returns reported heap usage to zero");
    }
    vkDestroyDevice(dev, nullptr);
    vkDestroyInstance(inst, nullptr);

    EXPECT(aurora_icd_live_objects() == 0,
           "all ICD objects released (no leaks)");
    if (g_failures) {
        std::fprintf(stderr, "test_icd_lifetime: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_icd_lifetime: PASS (live objects after teardown: %d)\n",
                aurora_icd_live_objects());
    return 0;
}
