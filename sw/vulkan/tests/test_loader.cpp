// Loader-level test: runs through the system Vulkan loader (libvulkan.so.1)
// with VK_ICD_FILENAMES pointing at the generated Aurora ICD manifest.
#include <vulkan/vulkan.h>

#include <cstdint>
#include <cstdio>
#include <cstring>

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
}  // namespace

int main() {
    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "aurora-loader-test";
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    VkInstance inst = VK_NULL_HANDLE;
    VkResult r = vkCreateInstance(&ici, nullptr, &inst);
    EXPECT(r == VK_SUCCESS, "loader vkCreateInstance");
    if (r != VK_SUCCESS) return 1;

    uint32_t count = 0;
    r = vkEnumeratePhysicalDevices(inst, &count, nullptr);
    EXPECT(r == VK_SUCCESS && count == 1,
           "loader enumerates exactly one Aurora device");
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    if (count) {
        r = vkEnumeratePhysicalDevices(inst, &count, &phys);
        EXPECT(r == VK_SUCCESS && phys != VK_NULL_HANDLE,
               "loader returns the physical device handle");
    }
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(phys, &props);
    EXPECT(std::strstr(props.deviceName, "Aurora") != nullptr,
           "physical device is the Aurora ICD");
    EXPECT(props.apiVersion >= VK_API_VERSION_1_3,
           "physical device advertises Vulkan 1.3");

    uint32_t qn = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &qn, nullptr);
    EXPECT(qn == 1, "one queue family");
    VkQueueFamilyProperties qf{};
    if (qn) vkGetPhysicalDeviceQueueFamilyProperties(phys, &qn, &qf);
    EXPECT((qf.queueFlags & VK_QUEUE_COMPUTE_BIT) != 0,
           "queue family supports compute");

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
    r = vkCreateDevice(phys, &dci, nullptr, &dev);
    EXPECT(r == VK_SUCCESS && dev != VK_NULL_HANDLE,
           "loader creates a compute device");
    if (r == VK_SUCCESS) {
        VkQueue queue = VK_NULL_HANDLE;
        vkGetDeviceQueue(dev, 0, 0, &queue);
        EXPECT(queue != VK_NULL_HANDLE, "loader returns the queue");
        EXPECT(vkDeviceWaitIdle(dev) == VK_SUCCESS, "vkDeviceWaitIdle");
        vkDestroyDevice(dev, nullptr);
    }
    // Loader-level resolution of the VK_EXT_shader_module_identifier device
    // commands through the ICD dispatch table.
    {
        const char* exts[] = {"VK_EXT_shader_module_identifier"};
        VkDeviceCreateInfo ext_dci = dci;
        ext_dci.enabledExtensionCount = 1;
        ext_dci.ppEnabledExtensionNames = exts;
        VkDevice ext_dev = VK_NULL_HANDLE;
        r = vkCreateDevice(phys, &ext_dci, nullptr, &ext_dev);
        EXPECT(r == VK_SUCCESS && ext_dev != VK_NULL_HANDLE,
               "loader creates device with VK_EXT_shader_module_identifier");
        if (ext_dev) {
            EXPECT(vkGetDeviceProcAddr(
                       ext_dev, "vkGetShaderModuleIdentifierEXT") != nullptr &&
                       vkGetDeviceProcAddr(
                           ext_dev,
                           "vkGetShaderModuleCreateInfoIdentifierEXT") !=
                           nullptr,
                   "loader resolves shader module identifier commands");
            vkDestroyDevice(ext_dev, nullptr);
        }
    }
    // Loader-level resolution of the VK_EXT_pipeline_properties device
    // command through the ICD dispatch table.
    {
        const char* exts[] = {"VK_EXT_pipeline_properties"};
        VkDeviceCreateInfo pp_dci = dci;
        pp_dci.enabledExtensionCount = 1;
        pp_dci.ppEnabledExtensionNames = exts;
        VkDevice pp_dev = VK_NULL_HANDLE;
        r = vkCreateDevice(phys, &pp_dci, nullptr, &pp_dev);
        EXPECT(r == VK_SUCCESS && pp_dev != VK_NULL_HANDLE,
               "loader creates device with VK_EXT_pipeline_properties");
        if (pp_dev) {
            EXPECT(vkGetDeviceProcAddr(pp_dev, "vkGetPipelinePropertiesEXT") !=
                       nullptr,
                   "loader resolves pipeline properties command");
            vkDestroyDevice(pp_dev, nullptr);
        }
        VkDevice plain = VK_NULL_HANDLE;
        VkDeviceCreateInfo plain_dci = dci;
        r = vkCreateDevice(phys, &plain_dci, nullptr, &plain);
        if (r == VK_SUCCESS && plain) {
            EXPECT(vkGetDeviceProcAddr(plain, "vkGetPipelinePropertiesEXT") ==
                       nullptr,
                   "loader does not resolve pipeline properties command "
                   "without the extension");
            vkDestroyDevice(plain, nullptr);
        }
    }
    // Loader-level resolution of the VK_KHR_pipeline_executable_properties
    // device commands through the ICD dispatch table.
    {
        const char* exts[] = {"VK_KHR_pipeline_executable_properties"};
        VkDeviceCreateInfo pe_dci = dci;
        pe_dci.enabledExtensionCount = 1;
        pe_dci.ppEnabledExtensionNames = exts;
        VkDevice pe_dev = VK_NULL_HANDLE;
        r = vkCreateDevice(phys, &pe_dci, nullptr, &pe_dev);
        EXPECT(r == VK_SUCCESS && pe_dev != VK_NULL_HANDLE,
               "loader creates device with "
               "VK_KHR_pipeline_executable_properties");
        if (pe_dev) {
            EXPECT(
                vkGetDeviceProcAddr(
                    pe_dev, "vkGetPipelineExecutablePropertiesKHR") !=
                        nullptr &&
                    vkGetDeviceProcAddr(
                        pe_dev, "vkGetPipelineExecutableStatisticsKHR") !=
                        nullptr &&
                    vkGetDeviceProcAddr(
                        pe_dev,
                        "vkGetPipelineExecutableInternalRepresentationsKHR") !=
                        nullptr,
                "loader resolves pipeline executable commands");
            vkDestroyDevice(pe_dev, nullptr);
        }
        VkDevice pe_plain = VK_NULL_HANDLE;
        VkDeviceCreateInfo pe_plain_dci = dci;
        r = vkCreateDevice(phys, &pe_plain_dci, nullptr, &pe_plain);
        if (r == VK_SUCCESS && pe_plain) {
            EXPECT(
                vkGetDeviceProcAddr(
                    pe_plain, "vkGetPipelineExecutablePropertiesKHR") ==
                        nullptr &&
                    vkGetDeviceProcAddr(
                        pe_plain, "vkGetPipelineExecutableStatisticsKHR") ==
                        nullptr &&
                    vkGetDeviceProcAddr(
                        pe_plain,
                        "vkGetPipelineExecutableInternalRepresentationsKHR") ==
                        nullptr,
                "loader does not resolve pipeline executable commands "
                "without the extension");
            vkDestroyDevice(pe_plain, nullptr);
        }
    }
    // Loader-level resolution of the VK_KHR_line_rasterization (and
    // VK_EXT_line_rasterization alias) stipple command through the ICD
    // dispatch table; the command must not resolve without an extension.
    {
        const char* line_ext[] = {"VK_KHR_line_rasterization",
                                  "VK_EXT_line_rasterization"};
        VkDeviceCreateInfo line_dci = dci;
        line_dci.enabledExtensionCount = 2;
        line_dci.ppEnabledExtensionNames = line_ext;
        VkDevice line_dev = VK_NULL_HANDLE;
        r = vkCreateDevice(phys, &line_dci, nullptr, &line_dev);
        EXPECT(r == VK_SUCCESS && line_dev != VK_NULL_HANDLE,
               "loader creates device with line rasterization extensions");
        if (line_dev) {
            EXPECT(vkGetDeviceProcAddr(line_dev, "vkCmdSetLineStippleKHR") !=
                           nullptr &&
                       vkGetDeviceProcAddr(line_dev,
                                           "vkCmdSetLineStippleEXT") !=
                           nullptr,
                   "loader resolves KHR/EXT line stipple commands");
            vkDestroyDevice(line_dev, nullptr);
        }
        VkDevice plain_dev = VK_NULL_HANDLE;
        VkDeviceCreateInfo plain_dci = dci;
        r = vkCreateDevice(phys, &plain_dci, nullptr, &plain_dev);
        if (r == VK_SUCCESS && plain_dev) {
            EXPECT(vkGetDeviceProcAddr(plain_dev, "vkCmdSetLineStippleKHR") ==
                           nullptr &&
                       vkGetDeviceProcAddr(plain_dev,
                                           "vkCmdSetLineStippleEXT") ==
                           nullptr,
                   "loader does not resolve line stipple commands without the "
                   "extension");
            vkDestroyDevice(plain_dev, nullptr);
        }
    }
    // Loader-level VK_KHR_global_priority metadata and queue create pNext
    // passthrough.
    {
        uint32_t en = 0;
        r = vkEnumerateDeviceExtensionProperties(phys, nullptr, &en, nullptr);
        EXPECT(r == VK_SUCCESS && en > 0,
               "loader enumerates device extensions for global priority");
        VkExtensionProperties eprops[256]{};
        if (en > 256) en = 256;
        r = vkEnumerateDeviceExtensionProperties(phys, nullptr, &en, eprops);
        bool found_khr = false, found_query = false, found_legacy = false;
        if (r == VK_SUCCESS) {
            for (uint32_t i = 0; i < en; ++i) {
                if (std::strcmp(eprops[i].extensionName,
                                "VK_KHR_global_priority") == 0 &&
                    eprops[i].specVersion == 1)
                    found_khr = true;
                if (std::strcmp(eprops[i].extensionName,
                                "VK_EXT_global_priority_query") == 0 &&
                    eprops[i].specVersion == 1)
                    found_query = true;
                if (std::strcmp(eprops[i].extensionName,
                                "VK_EXT_global_priority") == 0 &&
                    eprops[i].specVersion == 2)
                    found_legacy = true;
            }
        }
        EXPECT(found_khr && found_query && found_legacy,
               "loader exposes global priority extensions at spec versions");
        const char* gp_ext[] = {"VK_KHR_global_priority"};
        VkDeviceQueueGlobalPriorityCreateInfoKHR qgp{};
        qgp.sType =
            VK_STRUCTURE_TYPE_DEVICE_QUEUE_GLOBAL_PRIORITY_CREATE_INFO_KHR;
        qgp.globalPriority = VK_QUEUE_GLOBAL_PRIORITY_MEDIUM_KHR;
        VkDeviceQueueCreateInfo gp_qci = qci;
        gp_qci.pNext = &qgp;
        VkDeviceCreateInfo gp_dci = dci;
        gp_dci.pQueueCreateInfos = &gp_qci;
        gp_dci.enabledExtensionCount = 1;
        gp_dci.ppEnabledExtensionNames = gp_ext;
        VkDevice gp_dev = VK_NULL_HANDLE;
        r = vkCreateDevice(phys, &gp_dci, nullptr, &gp_dev);
        EXPECT(r == VK_SUCCESS && gp_dev != VK_NULL_HANDLE,
               "loader creates device with global priority queue pNext");
        if (gp_dev) {
            VkDeviceQueueInfo2 qi{};
            qi.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_INFO_2;
            qi.queueFamilyIndex = 0;
            qi.queueIndex = 0;
            VkQueue q = VK_NULL_HANDLE;
            vkGetDeviceQueue2(gp_dev, &qi, &q);
            EXPECT(q != VK_NULL_HANDLE,
                   "loader retrieves global priority queue via "
                   "vkGetDeviceQueue2");
            vkDestroyDevice(gp_dev, nullptr);
        }
    }
    // Loader-level VK_KHR_maintenance6 extension metadata and command
    // resolution through the ICD dispatch table, including the optional
    // push-descriptor dependency gating.
    {
        uint32_t en = 0;
        r = vkEnumerateDeviceExtensionProperties(phys, nullptr, &en, nullptr);
        EXPECT(r == VK_SUCCESS && en > 0,
               "loader enumerates device extensions for maintenance6");
        VkExtensionProperties eprops[256]{};
        if (en > 256) en = 256;
        r = vkEnumerateDeviceExtensionProperties(phys, nullptr, &en, eprops);
        bool found = false;
        bool spec1 = false;
        if (r == VK_SUCCESS) {
            for (uint32_t i = 0; i < en; ++i) {
                if (std::strcmp(eprops[i].extensionName,
                                "VK_KHR_maintenance6") == 0) {
                    found = true;
                    spec1 = eprops[i].specVersion == 1;
                }
            }
        }
        EXPECT(found && spec1,
               "loader exposes VK_KHR_maintenance6 at spec version 1");
        VkPhysicalDeviceMaintenance6FeaturesKHR m6{};
        m6.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_6_FEATURES_KHR;
        m6.maintenance6 = VK_TRUE;
        const char* m6_ext[] = {"VK_KHR_maintenance6"};
        VkDeviceCreateInfo m6_dci = dci;
        m6_dci.pNext = &m6;
        m6_dci.enabledExtensionCount = 1;
        m6_dci.ppEnabledExtensionNames = m6_ext;
        VkDevice m6_dev = VK_NULL_HANDLE;
        r = vkCreateDevice(phys, &m6_dci, nullptr, &m6_dev);
        EXPECT(r == VK_SUCCESS && m6_dev != VK_NULL_HANDLE,
               "loader creates device with VK_KHR_maintenance6 feature");
        if (m6_dev) {
            EXPECT(vkGetDeviceProcAddr(m6_dev,
                                       "vkCmdBindDescriptorSets2KHR") !=
                           nullptr &&
                       vkGetDeviceProcAddr(m6_dev,
                                           "vkCmdPushConstants2KHR") !=
                           nullptr,
                   "loader resolves maintenance6 core *2 commands");
            EXPECT(vkGetDeviceProcAddr(m6_dev,
                                       "vkCmdPushDescriptorSet2KHR") ==
                           nullptr &&
                       vkGetDeviceProcAddr(
                           m6_dev,
                           "vkCmdPushDescriptorSetWithTemplate2KHR") ==
                           nullptr,
                   "loader does not resolve optional push-descriptor *2 "
                   "commands without VK_KHR_push_descriptor");
            EXPECT(vkGetDeviceProcAddr(
                       m6_dev, "vkCmdSetDescriptorBufferOffsets2EXT") ==
                           nullptr &&
                       vkGetDeviceProcAddr(
                           m6_dev,
                           "vkCmdBindDescriptorBufferEmbeddedSamplers2EXT") ==
                           nullptr,
                   "loader does not resolve unadvertised descriptor-buffer *2 "
                   "commands");
            vkDestroyDevice(m6_dev, nullptr);
        }
        const char* both_ext[] = {"VK_KHR_maintenance6",
                                  "VK_KHR_push_descriptor"};
        VkDeviceCreateInfo both_dci = dci;
        both_dci.enabledExtensionCount = 2;
        both_dci.ppEnabledExtensionNames = both_ext;
        VkDevice both_dev = VK_NULL_HANDLE;
        r = vkCreateDevice(phys, &both_dci, nullptr, &both_dev);
        EXPECT(r == VK_SUCCESS && both_dev != VK_NULL_HANDLE,
               "loader creates device with maintenance6 + push descriptor");
        if (both_dev) {
            EXPECT(vkGetDeviceProcAddr(both_dev,
                                       "vkCmdBindDescriptorSets2KHR") !=
                           nullptr &&
                       vkGetDeviceProcAddr(both_dev,
                                           "vkCmdPushConstants2KHR") !=
                           nullptr &&
                       vkGetDeviceProcAddr(
                           both_dev, "vkCmdPushDescriptorSet2KHR") !=
                           nullptr &&
                       vkGetDeviceProcAddr(
                           both_dev,
                           "vkCmdPushDescriptorSetWithTemplate2KHR") !=
                           nullptr,
                   "loader resolves maintenance6 commands with both "
                   "extensions enabled");
            vkDestroyDevice(both_dev, nullptr);
        }
        VkDevice plain_dev = VK_NULL_HANDLE;
        VkDeviceCreateInfo plain_dci = dci;
        r = vkCreateDevice(phys, &plain_dci, nullptr, &plain_dev);
        if (r == VK_SUCCESS && plain_dev) {
            EXPECT(vkGetDeviceProcAddr(plain_dev,
                                       "vkCmdBindDescriptorSets2KHR") ==
                           nullptr &&
                       vkGetDeviceProcAddr(plain_dev,
                                           "vkCmdPushConstants2KHR") ==
                           nullptr,
                   "loader does not resolve maintenance6 commands without the "
                   "extension");
            vkDestroyDevice(plain_dev, nullptr);
        }
    }
    // Loader-level VK_EXT_image_compression_control metadata and layout2
    // command resolution through the ICD dispatch table.
    {
        uint32_t en = 0;
        r = vkEnumerateDeviceExtensionProperties(phys, nullptr, &en, nullptr);
        EXPECT(r == VK_SUCCESS && en > 0,
               "loader enumerates device extensions for image compression "
               "control");
        VkExtensionProperties eprops[256]{};
        if (en > 256) en = 256;
        r = vkEnumerateDeviceExtensionProperties(phys, nullptr, &en, eprops);
        bool found = false, spec1 = false;
        if (r == VK_SUCCESS) {
            for (uint32_t i = 0; i < en; ++i) {
                if (std::strcmp(eprops[i].extensionName,
                                "VK_EXT_image_compression_control") == 0) {
                    found = true;
                    spec1 = eprops[i].specVersion == 1;
                }
            }
        }
        EXPECT(found && spec1,
               "loader exposes VK_EXT_image_compression_control at spec "
               "version 1");
        VkPhysicalDeviceImageCompressionControlFeaturesEXT icc{};
        icc.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_COMPRESSION_CONTROL_FEATURES_EXT;
        icc.imageCompressionControl = VK_TRUE;
        const char* icc_ext[] = {"VK_EXT_image_compression_control"};
        VkDeviceCreateInfo icc_dci = dci;
        icc_dci.pNext = &icc;
        icc_dci.enabledExtensionCount = 1;
        icc_dci.ppEnabledExtensionNames = icc_ext;
        VkDevice icc_dev = VK_NULL_HANDLE;
        r = vkCreateDevice(phys, &icc_dci, nullptr, &icc_dev);
        EXPECT(r == VK_SUCCESS && icc_dev != VK_NULL_HANDLE,
               "loader creates device with VK_EXT_image_compression_control "
               "feature");
        if (icc_dev) {
            EXPECT(vkGetDeviceProcAddr(
                       icc_dev, "vkGetImageSubresourceLayout2EXT") != nullptr,
                   "loader resolves vkGetImageSubresourceLayout2EXT");
            EXPECT(vkGetDeviceProcAddr(
                       icc_dev, "vkGetImageSubresourceLayout2KHR") == nullptr,
                   "loader does not resolve maintenance5 layout2 alias "
                   "without VK_KHR_maintenance5");
            vkDestroyDevice(icc_dev, nullptr);
        }
        VkDevice plain_dev = VK_NULL_HANDLE;
        VkDeviceCreateInfo plain_dci = dci;
        r = vkCreateDevice(phys, &plain_dci, nullptr, &plain_dev);
        if (r == VK_SUCCESS && plain_dev) {
            EXPECT(vkGetDeviceProcAddr(
                       plain_dev, "vkGetImageSubresourceLayout2EXT") == nullptr,
                   "loader does not resolve layout2 EXT without the "
                   "extension");
            vkDestroyDevice(plain_dev, nullptr);
        }
    }
    // Loader-level resolution and dispatch of VK_KHR_map_memory2 commands.
    {
        const char* mm2_ext[] = {"VK_KHR_map_memory2"};
        VkDeviceCreateInfo mm2_dci = dci;
        mm2_dci.enabledExtensionCount = 1;
        mm2_dci.ppEnabledExtensionNames = mm2_ext;
        VkDevice mm2_dev = VK_NULL_HANDLE;
        r = vkCreateDevice(phys, &mm2_dci, nullptr, &mm2_dev);
        EXPECT(r == VK_SUCCESS && mm2_dev != VK_NULL_HANDLE,
               "loader creates device with VK_KHR_map_memory2");
        if (mm2_dev) {
            auto map2 = reinterpret_cast<PFN_vkMapMemory2KHR>(
                vkGetDeviceProcAddr(mm2_dev, "vkMapMemory2KHR"));
            auto unmap2 = reinterpret_cast<PFN_vkUnmapMemory2KHR>(
                vkGetDeviceProcAddr(mm2_dev, "vkUnmapMemory2KHR"));
            EXPECT(map2 != nullptr && unmap2 != nullptr,
                   "loader resolves map_memory2 commands");
            VkMemoryAllocateInfo mai{};
            mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
            mai.allocationSize = 4096;
            mai.memoryTypeIndex = 0;
            VkDeviceMemory mem = VK_NULL_HANDLE;
            EXPECT(vkAllocateMemory(mm2_dev, &mai, nullptr, &mem) ==
                       VK_SUCCESS &&
                       mem != VK_NULL_HANDLE,
                   "loader allocates memory for map_memory2");
            if (mem && map2 && unmap2) {
                VkMemoryMapInfoKHR mi{};
                mi.sType = VK_STRUCTURE_TYPE_MEMORY_MAP_INFO_KHR;
                mi.memory = mem;
                mi.offset = 0;
                mi.size = VK_WHOLE_SIZE;
                void* p = nullptr;
                EXPECT(map2(mm2_dev, &mi, &p) == VK_SUCCESS &&
                           p != nullptr,
                       "loader dispatches vkMapMemory2KHR");
                if (p) {
                    std::memset(p, 0x6b, 4096);
                    VkMemoryUnmapInfoKHR ui{};
                    ui.sType = VK_STRUCTURE_TYPE_MEMORY_UNMAP_INFO_KHR;
                    ui.memory = mem;
                    EXPECT(unmap2(mm2_dev, &ui) == VK_SUCCESS,
                           "loader dispatches vkUnmapMemory2KHR");
                    ui.memory = VK_NULL_HANDLE;
                    EXPECT(unmap2(mm2_dev, &ui) != VK_SUCCESS,
                           "loader propagates unmap2 validation failure");
                }
            }
            if (mem) vkFreeMemory(mm2_dev, mem, nullptr);
            vkDestroyDevice(mm2_dev, nullptr);
        }
        VkDevice mm2_plain = VK_NULL_HANDLE;
        VkDeviceCreateInfo plain_dci = dci;
        r = vkCreateDevice(phys, &plain_dci, nullptr, &mm2_plain);
        if (r == VK_SUCCESS && mm2_plain) {
            EXPECT(vkGetDeviceProcAddr(mm2_plain, "vkMapMemory2KHR") ==
                           nullptr &&
                       vkGetDeviceProcAddr(mm2_plain, "vkUnmapMemory2KHR") ==
                           nullptr,
                   "loader hides map_memory2 commands without extension");
            vkDestroyDevice(mm2_plain, nullptr);
        }
    }
    vkDestroyInstance(inst, nullptr);

    if (g_failures) {
        std::fprintf(stderr, "test_loader: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_loader: PASS through the system Vulkan loader\n");
    return 0;
}
