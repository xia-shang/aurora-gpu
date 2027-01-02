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
    vkDestroyInstance(inst, nullptr);

    if (g_failures) {
        std::fprintf(stderr, "test_loader: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_loader: PASS through the system Vulkan loader\n");
    return 0;
}
