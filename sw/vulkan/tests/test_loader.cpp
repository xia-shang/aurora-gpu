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
    vkDestroyInstance(inst, nullptr);

    if (g_failures) {
        std::fprintf(stderr, "test_loader: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_loader: PASS through the system Vulkan loader\n");
    return 0;
}
