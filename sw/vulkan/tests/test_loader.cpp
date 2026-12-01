// Loader-level test: runs through the system Vulkan loader (libvulkan.so.1)
// with VK_ICD_FILENAMES pointing at the generated Aurora ICD manifest.
#include <vulkan/vulkan.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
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
    // This test only makes sense with the Aurora manifest selected; running it
    // against the host's system drivers would be meaningless.
    if (!std::getenv("VK_ICD_FILENAMES") && !std::getenv("VK_DRIVER_FILES")) {
        std::printf(
            "test_loader: SKIP (set VK_ICD_FILENAMES to the Aurora ICD "
            "manifest; ctest does this automatically)\n");
        return 77;
    }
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
    vkDestroyInstance(inst, nullptr);

    if (g_failures) {
        std::fprintf(stderr, "test_loader: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_loader: PASS through the system Vulkan loader\n");
    return 0;
}
