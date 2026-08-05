#include "core/vk_context.hpp"

#include "core/log.hpp"
#include "core/vk_helpers.hpp"

#include <GLFW/glfw3.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <set>
#include <string>
#include <vector>

namespace vkengine
{

namespace
{

    const char* kValidationLayer = "VK_LAYER_KHRONOS_validation";

    VKAPI_ATTR VkBool32 VKAPI_CALL debugCallback(VkDebugUtilsMessageSeverityFlagBitsEXT severity,
                                                 VkDebugUtilsMessageTypeFlagsEXT,
                                                 const VkDebugUtilsMessengerCallbackDataEXT* data, void*)
    {
        spdlog::level::level_enum level = spdlog::level::debug;
        if (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT)
            level = spdlog::level::err;
        else if (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT)
            level = spdlog::level::warn;
        spdlog::log(level, "[vulkan] {}", data->pMessage ? data->pMessage : "");
        return VK_FALSE;
    }

    bool hasLayer(const char* name)
    {
        uint32_t count = 0;
        vkEnumerateInstanceLayerProperties(&count, nullptr);
        std::vector<VkLayerProperties> layers(count);
        vkEnumerateInstanceLayerProperties(&count, layers.data());
        for (const auto& l : layers)
        {
            if (std::strcmp(l.layerName, name) == 0)
                return true;
        }
        return false;
    }

} // namespace

void Context::create(const char* appName, bool enableValidation)
{
    m_enableValidation = enableValidation && hasLayer(kValidationLayer);
    if (enableValidation && !m_enableValidation)
    {
        spdlog::warn("VK_LAYER_KHRONOS_validation not available; running without validation");
    }
    createInstance(appName);
    setupDebugMessenger();
}

void Context::createInstance(const char* appName)
{
    uint32_t glfwCount = 0;
    const char** glfwExts = glfwGetRequiredInstanceExtensions(&glfwCount);
    if (!glfwExts)
    {
        spdlog::critical("GLFW could not determine required Vulkan instance extensions");
        std::abort();
    }
    std::vector<const char*> extensions(glfwExts, glfwExts + glfwCount);
    if (m_enableValidation)
        extensions.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);

    VkApplicationInfo appInfo{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    appInfo.pApplicationName = appName;
    appInfo.applicationVersion = VK_MAKE_VERSION(0, 1, 0);
    appInfo.apiVersion = VK_API_VERSION_1_3;

    VkInstanceCreateInfo createInfo{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    createInfo.pApplicationInfo = &appInfo;
    createInfo.enabledExtensionCount = static_cast<uint32_t>(extensions.size());
    createInfo.ppEnabledExtensionNames = extensions.data();
    if (m_enableValidation)
    {
        createInfo.enabledLayerCount = 1;
        createInfo.ppEnabledLayerNames = &kValidationLayer;
    }

    VkResult result = vkCreateInstance(&createInfo, nullptr, &m_instance);
    if (result != VK_SUCCESS)
    {
        spdlog::critical("vkCreateInstance failed: {}", static_cast<int>(result));
        std::abort();
    }
    spdlog::info("Vulkan instance created");
}

void Context::setupDebugMessenger()
{
    if (!m_enableValidation)
        return;
    auto createFn = reinterpret_cast<PFN_vkCreateDebugUtilsMessengerEXT>(
        vkGetInstanceProcAddr(m_instance, "vkCreateDebugUtilsMessengerEXT"));
    if (!createFn)
        return;

    VkDebugUtilsMessengerCreateInfoEXT createInfo{VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT};
    createInfo.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_VERBOSE_BIT_EXT |
        VK_DEBUG_UTILS_MESSAGE_SEVERITY_INFO_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT |
        VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
    createInfo.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
        VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
    createInfo.pfnUserCallback = debugCallback;
    if (createFn(m_instance, &createInfo, nullptr, &m_debugMessenger) != VK_SUCCESS)
    {
        spdlog::warn("Failed to create debug messenger");
    }
}

void Context::setSurface(VkSurfaceKHR surface) { m_surface = surface; }

void Context::initDevice()
{
    pickPhysicalDevice();
    createDevice();
    createAllocator();
    createPipelineCache();
    m_setObjectName = reinterpret_cast<PFN_vkSetDebugUtilsObjectNameEXT>(
        vkGetDeviceProcAddr(m_device, "vkSetDebugUtilsObjectNameEXT"));
}

void Context::pickPhysicalDevice()
{
    uint32_t count = 0;
    vkEnumeratePhysicalDevices(m_instance, &count, nullptr);
    if (count == 0)
    {
        spdlog::critical("No Vulkan physical devices found");
        std::abort();
    }
    std::vector<VkPhysicalDevice> devices(count);
    vkEnumeratePhysicalDevices(m_instance, &count, devices.data());

    int bestScore = -1;
    for (VkPhysicalDevice device : devices)
    {
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(device, &props);

        // queue family supporting graphics AND present
        uint32_t familyCount = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(device, &familyCount, nullptr);
        std::vector<VkQueueFamilyProperties> families(familyCount);
        vkGetPhysicalDeviceQueueFamilyProperties(device, &familyCount, families.data());

        bool usable = false;
        for (uint32_t i = 0; i < familyCount; ++i)
        {
            if (!(families[i].queueFlags & VK_QUEUE_GRAPHICS_BIT))
                continue;
            VkBool32 present = VK_FALSE;
            vkGetPhysicalDeviceSurfaceSupportKHR(device, i, m_surface, &present);
            if (present)
            {
                usable = true;
                break;
            }
        }
        if (!usable)
            continue;

        // required features: dynamic rendering + synchronization2 (Vulkan 1.3),
        // descriptor indexing (bindless texture arrays), drawIndirectCount
        VkPhysicalDeviceVulkan12Features v12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
        VkPhysicalDeviceVulkan13Features v13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
        VkPhysicalDeviceFeatures2 features2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        v13.pNext = &v12;
        features2.pNext = &v13;
        vkGetPhysicalDeviceFeatures2(device, &features2);
        if (!v13.dynamicRendering || !v13.synchronization2 || !v12.drawIndirectCount ||
            !v12.shaderSampledImageArrayNonUniformIndexing || !features2.features.samplerAnisotropy)
        {
            continue;
        }

        int score = 0;
        if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU)
            score += 1000;
        else if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU)
            score += 500;
        if (score > bestScore)
        {
            bestScore = score;
            m_physicalDevice = device;
        }
        spdlog::info("Physical device: {} (type {}, score {})", props.deviceName, static_cast<int>(props.deviceType),
                     score);
    }

    if (bestScore < 0)
    {
        spdlog::critical("No suitable Vulkan device (needs graphics+present queue and Vulkan 1.3)");
        std::abort();
    }
}

void Context::createDevice()
{
    // pick queue family with graphics + present
    uint32_t familyCount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(m_physicalDevice, &familyCount, nullptr);
    std::vector<VkQueueFamilyProperties> families(familyCount);
    vkGetPhysicalDeviceQueueFamilyProperties(m_physicalDevice, &familyCount, families.data());

    bool found = false;
    for (uint32_t i = 0; i < familyCount; ++i)
    {
        if (!(families[i].queueFlags & VK_QUEUE_GRAPHICS_BIT))
            continue;
        VkBool32 present = VK_FALSE;
        vkGetPhysicalDeviceSurfaceSupportKHR(m_physicalDevice, i, m_surface, &present);
        if (present)
        {
            m_queueFamily = i;
            found = true;
            break;
        }
    }
    if (!found)
    {
        spdlog::critical("No queue family supports both graphics and present");
        std::abort();
    }

    float priority = 1.0f;
    VkDeviceQueueCreateInfo queueInfo{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    queueInfo.queueFamilyIndex = m_queueFamily;
    queueInfo.queueCount = 1;
    queueInfo.pQueuePriorities = &priority;

    VkPhysicalDeviceVulkan12Features v12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    v12.drawIndirectCount = VK_TRUE;
    v12.shaderSampledImageArrayNonUniformIndexing = VK_TRUE;
    v12.runtimeDescriptorArray = VK_TRUE;
    v12.descriptorBindingPartiallyBound = VK_TRUE;

    VkPhysicalDeviceVulkan13Features v13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    v13.synchronization2 = VK_TRUE;
    v13.dynamicRendering = VK_TRUE;
    v13.pNext = &v12;

    VkPhysicalDeviceFeatures2 features2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    features2.pNext = &v13;
    features2.features.samplerAnisotropy = VK_TRUE;

    const char* deviceExtension = VK_KHR_SWAPCHAIN_EXTENSION_NAME;
    VkDeviceCreateInfo createInfo{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    createInfo.pNext = &features2;
    createInfo.queueCreateInfoCount = 1;
    createInfo.pQueueCreateInfos = &queueInfo;
    createInfo.enabledExtensionCount = 1;
    createInfo.ppEnabledExtensionNames = &deviceExtension;

    VkResult result = vkCreateDevice(m_physicalDevice, &createInfo, nullptr, &m_device);
    if (result != VK_SUCCESS)
    {
        spdlog::critical("vkCreateDevice failed: {}", static_cast<int>(result));
        std::abort();
    }
    vkGetDeviceQueue(m_device, m_queueFamily, 0, &m_graphicsQueue);
    spdlog::info("Logical device created (queue family {})", m_queueFamily);
}

void Context::createAllocator()
{
    VmaAllocatorCreateInfo createInfo{};
    createInfo.vulkanApiVersion = VK_API_VERSION_1_3;
    createInfo.instance = m_instance;
    createInfo.physicalDevice = m_physicalDevice;
    createInfo.device = m_device;
    // VMA_STATIC_VULKAN_FUNCTIONS=1: functions come from the linked loader.
    VkResult result = vmaCreateAllocator(&createInfo, &m_allocator);
    if (result != VK_SUCCESS)
    {
        spdlog::critical("vkCreateAllocator failed: {}", static_cast<int>(result));
        std::abort();
    }
}

void Context::createPipelineCache()
{
    m_pipelineCache = VK_NULL_HANDLE;
    std::ifstream file("vkengine_pipelines.cache", std::ios::binary);
    if (file)
    {
        std::vector<char> data((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
        VkPipelineCacheCreateInfo createInfo{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
        createInfo.initialDataSize = data.size();
        createInfo.pInitialData = data.empty() ? nullptr : data.data();
        if (vkCreatePipelineCache(m_device, &createInfo, nullptr, &m_pipelineCache) == VK_SUCCESS)
        {
            spdlog::info("Loaded pipeline cache ({} bytes)", data.size());
            return;
        }
    }
    VkPipelineCacheCreateInfo createInfo{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
    vkCreatePipelineCache(m_device, &createInfo, nullptr, &m_pipelineCache);
}

void Context::savePipelineCache()
{
    if (!m_pipelineCache)
        return;
    size_t size = 0;
    vkGetPipelineCacheData(m_device, m_pipelineCache, &size, nullptr);
    std::vector<char> data(size);
    if (size > 0)
    {
        vkGetPipelineCacheData(m_device, m_pipelineCache, &size, data.data());
    }
    std::ofstream file("vkengine_pipelines.cache", std::ios::binary);
    file.write(data.data(), data.size());
    spdlog::info("Saved pipeline cache ({} bytes)", data.size());
}

void Context::destroy()
{
    if (m_allocator)
    {
        vmaDestroyAllocator(m_allocator);
        m_allocator = VK_NULL_HANDLE;
    }
    if (m_pipelineCache)
    {
        savePipelineCache();
        vkDestroyPipelineCache(m_device, m_pipelineCache, nullptr);
        m_pipelineCache = VK_NULL_HANDLE;
    }
    if (m_device)
    {
        vkDestroyDevice(m_device, nullptr);
        m_device = VK_NULL_HANDLE;
    }
    if (m_surface && m_instance)
    {
        vkDestroySurfaceKHR(m_instance, m_surface, nullptr);
        m_surface = VK_NULL_HANDLE;
    }
    if (m_debugMessenger && m_instance)
    {
        auto destroyFn = reinterpret_cast<PFN_vkDestroyDebugUtilsMessengerEXT>(
            vkGetInstanceProcAddr(m_instance, "vkDestroyDebugUtilsMessengerEXT"));
        if (destroyFn)
            destroyFn(m_instance, m_debugMessenger, nullptr);
        m_debugMessenger = VK_NULL_HANDLE;
    }
    if (m_instance)
    {
        vkDestroyInstance(m_instance, nullptr);
        m_instance = VK_NULL_HANDLE;
    }
}

void Context::immediateSubmit(const std::function<void(VkCommandBuffer)>& fn)
{
    VkCommandPoolCreateInfo poolCI = cmdPoolCI(m_queueFamily, VK_COMMAND_POOL_CREATE_TRANSIENT_BIT);
    VkCommandPool pool = VK_NULL_HANDLE;
    vkCreateCommandPool(m_device, &poolCI, nullptr, &pool);

    VkCommandBufferAllocateInfo allocInfo = cmdBufferACI(pool);
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    vkAllocateCommandBuffers(m_device, &allocInfo, &cmd);

    VkCommandBufferBeginInfo beginInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &beginInfo);
    fn(cmd);
    vkEndCommandBuffer(cmd);

    VkFenceCreateInfo fenceInfo{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence fence = VK_NULL_HANDLE;
    vkCreateFence(m_device, &fenceInfo, nullptr, &fence);

    VkSubmitInfo submitInfo{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submitInfo.commandBufferCount = 1;
    submitInfo.pCommandBuffers = &cmd;
    vkQueueSubmit(m_graphicsQueue, 1, &submitInfo, fence);
    vkWaitForFences(m_device, 1, &fence, VK_TRUE, UINT64_MAX);

    vkDestroyFence(m_device, fence, nullptr);
    vkDestroyCommandPool(m_device, pool, nullptr);
}

void Context::setObjectName(uint64_t handle, VkObjectType type, const char* name)
{
    if (!m_enableValidation || !m_setObjectName)
        return;
    VkDebugUtilsObjectNameInfoEXT info{VK_STRUCTURE_TYPE_DEBUG_UTILS_OBJECT_NAME_INFO_EXT};
    info.objectType = type;
    info.objectHandle = handle;
    info.pObjectName = name;
    m_setObjectName(m_device, &info);
}

VkSurfaceFormatKHR Context::chooseSurfaceFormat() const
{
    uint32_t count = 0;
    vkGetPhysicalDeviceSurfaceFormatsKHR(m_physicalDevice, m_surface, &count, nullptr);
    std::vector<VkSurfaceFormatKHR> formats(count);
    vkGetPhysicalDeviceSurfaceFormatsKHR(m_physicalDevice, m_surface, &count, formats.data());
    if (formats.empty())
    {
        return {VK_FORMAT_B8G8R8A8_SRGB, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR};
    }
    for (const auto& f : formats)
    {
        if (f.format == VK_FORMAT_B8G8R8A8_SRGB && f.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR)
        {
            return f;
        }
    }
    return formats[0];
}

VkPresentModeKHR Context::choosePresentMode() const
{
    uint32_t count = 0;
    vkGetPhysicalDeviceSurfacePresentModesKHR(m_physicalDevice, m_surface, &count, nullptr);
    std::vector<VkPresentModeKHR> modes(count);
    vkGetPhysicalDeviceSurfacePresentModesKHR(m_physicalDevice, m_surface, &count, modes.data());
    for (VkPresentModeKHR mode : modes)
    {
        if (mode == VK_PRESENT_MODE_MAILBOX_KHR)
            return mode;
    }
    return VK_PRESENT_MODE_FIFO_KHR;
}

VkExtent2D Context::chooseExtent(uint32_t width, uint32_t height) const
{
    VkSurfaceCapabilitiesKHR caps{};
    vkGetPhysicalDeviceSurfaceCapabilitiesKHR(m_physicalDevice, m_surface, &caps);
    if (caps.currentExtent.width != UINT32_MAX)
        return caps.currentExtent;
    VkExtent2D extent{width, height};
    extent.width = std::clamp(extent.width, caps.minImageExtent.width, caps.maxImageExtent.width);
    extent.height = std::clamp(extent.height, caps.minImageExtent.height, caps.maxImageExtent.height);
    return extent;
}

} // namespace vkengine
