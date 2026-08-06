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

    const char* k_validation_layer = "VK_LAYER_KHRONOS_validation";

    VKAPI_ATTR VkBool32 VKAPI_CALL debug_callback(VkDebugUtilsMessageSeverityFlagBitsEXT severity,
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

    bool has_layer(const char* name)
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
    enable_validation_ = enableValidation && has_layer(k_validation_layer);
    if (enableValidation && !enable_validation_)
    {
        spdlog::warn("VK_LAYER_KHRONOS_validation not available; running without validation");
    }
    create_instance(appName);
    setup_debug_messenger();
}

void Context::create_instance(const char* appName)
{
    uint32_t glfw_count = 0;
    const char** glfw_exts = glfwGetRequiredInstanceExtensions(&glfw_count);
    if (!glfw_exts)
    {
        spdlog::critical("GLFW could not determine required Vulkan instance extensions");
        std::abort();
    }
    std::vector<const char*> extensions(glfw_exts, glfw_exts + glfw_count);
    if (enable_validation_)
        extensions.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);

    VkApplicationInfo app_info{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app_info.pApplicationName = appName;
    app_info.applicationVersion = VK_MAKE_VERSION(0, 1, 0);
    app_info.apiVersion = VK_API_VERSION_1_3;

    VkInstanceCreateInfo create_info{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    create_info.pApplicationInfo = &app_info;
    create_info.enabledExtensionCount = static_cast<uint32_t>(extensions.size());
    create_info.ppEnabledExtensionNames = extensions.data();
    if (enable_validation_)
    {
        create_info.enabledLayerCount = 1;
        create_info.ppEnabledLayerNames = &k_validation_layer;
    }

    VkResult result = vkCreateInstance(&create_info, nullptr, &instance_);
    if (result != VK_SUCCESS)
    {
        spdlog::critical("vkCreateInstance failed: {}", static_cast<int>(result));
        std::abort();
    }
    spdlog::info("Vulkan instance created");
}

void Context::setup_debug_messenger()
{
    if (!enable_validation_)
        return;
    auto create_fn = reinterpret_cast<PFN_vkCreateDebugUtilsMessengerEXT>(
        vkGetInstanceProcAddr(instance_, "vkCreateDebugUtilsMessengerEXT"));
    if (!create_fn)
        return;

    VkDebugUtilsMessengerCreateInfoEXT create_info{VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT};
    create_info.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_VERBOSE_BIT_EXT |
        VK_DEBUG_UTILS_MESSAGE_SEVERITY_INFO_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT |
        VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
    create_info.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
        VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
    create_info.pfnUserCallback = debug_callback;
    if (create_fn(instance_, &create_info, nullptr, &debug_messenger_) != VK_SUCCESS)
    {
        spdlog::warn("Failed to create debug messenger");
    }
}

void Context::set_surface(VkSurfaceKHR surface) { surface_ = surface; }

void Context::init_device()
{
    pick_physical_device();
    create_device();
    create_allocator();
    create_pipeline_cache();
    set_object_name_ = reinterpret_cast<PFN_vkSetDebugUtilsObjectNameEXT>(
        vkGetDeviceProcAddr(device_, "vkSetDebugUtilsObjectNameEXT"));
}

void Context::pick_physical_device()
{
    uint32_t count = 0;
    vkEnumeratePhysicalDevices(instance_, &count, nullptr);
    if (count == 0)
    {
        spdlog::critical("No Vulkan physical devices found");
        std::abort();
    }
    std::vector<VkPhysicalDevice> devices(count);
    vkEnumeratePhysicalDevices(instance_, &count, devices.data());

    int best_score = -1;
    for (VkPhysicalDevice device : devices)
    {
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(device, &props);

        // queue family supporting graphics AND present
        uint32_t family_count = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(device, &family_count, nullptr);
        std::vector<VkQueueFamilyProperties> families(family_count);
        vkGetPhysicalDeviceQueueFamilyProperties(device, &family_count, families.data());

        bool usable = false;
        for (uint32_t i = 0; i < family_count; ++i)
        {
            if (!(families[i].queueFlags & VK_QUEUE_GRAPHICS_BIT))
                continue;
            VkBool32 present = VK_FALSE;
            vkGetPhysicalDeviceSurfaceSupportKHR(device, i, surface_, &present);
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
        if (score > best_score)
        {
            best_score = score;
            physical_device_ = device;
        }
        spdlog::info("Physical device: {} (type {}, score {})", props.deviceName, static_cast<int>(props.deviceType),
                     score);
    }

    if (best_score < 0)
    {
        spdlog::critical("No suitable Vulkan device (needs graphics+present queue and Vulkan 1.3)");
        std::abort();
    }
}

void Context::create_device()
{
    // pick queue family with graphics + present
    uint32_t family_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(physical_device_, &family_count, nullptr);
    std::vector<VkQueueFamilyProperties> families(family_count);
    vkGetPhysicalDeviceQueueFamilyProperties(physical_device_, &family_count, families.data());

    bool found = false;
    for (uint32_t i = 0; i < family_count; ++i)
    {
        if (!(families[i].queueFlags & VK_QUEUE_GRAPHICS_BIT))
            continue;
        VkBool32 present = VK_FALSE;
        vkGetPhysicalDeviceSurfaceSupportKHR(physical_device_, i, surface_, &present);
        if (present)
        {
            queue_family_ = i;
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
    VkDeviceQueueCreateInfo queue_info{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    queue_info.queueFamilyIndex = queue_family_;
    queue_info.queueCount = 1;
    queue_info.pQueuePriorities = &priority;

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

    const char* device_extension = VK_KHR_SWAPCHAIN_EXTENSION_NAME;
    VkDeviceCreateInfo create_info{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    create_info.pNext = &features2;
    create_info.queueCreateInfoCount = 1;
    create_info.pQueueCreateInfos = &queue_info;
    create_info.enabledExtensionCount = 1;
    create_info.ppEnabledExtensionNames = &device_extension;

    VkResult result = vkCreateDevice(physical_device_, &create_info, nullptr, &device_);
    if (result != VK_SUCCESS)
    {
        spdlog::critical("vkCreateDevice failed: {}", static_cast<int>(result));
        std::abort();
    }
    vkGetDeviceQueue(device_, queue_family_, 0, &graphics_queue_);
    spdlog::info("Logical device created (queue family {})", queue_family_);
}

void Context::create_allocator()
{
    VmaAllocatorCreateInfo create_info{};
    create_info.vulkanApiVersion = VK_API_VERSION_1_3;
    create_info.instance = instance_;
    create_info.physicalDevice = physical_device_;
    create_info.device = device_;
    // VMA_STATIC_VULKAN_FUNCTIONS=1: functions come from the linked loader.
    VkResult result = vmaCreateAllocator(&create_info, &allocator_);
    if (result != VK_SUCCESS)
    {
        spdlog::critical("vkCreateAllocator failed: {}", static_cast<int>(result));
        std::abort();
    }
}

void Context::create_pipeline_cache()
{
    pipeline_cache_ = VK_NULL_HANDLE;
    std::ifstream file("vkengine_pipelines.cache", std::ios::binary);
    if (file)
    {
        std::vector<char> data((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
        VkPipelineCacheCreateInfo create_info{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
        create_info.initialDataSize = data.size();
        create_info.pInitialData = data.empty() ? nullptr : data.data();
        if (vkCreatePipelineCache(device_, &create_info, nullptr, &pipeline_cache_) == VK_SUCCESS)
        {
            spdlog::info("Loaded pipeline cache ({} bytes)", data.size());
            return;
        }
    }
    VkPipelineCacheCreateInfo create_info{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
    vkCreatePipelineCache(device(), &create_info, nullptr, &pipeline_cache_);
}

void Context::save_pipeline_cache()
{
    if (!pipeline_cache())
        return;
    size_t size = 0;
    vkGetPipelineCacheData(device(), pipeline_cache(), &size, nullptr);
    std::vector<char> data(size);
    if (size > 0)
    {
        vkGetPipelineCacheData(device(), pipeline_cache(), &size, data.data());
    }
    std::ofstream file("vkengine_pipelines.cache", std::ios::binary);
    file.write(data.data(), data.size());
    spdlog::info("Saved pipeline cache ({} bytes)", data.size());
}

void Context::destroy()
{
    if (allocator_)
    {
        vmaDestroyAllocator(allocator_);
        allocator_ = VK_NULL_HANDLE;
    }
    if (pipeline_cache_)
    {
        save_pipeline_cache();
        vkDestroyPipelineCache(device_, pipeline_cache_, nullptr);
        pipeline_cache_ = VK_NULL_HANDLE;
    }
    if (device_)
    {
        vkDestroyDevice(device_, nullptr);
        device_ = VK_NULL_HANDLE;
    }
    if (surface_ && instance_)
    {
        vkDestroySurfaceKHR(instance_, surface_, nullptr);
        surface_ = VK_NULL_HANDLE;
    }
    if (debug_messenger_ && instance_)
    {
        auto destroy_fn = reinterpret_cast<PFN_vkDestroyDebugUtilsMessengerEXT>(
            vkGetInstanceProcAddr(instance_, "vkDestroyDebugUtilsMessengerEXT"));
        if (destroy_fn)
            destroy_fn(instance_, debug_messenger_, nullptr);
        debug_messenger_ = VK_NULL_HANDLE;
    }
    if (instance_)
    {
        vkDestroyInstance(instance_, nullptr);
        instance_ = VK_NULL_HANDLE;
    }
}

void Context::immediate_submit(const std::function<void(VkCommandBuffer)>& fn)
{
    VkCommandPoolCreateInfo pool_ci = cmd_pool_ci(queue_family(), VK_COMMAND_POOL_CREATE_TRANSIENT_BIT);
    VkCommandPool pool = VK_NULL_HANDLE;
    vkCreateCommandPool(device(), &pool_ci, nullptr, &pool);

    VkCommandBufferAllocateInfo alloc_info = cmd_buffer_aci(pool);
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    vkAllocateCommandBuffers(device(), &alloc_info, &cmd);

    VkCommandBufferBeginInfo begin_info{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &begin_info);
    fn(cmd);
    vkEndCommandBuffer(cmd);

    VkFenceCreateInfo fence_info{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence fence = VK_NULL_HANDLE;
    vkCreateFence(device(), &fence_info, nullptr, &fence);

    VkSubmitInfo submit_info{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit_info.commandBufferCount = 1;
    submit_info.pCommandBuffers = &cmd;
    vkQueueSubmit(graphics_queue(), 1, &submit_info, fence);
    vkWaitForFences(device(), 1, &fence, VK_TRUE, UINT64_MAX);

    vkDestroyFence(device(), fence, nullptr);
    vkDestroyCommandPool(device(), pool, nullptr);
}

void Context::set_object_name(uint64_t handle, VkObjectType type, const char* name)
{
    if (!enable_validation() || !set_object_name_)
        return;
    VkDebugUtilsObjectNameInfoEXT info{VK_STRUCTURE_TYPE_DEBUG_UTILS_OBJECT_NAME_INFO_EXT};
    info.objectType = type;
    info.objectHandle = handle;
    info.pObjectName = name;
    set_object_name_(device(), &info);
}

VkSurfaceFormatKHR Context::choose_surface_format() const
{
    uint32_t count = 0;
    vkGetPhysicalDeviceSurfaceFormatsKHR(physical_device_, surface_, &count, nullptr);
    std::vector<VkSurfaceFormatKHR> formats(count);
    vkGetPhysicalDeviceSurfaceFormatsKHR(physical_device_, surface_, &count, formats.data());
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

VkPresentModeKHR Context::choose_present_mode() const
{
    uint32_t count = 0;
    vkGetPhysicalDeviceSurfacePresentModesKHR(physical_device_, surface_, &count, nullptr);
    std::vector<VkPresentModeKHR> modes(count);
    vkGetPhysicalDeviceSurfacePresentModesKHR(physical_device_, surface_, &count, modes.data());
    for (VkPresentModeKHR mode : modes)
    {
        if (mode == VK_PRESENT_MODE_MAILBOX_KHR)
            return mode;
    }
    return VK_PRESENT_MODE_FIFO_KHR;
}

VkExtent2D Context::choose_extent(uint32_t width, uint32_t height) const
{
    VkSurfaceCapabilitiesKHR caps{};
    vkGetPhysicalDeviceSurfaceCapabilitiesKHR(physical_device_, surface_, &caps);
    if (caps.currentExtent.width != UINT32_MAX)
        return caps.currentExtent;
    VkExtent2D extent{width, height};
    extent.width = std::clamp(extent.width, caps.minImageExtent.width, caps.maxImageExtent.width);
    extent.height = std::clamp(extent.height, caps.minImageExtent.height, caps.maxImageExtent.height);
    return extent;
}

} // namespace vkengine
