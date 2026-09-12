#include "core/vk_context.hpp"

#include "core/log.hpp"
#include "core/paths.hpp"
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
                                                  VkDebugUtilsMessageTypeFlagsEXT message_types,
                                                  const VkDebugUtilsMessengerCallbackDataEXT* data, void* user_data)
    {
        auto* context = static_cast<Context*>(user_data);
        spdlog::level::level_enum level = spdlog::level::debug;
        if (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT)
        {
            level = spdlog::level::err;
            if (context && (message_types & VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT))
                context->record_validation_message(severity);
        }
        else if (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT)
        {
            level = spdlog::level::warn;
            if (context && (message_types & VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT))
                context->record_validation_message(severity);
        }
        spdlog::log(level, "[vulkan] {}", data->pMessage ? data->pMessage : "");
        return VK_FALSE;
    }

    VkDebugUtilsMessengerCreateInfoEXT debug_messenger_ci(Context* context)
    {
        VkDebugUtilsMessengerCreateInfoEXT create_info{VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT};
        create_info.messageSeverity =
            VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
        create_info.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
            VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
        create_info.pfnUserCallback = debug_callback;
        create_info.pUserData = context;
        return create_info;
    }

    bool has_layer(const char* name)
    {
        uint32_t count = 0;
        VK_CHECK(vkEnumerateInstanceLayerProperties(&count, nullptr));
        std::vector<VkLayerProperties> layers(count);
        VK_CHECK(vkEnumerateInstanceLayerProperties(&count, layers.data()));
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
    validation_warnings_.store(0);
    validation_errors_.store(0);
    enable_validation_ = enableValidation && has_layer(k_validation_layer);
    if (enableValidation && !enable_validation_)
    {
        spdlog::warn("VK_LAYER_KHRONOS_validation not available; running without validation");
    }
    create_instance(appName);
    setup_debug_messenger();
}

void Context::record_validation_message(VkDebugUtilsMessageSeverityFlagBitsEXT severity)
{
    if (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT)
        validation_errors_.fetch_add(1);
    else if (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT)
        validation_warnings_.fetch_add(1);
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
    VkDebugUtilsMessengerCreateInfoEXT debug_create_info{};
    if (enable_validation_)
    {
        create_info.enabledLayerCount = 1;
        create_info.ppEnabledLayerNames = &k_validation_layer;
        // Capture validation messages emitted during vkCreateInstance too.
        debug_create_info = debug_messenger_ci(this);
        create_info.pNext = &debug_create_info;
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
    {
        // The layer was reported present but the debug-utils entry point is not,
        // so no message can ever be captured. Leaving enable_validation_ set would
        // make --smoke-test report "no errors" while collecting nothing.
        spdlog::critical("VK_EXT_debug_utils entry points unavailable; validation cannot collect messages");
        enable_validation_ = false;
        return;
    }

    VkDebugUtilsMessengerCreateInfoEXT create_info = debug_messenger_ci(this);
    if (create_fn(instance_, &create_info, nullptr, &debug_messenger_) != VK_SUCCESS)
    {
        spdlog::critical("Failed to create the debug messenger; validation cannot collect messages");
        enable_validation_ = false;
    }
}

void Context::set_surface(VkSurfaceKHR surface) { surface_ = surface; }

void Context::init_device()
{
    pick_physical_device();
    create_device();
    create_allocator();
    create_upload_context();
    create_pipeline_cache();
    set_object_name_ = reinterpret_cast<PFN_vkSetDebugUtilsObjectNameEXT>(
        vkGetDeviceProcAddr(device_, "vkSetDebugUtilsObjectNameEXT"));
}

void Context::pick_physical_device()
{
    uint32_t count = 0;
    VK_CHECK(vkEnumeratePhysicalDevices(instance_, &count, nullptr));
    if (count == 0)
    {
        spdlog::critical("No Vulkan physical devices found");
        std::abort();
    }
    std::vector<VkPhysicalDevice> devices(count);
    VK_CHECK(vkEnumeratePhysicalDevices(instance_, &count, devices.data()));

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
            VK_CHECK(vkGetPhysicalDeviceSurfaceSupportKHR(device, i, surface_, &present));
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
        // Everything create_device() enables must also be verified here, or a
        // device that lacks one of them passes selection and then fails at
        // vkCreateDevice (or silently misbehaves under validation).
        // shaderDemoteToHelperInvocation is required rather than optional: a fragment shader that
        // discards compiles to OpDemoteToHelperInvocation under SPIR-V 1.6, and the alpha test in
        // the masked-material path is a discard. Without the feature the shader module fails to
        // create, which surfaces as "the masked pass does not exist" rather than as a message.
        // independentBlend is required by the transparent pass, which binds two colour targets
        // with different rules: the HDR colour blends, and the motion-vector target must be left
        // alone (it belongs to the opaque pass) while still being resolved.
        if (!features2.features.independentBlend || !v13.dynamicRendering || !v13.synchronization2 ||
            !v13.shaderDemoteToHelperInvocation || !v12.timelineSemaphore || !v12.drawIndirectCount ||
            !v12.shaderSampledImageArrayNonUniformIndexing || !v12.shaderStorageBufferArrayNonUniformIndexing ||
            !v12.runtimeDescriptorArray || !v12.descriptorBindingPartiallyBound ||
            !features2.features.samplerAnisotropy)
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
        VK_CHECK(vkGetPhysicalDeviceSurfaceSupportKHR(physical_device_, i, surface_, &present));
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

    transfer_queue_family_ = queue_family_;
    for (uint32_t i = 0; i < family_count; ++i)
    {
        if ((families[i].queueFlags & VK_QUEUE_TRANSFER_BIT) != 0 &&
            (families[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) == 0)
        {
            transfer_queue_family_ = i;
            break;
        }
    }
    upload_queue_families_ = {queue_family_, transfer_queue_family_};

    float priority = 1.0f;
    std::vector<VkDeviceQueueCreateInfo> queue_infos;
    VkDeviceQueueCreateInfo graphics_queue_info{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    graphics_queue_info.queueFamilyIndex = queue_family_;
    graphics_queue_info.queueCount = 1;
    graphics_queue_info.pQueuePriorities = &priority;
    queue_infos.push_back(graphics_queue_info);
    if (transfer_queue_family_ != queue_family_)
    {
        VkDeviceQueueCreateInfo transfer_queue_info{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        transfer_queue_info.queueFamilyIndex = transfer_queue_family_;
        transfer_queue_info.queueCount = 1;
        transfer_queue_info.pQueuePriorities = &priority;
        queue_infos.push_back(transfer_queue_info);
    }

    VkPhysicalDeviceVulkan12Features v12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    v12.timelineSemaphore = VK_TRUE;
    v12.drawIndirectCount = VK_TRUE;
    v12.shaderSampledImageArrayNonUniformIndexing = VK_TRUE;
    // cull.comp.glsl indexes a storage buffer array (the per-view indirect/count
    // buffers) with a view index, which needs this feature, not the sampled-image
    // one.
    v12.shaderStorageBufferArrayNonUniformIndexing = VK_TRUE;
    v12.runtimeDescriptorArray = VK_TRUE;
    v12.descriptorBindingPartiallyBound = VK_TRUE;

    VkPhysicalDeviceVulkan13Features v13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    v13.synchronization2 = VK_TRUE;
    v13.dynamicRendering = VK_TRUE;
    // See the device-selection check: the alpha test's discard becomes a demote in SPIR-V 1.6, and
    // the feature has to be enabled for that module to be creatable.
    v13.shaderDemoteToHelperInvocation = VK_TRUE;
    v13.pNext = &v12;

    VkPhysicalDeviceFeatures2 features2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    features2.pNext = &v13;
    features2.features.samplerAnisotropy = VK_TRUE;
    // See the device-selection check: the transparent pass blends one attachment and leaves the
    // other untouched in the same draw.
    features2.features.independentBlend = VK_TRUE;

    const char* device_extension = VK_KHR_SWAPCHAIN_EXTENSION_NAME;
    VkDeviceCreateInfo create_info{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    create_info.pNext = &features2;
    create_info.queueCreateInfoCount = static_cast<uint32_t>(queue_infos.size());
    create_info.pQueueCreateInfos = queue_infos.data();
    create_info.enabledExtensionCount = 1;
    create_info.ppEnabledExtensionNames = &device_extension;

    VkResult result = vkCreateDevice(physical_device_, &create_info, nullptr, &device_);
    if (result != VK_SUCCESS)
    {
        spdlog::critical("vkCreateDevice failed: {}", static_cast<int>(result));
        std::abort();
    }
    vkGetDeviceQueue(device_, queue_family_, 0, &graphics_queue_);
    vkGetDeviceQueue(device_, transfer_queue_family_, 0, &transfer_queue_);
    spdlog::info("Logical device created (graphics/present family {}, transfer family {}{})", queue_family_,
                 transfer_queue_family_, transfer_queue_family_ == queue_family_ ? ", shared" : ", dedicated");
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

void Context::create_upload_context()
{
    VkCommandPoolCreateInfo pool_info = cmd_pool_ci(
        transfer_queue_family_, VK_COMMAND_POOL_CREATE_TRANSIENT_BIT | VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT);
    VK_CHECK(vkCreateCommandPool(device_, &pool_info, nullptr, &upload_command_pool_));

    VkSemaphoreTypeCreateInfo type_info{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
    type_info.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    type_info.initialValue = 0;
    VkSemaphoreCreateInfo semaphore_info{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    semaphore_info.pNext = &type_info;
    VK_CHECK(vkCreateSemaphore(device_, &semaphore_info, nullptr, &upload_timeline_));
}

void Context::create_pipeline_cache()
{
    pipeline_cache_ = VK_NULL_HANDLE;
    const std::filesystem::path cache_path = pipeline_cache_path();
    std::ifstream file(cache_path, std::ios::binary);
    if (file)
    {
        std::vector<char> data((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
        VkPipelineCacheCreateInfo create_info{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
        create_info.initialDataSize = data.size();
        create_info.pInitialData = data.empty() ? nullptr : data.data();
        if (vkCreatePipelineCache(device_, &create_info, nullptr, &pipeline_cache_) == VK_SUCCESS)
        {
            spdlog::info("Loaded pipeline cache '{}' ({} bytes)", cache_path.string(), data.size());
            return;
        }
        spdlog::warn("Pipeline cache '{}' was rejected (mismatched driver or vendor); rebuilding", cache_path.string());
    }
    VkPipelineCacheCreateInfo create_info{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
    VK_CHECK(vkCreatePipelineCache(device(), &create_info, nullptr, &pipeline_cache_));
}

void Context::save_pipeline_cache()
{
    if (!pipeline_cache())
        return;
    size_t size = 0;
    VK_CHECK(vkGetPipelineCacheData(device(), pipeline_cache(), &size, nullptr));
    std::vector<char> data(size);
    if (size > 0)
    {
        // The call may shrink `size`; honor what it reports back.
        VK_CHECK(vkGetPipelineCacheData(device(), pipeline_cache(), &size, data.data()));
        data.resize(size);
    }
    const std::filesystem::path cache_path = pipeline_cache_path();
    if (cache_path.empty())
    {
        return;
    }
    std::error_code error;
    std::filesystem::create_directories(cache_path.parent_path(), error);
    std::ofstream file(cache_path, std::ios::binary);
    if (!file)
    {
        spdlog::warn("Could not write pipeline cache '{}'", cache_path.string());
        return;
    }
    file.write(data.data(), static_cast<std::streamsize>(data.size()));
    spdlog::info("Saved pipeline cache '{}' ({} bytes)", cache_path.string(), data.size());
}

void Context::destroy()
{
    if (device_)
        VK_CHECK(vkDeviceWaitIdle(device_));
    if (upload_command_pool_)
    {
        std::lock_guard<std::mutex> lock(upload_mutex_);
        collect_uploads_locked(UINT64_MAX);
        vkDestroySemaphore(device_, upload_timeline_, nullptr);
        vkDestroyCommandPool(device_, upload_command_pool_, nullptr);
        upload_timeline_ = VK_NULL_HANDLE;
        upload_command_pool_ = VK_NULL_HANDLE;
    }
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

uint64_t Context::submit_upload(const std::function<void(VkCommandBuffer)>& fn, std::function<void()> completion)
{
    std::lock_guard<std::mutex> lock(upload_mutex_);

    uint64_t completed = 0;
    VK_CHECK(vkGetSemaphoreCounterValue(device_, upload_timeline_, &completed));
    collect_uploads_locked(completed);

    VkCommandBufferAllocateInfo allocation_info = cmd_buffer_aci(upload_command_pool_);
    VkCommandBuffer command_buffer = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateCommandBuffers(device_, &allocation_info, &command_buffer));
    VkCommandBufferBeginInfo begin_info{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VK_CHECK(vkBeginCommandBuffer(command_buffer, &begin_info));
    fn(command_buffer);
    VK_CHECK(vkEndCommandBuffer(command_buffer));

    const uint64_t signal_value = next_upload_value_++;
    VkCommandBufferSubmitInfo command_info{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
    command_info.commandBuffer = command_buffer;
    VkSemaphoreSubmitInfo signal_info{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
    signal_info.semaphore = upload_timeline_;
    signal_info.value = signal_value;
    signal_info.stageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
    VkSubmitInfo2 submit_info{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
    submit_info.commandBufferInfoCount = 1;
    submit_info.pCommandBufferInfos = &command_info;
    submit_info.signalSemaphoreInfoCount = 1;
    submit_info.pSignalSemaphoreInfos = &signal_info;
    VK_CHECK(vkQueueSubmit2(transfer_queue_, 1, &submit_info, VK_NULL_HANDLE));

    pending_uploads_.push_back({signal_value, command_buffer, std::move(completion)});
    latest_upload_value_.store(signal_value);
    return signal_value;
}

void Context::collect_uploads_locked(uint64_t completed_value)
{
    while (!pending_uploads_.empty() && pending_uploads_.front().value <= completed_value)
    {
        PendingUpload upload = std::move(pending_uploads_.front());
        pending_uploads_.pop_front();
        if (upload.completion)
            upload.completion();
        vkFreeCommandBuffers(device_, upload_command_pool_, 1, &upload.command_buffer);
    }
}

void Context::collect_uploads()
{
    if (!upload_timeline_)
        return;
    std::lock_guard<std::mutex> lock(upload_mutex_);
    uint64_t completed = 0;
    VK_CHECK(vkGetSemaphoreCounterValue(device_, upload_timeline_, &completed));
    collect_uploads_locked(completed);
}

void Context::configure_upload_destination(VkBufferCreateInfo& info) const
{
    if (transfer_queue_family_ == queue_family_)
        return;
    info.sharingMode = VK_SHARING_MODE_CONCURRENT;
    info.queueFamilyIndexCount = static_cast<uint32_t>(upload_queue_families_.size());
    info.pQueueFamilyIndices = upload_queue_families_.data();
}

void Context::immediate_submit(const std::function<void(VkCommandBuffer)>& fn)
{
    VkCommandPoolCreateInfo pool_ci = cmd_pool_ci(queue_family(), VK_COMMAND_POOL_CREATE_TRANSIENT_BIT);
    VkCommandPool pool = VK_NULL_HANDLE;
    VK_CHECK(vkCreateCommandPool(device(), &pool_ci, nullptr, &pool));

    VkCommandBufferAllocateInfo alloc_info = cmd_buffer_aci(pool);
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateCommandBuffers(device(), &alloc_info, &cmd));

    VkCommandBufferBeginInfo begin_info{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VK_CHECK(vkBeginCommandBuffer(cmd, &begin_info));
    fn(cmd);
    VK_CHECK(vkEndCommandBuffer(cmd));

    VkFenceCreateInfo fence_info{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence fence = VK_NULL_HANDLE;
    VK_CHECK(vkCreateFence(device(), &fence_info, nullptr, &fence));

    VkSubmitInfo submit_info{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit_info.commandBufferCount = 1;
    submit_info.pCommandBuffers = &cmd;
    VK_CHECK(vkQueueSubmit(graphics_queue(), 1, &submit_info, fence));
    VK_CHECK(vkWaitForFences(device(), 1, &fence, VK_TRUE, UINT64_MAX));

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
    VK_CHECK(set_object_name_(device(), &info));
}

VkSurfaceFormatKHR Context::choose_surface_format() const
{
    uint32_t count = 0;
    VK_CHECK(vkGetPhysicalDeviceSurfaceFormatsKHR(physical_device_, surface_, &count, nullptr));
    std::vector<VkSurfaceFormatKHR> formats(count);
    VK_CHECK(vkGetPhysicalDeviceSurfaceFormatsKHR(physical_device_, surface_, &count, formats.data()));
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
    // No BGRA8-sRGB surface. Return both halves of one advertised pair: the
    // swapchain must be created with a (format, colorSpace) combination that the
    // surface actually reports, so the colorSpace can no longer be hardcoded.
    const VkSurfaceFormatKHR chosen = formats[0];
    if (!is_srgb_format(chosen.format))
    {
        spdlog::warn(
            "Surface offers no BGRA8 sRGB format (using VkFormat {}); the swapchain write bypasses the "
            "hardware sRGB encode",
            static_cast<int>(chosen.format));
    }
    return chosen;
}

bool Context::is_srgb_format(VkFormat format)
{
    switch (format)
    {
        case VK_FORMAT_R8_SRGB:
        case VK_FORMAT_R8G8_SRGB:
        case VK_FORMAT_R8G8B8_SRGB:
        case VK_FORMAT_B8G8R8_SRGB:
        case VK_FORMAT_R8G8B8A8_SRGB:
        case VK_FORMAT_B8G8R8A8_SRGB:
        case VK_FORMAT_A8B8G8R8_SRGB_PACK32:
            return true;
        default:
            return false;
    }
}

VkPresentModeKHR Context::choose_present_mode() const
{
    // FIFO is guaranteed by Vulkan and keeps the showcase animation locked to
    // display cadence. MAILBOX lets the CPU/GPU run uncapped and may repeatedly
    // replace queued images, which makes slow motion look uneven even when the
    // rendered pixels and motion vectors are correct.
    return VK_PRESENT_MODE_FIFO_KHR;
}

VkExtent2D Context::choose_extent(uint32_t width, uint32_t height) const
{
    VkSurfaceCapabilitiesKHR caps{};
    VK_CHECK(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(physical_device_, surface_, &caps));
    if (caps.currentExtent.width != UINT32_MAX)
        return caps.currentExtent;
    VkExtent2D extent{width, height};
    extent.width = std::clamp(extent.width, caps.minImageExtent.width, caps.maxImageExtent.width);
    extent.height = std::clamp(extent.height, caps.minImageExtent.height, caps.maxImageExtent.height);
    return extent;
}

} // namespace vkengine
