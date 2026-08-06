#pragma once

#include "core/vk_types.hpp"

#include <functional>

namespace vkengine
{

// Owns the Vulkan instance, physical/logical device, graphics queue and the VMA
// allocator. Construction is two-phase so the window surface can be created in
// between (the device needs present support from the surface):
//   ctx.create(appName, enableValidation);
//   surface = create via GLFW
//   ctx.set_surface(surface);
//   ctx.init_device();
class Context
{
public:
    Context() = default;
    ~Context() { destroy(); }

    Context(const Context&) = delete;
    Context& operator=(const Context&) = delete;

    void create(const char* appName, bool enableValidation);
    void destroy();
    void set_surface(VkSurfaceKHR surface);
    void init_device();

    // Runs fn on a one-shot command buffer and waits for completion.
    void immediate_submit(const std::function<void(VkCommandBuffer)>& fn);

    void set_object_name(uint64_t handle, VkObjectType type, const char* name);

    VkInstance instance() const { return instance_; }
    VkPhysicalDevice physical_device() const { return physical_device_; }
    VkDevice device() const { return device_; }
    VkQueue graphics_queue() const { return graphics_queue_; }
    uint32_t queue_family() const { return queue_family_; }
    VkSurfaceKHR surface() const { return surface_; }
    bool enable_validation() const { return enable_validation_; }
    VmaAllocator allocator() const { return allocator_; }
    VkPipelineCache pipeline_cache() const { return pipeline_cache_; }

    VkSurfaceFormatKHR choose_surface_format() const;
    VkPresentModeKHR choose_present_mode() const;
    VkExtent2D choose_extent(uint32_t width, uint32_t height) const;

private:
    void create_instance(const char* appName);
    void pick_physical_device();
    void create_device();
    void create_allocator();
    void create_pipeline_cache();
    void save_pipeline_cache();
    void setup_debug_messenger();

    VkInstance instance_ = VK_NULL_HANDLE;
    VkPhysicalDevice physical_device_ = VK_NULL_HANDLE;
    VkDevice device_ = VK_NULL_HANDLE;
    VkQueue graphics_queue_ = VK_NULL_HANDLE;
    uint32_t queue_family_ = 0;
    VkSurfaceKHR surface_ = VK_NULL_HANDLE;
    VmaAllocator allocator_ = VK_NULL_HANDLE;
    VkPipelineCache pipeline_cache_ = VK_NULL_HANDLE;
    VkDebugUtilsMessengerEXT debug_messenger_ = VK_NULL_HANDLE;
    PFN_vkSetDebugUtilsObjectNameEXT set_object_name_ = nullptr;
    bool enable_validation_ = false;
};

} // namespace vkengine
