#pragma once

#include "core/vk_types.hpp"

#include <atomic>
#include <array>
#include <deque>
#include <functional>
#include <mutex>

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

    // Records transfer-only work and submits it without blocking the CPU. The
    // optional completion callback runs after the timeline value has retired
    // (used to release staging allocations).
    uint64_t submit_upload(const std::function<void(VkCommandBuffer)>& fn,
                           std::function<void()> completion = {});
    void collect_uploads();
    void configure_upload_destination(VkBufferCreateInfo& info) const;

    void set_object_name(uint64_t handle, VkObjectType type, const char* name);

    VkInstance instance() const { return instance_; }
    VkPhysicalDevice physical_device() const { return physical_device_; }
    VkDevice device() const { return device_; }
    VkQueue graphics_queue() const { return graphics_queue_; }
    VkQueue transfer_queue() const { return transfer_queue_; }
    uint32_t queue_family() const { return queue_family_; }
    uint32_t transfer_queue_family() const { return transfer_queue_family_; }
    VkSemaphore upload_timeline() const { return upload_timeline_; }
    uint64_t latest_upload_value() const { return latest_upload_value_.load(); }
    VkSurfaceKHR surface() const { return surface_; }
    bool enable_validation() const { return enable_validation_; }
    uint32_t validation_warning_count() const { return validation_warnings_.load(); }
    uint32_t validation_error_count() const { return validation_errors_.load(); }
    void record_validation_message(VkDebugUtilsMessageSeverityFlagBitsEXT severity);
    VmaAllocator allocator() const { return allocator_; }
    VkPipelineCache pipeline_cache() const { return pipeline_cache_; }

    VkSurfaceFormatKHR choose_surface_format() const;
    // True when the chosen surface format performs the sRGB encode on write.
    // When false, post.frag must apply the display curve itself, otherwise the
    // swapchain receives linear values and the image looks washed out.
    static bool is_srgb_format(VkFormat format);
    VkPresentModeKHR choose_present_mode() const;
    VkExtent2D choose_extent(uint32_t width, uint32_t height) const;

private:
    void create_instance(const char* appName);
    void pick_physical_device();
    void create_device();
    void create_allocator();
    void create_upload_context();
    void collect_uploads_locked(uint64_t completed_value);
    void create_pipeline_cache();
    void save_pipeline_cache();
    void setup_debug_messenger();

    VkInstance instance_ = VK_NULL_HANDLE;
    VkPhysicalDevice physical_device_ = VK_NULL_HANDLE;
    VkDevice device_ = VK_NULL_HANDLE;
    VkQueue graphics_queue_ = VK_NULL_HANDLE;
    VkQueue transfer_queue_ = VK_NULL_HANDLE;
    uint32_t queue_family_ = 0;
    uint32_t transfer_queue_family_ = 0;
    std::array<uint32_t, 2> upload_queue_families_{};
    VkSurfaceKHR surface_ = VK_NULL_HANDLE;
    VmaAllocator allocator_ = VK_NULL_HANDLE;
    VkPipelineCache pipeline_cache_ = VK_NULL_HANDLE;
    VkDebugUtilsMessengerEXT debug_messenger_ = VK_NULL_HANDLE;
    PFN_vkSetDebugUtilsObjectNameEXT set_object_name_ = nullptr;
    bool enable_validation_ = false;
    std::atomic<uint32_t> validation_warnings_{0};
    std::atomic<uint32_t> validation_errors_{0};

    struct PendingUpload
    {
        uint64_t value = 0;
        VkCommandBuffer command_buffer = VK_NULL_HANDLE;
        std::function<void()> completion;
    };
    VkCommandPool upload_command_pool_ = VK_NULL_HANDLE;
    VkSemaphore upload_timeline_ = VK_NULL_HANDLE;
    std::deque<PendingUpload> pending_uploads_;
    std::mutex upload_mutex_;
    uint64_t next_upload_value_ = 1;
    std::atomic<uint64_t> latest_upload_value_{0};
};

} // namespace vkengine
