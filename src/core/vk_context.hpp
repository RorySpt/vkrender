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
//   ctx.setSurface(surface);
//   ctx.initDevice();
class Context
{
public:
    Context() = default;
    ~Context() { destroy(); }

    Context(const Context&) = delete;
    Context& operator=(const Context&) = delete;

    void create(const char* appName, bool enableValidation);
    void destroy();
    void setSurface(VkSurfaceKHR surface);
    void initDevice();

    // Runs fn on a one-shot command buffer and waits for completion.
    void immediateSubmit(const std::function<void(VkCommandBuffer)>& fn);

    void setObjectName(uint64_t handle, VkObjectType type, const char* name);

    VkInstance instance() const { return m_instance; }
    VkPhysicalDevice physicalDevice() const { return m_physicalDevice; }
    VkDevice device() const { return m_device; }
    VkQueue graphicsQueue() const { return m_graphicsQueue; }
    uint32_t queueFamily() const { return m_queueFamily; }
    VkSurfaceKHR surface() const { return m_surface; }
    bool enableValidation() const { return m_enableValidation; }
    VmaAllocator allocator() const { return m_allocator; }
    VkPipelineCache pipelineCache() const { return m_pipelineCache; }

    VkSurfaceFormatKHR chooseSurfaceFormat() const;
    VkPresentModeKHR choosePresentMode() const;
    VkExtent2D chooseExtent(uint32_t width, uint32_t height) const;

private:
    void createInstance(const char* appName);
    void pickPhysicalDevice();
    void createDevice();
    void createAllocator();
    void createPipelineCache();
    void savePipelineCache();
    void setupDebugMessenger();

    VkInstance m_instance = VK_NULL_HANDLE;
    VkPhysicalDevice m_physicalDevice = VK_NULL_HANDLE;
    VkDevice m_device = VK_NULL_HANDLE;
    VkQueue m_graphicsQueue = VK_NULL_HANDLE;
    uint32_t m_queueFamily = 0;
    VkSurfaceKHR m_surface = VK_NULL_HANDLE;
    VmaAllocator m_allocator = VK_NULL_HANDLE;
    VkPipelineCache m_pipelineCache = VK_NULL_HANDLE;
    VkDebugUtilsMessengerEXT m_debugMessenger = VK_NULL_HANDLE;
    PFN_vkSetDebugUtilsObjectNameEXT m_setObjectName = nullptr;
    bool m_enableValidation = false;
};

} // namespace vkengine
