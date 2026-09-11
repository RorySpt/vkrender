#pragma once

#include "core/vk_types.hpp"

namespace vkengine
{

class Context;

class Swapchain
{
public:
    // Returns false when the swapchain could not be created (zero-size surface or
    // a create failure); the caller decides whether to defer or to give up.
    bool create(Context& ctx, uint32_t width, uint32_t height);
    void destroy(Context& ctx);

    VkSwapchainKHR handle() const { return handle_; }
    // The full negotiated pair. format() is what render pipelines must match;
    // the colorSpace must be the one the surface advertised for that format.
    const VkSurfaceFormatKHR& surface_format() const { return surface_format_; }
    VkFormat format() const { return surface_format_.format; }
    VkExtent2D extent() const { return extent_; }
    const std::vector<VkImage>& images() const { return images_; }
    const std::vector<VkImageView>& views() const { return views_; }

private:
    VkSwapchainKHR handle_ = VK_NULL_HANDLE;
    VkSurfaceFormatKHR surface_format_{VK_FORMAT_UNDEFINED, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR};
    VkExtent2D extent_{};
    std::vector<VkImage> images_;
    std::vector<VkImageView> views_;
};

} // namespace vkengine
