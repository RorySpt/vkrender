#pragma once

#include "core/vk_types.hpp"

namespace vkengine
{

class Context;

class Swapchain
{
public:
    void create(Context& ctx, uint32_t width, uint32_t height);
    void destroy(Context& ctx);

    VkSwapchainKHR handle() const { return handle_; }
    VkFormat format() const { return format_; }
    VkExtent2D extent() const { return extent_; }
    const std::vector<VkImage>& images() const { return images_; }
    const std::vector<VkImageView>& views() const { return views_; }

private:
    VkSwapchainKHR handle_ = VK_NULL_HANDLE;
    VkFormat format_ = VK_FORMAT_UNDEFINED;
    VkExtent2D extent_{};
    std::vector<VkImage> images_;
    std::vector<VkImageView> views_;
};

} // namespace vkengine
