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

    VkSwapchainKHR handle() const { return m_handle; }
    VkFormat format() const { return m_format; }
    VkExtent2D extent() const { return m_extent; }
    const std::vector<VkImage>& images() const { return m_images; }
    const std::vector<VkImageView>& views() const { return m_views; }

private:
    VkSwapchainKHR m_handle = VK_NULL_HANDLE;
    VkFormat m_format = VK_FORMAT_UNDEFINED;
    VkExtent2D m_extent{};
    std::vector<VkImage> m_images;
    std::vector<VkImageView> m_views;
};

} // namespace vkengine
