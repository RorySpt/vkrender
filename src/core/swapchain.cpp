#include "core/swapchain.hpp"

#include "core/log.hpp"
#include "core/vk_context.hpp"
#include "core/vk_helpers.hpp"

#include <algorithm>

namespace vkengine
{

void Swapchain::create(Context& ctx, uint32_t width, uint32_t height)
{
    VkDevice device = ctx.device();

    VkSurfaceCapabilitiesKHR caps{};
    vkGetPhysicalDeviceSurfaceCapabilitiesKHR(ctx.physicalDevice(), ctx.surface(), &caps);

    uint32_t imageCount = caps.minImageCount + 1;
    if (caps.maxImageCount > 0 && imageCount > caps.maxImageCount)
    {
        imageCount = caps.maxImageCount;
    }

    m_format = ctx.chooseSurfaceFormat().format;
    m_extent = ctx.chooseExtent(width, height);
    if (m_extent.width == 0 || m_extent.height == 0)
    {
        // Surface has no area (window minimized); defer creation rather than abort.
        spdlog::warn("Swapchain creation deferred (extent {}x{})", m_extent.width, m_extent.height);
        return;
    }
    VkPresentModeKHR presentMode = ctx.choosePresentMode();

    VkSwapchainCreateInfoKHR createInfo{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
    createInfo.surface = ctx.surface();
    createInfo.minImageCount = imageCount;
    createInfo.imageFormat = m_format;
    createInfo.imageColorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
    createInfo.imageExtent = m_extent;
    createInfo.imageArrayLayers = 1;
    createInfo.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    createInfo.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    createInfo.preTransform = caps.currentTransform;
    createInfo.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    createInfo.presentMode = presentMode;
    createInfo.clipped = VK_TRUE;

    VkResult result = vkCreateSwapchainKHR(device, &createInfo, nullptr, &m_handle);
    if (result != VK_SUCCESS)
    {
        spdlog::critical("vkCreateSwapchainKHR failed: {}", static_cast<int>(result));
        std::abort();
    }

    uint32_t count = 0;
    vkGetSwapchainImagesKHR(device, m_handle, &count, nullptr);
    m_images.resize(count);
    vkGetSwapchainImagesKHR(device, m_handle, &count, m_images.data());

    m_views.resize(m_images.size());
    for (size_t i = 0; i < m_images.size(); ++i)
    {
        VkImageViewCreateInfo viewInfo = imageViewCI(m_images[i], m_format, VK_IMAGE_ASPECT_COLOR_BIT);
        vkCreateImageView(device, &viewInfo, nullptr, &m_views[i]);
        ctx.setObjectName(reinterpret_cast<uint64_t>(m_views[i]), VK_OBJECT_TYPE_IMAGE_VIEW,
                          ("swapchain view " + std::to_string(i)).c_str());
    }

    spdlog::info("Swapchain created: {}x{}, {} images, format {}, present mode {}", m_extent.width, m_extent.height,
                 m_images.size(), static_cast<int>(m_format), static_cast<int>(presentMode));
}

void Swapchain::destroy(Context& ctx)
{
    VkDevice device = ctx.device();
    for (VkImageView view : m_views)
    {
        vkDestroyImageView(device, view, nullptr);
    }
    m_views.clear();
    m_images.clear();
    if (m_handle)
    {
        vkDestroySwapchainKHR(device, m_handle, nullptr);
        m_handle = VK_NULL_HANDLE;
    }
}

} // namespace vkengine
