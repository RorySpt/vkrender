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
    vkGetPhysicalDeviceSurfaceCapabilitiesKHR(ctx.physical_device(), ctx.surface(), &caps);

    uint32_t image_count = caps.minImageCount + 1;
    if (caps.maxImageCount > 0 && image_count > caps.maxImageCount)
    {
        image_count = caps.maxImageCount;
    }

    format_ = ctx.choose_surface_format().format;
    extent_ = ctx.choose_extent(width, height);
    if (extent_.width == 0 || extent_.height == 0)
    {
        // Surface has no area (window minimized); defer creation rather than abort.
        spdlog::warn("Swapchain creation deferred (extent {}x{})", extent_.width, extent_.height);
        return;
    }
    VkPresentModeKHR present_mode = ctx.choose_present_mode();

    VkSwapchainCreateInfoKHR create_info{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
    create_info.surface = ctx.surface();
    create_info.minImageCount = image_count;
    create_info.imageFormat = format_;
    create_info.imageColorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
    create_info.imageExtent = extent_;
    create_info.imageArrayLayers = 1;
    create_info.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    create_info.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    create_info.preTransform = caps.currentTransform;
    create_info.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    create_info.presentMode = present_mode;
    create_info.clipped = VK_TRUE;

    VkResult result = vkCreateSwapchainKHR(device, &create_info, nullptr, &handle_);
    if (result != VK_SUCCESS)
    {
        spdlog::critical("vkCreateSwapchainKHR failed: {}", static_cast<int>(result));
        std::abort();
    }

    uint32_t count = 0;
    vkGetSwapchainImagesKHR(device, handle_, &count, nullptr);
    images_.resize(count);
    vkGetSwapchainImagesKHR(device, handle_, &count, images_.data());

    views_.resize(images_.size());
    for (size_t i = 0; i < images_.size(); ++i)
    {
        VkImageViewCreateInfo view_info = image_view_ci(images_[i], format_, VK_IMAGE_ASPECT_COLOR_BIT);
        VK_CHECK(vkCreateImageView(device, &view_info, nullptr, &views_[i]));
        ctx.set_object_name(reinterpret_cast<uint64_t>(views_[i]), VK_OBJECT_TYPE_IMAGE_VIEW,
                          ("swapchain view " + std::to_string(i)).c_str());
    }

    spdlog::info("Swapchain created: {}x{}, {} images, format {}, present mode {}", extent_.width, extent_.height,
                 images_.size(), static_cast<int>(format_), static_cast<int>(present_mode));
}

void Swapchain::destroy(Context& ctx)
{
    VkDevice device = ctx.device();
    for (VkImageView view : views_)
    {
        vkDestroyImageView(device, view, nullptr);
    }
    views_.clear();
    images_.clear();
    if (handle_)
    {
        vkDestroySwapchainKHR(device, handle_, nullptr);
        handle_ = VK_NULL_HANDLE;
    }
}

} // namespace vkengine
