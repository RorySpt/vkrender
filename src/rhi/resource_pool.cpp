#include "rhi/resource_pool.hpp"

#include "core/log.hpp"
#include "core/vk_context.hpp"
#include "core/vk_helpers.hpp"

#include <algorithm>

namespace vkengine
{

void ResourcePool::init(Context& ctx) { ctx_ = &ctx; }

void ResourcePool::destroy()
{
    if (!ctx_)
        return;
    VkDevice device = ctx_->device();
    for (Slot& slot : slots_)
    {
        vkDestroyImageView(device, slot.view, nullptr);
        vkDestroyImage(device, slot.image, nullptr);
        vmaFreeMemory(ctx_->allocator(), slot.allocation);
    }
    slots_.clear();
}

void ResourcePool::reset()
{
    if (!ctx_)
        return;
    vkDeviceWaitIdle(ctx_->device());
    destroy();
}

uint32_t ResourcePool::acquire(const ImageDesc& desc, uint32_t frame_index)
{
    for (size_t i = 0; i < slots_.size(); ++i)
    {
        Slot& slot = slots_[i];
        if (slot.desc == desc && (frame_index - slot.frame_last_used) >= kMaxFramesInFlight)
        {
            slot.frame_last_used = frame_index;
            ++hits_;
            return static_cast<uint32_t>(i);
        }
    }
    ++misses_;
    slots_.push_back(create_slot(desc, frame_index));
    return static_cast<uint32_t>(slots_.size() - 1);
}

ResourcePool::Slot ResourcePool::create_slot(const ImageDesc& desc, uint32_t frame_index)
{
    Slot slot;
    slot.desc = desc;
    slot.frame_last_used = frame_index;

    VkImageCreateInfo image_info = image_ci(desc.format, desc.extent, desc.usage, desc.samples, desc.mips, desc.layers);
    VmaAllocationCreateInfo alloc_info{};
    alloc_info.usage = VMA_MEMORY_USAGE_AUTO;
    VkResult result =
        vmaCreateImage(ctx_->allocator(), &image_info, &alloc_info, &slot.image, &slot.allocation, nullptr);
    if (result != VK_SUCCESS)
    {
        spdlog::critical("vmaCreateImage failed: {}", static_cast<int>(result));
        std::abort();
    }

    VkImageViewCreateInfo view_info =
        image_view_ci(slot.image, desc.format, image_aspect(desc.format), VK_IMAGE_VIEW_TYPE_2D, desc.mips, desc.layers);
    vkCreateImageView(ctx_->device(), &view_info, nullptr, &slot.view);
    return slot;
}

} // namespace vkengine
