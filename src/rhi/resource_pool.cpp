#include "rhi/resource_pool.hpp"

#include "core/log.hpp"
#include "core/vk_context.hpp"
#include "core/vk_helpers.hpp"

#include <algorithm>

namespace vkengine
{

void ResourcePool::init(Context& ctx) { m_ctx = &ctx; }

void ResourcePool::destroy()
{
    if (!m_ctx)
        return;
    VkDevice device = m_ctx->device();
    for (Slot& slot : m_slots)
    {
        vkDestroyImageView(device, slot.view, nullptr);
        vkDestroyImage(device, slot.image, nullptr);
        vmaFreeMemory(m_ctx->allocator(), slot.allocation);
    }
    m_slots.clear();
}

void ResourcePool::reset()
{
    if (!m_ctx)
        return;
    vkDeviceWaitIdle(m_ctx->device());
    destroy();
}

uint32_t ResourcePool::acquire(const ImageDesc& desc, uint32_t frameIndex)
{
    for (size_t i = 0; i < m_slots.size(); ++i)
    {
        Slot& slot = m_slots[i];
        if (slot.desc == desc && (frameIndex - slot.frameLastUsed) >= kMaxFramesInFlight)
        {
            slot.frameLastUsed = frameIndex;
            ++m_hits;
            return static_cast<uint32_t>(i);
        }
    }
    ++m_misses;
    m_slots.push_back(createSlot(desc, frameIndex));
    return static_cast<uint32_t>(m_slots.size() - 1);
}

ResourcePool::Slot ResourcePool::createSlot(const ImageDesc& desc, uint32_t frameIndex)
{
    Slot slot;
    slot.desc = desc;
    slot.frameLastUsed = frameIndex;

    VkImageCreateInfo imageInfo = imageCI(desc.format, desc.extent, desc.usage, desc.samples, desc.mips, desc.layers);
    VmaAllocationCreateInfo allocInfo{};
    allocInfo.usage = VMA_MEMORY_USAGE_AUTO;
    VkResult result =
        vmaCreateImage(m_ctx->allocator(), &imageInfo, &allocInfo, &slot.image, &slot.allocation, nullptr);
    if (result != VK_SUCCESS)
    {
        spdlog::critical("vmaCreateImage failed: {}", static_cast<int>(result));
        std::abort();
    }

    VkImageViewCreateInfo viewInfo =
        imageViewCI(slot.image, desc.format, imageAspect(desc.format), VK_IMAGE_VIEW_TYPE_2D, desc.mips, desc.layers);
    vkCreateImageView(m_ctx->device(), &viewInfo, nullptr, &slot.view);
    return slot;
}

} // namespace vkengine
