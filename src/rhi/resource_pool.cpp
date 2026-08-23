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
        if (!slot.aliased && slot.allocation)
        {
            // Aliased slots share the heap below; only plain slots own memory.
            vmaFreeMemory(ctx_->allocator(), slot.allocation);
        }
    }
    slots_.clear();
    for (Block& block : blocks_)
    {
        if (block.allocation)
        {
            vmaFreeMemory(ctx_->allocator(), block.allocation);
            block.allocation = VK_NULL_HANDLE;
            block.size = 0;
        }
    }
}

void ResourcePool::reset()
{
    if (!ctx_)
        return;
    vkDeviceWaitIdle(ctx_->device());
    destroy();
}

void ResourcePool::ensure_block(uint32_t parity, VkDeviceSize size)
{
    if (size == 0)
        return;
    Block& block = blocks_[parity];
    if (block.allocation && block.size >= size)
        return;
    if (block.allocation && block.size < size)
    {
        spdlog::critical("Alias heap {} needs to grow mid-run ({} -> {}); reset the pool first", parity, block.size,
                         size);
        std::abort();
    }

    // Allocate a raw heap via a throwaway buffer, then destroy the buffer and
    // keep the allocation. Images are bound into it with vmaBindImageMemory2.
    VkBufferCreateInfo buffer_info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    buffer_info.size = size;
    buffer_info.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT; // dummy; only allocates memory
    VmaAllocationCreateInfo alloc_info{};
    alloc_info.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    alloc_info.flags = VMA_ALLOCATION_CREATE_CAN_ALIAS_BIT;
    VkBuffer dummy = VK_NULL_HANDLE;
    VmaAllocation alloc = VK_NULL_HANDLE;
    VkResult result = vmaCreateBuffer(ctx_->allocator(), &buffer_info, &alloc_info, &dummy, &alloc, nullptr);
    if (result != VK_SUCCESS)
    {
        spdlog::critical("vmaCreateBuffer for alias heap failed: {}", static_cast<int>(result));
        std::abort();
    }
    vkDestroyBuffer(ctx_->device(), dummy, nullptr);
    block.allocation = alloc;
    block.size = size;
    spdlog::info("Alias heap {} allocated ({} MB)", parity, size / (1024 * 1024));
}

void ResourcePool::prepare_blocks(VkDeviceSize size)
{
    for (uint32_t p = 0; p < kMaxFramesInFlight; ++p)
        ensure_block(p, size);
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
    slot.parity = frame_index % kMaxFramesInFlight;

    // The image is created without memory; the view is deferred to bind_slot()
    // because vkCreateImageView requires bound memory.
    VkImageCreateInfo image_info = image_ci(desc.format, desc.extent, desc.usage, desc.samples, desc.mips, desc.layers);
    VkResult result = vkCreateImage(ctx_->device(), &image_info, nullptr, &slot.image);
    if (result != VK_SUCCESS)
    {
        spdlog::critical("vkCreateImage failed: {}", static_cast<int>(result));
        std::abort();
    }
    return slot;
}

VkMemoryRequirements ResourcePool::slot_requirements(uint32_t slot)
{
    Slot& s = slots_[slot];
    if (!s.requirements_known)
    {
        vkGetImageMemoryRequirements(ctx_->device(), s.image, &s.requirements);
        s.requirements_known = true;
    }
    return s.requirements;
}

void ResourcePool::bind_slot(uint32_t slot, VkDeviceSize offset)
{
    Slot& s = slots_[slot];
    if (s.bound)
        return;
    VkMemoryRequirements req = slot_requirements(slot);
    offset = (offset + req.alignment - 1) / req.alignment * req.alignment;

    Block& block = blocks_[s.parity];
    if (!block.allocation)
    {
        spdlog::critical("Alias heap {} not prepared before binding slot", s.parity);
        std::abort();
    }
    VkResult result = vmaBindImageMemory2(ctx_->allocator(), block.allocation, offset, s.image, nullptr);
    if (result != VK_SUCCESS)
    {
        spdlog::critical("vmaBindImageMemory2 failed: {}", static_cast<int>(result));
        std::abort();
    }
    s.bound = true;
    s.offset = offset;
    s.aliased = true;

    // Memory is bound now, so the image view can finally be created.
    VkImageViewCreateInfo view_info =
        image_view_ci(s.image, s.desc.format, image_aspect(s.desc.format), VK_IMAGE_VIEW_TYPE_2D, s.desc.mips,
                      s.desc.layers);
    vkCreateImageView(ctx_->device(), &view_info, nullptr, &s.view);
}

} // namespace vkengine
