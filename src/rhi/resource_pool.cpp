#include "rhi/resource_pool.hpp"

#include "core/log.hpp"
#include "core/vk_context.hpp"
#include "core/vk_helpers.hpp"
#include "rhi/frame_reuse.hpp"

#include <algorithm>
#include <cstdlib>

namespace vkengine
{

void ResourcePool::init(Context& ctx) { ctx_ = &ctx; }

void ResourcePool::destroy()
{
    if (!ctx_)
        return;
    for (Slot& slot : slots_)
        destroy_slot_objects(slot);
    slots_.clear();
    for (Block& block : blocks_)
    {
        if (block.allocation)
        {
            vmaFreeMemory(ctx_->allocator(), block.allocation);
            block = {};
        }
    }
}

void ResourcePool::destroy_slot_objects(Slot& slot)
{
    vkDestroyImageView(ctx_->device(), slot.view, nullptr);
    vkDestroyImage(ctx_->device(), slot.image, nullptr);
    if (!slot.aliased && slot.allocation)
        vmaFreeMemory(ctx_->allocator(), slot.allocation);
    slot.view = VK_NULL_HANDLE;
    slot.image = VK_NULL_HANDLE;
    slot.allocation = VK_NULL_HANDLE;
    slot.requirements = {};
    slot.requirements_known = false;
    slot.requires_dedicated = false;
    slot.prefers_dedicated = false;
    slot.bound = false;
    slot.offset = 0;
    slot.aliased = false;
}

void ResourcePool::reset_parity(uint32_t parity)
{
    for (Slot& slot : slots_)
    {
        if (slot.parity != parity)
            continue;
        destroy_slot_objects(slot);
        create_image(slot);
    }

    Block& block = blocks_[parity];
    if (block.allocation)
        vmaFreeMemory(ctx_->allocator(), block.allocation);
    block = {};
}

void ResourcePool::reset_frame(uint32_t frame_index)
{
    const uint32_t parity = frame_index % kMaxFramesInFlight;
    spdlog::info("Rebuilding transient resources for frame parity {} after alias schedule change", parity);
    reset_parity(parity);
}

void ResourcePool::reset()
{
    if (!ctx_)
        return;
    vkDeviceWaitIdle(ctx_->device());
    destroy();
}

void ResourcePool::ensure_block(uint32_t parity, const VkMemoryRequirements& requirements)
{
    if (requirements.size == 0)
        return;
    Block& block = blocks_[parity];
    if (block.allocation)
    {
        const bool size_ok = block.size >= requirements.size;
        const bool memory_type_ok = block.memory_type_index < 32 &&
            (requirements.memoryTypeBits & (uint32_t{1} << block.memory_type_index)) != 0;
        const bool alignment_ok = requirements.alignment == 0 || block.allocation_offset % requirements.alignment == 0;
        if (size_ok && memory_type_ok && alignment_ok)
            return;

        spdlog::info("Alias heap {} no longer fits the graph; rebuilding the retired frame parity", parity);
        reset_parity(parity);
    }

    // Allocate directly from the images' aggregate requirements. A throwaway
    // buffer is not sufficient here: its selected memory type is not
    // guaranteed to be compatible with color/depth images on every device.
    VmaAllocationCreateInfo alloc_info{};
    // AUTO modes require vmaCreateBuffer/Image so VMA can inspect the resource.
    // This is a raw allocation, so constrain it with memoryTypeBits above and
    // express device-local memory as a preference explicitly.
    alloc_info.usage = VMA_MEMORY_USAGE_UNKNOWN;
    alloc_info.preferredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    alloc_info.flags = VMA_ALLOCATION_CREATE_CAN_ALIAS_BIT;
    VmaAllocation alloc = VK_NULL_HANDLE;
    VmaAllocationInfo allocation_info{};
    VkResult result =
        vmaAllocateMemory(ctx_->allocator(), &requirements, &alloc_info, &alloc, &allocation_info);
    if (result != VK_SUCCESS)
    {
        spdlog::critical("vmaAllocateMemory for alias heap failed: {}", static_cast<int>(result));
        std::abort();
    }
    block.allocation = alloc;
    block.size = requirements.size;
    block.allocation_offset = allocation_info.offset;
    block.memory_type_index = allocation_info.memoryType;
    spdlog::info("Alias heap {} allocated ({} MB, memory type {})", parity, requirements.size / (1024 * 1024),
                 allocation_info.memoryType);
}

void ResourcePool::prepare_block(uint32_t frame_index, const VkMemoryRequirements& requirements)
{
    ensure_block(frame_index % kMaxFramesInFlight, requirements);
}

uint32_t ResourcePool::acquire(const ImageDesc& desc, uint32_t frame_index)
{
    for (size_t i = 0; i < slots_.size(); ++i)
    {
        Slot& slot = slots_[i];
        if (slot.desc == desc &&
            frame_slot_reusable(slot.parity, slot.frame_last_used, frame_index, kMaxFramesInFlight))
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

    create_image(slot);
    return slot;
}

void ResourcePool::create_image(Slot& slot)
{
    // The image is created without memory; the view is deferred to bind_slot().
    const ImageDesc& desc = slot.desc;
    VkImageCreateInfo image_info = image_ci(desc.format, desc.extent, desc.usage, desc.samples, desc.mips, desc.layers);
    image_info.flags |= VK_IMAGE_CREATE_ALIAS_BIT;
    slot.tiling = image_info.tiling;
    VK_CHECK(vkCreateImage(ctx_->device(), &image_info, nullptr, &slot.image));
}

VkMemoryRequirements ResourcePool::slot_requirements(uint32_t slot)
{
    Slot& s = slots_[slot];
    if (!s.requirements_known)
    {
        VkImageMemoryRequirementsInfo2 info{VK_STRUCTURE_TYPE_IMAGE_MEMORY_REQUIREMENTS_INFO_2};
        info.image = s.image;
        VkMemoryDedicatedRequirements dedicated{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS};
        VkMemoryRequirements2 requirements{VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2};
        requirements.pNext = &dedicated;
        vkGetImageMemoryRequirements2(ctx_->device(), &info, &requirements);
        s.requirements = requirements.memoryRequirements;
        s.requires_dedicated = dedicated.requiresDedicatedAllocation == VK_TRUE;
        s.prefers_dedicated = dedicated.prefersDedicatedAllocation == VK_TRUE;
        s.requirements_known = true;
    }
    return s.requirements;
}

bool ResourcePool::slot_requires_dedicated(uint32_t slot)
{
    slot_requirements(slot);
    return slots_[slot].requires_dedicated;
}

bool ResourcePool::slot_needs_isolated_memory(uint32_t slot)
{
    Slot& s = slots_[slot];
    // Vulkan forbids a linear-tiling image from sharing a bufferImageGranularity
    // page with a non-linear resource. The alias heap packs images at
    // requirement-grade alignment, which is finer than that granularity on most
    // devices, so a linear image placed there could share a page with a colour or
    // depth attachment. Every transient image this renderer creates is optimal
    // tiling (image_ci() hardcodes it), so today this is a guard rather than a
    // live fix - but it is the difference between "cannot happen" and "happens
    // silently if someone adds a linear transient".
    if (s.tiling != VK_IMAGE_TILING_LINEAR)
        return false;
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(ctx_->physical_device(), &props);
    return props.limits.bufferImageGranularity > 1;
}

void ResourcePool::bind_slot(uint32_t slot, VkDeviceSize offset)
{
    Slot& s = slots_[slot];
    if (s.bound)
        return;
    VkMemoryRequirements req = slot_requirements(slot);

    if (s.requires_dedicated || slot_needs_isolated_memory(slot))
    {
        VmaAllocationCreateInfo alloc_info{};
        alloc_info.flags = VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT;
        alloc_info.usage = VMA_MEMORY_USAGE_UNKNOWN;
        alloc_info.preferredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        VK_CHECK(vmaAllocateMemoryForImage(ctx_->allocator(), s.image, &alloc_info, &s.allocation, nullptr));
        VK_CHECK(vmaBindImageMemory(ctx_->allocator(), s.allocation, s.image));
        s.bound = true;
        s.offset = 0;
        s.aliased = false;
        spdlog::info("Transient image uses an isolated allocation ({} KB, tiling/dedicated constraint)",
                     req.size / 1024);
    }
    else
    {
        offset = (offset + req.alignment - 1) / req.alignment * req.alignment;

        Block& block = blocks_[s.parity];
        if (!block.allocation)
        {
            spdlog::critical("Alias heap {} not prepared before binding slot", s.parity);
            std::abort();
        }
        VK_CHECK(vmaBindImageMemory2(ctx_->allocator(), block.allocation, offset, s.image, nullptr));
        s.bound = true;
        s.offset = offset;
        s.aliased = true;
    }

    // Memory is bound now, so the image view can finally be created.
    VkImageViewCreateInfo view_info =
        image_view_ci(s.image, s.desc.format, image_aspect(s.desc.format), VK_IMAGE_VIEW_TYPE_2D, s.desc.mips,
                      s.desc.layers);
    VK_CHECK(vkCreateImageView(ctx_->device(), &view_info, nullptr, &s.view));
}

ResourcePoolStats ResourcePool::stats() const
{
    ResourcePoolStats result;
    result.slots = slots_.size();
    result.hits = hits_;
    result.misses = misses_;
    for (const Slot& slot : slots_)
    {
        if (!slot.requirements_known)
            continue;
        result.logical_image_bytes += slot.requirements.size;
        if (slot.requires_dedicated && slot.bound)
        {
            result.physical_bytes += slot.requirements.size;
            ++result.dedicated_slots;
        }
    }
    for (const Block& block : blocks_)
        result.physical_bytes += block.size;
    return result;
}

} // namespace vkengine
