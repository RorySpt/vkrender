#pragma once

#include "core/vk_types.hpp"

#include <array>
#include <vector>

namespace vkengine
{

class Context;

struct ResourcePoolStats
{
    size_t slots = 0;
    size_t dedicated_slots = 0;
    VkDeviceSize logical_image_bytes = 0;
    VkDeviceSize physical_bytes = 0;
    uint64_t hits = 0;
    uint64_t misses = 0;
};

// Descriptor of a transient 2D image. Two descriptors are equal when the image
// can be reused (same format / size / usage / samples / mips / layers).
struct ImageDesc
{
    VkFormat format = VK_FORMAT_UNDEFINED;
    VkExtent2D extent{};
    VkImageUsageFlags usage = 0;
    VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT;
    uint32_t mips = 1;
    uint32_t layers = 1;

    bool operator==(const ImageDesc& o) const
    {
        return format == o.format && extent.width == o.extent.width && extent.height == o.extent.height &&
            usage == o.usage && samples == o.samples && mips == o.mips && layers == o.layers;
    }
};

// Frame-aware cache of transient images (depth/color attachments, intermediates).
// Slots are reused across frames once old frames have retired; the pool only
// grows and is reset wholesale on swapchain recreation / shutdown.
//
// Transient images are additionally placed into per-frame-in-flight alias heaps:
// the render graph computes per-image lifetimes, packs non-overlapping images
// onto shared offsets and binds them into the heaps, so images that never live
// at the same time share physical memory.
class ResourcePool
{
public:
    void init(Context& ctx);
    void destroy();
    void reset(); // wait idle and free every slot and alias heap

    // Makes sure the current frame-parity heap satisfies the aggregate memory
    // requirements. The caller has already waited for this parity's frame
    // fence, so an incompatible heap may be rebuilt safely.
    void prepare_block(uint32_t frame_index, const VkMemoryRequirements& requirements);

    // Recreates images and the alias heap for the current frame parity while
    // retaining cache slots/descriptors. Used when an updated graph changes
    // alias offsets; only call after waiting for that parity's frame fence.
    void reset_frame(uint32_t frame_index);

    // Returns a slot index for an image matching desc. frame_index must be
    // monotonically increasing. On a miss the slot's VkImage is created without
    // memory; call bind_slot() afterwards to give it memory.
    uint32_t acquire(const ImageDesc& desc, uint32_t frame_index);

    // Exact memory requirements of a slot's image (queried once, cached).
    VkMemoryRequirements slot_requirements(uint32_t slot);
    bool slot_requires_dedicated(uint32_t slot);
    // True when the image must NOT be packed into the alias heap because it
    // cannot legally share a bufferImageGranularity page with its neighbours.
    // The graph consults this before placing transients.
    bool slot_needs_isolated_memory(uint32_t slot);

    // Binds a slot's image into its frame-parity alias heap at the given offset.
    // Only valid for slots that have not been bound yet.
    void bind_slot(uint32_t slot, VkDeviceSize offset);

    bool slot_bound(uint32_t slot) const { return slots_[slot].bound; }
    VkDeviceSize slot_offset(uint32_t slot) const { return slots_[slot].offset; }

    VkImage image(uint32_t slot) const { return slots_[slot].image; }
    VkImageView view(uint32_t slot) const { return slots_[slot].view; }
    size_t size() const { return slots_.size(); }

    uint64_t hits() const { return hits_; }
    uint64_t misses() const { return misses_; }
    ResourcePoolStats stats() const;

private:
    struct Slot
    {
        ImageDesc desc;
        VkImage image = VK_NULL_HANDLE;
        VkImageView view = VK_NULL_HANDLE;
        VmaAllocation allocation = VK_NULL_HANDLE; // owned memory (isolated path only)
        uint32_t frame_last_used = 0;
        uint32_t parity = 0;
        VkMemoryRequirements requirements{};
        // Tiling the image was created with. The pool only ever creates optimal
        // tiling, so this stays VK_IMAGE_TILING_OPTIMAL; it exists so the alias
        // packer cannot silently place a linear image into a heap that shares
        // bufferImageGranularity pages with optimal-tiling attachments.
        VkImageTiling tiling = VK_IMAGE_TILING_OPTIMAL;
        bool requirements_known = false;
        bool requires_dedicated = false;
        bool prefers_dedicated = false;
        bool bound = false; // memory bound into the alias heap
        VkDeviceSize offset = 0;
        bool aliased = false;
    };

    struct Block
    {
        VmaAllocation allocation = VK_NULL_HANDLE;
        VkDeviceSize size = 0;
        VkDeviceSize allocation_offset = 0;
        uint32_t memory_type_index = UINT32_MAX;
    };

    Slot create_slot(const ImageDesc& desc, uint32_t frame_index);
    void create_image(Slot& slot);
    void destroy_slot_objects(Slot& slot);
    void reset_parity(uint32_t parity);
    void ensure_block(uint32_t parity, const VkMemoryRequirements& requirements);

    Context* ctx_ = nullptr;
    std::vector<Slot> slots_;
    std::array<Block, kMaxFramesInFlight> blocks_{};
    uint64_t hits_ = 0;
    uint64_t misses_ = 0;
};

} // namespace vkengine
