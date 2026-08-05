#pragma once

#include "core/vk_types.hpp"

#include <vector>

namespace vkengine
{

class Context;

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
class ResourcePool
{
public:
    void init(Context& ctx);
    void destroy();
    void reset(); // wait idle and free every slot

    // Returns a slot index for an image matching desc. frameIndex must be
    // monotonically increasing.
    uint32_t acquire(const ImageDesc& desc, uint32_t frameIndex);

    VkImage image(uint32_t slot) const { return m_slots[slot].image; }
    VkImageView view(uint32_t slot) const { return m_slots[slot].view; }
    size_t size() const { return m_slots.size(); }

    uint64_t hits() const { return m_hits; }
    uint64_t misses() const { return m_misses; }

private:
    struct Slot
    {
        ImageDesc desc;
        VkImage image = VK_NULL_HANDLE;
        VkImageView view = VK_NULL_HANDLE;
        VmaAllocation allocation = VK_NULL_HANDLE;
        uint32_t frameLastUsed = 0;
    };
    Slot createSlot(const ImageDesc& desc, uint32_t frameIndex);

    Context* m_ctx = nullptr;
    std::vector<Slot> m_slots;
    uint64_t m_hits = 0;
    uint64_t m_misses = 0;
};

} // namespace vkengine
