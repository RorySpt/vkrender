#pragma once

#include "core/vk_types.hpp"
#include "graph/access.hpp"

#include <cstdint>

namespace vkengine
{

// Barrier *decisions*, separated from barrier emission.
//
// The render graph's insert_barriers() mixed two things: deciding whether a
// resource needs a barrier for a given use (pure logic over the tracked state)
// and recording the VkImageMemoryBarrier2/VkBufferMemoryBarrier2 (needs a command
// buffer). Only the first can be unit tested, and it is the part with the
// interesting cases - first touch, layout change, write-after-read, write-after-
// write, alias handoff. These functions are that decision, so `tests/` can cover
// it without a device.

// Tracked synchronization state of one image subresource (one mip of one layer).
struct ImageState
{
    VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkPipelineStageFlags2 stage = 0;
    VkAccessFlags2 access = 0;
    bool was_write = false;
};

// Tracked state of a buffer. Buffers have no layout, so the state is stage/access
// plus whether the previous use wrote.
struct BufferState
{
    VkPipelineStageFlags2 stage = 0;
    VkAccessFlags2 access = 0;
    bool was_write = false;
};

// What the graph must do for one use of an image subresource.
struct ImageBarrierDecision
{
    bool needed = false;
    VkPipelineStageFlags2 src_stage = 0;
    VkAccessFlags2 src_access = 0;
    VkImageLayout old_layout = VK_IMAGE_LAYOUT_UNDEFINED;
};

// Decides the barrier for a use described by `spec` against the tracked state.
//
// has_alias_predecessor is true when the physical memory backing this range was
// used by an earlier transient whose lifetime has ended: Vulkan then requires a
// memory dependency between the two lifetimes, which a plain layout transition
// from UNDEFINED does not provide.
inline ImageBarrierDecision decide_image_barrier(const ImageState& state, const UsageSpec& spec,
                                                 bool has_alias_predecessor)
{
    ImageBarrierDecision decision;

    if (state.layout == VK_IMAGE_LAYOUT_UNDEFINED)
    {
        // First touch of this subresource: contents are undefined, so only the
        // layout transition is required - except for an alias handoff, where the
        // previous lifetime's writes must be visible first.
        decision.needed = true;
        decision.old_layout = VK_IMAGE_LAYOUT_UNDEFINED;
        if (has_alias_predecessor)
        {
            decision.src_stage = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
            decision.src_access = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
        }
        else
        {
            decision.src_stage = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
            decision.src_access = 0;
        }
        return decision;
    }

    // Any layout change, any access change, and every write (write-after-write and
    // read-after-write) needs a barrier.
    if (state.layout != spec.layout || state.access != spec.access || state.was_write || spec.is_write)
    {
        decision.needed = true;
        decision.old_layout = state.layout;
        decision.src_stage = state.stage;
        decision.src_access = state.access;
    }
    return decision;
}

// Decides the barrier for a use of a buffer. Buffers carry no layout, so a
// dependency is required whenever the stage or access changes, or when either the
// previous or the current use writes.
inline bool decide_buffer_barrier(const BufferState& state, const UsageSpec& spec)
{
    // Nothing has touched it yet: there is no earlier access to order against.
    if (state.stage == 0 && state.access == 0 && !state.was_write)
        return false;
    return state.stage != spec.stage || state.access != spec.access || state.was_write || spec.is_write;
}

// Applies a completed use to the tracked state.
inline void apply_image_use(ImageState& state, const UsageSpec& spec)
{
    state.layout = spec.layout;
    state.stage = spec.stage;
    state.access = spec.access;
    state.was_write = spec.is_write;
}

inline void apply_buffer_use(BufferState& state, const UsageSpec& spec)
{
    state.stage = spec.stage;
    state.access = spec.access;
    state.was_write = spec.is_write;
}

} // namespace vkengine
