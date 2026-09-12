#pragma once

#include "backend/pipeline.hpp"
#include "core/frame_state.hpp"
#include "core/vk_helpers.hpp"

#include <array>
#include <vector>

namespace vkengine
{

// Helpers shared by the pass implementations.
//
// They used to live in an anonymous namespace inside passes.cpp, which was fine while every
// pass was in that one file. Splitting the scene into its forward and deferred halves made
// them needed from three files, and a second copy of a descriptor-write cache is exactly the
// kind of duplication that stays correct until one copy is edited.

// Inserts a single colour image layout transition. Used by passes that run several internal
// stages of their own (the SSAO blur, the bloom chain); the render graph only synchronizes
// *between* passes.
inline void transition_color_image(VkCommandBuffer cmd, VkImage image, VkImageLayout old_layout,
                                   VkImageLayout new_layout, VkPipelineStageFlags2 src_stage, VkAccessFlags2 src_access,
                                   VkPipelineStageFlags2 dst_stage, VkAccessFlags2 dst_access)
{
    VkImageMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    barrier.srcStageMask = src_stage;
    barrier.srcAccessMask = src_access;
    barrier.dstStageMask = dst_stage;
    barrier.dstAccessMask = dst_access;
    barrier.oldLayout = old_layout;
    barrier.newLayout = new_layout;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = image;
    barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.imageMemoryBarrierCount = 1;
    dep.pImageMemoryBarriers = &barrier;
    vkCmdPipelineBarrier2(cmd, &dep);
}

// Skips the descriptor write when the bound image views and layouts are unchanged since the
// last frame, which they are once the transient pool is warm. Every binding is a combined
// image sampler at binding index i, which is the layout the passes that use this declare.
//
// cached_views and cached_layouts must hold at least count entries and belong to the set
// being written: a cache shared between per-frame sets would let one slot's write suppress
// another's and leave that set never initialized.
inline void update_set_if_changed(VkDevice device, VkDescriptorSet set, const VkDescriptorImageInfo* infos,
                                  uint32_t count, VkImageView* cached_views, VkImageLayout* cached_layouts)
{
    bool changed = false;
    for (uint32_t i = 0; i < count; ++i)
    {
        if (cached_views[i] != infos[i].imageView || cached_layouts[i] != infos[i].imageLayout)
        {
            cached_views[i] = infos[i].imageView;
            cached_layouts[i] = infos[i].imageLayout;
            changed = true;
        }
    }
    if (!changed)
    {
        return;
    }
    std::vector<VkWriteDescriptorSet> writes(count);
    for (uint32_t i = 0; i < count; ++i)
    {
        writes[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        writes[i].dstSet = set;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        writes[i].pImageInfo = &infos[i];
    }
    vkUpdateDescriptorSets(device, count, writes.data(), 0, nullptr);
}

// One combined-image-sampler set per frame in flight, for the per-frame textures a pass
// reads that are not part of the shared scene set -- the ambient occlusion factor is the one
// in use. One set per slot, never shared: a set is written while the frames that used it
// before may still be executing, and the slot's fence is what retires them.
struct SingleSamplerSet
{
    VkDescriptorSetLayout layout = VK_NULL_HANDLE;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    std::array<VkDescriptorSet, kMaxFramesInFlight> sets{};

    void create(VkDevice device)
    {
        VkDescriptorSetLayoutBinding binding{};
        binding.binding = 0;
        binding.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        binding.descriptorCount = 1;
        binding.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;

        VkDescriptorSetLayoutCreateInfo layout_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        layout_ci.bindingCount = 1;
        layout_ci.pBindings = &binding;
        VK_CHECK(vkCreateDescriptorSetLayout(device, &layout_ci, nullptr, &layout));

        VkDescriptorPoolSize pool_size{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, kMaxFramesInFlight};
        VkDescriptorPoolCreateInfo pool_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        pool_ci.maxSets = kMaxFramesInFlight;
        pool_ci.poolSizeCount = 1;
        pool_ci.pPoolSizes = &pool_size;
        VK_CHECK(vkCreateDescriptorPool(device, &pool_ci, nullptr, &pool));

        std::array<VkDescriptorSetLayout, kMaxFramesInFlight> layouts{};
        layouts.fill(layout);
        VkDescriptorSetAllocateInfo alloc{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        alloc.descriptorPool = pool;
        alloc.descriptorSetCount = kMaxFramesInFlight;
        alloc.pSetLayouts = layouts.data();
        VK_CHECK(vkAllocateDescriptorSets(device, &alloc, sets.data()));
    }

    void destroy(VkDevice device)
    {
        if (pool != VK_NULL_HANDLE)
        {
            vkDestroyDescriptorPool(device, pool, nullptr);
            pool = VK_NULL_HANDLE;
        }
        if (layout != VK_NULL_HANDLE)
        {
            vkDestroyDescriptorSetLayout(device, layout, nullptr);
            layout = VK_NULL_HANDLE;
        }
    }
};

} // namespace vkengine
