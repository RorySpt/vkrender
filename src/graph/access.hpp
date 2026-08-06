#pragma once

#include "core/vk_types.hpp"

namespace vkengine
{

// How a pass touches a graph resource. The graph maps this to the precise
// layout / stage / access for barrier insertion.
enum class ResourceUsage
{
    ColorWrite, // color attachment (write)
    DepthWrite, // depth attachment (write)
    ShaderRead, // sampled in a shader (read)
    DepthRead, // depth image sampled as a shadow map (read)
    TransferWrite // vkCmdCopy* destination (write)
};

// Layout / stage / access triplet for a single resource use.
struct UsageSpec
{
    VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkPipelineStageFlags2 stage = 0;
    VkAccessFlags2 access = 0;
    bool is_write = false;
};

// Conservative-but-precise mapping from a high-level usage to the synchronization
// state it requires. All of our passes are graphics; stage masks are kept exact
// per usage rather than widening everything to ALL_GRAPHICS.
inline UsageSpec usage_spec(ResourceUsage usage)
{
    UsageSpec s;
    switch (usage)
    {
        case ResourceUsage::ColorWrite:
            s.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            s.stage = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
            s.access = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
            s.is_write = true;
            break;
        case ResourceUsage::DepthWrite:
            s.layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
            s.stage = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
            s.access = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
            s.is_write = true;
            break;
        case ResourceUsage::ShaderRead:
            s.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            s.stage = VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT;
            s.access = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
            s.is_write = false;
            break;
        case ResourceUsage::DepthRead:
            s.layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
            s.stage = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
            s.access = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
            s.is_write = false;
            break;
        case ResourceUsage::TransferWrite:
            s.layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            s.stage = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
            s.access = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            s.is_write = true;
            break;
        default:
            break;
    }
    return s;
}

} // namespace vkengine
