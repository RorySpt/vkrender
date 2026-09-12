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
    ShaderWrite, // storage image written by a compute shader (imageStore)
    TransferWrite // vkCmdCopy* destination (write)
};

// How a pass touches a graph-tracked buffer. Buffers have no layout; only the
// pipeline stage + access mask matter for the barrier.
enum class BufferUsage
{
    StorageRead,   // SSBO read in a shader
    StorageWrite,  // SSBO written by a shader
    IndirectRead,  // read by an indirect draw (command and/or count buffer)
    TransferWrite  // vkCmdFillBuffer / vkCmdCopy* destination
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
            // Compute is included, like StorageRead for buffers: a sampled image is read
            // by the cull and Hi-Z passes as well as by fragment shaders, and a barrier
            // that only named the graphics stages would not order a compute read after
            // the write that produced it (within one frame; across frames the frame fence
            // does it, which is why the omission stayed invisible).
            s.stage = VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            s.access = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
            s.is_write = false;
            break;
        case ResourceUsage::DepthRead:
            s.layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
            // Compute is included for the same reason as ShaderRead above: the Hi-Z build
            // and validation passes read depth images from compute shaders, and a barrier
            // that waited only for the fragment stage would not order those reads after the
            // attachment write that produced the depth.
            s.stage = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            s.access = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
            s.is_write = false;
            break;
        case ResourceUsage::ShaderWrite:
            // Storage images are used in the general layout, which is the only layout
            // imageLoad/imageStore are allowed in.
            s.layout = VK_IMAGE_LAYOUT_GENERAL;
            s.stage = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            s.access = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            s.is_write = true;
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

// Stage / access mapping for buffer uses. StorageRead is kept intentionally
// wide (all graphics + compute) so that a chain of shader reads across passes
// (compute cull -> vertex shadow/scene -> fragment lighting) needs no barrier
// between pure readers; only a preceding write forces one.
inline UsageSpec usage_spec_buffer(BufferUsage usage)
{
    UsageSpec s;
    switch (usage)
    {
        case BufferUsage::StorageRead:
            s.stage = VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            s.access = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
            s.is_write = false;
            break;
        case BufferUsage::StorageWrite:
            s.stage = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            s.access = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            s.is_write = true;
            break;
        case BufferUsage::IndirectRead:
            s.stage = VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;
            s.access = VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT;
            s.is_write = false;
            break;
        case BufferUsage::TransferWrite:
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
