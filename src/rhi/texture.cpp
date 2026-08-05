#include "rhi/texture.hpp"

#include "core/log.hpp"
#include "core/vk_context.hpp"
#include "core/vk_helpers.hpp"

#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>

#include <algorithm>
#include <cmath>
#include <cstring>

namespace vkengine
{

namespace
{

    VkImageMemoryBarrier2 imageBarrier(VkImage image, VkPipelineStageFlags2 srcStage, VkAccessFlags2 srcAccess,
                                       VkImageLayout oldLayout, VkPipelineStageFlags2 dstStage,
                                       VkAccessFlags2 dstAccess, VkImageLayout newLayout, VkImageSubresourceRange range)
    {
        VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
        b.srcStageMask = srcStage;
        b.srcAccessMask = srcAccess;
        b.dstStageMask = dstStage;
        b.dstAccessMask = dstAccess;
        b.oldLayout = oldLayout;
        b.newLayout = newLayout;
        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = image;
        b.subresourceRange = range;
        return b;
    }

    void emitBarriers(VkCommandBuffer cmd, const VkImageMemoryBarrier2* barriers, uint32_t count)
    {
        VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dep.imageMemoryBarrierCount = count;
        dep.pImageMemoryBarriers = barriers;
        vkCmdPipelineBarrier2(cmd, &dep);
    }

} // namespace

bool Texture::createFromPixels(Context& ctx, const uint8_t* pixels, VkExtent2D dims, VkFormat format, bool generateMips)
{
    VkDevice device = ctx.device();
    m_extent = dims;
    m_mips = generateMips
        ? static_cast<uint32_t>(std::floor(std::log2(static_cast<double>(std::max(dims.width, dims.height))))) + 1
        : 1;
    const VkDeviceSize size = static_cast<VkDeviceSize>(dims.width) * dims.height * 4;

    VkImageCreateInfo imageInfo = imageCI(
        format, dims, VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        VK_SAMPLE_COUNT_1_BIT, m_mips, 1);
    VmaAllocationCreateInfo imageAllocInfo{};
    imageAllocInfo.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    vmaCreateImage(ctx.allocator(), &imageInfo, &imageAllocInfo, &m_image, &m_allocation, nullptr);

    VkBufferCreateInfo stagingInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    stagingInfo.size = size;
    stagingInfo.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    VkBuffer staging = VK_NULL_HANDLE;
    VmaAllocation stagingAlloc = VK_NULL_HANDLE;
    VmaAllocationCreateInfo stagingAllocInfo{};
    stagingAllocInfo.usage = VMA_MEMORY_USAGE_AUTO;
    stagingAllocInfo.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT;
    vmaCreateBuffer(ctx.allocator(), &stagingInfo, &stagingAllocInfo, &staging, &stagingAlloc, nullptr);

    void* mapped = nullptr;
    vmaMapMemory(ctx.allocator(), stagingAlloc, &mapped);
    std::memcpy(mapped, pixels, size);
    vmaUnmapMemory(ctx.allocator(), stagingAlloc);

    ctx.immediateSubmit(
        [&](VkCommandBuffer cmd)
        {
            VkImageSubresourceRange mip0Range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            VkImageMemoryBarrier2 toTransfer =
                imageBarrier(m_image, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0, VK_IMAGE_LAYOUT_UNDEFINED,
                             VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                             VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, mip0Range);
            emitBarriers(cmd, &toTransfer, 1);

            VkBufferImageCopy region{};
            region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            region.imageExtent = {dims.width, dims.height, 1};
            vkCmdCopyBufferToImage(cmd, staging, m_image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

            if (m_mips > 1)
            {
                int32_t srcW = static_cast<int32_t>(dims.width);
                int32_t srcH = static_cast<int32_t>(dims.height);
                for (uint32_t m = 1; m < m_mips; ++m)
                {
                    int32_t dstW = std::max(1, srcW / 2);
                    int32_t dstH = std::max(1, srcH / 2);

                    VkImageMemoryBarrier2 barriers[2] = {
                        imageBarrier(m_image, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                                     VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                                     VK_ACCESS_2_TRANSFER_READ_BIT, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                     {VK_IMAGE_ASPECT_COLOR_BIT, m - 1, 1, 0, 1}),
                        imageBarrier(m_image, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0, VK_IMAGE_LAYOUT_UNDEFINED,
                                     VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                                     VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, {VK_IMAGE_ASPECT_COLOR_BIT, m, 1, 0, 1})};
                    emitBarriers(cmd, barriers, 2);

                    VkImageBlit blit{};
                    blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m - 1, 0, 1};
                    blit.srcOffsets[1] = {srcW, srcH, 1};
                    blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m, 0, 1};
                    blit.dstOffsets[1] = {dstW, dstH, 1};
                    vkCmdBlitImage(cmd, m_image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, m_image,
                                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_LINEAR);

                    srcW = dstW;
                    srcH = dstH;
                }

                VkImageMemoryBarrier2 final[2] = {
                    imageBarrier(m_image, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
                                 VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                                 VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                 {VK_IMAGE_ASPECT_COLOR_BIT, 0, m_mips - 1, 0, 1}),
                    imageBarrier(m_image, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                                 VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                                 VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                 {VK_IMAGE_ASPECT_COLOR_BIT, m_mips - 1, 1, 0, 1})};
                emitBarriers(cmd, final, 2);
            }
            else
            {
                VkImageMemoryBarrier2 toShaderRead = imageBarrier(
                    m_image, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                    VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, mip0Range);
                emitBarriers(cmd, &toShaderRead, 1);
            }
        });

    vmaDestroyBuffer(ctx.allocator(), staging, stagingAlloc);

    VkImageViewCreateInfo viewInfo =
        imageViewCI(m_image, format, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_VIEW_TYPE_2D, m_mips, 1);
    vkCreateImageView(device, &viewInfo, nullptr, &m_view);
    VkSamplerCreateInfo samplerInfo =
        samplerCI(VK_FILTER_LINEAR, VK_SAMPLER_ADDRESS_MODE_REPEAT, static_cast<float>(m_mips), 16.0f);
    vkCreateSampler(device, &samplerInfo, nullptr, &m_sampler);
    return true;
}

bool Texture::loadFromFile(Context& ctx, const std::string& path)
{
    int w = 0, h = 0, channels = 0;
    unsigned char* data = stbi_load(path.c_str(), &w, &h, &channels, 4);
    if (!data)
    {
        spdlog::error("stb_image failed to load '{}'", path);
        return false;
    }
    bool ok = createFromPixels(ctx, data, {static_cast<uint32_t>(w), static_cast<uint32_t>(h)},
                               VK_FORMAT_R8G8B8A8_UNORM, true);
    stbi_image_free(data);
    spdlog::info("Loaded texture '{}' ({}x{}, {} mips)", path, w, h, mips());
    return ok;
}

void Texture::destroy(Context& ctx)
{
    VkDevice device = ctx.device();
    if (m_sampler)
    {
        vkDestroySampler(device, m_sampler, nullptr);
        m_sampler = VK_NULL_HANDLE;
    }
    if (m_view)
    {
        vkDestroyImageView(device, m_view, nullptr);
        m_view = VK_NULL_HANDLE;
    }
    if (m_image)
    {
        vkDestroyImage(device, m_image, nullptr);
        vmaFreeMemory(ctx.allocator(), m_allocation);
        m_image = VK_NULL_HANDLE;
    }
}

} // namespace vkengine
