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

    VkImageMemoryBarrier2 image_barrier(VkImage image, VkPipelineStageFlags2 srcStage, VkAccessFlags2 srcAccess,
                                        VkImageLayout oldLayout, VkPipelineStageFlags2 dstStage,
                                        VkAccessFlags2 dstAccess, VkImageLayout newLayout,
                                        VkImageSubresourceRange range)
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

    void emit_barriers(VkCommandBuffer cmd, const VkImageMemoryBarrier2* barriers, uint32_t count)
    {
        VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dep.imageMemoryBarrierCount = count;
        dep.pImageMemoryBarriers = barriers;
        vkCmdPipelineBarrier2(cmd, &dep);
    }

} // namespace

bool Texture::create_from_pixels(Context& ctx, const uint8_t* pixels, VkExtent2D dims, VkFormat format,
                                 bool generateMips)
{
    VkDevice device = ctx.device();
    extent_ = dims;
    mips_ = generateMips
        ? static_cast<uint32_t>(std::floor(std::log2(static_cast<double>(std::max(dims.width, dims.height))))) + 1
        : 1;
    const VkDeviceSize size = static_cast<VkDeviceSize>(dims.width) * dims.height * 4;

    VkImageCreateInfo image_info = image_ci(
        format, dims, VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        VK_SAMPLE_COUNT_1_BIT, mips_, 1);
    VmaAllocationCreateInfo image_alloc_info{};
    image_alloc_info.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    VK_CHECK(vmaCreateImage(ctx.allocator(), &image_info, &image_alloc_info, &image_, &allocation_, nullptr));

    VkBufferCreateInfo staging_info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    staging_info.size = size;
    staging_info.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    VkBuffer staging = VK_NULL_HANDLE;
    VmaAllocation staging_alloc = VK_NULL_HANDLE;
    VmaAllocationCreateInfo staging_alloc_info{};
    staging_alloc_info.usage = VMA_MEMORY_USAGE_AUTO;
    staging_alloc_info.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT;
    VK_CHECK(vmaCreateBuffer(ctx.allocator(), &staging_info, &staging_alloc_info, &staging, &staging_alloc, nullptr));

    void* mapped = nullptr;
    VK_CHECK(vmaMapMemory(ctx.allocator(), staging_alloc, &mapped));
    std::memcpy(mapped, pixels, size);
    vmaUnmapMemory(ctx.allocator(), staging_alloc);

    ctx.immediate_submit(
        [&](VkCommandBuffer cmd)
        {
            VkImageSubresourceRange mip0_range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            VkImageMemoryBarrier2 to_transfer =
                image_barrier(image_, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0, VK_IMAGE_LAYOUT_UNDEFINED,
                              VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                              VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, mip0_range);
            emit_barriers(cmd, &to_transfer, 1);

            VkBufferImageCopy region{};
            region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            region.imageExtent = {dims.width, dims.height, 1};
            vkCmdCopyBufferToImage(cmd, staging, image_, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

            if (mips_ > 1)
            {
                int32_t src_w = static_cast<int32_t>(dims.width);
                int32_t src_h = static_cast<int32_t>(dims.height);
                for (uint32_t m = 1; m < mips_; ++m)
                {
                    int32_t dst_w = std::max(1, src_w / 2);
                    int32_t dst_h = std::max(1, src_h / 2);

                    VkImageMemoryBarrier2 barriers[2] = {
                        image_barrier(image_, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                                      VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                                      VK_ACCESS_2_TRANSFER_READ_BIT, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                      {VK_IMAGE_ASPECT_COLOR_BIT, m - 1, 1, 0, 1}),
                        image_barrier(image_, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0, VK_IMAGE_LAYOUT_UNDEFINED,
                                      VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                                      VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, {VK_IMAGE_ASPECT_COLOR_BIT, m, 1, 0, 1})};
                    emit_barriers(cmd, barriers, 2);

                    VkImageBlit blit{};
                    blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m - 1, 0, 1};
                    blit.srcOffsets[1] = {src_w, src_h, 1};
                    blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m, 0, 1};
                    blit.dstOffsets[1] = {dst_w, dst_h, 1};
                    vkCmdBlitImage(cmd, image_, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, image_,
                                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_LINEAR);

                    src_w = dst_w;
                    src_h = dst_h;
                }

                VkImageMemoryBarrier2 final[2] = {
                    image_barrier(image_, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
                                  VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                                  VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                  {VK_IMAGE_ASPECT_COLOR_BIT, 0, mips_ - 1, 0, 1}),
                    image_barrier(image_, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                                  VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                                  VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                  {VK_IMAGE_ASPECT_COLOR_BIT, mips_ - 1, 1, 0, 1})};
                emit_barriers(cmd, final, 2);
            }
            else
            {
                VkImageMemoryBarrier2 to_shader_read = image_barrier(
                    image_, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                    VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, mip0_range);
                emit_barriers(cmd, &to_shader_read, 1);
            }
        });

    vmaDestroyBuffer(ctx.allocator(), staging, staging_alloc);

    VkImageViewCreateInfo view_info =
        image_view_ci(image_, format, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_VIEW_TYPE_2D, mips_, 1);
    VK_CHECK(vkCreateImageView(device, &view_info, nullptr, &view_));
    VkSamplerCreateInfo sampler_info =
        sampler_ci(VK_FILTER_LINEAR, VK_SAMPLER_ADDRESS_MODE_REPEAT, static_cast<float>(mips_), 16.0f);
    VK_CHECK(vkCreateSampler(device, &sampler_info, nullptr, &sampler_));
    return true;
}

bool Texture::load_from_file(Context& ctx, const std::string& path)
{
    int w = 0, h = 0, channels = 0;
    unsigned char* data = stbi_load(path.c_str(), &w, &h, &channels, 4);
    if (!data)
    {
        spdlog::error("stb_image failed to load '{}'", path);
        return false;
    }
    bool ok = create_from_pixels(ctx, data, {static_cast<uint32_t>(w), static_cast<uint32_t>(h)},
                                 VK_FORMAT_R8G8B8A8_UNORM, true);
    stbi_image_free(data);
    spdlog::info("Loaded texture '{}' ({}x{}, {} mips)", path, w, h, mips());
    return ok;
}

void Texture::destroy(Context& ctx)
{
    VkDevice device = ctx.device();
    if (sampler_)
    {
        vkDestroySampler(device, sampler_, nullptr);
        sampler_ = VK_NULL_HANDLE;
    }
    if (view_)
    {
        vkDestroyImageView(device, view_, nullptr);
        view_ = VK_NULL_HANDLE;
    }
    if (image_)
    {
        vkDestroyImage(device, image_, nullptr);
        vmaFreeMemory(ctx.allocator(), allocation_);
        image_ = VK_NULL_HANDLE;
    }
}

} // namespace vkengine
