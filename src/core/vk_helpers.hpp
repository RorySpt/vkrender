#pragma once

#include "core/log.hpp"
#include "core/vk_types.hpp"

#include <cstddef>
#include <cstdlib>

namespace vkengine
{

inline void check_vk_result(VkResult result, const char* expression, const char* file, int line)
{
    if (result == VK_SUCCESS)
        return;
    spdlog::critical("{} failed with VkResult {} at {}:{}", expression, static_cast<int>(result), file, line);
    std::abort();
}

#define VK_CHECK(expression) ::vkengine::check_vk_result((expression), #expression, __FILE__, __LINE__)

// Returns the aspect mask appropriate for a format's usage as an attachment.
inline VkImageAspectFlags image_aspect(VkFormat format)
{
    switch (format)
    {
        case VK_FORMAT_D16_UNORM:
        case VK_FORMAT_D32_SFLOAT:
        case VK_FORMAT_D16_UNORM_S8_UINT:
        case VK_FORMAT_D24_UNORM_S8_UINT:
        case VK_FORMAT_D32_SFLOAT_S8_UINT:
            return VK_IMAGE_ASPECT_DEPTH_BIT;
        case VK_FORMAT_S8_UINT:
            return VK_IMAGE_ASPECT_STENCIL_BIT;
        default:
            return VK_IMAGE_ASPECT_COLOR_BIT;
    }
}

inline VkCommandPoolCreateInfo cmd_pool_ci(uint32_t queue_family, VkCommandPoolCreateFlags flags = 0)
{
    VkCommandPoolCreateInfo ci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    ci.flags = flags;
    ci.queueFamilyIndex = queue_family;
    return ci;
}

inline VkCommandBufferAllocateInfo cmd_buffer_aci(VkCommandPool pool, uint32_t count = 1)
{
    VkCommandBufferAllocateInfo ci{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    ci.commandPool = pool;
    ci.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ci.commandBufferCount = count;
    return ci;
}

inline VkPipelineShaderStageCreateInfo shader_stage_ci(VkShaderStageFlagBits stage, VkShaderModule module)
{
    VkPipelineShaderStageCreateInfo ci{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    ci.stage = stage;
    ci.module = module;
    ci.pName = "main";
    return ci;
}

inline VkPipelineInputAssemblyStateCreateInfo input_assembly_ci(
    VkPrimitiveTopology topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST)
{
    VkPipelineInputAssemblyStateCreateInfo ci{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    ci.topology = topology;
    return ci;
}

inline VkPipelineViewportStateCreateInfo viewport_state_ci(uint32_t viewportCount = 1)
{
    VkPipelineViewportStateCreateInfo ci{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    ci.viewportCount = viewportCount;
    ci.scissorCount = viewportCount;
    return ci;
}

inline VkPipelineRasterizationStateCreateInfo raster_ci(VkCullModeFlags cullMode = VK_CULL_MODE_BACK_BIT)
{
    VkPipelineRasterizationStateCreateInfo ci{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    ci.depthClampEnable = VK_FALSE;
    ci.rasterizerDiscardEnable = VK_FALSE;
    ci.polygonMode = VK_POLYGON_MODE_FILL;
    ci.cullMode = cullMode;
    ci.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    ci.depthBiasEnable = VK_FALSE;
    ci.lineWidth = 1.0f;
    return ci;
}

inline VkPipelineMultisampleStateCreateInfo multisample_ci(VkSampleCountFlagBits samples)
{
    VkPipelineMultisampleStateCreateInfo ci{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    ci.rasterizationSamples = samples;
    ci.minSampleShading = 1.0f;
    return ci;
}

inline VkPipelineDepthStencilStateCreateInfo depth_stencil_ci(bool enable = true)
{
    VkPipelineDepthStencilStateCreateInfo ci{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    ci.depthTestEnable = enable ? VK_TRUE : VK_FALSE;
    ci.depthWriteEnable = enable ? VK_TRUE : VK_FALSE;
    ci.depthCompareOp = VK_COMPARE_OP_LESS;
    ci.depthBoundsTestEnable = VK_FALSE;
    ci.stencilTestEnable = VK_FALSE;
    ci.minDepthBounds = 0.0f;
    ci.maxDepthBounds = 1.0f;
    return ci;
}

inline VkPipelineColorBlendAttachmentState color_blend_attachment_ci()
{
    VkPipelineColorBlendAttachmentState s{};
    s.blendEnable = VK_FALSE;
    s.colorWriteMask =
        VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    return s;
}

inline VkPipelineColorBlendStateCreateInfo color_blend_ci(const VkPipelineColorBlendAttachmentState& attachment)
{
    VkPipelineColorBlendStateCreateInfo ci{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    ci.logicOpEnable = VK_FALSE;
    ci.logicOp = VK_LOGIC_OP_COPY;
    ci.attachmentCount = 1;
    ci.pAttachments = &attachment;
    return ci;
}

inline constexpr VkDynamicState kDynamicStates[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};

inline VkPipelineDynamicStateCreateInfo dynamic_state_ci()
{
    VkPipelineDynamicStateCreateInfo ci{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    ci.dynamicStateCount = 2;
    ci.pDynamicStates = kDynamicStates;
    return ci;
}

inline void set_viewport_and_scissor(VkCommandBuffer cmd, VkExtent2D extent)
{
    VkViewport viewport{0.0f, 0.0f, static_cast<float>(extent.width), static_cast<float>(extent.height), 0.0f, 1.0f};
    vkCmdSetViewport(cmd, 0, 1, &viewport);
    VkRect2D scissor{{0, 0}, extent};
    vkCmdSetScissor(cmd, 0, 1, &scissor);
}

inline VkImageCreateInfo image_ci(VkFormat format, VkExtent2D extent, VkImageUsageFlags usage,
                                  VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT, uint32_t mips = 1,
                                  uint32_t layers = 1)
{
    VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ci.imageType = VK_IMAGE_TYPE_2D;
    ci.format = format;
    ci.extent = {extent.width, extent.height, 1};
    ci.mipLevels = mips;
    ci.arrayLayers = layers;
    ci.samples = samples;
    ci.tiling = VK_IMAGE_TILING_OPTIMAL;
    ci.usage = usage;
    ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    return ci;
}

inline VkImageViewCreateInfo image_view_ci(VkImage image, VkFormat format, VkImageAspectFlags aspect,
                                           VkImageViewType type = VK_IMAGE_VIEW_TYPE_2D, uint32_t mips = 1,
                                           uint32_t layers = 1)
{
    VkImageViewCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    ci.image = image;
    ci.viewType = type;
    ci.format = format;
    ci.subresourceRange = {aspect, 0, mips, 0, layers};
    return ci;
}

inline VkSamplerCreateInfo sampler_ci(VkFilter magFilter = VK_FILTER_LINEAR,
                                      VkSamplerAddressMode addressMode = VK_SAMPLER_ADDRESS_MODE_REPEAT,
                                      float maxLod = 1.0f, float maxAnisotropy = 1.0f)
{
    VkSamplerCreateInfo ci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    ci.magFilter = magFilter;
    ci.minFilter = magFilter;
    ci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    ci.addressModeU = addressMode;
    ci.addressModeV = addressMode;
    ci.addressModeW = addressMode;
    ci.anisotropyEnable = maxAnisotropy > 1.0f ? VK_TRUE : VK_FALSE;
    ci.maxAnisotropy = maxAnisotropy;
    ci.compareEnable = VK_FALSE;
    ci.minLod = 0.0f;
    ci.maxLod = maxLod;
    return ci;
}

inline VkPipelineLayoutCreateInfo pipeline_layout_ci(const VkDescriptorSetLayout* set_layouts, uint32_t setCount,
                                                     const VkPushConstantRange* pushConstants, uint32_t pcCount)
{
    VkPipelineLayoutCreateInfo ci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    ci.setLayoutCount = setCount;
    ci.pSetLayouts = set_layouts;
    ci.pushConstantRangeCount = pcCount;
    ci.pPushConstantRanges = pushConstants;
    return ci;
}

inline VkDescriptorSetLayoutBinding desc_set_layout_binding(uint32_t binding, VkDescriptorType type,
                                                            VkShaderStageFlags stage, uint32_t descriptorCount = 1)
{
    VkDescriptorSetLayoutBinding b{};
    b.binding = binding;
    b.descriptorType = type;
    b.descriptorCount = descriptorCount;
    b.stageFlags = stage;
    return b;
}

inline VkRenderingAttachmentInfo rendering_attachment(VkImageView view, VkImageLayout layout, VkAttachmentLoadOp loadOp,
                                                      VkAttachmentStoreOp storeOp, VkClearValue clear)
{
    VkRenderingAttachmentInfo r{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    r.imageView = view;
    r.imageLayout = layout;
    r.loadOp = loadOp;
    r.storeOp = storeOp;
    r.clearValue = clear;
    return r;
}

inline VkRenderingInfo rendering_ci(VkExtent2D extent, VkRenderingAttachmentInfo* colorAttachments, uint32_t colorCount,
                                    VkRenderingAttachmentInfo* depthAttachment = nullptr)
{
    VkRenderingInfo r{VK_STRUCTURE_TYPE_RENDERING_INFO};
    r.renderArea = {{0, 0}, extent};
    r.layerCount = 1;
    r.colorAttachmentCount = colorCount;
    r.pColorAttachments = colorAttachments;
    r.pDepthAttachment = depthAttachment;
    return r;
}

} // namespace vkengine
