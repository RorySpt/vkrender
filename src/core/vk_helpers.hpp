#pragma once

#include "core/vk_types.hpp"

#include <cstddef>

namespace vkengine {

// Returns the aspect mask appropriate for a format's usage as an attachment.
inline VkImageAspectFlags imageAspect(VkFormat format) {
  switch (format) {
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

inline VkCommandPoolCreateInfo cmdPoolCI(uint32_t queueFamily, VkCommandPoolCreateFlags flags = 0) {
  VkCommandPoolCreateInfo ci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
  ci.flags = flags;
  ci.queueFamilyIndex = queueFamily;
  return ci;
}

inline VkCommandBufferAllocateInfo cmdBufferACI(VkCommandPool pool, uint32_t count = 1) {
  VkCommandBufferAllocateInfo ci{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
  ci.commandPool = pool;
  ci.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  ci.commandBufferCount = count;
  return ci;
}

inline VkPipelineShaderStageCreateInfo shaderStageCI(VkShaderStageFlagBits stage, VkShaderModule module) {
  VkPipelineShaderStageCreateInfo ci{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
  ci.stage = stage;
  ci.module = module;
  ci.pName = "main";
  return ci;
}

inline VkPipelineInputAssemblyStateCreateInfo inputAssemblyCI(
    VkPrimitiveTopology topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST) {
  VkPipelineInputAssemblyStateCreateInfo ci{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
  ci.topology = topology;
  return ci;
}

inline VkPipelineViewportStateCreateInfo viewportStateCI(uint32_t viewportCount = 1) {
  VkPipelineViewportStateCreateInfo ci{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
  ci.viewportCount = viewportCount;
  ci.scissorCount = viewportCount;
  return ci;
}

inline VkPipelineRasterizationStateCreateInfo rasterCI(VkCullModeFlags cullMode = VK_CULL_MODE_BACK_BIT) {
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

inline VkPipelineMultisampleStateCreateInfo multisampleCI(VkSampleCountFlagBits samples) {
  VkPipelineMultisampleStateCreateInfo ci{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
  ci.rasterizationSamples = samples;
  ci.minSampleShading = 1.0f;
  return ci;
}

inline VkPipelineDepthStencilStateCreateInfo depthStencilCI(bool enable = true) {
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

inline VkPipelineColorBlendAttachmentState colorBlendAttachmentCI() {
  VkPipelineColorBlendAttachmentState s{};
  s.blendEnable = VK_FALSE;
  s.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                     VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
  return s;
}

inline VkPipelineColorBlendStateCreateInfo colorBlendCI(
    const VkPipelineColorBlendAttachmentState& attachment) {
  VkPipelineColorBlendStateCreateInfo ci{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
  ci.logicOpEnable = VK_FALSE;
  ci.logicOp = VK_LOGIC_OP_COPY;
  ci.attachmentCount = 1;
  ci.pAttachments = &attachment;
  return ci;
}

inline constexpr VkDynamicState dynamicStates[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};

inline VkPipelineDynamicStateCreateInfo dynamicStateCI() {
  VkPipelineDynamicStateCreateInfo ci{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
  ci.dynamicStateCount = 2;
  ci.pDynamicStates = dynamicStates;
  return ci;
}

inline void setViewportAndScissor(VkCommandBuffer cmd, VkExtent2D extent) {
  VkViewport viewport{0.0f, 0.0f, static_cast<float>(extent.width),
                      static_cast<float>(extent.height), 0.0f, 1.0f};
  vkCmdSetViewport(cmd, 0, 1, &viewport);
  VkRect2D scissor{{0, 0}, extent};
  vkCmdSetScissor(cmd, 0, 1, &scissor);
}

inline VkImageCreateInfo imageCI(VkFormat format, VkExtent2D extent, VkImageUsageFlags usage,
                                 VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT,
                                 uint32_t mips = 1, uint32_t layers = 1) {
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

inline VkImageViewCreateInfo imageViewCI(VkImage image, VkFormat format, VkImageAspectFlags aspect,
                                         VkImageViewType type = VK_IMAGE_VIEW_TYPE_2D,
                                         uint32_t mips = 1, uint32_t layers = 1) {
  VkImageViewCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
  ci.image = image;
  ci.viewType = type;
  ci.format = format;
  ci.subresourceRange = {aspect, 0, mips, 0, layers};
  return ci;
}

inline VkSamplerCreateInfo samplerCI(VkFilter magFilter = VK_FILTER_LINEAR,
                                     VkSamplerAddressMode addressMode = VK_SAMPLER_ADDRESS_MODE_REPEAT,
                                     float maxLod = 1.0f, float maxAnisotropy = 1.0f) {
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

inline VkPipelineLayoutCreateInfo pipelineLayoutCI(const VkDescriptorSetLayout* setLayouts,
                                                   uint32_t setCount,
                                                   const VkPushConstantRange* pushConstants,
                                                   uint32_t pcCount) {
  VkPipelineLayoutCreateInfo ci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
  ci.setLayoutCount = setCount;
  ci.pSetLayouts = setLayouts;
  ci.pushConstantRangeCount = pcCount;
  ci.pPushConstantRanges = pushConstants;
  return ci;
}

inline VkDescriptorSetLayoutBinding descSetLayoutBinding(uint32_t binding, VkDescriptorType type,
                                                         VkShaderStageFlags stage,
                                                         uint32_t descriptorCount = 1) {
  VkDescriptorSetLayoutBinding b{};
  b.binding = binding;
  b.descriptorType = type;
  b.descriptorCount = descriptorCount;
  b.stageFlags = stage;
  return b;
}

inline VkRenderingAttachmentInfo renderingAttachment(VkImageView view, VkImageLayout layout,
                                                     VkAttachmentLoadOp loadOp,
                                                     VkAttachmentStoreOp storeOp,
                                                     VkClearValue clear) {
  VkRenderingAttachmentInfo r{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
  r.imageView = view;
  r.imageLayout = layout;
  r.loadOp = loadOp;
  r.storeOp = storeOp;
  r.clearValue = clear;
  return r;
}

inline VkRenderingInfo renderingCI(VkExtent2D extent,
                                   VkRenderingAttachmentInfo* colorAttachments,
                                   uint32_t colorCount,
                                   VkRenderingAttachmentInfo* depthAttachment = nullptr) {
  VkRenderingInfo r{VK_STRUCTURE_TYPE_RENDERING_INFO};
  r.renderArea = {{0, 0}, extent};
  r.layerCount = 1;
  r.colorAttachmentCount = colorCount;
  r.pColorAttachments = colorAttachments;
  r.pDepthAttachment = depthAttachment;
  return r;
}

} // namespace vkengine
