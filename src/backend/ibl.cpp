#include "backend/ibl.hpp"

#include "core/log.hpp"
#include "core/vk_context.hpp"
#include "core/vk_helpers.hpp"

#include <algorithm>

namespace vkengine
{

namespace
{

    constexpr VkPipelineStageFlags2 kSampledReadStages =
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;

    VkImageSubresourceRange fullRange(VkImageAspectFlags aspect, uint32_t mips, uint32_t layers)
    {
        return {aspect, 0, mips, 0, layers};
    }

    VkImageSubresourceRange mipRange(VkImageAspectFlags aspect, uint32_t mip, uint32_t layers)
    {
        return {aspect, mip, 1, 0, layers};
    }

    void emitBarrier(VkCommandBuffer cmd, VkImage image, VkPipelineStageFlags2 srcStage, VkAccessFlags2 srcAccess,
                     VkImageLayout oldLayout, VkPipelineStageFlags2 dstStage, VkAccessFlags2 dstAccess,
                     VkImageLayout newLayout, VkImageSubresourceRange range)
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
        VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dep.imageMemoryBarrierCount = 1;
        dep.pImageMemoryBarriers = &b;
        vkCmdPipelineBarrier2(cmd, &dep);
    }

} // namespace

bool Ibl::init(Context& ctx)
{
    createImage(ctx, VK_FORMAT_R16G16B16A16_SFLOAT, {1024, 512}, 1, 1, m_sky);
    createImage(ctx, VK_FORMAT_R16G16B16A16_SFLOAT, {1024, 1024}, 1, 6, m_env);
    createImage(ctx, VK_FORMAT_R16G16B16A16_SFLOAT, {32, 32}, 1, 6, m_irr);
    createImage(ctx, VK_FORMAT_R16G16B16A16_SFLOAT, {256, 256}, 8, 6, m_prefilter);
    createImage(ctx, VK_FORMAT_R16G16_SFLOAT, {512, 512}, 1, 1, m_brdf);

    // Descriptor layouts.
    VkDescriptorSetLayoutBinding storageBinding =
        descSetLayoutBinding(0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_SHADER_STAGE_COMPUTE_BIT);
    VkDescriptorSetLayoutCreateInfo aoCI{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    aoCI.bindingCount = 1;
    aoCI.pBindings = &storageBinding;
    vkCreateDescriptorSetLayout(ctx.device(), &aoCI, nullptr, &m_layoutAO);

    VkDescriptorSetLayoutBinding abBindings[2] = {
        descSetLayoutBinding(0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_SHADER_STAGE_COMPUTE_BIT),
        descSetLayoutBinding(1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_COMPUTE_BIT)};
    VkDescriptorSetLayoutCreateInfo abCI{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    abCI.bindingCount = 2;
    abCI.pBindings = abBindings;
    vkCreateDescriptorSetLayout(ctx.device(), &abCI, nullptr, &m_layoutAB);

    VkDescriptorPoolSize poolSizes[2] = {{VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 6},
                                         {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 4}};
    VkDescriptorPoolCreateInfo poolCI{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    poolCI.maxSets = 5;
    poolCI.poolSizeCount = 2;
    poolCI.pPoolSizes = poolSizes;
    vkCreateDescriptorPool(ctx.device(), &poolCI, nullptr, &m_pool);

    // Compute pipelines.
    makePipeline(ctx, "sky.comp.glsl", {m_layoutAO}, nullptr, m_skyPipeline);
    makePipeline(ctx, "equirect_to_cubemap.comp.glsl", {m_layoutAB}, nullptr, m_cubePipeline);
    makePipeline(ctx, "irradiance.comp.glsl", {m_layoutAB}, nullptr, m_irrPipeline);
    VkPushConstantRange prefilterPC{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(glm::vec4)};
    makePipeline(ctx, "prefilter.comp.glsl", {m_layoutAB}, &prefilterPC, m_prefilterPipeline);
    makePipeline(ctx, "brdf.comp.glsl", {m_layoutAO}, nullptr, m_brdfPipeline);

    VkDescriptorSetAllocateInfo allocInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    allocInfo.descriptorPool = m_pool;
    allocInfo.descriptorSetCount = 1;

    // sky set (AO): storage image.
    allocInfo.pSetLayouts = &m_layoutAO;
    vkAllocateDescriptorSets(ctx.device(), &allocInfo, &m_skySet);
    VkDescriptorImageInfo skyInfo{VK_NULL_HANDLE, m_sky.view, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet skyWrite{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    skyWrite.dstSet = m_skySet;
    skyWrite.dstBinding = 0;
    skyWrite.descriptorCount = 1;
    skyWrite.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    skyWrite.pImageInfo = &skyInfo;
    vkUpdateDescriptorSets(ctx.device(), 1, &skyWrite, 0, nullptr);

    // cube set (AB): env storage + sky sampler.
    allocInfo.pSetLayouts = &m_layoutAB;
    vkAllocateDescriptorSets(ctx.device(), &allocInfo, &m_cubeSet);
    VkDescriptorImageInfo envStorage{VK_NULL_HANDLE, m_env.view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo skySampled{m_sky.sampler, m_sky.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkWriteDescriptorSet cubeWrites[2] = {{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_cubeSet, 0, 0, 1,
                                           VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &envStorage, nullptr, nullptr},
                                          {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_cubeSet, 1, 0, 1,
                                           VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &skySampled, nullptr, nullptr}};
    vkUpdateDescriptorSets(ctx.device(), 2, cubeWrites, 0, nullptr);

    // irradiance set (AB): irr storage + env sampler.
    vkAllocateDescriptorSets(ctx.device(), &allocInfo, &m_irrSet);
    VkDescriptorImageInfo irrStorage{VK_NULL_HANDLE, m_irr.view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo envSampled{m_env.sampler, m_env.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkWriteDescriptorSet irrWrites[2] = {{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_irrSet, 0, 0, 1,
                                          VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &irrStorage, nullptr, nullptr},
                                         {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_irrSet, 1, 0, 1,
                                          VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &envSampled, nullptr, nullptr}};
    vkUpdateDescriptorSets(ctx.device(), 2, irrWrites, 0, nullptr);

    // prefilter set (AB): storage view updated per mip + env sampler.
    vkAllocateDescriptorSets(ctx.device(), &allocInfo, &m_prefilterSet);
    VkWriteDescriptorSet preStorage{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    preStorage.dstSet = m_prefilterSet;
    preStorage.dstBinding = 0;
    preStorage.descriptorCount = 1;
    preStorage.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    preStorage.pImageInfo = &envStorage; // placeholder, overwritten per mip
    VkWriteDescriptorSet preSampled{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    preSampled.dstSet = m_prefilterSet;
    preSampled.dstBinding = 1;
    preSampled.descriptorCount = 1;
    preSampled.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    preSampled.pImageInfo = &envSampled;
    VkWriteDescriptorSet preWrites[2] = {preStorage, preSampled};
    vkUpdateDescriptorSets(ctx.device(), 2, preWrites, 0, nullptr);

    // brdf set (AO): storage image.
    allocInfo.pSetLayouts = &m_layoutAO;
    vkAllocateDescriptorSets(ctx.device(), &allocInfo, &m_brdfSet);
    VkDescriptorImageInfo brdfInfo{VK_NULL_HANDLE, m_brdf.view, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet brdfWrite{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    brdfWrite.dstSet = m_brdfSet;
    brdfWrite.dstBinding = 0;
    brdfWrite.descriptorCount = 1;
    brdfWrite.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    brdfWrite.pImageInfo = &brdfInfo;
    vkUpdateDescriptorSets(ctx.device(), 1, &brdfWrite, 0, nullptr);

    generateSky(ctx);
    generateCube(ctx);
    generateIrradiance(ctx);
    generatePrefilter(ctx);
    generateBrdf(ctx);
    spdlog::info("IBL generated (sky {}x{}, env {}x{} cube, irradiance {}x{}, prefilter {}x{}x{}, brdf lut {}x{})",
                 m_sky.extent.width, m_sky.extent.height, m_env.extent.width, m_env.extent.height, m_irr.extent.width,
                 m_irr.extent.height, m_prefilter.extent.width, m_prefilter.extent.height, m_prefilter.mips,
                 m_brdf.extent.width, m_brdf.extent.height);
    return true;
}

bool Ibl::createImage(Context& ctx, VkFormat format, VkExtent2D extent, uint32_t mips, uint32_t layers, OwnedImage& out)
{
    out.format = format;
    out.extent = extent;
    out.mips = mips;
    out.layers = layers;

    VkImageCreateInfo ci = imageCI(format, extent, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                                   VK_SAMPLE_COUNT_1_BIT, mips, layers);
    if (layers == 6)
        ci.flags = VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
    VmaAllocationCreateInfo allocInfo{};
    allocInfo.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    vmaCreateImage(ctx.allocator(), &ci, &allocInfo, &out.image, &out.alloc, nullptr);

    VkImageViewType type = (layers == 6) ? VK_IMAGE_VIEW_TYPE_CUBE : VK_IMAGE_VIEW_TYPE_2D;
    VkImageViewCreateInfo viewInfo = imageViewCI(out.image, format, VK_IMAGE_ASPECT_COLOR_BIT, type, mips, layers);
    vkCreateImageView(ctx.device(), &viewInfo, nullptr, &out.view);

    VkSamplerCreateInfo samplerInfo =
        samplerCI(VK_FILTER_LINEAR, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, static_cast<float>(mips));
    vkCreateSampler(ctx.device(), &samplerInfo, nullptr, &out.sampler);
    return true;
}

void Ibl::destroyImage(Context& ctx, OwnedImage& img)
{
    if (img.sampler)
        vkDestroySampler(ctx.device(), img.sampler, nullptr);
    if (img.view)
        vkDestroyImageView(ctx.device(), img.view, nullptr);
    if (img.image)
    {
        vkDestroyImage(ctx.device(), img.image, nullptr);
        vmaFreeMemory(ctx.allocator(), img.alloc);
    }
    img = OwnedImage{};
}

void Ibl::destroy(Context& ctx)
{
    vkDeviceWaitIdle(ctx.device());
    m_skyPipeline.destroy(ctx.device());
    m_cubePipeline.destroy(ctx.device());
    m_irrPipeline.destroy(ctx.device());
    m_prefilterPipeline.destroy(ctx.device());
    m_brdfPipeline.destroy(ctx.device());
    if (m_pool)
        vkDestroyDescriptorPool(ctx.device(), m_pool, nullptr);
    if (m_layoutAB)
        vkDestroyDescriptorSetLayout(ctx.device(), m_layoutAB, nullptr);
    if (m_layoutAO)
        vkDestroyDescriptorSetLayout(ctx.device(), m_layoutAO, nullptr);
    for (VkImageView view : m_prefilterMipViews)
    {
        vkDestroyImageView(ctx.device(), view, nullptr);
    }
    m_prefilterMipViews.clear();
    destroyImage(ctx, m_brdf);
    destroyImage(ctx, m_prefilter);
    destroyImage(ctx, m_irr);
    destroyImage(ctx, m_env);
    destroyImage(ctx, m_sky);
}

void Ibl::makePipeline(Context& ctx, const char* file, const std::vector<VkDescriptorSetLayout>& layouts,
                       VkPushConstantRange* pc, Pipeline& out)
{
    std::string src = loadShaderFile(file);
    auto spirv = compileGlsl(src, VK_SHADER_STAGE_COMPUTE_BIT, file);
    if (spirv.empty())
    {
        spdlog::critical("IBL shader failed: {}", file);
        std::abort();
    }
    out = Pipeline::createCompute(ctx, spirv, layouts, pc, pc ? 1 : 0);
}

void Ibl::generateSky(Context& ctx)
{
    const VkImageSubresourceRange range = fullRange(VK_IMAGE_ASPECT_COLOR_BIT, 1, 1);
    ctx.immediateSubmit(
        [&](VkCommandBuffer cmd)
        {
            emitBarrier(cmd, m_sky.image, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0, VK_IMAGE_LAYOUT_UNDEFINED,
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                        VK_IMAGE_LAYOUT_GENERAL, range);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_skyPipeline.pipeline());
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_skyPipeline.layout(), 0, 1, &m_skySet, 0,
                                    nullptr);
            vkCmdDispatch(cmd, m_sky.extent.width / 16, m_sky.extent.height / 16, 1);
            emitBarrier(cmd, m_sky.image, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                        VK_IMAGE_LAYOUT_GENERAL, kSampledReadStages, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, range);
        });
}

void Ibl::generateCube(Context& ctx)
{
    const VkImageSubresourceRange range = fullRange(VK_IMAGE_ASPECT_COLOR_BIT, 1, 6);
    ctx.immediateSubmit(
        [&](VkCommandBuffer cmd)
        {
            emitBarrier(cmd, m_env.image, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0, VK_IMAGE_LAYOUT_UNDEFINED,
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                        VK_IMAGE_LAYOUT_GENERAL, range);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_cubePipeline.pipeline());
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_cubePipeline.layout(), 0, 1, &m_cubeSet, 0,
                                    nullptr);
            vkCmdDispatch(cmd, m_env.extent.width / 16, m_env.extent.height / 16, 6);
            emitBarrier(cmd, m_env.image, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                        VK_IMAGE_LAYOUT_GENERAL, kSampledReadStages, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, range);
        });
}

void Ibl::generateIrradiance(Context& ctx)
{
    const VkImageSubresourceRange range = fullRange(VK_IMAGE_ASPECT_COLOR_BIT, 1, 6);
    ctx.immediateSubmit(
        [&](VkCommandBuffer cmd)
        {
            emitBarrier(cmd, m_irr.image, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0, VK_IMAGE_LAYOUT_UNDEFINED,
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                        VK_IMAGE_LAYOUT_GENERAL, range);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_irrPipeline.pipeline());
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_irrPipeline.layout(), 0, 1, &m_irrSet, 0,
                                    nullptr);
            vkCmdDispatch(cmd, m_irr.extent.width / 16, m_irr.extent.height / 16, 6);
            emitBarrier(cmd, m_irr.image, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                        VK_IMAGE_LAYOUT_GENERAL, kSampledReadStages, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, range);
        });
}

void Ibl::generatePrefilter(Context& ctx)
{
    VkDescriptorImageInfo envSampled{m_env.sampler, m_env.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};

    const uint32_t baseSize = m_prefilter.extent.width;
    for (uint32_t mip = 0; mip < m_prefilter.mips; ++mip)
    {
        // Per-mip storage view.
        VkImageViewCreateInfo viewInfo = imageViewCI(m_prefilter.image, m_prefilter.format, VK_IMAGE_ASPECT_COLOR_BIT,
                                                     VK_IMAGE_VIEW_TYPE_CUBE, 1, 6);
        viewInfo.subresourceRange.baseMipLevel = mip;
        VkImageView mipView = VK_NULL_HANDLE;
        vkCreateImageView(ctx.device(), &viewInfo, nullptr, &mipView);
        m_prefilterMipViews.push_back(mipView);

        VkDescriptorImageInfo storageInfo{VK_NULL_HANDLE, mipView, VK_IMAGE_LAYOUT_GENERAL};
        VkWriteDescriptorSet writes[2] = {{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_prefilterSet, 0, 0, 1,
                                           VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &storageInfo, nullptr, nullptr},
                                          {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_prefilterSet, 1, 0, 1,
                                           VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &envSampled, nullptr, nullptr}};
        vkUpdateDescriptorSets(ctx.device(), 2, writes, 0, nullptr);

        float roughness = static_cast<float>(mip) / static_cast<float>(m_prefilter.mips - 1);
        glm::vec4 pc(roughness, 512.0f, 0.0f, 0.0f);
        uint32_t size = std::max(1u, baseSize >> mip);
        const VkImageSubresourceRange range = mipRange(VK_IMAGE_ASPECT_COLOR_BIT, mip, 6);

        ctx.immediateSubmit(
            [&](VkCommandBuffer cmd)
            {
                emitBarrier(cmd, m_prefilter.image, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0, VK_IMAGE_LAYOUT_UNDEFINED,
                            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                            VK_IMAGE_LAYOUT_GENERAL, range);
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_prefilterPipeline.pipeline());
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_prefilterPipeline.layout(), 0, 1,
                                        &m_prefilterSet, 0, nullptr);
                vkCmdPushConstants(cmd, m_prefilterPipeline.layout(), VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(glm::vec4),
                                   &pc);
                vkCmdDispatch(cmd, (size + 15) / 16, (size + 15) / 16, 6);
                emitBarrier(cmd, m_prefilter.image, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_IMAGE_LAYOUT_GENERAL, kSampledReadStages,
                            VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, range);
            });
    }
}

void Ibl::generateBrdf(Context& ctx)
{
    const VkImageSubresourceRange range = fullRange(VK_IMAGE_ASPECT_COLOR_BIT, 1, 1);
    ctx.immediateSubmit(
        [&](VkCommandBuffer cmd)
        {
            emitBarrier(cmd, m_brdf.image, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0, VK_IMAGE_LAYOUT_UNDEFINED,
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                        VK_IMAGE_LAYOUT_GENERAL, range);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_brdfPipeline.pipeline());
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_brdfPipeline.layout(), 0, 1, &m_brdfSet, 0,
                                    nullptr);
            vkCmdDispatch(cmd, m_brdf.extent.width / 16, m_brdf.extent.height / 16, 1);
            emitBarrier(cmd, m_brdf.image, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                        VK_IMAGE_LAYOUT_GENERAL, kSampledReadStages, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, range);
        });
}

} // namespace vkengine
