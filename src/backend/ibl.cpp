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

    VkImageSubresourceRange full_range(VkImageAspectFlags aspect, uint32_t mips, uint32_t layers)
    {
        return {aspect, 0, mips, 0, layers};
    }

    VkImageSubresourceRange mip_range(VkImageAspectFlags aspect, uint32_t mip, uint32_t layers)
    {
        return {aspect, mip, 1, 0, layers};
    }

    void emit_barrier(VkCommandBuffer cmd, VkImage image, VkPipelineStageFlags2 srcStage, VkAccessFlags2 srcAccess,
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
    create_image(ctx, VK_FORMAT_R16G16B16A16_SFLOAT, {1024, 512}, 1, 1, sky_);
    create_image(ctx, VK_FORMAT_R16G16B16A16_SFLOAT, {1024, 1024}, 1, 6, env_);
    create_image(ctx, VK_FORMAT_R16G16B16A16_SFLOAT, {32, 32}, 1, 6, irr_);
    create_image(ctx, VK_FORMAT_R16G16B16A16_SFLOAT, {256, 256}, 8, 6, prefilter_);
    create_image(ctx, VK_FORMAT_R16G16_SFLOAT, {512, 512}, 1, 1, brdf_);

    // Descriptor layouts.
    VkDescriptorSetLayoutBinding storage_binding =
        desc_set_layout_binding(0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_SHADER_STAGE_COMPUTE_BIT);
    VkDescriptorSetLayoutCreateInfo ao_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    ao_ci.bindingCount = 1;
    ao_ci.pBindings = &storage_binding;
    VK_CHECK(vkCreateDescriptorSetLayout(ctx.device(), &ao_ci, nullptr, &layout_ao_));

    VkDescriptorSetLayoutBinding ab_bindings[2] = {
        desc_set_layout_binding(0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_SHADER_STAGE_COMPUTE_BIT),
        desc_set_layout_binding(1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_COMPUTE_BIT)};
    VkDescriptorSetLayoutCreateInfo ab_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    ab_ci.bindingCount = 2;
    ab_ci.pBindings = ab_bindings;
    VK_CHECK(vkCreateDescriptorSetLayout(ctx.device(), &ab_ci, nullptr, &layout_ab_));

    VkDescriptorPoolSize pool_sizes[2] = {{VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 6},
                                          {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 4}};
    VkDescriptorPoolCreateInfo pool_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pool_ci.maxSets = 5;
    pool_ci.poolSizeCount = 2;
    pool_ci.pPoolSizes = pool_sizes;
    VK_CHECK(vkCreateDescriptorPool(ctx.device(), &pool_ci, nullptr, &pool_));

    // Compute pipelines.
    make_pipeline(ctx, "sky.comp.glsl", {layout_ao_}, nullptr, sky_pipeline_);
    make_pipeline(ctx, "equirect_to_cubemap.comp.glsl", {layout_ab_}, nullptr, cube_pipeline_);
    make_pipeline(ctx, "irradiance.comp.glsl", {layout_ab_}, nullptr, irr_pipeline_);
    VkPushConstantRange prefilter_pc{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(glm::vec4)};
    make_pipeline(ctx, "prefilter.comp.glsl", {layout_ab_}, &prefilter_pc, prefilter_pipeline_);
    make_pipeline(ctx, "brdf.comp.glsl", {layout_ao_}, nullptr, brdf_pipeline_);

    VkDescriptorSetAllocateInfo alloc_info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    alloc_info.descriptorPool = pool_;
    alloc_info.descriptorSetCount = 1;

    // sky set (AO): storage image.
    alloc_info.pSetLayouts = &layout_ao_;
    VK_CHECK(vkAllocateDescriptorSets(ctx.device(), &alloc_info, &sky_set_));
    VkDescriptorImageInfo sky_info{VK_NULL_HANDLE, sky_.view, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet sky_write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    sky_write.dstSet = sky_set_;
    sky_write.dstBinding = 0;
    sky_write.descriptorCount = 1;
    sky_write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    sky_write.pImageInfo = &sky_info;
    vkUpdateDescriptorSets(ctx.device(), 1, &sky_write, 0, nullptr);

    // cube set (AB): env storage + sky sampler.
    alloc_info.pSetLayouts = &layout_ab_;
    VK_CHECK(vkAllocateDescriptorSets(ctx.device(), &alloc_info, &cube_set_));
    VkDescriptorImageInfo env_storage{VK_NULL_HANDLE, env_.view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo sky_sampled{sky_.sampler, sky_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkWriteDescriptorSet cube_writes[2] = {{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, cube_set_, 0, 0, 1,
                                            VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &env_storage, nullptr, nullptr},
                                           {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, cube_set_, 1, 0, 1,
                                            VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &sky_sampled, nullptr, nullptr}};
    vkUpdateDescriptorSets(ctx.device(), 2, cube_writes, 0, nullptr);

    // irradiance set (AB): irr storage + env sampler.
    VK_CHECK(vkAllocateDescriptorSets(ctx.device(), &alloc_info, &irr_set_));
    VkDescriptorImageInfo irr_storage{VK_NULL_HANDLE, irr_.view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo env_sampled{env_.sampler, env_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkWriteDescriptorSet irr_writes[2] = {{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, irr_set_, 0, 0, 1,
                                           VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &irr_storage, nullptr, nullptr},
                                          {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, irr_set_, 1, 0, 1,
                                           VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &env_sampled, nullptr, nullptr}};
    vkUpdateDescriptorSets(ctx.device(), 2, irr_writes, 0, nullptr);

    // prefilter set (AB): storage view updated per mip + env sampler.
    VK_CHECK(vkAllocateDescriptorSets(ctx.device(), &alloc_info, &prefilter_set_));
    VkWriteDescriptorSet pre_storage{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    pre_storage.dstSet = prefilter_set_;
    pre_storage.dstBinding = 0;
    pre_storage.descriptorCount = 1;
    pre_storage.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    pre_storage.pImageInfo = &env_storage; // placeholder, overwritten per mip
    VkWriteDescriptorSet pre_sampled{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    pre_sampled.dstSet = prefilter_set_;
    pre_sampled.dstBinding = 1;
    pre_sampled.descriptorCount = 1;
    pre_sampled.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    pre_sampled.pImageInfo = &env_sampled;
    VkWriteDescriptorSet pre_writes[2] = {pre_storage, pre_sampled};
    vkUpdateDescriptorSets(ctx.device(), 2, pre_writes, 0, nullptr);

    // brdf set (AO): storage image.
    alloc_info.pSetLayouts = &layout_ao_;
    VK_CHECK(vkAllocateDescriptorSets(ctx.device(), &alloc_info, &brdf_set_));
    VkDescriptorImageInfo brdf_info{VK_NULL_HANDLE, brdf_.view, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet brdf_write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    brdf_write.dstSet = brdf_set_;
    brdf_write.dstBinding = 0;
    brdf_write.descriptorCount = 1;
    brdf_write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    brdf_write.pImageInfo = &brdf_info;
    vkUpdateDescriptorSets(ctx.device(), 1, &brdf_write, 0, nullptr);

    generate_sky(ctx);
    generate_cube(ctx);
    generate_irradiance(ctx);
    generate_prefilter(ctx);
    generate_brdf(ctx);
    spdlog::info("IBL generated (sky {}x{}, env {}x{} cube, irradiance {}x{}, prefilter {}x{}x{}, brdf lut {}x{})",
                 sky_.extent.width, sky_.extent.height, env_.extent.width, env_.extent.height, irr_.extent.width,
                 irr_.extent.height, prefilter_.extent.width, prefilter_.extent.height, prefilter_.mips,
                 brdf_.extent.width, brdf_.extent.height);
    return true;
}

bool Ibl::create_image(Context& ctx, VkFormat format, VkExtent2D extent, uint32_t mips, uint32_t layers,
                       OwnedImage& out)
{
    out.format = format;
    out.extent = extent;
    out.mips = mips;
    out.layers = layers;

    VkImageCreateInfo ci = image_ci(format, extent, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                                   VK_SAMPLE_COUNT_1_BIT, mips, layers);
    if (layers == 6)
        ci.flags = VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
    VmaAllocationCreateInfo alloc_info{};
    alloc_info.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    VK_CHECK(vmaCreateImage(ctx.allocator(), &ci, &alloc_info, &out.image, &out.alloc, nullptr));

    VkImageViewType type = (layers == 6) ? VK_IMAGE_VIEW_TYPE_CUBE : VK_IMAGE_VIEW_TYPE_2D;
    VkImageViewCreateInfo view_info = image_view_ci(out.image, format, VK_IMAGE_ASPECT_COLOR_BIT, type, mips, layers);
    VK_CHECK(vkCreateImageView(ctx.device(), &view_info, nullptr, &out.view));

    VkSamplerCreateInfo sampler_info =
        sampler_ci(VK_FILTER_LINEAR, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, static_cast<float>(mips));
    VK_CHECK(vkCreateSampler(ctx.device(), &sampler_info, nullptr, &out.sampler));
    return true;
}

void Ibl::destroy_image(Context& ctx, OwnedImage& img)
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
    sky_pipeline_.destroy(ctx.device());
    cube_pipeline_.destroy(ctx.device());
    irr_pipeline_.destroy(ctx.device());
    prefilter_pipeline_.destroy(ctx.device());
    brdf_pipeline_.destroy(ctx.device());
    if (pool_)
        vkDestroyDescriptorPool(ctx.device(), pool_, nullptr);
    if (layout_ab_)
        vkDestroyDescriptorSetLayout(ctx.device(), layout_ab_, nullptr);
    if (layout_ao_)
        vkDestroyDescriptorSetLayout(ctx.device(), layout_ao_, nullptr);
    for (VkImageView view : prefilter_mip_views_)
    {
        vkDestroyImageView(ctx.device(), view, nullptr);
    }
    prefilter_mip_views_.clear();
    destroy_image(ctx, brdf_);
    destroy_image(ctx, prefilter_);
    destroy_image(ctx, irr_);
    destroy_image(ctx, env_);
    destroy_image(ctx, sky_);
}

void Ibl::make_pipeline(Context& ctx, const char* file, const std::vector<VkDescriptorSetLayout>& layouts,
                        VkPushConstantRange* pc, Pipeline& out)
{
    std::string src = load_shader_file(file);
    auto spirv = compile_glsl(src, VK_SHADER_STAGE_COMPUTE_BIT, file);
    if (spirv.empty())
    {
        spdlog::critical("IBL shader failed: {}", file);
        std::abort();
    }
    out = Pipeline::create_compute(ctx, spirv, layouts, pc, pc ? 1 : 0);
}

void Ibl::generate_sky(Context& ctx)
{
    const VkImageSubresourceRange range = full_range(VK_IMAGE_ASPECT_COLOR_BIT, 1, 1);
    ctx.immediate_submit(
        [&](VkCommandBuffer cmd)
        {
            emit_barrier(cmd, sky_.image, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0, VK_IMAGE_LAYOUT_UNDEFINED,
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                        VK_IMAGE_LAYOUT_GENERAL, range);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sky_pipeline_.pipeline());
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sky_pipeline_.layout(), 0, 1, &sky_set_, 0,
                                    nullptr);
            vkCmdDispatch(cmd, sky_.extent.width / 16, sky_.extent.height / 16, 1);
            emit_barrier(cmd, sky_.image, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                        VK_IMAGE_LAYOUT_GENERAL, kSampledReadStages, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, range);
        });
}

void Ibl::generate_cube(Context& ctx)
{
    const VkImageSubresourceRange range = full_range(VK_IMAGE_ASPECT_COLOR_BIT, 1, 6);
    ctx.immediate_submit(
        [&](VkCommandBuffer cmd)
        {
            emit_barrier(cmd, env_.image, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0, VK_IMAGE_LAYOUT_UNDEFINED,
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                        VK_IMAGE_LAYOUT_GENERAL, range);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cube_pipeline_.pipeline());
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cube_pipeline_.layout(), 0, 1, &cube_set_, 0,
                                    nullptr);
            vkCmdDispatch(cmd, env_.extent.width / 16, env_.extent.height / 16, 6);
            emit_barrier(cmd, env_.image, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                        VK_IMAGE_LAYOUT_GENERAL, kSampledReadStages, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, range);
        });
}

void Ibl::generate_irradiance(Context& ctx)
{
    const VkImageSubresourceRange range = full_range(VK_IMAGE_ASPECT_COLOR_BIT, 1, 6);
    ctx.immediate_submit(
        [&](VkCommandBuffer cmd)
        {
            emit_barrier(cmd, irr_.image, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0, VK_IMAGE_LAYOUT_UNDEFINED,
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                        VK_IMAGE_LAYOUT_GENERAL, range);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, irr_pipeline_.pipeline());
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, irr_pipeline_.layout(), 0, 1, &irr_set_, 0,
                                    nullptr);
            vkCmdDispatch(cmd, irr_.extent.width / 16, irr_.extent.height / 16, 6);
            emit_barrier(cmd, irr_.image, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                        VK_IMAGE_LAYOUT_GENERAL, kSampledReadStages, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, range);
        });
}

void Ibl::generate_prefilter(Context& ctx)
{
    VkDescriptorImageInfo env_sampled{env_.sampler, env_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};

    const uint32_t base_size = prefilter_.extent.width;
    for (uint32_t mip = 0; mip < prefilter_.mips; ++mip)
    {
        // Per-mip storage view.
        VkImageViewCreateInfo view_info = image_view_ci(prefilter_.image, prefilter_.format, VK_IMAGE_ASPECT_COLOR_BIT,
                                                      VK_IMAGE_VIEW_TYPE_CUBE, 1, 6);
        view_info.subresourceRange.baseMipLevel = mip;
        VkImageView mip_view = VK_NULL_HANDLE;
        VK_CHECK(vkCreateImageView(ctx.device(), &view_info, nullptr, &mip_view));
        prefilter_mip_views_.push_back(mip_view);

        VkDescriptorImageInfo storage_info{VK_NULL_HANDLE, mip_view, VK_IMAGE_LAYOUT_GENERAL};
        VkWriteDescriptorSet writes[2] = {{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, prefilter_set_, 0, 0, 1,
                                           VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &storage_info, nullptr, nullptr},
                                          {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, prefilter_set_, 1, 0, 1,
                                           VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &env_sampled, nullptr, nullptr}};
        vkUpdateDescriptorSets(ctx.device(), 2, writes, 0, nullptr);

        float roughness = static_cast<float>(mip) / static_cast<float>(prefilter_.mips - 1);
        glm::vec4 pc(roughness, 512.0f, 0.0f, 0.0f);
        uint32_t size = std::max(1u, base_size >> mip);
        const VkImageSubresourceRange range = mip_range(VK_IMAGE_ASPECT_COLOR_BIT, mip, 6);

        ctx.immediate_submit(
            [&](VkCommandBuffer cmd)
            {
                emit_barrier(cmd, prefilter_.image, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0, VK_IMAGE_LAYOUT_UNDEFINED,
                            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                            VK_IMAGE_LAYOUT_GENERAL, range);
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, prefilter_pipeline_.pipeline());
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, prefilter_pipeline_.layout(), 0, 1,
                                        &prefilter_set_, 0, nullptr);
                vkCmdPushConstants(cmd, prefilter_pipeline_.layout(), VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(glm::vec4),
                                   &pc);
                vkCmdDispatch(cmd, (size + 15) / 16, (size + 15) / 16, 6);
                emit_barrier(cmd, prefilter_.image, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_IMAGE_LAYOUT_GENERAL, kSampledReadStages,
                            VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, range);
            });
    }
}

void Ibl::generate_brdf(Context& ctx)
{
    const VkImageSubresourceRange range = full_range(VK_IMAGE_ASPECT_COLOR_BIT, 1, 1);
    ctx.immediate_submit(
        [&](VkCommandBuffer cmd)
        {
            emit_barrier(cmd, brdf_.image, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0, VK_IMAGE_LAYOUT_UNDEFINED,
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                        VK_IMAGE_LAYOUT_GENERAL, range);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, brdf_pipeline_.pipeline());
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, brdf_pipeline_.layout(), 0, 1, &brdf_set_, 0,
                                    nullptr);
            vkCmdDispatch(cmd, brdf_.extent.width / 16, brdf_.extent.height / 16, 1);
            emit_barrier(cmd, brdf_.image, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                        VK_IMAGE_LAYOUT_GENERAL, kSampledReadStages, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, range);
        });
}

} // namespace vkengine
