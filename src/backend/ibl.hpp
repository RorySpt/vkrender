#pragma once

#include "backend/pipeline.hpp"
#include "core/vk_types.hpp"

#include <vector>

namespace vkengine
{

class Context;

// Generates and owns the image-based-lighting resources: a procedural sky
// equirect, an environment cubemap, a diffuse irradiance cubemap, a prefiltered
// specular cubemap (roughness mips) and a BRDF integration LUT.
class Ibl
{
public:
    bool init(Context& ctx);
    void destroy(Context& ctx);

    VkImageView env_view() const { return env_.view; }
    VkSampler env_sampler() const { return env_.sampler; }
    VkImageView irradiance_view() const { return irr_.view; }
    VkSampler irradiance_sampler() const { return irr_.sampler; }
    VkImageView prefilter_view() const { return prefilter_.view; }
    VkSampler prefilter_sampler() const { return prefilter_.sampler; }
    VkImageView brdf_view() const { return brdf_.view; }
    VkSampler brdf_sampler() const { return brdf_.sampler; }

private:
    struct OwnedImage
    {
        VkImage image = VK_NULL_HANDLE;
        VmaAllocation alloc = VK_NULL_HANDLE;
        VkImageView view = VK_NULL_HANDLE;
        VkSampler sampler = VK_NULL_HANDLE;
        VkFormat format = VK_FORMAT_UNDEFINED;
        VkExtent2D extent{};
        uint32_t mips = 1;
        uint32_t layers = 1;
    };

    bool create_image(Context& ctx, VkFormat format, VkExtent2D extent, uint32_t mips, uint32_t layers,
                      OwnedImage& out, VkImageUsageFlags extra_usage = 0);
    void destroy_image(Context& ctx, OwnedImage& img);
    void make_pipeline(Context& ctx, const char* file, const std::vector<VkDescriptorSetLayout>& layouts,
                       VkPushConstantRange* pc, Pipeline& out);
    void generate_sky(Context& ctx);
    void generate_cube(Context& ctx);
    // Builds the environment cubemap's mip chain by blitting each face down.
    // The prefilter stage samples this chain to keep high-roughness lookups from
    // point-sampling one texel of the full-resolution environment.
    void generate_env_mips(Context& ctx);
    void generate_irradiance(Context& ctx);
    void generate_prefilter(Context& ctx);
    void generate_brdf(Context& ctx);

    OwnedImage sky_; // equirect HDR
    OwnedImage env_; // environment cubemap
    OwnedImage irr_; // irradiance cubemap
    OwnedImage prefilter_; // prefiltered cubemap (roughness mips)
    OwnedImage brdf_; // BRDF LUT (R16G16)

    std::vector<VkImageView> prefilter_mip_views_;

    VkDescriptorSetLayout layout_ao_ = VK_NULL_HANDLE; // storage image
    VkDescriptorSetLayout layout_ab_ = VK_NULL_HANDLE; // storage image + combined sampler
    VkDescriptorPool pool_ = VK_NULL_HANDLE;
    VkDescriptorSet sky_set_ = VK_NULL_HANDLE;
    VkDescriptorSet cube_set_ = VK_NULL_HANDLE;
    VkDescriptorSet irr_set_ = VK_NULL_HANDLE;
    VkDescriptorSet prefilter_set_ = VK_NULL_HANDLE;
    VkDescriptorSet brdf_set_ = VK_NULL_HANDLE;
    Pipeline sky_pipeline_;
    Pipeline cube_pipeline_;
    Pipeline irr_pipeline_;
    Pipeline prefilter_pipeline_;
    Pipeline brdf_pipeline_;
};

} // namespace vkengine
