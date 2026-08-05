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

    VkImageView envView() const { return m_env.view; }
    VkSampler envSampler() const { return m_env.sampler; }
    VkImageView irradianceView() const { return m_irr.view; }
    VkSampler irradianceSampler() const { return m_irr.sampler; }
    VkImageView prefilterView() const { return m_prefilter.view; }
    VkSampler prefilterSampler() const { return m_prefilter.sampler; }
    VkImageView brdfView() const { return m_brdf.view; }
    VkSampler brdfSampler() const { return m_brdf.sampler; }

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

    bool createImage(Context& ctx, VkFormat format, VkExtent2D extent, uint32_t mips, uint32_t layers, OwnedImage& out);
    void destroyImage(Context& ctx, OwnedImage& img);
    void makePipeline(Context& ctx, const char* file, const std::vector<VkDescriptorSetLayout>& layouts,
                      VkPushConstantRange* pc, Pipeline& out);
    void generateSky(Context& ctx);
    void generateCube(Context& ctx);
    void generateIrradiance(Context& ctx);
    void generatePrefilter(Context& ctx);
    void generateBrdf(Context& ctx);

    OwnedImage m_sky; // equirect HDR
    OwnedImage m_env; // environment cubemap
    OwnedImage m_irr; // irradiance cubemap
    OwnedImage m_prefilter; // prefiltered cubemap (roughness mips)
    OwnedImage m_brdf; // BRDF LUT (R16G16)

    std::vector<VkImageView> m_prefilterMipViews;

    VkDescriptorSetLayout m_layoutAO = VK_NULL_HANDLE; // storage image
    VkDescriptorSetLayout m_layoutAB = VK_NULL_HANDLE; // storage image + combined sampler
    VkDescriptorPool m_pool = VK_NULL_HANDLE;
    VkDescriptorSet m_skySet = VK_NULL_HANDLE;
    VkDescriptorSet m_cubeSet = VK_NULL_HANDLE;
    VkDescriptorSet m_irrSet = VK_NULL_HANDLE;
    VkDescriptorSet m_prefilterSet = VK_NULL_HANDLE;
    VkDescriptorSet m_brdfSet = VK_NULL_HANDLE;
    Pipeline m_skyPipeline;
    Pipeline m_cubePipeline;
    Pipeline m_irrPipeline;
    Pipeline m_prefilterPipeline;
    Pipeline m_brdfPipeline;
};

} // namespace vkengine
