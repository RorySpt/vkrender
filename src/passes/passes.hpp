#pragma once

#include "graph/pass.hpp"
#include "backend/pipeline.hpp"

#include <array>

namespace vkengine
{

// Frustum-cull objects into the indirect draw buffer (compute).
class CullPass : public Pass
{
public:
    void create(Context& ctx, RenderState& state) override;
    void destroy(Context& ctx) override;
    void declare(ResourceBuilder& b, RenderState& state) override;
    void record(RecordContext& ctx, RenderState& state) override;
    const char* name() const override { return "cull"; }

private:
    Pipeline m_pipeline;
    static constexpr uint32_t kWorkgroup = 64;
};

// Depth-only shadow map from the directional light.
class ShadowPass : public Pass
{
public:
    void create(Context& ctx, RenderState& state) override;
    void destroy(Context& ctx) override;
    void declare(ResourceBuilder& b, RenderState& state) override;
    void record(RecordContext& ctx, RenderState& state) override;
    const char* name() const override { return "shadow"; }

    ResourceHandle shadowHandle() const { return m_shadowHandle; }

private:
    Pipeline m_pipeline;
    ResourceHandle m_shadowHandle = kInvalidHandle;
    static constexpr uint32_t kSize = 2048;
};

// PBR scene pass: sky background + instanced geometry, MSAA color + motion
// vectors resolved to single-sample targets.
class ScenePass : public Pass
{
public:
    void create(Context& ctx, RenderState& state) override;
    void destroy(Context& ctx) override;
    void declare(ResourceBuilder& b, RenderState& state) override;
    void record(RecordContext& ctx, RenderState& state) override;
    const char* name() const override { return "scene"; }

private:
    // Push constants for the sky background pass.
    struct SkyPC
    {
        glm::mat4 invViewProj;
        glm::vec4 cameraPos;
        glm::vec4 screenSize;
    };
    static_assert(sizeof(SkyPC) == 96);

    Pipeline m_pipeline;
    Pipeline m_skyPipeline;
    ResourceHandle m_colorHandle = kInvalidHandle;
    ResourceHandle m_resolveHandle = kInvalidHandle;
    ResourceHandle m_velocityColorHandle = kInvalidHandle;
    ResourceHandle m_velocityHandle = kInvalidHandle;
    ResourceHandle m_depthHandle = kInvalidHandle;
};

// Temporal anti-aliasing: reproject a ping-pong history along motion vectors,
// clamp to the current neighborhood, blend.
class TaaPass : public Pass
{
public:
    void create(Context& ctx, RenderState& state) override;
    void destroy(Context& ctx) override;
    void declare(ResourceBuilder& b, RenderState& state) override;
    void record(RecordContext& ctx, RenderState& state) override;
    const char* name() const override { return "taa"; }

    void advance() { m_historyIndex ^= 1; }

private:
    Pipeline m_pipeline;
    VkDescriptorSetLayout m_setLayout = VK_NULL_HANDLE;
    VkDescriptorPool m_pool = VK_NULL_HANDLE;
    std::array<VkDescriptorSet, kMaxFramesInFlight> m_sets{};
    VkSampler m_sampler = VK_NULL_HANDLE;
    VkImage m_history[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    VmaAllocation m_historyAlloc[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkImageView m_historyView[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    uint32_t m_historyIndex = 0;
    Context* m_ctx = nullptr;
    ResourceHandle m_historyRead = kInvalidHandle;
    ResourceHandle m_historyWrite = kInvalidHandle;
    ResourceHandle m_outputHandle = kInvalidHandle;
};

// Tonemap (ACES) the TAA output to the swapchain.
class PostPass : public Pass
{
public:
    void create(Context& ctx, RenderState& state) override;
    void destroy(Context& ctx) override;
    void declare(ResourceBuilder& b, RenderState& state) override;
    void record(RecordContext& ctx, RenderState& state) override;
    const char* name() const override { return "post"; }

    // The swapchain image/view arrive per frame (after acquire).
    void setSwapchain(VkImage image, VkImageView view)
    {
        m_swapImage = image;
        m_swapView = view;
    }

private:
    Pipeline m_pipeline;
    VkDescriptorSetLayout m_setLayout = VK_NULL_HANDLE;
    VkDescriptorPool m_pool = VK_NULL_HANDLE;
    std::array<VkDescriptorSet, kMaxFramesInFlight> m_sets{};
    VkSampler m_sampler = VK_NULL_HANDLE;
    VkImage m_swapImage = VK_NULL_HANDLE;
    VkImageView m_swapView = VK_NULL_HANDLE;
    Context* m_ctx = nullptr;
    ResourceHandle m_presentHandle = kInvalidHandle;
};

// ImGui debug overlay composited over the post output.
class UiPass : public Pass
{
public:
    void create(Context& ctx, RenderState& state) override;
    void destroy(Context& ctx) override;
    void declare(ResourceBuilder& b, RenderState& state) override;
    void record(RecordContext& ctx, RenderState& state) override;
    const char* name() const override { return "ui"; }
};

} // namespace vkengine
