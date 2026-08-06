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
    Pipeline pipeline_;
    static constexpr uint32_t kWorkgroup = 64;
};

// Tiled forward lighting: assign point lights to screen-space tiles via compute,
// writing a per-tile light list + grid header consumed by the scene fragment shader.
class ClusterPass : public Pass
{
public:
    void create(Context& ctx, RenderState& state) override;
    void destroy(Context& ctx) override;
    void declare(ResourceBuilder& b, RenderState& state) override;
    void record(RecordContext& ctx, RenderState& state) override;
    const char* name() const override { return "cluster"; }

    struct ClusterPC
    {
        glm::vec4 screen; // xy = render target size, zw = tile size px
        glm::vec4 proj;   // x = tan(fov/2), y = aspect * tan(fov/2), z = near, w = far
    };
    static_assert(sizeof(ClusterPC) == 32);

private:
    Pipeline pipeline_;
    static constexpr uint32_t kWorkgroup = 8;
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

    ResourceHandle shadow_handle() const { return shadow_handle_; }

private:
    Pipeline pipeline_;
    ResourceHandle shadow_handle_ = kInvalidHandle;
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
        glm::mat4 inv_view_proj;
        glm::vec4 camera_pos;
        glm::vec4 screen_size;
    };
    static_assert(sizeof(SkyPC) == 96);

    Pipeline pipeline_;
    Pipeline sky_pipeline_;
    Pipeline transparent_pipeline_; // alpha-blended, draws transparent objects
    ResourceHandle color_handle_ = kInvalidHandle;
    ResourceHandle resolve_handle_ = kInvalidHandle;
    ResourceHandle velocity_color_handle_ = kInvalidHandle;
    ResourceHandle velocity_handle_ = kInvalidHandle;
    ResourceHandle depth_handle_ = kInvalidHandle;
    ResourceHandle depth_resolve_handle_ = kInvalidHandle; // single-sample depth (SSAO)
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

    void advance() { history_index_ ^= 1; }

private:
    Pipeline pipeline_;
    VkDescriptorSetLayout set_layout_ = VK_NULL_HANDLE;
    VkDescriptorPool pool_ = VK_NULL_HANDLE;
    std::array<VkDescriptorSet, kMaxFramesInFlight> sets_{};
    VkSampler sampler_ = VK_NULL_HANDLE;
    VkImage history_[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    VmaAllocation history_alloc_[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkImageView history_view_[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    uint32_t history_index_ = 0;
    Context* ctx_ = nullptr;
    ResourceHandle history_read_ = kInvalidHandle;
    ResourceHandle history_write_ = kInvalidHandle;
    ResourceHandle output_handle_ = kInvalidHandle;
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
    void set_swapchain(VkImage image, VkImageView view)
    {
        swap_image_ = image;
        swap_view_ = view;
    }

private:
    Pipeline pipeline_;
    VkDescriptorSetLayout set_layout_ = VK_NULL_HANDLE;
    VkDescriptorPool pool_ = VK_NULL_HANDLE;
    std::array<VkDescriptorSet, kMaxFramesInFlight> sets_{};
    VkSampler sampler_ = VK_NULL_HANDLE;
    VkImage swap_image_ = VK_NULL_HANDLE;
    VkImageView swap_view_ = VK_NULL_HANDLE;
    Context* ctx_ = nullptr;
    ResourceHandle present_handle_ = kInvalidHandle;
};

// Screen-space ambient occlusion: sample the resolved depth in a hemisphere,
// emitting an AO factor used by the post pass to darken occluded areas.
class SsaoPass : public Pass
{
public:
    void create(Context& ctx, RenderState& state) override;
    void destroy(Context& ctx) override;
    void declare(ResourceBuilder& b, RenderState& state) override;
    void record(RecordContext& ctx, RenderState& state) override;
    const char* name() const override { return "ssao"; }

    struct SsaoPC
    {
        glm::vec4 screen; // xy = extent, zw = texel size
        glm::vec4 proj;   // x = tan(fov/2), y = aspect*tan(fov/2), z = near, w = far
        glm::vec4 params; // x = radius, y = intensity, z = bias, w = unused
    };
    static_assert(sizeof(SsaoPC) == 48);

private:
    Pipeline pipeline_;
    VkDescriptorSetLayout set_layout_ = VK_NULL_HANDLE;
    VkDescriptorPool pool_ = VK_NULL_HANDLE;
    std::array<VkDescriptorSet, kMaxFramesInFlight> sets_{};
    VkSampler sampler_ = VK_NULL_HANDLE;
    Context* ctx_ = nullptr;
    ResourceHandle ao_handle_ = kInvalidHandle;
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
