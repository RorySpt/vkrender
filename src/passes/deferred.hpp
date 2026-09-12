#pragma once

#include "passes/passes.hpp"

namespace vkengine
{

// The deferred path's geometry pass: record the surface once, shade it afterwards.
//
// "Surface" is the two things shading needs that the depth does not carry -- the base colour
// and the normal/roughness/metallic triple -- plus the emitter. The world position is
// deliberately absent: it is recoverable exactly from the depth and the pixel's own
// coordinate, and storing it would be three more channels written and read for a value that
// is already there.
class GBufferPass : public Pass
{
public:
    void create(Context& ctx, RenderState& state) override;
    void destroy(Context& ctx) override;
    void declare(ResourceBuilder& b, RenderState& state) override;
    void record(RecordContext& ctx, RenderState& state) override;
    const char* name() const override { return "gbuffer"; }

private:
    Pipeline pipeline_;
    ResourceHandle base_handle_ = kInvalidHandle;
    ResourceHandle surface_handle_ = kInvalidHandle;
    ResourceHandle emission_handle_ = kInvalidHandle;
    ResourceHandle depth_handle_ = kInvalidHandle;
};

// The deferred resolve: one fullscreen pass that shades every pixel the G-Buffer recorded.
//
// It is a full-screen pass with no depth attachment: which pixels have a surface is decided
// by the depth texture the shader reads, and a pixel the geometry did not claim keeps the
// sky the sky pass wrote. That also means the pass writes nothing where there is nothing to
// shade, so the backdrop survives without being composited back in.
class DeferredLightingPass : public Pass
{
public:
    void create(Context& ctx, RenderState& state) override;
    void destroy(Context& ctx) override;
    void declare(ResourceBuilder& b, RenderState& state) override;
    void record(RecordContext& ctx, RenderState& state) override;
    const char* name() const override { return "deferredLighting"; }

    // Which channel the resolve writes instead of the shaded image; see DebugView. It is a
    // pipeline push constant rather than a shader reload, so switching views in the overlay costs
    // nothing.
    void set_debug_view(DebugView view) { debug_view_ = static_cast<int32_t>(view); }

private:
    struct LightingPC
    {
        int32_t debug_view = 0;
    };
    static_assert(sizeof(LightingPC) == 4);
    int32_t debug_view_ = 0;
    Pipeline pipeline_;
    VkDescriptorSetLayout gbuffer_set_layout_ = VK_NULL_HANDLE;
    VkDescriptorPool gbuffer_pool_ = VK_NULL_HANDLE;
    std::array<VkDescriptorSet, kMaxFramesInFlight> gbuffer_sets_{};
    // A layout with no bindings, for the set indices the full-screen pass does not read. The
    // pipeline layout still has to name one at each index the shader declares.
    VkDescriptorSetLayout empty_set_layout_ = VK_NULL_HANDLE;
    Context* ctx_ = nullptr;
    std::array<std::array<VkImageView, 5>, kMaxFramesInFlight> cached_views_{};
    std::array<std::array<VkImageLayout, 5>, kMaxFramesInFlight> cached_layouts_{};
    // Captured in declare(); see ForwardColorPass for why the slots cannot be read at record
    // time.
    ResourceHandle base_handle_ = kInvalidHandle;
    ResourceHandle surface_handle_ = kInvalidHandle;
    ResourceHandle emission_handle_ = kInvalidHandle;
    ResourceHandle depth_handle_ = kInvalidHandle;
};

} // namespace vkengine
