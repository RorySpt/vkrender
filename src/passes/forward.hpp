#pragma once

#include "passes/pass_utils.hpp"
#include "passes/passes.hpp"

namespace vkengine
{

// The backdrop: a fullscreen triangle that fills the HDR target and the background motion
// vectors before any geometry is drawn.
//
// Drawing it first is what lets the geometry passes simply write over the pixels they cover
// instead of needing a second full-screen pass with a depth test. It also gives the
// motion-vector target its background value, which the geometry passes then overwrite pixel
// by pixel -- a sky drawn *after* the geometry would have to test depth to avoid destroying
// those vectors, and the colour and motion targets do not share a depth test.
class SkyPass : public Pass
{
public:
    void create(Context& ctx, RenderState& state) override;
    void destroy(Context& ctx) override;
    void declare(ResourceBuilder& b, RenderState& state) override;
    void record(RecordContext& ctx, RenderState& state) override;
    const char* name() const override { return "sky"; }

private:
    struct SkyPC
    {
        glm::mat4 inv_view_proj;
        glm::mat4 prev_view_proj;
    };
    static_assert(sizeof(SkyPC) == 128);

    Pipeline pipeline_;
    ResourceHandle color_handle_ = kInvalidHandle;
    ResourceHandle velocity_handle_ = kInvalidHandle;
    // The single-sample targets the multisampled attachments resolve into; null when the
    // frame is not multisampled.
    ResourceHandle color_resolve_handle_ = kInvalidHandle;
    ResourceHandle velocity_resolve_handle_ = kInvalidHandle;
};

// The opacity prepass.
//
// It exists for the screen-space occlusion pass, which needs a depth buffer of the whole
// opaque scene before anything is shaded, and -- on the forward path -- so that the colour
// pass can test against a depth that is already complete. Testing against it rather than
// writing it means the colour pass shades exactly the nearest surface per pixel, whether the
// draws that produced it arrive front to back or not.
class ForwardDepthPass : public Pass
{
public:
    void create(Context& ctx, RenderState& state) override;
    void destroy(Context& ctx) override;
    void declare(ResourceBuilder& b, RenderState& state) override;
    void record(RecordContext& ctx, RenderState& state) override;
    const char* name() const override { return "forwardDepth"; }

private:
    Pipeline pipeline_;
    ResourceHandle depth_handle_ = kInvalidHandle;
    ResourceHandle depth_resolve_handle_ = kInvalidHandle;
};

// The forward path's shading pass: one draw per opaque instance, shaded in place.
class ForwardColorPass : public Pass
{
public:
    void create(Context& ctx, RenderState& state) override;
    void destroy(Context& ctx) override;
    void declare(ResourceBuilder& b, RenderState& state) override;
    void record(RecordContext& ctx, RenderState& state) override;
    const char* name() const override { return "forwardColor"; }

private:
    Pipeline pipeline_;
    SingleSamplerSet ao_set_;
    Context* ctx_ = nullptr;
    std::array<std::array<VkImageView, 1>, kMaxFramesInFlight> cached_views_{};
    std::array<std::array<VkImageLayout, 1>, kMaxFramesInFlight> cached_layouts_{};
    // The attachments this pass draws into, captured in declare().
    //
    // They cannot be read back from the output slots at record time: every pass declares
    // before any pass records, and the transparent pass republishes the colour slot with the
    // resolved image -- so a later reader of the slot would find the wrong target.
    ResourceHandle color_handle_ = kInvalidHandle;
    ResourceHandle velocity_handle_ = kInvalidHandle;
    ResourceHandle depth_handle_ = kInvalidHandle;
};

// Alpha-blended geometry, in both paths.
//
// One class for both because the pass is the same in both: it runs after the opaque image
// exists, tests against that depth without writing it, and blends into the HDR target. It is
// the last writer of the colour and motion targets, which is why the forward path's resolve
// happens here.
class TransparentPass : public Pass
{
public:
    void create(Context& ctx, RenderState& state) override;
    void destroy(Context& ctx) override;
    void declare(ResourceBuilder& b, RenderState& state) override;
    void record(RecordContext& ctx, RenderState& state) override;
    const char* name() const override { return "transparent"; }

private:
    Pipeline pipeline_;
    SingleSamplerSet ao_set_;
    Context* ctx_ = nullptr;
    std::array<std::array<VkImageView, 1>, kMaxFramesInFlight> cached_views_{};
    std::array<std::array<VkImageLayout, 1>, kMaxFramesInFlight> cached_layouts_{};
    // Captured in declare(); see ForwardColorPass for why the slots cannot be read here.
    ResourceHandle color_target_ = kInvalidHandle;
    ResourceHandle velocity_target_ = kInvalidHandle;
    ResourceHandle color_resolve_ = kInvalidHandle;
    ResourceHandle velocity_resolve_ = kInvalidHandle;
    ResourceHandle depth_handle_ = kInvalidHandle;
};

} // namespace vkengine
