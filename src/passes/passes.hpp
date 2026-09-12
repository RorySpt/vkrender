#pragma once

#include "core/hiz_config.hpp"
#include "graph/pass.hpp"
#include "backend/pipeline.hpp"

#include <array>

namespace vkengine
{

// Frustum-cull objects into per-view indirect draw buffers (compute). One dispatch
// per cull view: the camera view (LOD-selecting, drives the opaque/transparent
// draws) and one per shadow cascade (LOD0, so the shadow map never receives a
// decimated mesh just because the camera is far away).
class CullPass : public Pass
{
public:
    void create(Context& ctx, RenderState& state) override;
    void destroy(Context& ctx) override;
    void declare(ResourceBuilder& b, RenderState& state) override;
    void record(RecordContext& ctx, RenderState& state) override;
    const char* name() const override { return "cull"; }

    // Mirrors the push_constant block in cull.comp.glsl. See the note there for why the
    // block is padded the way it is.
    //
    // The layout has to agree with the std430 block exactly: a mismatch is silently wrong
    // values, not an error. Everything per *view* (the planes, the matrices, the viewport)
    // lives in binding 8 instead, which is what keeps this block at 48 bytes -- inside the
    // guaranteed 128.
    struct CullPC
    {
        glm::vec4 camera_pos{0.0f}; // xyz = eye position (LOD distance origin)
        int32_t use_lod = 1;        // 1 = pick LOD by angular size; 0 = force LOD0
        float lod_threshold = 0.018f;
        int32_t view_index = 0;
        int32_t collect_stats = 0;  // 1 = accumulate the cull diagnostic counters
        int32_t use_chunk_cull = 1; // 1 = test the spatial cell before the object
        int32_t use_hiz = 1;        // 0 = off, 1 = reject, 2 = count only (for validation)
        int32_t write_reject_list = 0; // 1 = record rejections for the validation pass
        float near_plane = 0.1f;    // the projection's near plane, for the radius bound
    };
    static_assert(sizeof(CullPC) == 48);

    // Byte size of the push-constant range this pass needs; checked against the device
    // limit before the pipeline is created.
    static constexpr uint32_t kPushConstantSize = sizeof(CullPC);

private:
    Pipeline pipeline_;
    static constexpr uint32_t kWorkgroup = 64;
    // Set 1: this frame's depth copy, which the cull pass is the only reader of. A
    // separate set because the image is external and its view/layout are resolved per
    // frame from the graph, while set 0 is the renderer's per-frame geometry data.
    //
    // One set per frame in flight, like the TAA/SSAO sets: a set that a submitted
    // command buffer may still be executing cannot be written, and the same set bound by
    // three frames in flight is exactly that. Frames sharing a slot are serialized by the
    // slot's fence, so rewriting the slot's own set is safe.
    VkDescriptorSetLayout depth_layout_ = VK_NULL_HANDLE;
    std::array<VkDescriptorSet, kMaxFramesInFlight> depth_sets_{};
    VkDescriptorPool depth_pool_ = VK_NULL_HANDLE;
    VkSampler depth_sampler_ = VK_NULL_HANDLE;
    // See TaaPass::cached_views_: skip the write when the slot's views and layouts are
    // unchanged, which after the first frame per slot is always. Two entries per slot: the
    // depth copy and the Hi-Z pyramid.
    std::array<std::array<VkImageView, 2>, kMaxFramesInFlight> cached_depth_views_{};
    std::array<std::array<VkImageLayout, 2>, kMaxFramesInFlight> cached_depth_layouts_{};
    // RecordContext exposes the command buffer and graph resources but not the device, and
    // the depth set is rewritten during record().
    Context* ctx_ = nullptr;
};

// Copies the resolved scene depth into a persistent image once per frame.
//
// This exists so the cull pass can estimate occlusion. Cull runs before the scene pass, so
// it cannot read the depth the scene pass is about to write -- that is a cycle in the graph
// -- and a previous frame's depth living in a transient image cannot be relied on either,
// because transient memory is reused within the frame. A persistent copy, written after the
// scene pass and read by the *next* frame's cull, is the resource that breaks the cycle.
// The renderer owns one copy per frame in flight, so the frames that read and write a copy
// are the ones that share a frame slot, which the slot's fence already serializes.
class DepthCopyPass : public Pass
{
public:
    void create(Context& ctx, RenderState& state) override;
    void destroy(Context& ctx) override;
    void declare(ResourceBuilder& b, RenderState& state) override;
    void record(RecordContext& ctx, RenderState& state) override;
    const char* name() const override { return "depthCopy"; }

private:
    Context* ctx_ = nullptr;
    Pipeline pipeline_;
    VkSampler sampler_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout layout_ = VK_NULL_HANDLE;
    VkDescriptorPool pool_ = VK_NULL_HANDLE;
    // Per frame in flight: the source is a transient whose view can change when the pool
    // reallocates, so the set is written whenever the view moves -- but never while the
    // slot's own command buffer may still be reading it.
    std::array<VkDescriptorSet, kMaxFramesInFlight> sets_{};
    std::array<VkImageView, kMaxFramesInFlight> cached_views_{};
    std::array<VkImageLayout, kMaxFramesInFlight> cached_layouts_{};
};

// Builds the Hi-Z pyramid the cull pass tests against, one dispatch per level.
//
// The source is the scene pass's own resolved depth -- the same image the depth copy
// copies, so the pyramid and the copy can never disagree. Reading the copy instead would
// also work, except that the copy's frame-end layout is "color attachment" (the cull reads
// it at the start of the next frame, the depth copy pass writes it here), and a second
// reader after the writer would leave it in the read layout and break that assumption.
//
// The pyramid is persistent per frame in flight, like the depth copy, because the cull
// pass of a later frame reads it: the frames that touch one slot's pyramid are the ones
// serialized by that slot's fence.
class HiZBuildPass : public Pass
{
public:
    void create(Context& ctx, RenderState& state) override;
    void destroy(Context& ctx) override;
    void declare(ResourceBuilder& b, RenderState& state) override;
    void record(RecordContext& ctx, RenderState& state) override;
    const char* name() const override { return "hizBuild"; }

    struct HiZBuildPC
    {
        // distance = b / (depth + a): the inverse of the projection's depth mapping.
        float proj_a = 0.0f;
        float proj_b = 0.0f;
        int32_t level = 0;
        int32_t levels = 0;
    };
    static_assert(sizeof(HiZBuildPC) == 16);

private:
    Context* ctx_ = nullptr;
    Pipeline pipeline_;
    VkDescriptorSetLayout layout_ = VK_NULL_HANDLE;
    VkDescriptorPool pool_ = VK_NULL_HANDLE;
    VkSampler depth_sampler_ = VK_NULL_HANDLE;
    std::array<VkDescriptorSet, kMaxFramesInFlight> sets_{};
    std::array<VkImageView, kMaxFramesInFlight> cached_depth_views_{};
    std::array<VkImageLayout, kMaxFramesInFlight> cached_depth_layouts_{};
    // The pyramid's views are fixed per slot once created, so the set is written on the
    // slot's first frame and whenever the depth view moves.
    std::array<bool, kMaxFramesInFlight> set_initialized_{};
};

// Re-tests the cull pass's rejections against the current frame's pyramid.
//
// Always registered, dispatched with zero groups when the check is off: a pass that is
// sometimes in the graph and sometimes not makes the graph dump and the timestamp table
// differ between two runs that should be comparable.
class HiZValidatePass : public Pass
{
public:
    void create(Context& ctx, RenderState& state) override;
    void destroy(Context& ctx) override;
    void declare(ResourceBuilder& b, RenderState& state) override;
    void record(RecordContext& ctx, RenderState& state) override;
    const char* name() const override { return "hizValidate"; }

    struct HiZValidatePC
    {
        int32_t view_index = 0;
        float proj_scale = 1.0f;
        float near_plane = 0.1f;
        float bias_ratio = 0.01f;
    };
    static_assert(sizeof(HiZValidatePC) == 16);

private:
    Context* ctx_ = nullptr;
    Pipeline pipeline_;
    VkDescriptorSetLayout layout_ = VK_NULL_HANDLE;
    VkDescriptorPool pool_ = VK_NULL_HANDLE;
    std::array<VkDescriptorSet, kMaxFramesInFlight> sets_{};
    std::array<VkImageView, kMaxFramesInFlight> cached_views_{};
    std::array<VkImageLayout, kMaxFramesInFlight> cached_layouts_{};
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
        glm::mat4 prev_view_proj;
    };
    static_assert(sizeof(SkyPC) == 128);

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

// Temporal anti-aliasing: composite SSAO into the current HDR sample, reproject
// a ping-pong history along motion vectors, clamp to the current neighborhood,
// and blend. Including SSAO here keeps its depth-derived edges temporally stable.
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
    bool history_valid_ = false;
    Context* ctx_ = nullptr;
    ResourceHandle history_read_ = kInvalidHandle;
    ResourceHandle history_write_ = kInvalidHandle;
    ResourceHandle output_handle_ = kInvalidHandle;
    // Descriptor-write cache: skip vkUpdateDescriptorSets when the bound views
    // and layouts did not change since the last frame. Indexed by frame slot
    // because the set being written is per-frame (sets_[frame_index]); a single
    // shared cache would let frame 0's write suppress frame 1's, leaving
    // sets_[1] never initialized.
    std::array<std::array<VkImageView, 5>, kMaxFramesInFlight> cached_views_{};
    std::array<std::array<VkImageLayout, 5>, kMaxFramesInFlight> cached_layouts_{};
};

// Multi-stage bloom: the HDR input is downsampled through half / quarter /
// eighth resolution with a wide tent filter, then upsampled and accumulated
// back to half resolution. The post pass bilinearly samples that result.
// All stages run inside one graph pass; the intermediate layout transitions
// are inserted by the pass itself.
class BloomPass : public Pass
{
public:
    void create(Context& ctx, RenderState& state) override;
    void destroy(Context& ctx) override;
    void declare(ResourceBuilder& b, RenderState& state) override;
    void record(RecordContext& ctx, RenderState& state) override;
    const char* name() const override { return "bloom"; }

private:
    Pipeline down_pipeline_; // single sampler, wide tent at 2x2 source texels
    Pipeline up_pipeline_;   // two samplers: fine level + coarser level
    VkDescriptorSetLayout set_layout_ = VK_NULL_HANDLE;
    VkDescriptorPool pool_ = VK_NULL_HANDLE;
    // One set per stage per frame: updating a set that is already bound in the
    // command buffer being recorded is illegal, and the stages run back-to-back.
    static constexpr uint32_t kStages = 4;
    std::array<VkDescriptorSet, kMaxFramesInFlight * kStages> stage_sets_{};
    VkSampler sampler_ = VK_NULL_HANDLE;
    Context* ctx_ = nullptr;
    ResourceHandle half_handle_ = kInvalidHandle;
    ResourceHandle quarter_handle_ = kInvalidHandle;
    ResourceHandle eighth_handle_ = kInvalidHandle;
    ResourceHandle up_handle_ = kInvalidHandle;
    // Tracks what each stage's set currently points at so unchanged bindings
    // skip vkUpdateDescriptorSets once the pool is warm.
    std::array<std::array<VkImageView, 2>, kMaxFramesInFlight * kStages> set_views_{};
    std::array<std::array<VkImageLayout, 2>, kMaxFramesInFlight * kStages> set_layouts_{};
};

// Tonemap (ACES) the TAA output to the swapchain, compositing the half-res
// bloom result, contrast/saturation and sharpen. SSAO is already accumulated
// into the TAA output so it cannot jitter independently of the scene color.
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
    // Per-frame-set descriptor cache (see TaaPass for why it is indexed by slot).
    std::array<std::array<VkImageView, 2>, kMaxFramesInFlight> cached_views_{};
    std::array<std::array<VkImageLayout, 2>, kMaxFramesInFlight> cached_layouts_{};
};

// Screen-space ambient occlusion: sample the resolved depth in a hemisphere,
// emitting a raw AO factor that is then bilaterally blurred (depth-aware 5x5)
// before the TAA pass consumes and temporally accumulates it.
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
        glm::vec4 jitter; // xy = current projection jitter in NDC units
        glm::vec4 proj;   // x = tan(fov/2), y = aspect*tan(fov/2), z = near, w = far
        glm::vec4 params; // x = radius, y = intensity, z = bias, w = unused
    };
    static_assert(sizeof(SsaoPC) == 48);

private:
    Pipeline pipeline_;      // hemisphere sampling -> raw AO
    Pipeline blur_pipeline_; // depth-aware bilateral blur -> final AO
    VkDescriptorSetLayout set_layout_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout blur_set_layout_ = VK_NULL_HANDLE;
    VkDescriptorPool pool_ = VK_NULL_HANDLE;
    VkDescriptorPool blur_pool_ = VK_NULL_HANDLE;
    std::array<VkDescriptorSet, kMaxFramesInFlight> sets_{};
    std::array<VkDescriptorSet, kMaxFramesInFlight> blur_sets_{};
    VkSampler sampler_ = VK_NULL_HANDLE;
    Context* ctx_ = nullptr;
    ResourceHandle ao_raw_handle_ = kInvalidHandle;
    ResourceHandle ao_handle_ = kInvalidHandle;
    // Per-frame-set descriptor caches (see TaaPass for why they are indexed by slot).
    std::array<std::array<VkImageView, 2>, kMaxFramesInFlight> cached_views_{};
    std::array<std::array<VkImageLayout, 2>, kMaxFramesInFlight> cached_layouts_{};
    std::array<std::array<VkImageView, 2>, kMaxFramesInFlight> blur_cached_views_{};
    std::array<std::array<VkImageLayout, 2>, kMaxFramesInFlight> blur_cached_layouts_{};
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
