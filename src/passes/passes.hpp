#pragma once

#include "core/shader_config.hpp"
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
        int32_t use_lod = 1; // 1 = pick LOD by angular size; 0 = force LOD0
        float lod_threshold = 0.018f;
        int32_t view_index = 0;
        int32_t collect_stats = 0; // 1 = accumulate this view's cull diagnostic counters
        int32_t use_chunk_cull = 1; // 1 = test the spatial cell before the object
        int32_t use_hiz = 1; // 0 = ignore the decisions, 1 = apply them, 2 = count only
        int32_t count_hiz = 0; // 1 = count this view's applied decisions
        uint32_t stats_base = 0; // first counter of this view's block, in cullStats
        // 1 = write every instance's command at its own slot and let the draw count say how
        // many slots to read, instead of compacting with the atomic counter. The draw order is
        // then a function of the scene rather than of the race, which is what makes a frame
        // reproducible: two instances at exactly equal depth are decided by draw order, and an
        // order that depends on a race makes the colour depend on one too.
        int32_t deterministic = 0;
        uint32_t object_count = 0; // instances to process; the dispatch's tail is padding
    };
    static_assert(sizeof(CullPC) == 56);

    // Byte size of the push-constant range this pass needs; checked against the device
    // limit before the pipeline is created.
    static constexpr uint32_t kPushConstantSize = sizeof(CullPC);

private:
    Pipeline pipeline_;
    static constexpr uint32_t kWorkgroup = 64;
    // Set 1: the two things this pass reads besides the scene data -- the previous frame's
    // depth copy (for the diagnostic occlusion estimate) and the occlusion decisions the
    // previous frame made. A separate set because both are per-frame resources owned by the
    // renderer while set 0 is the shared geometry data.
    //
    // One set per frame in flight, like the TAA/SSAO sets: a set a submitted command buffer
    // may still be executing cannot be written, and frames sharing a slot are serialized by
    // the slot's fence, so rewriting the slot's own set is safe.
    VkDescriptorSetLayout depth_layout_ = VK_NULL_HANDLE;
    std::array<VkDescriptorSet, kMaxFramesInFlight> depth_sets_{};
    VkDescriptorPool depth_pool_ = VK_NULL_HANDLE;
    VkSampler depth_sampler_ = VK_NULL_HANDLE;
    // See TaaPass::cached_views_: skip the write when the slot's views and layouts are
    // unchanged, which after the first frame per slot is always. One entry per slot for the
    // depth copy; the decision buffer is a raw handle and is compared on its own.
    std::array<VkImageView, kMaxFramesInFlight> cached_depth_views_{};
    std::array<VkImageLayout, kMaxFramesInFlight> cached_depth_layouts_{};
    std::array<VkBuffer, kMaxFramesInFlight> cached_decision_buffers_{};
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

// Builds the Hi-Z pyramids the cull pass tests against, one dispatch per level.
//
// Two sources, one shader. The camera's pyramid comes from the scene pass's own resolved
// depth -- the same image the depth copy copies, so the pyramid and the copy can never
// disagree. Reading the copy instead would also work, except that the copy's frame-end
// layout is "color attachment" (the cull reads it at the start of the next frame, the depth
// copy pass writes it here), and a second reader after the writer would leave it in the
// read layout and break that assumption. Each cascade's pyramid comes from that cascade's
// layer of the shadow map this frame just rendered, with the light's orthographic
// projection coefficients.
//
// The cascades' pyramids are built *after* the shadow pass that fills their source, so the
// cull pass of the next frame with this slot is what reads them: same cross-frame direction
// as the camera's, one pass later in the frame.
//
// The pyramids are persistent per frame in flight, like the depth copy, because the cull
// pass of a later frame reads them: the frames that touch one slot's pyramids are the ones
// serialized by that slot's fence.
class HiZBuildPass : public Pass
{
public:
    // One pyramid per source: index 0 is the camera's, 1..kVkShadowCascades are the
    // cascades'. The descriptor sets and the level chains are indexed by it.
    static constexpr uint32_t kSourceCount = 1 + kVkShadowCascades;

    void create(Context& ctx, RenderState& state) override;
    void destroy(Context& ctx) override;
    void declare(ResourceBuilder& b, RenderState& state) override;
    void record(RecordContext& ctx, RenderState& state) override;
    const char* name() const override { return "hizBuild"; }

    struct HiZBuildPC
    {
        // The inverse of the source projection's depth mapping. Which of the two formulas
        // applies is decided by `ortho`; see hiz_build.comp.glsl.
        float proj_a = 0.0f;
        float proj_b = 0.0f;
        int32_t level = 0;
        int32_t ortho = 0;
    };
    static_assert(sizeof(HiZBuildPC) == 16);

private:
    Context* ctx_ = nullptr;
    Pipeline pipeline_;
    VkDescriptorSetLayout layout_ = VK_NULL_HANDLE;
    VkDescriptorPool pool_ = VK_NULL_HANDLE;
    VkSampler depth_sampler_ = VK_NULL_HANDLE;
    std::array<std::array<VkDescriptorSet, kSourceCount>, kMaxFramesInFlight> sets_{};
    std::array<std::array<VkImageView, kSourceCount>, kMaxFramesInFlight> cached_depth_views_{};
    std::array<std::array<VkImageLayout, kSourceCount>, kMaxFramesInFlight> cached_depth_layouts_{};
    // The pyramids' views are fixed per slot once created, so a set is written on the
    // slot's first frame and whenever the source view moves (the camera's source is a
    // transient whose view can change when the pool reallocates; the cascade layers' views
    // do not).
    std::array<std::array<bool, kSourceCount>, kMaxFramesInFlight> set_initialized_{};

    // The source a set is bound to: the resolved scene depth, or a cascade's shadow layer.
    struct BuildSource
    {
        ResourceHandle handle = kInvalidHandle; // graph handle of the source image
        uint32_t pyramid_index = 0; // index into the renderer's pyramid arrays
        uint32_t levels = 0; // levels in that pyramid's chain
        // The *full* resolution the pyramid was sized from (the render extent, or the shadow
        // map side): the per-level dispatch size comes from it through the same rule the
        // image was created with, so the two cannot drift.
        uint32_t level0_width = 0;
        uint32_t level0_height = 0;
        float proj_a = 0.0f;
        float proj_b = 0.0f;
        bool ortho = false;
    };
};

// Decides occlusion, at the end of the frame, from the frame's own depth.
//
// This is where the occlusion test lives. It runs after the Hi-Z build (it reads the
// pyramids that pass just filled: the camera's from the resolved depth, each cascade's from
// the shadow map layer this frame rendered) and after the scene pass, so the depth it tests
// is complete and its own decisions cannot have thinned it. The bits it leaves behind are
// what the cull pass of the next frame to use this slot applies.
//
// It replaced a cull-pass test against the depth of three slots back plus a validation pass
// that re-ran the same test against the current depth. The re-test was vacuous -- it called
// the same function on the same input -- and the thing it was standing in for is checked
// directly instead, by comparing a frame rendered with the decisions against one without.
// Applies the camera's occlusion decisions to the transparent draw list.
//
// That list is built and sorted on the CPU -- back to front, because that order is the
// blending result -- so applying a decision to it is not a compaction: this pass walks it in
// place and sets instanceCount to zero for the entries a decision proved hidden. An indirect
// command with no instances draws nothing, the survivors keep their positions, and the order
// the CPU established is untouched.
//
// It runs after the cull pass (which is the frame's first user of both buffers it touches) and
// before the scene pass, which is what draws the list. The decisions it applies are the
// camera's, from the previous frame, under the same "is it still inside the certified sphere"
// rule the opaque path uses.
class TransparentCullPass : public Pass
{
public:
    void create(Context& ctx, RenderState& state) override;
    void destroy(Context& ctx) override;
    void declare(ResourceBuilder& b, RenderState& state) override;
    void record(RecordContext& ctx, RenderState& state) override;
    const char* name() const override { return "transparentCull"; }

    struct TransparentCullPC
    {
        uint32_t count = 0; // entries in this frame's list
        uint32_t stats_base = 0xffffffffu; // first counter of the camera view's block
        uint32_t use_hiz = 1; // 0 = leave the list alone, 1 = empty it, 2 = count only
        uint32_t pad = 0;
    };
    static_assert(sizeof(TransparentCullPC) == 16);

private:
    Context* ctx_ = nullptr;
    Pipeline pipeline_;
    VkDescriptorSetLayout layout_ = VK_NULL_HANDLE;
    VkDescriptorPool pool_ = VK_NULL_HANDLE;
    // One set per frame in flight: the list is this slot's and the decisions are this slot's.
    std::array<VkDescriptorSet, kMaxFramesInFlight> sets_{};
    // Both handles are per slot and can move when the object capacity changes, so the set is
    // rewritten when they do rather than assumed.
    std::array<VkBuffer, kMaxFramesInFlight> cached_list_{};
    std::array<VkBuffer, kMaxFramesInFlight> cached_decisions_{};
};

class HiZDecidePass : public Pass
{
public:
    void create(Context& ctx, RenderState& state) override;
    void destroy(Context& ctx) override;
    void declare(ResourceBuilder& b, RenderState& state) override;
    void record(RecordContext& ctx, RenderState& state) override;
    const char* name() const override { return "hizDecide"; }

    struct HiZDecidePC
    {
        int32_t view_count = 0; // how many views this frame has (camera + cascades rendered)
        int32_t view_mask = 1; // bit v set = view v takes part
        float near_plane = 0.1f; // the camera's near plane, for the perspective radius bound
        uint32_t stats_base = 0; // first counter of view 0's block, in cullStats
        uint32_t stats_stride = 0; // counters per view block (kCullStatCount)
        // Multiple of the observed per-frame displacement that the certificate adds to the
        // instance's own radius, i.e. how much room the region is given to grow between the
        // decision and its application. VKENGINE_HIZ_MOTION_MARGIN overrides it; 0 certifies
        // only the instance's current sphere, which is what makes the cull pass's
        // "it left the certified region" branch reachable for a moving instance.
        float motion_margin = 2.0f;
    };
    static_assert(sizeof(HiZDecidePC) == 24);

private:
    Context* ctx_ = nullptr;
    Pipeline pipeline_;
    VkDescriptorSetLayout layout_ = VK_NULL_HANDLE;
    VkDescriptorPool pool_ = VK_NULL_HANDLE;
    // One set per frame in flight: the four pyramids are this slot's, and the decision
    // buffer written here is this slot's, while a set a submitted command buffer may still
    // be using cannot be rewritten.
    std::array<VkDescriptorSet, kMaxFramesInFlight> sets_{};
    // The pyramid views are fixed per slot, but the *source* of the camera's chain is a
    // transient whose view can move when the pool reallocates, and the decision buffer is a
    // per-slot handle: both are compared before rewriting the set.
    std::array<std::array<VkImageView, kVkCullViewCount>, kMaxFramesInFlight> cached_views_{};
    std::array<std::array<VkImageLayout, kVkCullViewCount>, kMaxFramesInFlight> cached_layouts_{};
    std::array<VkBuffer, kMaxFramesInFlight> cached_decision_buffers_{};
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
        glm::vec4 proj; // x = tan(fov/2), y = aspect * tan(fov/2), z = near, w = far
        // Non-zero marks every tile as overflowed; see cluster.comp.glsl. It is the diagnostic
        // that makes the per-tile fallback reachable without a scene built to trigger it.
        uint32_t force_overflow = 0;
        uint32_t pad[3] = {0, 0, 0};
    };
    static_assert(sizeof(ClusterPC) == 48);

private:
    Pipeline pipeline_;
    // A layout with no bindings. The compute stage declares the frame block at set 1 and the
    // light buffers at set 3 -- the same indices every other stage uses for them -- so the
    // pipeline layout needs something at sets 0 and 2 even though nothing is bound there.
    VkDescriptorSetLayout empty_set_layout_ = VK_NULL_HANDLE;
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
};

// The scene itself -- the backdrop, the G-Buffer, the shading and the transparent
// composite -- lives in deferred.hpp and forward.hpp. It used to be one class here that drew
// all of it in a single forward pass; the hybrid path splits it, and the split is along the
// line between recording a surface and shading one.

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

    // The history pair is the one extent-sized resource this pass owns, and it is the only
    // one in the whole pass set. Splitting it out is what lets a swapchain recreate rebuild
    // what actually depends on the extent without recompiling and recreating thirteen
    // passes' pipelines, which do not. create()/destroy() call these; the resize path calls
    // them directly.
    void create_history(Context& ctx, RenderState& state);
    void destroy_history(Context& ctx);

    // Flips the ping-pong index at the end of the frame that wrote it.
    //
    // The pair is shared by every frame in flight rather than replicated per slot, unlike
    // the depth copy and the Hi-Z pyramids. The reason is temporal, not structural: TAA
    // reprojects the *immediately preceding* frame's history, and the motion vectors it
    // reprojects by describe one frame of camera motion. A history three slots old would
    // be a three-frame-old image moved by a one-frame motion vector, which lands it
    // somewhere else -- that is a visible flicker, not a subtle error. Per-slot would also
    // make each slot an independent accumulation chain, so the three chains would present
    // different phases of the same effect on consecutive frames.
    //
    // What makes the shared pair safe is the frame timeline semaphore in draw_frame: it
    // orders each submission after the one whose history it reads.
    void advance() { history_index_ ^= 1; }

private:
    Pipeline pipeline_;
    VkDescriptorSetLayout set_layout_ = VK_NULL_HANDLE;
    VkDescriptorPool pool_ = VK_NULL_HANDLE;
    std::array<VkDescriptorSet, kMaxFramesInFlight> sets_{};
    VkSampler sampler_ = VK_NULL_HANDLE;
    // One ping-pong pair, shared by every frame in flight; see advance() for why it is not
    // replicated per slot. The cross-frame hazard this creates (frame N+1 reads what frame
    // N wrote, frame N+2 writes what frame N wrote) is ordered by the frame timeline
    // semaphore, not by a slot fence.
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
    std::array<std::array<VkImageView, 4>, kMaxFramesInFlight> cached_views_{};
    std::array<std::array<VkImageLayout, 4>, kMaxFramesInFlight> cached_layouts_{};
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
    Pipeline up_pipeline_; // two samplers: fine level + coarser level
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
        glm::vec4 proj; // x = tan(fov/2), y = aspect*tan(fov/2), z = near, w = far
        glm::vec4 params; // x = radius, y = intensity, z = bias, w = unused
    };
    static_assert(sizeof(SsaoPC) == 48);

private:
    Pipeline pipeline_; // hemisphere sampling -> raw AO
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
