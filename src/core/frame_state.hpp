#pragma once

#include "core/renderer_config.hpp"
#include "core/shader_config.hpp"
#include "core/vk_types.hpp"
#include "backend/camera.hpp"
#include "backend/scene.hpp"
#include "graph/render_graph.hpp"

namespace vkengine
{

// Number of directional-light shadow cascades and the cull views that follow from it live
// in shader_config.hpp with the other constants the shaders also see (kVkShadowCascades,
// kVkCullViewCount, kVkCameraCullView).

// Per-view cull data, as the shader sees it. A storage buffer rather than a push
// constant: the six planes plus the two matrices are per *view* and there are four views, so
// they do not fit in the guaranteed 128-byte push-constant block.
//
// The layout is mirrored by CullViewData in src/shaders/scene_types.glsl, field for field
// and in the same order. The size is pinned here because a field that exists on one side
// only does not fail to compile -- it shifts every view after the first, and the shader then
// tests against another view's planes. That is exactly what happened while this pass was
// being moved to the end of the frame: the GLSL struct lost prev_view_proj and this one kept
// it, so view 0 looked right (its planes and matrix are at the start) while the cascades
// rejected arbitrary things.
struct CullViewData
{
    glm::vec4 planes[6]{};
    // The same matrix the planes were extracted from. The occlusion estimate projects an
    // instance centre with it, and the decision pass uses it to place an instance's screen
    // rectangle in the space the pyramid was built in.
    glm::mat4 view_proj{1.0f};
    // The projection alone. Turning a sampled depth back into a distance needs the
    // projection's Z coefficients, and they cannot be read off view_proj: the element
    // view_proj[3][2] is a*view[3][2] + b, i.e. the projection constant plus a term with
    // the camera's own translation in it. Comparing depths directly is not an option
    // either: an instance's extent is a world-space length, and the same NDC offset means
    // a different length at every distance.
    glm::mat4 proj{1.0f};
    // xy = viewport extent in pixels, z = 1 to run the occlusion estimate (camera view
    // only), w = the relative depth bias the occlusion test applies.
    glm::vec4 viewport{0.0f};
};
static_assert(sizeof(CullViewData) == 240, "CullViewData must match the std430 layout in scene_types.glsl");

// Spatial chunk bounds, as the cull pass sees them. min/max rather than a centre and
// radius: the coarse test is a box against the view's planes, and a sphere around a
// wide flat cell would be much larger than the cell itself.
struct ChunkBounds
{
    glm::vec4 min{0.0f};
    glm::vec4 max{0.0f}; // w unused, kept for alignment
};

// Graph pass slots, in registration order. Renderer::build_graph() registers the
// passes in this order; PassId::Count also drives the per-pass timestamp table and
// the debug overlay, so adding a pass in one place and forgetting another becomes
// a compile error instead of a silent overflow.
enum class PassId : uint32_t
{
    Cull = 0,
    TransparentCull,
    Cluster,
    Shadow,
    // The backdrop. It writes the HDR target and the background motion vectors, and runs
    // before the geometry so the geometry simply covers the pixels it claimed -- the same
    // order the forward path always used, now shared with the deferred one instead of
    // being a special case inside its scene pass.
    Sky,
    // The deferred path's geometry pass: records the surface into the G-Buffer.
    GBuffer,
    // The forward path's geometry passes: depth first (so the screen-space occlusion has
    // a depth to read and the colour pass has one to test against), then colour.
    ForwardDepth,
    // Screen-space occlusion, between the depth and whoever shades. One slot for both
    // paths: it reads the same resolved depth either way.
    Ssao,
    // The deferred path's shading pass, and the forward path's.
    DeferredLighting,
    ForwardColor,
    // Alpha-blended geometry, in both paths. It reads the opaque depth and never writes it, and
    // it is the pass that resolves the forward path's multisampled colour and motion targets --
    // being their last writer is what makes it the right place for that.
    Transparent,
    DepthCopy,
    HiZBuild,
    HiZDecide,
    Taa,
    Bloom,
    Post,
    Ui,
    Count,
};

// Cross-pass resource handoff slots. Deliberately NOT indexed by PassId: a pass can
// publish more than one resource - the scene pass produces the resolved color, the
// resolved velocity and the resolved depth, consumed by different passes - so a
// per-pass slot would alias them into one entry. Each slot names its resource and
// the pass that fills it.
enum class OutputSlot : uint32_t
{
    DepthCopy = 0, // CullPass publishes it (it is the frame's first user of the copy);
                   // DepthCopyPass writes it after the geometry passes
    ShadowMap, // ShadowPass
    SceneColor, // SkyPass publishes it and owns the clear; DeferredLighting/ForwardColor/
                // Transparent append to it (TAA reads the result)
    SceneVelocity, // SkyPass, the geometry passes overwrite the pixels they cover (TAA)
    SceneDepth, // GBufferPass or ForwardDepthPass, resolved single-sample (SSAO, TAA, depth copy)
    // The depth *attachment* the geometry passes test against. It is the same image as
    // SceneDepth on the deferred path (which records at one sample) and the multisampled one
    // on the forward path, where the colour pass rasterizes at that sample count and so must
    // test against the depth that was rasterized with it.
    SceneDepthAttachment,
    // The single-sample targets the forward path's multisampled colour and motion buffers
    // resolve into. Declared by the sky pass, which knows the sample count, and resolved by
    // the transparent pass, which is the last writer of both.
    SceneColorResolve,
    SceneVelocityResolve,
    // The deferred path's surface record. Published by GBufferPass and read by
    // DeferredLightingPass; unused (and never declared) on the forward path.
    GBufferBase,
    GBufferSurface,
    GBufferEmission,
    Ao, // SsaoPass, blurred factor (TAA, and the forward colour pass)
    TaaOutput, // TaaPass (Bloom)
    Bloom, // BloomPass, half-res (Post)
    Present, // PostPass, swapchain image (final graph resource)
    Count,
};

// One frustum the GPU cull pass tests against. View 0 is the camera (drives the
// opaque/transparent draw lists and LOD selection); views 1..kVkShadowCascades are
// the light's cascades, which need their own draw lists: reusing the camera's
// would both miss casters behind the camera and drag the camera's LOD choice into
// the shadow map. The count and the camera index are in shader_config.hpp, because the
// decision pass exports the count to GLSL.

// Counters the cull pass keeps per view, in one block per view: the diagnostic funnel
// ([0] slots considered, [1] coarse-cell rejections, [2] sphere rejections, [3] transparent,
// [4] emitted, [5] the single-sample occlusion estimate), the occlusion rejections this view
// applied ([6]), the decisions the decision pass made for it ([7], which the *next* frame to
// use this slot applies), and the decisions it withheld because the instance had moved since
// ([8]). [9] and [10] are the transparent list's: the decisions made about it (camera view
// only, since that list is drawn by the camera alone) and the entries the transparent cull
// emptied with them. The block is a stride, not just a size: the counters of view v start at
// v * kCullStatCount, so the per-view dispatches and the decision pass write separate
// funnels instead of overwriting each other's.
inline constexpr uint32_t kCullStatCount = 11;

struct CullView
{
    glm::vec4 planes[6]{}; // world space: xyz = inward normal, w = distance
    glm::mat4 view_proj{1.0f}; // the matrix those planes were derived from
    // The projection alone, which the occlusion tests need for two things: turning a sampled
    // depth back into a distance, and bounding an instance's size on screen. It is the
    // camera's perspective projection for view 0 and the light's orthographic one for the
    // cascades, and the tests tell them apart by proj[2][3] (perspective keeps -1 there,
    // orthographic 0) rather than by a flag that could disagree with the matrix.
    glm::mat4 proj{1.0f};
    // xy = viewport extent in pixels, z = 1 to run the occlusion estimate (camera view
    // only), w = the occlusion test's relative depth bias.
    glm::vec4 viewport{0.0f};
    VkBuffer indirect = VK_NULL_HANDLE;
    VkBuffer count = VK_NULL_HANDLE;
};

// One instance's occlusion decision, as the decision pass leaves it for the next frame to
// apply. Mirrors HizDecision in src/shaders/scene_types.glsl.
struct HizDecision
{
    glm::uvec4 bits{0u}; // one bit per cull view; bit v set = view v proved it hidden
    glm::vec4 sphere{0.0f}; // xyz = certified world centre, w = certified radius
};
static_assert(sizeof(HizDecision) == 32, "HizDecision must match the std430 layout in scene_types.glsl");

// Per-frame GPU resources: command buffer, semaphores/fence, and the host-visible
// UBO + object/indirect/draw-count buffers with their descriptor sets.
struct Frame
{
    VkCommandPool cmd_pool = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkSemaphore image_available = VK_NULL_HANDLE;
    VkFence in_flight = VK_NULL_HANDLE;
    VkBuffer ubo_buffer = VK_NULL_HANDLE;
    VmaAllocation ubo_alloc = VK_NULL_HANDLE;
    void* ubo_mapped = nullptr;
    VkDescriptorSet ubo_set = VK_NULL_HANDLE;
    VkBuffer object_buffer = VK_NULL_HANDLE; // ObjectData[] SSBO (host-visible)
    VmaAllocation object_alloc = VK_NULL_HANDLE;
    void* object_mapped = nullptr;
    // Whether this frame's object buffer has received the static prefix. The prefix
    // never changes after startup, so it is uploaded once per buffer; a frame in
    // flight is only reached on its first turn, which is why this is per-frame state.
    bool object_static_prefix_uploaded = false;
    // Instance index -> storage slot, for the cull pass. The object array is ordered
    // static-first so that the never-changing prefix can be uploaded once, which means
    // an instance's slot is no longer its index; the cull pass reads this to emit the
    // right firstInstance. Written once at startup and after a streamed arrival, since
    // the mapping only changes when the instance list does.
    VkBuffer instance_slot_buffer = VK_NULL_HANDLE;
    VmaAllocation instance_slot_alloc = VK_NULL_HANDLE;
    void* instance_slot_mapped = nullptr;
    uint32_t instance_slot_capacity = 0;
    // Spatial chunks for the coarse culling level: one bounds record per chunk, plus a
    // slot -> chunk map so an invocation finds its cell in one lookup. Both are stable
    // once the scene is loaded, so they are written when the instance list changes
    // rather than per frame.
    VkBuffer chunk_buffer = VK_NULL_HANDLE; // ChunkBounds[]
    VmaAllocation chunk_alloc = VK_NULL_HANDLE;
    void* chunk_mapped = nullptr;
    uint32_t chunk_capacity = 0;
    VkBuffer instance_chunk_buffer = VK_NULL_HANDLE; // uint32 slot -> chunk
    VmaAllocation instance_chunk_alloc = VK_NULL_HANDLE;
    void* instance_chunk_mapped = nullptr;
    uint32_t instance_chunk_capacity = 0;
    // Cull diagnostics, one counter array per cull view, read back for the report.
    // Per-view cull data (CullViewData[]), rewritten every frame because the camera
    // moves: the planes and the projection change with it.
    VkBuffer cull_view_buffer = VK_NULL_HANDLE;
    VmaAllocation cull_view_alloc = VK_NULL_HANDLE;
    void* cull_view_mapped = nullptr;
    uint32_t cull_view_capacity = 0;
    VkBuffer cull_stats_buffer = VK_NULL_HANDLE;
    VmaAllocation cull_stats_alloc = VK_NULL_HANDLE;
    void* cull_stats_mapped = nullptr;
    uint32_t cull_stats_capacity = 0;
    VkBuffer indirect_buffer = VK_NULL_HANDLE; // VkDrawIndexedIndirectCommand[] (GPU)
    VmaAllocation indirect_alloc = VK_NULL_HANDLE;
    VkBuffer draw_count_buffer = VK_NULL_HANDLE; // uint32 draw count (GPU)
    VmaAllocation draw_count_alloc = VK_NULL_HANDLE;
    VkBuffer transparent_indirect_buffer = VK_NULL_HANDLE; // host-visible, sorted transparent draws
    VmaAllocation transparent_indirect_alloc = VK_NULL_HANDLE;
    void* transparent_indirect_mapped = nullptr;
    uint32_t transparent_count = 0;
    // Per-cascade cull output. The shadow pass draws from these instead of the
    // camera's indirect_buffer: a cascade must see geometry the camera cannot
    // (behind it) and must use full-detail geometry, not the camera's LOD pick.
    VkBuffer cascade_indirect_buffer[kVkShadowCascades] = {VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE};
    VmaAllocation cascade_indirect_alloc[kVkShadowCascades] = {VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkBuffer cascade_count_buffer[kVkShadowCascades] = {VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE};
    VmaAllocation cascade_count_alloc[kVkShadowCascades] = {VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkDescriptorSet object_set = VK_NULL_HANDLE; // set 2
};

// Shared state handed to every pass: persistent resources (created once at init)
// plus per-frame data. Passes read what they need; they never touch the Renderer.
struct RenderState
{
    // persistent shared descriptors / layouts (filled at init)
    VkDescriptorSetLayout scene_set_layout = VK_NULL_HANDLE;
    VkDescriptorSetLayout scene_ubo_layout = VK_NULL_HANDLE;
    VkDescriptorSetLayout scene_object_layout = VK_NULL_HANDLE;
    VkDescriptorSetLayout lights_layout = VK_NULL_HANDLE;
    // The handles from here through shadow_cascade_views name a *copy that exists once per
    // frame in flight*. The renderer publishes this frame's slot into them at the top of
    // draw_frame(), so a pass reads the slot's own copy without indexing anything. The
    // copies are what make it safe: up to kMaxFramesInFlight frames are executing at once,
    // and a single shared buffer or image would be overwritten by one frame (by the CPU for
    // the lights, by a dispatch for the tiles, by the shadow pass for the cascades) while
    // another is still reading it. Frames sharing a slot are serialized by that slot's
    // fence, which is what makes one copy per slot sufficient rather than one per frame.
    VkDescriptorSet scene_set = VK_NULL_HANDLE;
    VkDescriptorSet lights_set = VK_NULL_HANDLE;
    VkBuffer geometry_vertex_buffer = VK_NULL_HANDLE;
    VkBuffer geometry_index_buffer = VK_NULL_HANDLE;
    // Tiled-light cluster resources (set 3): point lights + per-tile light list
    // + per-tile grid, shared between the cluster compute pass and the scene shader.
    VkBuffer lights_buffer = VK_NULL_HANDLE;
    VkBuffer tile_list_buffer = VK_NULL_HANDLE;
    VkBuffer tile_grid_buffer = VK_NULL_HANDLE;
    VkFormat color_format = VK_FORMAT_UNDEFINED;
    VkFormat depth_format = VK_FORMAT_UNDEFINED;
    VkFormat velocity_format = VK_FORMAT_UNDEFINED;
    VkFormat ao_format = VK_FORMAT_R8_UNORM; // SSAO factor buffer
    // The G-Buffer's three targets. The base colour is an sRGB format so the hardware
    // applies the same encode on write that the forward path applies when it samples an
    // albedo -- which is why the deferred resolve reads it back as linear without an
    // explicit conversion. The other two hold data rather than colour and stay linear.
    VkFormat gbuffer_base_format = VK_FORMAT_R8G8B8A8_SRGB;
    VkFormat gbuffer_surface_format = VK_FORMAT_R16G16B16A16_SFLOAT;
    VkFormat gbuffer_emission_format = VK_FORMAT_R16G16B16A16_SFLOAT;
    VkFormat swap_format = VK_FORMAT_UNDEFINED; // present format (stable across resize)
    // True when swap_format applies the sRGB encode on write. When false the post
    // pass must apply the display curve itself, otherwise the presented image is
    // linear and reads as washed out.
    bool swap_is_srgb = true;
    VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT;
    VkExtent2D extent{};
    VkSampler linear_sampler = VK_NULL_HANDLE; // generic linear + clamp sampler

    // Directional-light cascade shadow map (2D array, kShadowCascades layers). This slot's
    // copy; see the block comment above.
    VkImage shadow_image = VK_NULL_HANDLE;
    VmaAllocation shadow_alloc = VK_NULL_HANDLE;
    VkImageView shadow_view = VK_NULL_HANDLE; // full 2D array view (sampling)
    VkImageView shadow_cascade_views[kVkShadowCascades] = {VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkSampler shadow_sampler = VK_NULL_HANDLE;
    // Side of the shadow map, from the configuration. It is here rather than a constant in
    // the shadow pass because three things have to agree on it: the image, the graph
    // descriptor the pass publishes (which the pass uses to size its own rendering), and
    // the cascade Hi-Z pyramids, whose level 0 is half of it.
    uint32_t shadow_map_size = 0;

    // This frame's copy of the resolved scene depth, for the occlusion estimate. Cull
    // runs first and needs depth, the scene pass writes it later in the same frame, so
    // the cull pass reads the copy the *previous* frame with this frame slot wrote. One
    // image per frame in flight, because only frames sharing a slot touch that slot's
    // copy and those are already serialized by the slot's fence.
    VkImage depth_copy_image = VK_NULL_HANDLE;
    VkImageView depth_copy_view = VK_NULL_HANDLE;

    // Where the TAA pass copies the resolved motion vectors when --dump-velocity asked for
    // them. The velocity target is a transient, and TAA is its last reader, so that pass is
    // the only place the data is still alive by the time anything outside the graph runs;
    // the copy is recorded there and the renderer writes the PNG after the frames are done.
    // Both handles are null unless the dump was requested, which is what keeps the cost of a
    // diagnostic out of the frames that do not use it.
    VkBuffer velocity_dump_buffer = VK_NULL_HANDLE;
    void* velocity_dump_mapped = nullptr;
    // Set by the TAA pass when it records the copy, so the renderer can tell "no frame wrote
    // one" from "the dump is ready" instead of saving an untouched buffer.
    bool velocity_dump_written = false;

    // Where the post pass copies the tone-mapped frame when --dump-color asked for it. Same
    // arrangement as the motion vectors and for the same reason -- the target is the
    // swapchain image, which the UI pass draws its overlay into afterwards, and an overlay
    // carrying the frame rate makes two runs of the same scene differ.
    VkBuffer color_dump_buffer = VK_NULL_HANDLE;
    void* color_dump_mapped = nullptr;
    bool color_dump_written = false;

    // This frame's Hi-Z pyramid: one distance per texel, the farthest of each 2x2 block,
    // one level per halving. HiZBuildPass builds it from *this* frame's resolved depth, and
    // HiZDecidePass tests against it in the same frame: the decision is made from the depth
    // the frame itself produced, which is what makes it a proof rather than a prediction.
    // The next frame to use this slot applies the decision.
    VkImage hiz_image = VK_NULL_HANDLE;
    VkImageView hiz_view = VK_NULL_HANDLE; // the whole chain, sampled by level
    VkImageView hiz_level_views[kMaxHiZLevels]{}; // one view per level, for imageStore
    VkSampler hiz_sampler = VK_NULL_HANDLE;
    uint32_t hiz_levels = 0;
    // Published by the cull pass (the frame's first user of it), written by HiZBuildPass.
    ResourceHandle hiz_handle = kInvalidHandle;

    // One pyramid per shadow cascade, built from this frame's shadow map layer for that
    // cascade and tested with the light's projection in the same frame.
    VkImage hiz_cascade_images[kVkShadowCascades] = {VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkImageView hiz_cascade_views[kVkShadowCascades] = {VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkImageView hiz_cascade_level_views[kVkShadowCascades][kMaxHiZLevels]{};
    uint32_t hiz_cascade_levels = 0;
    ResourceHandle hiz_cascade_handles[kVkShadowCascades] = {kInvalidHandle, kInvalidHandle, kInvalidHandle};

    // The occlusion decisions. Two buffers are in play per frame: the one this frame's
    // decision pass writes (`hiz_decision_write_buffer`, for the next frame to use this slot
    // to apply) and the one it applies, written by the previous frame
    // (`hiz_decision_buffer`). One frame of latency, which is what "decided from the current
    // depth, applied to the next frame" means: the buffer is long-lived per slot, and the
    // frames that touch it are the ones the slot's fence serializes.
    VkBuffer hiz_decision_buffer = VK_NULL_HANDLE;
    VkBuffer hiz_decision_write_buffer = VK_NULL_HANDLE;
    uint32_t hiz_decision_capacity = 0;
    // Whether the decisions may drop instances. The pyramids and the decisions are still
    // built, so a run with and without the rejection differs in exactly one thing.
    bool hiz_enabled = true;
    // The cascade views have their own switch, because the two paths answer different
    // questions and their costs land in different passes.
    bool hiz_cascades_enabled = true;

    // Which of the two shading paths this run takes. The passes that belong to only one of
    // them are still registered with the graph -- so PassId keeps naming the same timestamp
    // slot on every run -- and declare nothing when this does not match.
    RenderPath render_path = RenderPath::Forward;

    // per-frame
    Frame* frame = nullptr;
    const Camera* camera = nullptr;
    glm::mat4 prev_view_proj = glm::mat4(1.0f); // previous jittered camera matrix (sky reprojection)
    glm::vec2 jitter{0.0f}; // current projection jitter in NDC units
    glm::vec2 jitter_velocity{0.0f}; // current-minus-previous sample motion in UV units
    glm::mat4 light_vp = glm::mat4(1.0f);
    glm::mat4 cascade_light_vps[kVkShadowCascades] = {glm::mat4(1.0f), glm::mat4(1.0f), glm::mat4(1.0f)};
    float exposure = 1.0f;
    float bloom_intensity = 0.45f;
    float ao_strength = 0.40f;
    float contrast = 1.02f;
    float saturation = 1.08f;
    float sharpen = 0.25f;
    // Seconds since the previous frame, for rate-based decisions. A per-frame
    // delta would make anything derived from camera motion frame-rate dependent
    // (the same turn would sharpen differently at 60 and 300 fps).
    float delta_seconds = 1.0f / 60.0f;
    // Smoothed camera angular speed in radians/second. Zero while the view is
    // still, rising while it turns.
    float camera_angular_speed = 0.0f;
    uint32_t object_count = 0;
    // Allocation size of the per-frame object/indirect buffers, in objects. The
    // transparent draw list stores its count word at this offset, so the passes
    // need the capacity rather than the live count.
    uint32_t object_capacity = 0;
    uint32_t frame_index = 0;

    // Per-view cull inputs and outputs, filled by the renderer each frame. The
    // cull pass writes one indirect/count pair per view; each consumer (scene,
    // shadow cascade c) draws from its own pair.
    CullView cull_views[kVkCullViewCount];
    uint32_t cull_view_count = 0;
    // How many shadow cascades the *shading* path assumes: the scene shader samples
    // this many layers and blends by the split depths. It is deliberately not the same
    // as how many are rendered -- see Renderer::rendered_shadow_cascades() -- because
    // the diagnostic override skips layers to measure what they cost, while the shading
    // path still has to treat the map as fully written.
    uint32_t shadow_cascade_count = 0;
    // How many cascades this frame actually renders. Equal to shadow_cascade_count
    // except under the diagnostic override.
    uint32_t rendered_shadow_cascades = 0;

    // Cross-pass graph wiring: each pass writes its outputs here in its declare()
    // and downstream passes read the inputs they need. storage is indexed by
    // OutputSlot and reached through the named accessors below, so a slot cannot be
    // confused with another pass's resource (which is what a plain set of
    // hand-named fields could not prevent).
    ResourceHandle outputs[static_cast<size_t>(OutputSlot::Count)]{};
};

// Named accessors. They keep the call sites readable while the storage stays one
// array indexed by slot.
inline ResourceHandle& pass_output(RenderState& state, OutputSlot slot)
{
    return state.outputs[static_cast<size_t>(slot)];
}
inline ResourceHandle pass_output(const RenderState& state, OutputSlot slot)
{
    return state.outputs[static_cast<size_t>(slot)];
}

} // namespace vkengine
