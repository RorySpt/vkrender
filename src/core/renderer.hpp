#pragma once

#include "core/app.hpp"
#include "core/swapchain.hpp"
#include "core/frame_state.hpp"
#include "core/renderer_config.hpp"
#include "graph/render_graph.hpp"
#include "graph/pass.hpp"
#include "rhi/resource_pool.hpp"
#include "backend/pipeline.hpp"
#include "backend/camera.hpp"
#include "backend/scene.hpp"
#include "backend/model.hpp"
#include "backend/ibl.hpp"
#include "backend/asset_job.hpp"
#include "passes/passes.hpp"
#include "passes/deferred.hpp"
#include "passes/forward.hpp"
#include "scene/scene_data.hpp"
#include "scene/scene_manager.hpp"
#include "scene/scene_builder.hpp"

#include <array>
#include <filesystem>
#include <map>

namespace vkengine
{

class Context;

// Owns the frame resources, the shared render state, the frame graph and the
// self-contained passes, and drives the per-frame acquire -> record -> submit ->
// present loop. Per-pass pipelines/descriptors/resources live in the Pass
// objects; shared descriptors/geometry/state live in RenderState.
class Renderer
{
public:
    explicit Renderer(Context& ctx);
    ~Renderer();

    Renderer(const Renderer&) = delete;
    Renderer& operator=(const Renderer&) = delete;

    bool init(App& app);
    void destroy();
    void draw_frame();
    bool write_render_graph(const std::filesystem::path& path) const;

    // The renderer's configuration (camera, sun, shadow quality, presentation, render path).
    // Applying it before init() is what lets a file or a command line change how the
    // frame is rendered without a rebuild.
    void set_config(const RendererConfig& config) { config_ = config; }
    const RendererConfig& config() const { return config_; }

    // The path this run actually took, and the sample count it resolved to. These are what the
    // request turned into once the device was consulted -- a run that asked for "auto" and a
    // device that cannot do what auto prefers is exactly the case worth reporting, so the
    // difference between the two is visible rather than inferred from the image.
    RenderPath render_path() const { return render_path_; }
    uint32_t resolved_samples() const { return resolved_samples_; }

    // Replaces the scene. Must be called before init(); a scene set afterwards would
    // have to rebuild the geometry buffers, descriptors and mesh table, which the
    // streaming path already does incrementally.
    bool set_scene(SceneData scene);
    const SceneData& scene_data() const { return scene_data_; }

    // Why init() failed, when it did. Empty on success.
    const std::string& last_error() const { return last_error_; }

    // Per-frame CPU time samples, printed as a distribution when the run ends.
    void print_frame_statistics() const;

    // Asks every frame to drop a copy of the presented image into a staging buffer, so
    // the run's last frame can be written out as a PNG. An empty path disables it, which
    // is the normal case: the copy is one full-image transfer per frame. Both calls
    // bracket the render loop: request before it, save after it.
    void request_capture(const std::string& path) { capture_path_ = path; }
    // Writes the most recently captured frame as a PNG. Waits for the device first,
    // because the copy lands in the staging buffer on the GPU. Returns false with a
    // message when nothing was captured or the file cannot be written.
    bool save_capture(std::string& error);

    // The same bracket for the shadow map: the live cascade layers are copied out, one
    // above the other, with each texel's raw 32-bit depth written as four bytes. This is
    // the resource the cascade test changes, and comparing two runs' dumps is how "the
    // rejections did not cost any shadow" becomes a measurement instead of a hope.
    void request_shadow_map_dump(const std::string& path) { shadow_dump_path_ = path; }
    bool save_shadow_map_dump(std::string& error);
    // And the same for the camera view's depth, which is what the camera's occlusion
    // decisions are made from: comparing a frame with the decisions against one without is
    // the direct answer to "did the culling change what was drawn".
    void request_depth_dump(const std::string& path) { depth_dump_path_ = path; }
    bool save_depth_dump(std::string& error);
    // And the camera's Hi-Z pyramid, level 0 first with each level's rows below it. This is
    // the input the occlusion decisions are made from, so when two frames decide differently
    // this is the first place to look.
    void request_hiz_dump(const std::string& path) { hiz_dump_path_ = path; }
    bool save_hiz_dump(std::string& error);
    // And the camera's motion vectors, which are the *other* reader of the previous
    // transform the occlusion certificate is built from. A defect in that transform shows up
    // here and not in the depth or the shadow map, which is why this dump exists.
    void request_velocity_dump(const std::string& path) { velocity_dump_path_ = path; }
    bool save_velocity_dump(std::string& error);
    // And the frame itself, tone-mapped and before the debug overlay. This is the ground truth
    // for anything that changes the *draw list* rather than the depth: skipping an instance
    // that was fully hidden changes no depth value, so only the colour can say it was right.
    void request_color_dump(const std::string& path) { color_dump_path_ = path; }
    bool save_color_dump(std::string& error);

private:
    struct SceneUBO
    {
        glm::mat4 view_proj; // jittered (TAA samples at subpixel offsets)
        glm::mat4 prev_view_proj; // previous frame's jittered view-projection
        glm::vec4 jitter; // xy = current NDC jitter (TAA)
        glm::vec4 prev_jitter; // xy = previous frame's NDC jitter
        glm::mat4 light_vp; // cascade 0 light view-projection
        glm::vec4 camera_pos;
        glm::vec4 light_dir; // direction toward the directional light (normalized)
        glm::vec4 light_color;
        glm::vec4 ambient;
        glm::mat4 light_vp1; // cascade 1 light view-projection
        glm::mat4 light_vp2; // cascade 2 light view-projection
        glm::vec4 cascade_splits; // xyz = cascade far-plane depths, w = unused
        glm::vec4 misc; // x = object count, y = point light count, zw = tile size px
        // x = the normal map's bindless slot. The shader must not name it itself: the
        // slot order lives in kProceduralTextureSlots, and a literal index in the
        // shader is a second copy of that table, which went stale once already.
        glm::vec4 texture_slots;
        // The inverse of view_proj, jitter included, for the deferred resolve's world
        // position reconstruction. Mirrored by scene_ubo.glsl; the two must stay in step.
        glm::mat4 inv_view_proj;
        // x = the cascade edge's fade width in shadow texels. Also mirrored; a field that exists
        // on one side only does not fail to compile, it shifts every field after it.
        glm::vec4 shadow_params;
    };

    // Per-object data consumed by both the culling compute pass and the vertex
    // shader (read from a storage buffer, not vertex attributes).
    struct ObjectData
    {
        glm::mat4 model;
        glm::mat4 prev_model; // previous frame's model matrix (TAA motion vectors)
        glm::vec4 color;
        glm::vec4 params; // x = texture index, y = metallic, z = roughness, w = emissive HDR multiplier
        glm::vec4 material; // x = tangent-space normal-map strength
        glm::vec4 bounds; // xyz = world-space center, w = world-space radius
        uint32_t mesh_id;
        uint32_t pad[3];
    };
    static_assert(sizeof(ObjectData) == 208);

    // The bindless texture count, the point-light capacity and the per-tile light cap are
    // shader array bounds as well, so they live in core/shader_config.hpp with the macro
    // names both compilation paths inject. See the comment there.
    // One cull view per shadow cascade plus the camera view; see frame_state.hpp.
    static constexpr uint32_t kCullViewCount = kVkCullViewCount;
    // The cull view table and the shadow map array are sized for the maximum cascade
    // count; how many are actually rendered is config_.shadow_cascades, so that
    // "1024 vs 2048 shadow map, 1 vs 3 cascades" is a config change. See
    // active_shadow_cascades().
    static constexpr uint32_t kMaxShadowCascades = kVkCullViewCount - 1;
    static constexpr uint32_t kMaxPasses = static_cast<uint32_t>(PassId::Count);
    // The ui pass is last in PassId. If a pass is appended to the enum without
    // being registered in build_graph() (or vice versa), the timestamp table and the
    // debug overlay - both sized by kMaxPasses - would silently disagree with the
    // graph. PassId::Count also replaces the previous hand-synced "= 9" comment.
    static_assert(static_cast<uint32_t>(PassId::Ui) + 1 == kMaxPasses, "PassId order must match the pass registry");
    static constexpr uint32_t kCullWorkgroup = 64;
    // Upper bound on the spatial chunk count. The grid is derived from the content, so
    // its buffers are sized once for the worst case rather than recreated whenever the
    // grid changes -- a recreate would force the descriptor set to be rewritten.
    static constexpr uint32_t kMaxChunks = 4096;
    // Cull diagnostic counters per view live in core/frame_state.hpp (kCullStatCount),
    // because the cull, validation and build passes all index that block.
    static constexpr uint32_t kClusterTileSize = 16; // px per tile (x and y)
    // Headroom over the current object count so streamed mesh injection can grow
    // the scene without reallocating (and therefore without re-writing the
    // descriptors that reference these buffers).
    static constexpr uint32_t kObjectCapacitySlack = 64;

    uint32_t object_count() const { return scene_manager_.instance_count(); }
    // How many shadow cascades the shading path assumes. Fixed at the maximum: the
    // scene shader samples a three-cascade chain and blends by the split depths.
    uint32_t active_shadow_cascades() const { return active_shadow_cascades_; }
    // How many this run actually renders. Lower only under VKENGINE_SHADOW_CASCADES,
    // which exists to measure the per-cascade cost.
    uint32_t rendered_shadow_cascades() const { return rendered_shadow_cascades_; }

    // Turns scene_data_ into the runtime representation. Returns false when the
    // scene cannot be represented, leaving the reason in last_error_.
    bool apply_scene_data();

    // Resolves a scene texture reference to a bindless descriptor slot, or -1 when
    // the backend cannot supply it. This is the one place binding policy lives.
    int32_t resolve_texture_slot(const TextureRef& ref) const;
    // Recomputes each instance's world-space bounding radius from its transform and
    // mesh bounds. Needed whenever the instance transforms change (a frame, or a
    // streamed arrival).
    void update_instance_bounds();
    // Pushes the instance -> storage slot mapping into every frame's slot buffer.
    // Called when the instance list changes (startup, streamed arrival), not per
    // frame: the mapping is a property of the list.
    void upload_instance_slots();
    // Pushes the spatial grid (chunk bounds and slot -> chunk) into every frame's
    // buffers. Same lifetime as the slot mapping: rewritten when the grid changes.
    void upload_chunks();
    // The SceneContentInfo describing what this backend can supply, assembled from
    // the loaded model and the backend's procedural textures.
    SceneContentInfo content_info() const;

    // Returns false when the surface cannot produce a swapchain (zero extent or a
    // create failure); init() then fails and recreate_swapchain() idles instead.
    bool create_swapchain();
    void recreate_swapchain();
    void create_frames();
    void destroy_frames();
    void create_present_semaphores();
    void destroy_present_semaphores();
    void create_dynamic_buffers();
    void destroy_dynamic_buffers();
    void create_cluster_buffers();
    void destroy_cluster_buffers();
    void create_object_buffers();
    void destroy_object_buffers();
    // Returns false when the scene's textures do not fit the bindless array, because the
    // descriptor write that follows has no bound of its own.
    bool create_descriptors();
    void destroy_descriptors();
    void create_passes();
    void destroy_passes();
    void create_shadow_map();
    void destroy_shadow_map();
    // Copies the presented image into the capture staging buffer, when a capture was
    // requested for this run.
    void capture_frame(VkCommandBuffer cmd, VkImage present_image);
    void destroy_capture_buffer();
    void dump_shadow_map(VkCommandBuffer cmd);
    void destroy_shadow_dump_buffer();
    void dump_depth(VkCommandBuffer cmd);
    void destroy_depth_dump_buffer();
    void dump_hiz(VkCommandBuffer cmd);
    void destroy_hiz_dump_buffer();
    // The velocity dump's staging buffer. The copy itself is recorded by the TAA pass -- the
    // only place the resolved motion vectors are still alive -- so this only has to exist
    // before the frame and be read afterwards.
    void prepare_velocity_dump();
    void destroy_velocity_dump_buffer();
    // The same two steps for the colour dump, whose copy the post pass records.
    void prepare_color_dump();
    void destroy_color_dump_buffer();
    // The per-frame-in-flight copies of the resolved depth that the cull pass reads for
    // its occlusion estimate. Extent-sized, so they are recreated with the swapchain.
    void create_depth_copy();
    void destroy_depth_copy();
    // The per-frame-in-flight Hi-Z pyramids, built from the same depth. Also extent-sized.
    void create_hiz_pyramids();
    void destroy_hiz_pyramids();
    void create_hiz_decisions();
    void destroy_hiz_decisions();
    void update_camera(const App::Input& input);
    void fill_objects(Frame& frame, float time);
    // Polls the async loader; returns the number of meshes injected this call.
    uint32_t stream_async_meshes();
    void build_geometry();
    void build_mesh_data();
    void destroy_geometry();
    void update_scene_uniforms(Frame& frame, float aspect, const glm::vec3& eye);
    // Extracts the six world-space frustum planes (inward normals) from a
    // view-projection matrix, in the same order cull.comp.glsl expects.
    static void extract_frustum_planes(const glm::mat4& view_proj, glm::vec4 out_planes[6]);
    void init_im_gui();
    void destroy_im_gui();
    void begin_im_gui_frame();
    void readback_timestamps();
    void check_shader_hot_reload();
    ResourceHandle build_graph(VkImage swapImage, VkImageView swapView);

    Context& ctx_;
    App* app_ = nullptr;
    Swapchain swap_;
    RendererConfig config_{};
    // What the configuration's render-path request resolved to once the device was consulted;
    // see choose_render_path.
    RenderPath render_path_ = RenderPath::Forward;
    uint32_t resolved_samples_ = 1;
    // Cascades the shading path assumes, and cascades actually rendered this run. The
    // two differ only under the VKENGINE_SHADOW_CASCADES diagnostic.
    uint32_t active_shadow_cascades_ = 0;
    uint32_t rendered_shadow_cascades_ = 0;
    // Why the last init() failed. Reported by the caller instead of aborting here,
    // so a bad scene file is a message and an exit code rather than a crash.
    std::string last_error_;
    // The scene's content. Held by the renderer so it can be re-applied and so the
    // runtime representation can be rebuilt if it ever needs to be; the per-frame
    // path reads SceneManager, not this.
    SceneData scene_data_;
    // CPU frame-time samples for the end-of-run distribution. Only the p95 and the
    // max are interesting for the optimizations this exists to justify: they are
    // what a stall shows up in, while the mean hides it.
    std::vector<float> cpu_frame_samples_;
    // Instance bytes written to the per-frame object buffers, accumulated over the
    // run. The direct indicator for the static/dynamic split: a full rewrite is
    // object_count * 208 bytes per frame, a split is the dynamic subset.
    uint64_t upload_bytes_ = 0;
    // How many instances the scene declared static and dynamic, for the same reason:
    // the ratio is what the upload reduction should track.
    uint32_t static_instance_count_ = 0;
    uint32_t dynamic_instance_count_ = 0;
    ResourcePool pool_;
    RenderGraph graph_;
    Scene scene_;
    SceneManager scene_manager_;
    // One loaded glTF per path the scene references, in the order the scene first names them.
    //
    // The order is load-bearing: a model mesh's record id is its position in the scene's mesh
    // list, and the texture slots of each model follow one another in this order too. A map alone
    // would not do, which is why the paths are kept as a vector alongside it.
    std::vector<Model> models_;
    std::vector<std::string> model_paths_;
    std::map<std::string, uint32_t> model_index_; // scene path -> index; "" is the built-in model
    std::vector<uint32_t> model_vertex_base_; // where each model's vertices start in the big buffer
    // Records the model section occupies: every scene mesh that comes from a model, plus the
    // reduced-detail copies appended after them. Streamed meshes are numbered from here.
    uint32_t model_record_count_ = 0;

    // Loads every glTF the scene names, plus the built-in one when a scene names none.
    bool load_scene_models();
    Ibl ibl_;
    uint32_t model_tex_base_ = 0;

    // Concatenated geometry for indirect drawing + mesh records. The buffer
    // handles are mirrored into RenderState for the passes.
    VkBuffer geometry_vertex_buffer_ = VK_NULL_HANDLE;
    VmaAllocation geometry_vertex_alloc_ = VK_NULL_HANDLE;
    VkBuffer geometry_index_buffer_ = VK_NULL_HANDLE;
    VmaAllocation geometry_index_alloc_ = VK_NULL_HANDLE;
    VkBuffer mesh_data_buffer_ = VK_NULL_HANDLE; // MeshData[] SSBO
    VmaAllocation mesh_data_alloc_ = VK_NULL_HANDLE;
    std::vector<MeshData> meshes_;
    // Allocation size of the per-frame object/indirect buffers, in objects.
    // object_capacity_ >= object_count() always; only a scene that outgrows it
    // forces a rebuild (and a descriptor rewrite).
    uint32_t object_capacity_ = 0;

    Camera camera_;
    glm::mat4 prev_view_proj_ = glm::mat4(1.0f); // TAA: previous frame's view-proj
    glm::vec2 prev_jitter_{0.0f, 0.0f};
    std::vector<glm::mat4> prev_models_; // per-object previous model (TAA velocity)
    // Per-instance world-space bounding spheres, rebuilt when the transforms change.
    // Kept beside the instance list rather than recomputed per frame because the
    // stress scene has 50000 of them.
    std::vector<glm::vec4> instance_bounds_;
    // Camera view direction last frame and a smoothed angular speed, used to
    // attenuate motion-amplifying post effects.
    glm::vec3 prev_view_dir_{0.0f, 0.0f, -1.0f};
    float smoothed_angular_speed_ = 0.0f;
    std::chrono::steady_clock::time_point prev_frame_time_{};

    // Async asset loader: decodes models on a background thread, streamed into
    // the scene geometry once ready (main-thread GPU upload at startup).
    AssetLoader asset_loader_;
    uint32_t stream_job_id_ = 0;

    // Point-light SSBO (host-visible, written each frame in fill_objects) and the
    // tiled-light cluster buffers (GPU-written storage): per-tile light list +
    // per-tile grid header, consumed by the scene fragment shader.
    //
    // One of each per frame in flight, not one shared set. fill_objects rewrites the
    // lights every frame and the cluster pass rewrites the tile list/grid every frame,
    // while up to kMaxFramesInFlight frames are still executing: a single buffer would
    // be overwritten by the CPU (lights) or by the next frame's dispatch (tiles) while
    // an in-flight frame is still reading it. Frames sharing a slot are serialized by
    // that slot's fence, which is what makes the per-slot copy sufficient -- the same
    // argument the depth copy and the Hi-Z pyramids rest on.
    VkBuffer lights_buffers_[kMaxFramesInFlight] = {};
    VmaAllocation lights_allocs_[kMaxFramesInFlight] = {};
    void* lights_mapped_[kMaxFramesInFlight] = {};
    VkDescriptorSet lights_sets_[kMaxFramesInFlight] = {};
    VkBuffer tile_list_buffers_[kMaxFramesInFlight] = {};
    VmaAllocation tile_list_allocs_[kMaxFramesInFlight] = {};
    VkBuffer tile_grid_buffers_[kMaxFramesInFlight] = {};
    VmaAllocation tile_grid_allocs_[kMaxFramesInFlight] = {};

    // Cascade shadow map: one 2D array per frame in flight, for the same reason as the
    // buffers above. The shadow pass writes a slot's map and the scene pass of that same
    // frame samples it; the *next* frame to use the slot overwrites it only after that
    // slot's fence has retired the earlier frame. A single shared map let frame N+1's
    // shadow pass overwrite the cascades frame N was still sampling.
    VkImage shadow_images_[kMaxFramesInFlight] = {};
    VmaAllocation shadow_allocs_[kMaxFramesInFlight] = {};
    VkImageView shadow_views_[kMaxFramesInFlight] = {};
    VkImageView shadow_cascade_views_[kMaxFramesInFlight][kVkShadowCascades] = {};

    // The scene set (set 0) is one per frame in flight because binding 1 is that slot's
    // shadow map. The bindless textures and the IBL views it also holds are shared, so the
    // three sets are identical apart from that one binding and are written once, at init.
    VkDescriptorSet scene_sets_[kMaxFramesInFlight] = {};

    // Shared descriptor pools (owned by the renderer; the layouts/sets live in
    // RenderState and are used by the passes).
    VkDescriptorPool scene_ubo_pool_ = VK_NULL_HANDLE;
    VkDescriptorPool scene_set_pool_ = VK_NULL_HANDLE;
    VkDescriptorPool scene_object_pool_ = VK_NULL_HANDLE;
    VkDescriptorPool lights_pool_ = VK_NULL_HANDLE;

    // Shared state handed to every pass (persistent resources + per-frame data).
    RenderState state_;

    // Self-contained passes.
    CullPass cull_pass_;
    TransparentCullPass transparent_cull_pass_;
    ClusterPass cluster_pass_;
    ShadowPass shadow_pass_;
    // The scene, split along the line between recording a surface and shading one. Both paths
    // register the sky, the occlusion and the transparent pass; they differ in what sits
    // between them -- a G-Buffer and a resolve, or a depth prepass and a colour pass. The passes
    // that do not belong to the active path are still registered and simply declare nothing, so
    // PassId keeps naming the same timestamp slot on every run.
    SkyPass sky_pass_;
    GBufferPass gbuffer_pass_;
    ForwardDepthPass forward_depth_pass_;
    ForwardColorPass forward_color_pass_;
    DeferredLightingPass deferred_lighting_pass_;
    TransparentPass transparent_pass_;
    DepthCopyPass depth_copy_pass_;
    HiZBuildPass hiz_build_pass_;
    HiZDecidePass hiz_decide_pass_;
    SsaoPass ssao_pass_;
    TaaPass taa_pass_;
    BloomPass bloom_pass_;
    PostPass post_pass_;
    UiPass ui_pass_;

    // One depth copy per frame in flight; see RenderState::depth_copy_image.
    VkImage depth_copy_images_[kMaxFramesInFlight] = {VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE};
    VmaAllocation depth_copy_allocs_[kMaxFramesInFlight] = {VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkImageView depth_copy_views_[kMaxFramesInFlight] = {VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE};

    // One Hi-Z pyramid per frame in flight; see RenderState::hiz_image. The level views
    // are what imageStore writes through, the chain view is what the tests sample.
    VkImage hiz_images_[kMaxFramesInFlight] = {VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE};
    VmaAllocation hiz_allocs_[kMaxFramesInFlight] = {VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkImageView hiz_views_[kMaxFramesInFlight] = {VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkImageView hiz_level_views_[kMaxFramesInFlight][kMaxHiZLevels]{};
    // One pyramid per (cascade, frame in flight), built from that cascade's shadow map
    // layer. Indexed [slot][cascade] to match the rest of the per-frame resources.
    VkImage hiz_cascade_images_[kMaxFramesInFlight][kVkShadowCascades]{};
    VmaAllocation hiz_cascade_allocs_[kMaxFramesInFlight][kVkShadowCascades]{};
    VkImageView hiz_cascade_views_[kMaxFramesInFlight][kVkShadowCascades]{};
    VkImageView hiz_cascade_level_views_[kMaxFramesInFlight][kVkShadowCascades][kMaxHiZLevels]{};
    VkSampler hiz_sampler_ = VK_NULL_HANDLE;
    uint32_t hiz_levels_ = 0;
    uint32_t hiz_cascade_levels_ = 0;
    bool hiz_enabled_ = true;
    bool hiz_cascades_enabled_ = true;

    // One decision buffer per frame in flight. The pass at the end of a frame writes the
    // slot's buffer; the cull pass of the next frame reads the buffer of the slot before it,
    // which is the one the immediately preceding frame wrote. See CullPass::record for why
    // that read is ordered by submission order rather than by the slot's fence.
    VkBuffer hiz_decision_buffers_[kMaxFramesInFlight] = {VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE};
    VmaAllocation hiz_decision_allocs_[kMaxFramesInFlight] = {VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE};
    uint32_t hiz_decision_capacity_ = 0;

    // Screenshot support: the presented image is copied here on the GPU and written out
    // when the run ends. Extent-sized, so it is recreated with the swapchain, and created
    // lazily -- a run without --screenshot never allocates it.
    std::string capture_path_;
    VkBuffer capture_buffer_ = VK_NULL_HANDLE;
    VmaAllocation capture_alloc_ = VK_NULL_HANDLE;
    void* capture_mapped_ = nullptr;
    VkDeviceSize capture_size_ = 0;
    bool capture_ready_ = false;

    // Shadow-map dump: the same mechanism for the cascade layers, because the shadow map is
    // where a wrongly rejected caster shows up first, and a picture of a frame at 1280x720
    // cannot resolve a handful of wrong texels in a 2048x2048 map. The values are written
    // out as their raw 32-bit patterns, so two runs' dumps compare exactly rather than
    // through an 8-bit approximation of a float.
    std::string shadow_dump_path_;
    VkBuffer shadow_dump_buffer_ = VK_NULL_HANDLE;
    VmaAllocation shadow_dump_alloc_ = VK_NULL_HANDLE;
    void* shadow_dump_mapped_ = nullptr;
    VkDeviceSize shadow_dump_size_ = 0;
    uint32_t shadow_dump_layers_ = 0;
    bool shadow_dump_ready_ = false;

    // Depth dump: the camera view's ground truth, the counterpart of the shadow-map dump.
    // Same mechanism, same raw-float encoding, one image instead of a stack of layers.
    std::string depth_dump_path_;
    VkBuffer depth_dump_buffer_ = VK_NULL_HANDLE;
    VmaAllocation depth_dump_alloc_ = VK_NULL_HANDLE;
    void* depth_dump_mapped_ = nullptr;
    VkDeviceSize depth_dump_size_ = 0;
    bool depth_dump_ready_ = false;

    // Hi-Z pyramid dump: the decision pass's input, for the same reason.
    std::string hiz_dump_path_;
    VkBuffer hiz_dump_buffer_ = VK_NULL_HANDLE;
    VmaAllocation hiz_dump_alloc_ = VK_NULL_HANDLE;
    void* hiz_dump_mapped_ = nullptr;
    VkDeviceSize hiz_dump_size_ = 0;
    bool hiz_dump_ready_ = false;

    // Motion-vector dump: the same four bytes per texel as the depth dump (two 16-bit
    // halves), copied out by the TAA pass while the velocity target is still alive.
    std::string velocity_dump_path_;
    VkBuffer velocity_dump_buffer_ = VK_NULL_HANDLE;
    VmaAllocation velocity_dump_alloc_ = VK_NULL_HANDLE;
    void* velocity_dump_mapped_ = nullptr;
    VkDeviceSize velocity_dump_size_ = 0;
    bool velocity_dump_ready_ = false;

    // Colour dump: the swapchain image's bytes, copied by the post pass before the overlay
    // goes on. BGRA or RGBA depending on the swapchain, exactly as captured.
    std::string color_dump_path_;
    VkBuffer color_dump_buffer_ = VK_NULL_HANDLE;
    VmaAllocation color_dump_alloc_ = VK_NULL_HANDLE;
    void* color_dump_mapped_ = nullptr;
    VkDeviceSize color_dump_size_ = 0;
    bool color_dump_ready_ = false;

    std::array<Frame, kMaxFramesInFlight> frames_;
    // One "rendering finished" semaphore per swapchain image: a semaphore is only
    // re-signaled for an image after that image has been presented (acquire only
    // returns released images), so no wait is ever left pending when we signal.
    std::vector<VkSemaphore> present_semaphores_;
    // Orders each submission after the one whose TAA history it reads.
    //
    // The history ping-pong pair is shared by every frame in flight, because TAA has to
    // reproject its *immediate predecessor's* output -- a per-slot pair would hand it an
    // image three frames old and move it by a one-frame motion vector. That rules out the
    // ordering every other cross-frame resource uses (a slot fence), so this provides it:
    // each submission signals the next timeline value and waits for the previous one at
    // COLOR_ATTACHMENT_OUTPUT. The wait is deliberately at that stage rather than
    // ALL_COMMANDS, so a frame's compute work still overlaps its predecessor's.
    VkSemaphore frame_timeline_ = VK_NULL_HANDLE;
    uint64_t frame_timeline_value_ = 0;
    // How many point lights this run's buffers hold: the scene's own count, clamped to the
    // CPU-side ceiling. Published to the UBO and used to size the per-frame light buffers, so
    // the number the shaders iterate over and the number the CPU wrote are one value.
    uint32_t light_capacity_ = 0;
    uint32_t frame_index_ = 0;
    uint64_t frame_counter_ = 0;
    uint32_t image_index_ = 0;

    // Dear ImGui debug overlay.
    VkDescriptorPool imgui_pool_ = VK_NULL_HANDLE;

    // Per-pass GPU timestamps.
    VkQueryPool timestamp_pool_ = VK_NULL_HANDLE;
    float timestamp_period_ = 1.0f; // ns per timestamp tick
    std::array<float, kMaxPasses> pass_times_ms_{};
    bool show_ui_ = false;
    bool f1_down_ = false;
    // Wall time for the whole frame, including the present stall (so it tracks the
    // refresh interval under a FIFO swapchain), and the CPU-side work alone, which
    // is what actually scales with scene complexity.
    float cpu_frame_ms_ = 0.0f;
    float cpu_work_ms_ = 0.0f;

    // Shader hot-reload bookkeeping (filename -> last modification time).
    std::map<std::string, std::filesystem::file_time_type> shader_mtimes_;
};

} // namespace vkengine
