#pragma once

#include "core/app.hpp"
#include "core/swapchain.hpp"
#include "core/frame_state.hpp"
#include "graph/render_graph.hpp"
#include "graph/pass.hpp"
#include "rhi/resource_pool.hpp"
#include "backend/pipeline.hpp"
#include "backend/scene.hpp"
#include "backend/model.hpp"
#include "backend/ibl.hpp"
#include "backend/asset_job.hpp"
#include "passes/passes.hpp"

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

    // Requests a stress scene instead of the curated demo scene. Call before
    // init(); 0 objects keeps the demo scene. The point of the stress scene is to
    // put enough instances in front of the culling / lighting / sorting paths that
    // their cost is measurable rather than lost in noise - see README.
    void configure_stress_scene(uint32_t object_count, uint32_t light_count)
    {
        stress_objects_ = object_count;
        stress_lights_ = light_count;
    }
    // Per-frame CPU time samples, printed as a distribution when the run ends.
    void print_frame_statistics() const;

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

    static constexpr uint32_t kBindlessTextureCount = 16;
    static constexpr uint32_t kShadowMapSize = 2048;
    static constexpr uint32_t kShadowCascades = 3;
    // One cull view per shadow cascade plus the camera view; see frame_state.hpp.
    static constexpr uint32_t kCullViewCount = kVkCullViewCount;
    static_assert(kCullViewCount == 1 + kShadowCascades, "cull view table must match the cascade count");
    static constexpr uint32_t kMaxPasses = static_cast<uint32_t>(PassId::Count);
    // The ui pass is last in PassId. If a pass is appended to the enum without
    // being registered in build_graph() (or vice versa), the timestamp table and the
    // debug overlay - both sized by kMaxPasses - would silently disagree with the
    // graph. PassId::Count also replaces the previous hand-synced "= 9" comment.
    static_assert(static_cast<uint32_t>(PassId::Ui) + 1 == kMaxPasses, "PassId order must match the pass registry");
    static constexpr uint32_t kCullWorkgroup = 64;
    static constexpr uint32_t kMaxPointLights = 64;
    static constexpr uint32_t kClusterTileSize = 16;    // px per tile (x and y)
    static constexpr uint32_t kMaxLightsPerTile = 32;  // cap per-tile light count
    // Headroom over the current object count so streamed mesh injection can grow
    // the scene without reallocating (and therefore without re-writing the
    // descriptors that reference these buffers).
    static constexpr uint32_t kObjectCapacitySlack = 64;

    uint32_t object_count() const { return static_cast<uint32_t>(scene_.objects().size()); }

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
    void create_descriptors();
    void destroy_descriptors();
    void create_passes();
    void destroy_passes();
    void create_shadow_map();
    void destroy_shadow_map();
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
    // Stress-scene request, set by configure_stress_scene() before init().
    uint32_t stress_objects_ = 0;
    uint32_t stress_lights_ = 0;
    // CPU frame-time samples for the end-of-run distribution. Only the p95 and the
    // max are interesting for the optimizations this exists to justify: they are
    // what a stall shows up in, while the mean hides it.
    std::vector<float> cpu_frame_samples_;
    ResourcePool pool_;
    RenderGraph graph_;
    Scene scene_;
    Model model_;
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
    // Camera view direction last frame and a smoothed angular speed, used to
    // attenuate motion-amplifying post effects.
    glm::vec3 prev_view_dir_{0.0f, 0.0f, -1.0f};
    float smoothed_angular_speed_ = 0.0f;
    std::chrono::steady_clock::time_point prev_frame_time_{};

    // Async asset loader: decodes models on a background thread, streamed into
    // the scene geometry once ready (main-thread GPU upload at startup).
    AssetLoader asset_loader_;
    uint32_t stream_job_id_ = 0;

    // Point-light SSBO (host-visible, written each frame in fill_objects).
    VkBuffer lights_buffer_ = VK_NULL_HANDLE;
    VmaAllocation lights_alloc_ = VK_NULL_HANDLE;
    void* lights_mapped_ = nullptr;

    // Tiled-light cluster buffers (GPU-written storage): per-tile light list +
    // per-tile grid header, consumed by the scene fragment shader.
    VkBuffer tile_list_buffer_ = VK_NULL_HANDLE;
    VmaAllocation tile_list_alloc_ = VK_NULL_HANDLE;
    VkBuffer tile_grid_buffer_ = VK_NULL_HANDLE;
    VmaAllocation tile_grid_alloc_ = VK_NULL_HANDLE;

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
    ClusterPass cluster_pass_;
    ShadowPass shadow_pass_;
    ScenePass scene_pass_;
    SsaoPass ssao_pass_;
    TaaPass taa_pass_;
    BloomPass bloom_pass_;
    PostPass post_pass_;
    UiPass ui_pass_;

    std::array<Frame, kMaxFramesInFlight> frames_;
    // One "rendering finished" semaphore per swapchain image: a semaphore is only
    // re-signaled for an image after that image has been presented (acquire only
    // returns released images), so no wait is ever left pending when we signal.
    std::vector<VkSemaphore> present_semaphores_;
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
