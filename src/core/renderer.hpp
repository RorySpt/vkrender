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
    void drawFrame();

private:
    struct SceneUBO
    {
        glm::mat4 viewProj; // jittered (TAA samples at subpixel offsets)
        glm::mat4 prevViewProj; // previous frame's jittered view-projection
        glm::vec4 jitter; // xy = current NDC jitter (TAA)
        glm::vec4 prevJitter; // xy = previous frame's NDC jitter
        glm::mat4 lightVP;
        glm::vec4 cameraPos;
        glm::vec4 lightDir; // direction toward the directional light (normalized)
        glm::vec4 lightColor;
        glm::vec4 ambient;
        glm::vec4 misc; // x = object count, y = point light count
    };

    // Per-object data consumed by both the culling compute pass and the vertex
    // shader (read from a storage buffer, not vertex attributes).
    struct ObjectData
    {
        glm::mat4 model;
        glm::mat4 prevModel; // previous frame's model matrix (TAA motion vectors)
        glm::vec4 color;
        glm::vec4 params; // x = texture index, y = metallic, z = roughness, w = emissive
        glm::vec4 bounds; // xyz = world-space center, w = world-space radius
        uint32_t meshId;
        uint32_t pad[3];
    };
    static_assert(sizeof(ObjectData) == 192);

    static constexpr uint32_t kBindlessTextureCount = 16;
    static constexpr uint32_t kShadowMapSize = 2048;
    static constexpr uint32_t kMaxPasses = 6; // cull, shadow, scene, taa, post, ui
    static constexpr uint32_t kCullWorkgroup = 64;
    static constexpr uint32_t kMaxPointLights = 8;

    uint32_t objectCount() const { return static_cast<uint32_t>(m_scene.objects().size()); }

    void createSwapchain();
    void recreateSwapchain();
    void createFrames();
    void destroyFrames();
    void createPresentSemaphores();
    void destroyPresentSemaphores();
    void createDynamicBuffers();
    void destroyDynamicBuffers();
    void createObjectBuffers();
    void destroyObjectBuffers();
    void createDescriptors();
    void destroyDescriptors();
    void createPasses();
    void destroyPasses();
    void createShadowMap();
    void destroyShadowMap();
    void updateCamera(const App::Input& input);
    void fillObjects(float time, ObjectData* out);
    void buildGeometry();
    void buildMeshData();
    void destroyGeometry();
    void updateSceneUniforms(Frame& frame, float aspect, const glm::vec3& eye);
    void initImGui();
    void destroyImGui();
    void beginImGuiFrame();
    void readbackTimestamps();
    void checkShaderHotReload();
    ResourceHandle buildGraph(VkImage swapImage, VkImageView swapView);

    Context& m_ctx;
    App* m_app = nullptr;
    Swapchain m_swap;
    ResourcePool m_pool;
    RenderGraph m_graph;
    Scene m_scene;
    Model m_model;
    Ibl m_ibl;
    uint32_t m_modelTexBase = 0;

    // Concatenated geometry for indirect drawing + mesh records. The buffer
    // handles are mirrored into RenderState for the passes.
    VkBuffer m_geometryVertexBuffer = VK_NULL_HANDLE;
    VmaAllocation m_geometryVertexAlloc = VK_NULL_HANDLE;
    VkBuffer m_geometryIndexBuffer = VK_NULL_HANDLE;
    VmaAllocation m_geometryIndexAlloc = VK_NULL_HANDLE;
    VkBuffer m_meshDataBuffer = VK_NULL_HANDLE; // MeshData[] SSBO
    VmaAllocation m_meshDataAlloc = VK_NULL_HANDLE;
    std::vector<MeshData> m_meshes;
    uint32_t m_groundMeshId = 0; // mesh record of the ground plane (in m_meshes)

    Camera m_camera;
    glm::mat4 m_prevViewProj = glm::mat4(1.0f); // TAA: previous frame's view-proj
    glm::vec2 m_prevJitter{0.0f, 0.0f};
    std::vector<glm::mat4> m_prevModels; // per-object previous model (TAA velocity)

    // Point-light SSBO (host-visible, written each frame in fillObjects).
    VkBuffer m_lightsBuffer = VK_NULL_HANDLE;
    VmaAllocation m_lightsAlloc = VK_NULL_HANDLE;
    void* m_lightsMapped = nullptr;

    // Shared descriptor pools (owned by the renderer; the layouts/sets live in
    // RenderState and are used by the passes).
    VkDescriptorPool m_sceneUboPool = VK_NULL_HANDLE;
    VkDescriptorPool m_sceneSetPool = VK_NULL_HANDLE;
    VkDescriptorPool m_sceneObjectPool = VK_NULL_HANDLE;
    VkDescriptorPool m_lightsPool = VK_NULL_HANDLE;

    // Shared state handed to every pass (persistent resources + per-frame data).
    RenderState m_state;

    // Self-contained passes.
    CullPass m_cullPass;
    ShadowPass m_shadowPass;
    ScenePass m_scenePass;
    TaaPass m_taaPass;
    PostPass m_postPass;
    UiPass m_uiPass;

    std::array<Frame, kMaxFramesInFlight> m_frames;
    // One "rendering finished" semaphore per swapchain image: a semaphore is only
    // re-signaled for an image after that image has been presented (acquire only
    // returns released images), so no wait is ever left pending when we signal.
    std::vector<VkSemaphore> m_presentSemaphores;
    uint32_t m_frameIndex = 0;
    uint64_t m_frameCounter = 0;
    uint32_t m_imageIndex = 0;

    // Dear ImGui debug overlay.
    VkDescriptorPool m_imguiPool = VK_NULL_HANDLE;

    // Per-pass GPU timestamps.
    VkQueryPool m_timestampPool = VK_NULL_HANDLE;
    float m_timestampPeriod = 1.0f; // ns per timestamp tick
    std::array<float, kMaxPasses> m_passTimesMs{};

    // Shader hot-reload bookkeeping (filename -> last modification time).
    std::map<std::string, std::filesystem::file_time_type> m_shaderMtimes;
};

} // namespace vkengine
