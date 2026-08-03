#pragma once

#include "core/app.hpp"
#include "core/swapchain.hpp"
#include "graph/render_graph.hpp"
#include "rhi/resource_pool.hpp"
#include "backend/pipeline.hpp"
#include "backend/scene.hpp"
#include "backend/model.hpp"
#include "backend/ibl.hpp"

#include <array>
#include <filesystem>
#include <map>

namespace vkengine {

class Context;

// Owns the frame resources, the render graph and the demo scene, and drives the
// per-frame acquire -> graph record -> submit -> present loop.
class Renderer {
public:
  explicit Renderer(Context& ctx);
  ~Renderer();

  Renderer(const Renderer&) = delete;
  Renderer& operator=(const Renderer&) = delete;

  bool init(App& app);
  void destroy();
  void drawFrame();

private:
  struct SceneUBO {
    glm::mat4 viewProj;      // jittered (TAA samples at subpixel offsets)
    glm::mat4 prevViewProj;  // previous frame's jittered view-projection
    glm::vec4 jitter;        // xy = current NDC jitter (TAA)
    glm::vec4 prevJitter;    // xy = previous frame's NDC jitter
    glm::mat4 lightVP;
    glm::vec4 cameraPos;
    glm::vec4 lightDir; // direction toward the directional light (normalized)
    glm::vec4 lightColor;
    glm::vec4 ambient;
    glm::vec4 misc; // x = object count, y = point light count
  };

  // Per-object data consumed by both the culling compute pass and the vertex
  // shader (read from a storage buffer, not vertex attributes).
  struct ObjectData {
    glm::mat4 model;
    glm::mat4 prevModel; // previous frame's model matrix (TAA motion vectors)
    glm::vec4 color;
    glm::vec4 params;  // x = texture index, y = metallic, z = roughness
    glm::vec4 bounds;  // xyz = world-space center, w = world-space radius
    uint32_t meshId;
    uint32_t pad[3];
  };
  static_assert(sizeof(ObjectData) == 192);

  // Data-driven scene object: transform + material + mesh reference. The demo
  // scene is built by buildScene(); fillObjects turns each into an ObjectData.
  struct SceneObject {
    glm::vec3 pos{0.0f};
    glm::vec3 rot{0.0f};   // euler angles (radians), applied around Y
    glm::vec3 scale{1.0f};
    glm::vec4 color{1.0f};
    float metallic = 0.0f;
    float roughness = 0.5f;
    float emissive = 0.0f; // >0.5: render color unlit (light markers)
    int32_t texIndex = 0;
    uint32_t meshId = 0;
    uint8_t group = 0; // 0 = cube grid, 1 = sphere grid, 2 = static ground
    uint8_t pad[3] = {0, 0, 0};
  };

  // Point light: pos.w = influence radius, color.w = intensity.
  struct PointLight {
    glm::vec4 pos;
    glm::vec4 color;
  };

  static constexpr uint32_t kBindlessTextureCount = 16;
  static constexpr uint32_t kShadowMapSize = 2048;
  static constexpr uint32_t kMaxPasses = 6; // cull, shadow, scene, taa, post, ui
  static constexpr uint32_t kCullWorkgroup = 64;
  static constexpr uint32_t kMaxPointLights = 8;

  uint32_t objectCount() const { return static_cast<uint32_t>(m_sceneObjects.size()); }

  struct Frame {
    VkCommandPool cmdPool = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkSemaphore imageAvailable = VK_NULL_HANDLE;
    VkFence inFlight = VK_NULL_HANDLE;
    VkBuffer uboBuffer = VK_NULL_HANDLE;
    VmaAllocation uboAlloc = VK_NULL_HANDLE;
    void* uboMapped = nullptr;
    VkDescriptorSet uboSet = VK_NULL_HANDLE;
    VkBuffer objectBuffer = VK_NULL_HANDLE; // ObjectData[] SSBO (host-visible)
    VmaAllocation objectAlloc = VK_NULL_HANDLE;
    void* objectMapped = nullptr;
    VkBuffer indirectBuffer = VK_NULL_HANDLE; // VkDrawIndexedIndirectCommand[] (GPU)
    VmaAllocation indirectAlloc = VK_NULL_HANDLE;
    VkBuffer drawCountBuffer = VK_NULL_HANDLE; // uint32 draw count (GPU)
    VmaAllocation drawCountAlloc = VK_NULL_HANDLE;
    VkDescriptorSet objectSet = VK_NULL_HANDLE; // set 2
  };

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
  void createPipelines();
  void destroyPipelines();
  void createDescriptors();
  void destroyDescriptors();
  void updateCamera(const App::Input& input);
  void buildScene();
  void fillObjects(float time, ObjectData* out);
  void buildGeometry();
  void buildMeshData();
  void destroyGeometry();
  void updateSceneUniforms(Frame& frame, float aspect, const glm::vec3& eye);
  void createShadowMap();
  void destroyShadowMap();
  void createTaaHistory();
  void destroyTaaHistory();
  void initImGui();
  void destroyImGui();
  void beginImGuiFrame();
  void readbackTimestamps();
  void checkShaderHotReload();
  ResourceHandle buildGraph(VkCommandBuffer cmd, VkImage swapImage, VkImageView swapView,
                            VkDescriptorSet postSet, Frame& frame, float exposure);

  Context& m_ctx;
  App* m_app = nullptr;
  Swapchain m_swap;
  ResourcePool m_pool;
  RenderGraph m_graph;
  Scene m_scene;
  Model m_model;
  Ibl m_ibl;
  uint32_t m_modelTexBase = 0;
  // Concatenated geometry for indirect drawing.
  VkBuffer m_geometryVertexBuffer = VK_NULL_HANDLE;
  VmaAllocation m_geometryVertexAlloc = VK_NULL_HANDLE;
  VkBuffer m_geometryIndexBuffer = VK_NULL_HANDLE;
  VmaAllocation m_geometryIndexAlloc = VK_NULL_HANDLE;
  VkBuffer m_meshDataBuffer = VK_NULL_HANDLE; // MeshData[] SSBO
  VmaAllocation m_meshDataAlloc = VK_NULL_HANDLE;
  std::vector<MeshData> m_meshes;
  Pipeline m_scenePipeline;
  Pipeline m_skyPipeline;
  Pipeline m_shadowPipeline;
  Pipeline m_cullPipeline;
  Pipeline m_postPipeline;
  Pipeline m_taaPipeline;
  Camera m_camera;
  glm::mat4 m_lightVP = glm::mat4(1.0f);
  uint32_t m_groundMeshId = 0; // mesh record of the ground plane (in m_meshes)
  std::vector<SceneObject> m_sceneObjects; // data-driven scene (built by buildScene)
  std::vector<PointLight> m_pointLights;   // point lights (written to the lights SSBO)
  glm::mat4 m_prevViewProj = glm::mat4(1.0f); // TAA: previous frame's view-proj
  glm::vec2 m_prevJitter{0.0f, 0.0f};
  std::vector<glm::mat4> m_prevModels; // per-object previous model (TAA velocity)

  // Graph resource handles: members (not stack locals) because the graph's
  // declare/record lambdas run inside execute(), after buildGraph() returns.
  ResourceHandle m_colorHandle = kInvalidHandle;
  ResourceHandle m_resolveHandle = kInvalidHandle;
  ResourceHandle m_velocityColorHandle = kInvalidHandle; // MSAA motion-vector target
  ResourceHandle m_velocityHandle = kInvalidHandle;      // resolved motion vectors
  ResourceHandle m_depthHandle = kInvalidHandle;
  ResourceHandle m_shadowHandle = kInvalidHandle;
  ResourceHandle m_presentHandle = kInvalidHandle;
  ResourceHandle m_taaOutputHandle = kInvalidHandle;
  ResourceHandle m_taaHistoryRead = kInvalidHandle;
  ResourceHandle m_taaHistoryWrite = kInvalidHandle;

  std::array<Frame, kMaxFramesInFlight> m_frames;
  // One "rendering finished" semaphore per swapchain image: a semaphore is only
  // re-signaled for an image after that image has been presented (acquire only
  // returns released images), so no wait is ever left pending when we signal.
  std::vector<VkSemaphore> m_presentSemaphores;
  uint32_t m_frameIndex = 0;
  uint64_t m_frameCounter = 0;
  uint32_t m_imageIndex = 0;

  VkDescriptorSetLayout m_postSetLayout = VK_NULL_HANDLE;
  VkDescriptorPool m_postPool = VK_NULL_HANDLE;
  std::array<VkDescriptorSet, kMaxFramesInFlight> m_postSets{};

  // TAA pass: current color + motion vectors + history.
  VkDescriptorSetLayout m_taaSetLayout = VK_NULL_HANDLE;
  VkDescriptorPool m_taaPool = VK_NULL_HANDLE;
  std::array<VkDescriptorSet, kMaxFramesInFlight> m_taaSets{};

  // Per-frame scene UBO (camera, lights) in descriptor set 1.
  VkDescriptorSetLayout m_sceneUboLayout = VK_NULL_HANDLE;
  VkDescriptorPool m_sceneUboPool = VK_NULL_HANDLE;

  // Per-frame object/mesh/indirect SSBOs in descriptor set 2.
  VkDescriptorSetLayout m_sceneObjectLayout = VK_NULL_HANDLE;
  VkDescriptorPool m_sceneObjectPool = VK_NULL_HANDLE;

  // Bindless scene set 0: texture array (PARTIALLY_BOUND) + shadow map sampler.
  VkDescriptorSetLayout m_sceneSetLayout = VK_NULL_HANDLE;
  VkDescriptorPool m_sceneSetPool = VK_NULL_HANDLE;
  VkDescriptorSet m_sceneSet = VK_NULL_HANDLE;

  // Point-light SSBO (set 3): host-visible, fixed max array + count in misc.y.
  VkBuffer m_lightsBuffer = VK_NULL_HANDLE;
  VmaAllocation m_lightsAlloc = VK_NULL_HANDLE;
  void* m_lightsMapped = nullptr;
  VkDescriptorSetLayout m_lightsLayout = VK_NULL_HANDLE;
  VkDescriptorPool m_lightsPool = VK_NULL_HANDLE;
  VkDescriptorSet m_lightsSet = VK_NULL_HANDLE;

  // Persistent 2D shadow map (depth only) + shadow comparison sampler.
  VkImage m_shadowImage = VK_NULL_HANDLE;
  VmaAllocation m_shadowAlloc = VK_NULL_HANDLE;
  VkImageView m_shadowView = VK_NULL_HANDLE;
  VkSampler m_shadowSampler = VK_NULL_HANDLE;

  // TAA history images (two ping-pong buffers) + a per-frame motion-vector
  // format for the scene pass's second MSAA attachment.
  VkImage m_taaHistory[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
  VmaAllocation m_taaHistoryAlloc[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
  VkImageView m_taaHistoryView[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
  uint32_t m_taaHistoryIndex = 0;
  VkFormat m_velocityFormat = VK_FORMAT_R16G16_SFLOAT;

  VkFormat m_colorFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
  VkFormat m_depthFormat = VK_FORMAT_D32_SFLOAT;
  VkSampleCountFlagBits m_samples = VK_SAMPLE_COUNT_4_BIT;
  float m_exposure = 0.85f;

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
