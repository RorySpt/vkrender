#pragma once

#include "core/app.hpp"
#include "core/swapchain.hpp"
#include "graph/render_graph.hpp"
#include "rhi/resource_pool.hpp"
#include "backend/pipeline.hpp"
#include "backend/scene.hpp"

#include <array>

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
  struct Frame {
    VkCommandPool cmdPool = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkSemaphore imageAvailable = VK_NULL_HANDLE;
    VkFence inFlight = VK_NULL_HANDLE;
  };

  void createSwapchain();
  void recreateSwapchain();
  void createFrames();
  void destroyFrames();
  void createPresentSemaphores();
  void destroyPresentSemaphores();
  void createPipelines();
  void destroyPipelines();
  void createDescriptors();
  void destroyDescriptors();
  void updateCamera(const App::Input& input);
  ResourceHandle buildGraph(VkCommandBuffer cmd, VkImage swapImage, VkImageView swapView,
                            VkDescriptorSet postSet, const glm::mat4& mvp);

  Context& m_ctx;
  App* m_app = nullptr;
  Swapchain m_swap;
  ResourcePool m_pool;
  RenderGraph m_graph;
  Scene m_scene;
  Pipeline m_scenePipeline;
  Pipeline m_postPipeline;
  Camera m_camera;
  glm::mat4 m_model = glm::mat4(1.0f);

  // Graph resource handles: members (not stack locals) because the graph's
  // declare/record lambdas run inside execute(), after buildGraph() returns.
  ResourceHandle m_colorHandle = kInvalidHandle;
  ResourceHandle m_depthHandle = kInvalidHandle;
  ResourceHandle m_presentHandle = kInvalidHandle;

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

  VkFormat m_colorFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
  VkFormat m_depthFormat = VK_FORMAT_D32_SFLOAT;
};

} // namespace vkengine
