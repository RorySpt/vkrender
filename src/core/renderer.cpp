#include "core/renderer.hpp"

#include "core/log.hpp"
#include "core/vk_context.hpp"
#include "core/vk_helpers.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace vkengine {

Renderer::Renderer(Context& ctx) : m_ctx(ctx), m_graph(ctx, m_pool) {}

Renderer::~Renderer() { destroy(); }

bool Renderer::init(App& app) {
  m_app = &app;
  createSwapchain();
  createPresentSemaphores();
  m_pool.init(m_ctx);
  if (!m_scene.init(m_ctx)) return false;
  createDescriptors();
  createDynamicBuffers();
  createPipelines();
  createFrames();
  return true;
}

void Renderer::destroy() {
  if (!m_app) return; // already destroyed (idempotent for the destructor path)
  vkDeviceWaitIdle(m_ctx.device());
  destroyFrames();
  destroyPipelines();
  destroyDynamicBuffers();
  destroyDescriptors();
  m_scene.destroy(m_ctx);
  m_pool.destroy();
  destroyPresentSemaphores();
  m_swap.destroy(m_ctx);
  m_app = nullptr;
}

void Renderer::createSwapchain() {
  VkExtent2D size = m_app->framebufferSize();
  m_swap.create(m_ctx, size.width, size.height);
}

void Renderer::recreateSwapchain() {
  vkDeviceWaitIdle(m_ctx.device());
  m_pool.reset(); // old-size transient attachments no longer needed
  destroyPresentSemaphores();
  m_swap.destroy(m_ctx);
  createSwapchain();
  createPresentSemaphores();
  spdlog::info("Swapchain recreated: {}x{}", m_swap.extent().width, m_swap.extent().height);
}

void Renderer::createPresentSemaphores() {
  m_presentSemaphores.resize(m_swap.images().size());
  VkSemaphoreCreateInfo semaphoreCI{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
  for (VkSemaphore& semaphore : m_presentSemaphores) {
    vkCreateSemaphore(m_ctx.device(), &semaphoreCI, nullptr, &semaphore);
  }
}

void Renderer::destroyPresentSemaphores() {
  for (VkSemaphore semaphore : m_presentSemaphores) {
    vkDestroySemaphore(m_ctx.device(), semaphore, nullptr);
  }
  m_presentSemaphores.clear();
}

void Renderer::createFrames() {
  VkDevice device = m_ctx.device();
  for (Frame& frame : m_frames) {
    VkCommandPoolCreateInfo poolCI = cmdPoolCI(m_ctx.queueFamily());
    vkCreateCommandPool(device, &poolCI, nullptr, &frame.cmdPool);

    VkCommandBufferAllocateInfo allocInfo = cmdBufferACI(frame.cmdPool);
    vkAllocateCommandBuffers(device, &allocInfo, &frame.cmd);

    VkSemaphoreCreateInfo semaphoreCI{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    vkCreateSemaphore(device, &semaphoreCI, nullptr, &frame.imageAvailable);

    VkFenceCreateInfo fenceCI{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    fenceCI.flags = VK_FENCE_CREATE_SIGNALED_BIT; // first wait returns immediately
    vkCreateFence(device, &fenceCI, nullptr, &frame.inFlight);
  }
  spdlog::info("{} frames in flight created", kMaxFramesInFlight);
}

void Renderer::destroyFrames() {
  VkDevice device = m_ctx.device();
  for (Frame& frame : m_frames) {
    if (frame.inFlight) vkDestroyFence(device, frame.inFlight, nullptr);
    if (frame.imageAvailable) vkDestroySemaphore(device, frame.imageAvailable, nullptr);
    if (frame.cmdPool) vkDestroyCommandPool(device, frame.cmdPool, nullptr);
  }
}

namespace {

void createHostBuffer(VmaAllocator allocator, VkDeviceSize size, VkBufferUsageFlags usage,
                      VkBuffer& buffer, VmaAllocation& allocation, void*& mapped) {
  VkBufferCreateInfo bufferInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  bufferInfo.size = size;
  bufferInfo.usage = usage;
  bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

  VmaAllocationCreateInfo allocInfo{};
  allocInfo.usage = VMA_MEMORY_USAGE_AUTO;
  allocInfo.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
                    VMA_ALLOCATION_CREATE_MAPPED_BIT;
  vmaCreateBuffer(allocator, &bufferInfo, &allocInfo, &buffer, &allocation, nullptr);
  VmaAllocationInfo info{};
  vmaGetAllocationInfo(allocator, allocation, &info);
  mapped = info.pMappedData;
}

} // namespace

void Renderer::createDynamicBuffers() {
  for (Frame& frame : m_frames) {
    createHostBuffer(m_ctx.allocator(), sizeof(SceneUBO),
                     VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, frame.uboBuffer, frame.uboAlloc,
                     frame.uboMapped);
    createHostBuffer(m_ctx.allocator(), kInstanceCount * sizeof(InstanceData),
                     VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, frame.instanceBuffer, frame.instanceAlloc,
                     frame.instanceMapped);

    VkDescriptorBufferInfo bufferInfo{frame.uboBuffer, 0, sizeof(SceneUBO)};
    VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    write.dstSet = frame.uboSet;
    write.dstBinding = 0;
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    write.pBufferInfo = &bufferInfo;
    vkUpdateDescriptorSets(m_ctx.device(), 1, &write, 0, nullptr);
  }
  spdlog::info("Dynamic UBO + instance buffers created ({} instances)", kInstanceCount);
}

void Renderer::destroyDynamicBuffers() {
  for (Frame& frame : m_frames) {
    if (frame.instanceBuffer) {
      vkDestroyBuffer(m_ctx.device(), frame.instanceBuffer, nullptr);
      vmaFreeMemory(m_ctx.allocator(), frame.instanceAlloc);
      frame.instanceBuffer = VK_NULL_HANDLE;
    }
    if (frame.uboBuffer) {
      vkDestroyBuffer(m_ctx.device(), frame.uboBuffer, nullptr);
      vmaFreeMemory(m_ctx.allocator(), frame.uboAlloc);
      frame.uboBuffer = VK_NULL_HANDLE;
    }
  }
}

void Renderer::createDescriptors() {
  VkDevice device = m_ctx.device();

  // post pass: scene resolve color, sampled (set 0)
  VkDescriptorSetLayoutBinding binding =
      descSetLayoutBinding(0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT);
  VkDescriptorSetLayoutCreateInfo layoutCI{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
  layoutCI.bindingCount = 1;
  layoutCI.pBindings = &binding;
  vkCreateDescriptorSetLayout(device, &layoutCI, nullptr, &m_postSetLayout);

  VkDescriptorPoolSize poolSize{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, kMaxFramesInFlight};
  VkDescriptorPoolCreateInfo poolCI{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
  poolCI.maxSets = kMaxFramesInFlight;
  poolCI.poolSizeCount = 1;
  poolCI.pPoolSizes = &poolSize;
  vkCreateDescriptorPool(device, &poolCI, nullptr, &m_postPool);

  VkDescriptorSetAllocateInfo allocInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
  allocInfo.descriptorPool = m_postPool;
  allocInfo.descriptorSetCount = 1;
  allocInfo.pSetLayouts = &m_postSetLayout;
  for (uint32_t i = 0; i < kMaxFramesInFlight; ++i) {
    vkAllocateDescriptorSets(device, &allocInfo, &m_postSets[i]);
  }

  // scene pass: per-frame camera/light UBO (set 1)
  VkDescriptorSetLayoutBinding uboBinding =
      descSetLayoutBinding(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                           VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT);
  VkDescriptorSetLayoutCreateInfo uboLayoutCI{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
  uboLayoutCI.bindingCount = 1;
  uboLayoutCI.pBindings = &uboBinding;
  vkCreateDescriptorSetLayout(device, &uboLayoutCI, nullptr, &m_sceneUboLayout);

  VkDescriptorPoolSize uboPoolSize{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, kMaxFramesInFlight};
  VkDescriptorPoolCreateInfo uboPoolCI{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
  uboPoolCI.maxSets = kMaxFramesInFlight;
  uboPoolCI.poolSizeCount = 1;
  uboPoolCI.pPoolSizes = &uboPoolSize;
  vkCreateDescriptorPool(device, &uboPoolCI, nullptr, &m_sceneUboPool);

  allocInfo.descriptorPool = m_sceneUboPool;
  allocInfo.pSetLayouts = &m_sceneUboLayout;
  for (Frame& frame : m_frames) {
    vkAllocateDescriptorSets(device, &allocInfo, &frame.uboSet);
  }
}

void Renderer::destroyDescriptors() {
  VkDevice device = m_ctx.device();
  if (m_sceneUboPool) {
    vkDestroyDescriptorPool(device, m_sceneUboPool, nullptr);
    m_sceneUboPool = VK_NULL_HANDLE;
  }
  if (m_sceneUboLayout) {
    vkDestroyDescriptorSetLayout(device, m_sceneUboLayout, nullptr);
    m_sceneUboLayout = VK_NULL_HANDLE;
  }
  if (m_postPool) {
    vkDestroyDescriptorPool(device, m_postPool, nullptr);
    m_postPool = VK_NULL_HANDLE;
  }
  if (m_postSetLayout) {
    vkDestroyDescriptorSetLayout(device, m_postSetLayout, nullptr);
    m_postSetLayout = VK_NULL_HANDLE;
  }
}

void Renderer::createPipelines() {
  std::string vsSrc = loadShaderFile("scene.vert.glsl");
  std::string fsSrc = loadShaderFile("scene.frag.glsl");
  auto vs = compileGlsl(vsSrc, VK_SHADER_STAGE_VERTEX_BIT, "scene.vert.glsl");
  auto fs = compileGlsl(fsSrc, VK_SHADER_STAGE_FRAGMENT_BIT, "scene.frag.glsl");
  if (vs.empty() || fs.empty()) {
    spdlog::critical("Failed to compile scene shaders");
    std::abort();
  }

  VertexLayout vertexLayout;
  vertexLayout.bindings = {
      {0, sizeof(Vertex), VK_VERTEX_INPUT_RATE_VERTEX},
      {1, sizeof(InstanceData), VK_VERTEX_INPUT_RATE_INSTANCE},
  };
  vertexLayout.attributes = {
      {0, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(Vertex, pos)},
      {1, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(Vertex, normal)},
      {2, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(Vertex, uv)},
      {3, 1, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(InstanceData, model) + 0 * sizeof(glm::vec4)},
      {4, 1, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(InstanceData, model) + 1 * sizeof(glm::vec4)},
      {5, 1, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(InstanceData, model) + 2 * sizeof(glm::vec4)},
      {6, 1, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(InstanceData, model) + 3 * sizeof(glm::vec4)},
      {7, 1, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(InstanceData, color)},
  };
  std::vector<VkDescriptorSetLayout> sceneSetLayouts = {m_scene.setLayout(), m_sceneUboLayout};
  m_scenePipeline = Pipeline::create(m_ctx, vs, fs, vertexLayout, sceneSetLayouts, nullptr, 0,
                                     m_colorFormat, m_depthFormat, m_samples);

  std::string postVsSrc = loadShaderFile("post.vert.glsl");
  std::string postFsSrc = loadShaderFile("post.frag.glsl");
  auto postVs = compileGlsl(postVsSrc, VK_SHADER_STAGE_VERTEX_BIT, "post.vert.glsl");
  auto postFs = compileGlsl(postFsSrc, VK_SHADER_STAGE_FRAGMENT_BIT, "post.frag.glsl");
  if (postVs.empty() || postFs.empty()) {
    spdlog::critical("Failed to compile post shaders");
    std::abort();
  }
  VertexLayout emptyLayout;
  VkPushConstantRange postPushConstant{VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(glm::vec4)};
  m_postPipeline = Pipeline::create(m_ctx, postVs, postFs, emptyLayout, {m_postSetLayout},
                                    &postPushConstant, 1, m_swap.format(), VK_FORMAT_UNDEFINED,
                                    VK_SAMPLE_COUNT_1_BIT);
}

void Renderer::destroyPipelines() {
  VkDevice device = m_ctx.device();
  m_postPipeline.destroy(device);
  m_scenePipeline.destroy(device);
}

void Renderer::updateCamera(const App::Input& input) {
  if (input.leftButton) {
    m_camera.orbit(static_cast<float>(input.cursorDelta.x) * 0.01f,
                   static_cast<float>(input.cursorDelta.y) * 0.01f);
  }
  if (input.scroll != 0.0) {
    m_camera.dolly(static_cast<float>(input.scroll));
  }
}

void Renderer::fillInstances(float time, InstanceData* out) {
  const float spacing = 1.8f;
  const glm::mat4 groupRot =
      glm::rotate(glm::mat4(1.0f), time * 0.4f, glm::vec3(0.0f, 1.0f, 0.0f));
  uint32_t idx = 0;
  for (int i = 0; i < kGridSize; ++i) {
    for (int j = 0; j < kGridSize; ++j) {
      glm::vec3 pos((i - (kGridSize - 1) * 0.5f) * spacing, 0.0f,
                    (j - (kGridSize - 1) * 0.5f) * spacing);
      float h = 0.4f + 0.9f * (0.5f + 0.5f * std::sin(i * 1.3f + j * 0.7f));
      glm::mat4 model = groupRot * glm::translate(glm::mat4(1.0f), pos) *
                        glm::scale(glm::mat4(1.0f), glm::vec3(0.7f, h, 0.7f));
      float a = std::atan2(static_cast<float>(i), static_cast<float>(j));
      glm::vec3 c = 0.5f + 0.5f * glm::vec3(std::cos(a), std::cos(a + 2.1f), std::cos(a + 4.2f));
      out[idx++] = {model, glm::vec4(c, 1.0f)};
    }
  }
}

void Renderer::updateSceneUniforms(Frame& frame, float aspect, const glm::vec3& eye) {
  SceneUBO* ubo = static_cast<SceneUBO*>(frame.uboMapped);
  ubo->viewProj = m_camera.proj(aspect) * m_camera.view();
  ubo->cameraPos = glm::vec4(eye, 1.0f);
  ubo->lightDir = glm::vec4(glm::normalize(glm::vec3(0.5f, 1.0f, 0.3f)), 0.0f);
  ubo->lightColor = glm::vec4(1.0f, 0.95f, 0.9f, 1.0f);
  ubo->ambient = glm::vec4(0.04f, 0.04f, 0.08f, 1.0f);
}

void Renderer::drawFrame() {
  VkDevice device = m_ctx.device();
  Frame& frame = m_frames[m_frameIndex];
  vkWaitForFences(device, 1, &frame.inFlight, VK_TRUE, UINT64_MAX);

  VkResult result = vkAcquireNextImageKHR(device, m_swap.handle(), UINT64_MAX,
                                          frame.imageAvailable, VK_NULL_HANDLE, &m_imageIndex);
  if (result == VK_ERROR_OUT_OF_DATE_KHR) {
    recreateSwapchain();
    return;
  }
  if (result != VK_SUCCESS && result != VK_SUBOPTIMAL_KHR) {
    spdlog::error("vkAcquireNextImageKHR returned {}", static_cast<int>(result));
  }

  vkResetFences(device, 1, &frame.inFlight);
  vkResetCommandPool(device, frame.cmdPool, 0);

  VkCommandBuffer cmd = frame.cmd;
  VkCommandBufferBeginInfo beginInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  vkBeginCommandBuffer(cmd, &beginInfo);

  float aspect = static_cast<float>(m_swap.extent().width) /
                 static_cast<float>(std::max(1u, m_swap.extent().height));
  updateSceneUniforms(frame, aspect, m_camera.eye());
  fillInstances(m_app->time(), static_cast<InstanceData*>(frame.instanceMapped));

  ResourceHandle present =
      buildGraph(cmd, m_swap.images()[m_imageIndex], m_swap.views()[m_imageIndex],
                 m_postSets[m_frameIndex], frame.uboSet, frame.instanceBuffer, m_exposure);
  m_graph.execute(cmd, present);

  vkEndCommandBuffer(cmd);

  VkSemaphoreSubmitInfo waitInfo{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
  waitInfo.semaphore = frame.imageAvailable;
  waitInfo.stageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
  VkSemaphoreSubmitInfo signalInfo{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
  signalInfo.semaphore = m_presentSemaphores[m_imageIndex];
  signalInfo.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
  VkCommandBufferSubmitInfo cmdInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
  cmdInfo.commandBuffer = cmd;

  VkSubmitInfo2 submitInfo{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
  submitInfo.waitSemaphoreInfoCount = 1;
  submitInfo.pWaitSemaphoreInfos = &waitInfo;
  submitInfo.signalSemaphoreInfoCount = 1;
  submitInfo.pSignalSemaphoreInfos = &signalInfo;
  submitInfo.commandBufferInfoCount = 1;
  submitInfo.pCommandBufferInfos = &cmdInfo;
  vkQueueSubmit2(m_ctx.graphicsQueue(), 1, &submitInfo, frame.inFlight);

  VkSwapchainKHR swapchain = m_swap.handle();
  VkPresentInfoKHR presentInfo{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
  presentInfo.waitSemaphoreCount = 1;
  presentInfo.pWaitSemaphores = &m_presentSemaphores[m_imageIndex];
  presentInfo.swapchainCount = 1;
  presentInfo.pSwapchains = &swapchain;
  presentInfo.pImageIndices = &m_imageIndex;
  result = vkQueuePresentKHR(m_ctx.graphicsQueue(), &presentInfo);

  if (result == VK_ERROR_OUT_OF_DATE_KHR || result == VK_SUBOPTIMAL_KHR || m_app->wasResized()) {
    m_app->clearResized();
    recreateSwapchain();
  }
  m_app->clearScroll();

  m_frameIndex = (m_frameIndex + 1) % kMaxFramesInFlight;
  ++m_frameCounter;
}

ResourceHandle Renderer::buildGraph(VkCommandBuffer, VkImage swapImage, VkImageView swapView,
                                    VkDescriptorSet postSet, VkDescriptorSet sceneUboSet,
                                    VkBuffer instanceBuffer, float exposure) {
  m_graph.clear();
  m_graph.setFrameIndex(static_cast<uint32_t>(m_frameCounter));
  m_colorHandle = kInvalidHandle;
  m_resolveHandle = kInvalidHandle;
  m_depthHandle = kInvalidHandle;
  m_presentHandle = kInvalidHandle;

  m_graph.addPass(
      "scene",
      [this](ResourceBuilder& b) {
        m_colorHandle = b.addImage("sceneColor",
                                   {m_colorFormat, m_swap.extent(),
                                    VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, m_samples},
                                   ResourceUsage::ColorWrite);
        m_resolveHandle = b.addImage("sceneResolve",
                                     {m_colorFormat, m_swap.extent(),
                                      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                          VK_IMAGE_USAGE_SAMPLED_BIT,
                                      VK_SAMPLE_COUNT_1_BIT},
                                     ResourceUsage::ColorWrite);
        m_depthHandle = b.addImage("sceneDepth",
                                   {m_depthFormat, m_swap.extent(),
                                    VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, m_samples},
                                   ResourceUsage::DepthWrite);
      },
      [this, sceneUboSet, instanceBuffer](RecordContext& ctx) {
        VkClearValue clearColor;
        clearColor.color = {{0.02f, 0.02f, 0.05f, 1.0f}};
        VkClearValue clearDepth;
        clearDepth.depthStencil = {1.0f, 0u};
        VkRenderingAttachmentInfo colorAtt =
            renderingAttachment(ctx.imageView(m_colorHandle), ctx.layout(m_colorHandle),
                                VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_DONT_CARE,
                                clearColor);
        colorAtt.resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
        colorAtt.resolveImageView = ctx.imageView(m_resolveHandle);
        colorAtt.resolveImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        VkRenderingAttachmentInfo depthAtt =
            renderingAttachment(ctx.imageView(m_depthHandle), ctx.layout(m_depthHandle),
                                VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_DONT_CARE,
                                clearDepth);
        VkRenderingInfo renderingInfo = renderingCI(ctx.extent(m_colorHandle), &colorAtt, 1, &depthAtt);
        vkCmdBeginRendering(ctx.cmd(), &renderingInfo);

        VkExtent2D extent = ctx.extent(m_colorHandle);
        VkViewport viewport{0.0f, 0.0f, static_cast<float>(extent.width),
                            static_cast<float>(extent.height), 0.0f, 1.0f};
        vkCmdSetViewport(ctx.cmd(), 0, 1, &viewport);
        VkRect2D scissor{{0, 0}, extent};
        vkCmdSetScissor(ctx.cmd(), 0, 1, &scissor);

        vkCmdBindPipeline(ctx.cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS, m_scenePipeline.pipeline());
        VkDescriptorSet sceneSets[2] = {m_scene.set(), sceneUboSet};
        vkCmdBindDescriptorSets(ctx.cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS,
                                m_scenePipeline.layout(), 0, 2, sceneSets, 0, nullptr);

        VkBuffer vertexBuffers[2] = {m_scene.vertexBuffer(), instanceBuffer};
        VkDeviceSize offsets[2] = {0, 0};
        vkCmdBindVertexBuffers(ctx.cmd(), 0, 2, vertexBuffers, offsets);
        vkCmdBindIndexBuffer(ctx.cmd(), m_scene.indexBuffer(), 0, VK_INDEX_TYPE_UINT16);
        vkCmdDrawIndexed(ctx.cmd(), m_scene.indexCount(), kInstanceCount, 0, 0, 0);
        vkCmdEndRendering(ctx.cmd());
      });

  m_graph.addPass(
      "post",
      [this, swapImage, swapView](ResourceBuilder& b) {
        b.readImage(m_resolveHandle, ResourceUsage::ShaderRead);
        ImageDesc swapDesc{m_swap.format(), m_swap.extent(), VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT};
        m_presentHandle = b.addExternalImage("swapchain", swapImage, swapView, swapDesc,
                                             VK_IMAGE_LAYOUT_UNDEFINED, ResourceUsage::ColorWrite);
      },
      [this, postSet, exposure](RecordContext& ctx) {
        VkDescriptorImageInfo imageInfo{m_scene.sampler(), ctx.imageView(m_resolveHandle),
                                        ctx.layout(m_resolveHandle)};
        VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        write.dstSet = postSet;
        write.dstBinding = 0;
        write.descriptorCount = 1;
        write.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        write.pImageInfo = &imageInfo;
        vkUpdateDescriptorSets(m_ctx.device(), 1, &write, 0, nullptr);

        VkClearValue clearColor;
        clearColor.color = {{0.0f, 0.0f, 0.0f, 1.0f}};
        VkRenderingAttachmentInfo colorAtt =
            renderingAttachment(ctx.imageView(m_presentHandle), ctx.layout(m_presentHandle),
                                VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE, clearColor);
        VkRenderingInfo renderingInfo = renderingCI(ctx.extent(m_presentHandle), &colorAtt, 1, nullptr);
        vkCmdBeginRendering(ctx.cmd(), &renderingInfo);

        VkExtent2D extent = ctx.extent(m_presentHandle);
        VkViewport viewport{0.0f, 0.0f, static_cast<float>(extent.width),
                            static_cast<float>(extent.height), 0.0f, 1.0f};
        vkCmdSetViewport(ctx.cmd(), 0, 1, &viewport);
        VkRect2D scissor{{0, 0}, extent};
        vkCmdSetScissor(ctx.cmd(), 0, 1, &scissor);

        vkCmdBindPipeline(ctx.cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS, m_postPipeline.pipeline());
        vkCmdBindDescriptorSets(ctx.cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS,
                                m_postPipeline.layout(), 0, 1, &postSet, 0, nullptr);
        glm::vec4 params(exposure, 0.0f, 0.0f, 0.0f);
        vkCmdPushConstants(ctx.cmd(), m_postPipeline.layout(), VK_SHADER_STAGE_FRAGMENT_BIT, 0,
                           sizeof(params), &params);
        vkCmdDraw(ctx.cmd(), 3, 1, 0, 0);
        vkCmdEndRendering(ctx.cmd());
      });

  m_graph.build(); // resource handles become valid now
  return m_presentHandle;
}

} // namespace vkengine
