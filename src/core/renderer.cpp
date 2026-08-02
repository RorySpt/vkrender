#include "core/renderer.hpp"

#include "core/log.hpp"
#include "core/vk_context.hpp"
#include "core/vk_helpers.hpp"

#include <algorithm>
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
  createPipelines();
  createFrames();
  return true;
}

void Renderer::destroy() {
  if (!m_app) return; // already destroyed (idempotent for the destructor path)
  vkDeviceWaitIdle(m_ctx.device());
  destroyFrames();
  destroyPipelines();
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

void Renderer::createDescriptors() {
  VkDevice device = m_ctx.device();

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
}

void Renderer::destroyDescriptors() {
  VkDevice device = m_ctx.device();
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
  vertexLayout.bindings = {{0, sizeof(Vertex), VK_VERTEX_INPUT_RATE_VERTEX}};
  vertexLayout.attributes = {
      {0, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(Vertex, pos)},
      {1, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(Vertex, uv)},
  };
  VkPushConstantRange pushConstant{VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(glm::mat4)};
  m_scenePipeline = Pipeline::create(m_ctx, vs, fs, vertexLayout, {m_scene.setLayout()},
                                     &pushConstant, 1, m_colorFormat, m_depthFormat,
                                     VK_SAMPLE_COUNT_1_BIT);

  std::string postVsSrc = loadShaderFile("post.vert.glsl");
  std::string postFsSrc = loadShaderFile("post.frag.glsl");
  auto postVs = compileGlsl(postVsSrc, VK_SHADER_STAGE_VERTEX_BIT, "post.vert.glsl");
  auto postFs = compileGlsl(postFsSrc, VK_SHADER_STAGE_FRAGMENT_BIT, "post.frag.glsl");
  if (postVs.empty() || postFs.empty()) {
    spdlog::critical("Failed to compile post shaders");
    std::abort();
  }
  VertexLayout emptyLayout;
  m_postPipeline = Pipeline::create(m_ctx, postVs, postFs, emptyLayout, {m_postSetLayout},
                                    nullptr, 0, m_swap.format(), VK_FORMAT_UNDEFINED,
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

  m_model = glm::rotate(glm::mat4(1.0f), m_app->time() * 0.6f, glm::vec3(0.0f, 1.0f, 0.0f));
  float aspect = static_cast<float>(m_swap.extent().width) /
                 static_cast<float>(std::max(1u, m_swap.extent().height));
  glm::mat4 mvp = m_camera.proj(aspect) * m_camera.view() * m_model;

  ResourceHandle present = buildGraph(cmd, m_swap.images()[m_imageIndex],
                                      m_swap.views()[m_imageIndex], m_postSets[m_frameIndex], mvp);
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
                                    VkDescriptorSet postSet, const glm::mat4& mvp) {
  m_graph.clear();
  m_graph.setFrameIndex(static_cast<uint32_t>(m_frameCounter));
  m_colorHandle = kInvalidHandle;
  m_depthHandle = kInvalidHandle;
  m_presentHandle = kInvalidHandle;

  m_graph.addPass(
      "scene",
      [this](ResourceBuilder& b) {
        ImageDesc colorDesc{m_colorFormat, m_swap.extent(),
                            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT};
        ImageDesc depthDesc{m_depthFormat, m_swap.extent(), VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT};
        m_colorHandle = b.addImage("sceneColor", colorDesc, ResourceUsage::ColorWrite);
        m_depthHandle = b.addImage("sceneDepth", depthDesc, ResourceUsage::DepthWrite);
      },
      [this, mvp](RecordContext& ctx) {
        VkClearValue clearColor;
        clearColor.color = {{0.02f, 0.02f, 0.05f, 1.0f}};
        VkClearValue clearDepth;
        clearDepth.depthStencil = {1.0f, 0u};
        VkRenderingAttachmentInfo colorAtt =
            renderingAttachment(ctx.imageView(m_colorHandle), ctx.layout(m_colorHandle),
                                VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE, clearColor);
        VkRenderingAttachmentInfo depthAtt =
            renderingAttachment(ctx.imageView(m_depthHandle), ctx.layout(m_depthHandle),
                                VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE, clearDepth);
        VkRenderingInfo renderingInfo = renderingCI(ctx.extent(m_colorHandle), &colorAtt, 1, &depthAtt);
        vkCmdBeginRendering(ctx.cmd(), &renderingInfo);

        VkExtent2D extent = ctx.extent(m_colorHandle);
        VkViewport viewport{0.0f, 0.0f, static_cast<float>(extent.width),
                            static_cast<float>(extent.height), 0.0f, 1.0f};
        vkCmdSetViewport(ctx.cmd(), 0, 1, &viewport);
        VkRect2D scissor{{0, 0}, extent};
        vkCmdSetScissor(ctx.cmd(), 0, 1, &scissor);

        vkCmdBindPipeline(ctx.cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS, m_scenePipeline.pipeline());
        VkDescriptorSet sceneSet = m_scene.set();
        vkCmdBindDescriptorSets(ctx.cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS,
                                m_scenePipeline.layout(), 0, 1, &sceneSet, 0, nullptr);
        vkCmdPushConstants(ctx.cmd(), m_scenePipeline.layout(), VK_SHADER_STAGE_VERTEX_BIT, 0,
                           sizeof(glm::mat4), &mvp);

        VkDeviceSize offset = 0;
        VkBuffer vertexBuffer = m_scene.vertexBuffer();
        vkCmdBindVertexBuffers(ctx.cmd(), 0, 1, &vertexBuffer, &offset);
        vkCmdBindIndexBuffer(ctx.cmd(), m_scene.indexBuffer(), 0, VK_INDEX_TYPE_UINT16);
        vkCmdDrawIndexed(ctx.cmd(), m_scene.indexCount(), 1, 0, 0, 0);
        vkCmdEndRendering(ctx.cmd());
      });

  m_graph.addPass(
      "post",
      [this, swapImage, swapView](ResourceBuilder& b) {
        b.readImage(m_colorHandle, ResourceUsage::ShaderRead);
        ImageDesc swapDesc{m_swap.format(), m_swap.extent(), VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT};
        m_presentHandle = b.addExternalImage("swapchain", swapImage, swapView, swapDesc,
                                             VK_IMAGE_LAYOUT_UNDEFINED, ResourceUsage::ColorWrite);
      },
      [this, postSet](RecordContext& ctx) {
        VkDescriptorImageInfo imageInfo{m_scene.sampler(), ctx.imageView(m_colorHandle),
                                        ctx.layout(m_colorHandle)};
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
        vkCmdDraw(ctx.cmd(), 3, 1, 0, 0);
        vkCmdEndRendering(ctx.cmd());
      });

  m_graph.build(); // resource handles become valid now
  return m_presentHandle;
}

} // namespace vkengine
