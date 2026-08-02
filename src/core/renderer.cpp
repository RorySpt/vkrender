#include "core/renderer.hpp"

#include "core/log.hpp"
#include "core/vk_context.hpp"
#include "core/vk_helpers.hpp"

#include <imgui.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_vulkan.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <filesystem>

constexpr const char* kPassNames[] = {"shadow", "scene", "post", "ui"};

constexpr const char* kShaderFiles[] = {"scene.vert.glsl", "scene.frag.glsl", "shadow.vert.glsl",
                                        "shadow.frag.glsl", "post.vert.glsl", "post.frag.glsl"};

namespace vkengine {

Renderer::Renderer(Context& ctx) : m_ctx(ctx), m_graph(ctx, m_pool) {}

Renderer::~Renderer() { destroy(); }

bool Renderer::init(App& app) {
  m_app = &app;
  createSwapchain();
  createPresentSemaphores();
  m_pool.init(m_ctx);
  if (!m_scene.init(m_ctx)) return false;
  if (!m_model.loadFromFile(m_ctx, std::string(VKENGINE_ASSET_DIR) + "/sphere.glb")) {
    return false;
  }
  createShadowMap();
  createDescriptors();
  createDynamicBuffers();
  buildDrawCalls();
  createPipelines();
  createFrames();
  initImGui();
  return true;
}

void Renderer::destroy() {
  if (!m_app) return; // already destroyed (idempotent for the destructor path)
  vkDeviceWaitIdle(m_ctx.device());
  destroyImGui();
  destroyFrames();
  destroyPipelines();
  destroyDynamicBuffers();
  destroyDescriptors();
  m_model.destroy(m_ctx);
  m_scene.destroy(m_ctx);
  m_pool.destroy();
  destroyPresentSemaphores();
  destroyShadowMap();
  if (m_timestampPool) {
    vkDestroyQueryPool(m_ctx.device(), m_timestampPool, nullptr);
    m_timestampPool = VK_NULL_HANDLE;
  }
  m_swap.destroy(m_ctx);
  m_app = nullptr;
}

void Renderer::createShadowMap() {
  VkDevice device = m_ctx.device();
  VkImageCreateInfo imageInfo = imageCI(m_depthFormat, {kShadowMapSize, kShadowMapSize},
                                        VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                                            VK_IMAGE_USAGE_SAMPLED_BIT);
  VmaAllocationCreateInfo allocInfo{};
  allocInfo.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
  vmaCreateImage(m_ctx.allocator(), &imageInfo, &allocInfo, &m_shadowImage, &m_shadowAlloc, nullptr);

  VkImageViewCreateInfo viewInfo =
      imageViewCI(m_shadowImage, m_depthFormat, VK_IMAGE_ASPECT_DEPTH_BIT);
  vkCreateImageView(device, &viewInfo, nullptr, &m_shadowView);

  VkSamplerCreateInfo samplerInfo = samplerCI(VK_FILTER_LINEAR, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER, 1.0f);
  samplerInfo.compareEnable = VK_TRUE;
  samplerInfo.compareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
  samplerInfo.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;
  vkCreateSampler(device, &samplerInfo, nullptr, &m_shadowSampler);
  spdlog::info("Shadow map created ({}x{} {})", kShadowMapSize, kShadowMapSize,
               static_cast<int>(m_depthFormat));
}

void Renderer::destroyShadowMap() {
  VkDevice device = m_ctx.device();
  if (m_shadowSampler) {
    vkDestroySampler(device, m_shadowSampler, nullptr);
    m_shadowSampler = VK_NULL_HANDLE;
  }
  if (m_shadowView) {
    vkDestroyImageView(device, m_shadowView, nullptr);
    m_shadowView = VK_NULL_HANDLE;
  }
  if (m_shadowImage) {
    vkDestroyImage(device, m_shadowImage, nullptr);
    vmaFreeMemory(m_ctx.allocator(), m_shadowAlloc);
    m_shadowImage = VK_NULL_HANDLE;
  }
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

void Renderer::initImGui() {
  VkDevice device = m_ctx.device();

  // GPU timestamp queries: 2 queries per pass, per frame in flight.
  VkPhysicalDeviceProperties props{};
  vkGetPhysicalDeviceProperties(m_ctx.physicalDevice(), &props);
  m_timestampPeriod = props.limits.timestampPeriod;
  VkQueryPoolCreateInfo queryCI{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
  queryCI.queryType = VK_QUERY_TYPE_TIMESTAMP;
  queryCI.queryCount = kMaxPasses * 2 * kMaxFramesInFlight;
  vkCreateQueryPool(device, &queryCI, nullptr, &m_timestampPool);

  // ImGui descriptor pool (standard example sizes).
  VkDescriptorPoolSize poolSizes[] = {
      {VK_DESCRIPTOR_TYPE_SAMPLER, 1000},
      {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1000},
      {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1000},
      {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1000},
      {VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 1000},
      {VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, 1000},
      {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1000},
      {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1000},
      {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1000},
      {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC, 1000},
      {VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT, 1000},
  };
  VkDescriptorPoolCreateInfo poolCI{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
  poolCI.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
  poolCI.maxSets = 1000 * IM_ARRAYSIZE(poolSizes);
  poolCI.poolSizeCount = IM_ARRAYSIZE(poolSizes);
  poolCI.pPoolSizes = poolSizes;
  vkCreateDescriptorPool(device, &poolCI, nullptr, &m_imguiPool);

  IMGUI_CHECKVERSION();
  ImGui::CreateContext();
  ImGui::StyleColorsDark();
  ImGui_ImplGlfw_InitForVulkan(m_app->window(), true);

  VkFormat swapFormat = m_swap.format();
  ImGui_ImplVulkan_InitInfo info{};
  info.ApiVersion = VK_API_VERSION_1_3;
  info.Instance = m_ctx.instance();
  info.PhysicalDevice = m_ctx.physicalDevice();
  info.Device = device;
  info.QueueFamily = m_ctx.queueFamily();
  info.Queue = m_ctx.graphicsQueue();
  info.DescriptorPool = m_imguiPool;
  info.MinImageCount = kMaxFramesInFlight;
  info.ImageCount = kMaxFramesInFlight;
  info.PipelineInfoMain.RenderPass = VK_NULL_HANDLE;
  info.PipelineInfoMain.Subpass = 0;
  info.PipelineInfoMain.MSAASamples = VK_SAMPLE_COUNT_1_BIT;
  info.PipelineInfoMain.PipelineRenderingCreateInfo.sType =
      VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO_KHR;
  info.PipelineInfoMain.PipelineRenderingCreateInfo.colorAttachmentCount = 1;
  info.PipelineInfoMain.PipelineRenderingCreateInfo.pColorAttachmentFormats = &swapFormat;
  info.UseDynamicRendering = true;
  ImGui_ImplVulkan_Init(&info);
  spdlog::info("ImGui initialized (dynamic rendering, {} passes timestamped)", kMaxPasses);
}

void Renderer::destroyImGui() {
  if (!m_imguiPool) return;
  ImGui_ImplVulkan_Shutdown();
  ImGui_ImplGlfw_Shutdown();
  ImGui::DestroyContext();
  vkDestroyDescriptorPool(m_ctx.device(), m_imguiPool, nullptr);
  m_imguiPool = VK_NULL_HANDLE;
}

void Renderer::beginImGuiFrame() {
  ImGui_ImplVulkan_NewFrame();
  ImGui_ImplGlfw_NewFrame();
  ImGui::NewFrame();

  ImGui::Begin("vkengine");
  float fps = ImGui::GetIO().Framerate;
  ImGui::Text("FPS: %.1f  (%.3f ms/frame)", fps, 1000.0f / std::max(fps, 0.001f));
  ImGui::Separator();
  for (uint32_t i = 0; i < kMaxPasses; ++i) {
    ImGui::Text("%s pass: %.3f ms", kPassNames[i], m_passTimesMs[i]);
  }
  ImGui::Separator();
  ImGui::Text("Instances: %u", kInstanceCount);
  uint64_t hits = m_pool.hits();
  uint64_t misses = m_pool.misses();
  float hitRate = (hits + misses) > 0 ? 100.0f * static_cast<float>(hits) /
                                            static_cast<float>(hits + misses)
                                      : 0.0f;
  ImGui::Text("Transient images: %zu (hit %.1f%%)", m_pool.size(), hitRate);
  ImGui::End();

  ImGui::Render();
}

void Renderer::readbackTimestamps() {
  if (!m_timestampPool) return;
  std::array<uint64_t, kMaxPasses * 2> timestamps{};
  VkResult result = vkGetQueryPoolResults(
      m_ctx.device(), m_timestampPool, m_frameIndex * kMaxPasses * 2, kMaxPasses * 2,
      sizeof(timestamps), timestamps.data(), sizeof(uint64_t), VK_QUERY_RESULT_64_BIT);
  if (result != VK_SUCCESS) return;
  for (uint32_t i = 0; i < kMaxPasses; ++i) {
    uint64_t start = timestamps[i * 2];
    uint64_t end = timestamps[i * 2 + 1];
    m_passTimesMs[i] = (end > start) ? static_cast<float>((end - start) * m_timestampPeriod / 1e6)
                                     : 0.0f;
  }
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
                      VkBuffer& buffer, VmaAllocation& allocation, void*& mapped) {  VkBufferCreateInfo bufferInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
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

void setViewportAndScissor(VkCommandBuffer cmd, VkExtent2D extent) {
  VkViewport viewport{0.0f, 0.0f, static_cast<float>(extent.width),
                      static_cast<float>(extent.height), 0.0f, 1.0f};
  vkCmdSetViewport(cmd, 0, 1, &viewport);
  VkRect2D scissor{{0, 0}, extent};
  vkCmdSetScissor(cmd, 0, 1, &scissor);
}

} // namespace

void Renderer::createDynamicBuffers() {
  for (Frame& frame : m_frames) {
    createHostBuffer(m_ctx.allocator(), sizeof(SceneUBO),
                     VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, frame.uboBuffer, frame.uboAlloc,
                     frame.uboMapped);
    createHostBuffer(m_ctx.allocator(), kTotalObjects * sizeof(InstanceData),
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

  // Bindless scene set 0: texture array (PARTIALLY_BOUND) + shadow map.
  VkDescriptorSetLayoutBinding textureBinding = descSetLayoutBinding(
      0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT,
      kBindlessTextureCount);
  VkDescriptorSetLayoutBinding shadowBinding = descSetLayoutBinding(
      1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT);
  VkDescriptorSetLayoutBinding bindings[2] = {textureBinding, shadowBinding};
  VkDescriptorBindingFlags bindingFlags[2] = {VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT, 0};
  VkDescriptorSetLayoutBindingFlagsCreateInfo flagsCI{
      VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO};
  flagsCI.bindingCount = 2;
  flagsCI.pBindingFlags = bindingFlags;
  VkDescriptorSetLayoutCreateInfo sceneSetLayoutCI{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
  sceneSetLayoutCI.pNext = &flagsCI;
  sceneSetLayoutCI.bindingCount = 2;
  sceneSetLayoutCI.pBindings = bindings;
  vkCreateDescriptorSetLayout(device, &sceneSetLayoutCI, nullptr, &m_sceneSetLayout);

  VkDescriptorPoolSize scenePoolSize{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                     kBindlessTextureCount + 1};
  VkDescriptorPoolCreateInfo scenePoolCI{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
  scenePoolCI.maxSets = 1;
  scenePoolCI.poolSizeCount = 1;
  scenePoolCI.pPoolSizes = &scenePoolSize;
  vkCreateDescriptorPool(device, &scenePoolCI, nullptr, &m_sceneSetPool);

  allocInfo.descriptorPool = m_sceneSetPool;
  allocInfo.descriptorSetCount = 1;
  allocInfo.pSetLayouts = &m_sceneSetLayout;
  vkAllocateDescriptorSets(device, &allocInfo, &m_sceneSet);

  std::vector<VkDescriptorImageInfo> textureInfos;
  textureInfos.reserve(m_scene.textureCount() + m_model.textures().size());
  for (size_t i = 0; i < m_scene.textureCount(); ++i) {
    textureInfos.push_back({m_scene.textureSampler(i), m_scene.textureView(i),
                            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL});
  }
  m_modelTexBase = static_cast<uint32_t>(textureInfos.size());
  for (const Texture& tex : m_model.textures()) {
    textureInfos.push_back({tex.sampler(), tex.view(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL});
  }
  VkWriteDescriptorSet writes[2];
  writes[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
  writes[0].dstSet = m_sceneSet;
  writes[0].dstBinding = 0;
  writes[0].descriptorCount = static_cast<uint32_t>(textureInfos.size());
  writes[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
  writes[0].pImageInfo = textureInfos.data();
  VkDescriptorImageInfo shadowInfo{m_shadowSampler, m_shadowView,
                                   VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL};
  writes[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
  writes[1].dstSet = m_sceneSet;
  writes[1].dstBinding = 1;
  writes[1].descriptorCount = 1;
  writes[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
  writes[1].pImageInfo = &shadowInfo;
  vkUpdateDescriptorSets(device, 2, writes, 0, nullptr);
}

void Renderer::destroyDescriptors() {
  VkDevice device = m_ctx.device();
  if (m_sceneSetPool) {
    vkDestroyDescriptorPool(device, m_sceneSetPool, nullptr);
    m_sceneSetPool = VK_NULL_HANDLE;
  }
  if (m_sceneSetLayout) {
    vkDestroyDescriptorSetLayout(device, m_sceneSetLayout, nullptr);
    m_sceneSetLayout = VK_NULL_HANDLE;
  }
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

void Renderer::checkShaderHotReload() {
  bool changed = false;
  for (const char* name : kShaderFiles) {
    std::error_code ec;
    auto mtime =
        std::filesystem::last_write_time(std::filesystem::path(VKENGINE_SHADER_DIR) / name, ec);
    if (ec) continue;
    auto& last = m_shaderMtimes[name];
    if (last != mtime) {
      last = mtime;
      changed = true;
    }
  }
  if (changed) {
    spdlog::info("Shader change detected, rebuilding pipelines");
    vkDeviceWaitIdle(m_ctx.device());
    destroyPipelines();
    createPipelines();
    spdlog::info("Pipelines rebuilt");
  }
}

void Renderer::createPipelines() {
  // Record current shader mtimes so the first hot-reload check is a no-op.
  for (const char* name : kShaderFiles) {
    std::error_code ec;
    auto mtime =
        std::filesystem::last_write_time(std::filesystem::path(VKENGINE_SHADER_DIR) / name, ec);
    if (!ec) m_shaderMtimes[name] = mtime;
  }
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
      {8, 1, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(InstanceData, params)},
  };
  std::vector<VkDescriptorSetLayout> sceneSetLayouts = {m_sceneSetLayout, m_sceneUboLayout};
  m_scenePipeline = Pipeline::create(m_ctx, vs, fs, vertexLayout, sceneSetLayouts, nullptr, 0,
                                     std::vector<VkFormat>{m_colorFormat}, m_depthFormat, m_samples);

  // Depth-only shadow pass: same instanced geometry, light-space push constant.
  auto shadowVs = compileGlsl(loadShaderFile("shadow.vert.glsl"), VK_SHADER_STAGE_VERTEX_BIT,
                              "shadow.vert.glsl");
  auto shadowFs = compileGlsl(loadShaderFile("shadow.frag.glsl"), VK_SHADER_STAGE_FRAGMENT_BIT,
                              "shadow.frag.glsl");
  if (shadowVs.empty() || shadowFs.empty()) {
    spdlog::critical("Failed to compile shadow shaders");
    std::abort();
  }
  VkPushConstantRange shadowPushConstant{VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(glm::mat4)};
  // Depth-only shadow shader only consumes position + model; declare only those
  // attributes so the validation layer doesn't warn about unconsumed locations.
  VertexLayout shadowVertexLayout;
  shadowVertexLayout.bindings = vertexLayout.bindings;
  shadowVertexLayout.attributes = {
      {0, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(Vertex, pos)},
      {3, 1, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(InstanceData, model) + 0 * sizeof(glm::vec4)},
      {4, 1, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(InstanceData, model) + 1 * sizeof(glm::vec4)},
      {5, 1, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(InstanceData, model) + 2 * sizeof(glm::vec4)},
      {6, 1, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(InstanceData, model) + 3 * sizeof(glm::vec4)},
  };
  m_shadowPipeline = Pipeline::create(m_ctx, shadowVs, shadowFs, shadowVertexLayout, {},
                                      &shadowPushConstant, 1, {}, m_depthFormat,
                                      VK_SAMPLE_COUNT_1_BIT, 1.25f, 1.75f);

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
                                    &postPushConstant, 1, std::vector<VkFormat>{m_swap.format()},
                                    VK_FORMAT_UNDEFINED, VK_SAMPLE_COUNT_1_BIT);
}

void Renderer::destroyPipelines() {
  VkDevice device = m_ctx.device();
  m_postPipeline.destroy(device);
  m_shadowPipeline.destroy(device);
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
      float texIndex = static_cast<float>((i * 7 + j * 3) % 4);
      float metallic = static_cast<float>((i + j) % 3) * 0.35f;
      float roughness = 0.2f + 0.7f * (0.5f + 0.5f * std::sin(i * 2.1f + j * 1.7f));
      out[idx++] = {model, glm::vec4(c, 1.0f),
                    glm::vec4(texIndex, metallic, roughness, 0.0f)};
    }
  }
}

void Renderer::fillModelInstances(float time, InstanceData* out, uint32_t offset) {
  const float spacing = 2.6f;
  const glm::mat4 groupRot =
      glm::rotate(glm::mat4(1.0f), time * 0.2f, glm::vec3(0.0f, 1.0f, 0.0f));
  const Material& material =
      m_model.materials().empty() ? Material{} : m_model.materials()[0];
  uint32_t idx = 0;
  for (int i = 0; i < kSphereGridSize; ++i) {
    for (int j = 0; j < kSphereGridSize; ++j) {
      glm::vec3 pos((i - (kSphereGridSize - 1) * 0.5f) * spacing, 1.6f,
                    (j - (kSphereGridSize - 1) * 0.5f) * spacing);
      glm::mat4 model = groupRot * glm::translate(glm::mat4(1.0f), pos) *
                        glm::scale(glm::mat4(1.0f), glm::vec3(0.9f));
      float texIndex = (material.baseColorTex >= 0.0f)
                           ? static_cast<float>(m_modelTexBase) + material.baseColorTex
                           : 0.0f;
      out[offset + idx++] = {model, material.color,
                             glm::vec4(texIndex, material.metallic, material.roughness, 0.0f)};
    }
  }
}

void Renderer::buildDrawCalls() {
  m_draws.clear();
  // Procedural cube grid (16-bit indices).
  m_draws.push_back({m_scene.vertexBuffer(), m_scene.indexBuffer(), VK_INDEX_TYPE_UINT16,
                     m_scene.indexCount(), 0, 0, kInstanceCount});
  // Loaded glTF model meshes (32-bit indices), one instance grid per mesh.
  uint32_t firstInstance = kInstanceCount;
  for (const MeshData& mesh : m_model.meshes()) {
    m_draws.push_back({m_model.vertexBuffer(), m_model.indexBuffer(), VK_INDEX_TYPE_UINT32,
                       mesh.counts.x, mesh.counts.y, firstInstance, kSphereCount});
    firstInstance += kSphereCount;
  }
  spdlog::info("{} draw calls built ({} cubes + {} model instances)", m_draws.size(),
               kInstanceCount, kSphereCount);
}

void Renderer::updateSceneUniforms(Frame& frame, float aspect, const glm::vec3& eye) {
  const glm::vec3 lightDir = glm::normalize(glm::vec3(0.5f, 1.0f, 0.3f));
  glm::vec3 lightPos = -lightDir * 25.0f;
  glm::mat4 lightView = glm::lookAt(lightPos, glm::vec3(0.0f), glm::vec3(0.0f, 1.0f, 0.0f));
  glm::mat4 lightProj = glm::ortho(-15.0f, 15.0f, -15.0f, 15.0f, 0.1f, 60.0f);
  m_lightVP = lightProj * lightView;

  SceneUBO* ubo = static_cast<SceneUBO*>(frame.uboMapped);
  ubo->viewProj = m_camera.proj(aspect) * m_camera.view();
  ubo->lightVP = m_lightVP;
  ubo->cameraPos = glm::vec4(eye, 1.0f);
  ubo->lightDir = glm::vec4(lightDir, 0.0f);
  ubo->lightColor = glm::vec4(3.0f, 2.9f, 2.7f, 1.0f); // HDR intensity
  ubo->ambient = glm::vec4(0.12f, 0.12f, 0.16f, 1.0f);
}

void Renderer::drawFrame() {
  checkShaderHotReload();
  VkDevice device = m_ctx.device();
  Frame& frame = m_frames[m_frameIndex];
  vkWaitForFences(device, 1, &frame.inFlight, VK_TRUE, UINT64_MAX);
  // The query range for this frame is first written by an earlier frame; skip the
  // readback until every range has been used at least once.
  if (m_frameCounter >= kMaxFramesInFlight) readbackTimestamps();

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
  InstanceData* instances = static_cast<InstanceData*>(frame.instanceMapped);
  fillInstances(m_app->time(), instances);
  fillModelInstances(m_app->time(), instances, kInstanceCount);
  beginImGuiFrame();

  ResourceHandle present =
      buildGraph(cmd, m_swap.images()[m_imageIndex], m_swap.views()[m_imageIndex],
                 m_postSets[m_frameIndex], frame.uboSet, frame.instanceBuffer, m_exposure);
  m_graph.setTimestampPool(m_timestampPool, m_frameIndex * kMaxPasses * 2);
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
  m_shadowHandle = kInvalidHandle;
  m_presentHandle = kInvalidHandle;

  // Shadow pass: render the instanced scene's depth from the light's POV.
  m_graph.addPass(
      "shadow",
      [this](ResourceBuilder& b) {
        ImageDesc shadowDesc{m_depthFormat, {kShadowMapSize, kShadowMapSize},
                             VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                                 VK_IMAGE_USAGE_SAMPLED_BIT};
        m_shadowHandle = b.addExternalImage("shadowMap", m_shadowImage, m_shadowView, shadowDesc,
                                            VK_IMAGE_LAYOUT_UNDEFINED, ResourceUsage::DepthWrite);
      },
      [this, instanceBuffer](RecordContext& ctx) {
        VkClearValue clearDepth;
        clearDepth.depthStencil = {1.0f, 0u};
        VkRenderingAttachmentInfo depthAtt =
            renderingAttachment(ctx.imageView(m_shadowHandle), ctx.layout(m_shadowHandle),
                                VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE, clearDepth);
        VkRenderingInfo renderingInfo = renderingCI(ctx.extent(m_shadowHandle), nullptr, 0, &depthAtt);
        vkCmdBeginRendering(ctx.cmd(), &renderingInfo);
        setViewportAndScissor(ctx.cmd(), ctx.extent(m_shadowHandle));

        vkCmdBindPipeline(ctx.cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS, m_shadowPipeline.pipeline());
        vkCmdPushConstants(ctx.cmd(), m_shadowPipeline.layout(), VK_SHADER_STAGE_VERTEX_BIT, 0,
                           sizeof(glm::mat4), &m_lightVP);
        for (const DrawCall& draw : m_draws) {
          VkBuffer vertexBuffers[2] = {draw.vertexBuffer, instanceBuffer};
          VkDeviceSize offsets[2] = {0, 0};
          vkCmdBindVertexBuffers(ctx.cmd(), 0, 2, vertexBuffers, offsets);
          vkCmdBindIndexBuffer(ctx.cmd(), draw.indexBuffer, 0, draw.indexType);
          vkCmdDrawIndexed(ctx.cmd(), draw.indexCount, draw.instanceCount, draw.firstIndex, 0,
                           draw.firstInstance);
        }
        vkCmdEndRendering(ctx.cmd());
      });

  // Scene pass: PBR + shadow sampling + bindless textures, MSAA resolved.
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
        b.readImage(m_shadowHandle, ResourceUsage::DepthRead);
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
        setViewportAndScissor(ctx.cmd(), ctx.extent(m_colorHandle));

        vkCmdBindPipeline(ctx.cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS, m_scenePipeline.pipeline());
        VkDescriptorSet sceneSets[2] = {m_sceneSet, sceneUboSet};
        vkCmdBindDescriptorSets(ctx.cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS,
                                m_scenePipeline.layout(), 0, 2, sceneSets, 0, nullptr);

        for (const DrawCall& draw : m_draws) {
          VkBuffer vertexBuffers[2] = {draw.vertexBuffer, instanceBuffer};
          VkDeviceSize offsets[2] = {0, 0};
          vkCmdBindVertexBuffers(ctx.cmd(), 0, 2, vertexBuffers, offsets);
          vkCmdBindIndexBuffer(ctx.cmd(), draw.indexBuffer, 0, draw.indexType);
          vkCmdDrawIndexed(ctx.cmd(), draw.indexCount, draw.instanceCount, draw.firstIndex, 0,
                           draw.firstInstance);
        }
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
        VkDescriptorImageInfo imageInfo{m_scene.textureSampler(0), ctx.imageView(m_resolveHandle),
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
        setViewportAndScissor(ctx.cmd(), ctx.extent(m_presentHandle));

        vkCmdBindPipeline(ctx.cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS, m_postPipeline.pipeline());
        vkCmdBindDescriptorSets(ctx.cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS,
                                m_postPipeline.layout(), 0, 1, &postSet, 0, nullptr);
        glm::vec4 params(exposure, 0.0f, 0.0f, 0.0f);
        vkCmdPushConstants(ctx.cmd(), m_postPipeline.layout(), VK_SHADER_STAGE_FRAGMENT_BIT, 0,
                           sizeof(params), &params);
        vkCmdDraw(ctx.cmd(), 3, 1, 0, 0);
        vkCmdEndRendering(ctx.cmd());
      });

  // UI pass: ImGui debug overlay composited over the post output.
  m_graph.addPass(
      "ui",
      [this](ResourceBuilder& b) {
        b.writeImage(m_presentHandle, ResourceUsage::ColorWrite);
      },
      [this](RecordContext& ctx) {
        VkClearValue clearColor;
        clearColor.color = {{0.0f, 0.0f, 0.0f, 1.0f}};
        VkRenderingAttachmentInfo colorAtt =
            renderingAttachment(ctx.imageView(m_presentHandle), ctx.layout(m_presentHandle),
                                VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE, clearColor);
        VkRenderingInfo renderingInfo = renderingCI(ctx.extent(m_presentHandle), &colorAtt, 1, nullptr);
        vkCmdBeginRendering(ctx.cmd(), &renderingInfo);
        ImGui_ImplVulkan_RenderDrawData(ImGui::GetDrawData(), ctx.cmd());
        vkCmdEndRendering(ctx.cmd());
      });

  m_graph.build(); // resource handles become valid now
  return m_presentHandle;
}

} // namespace vkengine
