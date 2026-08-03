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
#include <cstring>
#include <filesystem>

constexpr const char* kPassNames[] = {"cull", "shadow", "scene", "taa", "post", "ui"};

constexpr const char* kShaderFiles[] = {"scene.vert.glsl", "scene.frag.glsl", "shadow.vert.glsl",
                                        "shadow.frag.glsl", "post.vert.glsl", "post.frag.glsl",
                                        "cull.comp.glsl", "sky.vert.glsl", "sky.frag.glsl",
                                        "taa.vert.glsl", "taa.frag.glsl"};

// Push constants for the sky background pass: unproject each fragment to a world
// ray and sample the environment cubemap along it.
struct SkyPC {
  glm::mat4 invViewProj;
  glm::vec4 cameraPos;
  glm::vec4 screenSize;
};
static_assert(sizeof(SkyPC) == 96);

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
  m_ibl.init(m_ctx);
  createShadowMap();
  createTaaHistory();
  createDescriptors();
  createDynamicBuffers();
  buildGeometry();
  buildMeshData();
  buildScene();
  createObjectBuffers();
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
  destroyGeometry();
  destroyObjectBuffers();
  destroyDynamicBuffers();
  destroyDescriptors();
  m_ibl.destroy(m_ctx);
  m_model.destroy(m_ctx);
  m_scene.destroy(m_ctx);
  m_pool.destroy();
  destroyPresentSemaphores();
  destroyShadowMap();
  destroyTaaHistory();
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

void Renderer::createTaaHistory() {
  VkDevice device = m_ctx.device();
  for (int i = 0; i < 2; ++i) {
    VkImageCreateInfo imageInfo = imageCI(m_colorFormat, m_swap.extent(),
                                          VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                              VK_IMAGE_USAGE_SAMPLED_BIT);
    VmaAllocationCreateInfo allocInfo{};
    allocInfo.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    vmaCreateImage(m_ctx.allocator(), &imageInfo, &allocInfo, &m_taaHistory[i],
                   &m_taaHistoryAlloc[i], nullptr);
    VkImageViewCreateInfo viewInfo =
        imageViewCI(m_taaHistory[i], m_colorFormat, VK_IMAGE_ASPECT_COLOR_BIT);
    vkCreateImageView(device, &viewInfo, nullptr, &m_taaHistoryView[i]);
  }
  // Present the ping-pong images in the layouts the first TAA pass expects:
  // history[0] is read first (as if previously written), history[1] is written
  // first (as if previously read).
  m_ctx.immediateSubmit([&](VkCommandBuffer cmd) {
    VkImageMemoryBarrier2 barriers[2]{};
    for (VkImageMemoryBarrier2& b : barriers) {
      b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
      b.srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
      b.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
      b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
      b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
      b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
      b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    }
    barriers[0].image = m_taaHistory[0];
    barriers[0].newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    barriers[1].image = m_taaHistory[1];
    barriers[1].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.imageMemoryBarrierCount = 2;
    dep.pImageMemoryBarriers = barriers;
    vkCmdPipelineBarrier2(cmd, &dep);
  });
  m_taaHistoryIndex = 0;
}

void Renderer::destroyTaaHistory() {
  VkDevice device = m_ctx.device();
  for (int i = 0; i < 2; ++i) {
    if (m_taaHistoryView[i]) {
      vkDestroyImageView(device, m_taaHistoryView[i], nullptr);
      m_taaHistoryView[i] = VK_NULL_HANDLE;
    }
    if (m_taaHistory[i]) {
      vkDestroyImage(device, m_taaHistory[i], nullptr);
      vmaFreeMemory(m_ctx.allocator(), m_taaHistoryAlloc[i]);
      m_taaHistory[i] = VK_NULL_HANDLE;
    }
  }
}

void Renderer::recreateSwapchain() {
  vkDeviceWaitIdle(m_ctx.device());
  // If the surface has collapsed to zero size (e.g. during minimize), keep the
  // existing swapchain; creating one with a 0x0 extent would fail.
  VkExtent2D fbSize = m_app->framebufferSize();
  if (fbSize.width == 0 || fbSize.height == 0) {
    spdlog::info("Swapchain recreate deferred (surface size is zero)");
    return;
  }
  m_pool.reset(); // old-size transient attachments no longer needed
  destroyTaaHistory();
  destroyPresentSemaphores();
  m_swap.destroy(m_ctx);
  createSwapchain();
  createTaaHistory();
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
  ImGui::GetIO().FontGlobalScale = 1.3f; // readable debug overlay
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

  ImGui::SetNextWindowPos(ImVec2(12.0f, 12.0f), ImGuiCond_FirstUseEver);
  ImGui::SetNextWindowSize(ImVec2(360.0f, 280.0f), ImGuiCond_FirstUseEver);
  ImGui::Begin("vkengine");
  float fps = ImGui::GetIO().Framerate;
  ImGui::Text("FPS: %.1f  (%.3f ms/frame)", fps, 1000.0f / std::max(fps, 0.001f));
  ImGui::Separator();
  for (uint32_t i = 0; i < kMaxPasses; ++i) {
    ImGui::Text("%s pass: %.3f ms", kPassNames[i], m_passTimesMs[i]);
  }
  ImGui::Separator();
  ImGui::Text("Draw objects: %u", objectCount());
  ImGui::Text("Point lights: %zu", m_pointLights.size());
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

// Halton radical-inverse sequence for the TAA subpixel jitter.
float halton(uint32_t index, uint32_t base) {
  float result = 0.0f;
  float f = 1.0f / static_cast<float>(base);
  uint32_t i = index;
  while (i > 0) {
    result += f * static_cast<float>(i % base);
    i /= base;
    f /= static_cast<float>(base);
  }
  return result;
}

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

void setViewportAndScissor(VkCommandBuffer cmd, VkExtent2D extent) {
  VkViewport viewport{0.0f, 0.0f, static_cast<float>(extent.width),
                      static_cast<float>(extent.height), 0.0f, 1.0f};
  vkCmdSetViewport(cmd, 0, 1, &viewport);
  VkRect2D scissor{{0, 0}, extent};
  vkCmdSetScissor(cmd, 0, 1, &scissor);
}

VkBuffer createDeviceBuffer(Context& ctx, VkDeviceSize size, VkBufferUsageFlags usage,
                            const void* data, VmaAllocation& outAllocation) {
  VkBufferCreateInfo bufferInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  bufferInfo.size = size;
  bufferInfo.usage = usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
  bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

  VmaAllocationCreateInfo deviceAllocInfo{};
  deviceAllocInfo.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
  VkBuffer buffer = VK_NULL_HANDLE;
  vmaCreateBuffer(ctx.allocator(), &bufferInfo, &deviceAllocInfo, &buffer, &outAllocation, nullptr);

  VkBufferCreateInfo stagingInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  stagingInfo.size = size;
  stagingInfo.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
  VkBuffer staging = VK_NULL_HANDLE;
  VmaAllocation stagingAlloc = VK_NULL_HANDLE;
  VmaAllocationCreateInfo stagingAllocInfo{};
  stagingAllocInfo.usage = VMA_MEMORY_USAGE_AUTO;
  stagingAllocInfo.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT;
  vmaCreateBuffer(ctx.allocator(), &stagingInfo, &stagingAllocInfo, &staging, &stagingAlloc, nullptr);

  void* mapped = nullptr;
  vmaMapMemory(ctx.allocator(), stagingAlloc, &mapped);
  std::memcpy(mapped, data, size);
  vmaUnmapMemory(ctx.allocator(), stagingAlloc);

  ctx.immediateSubmit([&](VkCommandBuffer cmd) {
    VkBufferCopy copy{0, 0, size};
    vkCmdCopyBuffer(cmd, staging, buffer, 1, &copy);
  });

  vmaDestroyBuffer(ctx.allocator(), staging, stagingAlloc);
  return buffer;
}

} // namespace

void Renderer::createDynamicBuffers() {
  for (Frame& frame : m_frames) {
    createHostBuffer(m_ctx.allocator(), sizeof(SceneUBO),
                     VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, frame.uboBuffer, frame.uboAlloc,
                     frame.uboMapped);

    VkDescriptorBufferInfo bufferInfo{frame.uboBuffer, 0, sizeof(SceneUBO)};
    VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    write.dstSet = frame.uboSet;
    write.dstBinding = 0;
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    write.pBufferInfo = &bufferInfo;
    vkUpdateDescriptorSets(m_ctx.device(), 1, &write, 0, nullptr);
  }
  spdlog::info("Dynamic UBO buffers created");
}

void Renderer::createObjectBuffers() {
  for (Frame& frame : m_frames) {
    // ObjectData[] SSBO (host-visible, filled per frame).
    createHostBuffer(m_ctx.allocator(), objectCount() * sizeof(ObjectData),
                     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, frame.objectBuffer, frame.objectAlloc,
                     frame.objectMapped);
    // GPU-written indirect command + draw count buffers.
    VkBufferCreateInfo indirectCI{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    indirectCI.size = objectCount() * sizeof(VkDrawIndexedIndirectCommand);
    indirectCI.usage = VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    VmaAllocationCreateInfo indirectAllocInfo{};
    indirectAllocInfo.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    vmaCreateBuffer(m_ctx.allocator(), &indirectCI, &indirectAllocInfo, &frame.indirectBuffer,
                    &frame.indirectAlloc, nullptr);
    VkBufferCreateInfo countCI{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    countCI.size = sizeof(uint32_t);
    countCI.usage = VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                    VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    VmaAllocationCreateInfo countAllocInfo{};
    countAllocInfo.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    vmaCreateBuffer(m_ctx.allocator(), &countCI, &countAllocInfo, &frame.drawCountBuffer,
                    &frame.drawCountAlloc, nullptr);

    VkDescriptorBufferInfo objectsInfo{frame.objectBuffer, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo meshesInfo{m_meshDataBuffer, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo indirectInfo{frame.indirectBuffer, 0, VK_WHOLE_SIZE};
    VkDescriptorBufferInfo countInfo{frame.drawCountBuffer, 0, VK_WHOLE_SIZE};
    VkWriteDescriptorSet writes[4] = {
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, frame.objectSet, 0, 0, 1,
         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &objectsInfo, nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, frame.objectSet, 1, 0, 1,
         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &meshesInfo, nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, frame.objectSet, 2, 0, 1,
         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &indirectInfo, nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, frame.objectSet, 3, 0, 1,
         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &countInfo, nullptr},
    };
    vkUpdateDescriptorSets(m_ctx.device(), 4, writes, 0, nullptr);
  }
  spdlog::info("Object/indirect buffers + set 2 created ({} objects)", objectCount());
}

void Renderer::destroyObjectBuffers() {
  for (Frame& frame : m_frames) {
    if (frame.drawCountBuffer) {
      vkDestroyBuffer(m_ctx.device(), frame.drawCountBuffer, nullptr);
      vmaFreeMemory(m_ctx.allocator(), frame.drawCountAlloc);
      frame.drawCountBuffer = VK_NULL_HANDLE;
    }
    if (frame.indirectBuffer) {
      vkDestroyBuffer(m_ctx.device(), frame.indirectBuffer, nullptr);
      vmaFreeMemory(m_ctx.allocator(), frame.indirectAlloc);
      frame.indirectBuffer = VK_NULL_HANDLE;
    }
    if (frame.objectBuffer) {
      vkDestroyBuffer(m_ctx.device(), frame.objectBuffer, nullptr);
      vmaFreeMemory(m_ctx.allocator(), frame.objectAlloc);
      frame.objectBuffer = VK_NULL_HANDLE;
    }
  }
}

void Renderer::destroyDynamicBuffers() {
  for (Frame& frame : m_frames) {
    if (frame.uboBuffer) {
      vkDestroyBuffer(m_ctx.device(), frame.uboBuffer, nullptr);
      vmaFreeMemory(m_ctx.allocator(), frame.uboAlloc);
      frame.uboBuffer = VK_NULL_HANDLE;
    }
  }
  if (m_lightsBuffer) {
    vkDestroyBuffer(m_ctx.device(), m_lightsBuffer, nullptr);
    vmaFreeMemory(m_ctx.allocator(), m_lightsAlloc);
    m_lightsBuffer = VK_NULL_HANDLE;
  }
}

void Renderer::createDescriptors() {
  VkDevice device = m_ctx.device();

  // Point-light SSBO must exist before the set-3 descriptor below is written.
  createHostBuffer(m_ctx.allocator(), kMaxPointLights * sizeof(PointLight),
                   VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, m_lightsBuffer, m_lightsAlloc,
                   m_lightsMapped);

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

  // TAA pass: current color + motion vectors + history (3 combined samplers).
  VkDescriptorSetLayoutBinding taaBindings[3] = {
      descSetLayoutBinding(0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT),
      descSetLayoutBinding(1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT),
      descSetLayoutBinding(2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT),
  };
  VkDescriptorSetLayoutCreateInfo taaLayoutCI{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
  taaLayoutCI.bindingCount = 3;
  taaLayoutCI.pBindings = taaBindings;
  vkCreateDescriptorSetLayout(device, &taaLayoutCI, nullptr, &m_taaSetLayout);

  VkDescriptorPoolSize taaPoolSize{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                   kMaxFramesInFlight * 3};
  VkDescriptorPoolCreateInfo taaPoolCI{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
  taaPoolCI.maxSets = kMaxFramesInFlight;
  taaPoolCI.poolSizeCount = 1;
  taaPoolCI.pPoolSizes = &taaPoolSize;
  vkCreateDescriptorPool(device, &taaPoolCI, nullptr, &m_taaPool);

  allocInfo.descriptorPool = m_taaPool;
  allocInfo.descriptorSetCount = 1;
  allocInfo.pSetLayouts = &m_taaSetLayout;
  for (uint32_t i = 0; i < kMaxFramesInFlight; ++i) {
    vkAllocateDescriptorSets(device, &allocInfo, &m_taaSets[i]);
  }

  // scene pass: per-frame camera/light UBO (set 1), also read by the cull compute
  VkDescriptorSetLayoutBinding uboBinding =
      descSetLayoutBinding(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                           VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT |
                               VK_SHADER_STAGE_COMPUTE_BIT);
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

  // Bindless scene set 0: texture array (PARTIALLY_BOUND), shadow map, IBL.
  VkDescriptorSetLayoutBinding textureBinding = descSetLayoutBinding(
      0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT,
      kBindlessTextureCount);
  VkDescriptorSetLayoutBinding shadowBinding = descSetLayoutBinding(
      1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT);
  VkDescriptorSetLayoutBinding irradianceBinding = descSetLayoutBinding(
      2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT);
  VkDescriptorSetLayoutBinding prefilterBinding = descSetLayoutBinding(
      3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT);
  VkDescriptorSetLayoutBinding brdfBinding = descSetLayoutBinding(
      4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT);
  VkDescriptorSetLayoutBinding envBinding = descSetLayoutBinding(
      5, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT);
  VkDescriptorSetLayoutBinding bindings[6] = {textureBinding, shadowBinding, irradianceBinding,
                                              prefilterBinding, brdfBinding, envBinding};
  VkDescriptorBindingFlags bindingFlags[6] = {VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT, 0, 0,
                                              0, 0, 0};
  VkDescriptorSetLayoutBindingFlagsCreateInfo flagsCI{
      VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO};
  flagsCI.bindingCount = 6;
  flagsCI.pBindingFlags = bindingFlags;
  VkDescriptorSetLayoutCreateInfo sceneSetLayoutCI{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
  sceneSetLayoutCI.pNext = &flagsCI;
  sceneSetLayoutCI.bindingCount = 6;
  sceneSetLayoutCI.pBindings = bindings;
  vkCreateDescriptorSetLayout(device, &sceneSetLayoutCI, nullptr, &m_sceneSetLayout);

  VkDescriptorPoolSize scenePoolSize{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                     kBindlessTextureCount + 5};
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
  VkWriteDescriptorSet writes[6];
  writes[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
  writes[0].dstSet = m_sceneSet;
  writes[0].dstBinding = 0;
  writes[0].descriptorCount = static_cast<uint32_t>(textureInfos.size());
  writes[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
  writes[0].pImageInfo = textureInfos.data();
  VkDescriptorImageInfo shadowInfo{m_shadowSampler, m_shadowView,
                                   VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL};
  VkDescriptorImageInfo irradianceInfo{m_ibl.irradianceSampler(), m_ibl.irradianceView(),
                                       VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
  VkDescriptorImageInfo prefilterInfo{m_ibl.prefilterSampler(), m_ibl.prefilterView(),
                                      VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
  VkDescriptorImageInfo brdfInfo{m_ibl.brdfSampler(), m_ibl.brdfView(),
                                 VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
  VkDescriptorImageInfo envInfo{m_ibl.envSampler(), m_ibl.envView(),
                                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
  writes[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
  writes[1].dstSet = m_sceneSet;
  writes[1].dstBinding = 1;
  writes[1].descriptorCount = 1;
  writes[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
  writes[1].pImageInfo = &shadowInfo;
  writes[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
  writes[2].dstSet = m_sceneSet;
  writes[2].dstBinding = 2;
  writes[2].descriptorCount = 1;
  writes[2].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
  writes[2].pImageInfo = &irradianceInfo;
  writes[3] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
  writes[3].dstSet = m_sceneSet;
  writes[3].dstBinding = 3;
  writes[3].descriptorCount = 1;
  writes[3].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
  writes[3].pImageInfo = &prefilterInfo;
  writes[4] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
  writes[4].dstSet = m_sceneSet;
  writes[4].dstBinding = 4;
  writes[4].descriptorCount = 1;
  writes[4].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
  writes[4].pImageInfo = &brdfInfo;
  writes[5] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
  writes[5].dstSet = m_sceneSet;
  writes[5].dstBinding = 5;
  writes[5].descriptorCount = 1;
  writes[5].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
  writes[5].pImageInfo = &envInfo;
  vkUpdateDescriptorSets(device, 6, writes, 0, nullptr);

  // Set 2: per-frame object/mesh/indirect SSBOs, shared by culling compute,
  // scene and shadow passes.
  VkDescriptorSetLayoutBinding objectBinding = descSetLayoutBinding(
      0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_COMPUTE_BIT);
  VkDescriptorSetLayoutBinding meshBinding = descSetLayoutBinding(
      1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_COMPUTE_BIT);
  VkDescriptorSetLayoutBinding indirectBinding = descSetLayoutBinding(
      2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT);
  VkDescriptorSetLayoutBinding countBinding = descSetLayoutBinding(
      3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT);
  VkDescriptorSetLayoutBinding objectBindings[4] = {objectBinding, meshBinding, indirectBinding,
                                                    countBinding};
  VkDescriptorSetLayoutCreateInfo objectLayoutCI{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
  objectLayoutCI.bindingCount = 4;
  objectLayoutCI.pBindings = objectBindings;
  vkCreateDescriptorSetLayout(device, &objectLayoutCI, nullptr, &m_sceneObjectLayout);

  VkDescriptorPoolSize objectPoolSize{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, kMaxFramesInFlight * 4};
  VkDescriptorPoolCreateInfo objectPoolCI{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
  objectPoolCI.maxSets = kMaxFramesInFlight;
  objectPoolCI.poolSizeCount = 1;
  objectPoolCI.pPoolSizes = &objectPoolSize;
  vkCreateDescriptorPool(device, &objectPoolCI, nullptr, &m_sceneObjectPool);

  allocInfo.descriptorPool = m_sceneObjectPool;
  allocInfo.descriptorSetCount = 1;
  allocInfo.pSetLayouts = &m_sceneObjectLayout;
  for (Frame& frame : m_frames) {
    vkAllocateDescriptorSets(device, &allocInfo, &frame.objectSet);
  }

  // Set 3: point-light SSBO (read by the scene fragment shader).
  VkDescriptorSetLayoutBinding lightBinding =
      descSetLayoutBinding(0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_FRAGMENT_BIT);
  VkDescriptorSetLayoutCreateInfo lightLayoutCI{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
  lightLayoutCI.bindingCount = 1;
  lightLayoutCI.pBindings = &lightBinding;
  vkCreateDescriptorSetLayout(device, &lightLayoutCI, nullptr, &m_lightsLayout);

  VkDescriptorPoolSize lightPoolSize{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1};
  VkDescriptorPoolCreateInfo lightPoolCI{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
  lightPoolCI.maxSets = 1;
  lightPoolCI.poolSizeCount = 1;
  lightPoolCI.pPoolSizes = &lightPoolSize;
  vkCreateDescriptorPool(device, &lightPoolCI, nullptr, &m_lightsPool);

  VkDescriptorSetAllocateInfo lightAllocInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
  lightAllocInfo.descriptorPool = m_lightsPool;
  lightAllocInfo.descriptorSetCount = 1;
  lightAllocInfo.pSetLayouts = &m_lightsLayout;
  vkAllocateDescriptorSets(device, &lightAllocInfo, &m_lightsSet);

  VkDescriptorBufferInfo lightsInfo{m_lightsBuffer, 0, VK_WHOLE_SIZE};
  VkWriteDescriptorSet lightWrite{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
  lightWrite.dstSet = m_lightsSet;
  lightWrite.dstBinding = 0;
  lightWrite.descriptorCount = 1;
  lightWrite.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
  lightWrite.pBufferInfo = &lightsInfo;
  vkUpdateDescriptorSets(device, 1, &lightWrite, 0, nullptr);
}

void Renderer::destroyDescriptors() {
  VkDevice device = m_ctx.device();
  if (m_taaPool) {
    vkDestroyDescriptorPool(device, m_taaPool, nullptr);
    m_taaPool = VK_NULL_HANDLE;
  }
  if (m_taaSetLayout) {
    vkDestroyDescriptorSetLayout(device, m_taaSetLayout, nullptr);
    m_taaSetLayout = VK_NULL_HANDLE;
  }
  if (m_lightsPool) {
    vkDestroyDescriptorPool(device, m_lightsPool, nullptr);
    m_lightsPool = VK_NULL_HANDLE;
  }
  if (m_lightsLayout) {
    vkDestroyDescriptorSetLayout(device, m_lightsLayout, nullptr);
    m_lightsLayout = VK_NULL_HANDLE;
  }
  if (m_sceneObjectPool) {
    vkDestroyDescriptorPool(device, m_sceneObjectPool, nullptr);
    m_sceneObjectPool = VK_NULL_HANDLE;
  }
  if (m_sceneObjectLayout) {
    vkDestroyDescriptorSetLayout(device, m_sceneObjectLayout, nullptr);
    m_sceneObjectLayout = VK_NULL_HANDLE;
  }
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
  vertexLayout.bindings = {{0, sizeof(Vertex), VK_VERTEX_INPUT_RATE_VERTEX}};
  vertexLayout.attributes = {
      {0, 0, VK_FORMAT_R16G16B16_SFLOAT, offsetof(Vertex, pos)},
      {1, 0, VK_FORMAT_R16G16_SFLOAT, offsetof(Vertex, oct)},
      {2, 0, VK_FORMAT_R16G16_SFLOAT, offsetof(Vertex, uv)},
  };
  std::vector<VkDescriptorSetLayout> sceneSetLayouts = {m_sceneSetLayout, m_sceneUboLayout,
                                                        m_sceneObjectLayout, m_lightsLayout};
  m_scenePipeline = Pipeline::create(m_ctx, vs, fs, vertexLayout, sceneSetLayouts, nullptr, 0,
                                     std::vector<VkFormat>{m_colorFormat, m_velocityFormat},
                                     m_depthFormat, m_samples);

  // Sky background: fullscreen triangle sampling the environment cubemap,
  // drawn first in the scene pass with depth test/write disabled.
  auto skyVs = compileGlsl(loadShaderFile("sky.vert.glsl"), VK_SHADER_STAGE_VERTEX_BIT,
                           "sky.vert.glsl");
  auto skyFs = compileGlsl(loadShaderFile("sky.frag.glsl"), VK_SHADER_STAGE_FRAGMENT_BIT,
                           "sky.frag.glsl");
  if (skyVs.empty() || skyFs.empty()) {
    spdlog::critical("Failed to compile sky shaders");
    std::abort();
  }
  VertexLayout emptyLayout;
  VkPushConstantRange skyPushConstant{VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(SkyPC)};
  m_skyPipeline = Pipeline::create(m_ctx, skyVs, skyFs, emptyLayout, {m_sceneSetLayout},
                                   &skyPushConstant, 1,
                                   std::vector<VkFormat>{m_colorFormat, m_velocityFormat},
                                   m_depthFormat, m_samples, 0.0f, 0.0f, /*depthTest=*/false);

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
  VertexLayout shadowVertexLayout;
  shadowVertexLayout.bindings = {{0, sizeof(Vertex), VK_VERTEX_INPUT_RATE_VERTEX}};
  shadowVertexLayout.attributes = {{0, 0, VK_FORMAT_R16G16B16_SFLOAT, offsetof(Vertex, pos)}};
  m_shadowPipeline = Pipeline::create(m_ctx, shadowVs, shadowFs, shadowVertexLayout,
                                      {m_sceneObjectLayout}, &shadowPushConstant, 1, {},
                                      m_depthFormat, VK_SAMPLE_COUNT_1_BIT, 1.0f, 1.0f);

  // Compute frustum-culling pass.
  auto cullCs = compileGlsl(loadShaderFile("cull.comp.glsl"), VK_SHADER_STAGE_COMPUTE_BIT,
                            "cull.comp.glsl");
  if (cullCs.empty()) {
    spdlog::critical("Failed to compile cull shader");
    std::abort();
  }
  m_cullPipeline =
      Pipeline::createCompute(m_ctx, cullCs, {m_sceneUboLayout, m_sceneObjectLayout});

  std::string postVsSrc = loadShaderFile("post.vert.glsl");
  std::string postFsSrc = loadShaderFile("post.frag.glsl");
  auto postVs = compileGlsl(postVsSrc, VK_SHADER_STAGE_VERTEX_BIT, "post.vert.glsl");
  auto postFs = compileGlsl(postFsSrc, VK_SHADER_STAGE_FRAGMENT_BIT, "post.frag.glsl");
  if (postVs.empty() || postFs.empty()) {
    spdlog::critical("Failed to compile post shaders");
    std::abort();
  }
  VkPushConstantRange postPushConstant{VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(glm::vec4)};
  m_postPipeline = Pipeline::create(m_ctx, postVs, postFs, emptyLayout, {m_postSetLayout},
                                    &postPushConstant, 1, std::vector<VkFormat>{m_swap.format()},
                                    VK_FORMAT_UNDEFINED, VK_SAMPLE_COUNT_1_BIT);

  // TAA pass: reproject + clamp history, then blend with the current frame.
  auto taaVs = compileGlsl(loadShaderFile("taa.vert.glsl"), VK_SHADER_STAGE_VERTEX_BIT,
                           "taa.vert.glsl");
  auto taaFs = compileGlsl(loadShaderFile("taa.frag.glsl"), VK_SHADER_STAGE_FRAGMENT_BIT,
                           "taa.frag.glsl");
  if (taaVs.empty() || taaFs.empty()) {
    spdlog::critical("Failed to compile taa shaders");
    std::abort();
  }
  m_taaPipeline = Pipeline::create(m_ctx, taaVs, taaFs, emptyLayout, {m_taaSetLayout}, nullptr, 0,
                                   std::vector<VkFormat>{m_colorFormat, m_colorFormat},
                                   VK_FORMAT_UNDEFINED, VK_SAMPLE_COUNT_1_BIT);
}

void Renderer::destroyPipelines() {
  VkDevice device = m_ctx.device();
  m_postPipeline.destroy(device);
  m_cullPipeline.destroy(device);
  m_shadowPipeline.destroy(device);
  m_skyPipeline.destroy(device);
  m_scenePipeline.destroy(device);
  m_taaPipeline.destroy(device);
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

void Renderer::buildScene() {
  m_sceneObjects.clear();

  // Cube grid (mesh 0, group 0) - spins as a group around Y.
  constexpr int kGrid = 10;
  const float spacing = 2.6f;
  for (int i = 0; i < kGrid; ++i) {
    for (int j = 0; j < kGrid; ++j) {
      SceneObject o;
      o.pos = glm::vec3((i - (kGrid - 1) * 0.5f) * spacing, 0.0f,
                        (j - (kGrid - 1) * 0.5f) * spacing);
      float h = 0.4f + 0.9f * (0.5f + 0.5f * std::sin(i * 1.3f + j * 0.7f));
      o.scale = glm::vec3(0.7f, h, 0.7f);
      float a = std::atan2(static_cast<float>(i), static_cast<float>(j));
      // Muted warm-tinted instance colors: low saturation, no neon/magenta.
      glm::vec3 c = 0.6f + 0.25f * glm::vec3(std::cos(a), std::cos(a + 2.1f), std::cos(a + 4.2f));
      o.color = glm::vec4(glm::mix(c, glm::vec3(0.62f, 0.57f, 0.50f), 0.4f), 1.0f);
      o.texIndex = (i * 7 + j * 3) % 4;
      o.metallic = static_cast<float>((i + j) % 3) * 0.35f;
      o.roughness = 0.2f + 0.7f * (0.5f + 0.5f * std::sin(i * 2.1f + j * 1.7f));
      o.meshId = 0;
      o.group = 0;
      m_sceneObjects.push_back(o);
    }
  }

  // Loaded glTF sphere grid (mesh 1, group 1) - spins as a group around Y.
  constexpr int kSphereGrid = 5;
  const float sphereSpacing = 3.2f;
  const Material& material = m_model.materials().empty() ? Material{} : m_model.materials()[0];
  float sphereTex = (material.baseColorTex >= 0.0f)
                        ? static_cast<float>(m_modelTexBase) + material.baseColorTex
                        : 0.0f;
  for (int i = 0; i < kSphereGrid; ++i) {
    for (int j = 0; j < kSphereGrid; ++j) {
      SceneObject o;
      o.pos = glm::vec3((i - (kSphereGrid - 1) * 0.5f) * sphereSpacing, 1.6f,
                        (j - (kSphereGrid - 1) * 0.5f) * sphereSpacing);
      o.scale = glm::vec3(0.9f);
      o.color = material.color;
      o.texIndex = static_cast<int32_t>(sphereTex);
      o.metallic = material.metallic;
      o.roughness = material.roughness;
      o.meshId = 1;
      o.group = 1;
      m_sceneObjects.push_back(o);
    }
  }

  // Ground plane (group 2, static): receives contact shadows from the objects.
  SceneObject ground;
  ground.color = glm::vec4(1.0f);
  ground.texIndex = 4;
  ground.roughness = 0.85f;
  ground.meshId = m_groundMeshId;
  ground.group = 2;
  m_sceneObjects.push_back(ground);

  // Point lights around the scene (warm/cool contrast), low to the ground with
  // tight falloff. Each gets a small emissive marker sphere so its position is
  // visible.
  m_pointLights.clear();
  auto addLight = [&](glm::vec3 p, float radius, glm::vec3 c, float intensity) {
    m_pointLights.push_back({glm::vec4(p, radius), glm::vec4(c, intensity)});
    SceneObject marker;
    marker.pos = p;
    marker.scale = glm::vec3(0.2f);
    marker.color = glm::vec4(c, 1.0f);
    marker.emissive = 1.0f;
    marker.texIndex = 0;
    marker.roughness = 0.5f;
    marker.meshId = 1; // the glTF sphere mesh
    marker.group = 2;  // static
    m_sceneObjects.push_back(marker);
  };
  addLight({6.0f, 1.2f, 6.0f}, 5.0f, {1.0f, 0.62f, 0.28f}, 2.0f);   // warm orange
  addLight({-6.0f, 1.2f, -6.0f}, 5.0f, {0.35f, 0.55f, 1.0f}, 1.6f); // cool blue
  addLight({0.0f, 2.0f, -8.0f}, 4.0f, {0.25f, 0.85f, 0.7f}, 1.1f);  // teal
  addLight({-7.0f, 1.0f, 5.0f}, 4.0f, {1.0f, 0.9f, 0.7f}, 1.2f);    // warm white
  addLight({7.0f, 1.5f, -4.0f}, 4.0f, {0.9f, 0.45f, 0.35f}, 1.2f);  // warm pink-red

  spdlog::info("Scene built: {} objects, {} point lights", m_sceneObjects.size(),
               m_pointLights.size());
}

void Renderer::fillObjects(float time, ObjectData* out) {
  auto writeObject = [&](uint32_t idx, const glm::mat4& model, const glm::mat4& prevModel,
                         const glm::vec4& color, const glm::vec4& params, uint32_t meshId) {
    float maxScale = std::max({glm::length(glm::vec3(model[0])), glm::length(glm::vec3(model[1])),
                               glm::length(glm::vec3(model[2]))});
    float radius = maxScale * m_meshes[meshId].bounds.w;
    out[idx] = {model, prevModel, color, params, glm::vec4(glm::vec3(model[3]), radius), meshId};
  };

  // Point lights are static; copy them into the host-visible SSBO each frame.
  uint32_t lightCount = static_cast<uint32_t>(m_pointLights.size());
  for (uint32_t i = 0; i < kMaxPointLights; ++i) {
    PointLight& dst = static_cast<PointLight*>(m_lightsMapped)[i];
    if (i < lightCount) {
      dst = m_pointLights[i];
    } else {
      dst.pos = glm::vec4(0.0f, -1000.0f, 0.0f, 1.0f); // far away, zero contribution
      dst.color = glm::vec4(0.0f);
    }
  }

  if (m_prevModels.size() != m_sceneObjects.size()) {
    m_prevModels.assign(m_sceneObjects.size(), glm::mat4(1.0f));
  }

  const glm::mat4 cubeGroupRot =
      glm::rotate(glm::mat4(1.0f), time * 0.4f, glm::vec3(0.0f, 1.0f, 0.0f));
  const glm::mat4 sphereGroupRot =
      glm::rotate(glm::mat4(1.0f), time * 0.2f, glm::vec3(0.0f, 1.0f, 0.0f));

  uint32_t idx = 0;
  for (size_t i = 0; i < m_sceneObjects.size(); ++i) {
    const SceneObject& o = m_sceneObjects[i];
    glm::mat4 model = glm::translate(glm::mat4(1.0f), o.pos) *
                      glm::rotate(glm::mat4(1.0f), o.rot.y, glm::vec3(0.0f, 1.0f, 0.0f)) *
                      glm::scale(glm::mat4(1.0f), o.scale);
    if (o.group == 0) model = cubeGroupRot * model;
    else if (o.group == 1) model = sphereGroupRot * model;
    writeObject(idx++, model, m_prevModels[i], o.color,
                glm::vec4(static_cast<float>(o.texIndex), o.metallic, o.roughness, o.emissive),
                o.meshId);
    m_prevModels[i] = model;
  }
}

void Renderer::buildGeometry() {
  std::vector<Vertex> vertices = m_scene.cpuVertices();
  const uint32_t baseVertex = static_cast<uint32_t>(vertices.size());
  vertices.insert(vertices.end(), m_model.cpuVertices().begin(), m_model.cpuVertices().end());

  std::vector<uint32_t> indices = m_scene.cpuIndices();
  std::vector<uint32_t> modelIndices = m_model.cpuIndices();
  for (uint32_t& index : modelIndices) index += baseVertex;
  indices.insert(indices.end(), modelIndices.begin(), modelIndices.end());

  m_geometryVertexBuffer =
      createDeviceBuffer(m_ctx, vertices.size() * sizeof(Vertex),
                         VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, vertices.data(), m_geometryVertexAlloc);
  m_geometryIndexBuffer =
      createDeviceBuffer(m_ctx, indices.size() * sizeof(uint32_t), VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
                         indices.data(), m_geometryIndexAlloc);
  spdlog::info("Concatenated geometry: {} verts, {} indices", vertices.size(), indices.size());
}

void Renderer::buildMeshData() {
  m_meshes.clear();
  // mesh 0 = cube
  MeshData cube{};
  cube.counts = glm::uvec4(m_scene.cubeIndexCount(), 0, 0, 0);
  cube.bounds = glm::vec4(0.0f, 0.0f, 0.0f, 0.866f);
  m_meshes.push_back(cube);
  // model meshes, offset by the full scene geometry in the concatenated buffers.
  // The model's indices are pre-offset by the scene vertex count in
  // buildGeometry, so the vertex offset here is only the model's local
  // baseVertex (adding the scene count again would double-count).
  const uint32_t firstIndex = m_scene.totalIndexCount();
  for (const MeshData& mesh : m_model.meshes()) {
    MeshData md{};
    md.counts = glm::uvec4(mesh.counts.x, mesh.counts.y + firstIndex, mesh.counts.z, 0);
    md.bounds = mesh.bounds;
    m_meshes.push_back(md);
  }
  // ground plane quad (appended last; its meshId is m_meshes.size() - 1)
  m_groundMeshId = static_cast<uint32_t>(m_meshes.size());
  MeshData plane{};
  // The plane's indices are already absolute in the concatenated buffer, so the
  // vertex offset must be 0 (adding it would double-count).
  plane.counts = glm::uvec4(m_scene.planeIndexCount(), m_scene.planeIndexOffset(), 0, 0);
  plane.bounds = glm::vec4(0.0f, 0.0f, 0.0f, 22.0f); // half-diagonal of the 30x30 plane
  m_meshes.push_back(plane);
  m_meshDataBuffer =
      createDeviceBuffer(m_ctx, m_meshes.size() * sizeof(MeshData),
                         VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, m_meshes.data(), m_meshDataAlloc);
  spdlog::info("{} mesh records in SSBO", m_meshes.size());
}

void Renderer::destroyGeometry() {
  if (m_meshDataBuffer) {
    vkDestroyBuffer(m_ctx.device(), m_meshDataBuffer, nullptr);
    vmaFreeMemory(m_ctx.allocator(), m_meshDataAlloc);
    m_meshDataBuffer = VK_NULL_HANDLE;
  }
  if (m_geometryIndexBuffer) {
    vkDestroyBuffer(m_ctx.device(), m_geometryIndexBuffer, nullptr);
    vmaFreeMemory(m_ctx.allocator(), m_geometryIndexAlloc);
    m_geometryIndexBuffer = VK_NULL_HANDLE;
  }
  if (m_geometryVertexBuffer) {
    vkDestroyBuffer(m_ctx.device(), m_geometryVertexBuffer, nullptr);
    vmaFreeMemory(m_ctx.allocator(), m_geometryVertexAlloc);
    m_geometryVertexBuffer = VK_NULL_HANDLE;
  }
}

void Renderer::updateSceneUniforms(Frame& frame, float aspect, const glm::vec3& eye) {
  const glm::vec3 lightDir = glm::normalize(glm::vec3(0.5f, 1.0f, 0.3f));
  // lightDir is the vector from a shaded point toward the sun, so the shadow
  // camera must look at the scene from that same side.
  glm::vec3 lightPos = lightDir * 25.0f;
  glm::mat4 lightView = glm::lookAt(lightPos, glm::vec3(0.0f), glm::vec3(0.0f, 1.0f, 0.0f));
  glm::mat4 lightProj = glm::orthoRH_ZO(-15.0f, 15.0f, -15.0f, 15.0f, 0.1f, 60.0f);
  lightProj[1][1] *= -1.0f;
  m_lightVP = lightProj * lightView;

  // TAA subpixel jitter: Halton(2,3) over a 1-pixel span (±0.5px), in NDC units.
  glm::vec2 jitterNDC((halton(m_frameCounter + 1, 2) - 0.5f) * 2.0f /
                          static_cast<float>(m_swap.extent().width),
                      (halton(m_frameCounter + 1, 3) - 0.5f) * 2.0f /
                          static_cast<float>(m_swap.extent().height));
  m_camera.setJitter(jitterNDC);

  SceneUBO* ubo = static_cast<SceneUBO*>(frame.uboMapped);
  ubo->viewProj = m_camera.proj(aspect) * m_camera.view();
  ubo->prevViewProj = m_prevViewProj;
  ubo->jitter = glm::vec4(jitterNDC, 0.0f, 0.0f);
  ubo->prevJitter = glm::vec4(m_prevJitter, 0.0f, 0.0f);
  ubo->lightVP = m_lightVP;
  ubo->cameraPos = glm::vec4(eye, 1.0f);
  ubo->lightDir = glm::vec4(lightDir, 0.0f);
  ubo->lightColor = glm::vec4(1.6f, 1.35f, 1.05f, 1.0f);   // HDR intensity (warm sunlight)
  ubo->ambient = glm::vec4(1.0f, 1.0f, 1.0f, 1.0f);     // IBL intensity scale
  ubo->misc = glm::vec4(static_cast<float>(objectCount()),
                        static_cast<float>(m_pointLights.size()), 0.0f, 0.0f);

  m_prevViewProj = ubo->viewProj;
  m_prevJitter = jitterNDC;
}

void Renderer::drawFrame() {
  checkShaderHotReload();
  // Minimized or zero-size surface: there is nothing to render to. Wait for a
  // window event (restore/resize) instead of spinning or rebuilding the
  // swapchain with an invalid 0x0 extent.
  VkExtent2D fbSize = m_app->framebufferSize();
  if (m_app->iconified() || fbSize.width == 0 || fbSize.height == 0 ||
      m_swap.handle() == VK_NULL_HANDLE) {
    glfwWaitEvents();
    return;
  }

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
  fillObjects(m_app->time(), static_cast<ObjectData*>(frame.objectMapped));
  beginImGuiFrame();

  ResourceHandle present =
      buildGraph(cmd, m_swap.images()[m_imageIndex], m_swap.views()[m_imageIndex],
                 m_postSets[m_frameIndex], frame, m_exposure);
  m_graph.setTimestampPool(m_timestampPool, m_frameIndex * kMaxPasses * 2);
  m_graph.execute(cmd, present);
  m_taaHistoryIndex ^= 1; // next frame reads the history this frame wrote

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
  VkResult submitResult = vkQueueSubmit2(m_ctx.graphicsQueue(), 1, &submitInfo, frame.inFlight);
  if (submitResult != VK_SUCCESS) {
    spdlog::error("vkQueueSubmit2 failed: {}", static_cast<int>(submitResult));
  }

  VkSwapchainKHR swapchain = m_swap.handle();
  VkPresentInfoKHR presentInfo{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
  presentInfo.waitSemaphoreCount = 1;
  presentInfo.pWaitSemaphores = &m_presentSemaphores[m_imageIndex];
  presentInfo.swapchainCount = 1;
  presentInfo.pSwapchains = &swapchain;
  presentInfo.pImageIndices = &m_imageIndex;
  result = vkQueuePresentKHR(m_ctx.graphicsQueue(), &presentInfo);
  if (result != VK_SUCCESS && result != VK_ERROR_OUT_OF_DATE_KHR && result != VK_SUBOPTIMAL_KHR) {
    spdlog::error("vkQueuePresentKHR failed: {}", static_cast<int>(result));
  }

  if (result == VK_ERROR_OUT_OF_DATE_KHR || result == VK_SUBOPTIMAL_KHR || m_app->wasResized()) {
    m_app->clearResized();
    recreateSwapchain();
  }
  m_app->clearScroll();

  m_frameIndex = (m_frameIndex + 1) % kMaxFramesInFlight;
  ++m_frameCounter;
}

ResourceHandle Renderer::buildGraph(VkCommandBuffer, VkImage swapImage, VkImageView swapView,
                                    VkDescriptorSet postSet, Frame& frame, float exposure) {
  m_graph.clear();
  m_graph.setFrameIndex(static_cast<uint32_t>(m_frameCounter));
  m_colorHandle = kInvalidHandle;
  m_resolveHandle = kInvalidHandle;
  m_velocityColorHandle = kInvalidHandle;
  m_velocityHandle = kInvalidHandle;
  m_depthHandle = kInvalidHandle;
  m_shadowHandle = kInvalidHandle;
  m_presentHandle = kInvalidHandle;
  m_taaOutputHandle = kInvalidHandle;
  m_taaHistoryRead = kInvalidHandle;
  m_taaHistoryWrite = kInvalidHandle;

  // Compute pass: frustum-cull objects and write indirect draw commands.
  m_graph.addPass(
      "cull",
      [](ResourceBuilder&) {},
      [this, &frame](RecordContext& ctx) {
        // Reset the draw count before the culling pass accumulates into it.
        vkCmdFillBuffer(ctx.cmd(), frame.drawCountBuffer, 0, sizeof(uint32_t), 0);
        VkBufferMemoryBarrier2 resetBarrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2};
        resetBarrier.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        resetBarrier.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        resetBarrier.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        resetBarrier.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        resetBarrier.buffer = frame.drawCountBuffer;
        resetBarrier.offset = 0;
        resetBarrier.size = VK_WHOLE_SIZE;
        VkDependencyInfo resetDep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        resetDep.bufferMemoryBarrierCount = 1;
        resetDep.pBufferMemoryBarriers = &resetBarrier;
        vkCmdPipelineBarrier2(ctx.cmd(), &resetDep);

        vkCmdBindPipeline(ctx.cmd(), VK_PIPELINE_BIND_POINT_COMPUTE, m_cullPipeline.pipeline());
        VkDescriptorSet sets[2] = {frame.uboSet, frame.objectSet};
        vkCmdBindDescriptorSets(ctx.cmd(), VK_PIPELINE_BIND_POINT_COMPUTE, m_cullPipeline.layout(),
                                0, 2, sets, 0, nullptr);
        vkCmdDispatch(ctx.cmd(), (objectCount() + kCullWorkgroup - 1) / kCullWorkgroup, 1, 1);
      });

  // Shadow pass: render the culled scene's depth from the light's POV.
  m_graph.addPass(
      "shadow",
      [this](ResourceBuilder& b) {
        ImageDesc shadowDesc{m_depthFormat, {kShadowMapSize, kShadowMapSize},
                             VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                                 VK_IMAGE_USAGE_SAMPLED_BIT};
        m_shadowHandle = b.addExternalImage("shadowMap", m_shadowImage, m_shadowView, shadowDesc,
                                            VK_IMAGE_LAYOUT_UNDEFINED, ResourceUsage::DepthWrite);
      },
      [this, &frame](RecordContext& ctx) {
        // Make the culling pass's buffer writes visible to the indirect draw.
        VkBufferMemoryBarrier2 barriers[2]{};
        for (VkBufferMemoryBarrier2& b : barriers) {
          b.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2;
          b.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
          b.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
          b.dstStageMask =
              VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT;
          b.dstAccessMask = VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT |
                            VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
          b.offset = 0;
          b.size = VK_WHOLE_SIZE;
        }
        barriers[0].buffer = frame.indirectBuffer;
        barriers[1].buffer = frame.drawCountBuffer;
        VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dep.bufferMemoryBarrierCount = 2;
        dep.pBufferMemoryBarriers = barriers;
        vkCmdPipelineBarrier2(ctx.cmd(), &dep);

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
        VkDescriptorSet shadowSet = frame.objectSet;
        vkCmdBindDescriptorSets(ctx.cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS,
                                m_shadowPipeline.layout(), 0, 1, &shadowSet, 0, nullptr);
        VkDeviceSize zero = 0;
        vkCmdBindVertexBuffers(ctx.cmd(), 0, 1, &m_geometryVertexBuffer, &zero);
        vkCmdBindIndexBuffer(ctx.cmd(), m_geometryIndexBuffer, 0, VK_INDEX_TYPE_UINT32);
        vkCmdDrawIndexedIndirectCount(ctx.cmd(), frame.indirectBuffer, 0, frame.drawCountBuffer, 0,
                                      objectCount(), sizeof(VkDrawIndexedIndirectCommand));
        vkCmdEndRendering(ctx.cmd());
      });

  // Scene pass: PBR + shadow sampling + bindless textures + motion vectors,
  // MSAA resolved into a color target and a velocity target.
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
        m_velocityColorHandle =
            b.addImage("velocityColor",
                       {m_velocityFormat, m_swap.extent(), VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
                        m_samples},
                       ResourceUsage::ColorWrite);
        m_velocityHandle =
            b.addImage("velocityResolve",
                       {m_velocityFormat, m_swap.extent(),
                        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                        VK_SAMPLE_COUNT_1_BIT},
                       ResourceUsage::ColorWrite);
        m_depthHandle = b.addImage("sceneDepth",
                                   {m_depthFormat, m_swap.extent(),
                                    VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, m_samples},
                                   ResourceUsage::DepthWrite);
        b.readImage(m_shadowHandle, ResourceUsage::DepthRead);
      },
      [this, &frame](RecordContext& ctx) {
        VkClearValue clearColor;
        clearColor.color = {{0.02f, 0.02f, 0.05f, 1.0f}};
        VkClearValue clearVelocity;
        clearVelocity.color = {{0.0f, 0.0f, 0.0f, 0.0f}};
        VkClearValue clearDepth;
        clearDepth.depthStencil = {1.0f, 0u};
        VkRenderingAttachmentInfo colorAtt =
            renderingAttachment(ctx.imageView(m_colorHandle), ctx.layout(m_colorHandle),
                                VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_DONT_CARE,
                                clearColor);
        colorAtt.resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
        colorAtt.resolveImageView = ctx.imageView(m_resolveHandle);
        colorAtt.resolveImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        VkRenderingAttachmentInfo velocityAtt =
            renderingAttachment(ctx.imageView(m_velocityColorHandle),
                                ctx.layout(m_velocityColorHandle), VK_ATTACHMENT_LOAD_OP_CLEAR,
                                VK_ATTACHMENT_STORE_OP_DONT_CARE, clearVelocity);
        velocityAtt.resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
        velocityAtt.resolveImageView = ctx.imageView(m_velocityHandle);
        velocityAtt.resolveImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        VkRenderingAttachmentInfo depthAtt =
            renderingAttachment(ctx.imageView(m_depthHandle), ctx.layout(m_depthHandle),
                                VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_DONT_CARE,
                                clearDepth);
        VkRenderingAttachmentInfo attachments[2] = {colorAtt, velocityAtt};
        VkRenderingInfo renderingInfo =
            renderingCI(ctx.extent(m_colorHandle), attachments, 2, &depthAtt);
        vkCmdBeginRendering(ctx.cmd(), &renderingInfo);
        setViewportAndScissor(ctx.cmd(), ctx.extent(m_colorHandle));

        // Sky background drawn first: fullscreen triangle sampling the
        // environment cubemap, depth test/write disabled so geometry after it
        // occludes correctly.
        VkExtent2D sceneExtent = ctx.extent(m_colorHandle);
        float aspect = static_cast<float>(sceneExtent.width) /
                       static_cast<float>(std::max(1u, sceneExtent.height));
        glm::mat4 invViewProj = glm::inverse(m_camera.proj(aspect) * m_camera.view());
        SkyPC skyPc{invViewProj, glm::vec4(m_camera.eye(), 1.0f),
                    glm::vec4(static_cast<float>(sceneExtent.width),
                              static_cast<float>(sceneExtent.height), 0.0f, 0.0f)};
        vkCmdBindPipeline(ctx.cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS, m_skyPipeline.pipeline());
        vkCmdPushConstants(ctx.cmd(), m_skyPipeline.layout(), VK_SHADER_STAGE_FRAGMENT_BIT, 0,
                           sizeof(skyPc), &skyPc);
        VkDescriptorSet skySet = m_sceneSet;
        vkCmdBindDescriptorSets(ctx.cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS, m_skyPipeline.layout(),
                                0, 1, &skySet, 0, nullptr);
        vkCmdDraw(ctx.cmd(), 3, 1, 0, 0);

        vkCmdBindPipeline(ctx.cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS, m_scenePipeline.pipeline());
        VkDescriptorSet sceneSets[4] = {m_sceneSet, frame.uboSet, frame.objectSet, m_lightsSet};
        vkCmdBindDescriptorSets(ctx.cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS,
                                m_scenePipeline.layout(), 0, 4, sceneSets, 0, nullptr);
        VkDeviceSize zero = 0;
        vkCmdBindVertexBuffers(ctx.cmd(), 0, 1, &m_geometryVertexBuffer, &zero);
        vkCmdBindIndexBuffer(ctx.cmd(), m_geometryIndexBuffer, 0, VK_INDEX_TYPE_UINT32);
        vkCmdDrawIndexedIndirectCount(ctx.cmd(), frame.indirectBuffer, 0, frame.drawCountBuffer, 0,
                                      objectCount(), sizeof(VkDrawIndexedIndirectCommand));
        vkCmdEndRendering(ctx.cmd());
      });

  // TAA pass: reproject the history along the motion vectors, clamp it to the
  // current 3x3 neighborhood, blend, and write both the composited output and
  // the next history buffer (ping-pong).
  m_graph.addPass(
      "taa",
      [this](ResourceBuilder& b) {
        b.readImage(m_resolveHandle, ResourceUsage::ShaderRead);
        b.readImage(m_velocityHandle, ResourceUsage::ShaderRead);
        ImageDesc historyDesc{m_colorFormat, m_swap.extent(),
                              VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT};
        // The read image was written last frame (COLOR_ATTACHMENT), the write
        // image was read last frame (SHADER_READ_ONLY). Frames are serialized
        // by the in-flight fence, so these initial layouts are valid.
        m_taaHistoryRead = b.addExternalImage(
            "taaHistoryRead", m_taaHistory[m_taaHistoryIndex], m_taaHistoryView[m_taaHistoryIndex],
            historyDesc, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, ResourceUsage::ShaderRead);
        m_taaHistoryWrite =
            b.addExternalImage("taaHistoryWrite", m_taaHistory[1 - m_taaHistoryIndex],
                               m_taaHistoryView[1 - m_taaHistoryIndex], historyDesc,
                               VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, ResourceUsage::ColorWrite);
        m_taaOutputHandle =
            b.addImage("taaOutput",
                       {m_colorFormat, m_swap.extent(),
                        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                        VK_SAMPLE_COUNT_1_BIT},
                       ResourceUsage::ColorWrite);
      },
      [this](RecordContext& ctx) {
        VkDescriptorImageInfo currentInfo{m_scene.textureSampler(0),
                                          ctx.imageView(m_resolveHandle), ctx.layout(m_resolveHandle)};
        VkDescriptorImageInfo velocityInfo{m_scene.textureSampler(0),
                                           ctx.imageView(m_velocityHandle), ctx.layout(m_velocityHandle)};
        VkDescriptorImageInfo historyInfo{m_scene.textureSampler(0),
                                          ctx.imageView(m_taaHistoryRead), ctx.layout(m_taaHistoryRead)};
        VkDescriptorImageInfo imageInfos[3] = {currentInfo, velocityInfo, historyInfo};
        VkWriteDescriptorSet writes[3]{};
        for (int i = 0; i < 3; ++i) {
          writes[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
          writes[i].dstSet = m_taaSets[m_frameIndex];
          writes[i].dstBinding = i;
          writes[i].descriptorCount = 1;
          writes[i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
          writes[i].pImageInfo = &imageInfos[i];
        }
        vkUpdateDescriptorSets(m_ctx.device(), 3, writes, 0, nullptr);

        VkClearValue clearColor;
        clearColor.color = {{0.0f, 0.0f, 0.0f, 1.0f}};
        VkRenderingAttachmentInfo colorAtt =
            renderingAttachment(ctx.imageView(m_taaOutputHandle), ctx.layout(m_taaOutputHandle),
                                VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE, clearColor);
        VkRenderingAttachmentInfo historyAtt = renderingAttachment(
            ctx.imageView(m_taaHistoryWrite), ctx.layout(m_taaHistoryWrite),
            VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE, clearColor);
        VkRenderingAttachmentInfo attachments[2] = {colorAtt, historyAtt};
        VkRenderingInfo renderingInfo =
            renderingCI(ctx.extent(m_taaOutputHandle), attachments, 2, nullptr);
        vkCmdBeginRendering(ctx.cmd(), &renderingInfo);
        setViewportAndScissor(ctx.cmd(), ctx.extent(m_taaOutputHandle));
        vkCmdBindPipeline(ctx.cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS, m_taaPipeline.pipeline());
        vkCmdBindDescriptorSets(ctx.cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS,
                                m_taaPipeline.layout(), 0, 1, &m_taaSets[m_frameIndex], 0, nullptr);
        vkCmdDraw(ctx.cmd(), 3, 1, 0, 0);
        vkCmdEndRendering(ctx.cmd());
      });

  m_graph.addPass(
      "post",
      [this, swapImage, swapView](ResourceBuilder& b) {
        b.readImage(m_taaOutputHandle, ResourceUsage::ShaderRead);
        ImageDesc swapDesc{m_swap.format(), m_swap.extent(), VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT};
        m_presentHandle = b.addExternalImage("swapchain", swapImage, swapView, swapDesc,
                                             VK_IMAGE_LAYOUT_UNDEFINED, ResourceUsage::ColorWrite);
      },
      [this, postSet, exposure](RecordContext& ctx) {
        VkDescriptorImageInfo imageInfo{m_scene.textureSampler(0), ctx.imageView(m_taaOutputHandle),
                                        ctx.layout(m_taaOutputHandle)};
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
