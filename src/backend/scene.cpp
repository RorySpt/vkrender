#include "backend/scene.hpp"

#include "core/log.hpp"
#include "core/vk_context.hpp"
#include "core/vk_helpers.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>

namespace vkengine {

// ---------------------------------------------------------------------------
// Camera
// ---------------------------------------------------------------------------

void Camera::orbit(float yawDelta, float pitchDelta) {
  m_yaw += yawDelta;
  m_pitch += pitchDelta;
  m_pitch = std::clamp(m_pitch, -1.5f, 1.5f);
}

void Camera::dolly(float scrollDelta) {
  m_distance *= std::exp(-scrollDelta * 0.2f);
  m_distance = std::clamp(m_distance, 3.0f, 60.0f);
}

glm::vec3 Camera::eye() const {
  glm::vec3 dir{std::cos(m_pitch) * std::sin(m_yaw), std::sin(m_pitch),
                std::cos(m_pitch) * std::cos(m_yaw)};
  return m_target + dir * m_distance;
}

glm::mat4 Camera::view() const {
  return glm::lookAt(eye(), m_target, glm::vec3(0.0f, 1.0f, 0.0f));
}

glm::mat4 Camera::proj(float aspect) const {
  return glm::perspective(glm::radians(60.0f), aspect, 0.1f, 100.0f);
}

// ---------------------------------------------------------------------------
// Buffer / geometry helpers
// ---------------------------------------------------------------------------

namespace {

// Creates a device-local buffer and fills it from a host-visible staging buffer.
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
  stagingInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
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

const std::array<Vertex, 24> kCubeVertices = {{
    // +Z (normal +z)
    {{-0.5f, -0.5f, 0.5f}, {0, 0, 1}, {0.0f, 1.0f}}, {{0.5f, -0.5f, 0.5f}, {0, 0, 1}, {1.0f, 1.0f}},
    {{0.5f, 0.5f, 0.5f}, {0, 0, 1}, {1.0f, 0.0f}},   {{-0.5f, 0.5f, 0.5f}, {0, 0, 1}, {0.0f, 0.0f}},
    // -Z (normal -z)
    {{0.5f, -0.5f, -0.5f}, {0, 0, -1}, {0.0f, 1.0f}}, {{-0.5f, -0.5f, -0.5f}, {0, 0, -1}, {1.0f, 1.0f}},
    {{-0.5f, 0.5f, -0.5f}, {0, 0, -1}, {1.0f, 0.0f}}, {{0.5f, 0.5f, -0.5f}, {0, 0, -1}, {0.0f, 0.0f}},
    // +X (normal +x)
    {{0.5f, -0.5f, 0.5f}, {1, 0, 0}, {0.0f, 1.0f}},   {{0.5f, -0.5f, -0.5f}, {1, 0, 0}, {1.0f, 1.0f}},
    {{0.5f, 0.5f, -0.5f}, {1, 0, 0}, {1.0f, 0.0f}},   {{0.5f, 0.5f, 0.5f}, {1, 0, 0}, {0.0f, 0.0f}},
    // -X (normal -x)
    {{-0.5f, -0.5f, -0.5f}, {-1, 0, 0}, {0.0f, 1.0f}}, {{-0.5f, -0.5f, 0.5f}, {-1, 0, 0}, {1.0f, 1.0f}},
    {{-0.5f, 0.5f, 0.5f}, {-1, 0, 0}, {1.0f, 0.0f}},  {{-0.5f, 0.5f, -0.5f}, {-1, 0, 0}, {0.0f, 0.0f}},
    // +Y (normal +y)
    {{-0.5f, 0.5f, 0.5f}, {0, 1, 0}, {0.0f, 1.0f}},   {{0.5f, 0.5f, 0.5f}, {0, 1, 0}, {1.0f, 1.0f}},
    {{0.5f, 0.5f, -0.5f}, {0, 1, 0}, {1.0f, 0.0f}},   {{-0.5f, 0.5f, -0.5f}, {0, 1, 0}, {0.0f, 0.0f}},
    // -Y (normal -y)
    {{-0.5f, -0.5f, -0.5f}, {0, -1, 0}, {0.0f, 1.0f}}, {{0.5f, -0.5f, -0.5f}, {0, -1, 0}, {1.0f, 1.0f}},
    {{0.5f, -0.5f, 0.5f}, {0, -1, 0}, {1.0f, 0.0f}},  {{-0.5f, -0.5f, 0.5f}, {0, -1, 0}, {0.0f, 0.0f}},
}};

constexpr std::array<uint16_t, 36> kCubeIndices = {{
    0, 2, 1, 0, 3, 2,    // +Z
    4, 6, 5, 4, 7, 6,    // -Z
    8, 10, 9, 8, 11, 10, // +X
    12, 14, 13, 12, 15, 14, // -X
    16, 18, 17, 16, 19, 18, // +Y
    20, 22, 21, 20, 23, 22, // -Y
}};

} // namespace

// ---------------------------------------------------------------------------
// Scene
// ---------------------------------------------------------------------------

bool Scene::init(Context& ctx) {
  return createGeometry(ctx) && createTexture(ctx) && createDescriptors(ctx);
}

void Scene::destroy(Context& ctx) {
  VkDevice device = ctx.device();
  if (m_pool) {
    vkDestroyDescriptorPool(device, m_pool, nullptr); // frees m_set
    m_pool = VK_NULL_HANDLE;
    m_set = VK_NULL_HANDLE;
  }
  if (m_setLayout) {
    vkDestroyDescriptorSetLayout(device, m_setLayout, nullptr);
    m_setLayout = VK_NULL_HANDLE;
  }
  if (m_sampler) {
    vkDestroySampler(device, m_sampler, nullptr);
    m_sampler = VK_NULL_HANDLE;
  }
  if (m_textureView) {
    vkDestroyImageView(device, m_textureView, nullptr);
    m_textureView = VK_NULL_HANDLE;
  }
  if (m_textureImage) {
    vkDestroyImage(device, m_textureImage, nullptr);
    vmaFreeMemory(ctx.allocator(), m_textureAlloc);
    m_textureImage = VK_NULL_HANDLE;
  }
  destroyBuffers(ctx);
}

bool Scene::createGeometry(Context& ctx) {
  m_vertexBuffer = createDeviceBuffer(
      ctx, sizeof(kCubeVertices), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, kCubeVertices.data(),
      m_vertexAlloc);
  m_indexBuffer = createDeviceBuffer(
      ctx, sizeof(kCubeIndices), VK_BUFFER_USAGE_INDEX_BUFFER_BIT, kCubeIndices.data(),
      m_indexAlloc);
  m_indexCount = static_cast<uint32_t>(kCubeIndices.size());
  return true;
}

void Scene::destroyBuffers(Context& ctx) {
  if (m_indexBuffer) {
    vkDestroyBuffer(ctx.device(), m_indexBuffer, nullptr);
    vmaFreeMemory(ctx.allocator(), m_indexAlloc);
    m_indexBuffer = VK_NULL_HANDLE;
  }
  if (m_vertexBuffer) {
    vkDestroyBuffer(ctx.device(), m_vertexBuffer, nullptr);
    vmaFreeMemory(ctx.allocator(), m_vertexAlloc);
    m_vertexBuffer = VK_NULL_HANDLE;
  }
}

bool Scene::createTexture(Context& ctx) {
  constexpr uint32_t dim = 256;
  std::vector<uint8_t> pixels(dim * dim * 4);
  for (uint32_t y = 0; y < dim; ++y) {
    for (uint32_t x = 0; x < dim; ++x) {
      bool checker = ((x / 32) + (y / 32)) % 2 == 0;
      glm::vec3 c = checker ? glm::vec3(0.85f, 0.55f, 0.30f) : glm::vec3(0.20f, 0.30f, 0.70f);
      // thin grid lines to make the rotation obvious
      if (x % 32 == 0 || y % 32 == 0) c = glm::mix(c, glm::vec3(0.05f), 0.6f);
      size_t i = (size_t(y) * dim + x) * 4;
      pixels[i + 0] = static_cast<uint8_t>(c.r * 255.0f);
      pixels[i + 1] = static_cast<uint8_t>(c.g * 255.0f);
      pixels[i + 2] = static_cast<uint8_t>(c.b * 255.0f);
      pixels[i + 3] = 255;
    }
  }

  VkDeviceSize size = pixels.size();
  VkImageCreateInfo imageInfo =
      imageCI(VK_FORMAT_R8G8B8A8_UNORM, {dim, dim},
              VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
  VmaAllocationCreateInfo imageAllocInfo{};
  imageAllocInfo.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
  vmaCreateImage(ctx.allocator(), &imageInfo, &imageAllocInfo, &m_textureImage, &m_textureAlloc,
                 nullptr);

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
  std::memcpy(mapped, pixels.data(), size);
  vmaUnmapMemory(ctx.allocator(), stagingAlloc);

  ctx.immediateSubmit([&](VkCommandBuffer cmd) {
    VkImageMemoryBarrier2 toTransfer{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    toTransfer.srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
    toTransfer.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    toTransfer.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    toTransfer.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    toTransfer.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toTransfer.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toTransfer.image = m_textureImage;
    toTransfer.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VkDependencyInfo dep1{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep1.imageMemoryBarrierCount = 1;
    dep1.pImageMemoryBarriers = &toTransfer;
    vkCmdPipelineBarrier2(cmd, &dep1);

    VkBufferImageCopy region{};
    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.imageExtent = {dim, dim, 1};
    vkCmdCopyBufferToImage(cmd, staging, m_textureImage, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1,
                           &region);

    VkImageMemoryBarrier2 toShaderRead{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    toShaderRead.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    toShaderRead.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    toShaderRead.dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
    toShaderRead.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
    toShaderRead.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    toShaderRead.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    toShaderRead.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toShaderRead.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toShaderRead.image = m_textureImage;
    toShaderRead.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VkDependencyInfo dep2{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep2.imageMemoryBarrierCount = 1;
    dep2.pImageMemoryBarriers = &toShaderRead;
    vkCmdPipelineBarrier2(cmd, &dep2);
  });

  vmaDestroyBuffer(ctx.allocator(), staging, stagingAlloc);

  VkImageViewCreateInfo viewInfo =
      imageViewCI(m_textureImage, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT);
  vkCreateImageView(ctx.device(), &viewInfo, nullptr, &m_textureView);

  VkSamplerCreateInfo samplerInfo = samplerCI(VK_FILTER_LINEAR, VK_SAMPLER_ADDRESS_MODE_REPEAT, 0.25f);
  vkCreateSampler(ctx.device(), &samplerInfo, nullptr, &m_sampler);
  return true;
}

bool Scene::createDescriptors(Context& ctx) {
  VkDescriptorSetLayoutBinding binding =
      descSetLayoutBinding(0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT);
  VkDescriptorSetLayoutCreateInfo layoutCI{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
  layoutCI.bindingCount = 1;
  layoutCI.pBindings = &binding;
  vkCreateDescriptorSetLayout(ctx.device(), &layoutCI, nullptr, &m_setLayout);

  VkDescriptorPoolSize poolSize{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1};
  VkDescriptorPoolCreateInfo poolCI{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
  poolCI.maxSets = 1;
  poolCI.poolSizeCount = 1;
  poolCI.pPoolSizes = &poolSize;
  vkCreateDescriptorPool(ctx.device(), &poolCI, nullptr, &m_pool);

  VkDescriptorSetAllocateInfo allocInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
  allocInfo.descriptorPool = m_pool;
  allocInfo.descriptorSetCount = 1;
  allocInfo.pSetLayouts = &m_setLayout;
  vkAllocateDescriptorSets(ctx.device(), &allocInfo, &m_set);

  VkDescriptorImageInfo imageInfo{m_sampler, m_textureView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
  VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
  write.dstSet = m_set;
  write.dstBinding = 0;
  write.descriptorCount = 1;
  write.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
  write.pImageInfo = &imageInfo;
  vkUpdateDescriptorSets(ctx.device(), 1, &write, 0, nullptr);
  return true;
}

} // namespace vkengine
