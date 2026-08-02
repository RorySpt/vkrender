#include "backend/scene.hpp"

#include "core/log.hpp"
#include "core/vk_context.hpp"
#include "core/vk_helpers.hpp"

#include <algorithm>
#include <cmath>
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
// Geometry
// ---------------------------------------------------------------------------

namespace {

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

// Deterministic 2D hash for the noise texture.
float hash2D(uint32_t x, uint32_t y) {
  uint32_t n = x * 374761393u + y * 668265263u;
  n = (n ^ (n >> 13)) * 1274126177u;
  return static_cast<float>(n & 0xFFFFFFu) / 16777216.0f;
}

// Builds a single mip level of an 8-bit RGBA texture.
std::vector<uint8_t> makeTexture(uint32_t dim, int kind) {
  std::vector<uint8_t> pixels(dim * dim * 4);
  for (uint32_t y = 0; y < dim; ++y) {
    for (uint32_t x = 0; x < dim; ++x) {
      glm::vec3 c{0.0f};
      if (kind == 0) { // checkerboard
        bool checker = ((x / 32) + (y / 32)) % 2 == 0;
        c = checker ? glm::vec3(0.85f, 0.55f, 0.30f) : glm::vec3(0.20f, 0.30f, 0.70f);
        if (x % 32 == 0 || y % 32 == 0) c = glm::mix(c, glm::vec3(0.05f), 0.6f);
      } else if (kind == 1) { // vertical stripes
        bool stripe = (x / 24) % 2 == 0;
        c = stripe ? glm::vec3(0.15f, 0.75f, 0.65f) : glm::vec3(0.55f, 0.20f, 0.70f);
        if (x % 24 == 0) c = glm::mix(c, glm::vec3(0.05f), 0.5f);
      } else if (kind == 2) { // concentric rings
        float r = std::hypot(static_cast<float>(x) - dim * 0.5f,
                             static_cast<float>(y) - dim * 0.5f);
        bool ring = (static_cast<int>(r / 18.0f)) % 2 == 0;
        c = ring ? glm::vec3(0.80f, 0.25f, 0.20f) : glm::vec3(0.90f, 0.75f, 0.20f);
      } else { // value noise
        float n = hash2D(x / 8, y / 8) * 0.5f + 0.5f;
        c = glm::vec3(n * 0.5f, n * 0.7f, n);
      }
      size_t i = (size_t(y) * dim + x) * 4;
      pixels[i + 0] = static_cast<uint8_t>(glm::clamp(c.r, 0.0f, 1.0f) * 255.0f);
      pixels[i + 1] = static_cast<uint8_t>(glm::clamp(c.g, 0.0f, 1.0f) * 255.0f);
      pixels[i + 2] = static_cast<uint8_t>(glm::clamp(c.b, 0.0f, 1.0f) * 255.0f);
      pixels[i + 3] = 255;
    }
  }
  return pixels;
}

} // namespace

// ---------------------------------------------------------------------------
// Scene
// ---------------------------------------------------------------------------

bool Scene::init(Context& ctx) {
  return createGeometry(ctx) && createTextures(ctx);
}

void Scene::destroy(Context& ctx) {
  VkDevice device = ctx.device();
  for (SceneTexture& t : m_textures) {
    vkDestroySampler(device, t.sampler, nullptr);
    vkDestroyImageView(device, t.view, nullptr);
    vkDestroyImage(device, t.image, nullptr);
    vmaFreeMemory(ctx.allocator(), t.allocation);
  }
  m_textures.clear();
  destroyBuffers(ctx);
}

bool Scene::createGeometry(Context& ctx) {
  m_cpuVertices.assign(kCubeVertices.begin(), kCubeVertices.end());
  m_cpuIndices.reserve(kCubeIndices.size());
  for (uint16_t index : kCubeIndices) {
    m_cpuIndices.push_back(index);
  }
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

bool Scene::createTextures(Context& ctx) {
  constexpr uint32_t dim = 256;
  m_textures.resize(4);
  for (size_t i = 0; i < m_textures.size(); ++i) {
    std::vector<uint8_t> pixels = makeTexture(dim, static_cast<int>(i));
    if (!createTextureImage(ctx, pixels.data(), {dim, dim}, m_textures[i])) return false;
  }
  spdlog::info("{} procedural textures created", m_textures.size());
  return true;
}

bool Scene::createTextureImage(Context& ctx, const uint8_t* pixels, VkExtent2D dims,
                               SceneTexture& out) {
  const VkFormat format = VK_FORMAT_R8G8B8A8_UNORM;
  const VkDeviceSize size = static_cast<VkDeviceSize>(dims.width) * dims.height * 4;

  VkImageCreateInfo imageInfo =
      imageCI(format, dims, VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
  VkImage image = VK_NULL_HANDLE;
  VmaAllocation imageAlloc = VK_NULL_HANDLE;
  VmaAllocationCreateInfo imageAllocInfo{};
  imageAllocInfo.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
  vmaCreateImage(ctx.allocator(), &imageInfo, &imageAllocInfo, &image, &imageAlloc, nullptr);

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
  std::memcpy(mapped, pixels, size);
  vmaUnmapMemory(ctx.allocator(), stagingAlloc);

  ctx.immediateSubmit([&](VkCommandBuffer cmd) {
    VkImageMemoryBarrier2 toTransfer{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    toTransfer.srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
    toTransfer.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    toTransfer.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    toTransfer.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    toTransfer.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toTransfer.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toTransfer.image = image;
    toTransfer.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VkDependencyInfo dep1{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep1.imageMemoryBarrierCount = 1;
    dep1.pImageMemoryBarriers = &toTransfer;
    vkCmdPipelineBarrier2(cmd, &dep1);

    VkBufferImageCopy region{};
    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.imageExtent = {dims.width, dims.height, 1};
    vkCmdCopyBufferToImage(cmd, staging, image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

    VkImageMemoryBarrier2 toShaderRead{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    toShaderRead.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    toShaderRead.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    toShaderRead.dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
    toShaderRead.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
    toShaderRead.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    toShaderRead.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    toShaderRead.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toShaderRead.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toShaderRead.image = image;
    toShaderRead.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VkDependencyInfo dep2{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep2.imageMemoryBarrierCount = 1;
    dep2.pImageMemoryBarriers = &toShaderRead;
    vkCmdPipelineBarrier2(cmd, &dep2);
  });

  vmaDestroyBuffer(ctx.allocator(), staging, stagingAlloc);

  // Keep the image alive: the view below references it, and the bindless
  // descriptor set samples it for the lifetime of the scene.
  out.image = image;
  out.allocation = imageAlloc;
  VkImageViewCreateInfo viewInfo = imageViewCI(image, format, VK_IMAGE_ASPECT_COLOR_BIT);
  vkCreateImageView(ctx.device(), &viewInfo, nullptr, &out.view);
  VkSamplerCreateInfo samplerInfo = samplerCI(VK_FILTER_LINEAR, VK_SAMPLER_ADDRESS_MODE_REPEAT, 0.25f);
  vkCreateSampler(ctx.device(), &samplerInfo, nullptr, &out.sampler);
  return true;
}

} // namespace vkengine
