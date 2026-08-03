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
  // Use Vulkan's zero-to-one depth range. The viewport has a downward Y axis,
  // so flip the projection's Y scale to keep an upright camera image.
  glm::mat4 proj = glm::perspectiveRH_ZO(glm::radians(60.0f), aspect, 0.1f, 100.0f);
  proj[1][1] *= -1.0f;
  // TAA: subpixel jitter shifts the clip position (in NDC units).
  proj[2][0] += m_jitter.x;
  proj[2][1] += m_jitter.y;
  return proj;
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

// Float source data for the procedural meshes; encoded into the 16-byte
// compressed Vertex format at build time.
struct FloatVertex {
  glm::vec3 pos;
  glm::vec3 normal;
  glm::vec2 uv;
};

const std::array<FloatVertex, 24> kCubeVertices = {{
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

// Ground plane quad: 30x30 world units at y = -0.02 (just below the cubes so no
// coplanar faces z-fight), UVs tiling every 4 world units.
const std::array<FloatVertex, 4> kPlaneVertices = {{
    {{-15.0f, -0.02f, -15.0f}, {0, 1, 0}, {0.0f, 0.0f}},
    {{ 15.0f, -0.02f, -15.0f}, {0, 1, 0}, {4.0f, 0.0f}},
    {{ 15.0f, -0.02f,  15.0f}, {0, 1, 0}, {4.0f, 4.0f}},
    {{-15.0f, -0.02f,  15.0f}, {0, 1, 0}, {0.0f, 4.0f}},
}};

constexpr std::array<uint16_t, 6> kPlaneIndices = {{0, 1, 2, 0, 2, 3}};

// Deterministic 2D hash for the noise texture.
float hash2D(uint32_t x, uint32_t y) {
  uint32_t n = x * 374761393u + y * 668265263u;
  n = (n ^ (n >> 13)) * 1274126177u;
  return static_cast<float>(n & 0xFFFFFFu) / 16777216.0f;
}

// Builds a single mip level of an 8-bit RGBA texture. Muted, PBR-readable
// palettes with modest pattern frequency so distant objects stay stable.
std::vector<uint8_t> makeTexture(uint32_t dim, int kind) {
  std::vector<uint8_t> pixels(dim * dim * 4);
  for (uint32_t y = 0; y < dim; ++y) {
    for (uint32_t x = 0; x < dim; ++x) {
      glm::vec3 c{0.0f};
      if (kind == 0) { // checkerboard: warm cream / slate
        bool checker = ((x / 32) + (y / 32)) % 2 == 0;
        c = checker ? glm::vec3(0.85f, 0.80f, 0.70f) : glm::vec3(0.38f, 0.41f, 0.45f);
        if (x % 32 == 0 || y % 32 == 0) c = glm::mix(c, glm::vec3(0.12f), 0.5f);
      } else if (kind == 1) { // vertical stripes: sage / light gray
        bool stripe = (x / 24) % 2 == 0;
        c = stripe ? glm::vec3(0.52f, 0.58f, 0.56f) : glm::vec3(0.70f, 0.67f, 0.62f);
        if (x % 24 == 0) c = glm::mix(c, glm::vec3(0.10f), 0.4f);
      } else if (kind == 2) { // concentric rings: terracotta / sand
        float r = std::hypot(static_cast<float>(x) - dim * 0.5f,
                             static_cast<float>(y) - dim * 0.5f);
        bool ring = (static_cast<int>(r / 24.0f)) % 2 == 0;
        c = ring ? glm::vec3(0.60f, 0.38f, 0.28f) : glm::vec3(0.76f, 0.68f, 0.55f);
      } else if (kind == 3) { // value noise: neutral grayscale
        float n = hash2D(x / 8, y / 8) * 0.5f + 0.5f;
        c = glm::vec3(n * 0.78f, n * 0.80f, n * 0.84f);
      } else { // ground: low-contrast warm gray tiles with faint grid lines
        bool tile = ((x / 32) + (y / 32)) % 2 == 0;
        c = tile ? glm::vec3(0.42f, 0.40f, 0.37f) : glm::vec3(0.46f, 0.44f, 0.41f);
        if (x % 32 == 0 || y % 32 == 0) c = glm::mix(c, glm::vec3(0.30f), 0.5f);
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
  for (Texture& texture : m_textures) {
    texture.destroy(ctx);
  }
  m_textures.clear();
  destroyBuffers(ctx);
}

bool Scene::createGeometry(Context& ctx) {
  m_cpuVertices.clear();
  m_cpuVertices.reserve(kCubeVertices.size() + kPlaneVertices.size());
  for (const FloatVertex& v : kCubeVertices) {
    m_cpuVertices.push_back(Vertex::make(v.pos, v.normal, v.uv));
  }
  m_cpuIndices.reserve(kCubeIndices.size() + kPlaneIndices.size());
  for (uint16_t index : kCubeIndices) {
    m_cpuIndices.push_back(index);
  }
  const uint32_t planeVertexBase = static_cast<uint32_t>(m_cpuVertices.size());
  for (const FloatVertex& v : kPlaneVertices) {
    m_cpuVertices.push_back(Vertex::make(v.pos, v.normal, v.uv));
  }
  for (uint16_t index : kPlaneIndices) {
    m_cpuIndices.push_back(planeVertexBase + index);
  }
  m_vertexBuffer = createDeviceBuffer(
      ctx, m_cpuVertices.size() * sizeof(Vertex), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
      m_cpuVertices.data(), m_vertexAlloc);
  m_indexBuffer = createDeviceBuffer(
      ctx, m_cpuIndices.size() * sizeof(uint32_t), VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
      m_cpuIndices.data(), m_indexAlloc);
  m_indexCount = static_cast<uint32_t>(m_cpuIndices.size());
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
  m_textures.resize(5);
  for (size_t i = 0; i < m_textures.size(); ++i) {
    std::vector<uint8_t> pixels = makeTexture(dim, static_cast<int>(i));
    if (!m_textures[i].createFromPixels(ctx, pixels.data(), {dim, dim},
                                        VK_FORMAT_R8G8B8A8_UNORM, /*generateMips=*/true)) {
      return false;
    }
  }
  spdlog::info("{} procedural textures created (mip chains + aniso)", m_textures.size());
  return true;
}

} // namespace vkengine
