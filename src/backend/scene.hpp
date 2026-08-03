#pragma once

#include "core/vk_types.hpp"
#include "rhi/texture.hpp"

#include <glm/gtc/packing.hpp>

#include <cstdint>
#include <cmath>
#include <vector>

namespace vkengine {

class Context;

// Compressed vertex: 16 bytes per vertex (vs 32 for float pos/normal/uv).
//  - position: 3x half float
//  - normal:   octahedral encoding, 2x half float
//  - uv:       2x half float
struct Vertex {
  std::uint16_t pos[3];
  std::uint16_t oct[2];
  std::uint16_t uv[2];
  std::uint16_t pad; // align to 16 bytes

  static Vertex make(const glm::vec3& p, const glm::vec3& n, const glm::vec2& u) {
    glm::vec2 oct = encodeOctahedral(n);
    Vertex v{};
    v.pos[0] = glm::packHalf1x16(p.x);
    v.pos[1] = glm::packHalf1x16(p.y);
    v.pos[2] = glm::packHalf1x16(p.z);
    v.oct[0] = glm::packHalf1x16(oct.x);
    v.oct[1] = glm::packHalf1x16(oct.y);
    v.uv[0] = glm::packHalf1x16(u.x);
    v.uv[1] = glm::packHalf1x16(u.y);
    return v;
  }

private:
  static glm::vec2 encodeOctahedral(const glm::vec3& n) {
    const float l1 = std::abs(n.x) + std::abs(n.y) + std::abs(n.z);
    glm::vec3 v(n.x / l1, n.y / l1, n.z / l1);
    glm::vec2 o(v.x, v.y);
    if (v.z < 0.0f) {
      o.x = (1.0f - std::abs(v.y)) * (v.x >= 0.0f ? 1.0f : -1.0f);
      o.y = (1.0f - std::abs(v.x)) * (v.y >= 0.0f ? 1.0f : -1.0f);
    }
    return o;
  }
};

// Simple orbit camera around a target point.
class Camera {
public:
  void orbit(float yawDelta, float pitchDelta);
  void dolly(float scrollDelta);
  void setJitter(glm::vec2 jitter) { m_jitter = jitter; }

  glm::mat4 view() const;
  glm::mat4 proj(float aspect) const;
  glm::vec3 eye() const;

private:
  float m_yaw = 0.0f;
  float m_pitch = 0.35f;
  float m_distance = 26.0f;
  glm::vec3 m_target{0.0f, 0.0f, 0.0f};
  glm::vec2 m_jitter{0.0f, 0.0f}; // TAA subpixel jitter (NDC units)
};

// Cube + ground-plane geometry and a set of procedural textures. Textures carry
// full mip chains and an anisotropic sampler, exposed as views/samplers for the
// renderer's bindless descriptor array.
class Scene {
public:
  bool init(Context& ctx);
  void destroy(Context& ctx);

  VkBuffer vertexBuffer() const { return m_vertexBuffer; }
  VkBuffer indexBuffer() const { return m_indexBuffer; }
  uint32_t indexCount() const { return m_indexCount; }

  // CPU-side geometry (used to build the engine's concatenated big buffers).
  const std::vector<Vertex>& cpuVertices() const { return m_cpuVertices; }
  const std::vector<uint32_t>& cpuIndices() const { return m_cpuIndices; }

  // Geometry ranges. The cube is always first in the concatenated scene
  // geometry; the ground plane quad follows it.
  uint32_t cubeVertexCount() const { return kCubeVertexCount; }
  uint32_t cubeIndexCount() const { return kCubeIndexCount; }
  uint32_t planeIndexOffset() const { return kCubeIndexCount; }
  uint32_t planeIndexCount() const { return kPlaneIndexCount; }
  uint32_t totalIndexCount() const { return m_indexCount; }

  size_t textureCount() const { return m_textures.size(); }
  VkImageView textureView(size_t i) const { return m_textures[i].view(); }
  VkSampler textureSampler(size_t i) const { return m_textures[i].sampler(); }

private:
  bool createGeometry(Context& ctx);
  bool createTextures(Context& ctx);
  void destroyBuffers(Context& ctx);

  static constexpr uint32_t kCubeVertexCount = 24;
  static constexpr uint32_t kCubeIndexCount = 36;
  static constexpr uint32_t kPlaneIndexCount = 6;

  VkBuffer m_vertexBuffer = VK_NULL_HANDLE;
  VmaAllocation m_vertexAlloc = VK_NULL_HANDLE;
  VkBuffer m_indexBuffer = VK_NULL_HANDLE;
  VmaAllocation m_indexAlloc = VK_NULL_HANDLE;
  uint32_t m_indexCount = 0;
  std::vector<Vertex> m_cpuVertices;
  std::vector<uint32_t> m_cpuIndices;

  std::vector<Texture> m_textures;
};

} // namespace vkengine
