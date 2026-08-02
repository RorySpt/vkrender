#pragma once

#include "core/vk_types.hpp"

#include <vector>

namespace vkengine {

class Context;

struct Vertex {
  glm::vec3 pos;
  glm::vec3 normal;
  glm::vec2 uv;
};

// Simple orbit camera around a target point.
class Camera {
public:
  void orbit(float yawDelta, float pitchDelta);
  void dolly(float scrollDelta);

  glm::mat4 view() const;
  glm::mat4 proj(float aspect) const;
  glm::vec3 eye() const;

private:
  float m_yaw = 0.0f;
  float m_pitch = 0.35f;
  float m_distance = 18.0f;
  glm::vec3 m_target{0.0f, 0.0f, 0.0f};
};

// Unit cube geometry plus a set of procedural textures. The textures are exposed
// as views/samplers for the renderer's bindless descriptor array; the scene no
// longer owns any descriptor sets.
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

  size_t textureCount() const { return m_textures.size(); }
  VkImageView textureView(size_t i) const { return m_textures[i].view; }
  VkSampler textureSampler(size_t i) const { return m_textures[i].sampler; }

private:
  struct SceneTexture {
    VkImage image = VK_NULL_HANDLE;
    VmaAllocation allocation = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkSampler sampler = VK_NULL_HANDLE;
  };

  bool createGeometry(Context& ctx);
  bool createTextures(Context& ctx);
  bool createTextureImage(Context& ctx, const uint8_t* pixels, VkExtent2D dims,
                          SceneTexture& out);
  void destroyBuffers(Context& ctx);

  VkBuffer m_vertexBuffer = VK_NULL_HANDLE;
  VmaAllocation m_vertexAlloc = VK_NULL_HANDLE;
  VkBuffer m_indexBuffer = VK_NULL_HANDLE;
  VmaAllocation m_indexAlloc = VK_NULL_HANDLE;
  uint32_t m_indexCount = 0;
  std::vector<Vertex> m_cpuVertices;
  std::vector<uint32_t> m_cpuIndices;

  std::vector<SceneTexture> m_textures;
};

} // namespace vkengine
