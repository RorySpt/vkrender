#pragma once

#include "core/vk_types.hpp"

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

// A textured cube plus its descriptor set ({ texture } in set 0), uploaded to
// device-local memory. The texture is a procedurally generated checkerboard so
// the demo needs no on-disk assets.
class Scene {
public:
  bool init(Context& ctx);
  void destroy(Context& ctx);

  VkBuffer vertexBuffer() const { return m_vertexBuffer; }
  VkBuffer indexBuffer() const { return m_indexBuffer; }
  uint32_t indexCount() const { return m_indexCount; }
  VkSampler sampler() const { return m_sampler; }
  VkDescriptorSetLayout setLayout() const { return m_setLayout; }
  VkDescriptorSet set() const { return m_set; }

private:
  bool createGeometry(Context& ctx);
  bool createTexture(Context& ctx);
  bool createDescriptors(Context& ctx);
  void destroyBuffers(Context& ctx);

  VkBuffer m_vertexBuffer = VK_NULL_HANDLE;
  VmaAllocation m_vertexAlloc = VK_NULL_HANDLE;
  VkBuffer m_indexBuffer = VK_NULL_HANDLE;
  VmaAllocation m_indexAlloc = VK_NULL_HANDLE;
  uint32_t m_indexCount = 0;

  VkImage m_textureImage = VK_NULL_HANDLE;
  VmaAllocation m_textureAlloc = VK_NULL_HANDLE;
  VkImageView m_textureView = VK_NULL_HANDLE;
  VkSampler m_sampler = VK_NULL_HANDLE;

  VkDescriptorSetLayout m_setLayout = VK_NULL_HANDLE;
  VkDescriptorPool m_pool = VK_NULL_HANDLE;
  VkDescriptorSet m_set = VK_NULL_HANDLE;
};

} // namespace vkengine
