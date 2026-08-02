#pragma once

#include "core/vk_types.hpp"
#include "rhi/texture.hpp"

#include <string>
#include <vector>

namespace vkengine {

class Context;

// One drawable primitive: an index range into the model's shared geometry plus
// its local-space bounding sphere (for later GPU culling).
struct MeshData {
  glm::uvec4 counts; // x = indexCount, y = firstIndex, z = baseVertex
  glm::vec4 bounds;  // xyz = center, w = radius (local space)
};

struct Material {
  glm::vec4 color = glm::vec4(1.0f);
  float metallic = 0.0f;
  float roughness = 0.9f;
  float baseColorTex = -1.0f; // index into Model::textures (renderer maps to bindless)
  float pad = 0.0f;
};

// A glTF 2.0 model loaded via cgltf. All primitives are concatenated into one
// vertex and one index buffer; textures are decoded with stb_image.
class Model {
public:
  bool loadFromFile(Context& ctx, const std::string& path);
  void destroy(Context& ctx);

  VkBuffer vertexBuffer() const { return m_vertexBuffer; }
  VkBuffer indexBuffer() const { return m_indexBuffer; }
  const std::vector<MeshData>& meshes() const { return m_meshes; }
  const std::vector<Material>& materials() const { return m_materials; }
  const std::vector<Texture>& textures() const { return m_textures; }

private:
  bool uploadGeometry(Context& ctx, const void* vertices, VkDeviceSize vertexBytes,
                      const void* indices, VkDeviceSize indexBytes);

  VkBuffer m_vertexBuffer = VK_NULL_HANDLE;
  VmaAllocation m_vertexAlloc = VK_NULL_HANDLE;
  VkBuffer m_indexBuffer = VK_NULL_HANDLE;
  VmaAllocation m_indexAlloc = VK_NULL_HANDLE;
  std::vector<MeshData> m_meshes;
  std::vector<Material> m_materials;
  std::vector<Texture> m_textures;
};

} // namespace vkengine
