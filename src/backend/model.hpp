#pragma once

#include "backend/scene.hpp"
#include "core/vk_types.hpp"
#include "rhi/texture.hpp"

#include <string>
#include <vector>

namespace vkengine
{

class Context;

// One drawable primitive: an index range into the model's shared geometry plus
// its local-space bounding sphere (for later GPU culling).
struct MeshData
{
    glm::uvec4 counts; // xyz = draw range, w = optional LOD mesh id (UINT32_MAX when absent)
    glm::vec4 bounds; // xyz = center, w = radius (local space)
};

struct Material
{
    glm::vec4 color = glm::vec4(1.0f);
    float metallic = 0.0f;
    float roughness = 0.9f;
    float base_color_tex = -1.0f; // index into Model::textures (renderer maps to bindless)
    float pad = 0.0f;
};

// A glTF 2.0 model loaded via cgltf. All primitives are concatenated into one
// vertex and one index buffer; textures are decoded with stb_image.
class Model
{
public:
    bool load_from_file(Context& ctx, const std::string& path);
    void destroy(Context& ctx);

    VkBuffer vertex_buffer() const { return vertex_buffer_; }
    VkBuffer index_buffer() const { return index_buffer_; }
    const std::vector<MeshData>& meshes() const { return meshes_; }
    // For each triangle primitive, its index in meshes().
    //
    // A primitive that carries a reduced-detail copy has that copy appended right after it, so a
    // primitive's record is not at its own ordinal once one does. Mapping by ordinal silently
    // drew the LOD of the previous primitive instead -- correct-looking geometry at the wrong
    // detail, which is exactly the kind of error nothing reports.
    const std::vector<uint32_t>& primitive_records() const { return primitive_records_; }
    const std::vector<Material>& materials() const { return materials_; }
    const std::vector<Texture>& textures() const { return textures_; }

    // CPU-side geometry (used to build the engine's concatenated big buffers).
    const std::vector<Vertex>& cpu_vertices() const { return cpu_vertices_; }
    const std::vector<uint32_t>& cpu_indices() const { return cpu_indices_; }

private:
    bool upload_geometry(Context& ctx, const void* vertices, VkDeviceSize vertexBytes, const void* indices,
                         VkDeviceSize indexBytes);

    VkBuffer vertex_buffer_ = VK_NULL_HANDLE;
    VmaAllocation vertex_alloc_ = VK_NULL_HANDLE;
    VkBuffer index_buffer_ = VK_NULL_HANDLE;
    VmaAllocation index_alloc_ = VK_NULL_HANDLE;
    std::vector<MeshData> meshes_;
    std::vector<uint32_t> primitive_records_;
    std::vector<Material> materials_;
    std::vector<Texture> textures_;
    std::vector<Vertex> cpu_vertices_;
    std::vector<uint32_t> cpu_indices_;
};

} // namespace vkengine
