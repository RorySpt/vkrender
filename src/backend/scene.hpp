#pragma once

#include "core/vk_types.hpp"
#include "rhi/texture.hpp"
#include "backend/vec_math.hpp"
#include "scene/scene_data.hpp"

#include <glm/gtc/packing.hpp>

#include <cstdint>
#include <cmath>
#include <vector>

namespace vkengine
{

class Context;

// Stable mesh-record slots shared by the geometry backend and the renderer.
// Runtime-streamed meshes are appended after the model records and never displace
// the floor.
inline constexpr uint32_t kCubeMeshId = 0;
inline constexpr uint32_t kGroundPlaneMeshId = 1;
inline constexpr uint32_t kModelMeshBaseId = 2;

// The first bindless slot the loaded model's textures occupy. The renderer binds
// [0, ProceduralTexture::Count) from this backend and then the model's textures, so
// a TextureRef of source Model with slot N resolves to N + this.
inline constexpr uint32_t kModelTextureBaseSlot = ProceduralTexture::Count;

// The bindless slot order the backend generates, and the pattern each slot holds.
// The two do not agree -- slot 0 is the neutral albedo while pattern 0 is the
// checkerboard -- so this array is the single place that mapping is written down.
// A scene's TextureRef names a *pattern*, and resolves to the slot it lands in.
inline constexpr ProceduralTexture::Id kProceduralTextureSlots[] = {
    ProceduralTexture::Neutral, // 0: the flat albedo most materials want
    ProceduralTexture::Checker, // 1
    ProceduralTexture::Stripes, // 2
    ProceduralTexture::Rings, // 3
    ProceduralTexture::Noise, // 4
    ProceduralTexture::Ground, // 5
    ProceduralTexture::NormalMap, // 6: the only linear (non-colour) one
    ProceduralTexture::AlphaMask, // 7: opaque disc, transparent elsewhere
};

// Maps a ProceduralTexture id onto the slot it occupies. Returns -1 for an id the
// backend does not generate. This is what turns a scene's texture reference into a
// descriptor slot.
constexpr int32_t procedural_texture_slot(ProceduralTexture::Id id)
{
    for (uint32_t slot = 0; slot < std::size(kProceduralTextureSlots); ++slot)
    {
        if (kProceduralTextureSlots[slot] == id)
        {
            return static_cast<int32_t>(slot);
        }
    }
    return -1;
}

// The fragment shader is handed the normal map's slot at run time (ubo.texture_slots),
// and an index of -1 would read outside the bindless array. The table always has the
// entry, and this fails the build rather than the frame if that ever stops being true.
static_assert(procedural_texture_slot(ProceduralTexture::NormalMap) >= 0,
              "the normal map must occupy a bindless slot: scene.frag.glsl samples it by index");

// A streamed (async-loaded) mesh range in the scene's concatenated geometry.
struct StreamedMesh
{
    uint32_t index_count = 0;
    uint32_t first_index = 0;
    uint32_t base_vertex = 0;
    glm::vec4 bounds{0.0f, 0.0f, 0.0f, 1.0f};
};

// Compressed vertex: 16 bytes per vertex (vs 32 for float pos/normal/uv).
//  - position: 3x half float
//  - normal:   octahedral encoding, 2x half float
//  - uv:       2x half float
struct Vertex
{
    std::uint16_t pos[3];
    std::uint16_t oct[2];
    std::uint16_t uv[2];
    std::uint16_t pad; // align to 16 bytes

    static Vertex make(const glm::vec3& p, const glm::vec3& n, const glm::vec2& u)
    {
        glm::vec2 oct = vkengine::encode_octahedral(n);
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
};

// The geometry backend: the built-in cube and ground plane, the procedural
// textures, and the concatenated vertex/index data that the renderer uploads.
//
// It no longer owns instances or lights. Those are scene *content* and live in
// SceneData / SceneManager; what remains here is the geometry and texture supply
// that the content refers to by kind.
class Scene
{
public:
    bool init(Context& ctx);
    void destroy(Context& ctx);

    // Adds a streamed mesh (async-loaded CPU geometry) to the end of the scene's
    // concatenated geometry, returning its index in streamed_meshes(). The renderer
    // maps it into the final mesh SSBO after the model records.
    uint32_t add_mesh(std::vector<Vertex> vertices, std::vector<uint32_t> indices);

    // Streamed meshes (mesh ranges backed by add_mesh).
    const std::vector<StreamedMesh>& streamed_meshes() const { return streamed_meshes_; }

    VkBuffer vertex_buffer() const { return vertex_buffer_; }
    VkBuffer index_buffer() const { return index_buffer_; }
    uint32_t index_count() const { return index_count_; }

    // CPU-side geometry (used to build the engine's concatenated big buffers).
    const std::vector<Vertex>& cpu_vertices() const { return cpu_vertices_; }
    const std::vector<uint32_t>& cpu_indices() const { return cpu_indices_; }

    // Geometry ranges. The cube is always first in the concatenated scene
    // geometry; the ground plane quad follows it.
    uint32_t cube_vertex_count() const { return kCubeVertexCount; }
    uint32_t cube_index_count() const { return kCubeIndexCount; }
    uint32_t plane_index_offset() const { return kCubeIndexCount; }
    uint32_t plane_index_count() const { return kPlaneIndexCount; }
    uint32_t total_index_count() const { return index_count_; }

    size_t texture_count() const { return textures_.size(); }
    VkImageView texture_view(size_t i) const { return textures_[i].view(); }
    VkSampler texture_sampler(size_t i) const { return textures_[i].sampler(); }
    // Whether the procedural texture with this id exists. The scene description
    // refers to textures by kind, so this is what tells the renderer whether such a
    // binding can be satisfied at all.
    bool has_procedural_texture(uint32_t kind) const { return kind < textures_.size(); }

private:
    bool create_geometry(Context& ctx);
    bool create_textures(Context& ctx);
    void destroy_buffers(Context& ctx);

    static constexpr uint32_t kCubeVertexCount = 24;
    static constexpr uint32_t kCubeIndexCount = 36;
    static constexpr uint32_t kPlaneIndexCount = 6;

    VkBuffer vertex_buffer_ = VK_NULL_HANDLE;
    VmaAllocation vertex_alloc_ = VK_NULL_HANDLE;
    VkBuffer index_buffer_ = VK_NULL_HANDLE;
    VmaAllocation index_alloc_ = VK_NULL_HANDLE;
    uint32_t index_count_ = 0;
    std::vector<Vertex> cpu_vertices_;
    std::vector<uint32_t> cpu_indices_;

    std::vector<Texture> textures_;
    // Streamed meshes appended after the built-in cube/plane; each has its vertex
    // and index range recorded so the renderer can emit matching mesh records.
    std::vector<StreamedMesh> streamed_meshes_;
};

} // namespace vkengine
