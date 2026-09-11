#pragma once

#include "core/vk_types.hpp"
#include "rhi/texture.hpp"
#include "backend/vec_math.hpp"

#include <glm/gtc/packing.hpp>

#include <cstdint>
#include <cmath>
#include <vector>

namespace vkengine
{

class Context;
class Model;

// Stable mesh-record slots shared by Scene and Renderer. Runtime-streamed
// meshes are appended after the model records and never displace the floor.
inline constexpr uint32_t kCubeMeshId = 0;
inline constexpr uint32_t kGroundPlaneMeshId = 1;
inline constexpr uint32_t kModelMeshBaseId = 2;

// A streamed (async-loaded) mesh range in the scene's concatenated geometry.
struct StreamedMesh
{
    uint32_t index_count = 0;
    uint32_t first_index = 0;
    uint32_t base_vertex = 0;
    glm::vec4 bounds{0.0f, 0.0f, 0.0f, 1.0f};
};

// Data-driven scene object: transform + material + mesh reference.
struct SceneObject
{
    glm::vec3 pos{0.0f};
    glm::vec3 rot{0.0f}; // euler angles (radians), applied around Y
    glm::vec3 scale{1.0f};
    glm::vec4 color{1.0f};
    float metallic = 0.0f;
    float roughness = 0.5f;
    float normal_strength = 0.0f; // procedural tangent-space normal influence
    float emissive = 0.0f; // HDR radiance multiplier; >0 renders the material unlit
    int32_t tex_index = 0;
    uint32_t mesh_id = 0;
    uint8_t group = 2; // 0 = local spin, 1 = orbit around scene, 2 = static
    uint8_t pad[3] = {0, 0, 0};
};

// Point light: pos.w = influence radius, color.w = intensity.
struct PointLight
{
    glm::vec4 pos;
    glm::vec4 color;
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

// Simple orbit camera around a target point.
class Camera
{
public:
    void orbit(float yawDelta, float pitchDelta);
    void dolly(float scrollDelta);
    void set_jitter(glm::vec2 jitter) { jitter_ = jitter; }

    glm::mat4 view() const;
    glm::mat4 proj(float aspect) const;
    glm::vec3 eye() const;

    // Single source of truth for the projection parameters. The shadow cascade
    // splits and the tiled-light cluster grid both have to agree with what proj()
    // builds; they used to repeat the same literals in three files, so changing
    // the FOV or the depth range silently desynchronized them.
    float fov_degrees() const { return fov_degrees_; }
    float near_plane() const { return near_plane_; }
    float far_plane() const { return far_plane_; }

private:
    float yaw_ = 0.16f;
    float pitch_ = 0.16f;
    float distance_ = 19.5f;
    glm::vec3 target_{0.0f, 2.35f, 0.0f};
    glm::vec2 jitter_{0.0f, 0.0f}; // TAA subpixel jitter (NDC units)
    float fov_degrees_ = 60.0f;
    float near_plane_ = 0.1f;
    float far_plane_ = 100.0f;
};

// Cube + ground-plane geometry, procedural textures, and the data-driven scene
// (objects + lights). Textures carry full mip chains and an anisotropic sampler,
// exposed as views/samplers for the renderer's bindless descriptor array.
class Scene
{
public:
    bool init(Context& ctx);
    void destroy(Context& ctx);

    // Populates the curated material-and-lighting showcase scene.
    void build_demo_scene(const Model& model);

    // Populates a synthetic scene of `object_count` instances for benchmarking.
    // Geometry is reused (cube / ground plane / a model mesh), so the load lands on
    // instancing, culling, lighting and the transparent sort rather than on vertex
    // data. The mix is fixed and documented in scene.cpp; `light_count` 0 keeps the
    // demo scene's light count. Deterministic for a given object_count.
    void build_stress_scene(const Model& model, uint32_t object_count, uint32_t light_count);

    // Adds a streamed mesh (async-loaded CPU geometry) to the end of the scene's
    // concatenated geometry, returning its index in streamed_meshes(). The
    // renderer maps it into the final mesh SSBO after the model records.
    uint32_t add_mesh(std::vector<Vertex> vertices, std::vector<uint32_t> indices);

    // Appends an object instance (for streamed meshes added at runtime).
    void add_object(const SceneObject& obj) { objects_.push_back(obj); }

    // Streamed meshes (mesh ranges backed by add_mesh).
    const std::vector<StreamedMesh>& streamed_meshes() const { return streamed_meshes_; }

    const std::vector<SceneObject>& objects() const { return objects_; }
    const std::vector<PointLight>& lights() const { return lights_; }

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
    std::vector<SceneObject> objects_;
    std::vector<PointLight> lights_;
    // Streamed meshes appended after the built-in cube/plane; each has its vertex
    // and index range recorded so the renderer can emit matching mesh records.
    std::vector<StreamedMesh> streamed_meshes_;
};

} // namespace vkengine
