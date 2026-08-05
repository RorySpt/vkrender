#pragma once

#include "core/vk_types.hpp"
#include "rhi/texture.hpp"

#include <glm/gtc/packing.hpp>

#include <cstdint>
#include <cmath>
#include <vector>

namespace vkengine
{

class Context;
class Model;

// Data-driven scene object: transform + material + mesh reference.
struct SceneObject
{
    glm::vec3 pos{0.0f};
    glm::vec3 rot{0.0f}; // euler angles (radians), applied around Y
    glm::vec3 scale{1.0f};
    glm::vec4 color{1.0f};
    float metallic = 0.0f;
    float roughness = 0.5f;
    float emissive = 0.0f; // >0.5: render color unlit (light markers)
    int32_t texIndex = 0;
    uint32_t meshId = 0;
    uint8_t group = 0; // 0 = cube grid, 1 = sphere grid, 2 = static ground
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
    static glm::vec2 encodeOctahedral(const glm::vec3& n)
    {
        const float l1 = std::abs(n.x) + std::abs(n.y) + std::abs(n.z);
        glm::vec3 v(n.x / l1, n.y / l1, n.z / l1);
        glm::vec2 o(v.x, v.y);
        if (v.z < 0.0f)
        {
            o.x = (1.0f - std::abs(v.y)) * (v.x >= 0.0f ? 1.0f : -1.0f);
            o.y = (1.0f - std::abs(v.x)) * (v.y >= 0.0f ? 1.0f : -1.0f);
        }
        return o;
    }
};

// Simple orbit camera around a target point.
class Camera
{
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

// Cube + ground-plane geometry, procedural textures, and the data-driven scene
// (objects + lights). Textures carry full mip chains and an anisotropic sampler,
// exposed as views/samplers for the renderer's bindless descriptor array.
class Scene
{
public:
    bool init(Context& ctx);
    void destroy(Context& ctx);

    // Populates the demo scene (cube/sphere grids, ground, point lights with
    // emissive markers). groundMeshId is the concatenated-mesh index of the
    // scene's plane quad, assigned by the renderer's mesh builder.
    void buildDemoScene(const Model& model, uint32_t groundMeshId);

    const std::vector<SceneObject>& objects() const { return m_objects; }
    const std::vector<PointLight>& lights() const { return m_lights; }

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
    std::vector<SceneObject> m_objects;
    std::vector<PointLight> m_lights;
};

} // namespace vkengine
