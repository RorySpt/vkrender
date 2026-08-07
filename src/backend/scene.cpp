#include "backend/scene.hpp"

#include "backend/model.hpp"
#include "core/log.hpp"
#include "core/vk_context.hpp"
#include "core/vk_helpers.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

#include <glm/packing.hpp>

namespace vkengine
{

// ---------------------------------------------------------------------------
// Camera
// ---------------------------------------------------------------------------

void Camera::orbit(float yawDelta, float pitchDelta)
{
    yaw_ += yawDelta;
    pitch_ += pitchDelta;
    pitch_ = std::clamp(pitch_, -1.5f, 1.5f);
}

void Camera::dolly(float scrollDelta)
{
    distance_ *= std::exp(-scrollDelta * 0.2f);
    distance_ = std::clamp(distance_, 3.0f, 60.0f);
}

glm::vec3 Camera::eye() const
{
    glm::vec3 dir{std::cos(pitch_) * std::sin(yaw_), std::sin(pitch_), std::cos(pitch_) * std::cos(yaw_)};
    return target_ + dir * distance_;
}

glm::mat4 Camera::view() const { return glm::lookAt(eye(), target_, glm::vec3(0.0f, 1.0f, 0.0f)); }

glm::mat4 Camera::proj(float aspect) const
{
    // Use Vulkan's zero-to-one depth range. The viewport has a downward Y axis,
    // so flip the projection's Y scale to keep an upright camera image.
    glm::mat4 proj = glm::perspectiveRH_ZO(glm::radians(60.0f), aspect, 0.1f, 100.0f);
    proj[1][1] *= -1.0f;
    // TAA: subpixel jitter shifts the clip position (in NDC units).
    proj[2][0] += jitter_.x;
    proj[2][1] += jitter_.y;
    return proj;
}

// ---------------------------------------------------------------------------
// Geometry
// ---------------------------------------------------------------------------

namespace
{

    VkBuffer create_device_buffer(Context& ctx, VkDeviceSize size, VkBufferUsageFlags usage, const void* data,
                                  VmaAllocation& outAllocation)
    {
        VkBufferCreateInfo buffer_info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        buffer_info.size = size;
        buffer_info.usage = usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        buffer_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

        VmaAllocationCreateInfo device_alloc_info{};
        device_alloc_info.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
        VkBuffer buffer = VK_NULL_HANDLE;
        vmaCreateBuffer(ctx.allocator(), &buffer_info, &device_alloc_info, &buffer, &outAllocation, nullptr);

        VkBufferCreateInfo staging_info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        staging_info.size = size;
        staging_info.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        staging_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VkBuffer staging = VK_NULL_HANDLE;
        VmaAllocation staging_alloc = VK_NULL_HANDLE;
        VmaAllocationCreateInfo staging_alloc_info{};
        staging_alloc_info.usage = VMA_MEMORY_USAGE_AUTO;
        staging_alloc_info.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT;
        vmaCreateBuffer(ctx.allocator(), &staging_info, &staging_alloc_info, &staging, &staging_alloc, nullptr);

        void* mapped = nullptr;
        vmaMapMemory(ctx.allocator(), staging_alloc, &mapped);
        std::memcpy(mapped, data, size);
        vmaUnmapMemory(ctx.allocator(), staging_alloc);

        ctx.immediate_submit(
            [&](VkCommandBuffer cmd)
            {
                VkBufferCopy copy{0, 0, size};
                vkCmdCopyBuffer(cmd, staging, buffer, 1, &copy);
            });

        vmaDestroyBuffer(ctx.allocator(), staging, staging_alloc);
        return buffer;
    }

    // Float source data for the procedural meshes; encoded into the 16-byte
    // compressed Vertex format at build time.
    struct FloatVertex
    {
        glm::vec3 pos;
        glm::vec3 normal;
        glm::vec2 uv;
    };

    const std::array<FloatVertex, 24> kCubeVertices = {{
        // +Z (normal +z)
        {{-0.5f, -0.5f, 0.5f}, {0, 0, 1}, {0.0f, 1.0f}},
        {{0.5f, -0.5f, 0.5f}, {0, 0, 1}, {1.0f, 1.0f}},
        {{0.5f, 0.5f, 0.5f}, {0, 0, 1}, {1.0f, 0.0f}},
        {{-0.5f, 0.5f, 0.5f}, {0, 0, 1}, {0.0f, 0.0f}},
        // -Z (normal -z)
        {{0.5f, -0.5f, -0.5f}, {0, 0, -1}, {0.0f, 1.0f}},
        {{-0.5f, -0.5f, -0.5f}, {0, 0, -1}, {1.0f, 1.0f}},
        {{-0.5f, 0.5f, -0.5f}, {0, 0, -1}, {1.0f, 0.0f}},
        {{0.5f, 0.5f, -0.5f}, {0, 0, -1}, {0.0f, 0.0f}},
        // +X (normal +x)
        {{0.5f, -0.5f, 0.5f}, {1, 0, 0}, {0.0f, 1.0f}},
        {{0.5f, -0.5f, -0.5f}, {1, 0, 0}, {1.0f, 1.0f}},
        {{0.5f, 0.5f, -0.5f}, {1, 0, 0}, {1.0f, 0.0f}},
        {{0.5f, 0.5f, 0.5f}, {1, 0, 0}, {0.0f, 0.0f}},
        // -X (normal -x)
        {{-0.5f, -0.5f, -0.5f}, {-1, 0, 0}, {0.0f, 1.0f}},
        {{-0.5f, -0.5f, 0.5f}, {-1, 0, 0}, {1.0f, 1.0f}},
        {{-0.5f, 0.5f, 0.5f}, {-1, 0, 0}, {1.0f, 0.0f}},
        {{-0.5f, 0.5f, -0.5f}, {-1, 0, 0}, {0.0f, 0.0f}},
        // +Y (normal +y)
        {{-0.5f, 0.5f, 0.5f}, {0, 1, 0}, {0.0f, 1.0f}},
        {{0.5f, 0.5f, 0.5f}, {0, 1, 0}, {1.0f, 1.0f}},
        {{0.5f, 0.5f, -0.5f}, {0, 1, 0}, {1.0f, 0.0f}},
        {{-0.5f, 0.5f, -0.5f}, {0, 1, 0}, {0.0f, 0.0f}},
        // -Y (normal -y)
        {{-0.5f, -0.5f, -0.5f}, {0, -1, 0}, {0.0f, 1.0f}},
        {{0.5f, -0.5f, -0.5f}, {0, -1, 0}, {1.0f, 1.0f}},
        {{0.5f, -0.5f, 0.5f}, {0, -1, 0}, {1.0f, 0.0f}},
        {{-0.5f, -0.5f, 0.5f}, {0, -1, 0}, {0.0f, 0.0f}},
    }};

    constexpr std::array<uint16_t, 36> kCubeIndices = {{
        0,  2,  1,  0,  3,  2, // +Z
        4,  6,  5,  4,  7,  6, // -Z
        8,  10, 9,  8,  11, 10, // +X
        12, 14, 13, 12, 15, 14, // -X
        16, 18, 17, 16, 19, 18, // +Y
        20, 22, 21, 20, 23, 22, // -Y
    }};

    // Ground plane quad: 30x30 world units at y = -0.02 (just below the cubes so no
    // coplanar faces z-fight), UVs tiling every 4 world units.
    const std::array<FloatVertex, 4> kPlaneVertices = {{
        {{-15.0f, -0.02f, -15.0f}, {0, 1, 0}, {0.0f, 0.0f}},
        {{15.0f, -0.02f, -15.0f}, {0, 1, 0}, {4.0f, 0.0f}},
        {{15.0f, -0.02f, 15.0f}, {0, 1, 0}, {4.0f, 4.0f}},
        {{-15.0f, -0.02f, 15.0f}, {0, 1, 0}, {0.0f, 4.0f}},
    }};

    constexpr std::array<uint16_t, 6> kPlaneIndices = {{0, 1, 2, 0, 2, 3}};

    // Deterministic 2D hash for the noise texture.
    float hash2_d(uint32_t x, uint32_t y)
    {
        uint32_t n = x * 374761393u + y * 668265263u;
        n = (n ^ (n >> 13)) * 1274126177u;
        return static_cast<float>(n & 0xFFFFFFu) / 16777216.0f;
    }

    // Builds a single mip level of an 8-bit RGBA texture. Muted, PBR-readable
    // palettes with modest pattern frequency so distant objects stay stable.
    std::vector<uint8_t> make_texture(uint32_t dim, int kind)
    {
        std::vector<uint8_t> pixels(dim * dim * 4);
        for (uint32_t y = 0; y < dim; ++y)
        {
            for (uint32_t x = 0; x < dim; ++x)
            {
                glm::vec3 c{0.0f};
                if (kind == 0)
                { // checkerboard: warm cream / slate
                    bool checker = ((x / 32) + (y / 32)) % 2 == 0;
                    c = checker ? glm::vec3(0.85f, 0.80f, 0.70f) : glm::vec3(0.38f, 0.41f, 0.45f);
                    if (x % 32 == 0 || y % 32 == 0)
                        c = glm::mix(c, glm::vec3(0.12f), 0.5f);
                }
                else if (kind == 1)
                { // vertical stripes: sage / light gray
                    bool stripe = (x / 24) % 2 == 0;
                    c = stripe ? glm::vec3(0.52f, 0.58f, 0.56f) : glm::vec3(0.70f, 0.67f, 0.62f);
                    if (x % 24 == 0)
                        c = glm::mix(c, glm::vec3(0.10f), 0.4f);
                }
                else if (kind == 2)
                { // concentric rings: terracotta / sand
                    float r = std::hypot(static_cast<float>(x) - dim * 0.5f, static_cast<float>(y) - dim * 0.5f);
                    bool ring = (static_cast<int>(r / 24.0f)) % 2 == 0;
                    c = ring ? glm::vec3(0.60f, 0.38f, 0.28f) : glm::vec3(0.76f, 0.68f, 0.55f);
                }
                else if (kind == 3)
                { // value noise: neutral grayscale
                    float n = hash2_d(x / 8, y / 8) * 0.5f + 0.5f;
                    c = glm::vec3(n * 0.78f, n * 0.80f, n * 0.84f);
                }
                else if (kind == 4)
                { // ground: low-contrast warm gray tiles with faint grid lines
                    bool tile = ((x / 32) + (y / 32)) % 2 == 0;
                    c = tile ? glm::vec3(0.42f, 0.40f, 0.37f) : glm::vec3(0.46f, 0.44f, 0.41f);
                    if (x % 32 == 0 || y % 32 == 0)
                        c = glm::mix(c, glm::vec3(0.30f), 0.5f);
                }
                else
                { // kind 5: tangent-space normal map (brick bump). RGB encodes
                    // N*0.5+0.5; seam edges tilt slightly to read as bevels.
                    bool brick_row = (y / 16) % 2 == 0;
                    bool seam = (brick_row ? (x % 64 == 0) : (x % 64 == 32));
                    float depth = seam ? -0.20f : 0.06f;
                    if ((y / 16) % 2 == 1 && y % 16 == 15)
                        depth = -0.20f;
                    glm::vec3 nv(0.0f, 0.0f, 1.0f);
                    if (seam)
                        nv.x = -0.4f; // bevel tilt along the seam
                    c = nv * 0.5f + 0.5f;
                    c.z = glm::clamp(0.5f + 0.5f * depth, 0.0f, 1.0f);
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

bool Scene::init(Context& ctx) { return create_geometry(ctx) && create_textures(ctx); }

void Scene::destroy(Context& ctx)
{
    for (Texture& texture : textures_)
    {
        texture.destroy(ctx);
    }
    textures_.clear();
    objects_.clear();
    lights_.clear();
    destroy_buffers(ctx);
}

void Scene::build_demo_scene(const Model& model, uint32_t groundMeshId)
{
    objects_.clear();
    lights_.clear();

    // Cube grid (mesh 0, group 0) - spins as a group around Y.
    constexpr int k_grid = 10;
    const float spacing = 2.6f;
    for (int i = 0; i < k_grid; ++i)
    {
        for (int j = 0; j < k_grid; ++j)
        {
            SceneObject o;
            o.pos = glm::vec3((i - (k_grid - 1) * 0.5f) * spacing, 0.0f, (j - (k_grid - 1) * 0.5f) * spacing);
            float h = 0.4f + 0.9f * (0.5f + 0.5f * std::sin(i * 1.3f + j * 0.7f));
            o.scale = glm::vec3(0.7f, h, 0.7f);
            float a = std::atan2(static_cast<float>(i), static_cast<float>(j));
            // Muted warm-tinted instance colors: low saturation, no neon/magenta.
            glm::vec3 c = 0.6f + 0.25f * glm::vec3(std::cos(a), std::cos(a + 2.1f), std::cos(a + 4.2f));
            o.color = glm::vec4(glm::mix(c, glm::vec3(0.62f, 0.57f, 0.50f), 0.4f), 1.0f);
            o.tex_index = (i * 7 + j * 3) % 4;
            o.metallic = static_cast<float>((i + j) % 3) * 0.35f;
            o.roughness = 0.2f + 0.7f * (0.5f + 0.5f * std::sin(i * 2.1f + j * 1.7f));
            o.mesh_id = 0;
            o.group = 0;
            objects_.push_back(o);
        }
    }

    // Loaded glTF sphere grid (mesh 1, group 1) - spins as a group around Y.
    constexpr int k_sphere_grid = 5;
    const float sphere_spacing = 3.2f;
    const Material& material = model.materials().empty() ? Material{} : model.materials()[0];
    float sphere_tex =
        (material.base_color_tex >= 0.0f) ? static_cast<float>(texture_count()) + material.base_color_tex : 0.0f;
    for (int i = 0; i < k_sphere_grid; ++i)
    {
        for (int j = 0; j < k_sphere_grid; ++j)
        {
            SceneObject o;
            o.pos = glm::vec3((i - (k_sphere_grid - 1) * 0.5f) * sphere_spacing, 1.6f,
                              (j - (k_sphere_grid - 1) * 0.5f) * sphere_spacing);
            o.scale = glm::vec3(0.9f);
            o.color = material.color;
            o.tex_index = static_cast<int32_t>(sphere_tex);
            o.metallic = material.metallic;
            o.roughness = material.roughness;
            o.mesh_id = 1;
            o.group = 1;
            objects_.push_back(o);
        }
    }

    // Translucent blobs hovering above the scene (color.a < 1). These use the
    // alpha-blended transparent pass, drawn back-to-front sorted.
    constexpr int k_transparent = 6;
    constexpr float trans_radius = 6.5f;
    for (int i = 0; i < k_transparent; ++i)
    {
        float a = 2.0f * 3.14159265f * static_cast<float>(i) / static_cast<float>(k_transparent);
        SceneObject o;
        o.pos = glm::vec3(std::cos(a) * trans_radius, 4.2f, std::sin(a) * trans_radius);
        o.scale = glm::vec3(2.0f);
        glm::vec3 c = 0.5f + 0.5f * glm::vec3(std::cos(a * 1.5f), std::cos(a * 1.5f + 2.1f), std::cos(a * 1.5f + 4.2f));
        o.color = glm::vec4(c, 0.25f); // translucent tinted marker
        o.tex_index = 0;
        o.metallic = 0.0f;
        o.roughness = 0.3f;
        o.mesh_id = 1; // sphere
        o.group = 1;
        o.emissive = 1.0f; // output the flat tint with its alpha (blends over scene)
        objects_.push_back(o);
    }

    // Ground plane (group 2, static): receives contact shadows from the objects.
    SceneObject ground;
    ground.color = glm::vec4(1.0f);
    ground.tex_index = 4;
    ground.roughness = 0.85f;
    ground.mesh_id = groundMeshId;
    ground.group = 2;
    objects_.push_back(ground);

    // Point lights (warm/cool contrast), low to the ground with tight falloff.
    // Each gets a small emissive marker sphere so its position is visible.
    auto add_light = [&](glm::vec3 p, float radius, glm::vec3 c, float intensity)
    {
        lights_.push_back({glm::vec4(p, radius), glm::vec4(c, intensity)});
        SceneObject marker;
        marker.pos = p;
        marker.scale = glm::vec3(0.2f);
        marker.color = glm::vec4(c, 1.0f);
        marker.emissive = 1.0f;
        marker.tex_index = 0;
        marker.roughness = 0.5f;
        marker.mesh_id = 1; // the glTF sphere mesh
        marker.group = 2; // static
        objects_.push_back(marker);
    };
    add_light({6.0f, 1.2f, 6.0f}, 5.0f, {1.0f, 0.62f, 0.28f}, 2.0f); // warm orange
    add_light({-6.0f, 1.2f, -6.0f}, 5.0f, {0.35f, 0.55f, 1.0f}, 1.6f); // cool blue
    add_light({0.0f, 2.0f, -8.0f}, 4.0f, {0.25f, 0.85f, 0.7f}, 1.1f); // teal
    add_light({-7.0f, 1.0f, 5.0f}, 4.0f, {1.0f, 0.9f, 0.7f}, 1.2f); // warm white
    add_light({7.0f, 1.5f, -4.0f}, 4.0f, {0.9f, 0.45f, 0.35f}, 1.2f); // warm pink-red

    // Ring of point lights around the scene to stress-test tiled lighting.
    constexpr int ring_lights = 24;
    constexpr float ring_radius = 12.0f;
    for (int i = 0; i < ring_lights; ++i)
    {
        float a = 2.0f * 3.14159265f * static_cast<float>(i) / static_cast<float>(ring_lights) + 0.05f;
        glm::vec3 p{std::cos(a) * ring_radius, 1.2f + 0.3f * std::sin(a * 3.0f), std::sin(a) * ring_radius};
        // Cycle hues around the ring, kept dim so the accumulated lighting reads
        // as accent color rather than flooding the scene.
        glm::vec3 c{
            0.5f + 0.5f * std::sin(a * 2.0f),
            0.5f + 0.5f * std::sin(a * 2.0f + 2.094f),
            0.5f + 0.5f * std::sin(a * 2.0f + 4.189f)};
        add_light(p, 1.5f, c, 0.10f);
    }

    spdlog::info("Scene built: {} objects, {} point lights", objects_.size(), lights_.size());
}

bool Scene::create_geometry(Context& ctx)
{
    cpu_vertices_.clear();
    cpu_vertices_.reserve(kCubeVertices.size() + kPlaneVertices.size());
    for (const FloatVertex& v : kCubeVertices)
    {
        cpu_vertices_.push_back(Vertex::make(v.pos, v.normal, v.uv));
    }
    cpu_indices_.reserve(kCubeIndices.size() + kPlaneIndices.size());
    for (uint16_t index : kCubeIndices)
    {
        cpu_indices_.push_back(index);
    }
    const uint32_t plane_vertex_base = static_cast<uint32_t>(cpu_vertices_.size());
    for (const FloatVertex& v : kPlaneVertices)
    {
        cpu_vertices_.push_back(Vertex::make(v.pos, v.normal, v.uv));
    }
    for (uint16_t index : kPlaneIndices)
    {
        cpu_indices_.push_back(plane_vertex_base + index);
    }
    vertex_buffer_ = create_device_buffer(ctx, cpu_vertices_.size() * sizeof(Vertex), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                                        cpu_vertices_.data(), vertex_alloc_);
    index_buffer_ = create_device_buffer(ctx, cpu_indices_.size() * sizeof(uint32_t), VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
                                       cpu_indices_.data(), index_alloc_);
    index_count_ = static_cast<uint32_t>(cpu_indices_.size());
    return true;
}

uint32_t Scene::add_mesh(std::vector<Vertex> vertices, std::vector<uint32_t> indices)
{
    const uint32_t base_vertex = static_cast<uint32_t>(cpu_vertices_.size());
    const uint32_t first_index = static_cast<uint32_t>(cpu_indices_.size());
    for (uint32_t& index : indices)
    {
        index += base_vertex;
    }
    cpu_vertices_.insert(cpu_vertices_.end(), vertices.begin(), vertices.end());
    cpu_indices_.insert(cpu_indices_.end(), indices.begin(), indices.end());

    // Local-space bounding sphere from the decoded (half-float) positions.
    glm::vec3 center(0.0f);
    if (!vertices.empty())
    {
        for (const Vertex& v : vertices)
        {
            center += glm::vec3(glm::unpackHalf1x16(v.pos[0]), glm::unpackHalf1x16(v.pos[1]),
                                glm::unpackHalf1x16(v.pos[2]));
        }
        center /= static_cast<float>(vertices.size());
    }
    float radius = 0.0f;
    for (const Vertex& v : vertices)
    {
        glm::vec3 p(glm::unpackHalf1x16(v.pos[0]), glm::unpackHalf1x16(v.pos[1]), glm::unpackHalf1x16(v.pos[2]));
        radius = std::max(radius, glm::length(p - center));
    }

    StreamedMesh sm{};
    sm.index_count = static_cast<uint32_t>(indices.size());
    sm.first_index = first_index;
    sm.base_vertex = base_vertex;
    sm.bounds = glm::vec4(center, radius);
    streamed_meshes_.push_back(sm);
    // Mesh indices: 0 = cube, 1 = model, then streamed meshes follow.
    return 2 + static_cast<uint32_t>(streamed_meshes_.size()) - 1;
}

void Scene::destroy_buffers(Context& ctx)
{
    if (index_buffer_)
    {
        vkDestroyBuffer(ctx.device(), index_buffer_, nullptr);
        vmaFreeMemory(ctx.allocator(), index_alloc_);
        index_buffer_ = VK_NULL_HANDLE;
    }
    if (vertex_buffer_)
    {
        vkDestroyBuffer(ctx.device(), vertex_buffer_, nullptr);
        vmaFreeMemory(ctx.allocator(), vertex_alloc_);
        vertex_buffer_ = VK_NULL_HANDLE;
    }
}

bool Scene::create_textures(Context& ctx)
{
    constexpr uint32_t dim = 256;
    textures_.resize(6); // 0-4 albedo, 5 = normal map
    for (size_t i = 0; i < textures_.size(); ++i)
    {
        std::vector<uint8_t> pixels = make_texture(dim, static_cast<int>(i));
        if (!textures_[i].create_from_pixels(ctx, pixels.data(), {dim, dim}, VK_FORMAT_R8G8B8A8_UNORM,
                                           /*generateMips=*/true))
        {
            return false;
        }
    }
    spdlog::info("{} procedural textures created (mip chains + aniso)", textures_.size());
    return true;
}

} // namespace vkengine
