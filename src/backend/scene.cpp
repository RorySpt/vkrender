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
    glm::mat4 proj = glm::perspectiveRH_ZO(glm::radians(fov_degrees_), aspect, near_plane_, far_plane_);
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
        ctx.configure_upload_destination(buffer_info);

        VmaAllocationCreateInfo device_alloc_info{};
        device_alloc_info.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
        VkBuffer buffer = VK_NULL_HANDLE;
        VK_CHECK(vmaCreateBuffer(ctx.allocator(), &buffer_info, &device_alloc_info, &buffer, &outAllocation, nullptr));

        VkBufferCreateInfo staging_info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        staging_info.size = size;
        staging_info.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        staging_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VkBuffer staging = VK_NULL_HANDLE;
        VmaAllocation staging_alloc = VK_NULL_HANDLE;
        VmaAllocationCreateInfo staging_alloc_info{};
        staging_alloc_info.usage = VMA_MEMORY_USAGE_AUTO;
        staging_alloc_info.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT;
        VK_CHECK(
            vmaCreateBuffer(ctx.allocator(), &staging_info, &staging_alloc_info, &staging, &staging_alloc, nullptr));

        void* mapped = nullptr;
        VK_CHECK(vmaMapMemory(ctx.allocator(), staging_alloc, &mapped));
        std::memcpy(mapped, data, size);
        vmaUnmapMemory(ctx.allocator(), staging_alloc);

        VmaAllocator allocator = ctx.allocator();
        ctx.submit_upload(
            [&](VkCommandBuffer cmd)
            {
                VkBufferCopy copy{0, 0, size};
                vkCmdCopyBuffer(cmd, staging, buffer, 1, &copy);
            },
            [allocator, staging, staging_alloc] { vmaDestroyBuffer(allocator, staging, staging_alloc); });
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
                else if (kind == 5)
                { // tangent-space normal map (brick bump). RGB encodes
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
                else
                { // clean neutral albedo for smooth material studies
                    c = glm::vec3(0.94f, 0.92f, 0.88f);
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

void Scene::build_demo_scene(const Model& model)
{
    objects_.clear();
    lights_.clear();

    const Material& material = model.materials().empty() ? Material{} : model.materials()[0];
    const int32_t sphere_tex = material.base_color_tex >= 0.0f
        ? static_cast<int32_t>(texture_count() + static_cast<size_t>(material.base_color_tex))
        : 0;

    auto add_object = [&](uint32_t mesh_id, const glm::vec3& pos, const glm::vec3& scale, const glm::vec4& color,
                          int32_t texture, float metallic, float roughness) -> SceneObject&
    {
        SceneObject object;
        object.pos = pos;
        object.scale = scale;
        object.color = color;
        object.tex_index = texture;
        object.metallic = metallic;
        object.roughness = roughness;
        object.normal_strength = mesh_id <= kGroundPlaneMeshId ? 1.0f : 0.0f;
        object.mesh_id = mesh_id;
        objects_.push_back(object);
        return objects_.back();
    };

    // A real floor mesh anchors the scene and makes contact shadows / SSAO easy
    // to read. Its mesh slot is stable even after asynchronous geometry arrives.
    add_object(kGroundPlaneMeshId, glm::vec3(0.0f), glm::vec3(1.0f), glm::vec4(0.78f, 0.75f, 0.70f, 1.0f), 4,
               0.0f, 0.92f);

    // Layered central plinth. Broad, low-frequency forms give the hero object a
    // silhouette and provide clean surfaces for AO, contact shadows and bloom.
    add_object(kCubeMeshId, {0.0f, 0.25f, 0.0f}, {7.2f, 0.50f, 5.8f}, {0.30f, 0.32f, 0.35f, 1.0f}, 3, 0.45f,
               0.38f);
    add_object(kCubeMeshId, {0.0f, 0.62f, 0.0f}, {5.1f, 0.24f, 4.0f}, {0.50f, 0.46f, 0.40f, 1.0f}, 2, 0.12f,
               0.48f);
    add_object(kCubeMeshId, {0.0f, 1.25f, 0.0f}, {1.55f, 1.02f, 1.55f}, {0.22f, 0.24f, 0.27f, 1.0f}, 3, 0.82f,
               0.20f);

    // Hero sphere: textured, highly metallic and slowly spinning in place so
    // the environment reflection and temporal stability remain visible.
    SceneObject& hero = add_object(kModelMeshBaseId, {0.0f, 3.45f, 0.0f}, {1.75f, 1.75f, 1.75f},
                                   {1.0f, 0.76f, 0.32f, 1.0f}, 6, 0.72f, 0.22f);
    hero.group = 0;

    // A restrained orbiting crown provides controlled motion for TAA/motion
    // vectors without making the whole environment rotate.
    constexpr float pi = 3.14159265f;
    constexpr int crown_count = 10;
    for (int i = 0; i < crown_count; ++i)
    {
        const float a = 2.0f * pi * static_cast<float>(i) / static_cast<float>(crown_count);
        SceneObject& bead = add_object(kModelMeshBaseId,
                                       {std::cos(a) * 3.15f, 3.45f + std::sin(a * 2.0f) * 0.42f,
                                        std::sin(a) * 3.15f},
                                       glm::vec3(0.22f), {0.92f, 0.61f, 0.24f, 1.0f}, 0, 0.88f, 0.16f);
        bead.group = 1;
    }

    // Six foreground material studies: the left half is dielectric, the right
    // half metallic, while roughness increases toward the outer edges.
    const std::array<glm::vec3, 6> swatch_colors = {
        glm::vec3(0.75f, 0.27f, 0.18f), glm::vec3(0.84f, 0.58f, 0.24f), glm::vec3(0.70f, 0.72f, 0.64f),
        glm::vec3(0.72f, 0.76f, 0.82f), glm::vec3(0.32f, 0.56f, 0.68f), glm::vec3(0.18f, 0.32f, 0.48f)};
    for (int i = 0; i < 6; ++i)
    {
        const float x = (static_cast<float>(i) - 2.5f) * 2.75f;
        add_object(kCubeMeshId, {x, 0.28f, 5.15f}, {1.55f, 0.55f, 1.55f}, {0.24f, 0.25f, 0.27f, 1.0f}, 3,
                   0.15f, 0.52f);
        const float roughness = 0.10f + 0.16f * static_cast<float>(i % 3);
        const int32_t swatch_texture = i == 2 ? sphere_tex : i % 3;
        add_object(kModelMeshBaseId, {x, 1.40f, 5.15f}, glm::vec3(0.82f), glm::vec4(swatch_colors[i], 1.0f),
                   swatch_texture, i >= 3 ? 0.95f : 0.02f, roughness);
    }

    // Architectural backdrop: an asymmetric height rhythm frames the hero,
    // catches the cascaded shadows and separates the warm/cool accent lighting.
    const std::array<float, 7> fin_heights = {3.2f, 4.5f, 5.7f, 6.4f, 5.7f, 4.5f, 3.2f};
    for (int i = 0; i < 7; ++i)
    {
        const float height = fin_heights[i];
        const float x = (static_cast<float>(i) - 3.0f) * 2.75f;
        add_object(kCubeMeshId, {x, height * 0.5f, -7.4f}, {0.34f, height, 1.05f},
                   {0.31f + i * 0.018f, 0.34f + i * 0.012f, 0.38f + i * 0.010f, 1.0f}, 3, 0.22f, 0.56f);
    }
    add_object(kCubeMeshId, {0.0f, 6.55f, -7.4f}, {9.1f, 0.26f, 1.05f}, {0.28f, 0.30f, 0.34f, 1.0f}, 3,
               0.35f, 0.40f);
    add_object(kCubeMeshId, {-9.2f, 2.35f, -1.8f}, {0.85f, 4.7f, 6.2f}, {0.36f, 0.33f, 0.30f, 1.0f}, 2,
               0.08f, 0.68f);
    add_object(kCubeMeshId, {9.2f, 2.35f, -1.8f}, {0.85f, 4.7f, 6.2f}, {0.27f, 0.32f, 0.38f, 1.0f}, 1,
               0.35f, 0.42f);

    // Three translucent accent volumes exercise sorted alpha blending while
    // staying away from the hero silhouette.
    const std::array<glm::vec3, 3> glass_positions = {
        glm::vec3(-5.2f, 3.6f, 0.6f), glm::vec3(5.0f, 4.2f, -0.8f), glm::vec3(-3.8f, 4.9f, -4.5f)};
    const std::array<glm::vec3, 3> glass_colors = {
        glm::vec3(0.22f, 0.70f, 0.92f), glm::vec3(1.0f, 0.42f, 0.20f), glm::vec3(0.38f, 0.92f, 0.68f)};
    for (int i = 0; i < 3; ++i)
    {
        SceneObject& glass = add_object(kModelMeshBaseId, glass_positions[i], glm::vec3(0.72f + i * 0.12f),
                                        glm::vec4(glass_colors[i], 0.22f), 0, 0.0f, 0.24f);
        glass.emissive = 1.0f;
    }

    // Four visible key/fill/rim fixtures plus concealed architectural accents.
    // The latter retain enough overlap to make tiled-light culling meaningful.
    auto add_light = [&](const glm::vec3& position, float radius, const glm::vec3& color, float intensity,
                         bool visible)
    {
        lights_.push_back({glm::vec4(position, radius), glm::vec4(color, intensity)});
        if (visible)
        {
            SceneObject& marker = add_object(kModelMeshBaseId, position, glm::vec3(0.16f), glm::vec4(color, 1.0f), 0,
                                             0.0f, 0.35f);
            // Point-light intensity controls illumination in arbitrary scene
            // units. Convert it to an HDR surface radiance high enough to cross
            // the bloom threshold after exposure, while preserving relative
            // brightness between visible fixtures.
            constexpr float kMarkerRadianceScale = 2.5f;
            marker.emissive = std::max(2.0f, intensity * kMarkerRadianceScale);
        }
    };
    add_light({-4.8f, 5.4f, 4.0f}, 9.0f, {1.0f, 0.58f, 0.24f}, 2.5f, true); // warm key
    add_light({5.6f, 3.5f, 2.4f}, 8.0f, {0.28f, 0.52f, 1.0f}, 2.1f, true); // cool fill
    add_light({0.0f, 5.3f, -5.8f}, 8.0f, {0.20f, 0.88f, 0.72f}, 2.0f, true); // teal rim
    add_light({0.0f, 1.0f, 7.5f}, 6.0f, {1.0f, 0.78f, 0.48f}, 0.9f, true); // foreground kick

    for (int i = 0; i < 5; ++i)
    {
        const float x = (static_cast<float>(i) - 2.0f) * 3.5f;
        const glm::vec3 color = (i % 2 == 0) ? glm::vec3(0.22f, 0.58f, 1.0f) : glm::vec3(1.0f, 0.38f, 0.16f);
        add_light({x, 0.8f, -6.6f}, 3.8f, color, 0.50f, false);
    }

    constexpr int perimeter_lights = 12;
    for (int i = 0; i < perimeter_lights; ++i)
    {
        const float a = 2.0f * pi * static_cast<float>(i) / static_cast<float>(perimeter_lights) + 0.12f;
        const glm::vec3 color = i % 2 == 0 ? glm::vec3(0.92f, 0.42f, 0.18f) : glm::vec3(0.18f, 0.46f, 0.92f);
        add_light({std::cos(a) * 12.0f, 0.34f, std::sin(a) * 12.0f}, 2.8f, color, 0.10f, false);
    }

    spdlog::info("Showcase scene built: {} objects, {} point lights", objects_.size(), lights_.size());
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
    // Indices were made absolute above, so Vulkan's vertexOffset must be zero.
    sm.base_vertex = 0;
    sm.bounds = glm::vec4(center, radius);
    streamed_meshes_.push_back(sm);
    return static_cast<uint32_t>(streamed_meshes_.size()) - 1;
}

void Scene::build_stress_scene(const Model& model, uint32_t object_count, uint32_t light_count)
{
    objects_.clear();
    lights_.clear();

    // Fixed composition so two runs at the same count are comparable, and so each
    // of the four optimization directions this scene exists to justify has
    // something to measure:
    //   60% static  -> culling throughput, draw-call count, LOD
    //   20% orbit   -> motion vectors, TAA, per-frame object upload
    //   15% blend   -> the CPU transparent sort and the alpha pass
    //    5% large   -> geometry rasterization and cascade coverage
    // The large instances are few but each spans several cull views, which is what
    // stresses the multi-view culling the shadow pass now relies on.
    constexpr float kStaticFraction = 0.60f;
    constexpr float kOrbitFraction = 0.20f;
    constexpr float kBlendFraction = 0.15f;

    // Deterministic pseudo-randomness: a hash of the index, not a stateful PRNG, so
    // the layout for a given count is reproducible and unaffected by call order.
    const auto hash01 = [](uint32_t i, uint32_t salt)
    {
        uint32_t x = i * 2654435761u + salt * 40503u;
        x ^= x >> 15;
        x *= 2246822519u;
        x ^= x >> 13;
        return static_cast<float>(x & 0xFFFFFFu) / 16777216.0f;
    };

    const uint32_t static_count = static_cast<uint32_t>(kStaticFraction * object_count);
    const uint32_t orbit_count = static_cast<uint32_t>(kOrbitFraction * object_count);
    const uint32_t blend_count = static_cast<uint32_t>(kBlendFraction * object_count);

    // A square grid sized to hold the static subset; the whole spread is 30 units so
    // it sits inside the ground plane below.
    const uint32_t side = std::max(1u, static_cast<uint32_t>(std::sqrt(static_cast<float>(static_count))));

    // One shared mesh for the instanced majority. Using the model mesh when it has
    // one keeps a non-trivial mesh in play; otherwise the cube.
    const uint32_t instance_mesh = model.meshes().empty() ? kCubeMeshId : kModelMeshBaseId;

    for (uint32_t i = 0; i < object_count; ++i)
    {
        SceneObject o;
        // Deterministic material variety: three colour families, so the fragment
        // work is not uniform across instances.
        const float shade = 0.25f + 0.75f * hash01(i, 1);
        const glm::vec3 base = (i % 3 == 0) ? glm::vec3(0.85f, 0.35f, 0.25f)
            : (i % 3 == 1)                  ? glm::vec3(0.25f, 0.6f, 0.85f)
                                            : glm::vec3(0.8f, 0.75f, 0.3f);
        o.color = glm::vec4(base * shade, 1.0f);
        o.metallic = hash01(i, 2);
        o.roughness = 0.15f + 0.75f * hash01(i, 3);
        o.tex_index = static_cast<int32_t>(i % 7);
        o.mesh_id = instance_mesh;
        o.scale = glm::vec3(0.25f + 0.5f * hash01(i, 4));

        if (i < static_count)
        {
            const uint32_t gx = i % side;
            const uint32_t gz = i / side;
            o.pos = glm::vec3((static_cast<float>(gx) / static_cast<float>(side) - 0.5f) * 30.0f,
                              0.4f + 0.6f * hash01(i, 5),
                              (static_cast<float>(gz) / static_cast<float>(side) - 0.5f) * 30.0f);
            o.group = 2;
        }
        else if (i < static_count + orbit_count)
        {
            // Orbiting instances: these move every frame, so their motion vectors and
            // their per-frame ObjectData upload are real work rather than constants.
            const float angle = (static_cast<float>(i) / static_cast<float>(std::max(1u, orbit_count))) * 6.2831853f;
            const float radius = 5.0f + 8.0f * hash01(i, 6);
            o.pos = glm::vec3(std::cos(angle) * radius, 3.0f + 4.0f * hash01(i, 7), std::sin(angle) * radius);
            o.scale = glm::vec3(0.35f);
            o.group = 1;
        }
        else if (i < static_count + orbit_count + blend_count)
        {
            // Transparent: these take the CPU sort path and the alpha pipeline.
            const float angle = hash01(i, 8) * 6.2831853f;
            const float radius = 2.0f + 11.0f * hash01(i, 9);
            o.pos = glm::vec3(std::cos(angle) * radius, 1.5f + 5.0f * hash01(i, 10), std::sin(angle) * radius);
            o.color.a = 0.35f + 0.4f * hash01(i, 11);
            o.scale = glm::vec3(0.6f);
            o.group = 2;
        }
        else
        {
            // A few large instances: each covers a wide screen area and spans several
            // cull views, which is the geometry-bound end of the spectrum.
            const float angle = hash01(i, 12) * 6.2831853f;
            o.pos = glm::vec3(std::cos(angle) * 6.0f, 2.5f, std::sin(angle) * 6.0f);
            o.scale = glm::vec3(3.0f + 2.0f * hash01(i, 13));
            o.group = 2;
        }
        objects_.push_back(o);
    }

    // Lights: a ring of elevated sources. Count follows --stress-lights (0 keeps the
    // demo scene's 21) so the tiled-light path can be measured as it saturates.
    const uint32_t lights = (light_count == 0) ? 21u : light_count;
    for (uint32_t i = 0; i < lights; ++i)
    {
        const float angle = (static_cast<float>(i) / static_cast<float>(lights)) * 6.2831853f;
        const float radius = 4.0f + 9.0f * hash01(i, 20);
        lights_.push_back({glm::vec4(std::cos(angle) * radius, 2.5f + 3.0f * hash01(i, 21), std::sin(angle) * radius,
                                     3.0f + 2.0f * hash01(i, 22)),
                           glm::vec4(0.5f + 0.5f * hash01(i, 23), 0.5f + 0.5f * hash01(i, 24), 0.5f + 0.5f * hash01(i, 25),
                                     2.0f)});
    }

    // A ground plane so there is something for the shadows to land on; it also gives
    // the cascades a large receiver, which is where shadow artifacts surface.
    SceneObject ground;
    ground.pos = glm::vec3(0.0f);
    ground.scale = glm::vec3(30.0f, 1.0f, 30.0f);
    ground.mesh_id = kGroundPlaneMeshId;
    ground.color = glm::vec4(0.55f, 0.55f, 0.58f, 1.0f);
    ground.roughness = 0.9f;
    ground.metallic = 0.0f;
    ground.group = 2;
    objects_.push_back(ground);

    // Same winding convention as the demo scene. The cube and plane come from the
    // shared mesh records, so no geometry is uploaded here.
    spdlog::info("Stress scene built: {} objects ({} static on a {}x{} grid, {} orbit, {} blend), {} lights", object_count,
                 static_count, side, side, orbit_count, blend_count, lights);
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
    textures_.resize(7); // 0-4 patterned albedo, 5 = normal map, 6 = neutral albedo
    for (size_t i = 0; i < textures_.size(); ++i)
    {
        std::vector<uint8_t> pixels = make_texture(dim, static_cast<int>(i));
        // Albedo is authored in sRGB; an sRGB format makes the hardware decode it
        // to linear on sample (and makes vkCmdBlitImage average the mip chain in
        // linear space). The normal map holds vectors, not color, so it must stay
        // linear - decoding it would tilt every normal.
        const bool is_color = (i != 5);
        const VkFormat format = is_color ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM;
        if (!textures_[i].create_from_pixels(ctx, pixels.data(), {dim, dim}, format, /*generateMips=*/true))
        {
            return false;
        }
    }
    spdlog::info("{} procedural textures created (mip chains + aniso)", textures_.size());
    return true;
}

} // namespace vkengine
