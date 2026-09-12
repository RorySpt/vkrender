#include "backend/scene.hpp"

#include "core/log.hpp"
#include "core/vk_context.hpp"
#include "core/vk_helpers.hpp"

#include <array>
#include <cmath>
#include <cstring>

#include <glm/packing.hpp>

namespace vkengine
{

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
                // One for every pattern but the alpha mask. The alpha channel is never
                // sRGB-encoded, so it carries the coverage the alpha test compares against.
                float alpha = 1.0f;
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
                else if (kind == 7)
                { // alpha mask: a hard-edged disc, so the alpha test has something to cut
                    float dx = (static_cast<float>(x) + 0.5f) / static_cast<float>(dim) - 0.5f;
                    float dy = (static_cast<float>(y) + 0.5f) / static_cast<float>(dim) - 0.5f;
                    float r = std::sqrt(dx * dx + dy * dy);
                    c = glm::vec3(0.72f, 0.46f, 0.30f);
                    alpha = r < 0.34f ? 1.0f : 0.0f;
                }
                else
                { // clean neutral albedo for smooth material studies
                    c = glm::vec3(0.94f, 0.92f, 0.88f);
                }
                size_t i = (size_t(y) * dim + x) * 4;
                pixels[i + 0] = static_cast<uint8_t>(glm::clamp(c.r, 0.0f, 1.0f) * 255.0f);
                pixels[i + 1] = static_cast<uint8_t>(glm::clamp(c.g, 0.0f, 1.0f) * 255.0f);
                pixels[i + 2] = static_cast<uint8_t>(glm::clamp(c.b, 0.0f, 1.0f) * 255.0f);
                pixels[i + 3] = static_cast<uint8_t>(glm::clamp(alpha, 0.0f, 1.0f) * 255.0f);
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
    streamed_meshes_.clear();
    destroy_buffers(ctx);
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
            center +=
                glm::vec3(glm::unpackHalf1x16(v.pos[0]), glm::unpackHalf1x16(v.pos[1]), glm::unpackHalf1x16(v.pos[2]));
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
    // One texture per entry of kProceduralTextureSlots, and the loop index *is* the
    // bindless slot. The array exists because the slot order and the pattern ids do
    // not agree: slot 0 holds the neutral albedo while pattern 0 is the checkerboard,
    // and getting that backwards changes the image without changing any count.
    textures_.resize(std::size(kProceduralTextureSlots));
    for (size_t slot = 0; slot < textures_.size(); ++slot)
    {
        // The generator's `kind` is a *pattern id*, so the pattern the table assigns
        // to this slot is the one to ask for. Passing the slot instead is what put the
        // normal map in the ground slot and the neutral albedo in the normal map's:
        // the slot order is a rotation of the pattern ids, so every slot > 0 ended up
        // holding its predecessor's pattern, and the floor's albedo was a brick bump.
        std::vector<uint8_t> pixels = make_texture(dim, static_cast<int>(kProceduralTextureSlots[slot]));
        // Albedo is authored in sRGB; an sRGB format makes the hardware decode it
        // to linear on sample (and makes vkCmdBlitImage average the mip chain in
        // linear space). The normal map holds vectors, not color, so it must stay
        // linear - decoding it would tilt every normal.
        const bool is_color = kProceduralTextureSlots[slot] != ProceduralTexture::NormalMap;
        const VkFormat format = is_color ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM;
        if (!textures_[slot].create_from_pixels(ctx, pixels.data(), {dim, dim}, format, /*generateMips=*/true))
        {
            return false;
        }
    }
    spdlog::info("{} procedural textures created (mip chains + aniso)", textures_.size());
    return true;
}

} // namespace vkengine
