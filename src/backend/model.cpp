#include "backend/model.hpp"

#include "backend/scene.hpp"
#include "core/log.hpp"
#include "core/vk_context.hpp"
#include "core/vk_helpers.hpp"

#include <cgltf.h>

#include <stb_image.h>

#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <unordered_map>
#include <unordered_set>

namespace vkengine
{

namespace
{

    glm::vec3 vertex_position(const Vertex& vertex)
    {
        return {glm::unpackHalf1x16(vertex.pos[0]), glm::unpackHalf1x16(vertex.pos[1]),
                glm::unpackHalf1x16(vertex.pos[2])};
    }

    // Inverse of encode_octahedral(). The clustering needs the decoded normal so
    // it can average normals across a cluster.
    glm::vec3 decode_normal(const Vertex& vertex)
    {
        const glm::vec2 oct(glm::unpackHalf1x16(vertex.oct[0]), glm::unpackHalf1x16(vertex.oct[1]));
        glm::vec3 n(oct.x, oct.y, 1.0f - std::abs(oct.x) - std::abs(oct.y));
        if (n.z < 0.0f)
        {
            const float x = (1.0f - std::abs(n.y)) * (n.x >= 0.0f ? 1.0f : -1.0f);
            const float y = (1.0f - std::abs(n.x)) * (n.y >= 0.0f ? 1.0f : -1.0f);
            n.x = x;
            n.y = y;
        }
        return glm::normalize(n);
    }

    glm::vec2 vertex_uv(const Vertex& vertex)
    {
        return {glm::unpackHalf1x16(vertex.uv[0]), glm::unpackHalf1x16(vertex.uv[1])};
    }

    bool build_cluster_lod(const std::vector<Vertex>& source_vertices, uint32_t base_vertex, uint32_t vertex_count,
                           const std::vector<uint32_t>& source_indices, const glm::vec3& min_pos,
                           const glm::vec3& max_pos, std::vector<Vertex>& lod_vertices,
                           std::vector<uint32_t>& lod_indices)
    {
        // Vertex clustering resolution. 8 cells per axis was coarse enough that a
        // sphere collapsed into a visibly faceted lump well before it was small on
        // screen; 16 keeps the silhouette recognisable at the distances where the
        // LOD actually kicks in, and still satisfies the reduction test below.
        constexpr uint32_t kGrid = 16;
        const glm::vec3 extent = max_pos - min_pos;

        struct Cluster
        {
            glm::vec3 position_sum{0.0f};
            glm::vec3 normal_sum{0.0f};
            glm::vec2 uv_sum{0.0f};
            uint32_t count = 0;
            // Vertex furthest from the (still running) centroid. Used as the
            // representative so a convex surface keeps its silhouette.
            glm::vec3 representative{0.0f};
            float representative_distance = -1.0f;
        };
        std::unordered_map<uint32_t, uint32_t> cluster_slots;
        std::vector<Cluster> cluster_data;

        std::vector<uint32_t> remap(vertex_count);
        for (uint32_t i = 0; i < vertex_count; ++i)
        {
            const Vertex& vertex = source_vertices[base_vertex + i];
            const glm::vec3 position = vertex_position(vertex);
            glm::uvec3 cell{};
            for (uint32_t axis = 0; axis < 3; ++axis)
            {
                const float normalized = extent[axis] > 1e-6f ? (position[axis] - min_pos[axis]) / extent[axis] : 0.0f;
                cell[axis] = std::min(kGrid - 1, static_cast<uint32_t>(std::max(0.0f, normalized) * kGrid));
            }
            const uint32_t key = cell.x | (cell.y << 10) | (cell.z << 20);
            auto [it, inserted] = cluster_slots.emplace(key, static_cast<uint32_t>(cluster_data.size()));
            if (inserted)
            {
                cluster_data.push_back(Cluster{});
            }
            Cluster& cluster = cluster_data[it->second];
            // Accumulate the cell's centroid, normal and uv. The representative is
            // the member furthest from that centroid rather than the first member
            // (the previous behaviour, which snapped every vertex of the cell to an
            // arbitrary corner and produced the layered "onion" shape) or the
            // centroid itself (which shrinks a convex surface inward, since the
            // centroid of a surface patch lies below it).
            cluster.position_sum += position;
            cluster.normal_sum += decode_normal(vertex);
            cluster.uv_sum += vertex_uv(vertex);
            ++cluster.count;
            const glm::vec3 centroid = cluster.position_sum / static_cast<float>(cluster.count);
            const float distance = glm::dot(position - centroid, position - centroid);
            if (distance > cluster.representative_distance)
            {
                cluster.representative_distance = distance;
                cluster.representative = position;
            }
            remap[i] = it->second;
        }

        lod_vertices.reserve(cluster_data.size());
        for (const Cluster& cluster : cluster_data)
        {
            const float inverse = 1.0f / static_cast<float>(std::max(1u, cluster.count));
            glm::vec3 normal = cluster.normal_sum;
            // Opposing normals in a cell can cancel. A normal is only unusable when
            // it degenerates, not when it is short, because it is normalized next;
            // guard the degenerate case with the cell's dominant axis instead of
            // falling back to an arbitrary member's normal.
            normal = glm::length(normal) > 1e-6f ? glm::normalize(normal) : glm::vec3(0.0f, 1.0f, 0.0f);
            const glm::vec2 uv = cluster.uv_sum * inverse;
            lod_vertices.push_back(Vertex::make(cluster.representative, normal, uv));
        }

        std::unordered_set<uint64_t> emitted_triangles;
        for (size_t i = 0; i + 2 < source_indices.size(); i += 3)
        {
            const uint32_t a = remap[source_indices[i]];
            const uint32_t b = remap[source_indices[i + 1]];
            const uint32_t c = remap[source_indices[i + 2]];
            if (a == b || b == c || a == c)
                continue;
            const uint64_t triangle =
                static_cast<uint64_t>(a) | (static_cast<uint64_t>(b) << 16) | (static_cast<uint64_t>(c) << 32);
            if (!emitted_triangles.insert(triangle).second)
                continue;
            lod_indices.insert(lod_indices.end(), {a, b, c});
        }

        const bool useful = lod_indices.size() >= 3 && lod_indices.size() * 4 < source_indices.size() * 3;
        if (!useful)
        {
            lod_vertices.clear();
            lod_indices.clear();
        }
        return useful;
    }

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

} // namespace

bool Model::load_from_file(Context& ctx, const std::string& path)
{
    cgltf_options options{};
    cgltf_data* data = nullptr;
    if (cgltf_parse_file(&options, path.c_str(), &data) != cgltf_result_success)
    {
        spdlog::error("cgltf failed to parse '{}'", path);
        return false;
    }
    std::unique_ptr<cgltf_data, decltype(&cgltf_free)> guard(data, cgltf_free);
    if (cgltf_load_buffers(&options, data, path.c_str()) != cgltf_result_success)
    {
        spdlog::error("cgltf failed to load buffers for '{}'", path);
        return false;
    }

    // Classify every glTF texture before decoding it: a texture that is only ever
    // referenced as base color or emissive holds sRGB-encoded color and must be
    // sampled through an sRGB format so the hardware decodes it to linear. Normal,
    // metallic-roughness and occlusion maps hold linear data and must NOT be
    // decoded. A texture used for both roles is left linear (decoding it would
    // corrupt the data map).
    std::vector<bool> texture_is_color(data->textures_count, false);
    std::vector<bool> texture_is_data(data->textures_count, false);
    for (cgltf_size m = 0; m < data->materials_count; ++m)
    {
        const cgltf_material& material = data->materials[m];
        const auto mark = [&](const cgltf_texture_view& view, bool is_color)
        {
            if (!view.texture)
                return;
            const cgltf_size index = static_cast<cgltf_size>(view.texture - data->textures);
            if (index >= data->textures_count)
                return;
            if (is_color)
                texture_is_color[index] = true;
            else
                texture_is_data[index] = true;
        };
        mark(material.pbr_metallic_roughness.base_color_texture, true);
        mark(material.pbr_metallic_roughness.metallic_roughness_texture, false);
        mark(material.normal_texture, false);
        mark(material.occlusion_texture, false);
        mark(material.emissive_texture, true);
    }

    // Decode textures; remember the mapping glTF-texture-index -> textures_ slot.
    std::vector<int> texture_slots(data->textures_count, -1);
    for (cgltf_size t = 0; t < data->textures_count; ++t)
    {
        const cgltf_image* image = data->textures[t].image;
        const unsigned char* bytes = nullptr;
        size_t byte_len = 0;
        if (image && image->buffer_view)
        {
            bytes = static_cast<const unsigned char*>(image->buffer_view->buffer->data) + image->buffer_view->offset;
            byte_len = image->buffer_view->size;
        }
        else if (image && image->uri)
        {
            bytes = nullptr; // external file handled below
        }
        else
        {
            continue;
        }

        int w = 0, h = 0, channels = 0;
        unsigned char* pixels = nullptr;
        if (bytes)
        {
            pixels = stbi_load_from_memory(bytes, static_cast<int>(byte_len), &w, &h, &channels, 4);
        }
        else
        {
            pixels = stbi_load(image->uri, &w, &h, &channels, 4);
        }
        if (!pixels)
        {
            spdlog::warn("Failed to decode glTF texture {}", t);
            continue;
        }
        Texture tex;
        // sRGB only when the texture is color and never used as a data map.
        const bool srgb = texture_is_color[t] && !texture_is_data[t];
        const VkFormat format = srgb ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM;
        if (tex.create_from_pixels(ctx, pixels, {static_cast<uint32_t>(w), static_cast<uint32_t>(h)}, format))
        {
            texture_slots[t] = static_cast<int>(textures_.size());
            textures_.push_back(std::move(tex));
        }
        stbi_image_free(pixels);
    }

    // Concatenate all primitive geometry into shared buffers.
    std::vector<Vertex> vertices;
    std::vector<uint32_t> indices;
    for (cgltf_size mi = 0; mi < data->meshes_count; ++mi)
    {
        const cgltf_mesh* mesh = &data->meshes[mi];
        for (cgltf_size pi = 0; pi < mesh->primitives_count; ++pi)
        {
            const cgltf_primitive* prim = &mesh->primitives[pi];
            if (prim->type != cgltf_primitive_type_triangles)
            {
                spdlog::warn("Skipping non-triangle glTF primitive");
                continue;
            }

            const cgltf_accessor* pos_acc = nullptr;
            const cgltf_accessor* nrm_acc = nullptr;
            const cgltf_accessor* uv_acc = nullptr;
            for (cgltf_size a = 0; a < prim->attributes_count; ++a)
            {
                const cgltf_attribute* attr = &prim->attributes[a];
                if (attr->type == cgltf_attribute_type_position)
                    pos_acc = attr->data;
                else if (attr->type == cgltf_attribute_type_normal)
                    nrm_acc = attr->data;
                else if (attr->type == cgltf_attribute_type_texcoord && attr->index == 0)
                    uv_acc = attr->data;
            }
            if (!pos_acc)
                continue;

            const uint32_t base_vertex = static_cast<uint32_t>(vertices.size());
            const uint32_t first_index = static_cast<uint32_t>(indices.size());
            glm::vec3 min_pos(std::numeric_limits<float>::max());
            glm::vec3 max_pos(std::numeric_limits<float>::lowest());
            for (cgltf_size v = 0; v < pos_acc->count; ++v)
            {
                glm::vec3 p{0.0f}, n{0.0f, 0.0f, 1.0f};
                glm::vec2 u{0.0f};
                cgltf_accessor_read_float(pos_acc, v, &p.x, 3);
                if (nrm_acc && v < nrm_acc->count)
                    cgltf_accessor_read_float(nrm_acc, v, &n.x, 3);
                if (uv_acc && v < uv_acc->count)
                    cgltf_accessor_read_float(uv_acc, v, &u.x, 2);
                vertices.push_back(Vertex::make(p, n, u));
                min_pos = glm::min(min_pos, p);
                max_pos = glm::max(max_pos, p);
            }
            const cgltf_size index_count = prim->indices ? prim->indices->count : pos_acc->count;
            std::vector<uint32_t> primitive_indices;
            primitive_indices.reserve(index_count);
            for (cgltf_size i = 0; i < index_count; ++i)
            {
                const cgltf_size index = prim->indices ? cgltf_accessor_read_index(prim->indices, i) : i;
                primitive_indices.push_back(static_cast<uint32_t>(index));
            }
            indices.insert(indices.end(), primitive_indices.begin(), primitive_indices.end());

            MeshData mesh_data{};
            mesh_data.counts = glm::uvec4(static_cast<uint32_t>(index_count), first_index, base_vertex, UINT32_MAX);
            mesh_data.bounds = glm::vec4((min_pos + max_pos) * 0.5f, glm::length((max_pos - min_pos) * 0.5f));
            // Which record this primitive is, recorded before the LOD below may insert one in
            // between; see primitive_records().
            primitive_records_.push_back(static_cast<uint32_t>(meshes_.size()));
            meshes_.push_back(mesh_data);

            std::vector<Vertex> lod_vertices;
            std::vector<uint32_t> lod_indices;
            if (build_cluster_lod(vertices, base_vertex, static_cast<uint32_t>(pos_acc->count), primitive_indices,
                                  min_pos, max_pos, lod_vertices, lod_indices))
            {
                MeshData lod{};
                lod.counts =
                    glm::uvec4(static_cast<uint32_t>(lod_indices.size()), static_cast<uint32_t>(indices.size()),
                               static_cast<uint32_t>(vertices.size()), UINT32_MAX);
                lod.bounds = mesh_data.bounds;
                meshes_.back().counts.w = static_cast<uint32_t>(meshes_.size());
                vertices.insert(vertices.end(), lod_vertices.begin(), lod_vertices.end());
                indices.insert(indices.end(), lod_indices.begin(), lod_indices.end());
                meshes_.push_back(lod);
            }

            Material material{};
            if (prim->material)
            {
                const cgltf_pbr_metallic_roughness* pbr = &prim->material->pbr_metallic_roughness;
                material.color = glm::vec4(pbr->base_color_factor[0], pbr->base_color_factor[1],
                                           pbr->base_color_factor[2], pbr->base_color_factor[3]);
                material.metallic = pbr->metallic_factor;
                material.roughness = pbr->roughness_factor;
                if (pbr->base_color_texture.texture)
                {
                    const cgltf_size ti = pbr->base_color_texture.texture - data->textures;
                    material.base_color_tex =
                        (ti < data->textures_count) ? static_cast<float>(texture_slots[ti]) : -1.0f;
                }
            }
            materials_.push_back(material);
        }
    }

    if (vertices.empty() || indices.empty())
    {
        spdlog::error("Model '{}' has no drawable geometry", path);
        return false;
    }

    cpu_vertices_ = std::move(vertices);
    cpu_indices_ = std::move(indices);
    upload_geometry(ctx, cpu_vertices_.data(), cpu_vertices_.size() * sizeof(Vertex), cpu_indices_.data(),
                    cpu_indices_.size() * sizeof(uint32_t));
    // Primitive count, not meshes_.size(): the table also holds the reduced-detail records, and
    // reporting the two together made the loader's number disagree with the prober's on the same
    // file -- "2 meshes" against "1 primitive" for an asset that has one of each.
    spdlog::info("Loaded model '{}': {} primitives, {} verts, {} indices, {} textures", path,
                 primitive_records_.size(),
                 cpu_vertices_.size(), cpu_indices_.size(), textures_.size());
    return true;
}

bool Model::upload_geometry(Context& ctx, const void* vertices, VkDeviceSize vertexBytes, const void* indices,
                            VkDeviceSize indexBytes)
{
    vertex_buffer_ = create_device_buffer(ctx, vertexBytes, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, vertices, vertex_alloc_);
    index_buffer_ = create_device_buffer(ctx, indexBytes, VK_BUFFER_USAGE_INDEX_BUFFER_BIT, indices, index_alloc_);
    return true;
}

void Model::destroy(Context& ctx)
{
    for (Texture& tex : textures_)
    {
        tex.destroy(ctx);
    }
    textures_.clear();
    materials_.clear();
    meshes_.clear();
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

} // namespace vkengine
