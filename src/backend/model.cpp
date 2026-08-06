#include "backend/model.hpp"

#include "backend/scene.hpp"
#include "core/log.hpp"
#include "core/vk_context.hpp"

#define CGLTF_IMPLEMENTATION
#include <cgltf.h>

#include <stb_image.h>

#include <cstring>
#include <memory>

namespace vkengine
{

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
        if (tex.create_from_pixels(ctx, pixels, {static_cast<uint32_t>(w), static_cast<uint32_t>(h)}))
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
            }
            const cgltf_size index_count = prim->indices ? prim->indices->count : pos_acc->count;
            for (cgltf_size i = 0; i < index_count; ++i)
            {
                const cgltf_size index = prim->indices ? cgltf_accessor_read_index(prim->indices, i) : i;
                indices.push_back(static_cast<uint32_t>(index));
            }

            glm::vec3 min_pos(pos_acc->min[0], pos_acc->min[1], pos_acc->min[2]);
            glm::vec3 max_pos(pos_acc->max[0], pos_acc->max[1], pos_acc->max[2]);
            MeshData mesh_data{};
            mesh_data.counts = glm::uvec4(static_cast<uint32_t>(index_count), first_index, base_vertex, 0);
            mesh_data.bounds = glm::vec4((min_pos + max_pos) * 0.5f, glm::length((max_pos - min_pos) * 0.5f));
            meshes_.push_back(mesh_data);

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
                    material.base_color_tex = (ti < data->textures_count) ? static_cast<float>(texture_slots[ti]) : -1.0f;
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
    spdlog::info("Loaded model '{}': {} meshes, {} verts, {} indices, {} textures", path, meshes_.size(),
                 cpu_vertices_.size(), cpu_indices_.size(), textures_.size());
    return true;
}

bool Model::upload_geometry(Context& ctx, const void* vertices, VkDeviceSize vertexBytes, const void* indices,
                            VkDeviceSize indexBytes)
{
    vertex_buffer_ =
        create_device_buffer(ctx, vertexBytes, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, vertices, vertex_alloc_);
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
