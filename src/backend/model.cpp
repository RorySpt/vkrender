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

    VkBuffer createDeviceBuffer(Context& ctx, VkDeviceSize size, VkBufferUsageFlags usage, const void* data,
                                VmaAllocation& outAllocation)
    {
        VkBufferCreateInfo bufferInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bufferInfo.size = size;
        bufferInfo.usage = usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

        VmaAllocationCreateInfo deviceAllocInfo{};
        deviceAllocInfo.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
        VkBuffer buffer = VK_NULL_HANDLE;
        vmaCreateBuffer(ctx.allocator(), &bufferInfo, &deviceAllocInfo, &buffer, &outAllocation, nullptr);

        VkBufferCreateInfo stagingInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        stagingInfo.size = size;
        stagingInfo.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        VkBuffer staging = VK_NULL_HANDLE;
        VmaAllocation stagingAlloc = VK_NULL_HANDLE;
        VmaAllocationCreateInfo stagingAllocInfo{};
        stagingAllocInfo.usage = VMA_MEMORY_USAGE_AUTO;
        stagingAllocInfo.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT;
        vmaCreateBuffer(ctx.allocator(), &stagingInfo, &stagingAllocInfo, &staging, &stagingAlloc, nullptr);

        void* mapped = nullptr;
        vmaMapMemory(ctx.allocator(), stagingAlloc, &mapped);
        std::memcpy(mapped, data, size);
        vmaUnmapMemory(ctx.allocator(), stagingAlloc);

        ctx.immediateSubmit(
            [&](VkCommandBuffer cmd)
            {
                VkBufferCopy copy{0, 0, size};
                vkCmdCopyBuffer(cmd, staging, buffer, 1, &copy);
            });

        vmaDestroyBuffer(ctx.allocator(), staging, stagingAlloc);
        return buffer;
    }

} // namespace

bool Model::loadFromFile(Context& ctx, const std::string& path)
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

    // Decode textures; remember the mapping glTF-texture-index -> m_textures slot.
    std::vector<int> textureSlots(data->textures_count, -1);
    for (cgltf_size t = 0; t < data->textures_count; ++t)
    {
        const cgltf_image* image = data->textures[t].image;
        const unsigned char* bytes = nullptr;
        size_t byteLen = 0;
        if (image && image->buffer_view)
        {
            bytes = static_cast<const unsigned char*>(image->buffer_view->buffer->data) + image->buffer_view->offset;
            byteLen = image->buffer_view->size;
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
            pixels = stbi_load_from_memory(bytes, static_cast<int>(byteLen), &w, &h, &channels, 4);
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
        if (tex.createFromPixels(ctx, pixels, {static_cast<uint32_t>(w), static_cast<uint32_t>(h)}))
        {
            textureSlots[t] = static_cast<int>(m_textures.size());
            m_textures.push_back(std::move(tex));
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

            const cgltf_accessor* posAcc = nullptr;
            const cgltf_accessor* nrmAcc = nullptr;
            const cgltf_accessor* uvAcc = nullptr;
            for (cgltf_size a = 0; a < prim->attributes_count; ++a)
            {
                const cgltf_attribute* attr = &prim->attributes[a];
                if (attr->type == cgltf_attribute_type_position)
                    posAcc = attr->data;
                else if (attr->type == cgltf_attribute_type_normal)
                    nrmAcc = attr->data;
                else if (attr->type == cgltf_attribute_type_texcoord && attr->index == 0)
                    uvAcc = attr->data;
            }
            if (!posAcc)
                continue;

            const uint32_t baseVertex = static_cast<uint32_t>(vertices.size());
            const uint32_t firstIndex = static_cast<uint32_t>(indices.size());
            for (cgltf_size v = 0; v < posAcc->count; ++v)
            {
                glm::vec3 p{0.0f}, n{0.0f, 0.0f, 1.0f};
                glm::vec2 u{0.0f};
                cgltf_accessor_read_float(posAcc, v, &p.x, 3);
                if (nrmAcc && v < nrmAcc->count)
                    cgltf_accessor_read_float(nrmAcc, v, &n.x, 3);
                if (uvAcc && v < uvAcc->count)
                    cgltf_accessor_read_float(uvAcc, v, &u.x, 2);
                vertices.push_back(Vertex::make(p, n, u));
            }
            const cgltf_size indexCount = prim->indices ? prim->indices->count : posAcc->count;
            for (cgltf_size i = 0; i < indexCount; ++i)
            {
                const cgltf_size index = prim->indices ? cgltf_accessor_read_index(prim->indices, i) : i;
                indices.push_back(static_cast<uint32_t>(index));
            }

            glm::vec3 minPos(posAcc->min[0], posAcc->min[1], posAcc->min[2]);
            glm::vec3 maxPos(posAcc->max[0], posAcc->max[1], posAcc->max[2]);
            MeshData meshData{};
            meshData.counts = glm::uvec4(static_cast<uint32_t>(indexCount), firstIndex, baseVertex, 0);
            meshData.bounds = glm::vec4((minPos + maxPos) * 0.5f, glm::length((maxPos - minPos) * 0.5f));
            m_meshes.push_back(meshData);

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
                    material.baseColorTex = (ti < data->textures_count) ? static_cast<float>(textureSlots[ti]) : -1.0f;
                }
            }
            m_materials.push_back(material);
        }
    }

    if (vertices.empty() || indices.empty())
    {
        spdlog::error("Model '{}' has no drawable geometry", path);
        return false;
    }

    m_cpuVertices = std::move(vertices);
    m_cpuIndices = std::move(indices);
    uploadGeometry(ctx, m_cpuVertices.data(), m_cpuVertices.size() * sizeof(Vertex), m_cpuIndices.data(),
                   m_cpuIndices.size() * sizeof(uint32_t));
    spdlog::info("Loaded model '{}': {} meshes, {} verts, {} indices, {} textures", path, m_meshes.size(),
                 m_cpuVertices.size(), m_cpuIndices.size(), m_textures.size());
    return true;
}

bool Model::uploadGeometry(Context& ctx, const void* vertices, VkDeviceSize vertexBytes, const void* indices,
                           VkDeviceSize indexBytes)
{
    m_vertexBuffer = createDeviceBuffer(ctx, vertexBytes, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, vertices, m_vertexAlloc);
    m_indexBuffer = createDeviceBuffer(ctx, indexBytes, VK_BUFFER_USAGE_INDEX_BUFFER_BIT, indices, m_indexAlloc);
    return true;
}

void Model::destroy(Context& ctx)
{
    for (Texture& tex : m_textures)
    {
        tex.destroy(ctx);
    }
    m_textures.clear();
    m_materials.clear();
    m_meshes.clear();
    if (m_indexBuffer)
    {
        vkDestroyBuffer(ctx.device(), m_indexBuffer, nullptr);
        vmaFreeMemory(ctx.allocator(), m_indexAlloc);
        m_indexBuffer = VK_NULL_HANDLE;
    }
    if (m_vertexBuffer)
    {
        vkDestroyBuffer(ctx.device(), m_vertexBuffer, nullptr);
        vmaFreeMemory(ctx.allocator(), m_vertexAlloc);
        m_vertexBuffer = VK_NULL_HANDLE;
    }
}

} // namespace vkengine
