#include "backend/asset_job.hpp"

#include "backend/model.hpp"
#include "backend/scene.hpp"
#include "core/log.hpp"

#include <cgltf.h>

#include <cstring>
#include <glm/glm.hpp>

namespace vkengine
{

AssetLoader::AssetLoader()
{
    worker_ = std::thread([this] { worker_loop(); });
}

AssetLoader::~AssetLoader()
{
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stop_ = true;
    }
    cv_.notify_all();
    if (worker_.joinable())
        worker_.join();
}

uint32_t AssetLoader::enqueue(const std::string& path)
{
    std::lock_guard<std::mutex> lock(mutex_);
    uint32_t id = next_id_.fetch_add(1);
    pending_.emplace_back(id, path);
    cv_.notify_one();
    return id;
}

uint32_t AssetLoader::poll_ready(std::vector<std::pair<uint32_t, AsyncMesh>>& out)
{
    uint32_t n = 0;
    std::lock_guard<std::mutex> lock(mutex_);
    while (!ready_.empty())
    {
        out.push_back(std::move(ready_.front()));
        ready_.pop_front();
        ++n;
    }
    return n;
}

void AssetLoader::worker_loop()
{
    std::unique_lock<std::mutex> lock(mutex_);
    while (true)
    {
        cv_.wait(lock, [this] { return stop_.load() || !pending_.empty(); });
        if (stop_.load() && pending_.empty())
            break;
        auto [id, path] = std::move(pending_.front());
        pending_.pop_front();
        lock.unlock();

        AsyncMesh mesh;
        bool ok = decode(path, mesh);
        if (ok)
        {
            lock.lock();
            ready_.emplace_back(id, std::move(mesh));
            lock.unlock();
        }
        lock.lock();
    }
}

bool AssetLoader::decode(const std::string& path, AsyncMesh& out)
{
    cgltf_options options{};
    cgltf_data* data = nullptr;
    cgltf_result result = cgltf_parse_file(&options, path.c_str(), &data);
    if (result != cgltf_result_success)
    {
        spdlog::error("async cgltf_parse_file failed: {}", static_cast<int>(result));
        return false;
    }
    if (cgltf_load_buffers(&options, data, path.c_str()) != cgltf_result_success)
    {
        cgltf_free(data);
        return false;
    }

    // Concatenate the first primitive of each mesh into one vertex/index buffer.
    std::vector<Vertex> verts;
    std::vector<uint32_t> idx;
    glm::vec3 center(0.0f);
    for (cgltf_size m = 0; m < data->meshes_count; ++m)
    {
        cgltf_mesh& mesh = data->meshes[m];
        for (cgltf_size p = 0; p < mesh.primitives_count; ++p)
        {
            cgltf_primitive& prim = mesh.primitives[p];
            cgltf_accessor* pos = nullptr;
            for (cgltf_size a = 0; a < prim.attributes_count; ++a)
            {
                if (prim.attributes[a].type == cgltf_attribute_type_position)
                {
                    pos = prim.attributes[a].data;
                    break;
                }
            }
            if (!pos)
                continue;
            cgltf_accessor* norm = nullptr;
            cgltf_accessor* uv = nullptr;
            for (cgltf_size a = 0; a < prim.attributes_count; ++a)
            {
                if (prim.attributes[a].type == cgltf_attribute_type_normal)
                    norm = prim.attributes[a].data;
                else if (prim.attributes[a].type == cgltf_attribute_type_texcoord)
                    uv = prim.attributes[a].data;
            }

            if (!pos || !prim.indices)
                continue;
            const uint32_t base = static_cast<uint32_t>(verts.size());
            for (cgltf_size i = 0; i < pos->count; ++i)
            {
                glm::vec3 p{0.0f};
                if (pos->type == cgltf_type_vec3)
                {
                    cgltf_accessor_read_float(pos, i, &p[0], 3);
                }
                glm::vec2 u{0.0f};
                glm::vec3 n{0.0f, 1.0f, 0.0f};
                if (uv)
                    cgltf_accessor_read_float(uv, i, &u[0], 2);
                if (norm)
                    cgltf_accessor_read_float(norm, i, &n[0], 3);
                verts.push_back(Vertex::make(p, n, u));
                center += p;
            }
            for (cgltf_size i = 0; i < prim.indices->count; ++i)
            {
                idx.push_back(base + static_cast<uint32_t>(cgltf_accessor_read_index(prim.indices, i)));
            }
        }
    }
    cgltf_free(data);

    if (verts.empty())
    {
        spdlog::error("async model has no geometry");
        return false;
    }
    center /= static_cast<float>(verts.size());
    float radius = 0.0f;
    for (const Vertex& v : verts)
    {
        radius = std::max(radius,
                          glm::length(glm::vec3(glm::unpackHalf1x16(v.pos[0]), glm::unpackHalf1x16(v.pos[1]),
                                                glm::unpackHalf1x16(v.pos[2])) -
                                      center));
    }
    out.vertices = std::move(verts);
    out.indices = std::move(idx);
    out.bounds_center = center;
    out.bounds_radius = radius;
    return true;
}

} // namespace vkengine
