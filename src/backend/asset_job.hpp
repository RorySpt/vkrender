#pragma once

#include "backend/scene.hpp"

#include <atomic>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace vkengine
{

// A decoded glTF mesh (CPU-side), produced asynchronously by a worker thread
// and consumed on the main thread where GPU upload happens. Owns its buffers.
struct AsyncMesh
{
    std::vector<Vertex> vertices;
    std::vector<uint32_t> indices;
    glm::vec3 bounds_center{0.0f};
    float bounds_radius = 1.0f;
    std::vector<std::string> texture_paths; // decoded by the loader
};

// Simple single-worker asset loader. Enqueue glTF paths; the worker parses them
// (cgltf) on a background thread so the frame loop is never blocked by disk/CPU
// decode. Completed jobs drain on the main thread (poll_ready) and are uploaded
// to the GPU there.
class AssetLoader
{
public:
    AssetLoader();
    ~AssetLoader();

    AssetLoader(const AssetLoader&) = delete;
    AssetLoader& operator=(const AssetLoader&) = delete;

    // Queues a model for async decode; returns a job id (0 if full).
    uint32_t enqueue(const std::string& path);

    // Main-thread poll: moves any completed jobs into `out`. Returns count.
    uint32_t poll_ready(std::vector<std::pair<uint32_t, AsyncMesh>>& out);

private:
    void worker_loop();
    bool decode(const std::string& path, AsyncMesh& out);

    std::thread worker_;
    std::atomic<bool> stop_{false};
    std::mutex mutex_;
    std::condition_variable cv_;
    std::deque<std::pair<uint32_t, std::string>> pending_;
    std::deque<std::pair<uint32_t, AsyncMesh>> ready_;
    std::atomic<uint32_t> next_id_{1};
};

} // namespace vkengine
