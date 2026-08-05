#pragma once

#include "core/vk_types.hpp"
#include "graph/access.hpp"
#include "rhi/resource_pool.hpp"

#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace vkengine
{

class Context;
class RenderGraph;

using ResourceHandle = uint32_t;
inline constexpr ResourceHandle kInvalidHandle = UINT32_MAX;

// Given to a pass's declare lambda. addImage creates a transient resource owned
// by the graph; readImage/writeImage reference a resource created earlier.
class ResourceBuilder
{
public:
    ResourceHandle addImage(std::string_view name, const ImageDesc& desc, ResourceUsage usage);
    ResourceHandle addExternalImage(std::string_view name, VkImage image, VkImageView view, const ImageDesc& desc,
                                    VkImageLayout initialLayout, ResourceUsage usage);
    void readImage(ResourceHandle handle, ResourceUsage usage);
    void writeImage(ResourceHandle handle, ResourceUsage usage);

private:
    friend class RenderGraph;
    ResourceBuilder(RenderGraph& graph, uint32_t passIndex);
    RenderGraph& m_graph;
    uint32_t m_passIndex;
};

// Given to a pass's record lambda. imageView/layout/extent resolve the graph
// resources the pass requested during declare.
class RecordContext
{
public:
    VkCommandBuffer cmd() const { return m_cmd; }
    VkImageView imageView(ResourceHandle handle) const;
    VkImageLayout layout(ResourceHandle handle) const;
    VkExtent2D extent(ResourceHandle handle) const;
    VkFormat format(ResourceHandle handle) const;

private:
    friend class RenderGraph;
    RecordContext(RenderGraph& graph, VkCommandBuffer cmd, uint32_t passIndex);
    RenderGraph& m_graph;
    VkCommandBuffer m_cmd;
    uint32_t m_passIndex;
};

// A render graph: passes declare which graph resources they touch, the graph
// derives dependencies, topologically orders the passes and inserts the
// synchronization (VK_KHR_synchronization2 image barriers) between them.
//
// Usage per frame:
//   graph.clear();
//   graph.addPass("scene", declare, record);
//   graph.addPass("post",  declare, record);
//   graph.execute(cmd, presentResource);
class RenderGraph
{
public:
    RenderGraph(Context& ctx, ResourcePool& pool);
    ~RenderGraph();

    RenderGraph(const RenderGraph&) = delete;
    RenderGraph& operator=(const RenderGraph&) = delete;

    void clear();
    void setFrameIndex(uint32_t frameIndex) { m_frameIndex = frameIndex; }

    // Optional per-pass GPU timestamps: the graph writes two VK_QUERY_TYPE_TIMESTAMP
    // queries per pass, starting at (baseOffset + 2*passIndex), in execution order.
    void setTimestampPool(VkQueryPool pool, uint32_t baseOffset);

    using DeclareFn = std::function<void(ResourceBuilder&)>;
    using RecordFn = std::function<void(RecordContext&)>;
    void addPass(std::string_view name, DeclareFn declare, RecordFn record);

    // Runs the declare lambdas (creates resources and records per-pass usages).
    // Call after addPass and before execute; resource handles are then valid.
    void build();

    // Debug accessors.
    VkImage image(ResourceHandle handle) const { return m_resources[handle].image; }
    VkImageView imageView(ResourceHandle handle) const { return m_resources[handle].view; }

    // Inserts barriers and records all passes in topological order. presentResource
    // (optional) receives the final transition to VK_IMAGE_LAYOUT_PRESENT_SRC_KHR.
    // Requires build() to have been called.
    void execute(VkCommandBuffer cmd, ResourceHandle presentResource = kInvalidHandle);

private:
    struct ResourceRecord
    {
        std::string name;
        ImageDesc desc;
        bool external = false;
        VkImage image = VK_NULL_HANDLE;
        VkImageView view = VK_NULL_HANDLE;
        // pass indices (in declaration order) of every use
        std::vector<std::pair<uint32_t, UsageSpec>> usedBy;
        // recording-time state (mutated as passes execute)
        VkImageLayout curLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        VkPipelineStageFlags2 lastStage = 0;
        VkAccessFlags2 lastAccess = 0;
    };

    struct PassRecord
    {
        std::string name;
        DeclareFn declare;
        RecordFn record;
        std::vector<std::pair<ResourceHandle, UsageSpec>> uses;
    };

    ResourceHandle createImage(std::string_view name, const ImageDesc& desc, bool external, VkImage image,
                               VkImageView view, VkImageLayout initialLayout);
    void recordUse(uint32_t passIndex, ResourceHandle handle, UsageSpec spec);
    void buildEdges();
    void topologicalSort();
    void insertBarriers(const PassRecord& pass, VkCommandBuffer cmd);
    void insertPresentBarrier(VkCommandBuffer cmd, ResourceHandle handle);

    Context& m_ctx;
    ResourcePool& m_pool;
    std::vector<ResourceRecord> m_resources;
    std::vector<PassRecord> m_passes;
    std::vector<std::vector<uint32_t>> m_adj;
    std::vector<uint32_t> m_indegree;
    std::vector<uint32_t> m_order;
    uint32_t m_frameIndex = 0;
    VkQueryPool m_timestampPool = VK_NULL_HANDLE;
    uint32_t m_timestampBase = 0;

    friend class ResourceBuilder;
    friend class RecordContext;
};

} // namespace vkengine
