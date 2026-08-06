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

// Given to a pass's declare lambda. add_image creates a transient resource owned
// by the graph; read_image/write_image reference a resource created earlier.
class ResourceBuilder
{
public:
    ResourceHandle add_image(std::string_view name, const ImageDesc& desc, ResourceUsage usage);
    ResourceHandle add_external_image(std::string_view name, VkImage image, VkImageView view, const ImageDesc& desc,
                                      VkImageLayout initialLayout, ResourceUsage usage);
    void read_image(ResourceHandle handle, ResourceUsage usage);
    void write_image(ResourceHandle handle, ResourceUsage usage);

private:
    friend class RenderGraph;
    ResourceBuilder(RenderGraph& graph, uint32_t passIndex);
    RenderGraph& graph_;
    uint32_t pass_index_;
};

// Given to a pass's record lambda. image_view/layout/extent resolve the graph
// resources the pass requested during declare.
class RecordContext
{
public:
    VkCommandBuffer cmd() const { return cmd_; }
    VkImageView image_view(ResourceHandle handle) const;
    VkImageLayout layout(ResourceHandle handle) const;
    VkExtent2D extent(ResourceHandle handle) const;
    VkFormat format(ResourceHandle handle) const;

private:
    friend class RenderGraph;
    RecordContext(RenderGraph& graph, VkCommandBuffer cmd, uint32_t passIndex);
    RenderGraph& graph_;
    VkCommandBuffer cmd_;
    uint32_t pass_index_;
};

// A render graph: passes declare which graph resources they touch, the graph
// derives dependencies, topologically orders the passes and inserts the
// synchronization (VK_KHR_synchronization2 image barriers) between them.
//
// Usage per frame:
//   graph.clear();
//   graph.add_pass("scene", declare, record);
//   graph.add_pass("post",  declare, record);
//   graph.execute(cmd, presentResource);
class RenderGraph
{
public:
    RenderGraph(Context& ctx, ResourcePool& pool);
    ~RenderGraph();

    RenderGraph(const RenderGraph&) = delete;
    RenderGraph& operator=(const RenderGraph&) = delete;

    void clear();
    void set_frame_index(uint32_t frame_index) { frame_index_ = frame_index; }

    // Optional per-pass GPU timestamps: the graph writes two VK_QUERY_TYPE_TIMESTAMP
    // queries per pass, starting at (baseOffset + 2*passIndex), in execution order.
    void set_timestamp_pool(VkQueryPool pool, uint32_t baseOffset);

    using DeclareFn = std::function<void(ResourceBuilder&)>;
    using RecordFn = std::function<void(RecordContext&)>;
    void add_pass(std::string_view name, DeclareFn declare, RecordFn record);

    // Runs the declare lambdas (creates resources and records per-pass usages).
    // Call after add_pass and before execute; resource handles are then valid.
    void build();

    // Debug accessors.
    VkImage image(ResourceHandle handle) const { return resources_[handle].image; }
    VkImageView image_view(ResourceHandle handle) const { return resources_[handle].view; }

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
        std::vector<std::pair<uint32_t, UsageSpec>> used_by;
        // recording-time state (mutated as passes execute)
        VkImageLayout cur_layout = VK_IMAGE_LAYOUT_UNDEFINED;
        VkPipelineStageFlags2 last_stage = 0;
        VkAccessFlags2 last_access = 0;
    };

    struct PassRecord
    {
        std::string name;
        DeclareFn declare;
        RecordFn record;
        std::vector<std::pair<ResourceHandle, UsageSpec>> uses;
    };

    ResourceHandle create_image(std::string_view name, const ImageDesc& desc, bool external, VkImage image,
                                VkImageView view, VkImageLayout initialLayout);
    void record_use(uint32_t passIndex, ResourceHandle handle, UsageSpec spec);
    void build_edges();
    void topological_sort();
    void insert_barriers(const PassRecord& pass, VkCommandBuffer cmd);
    void insert_present_barrier(VkCommandBuffer cmd, ResourceHandle handle);

    Context& ctx_;
    ResourcePool& pool_;
    std::vector<ResourceRecord> resources_;
    std::vector<PassRecord> passes_;
    std::vector<std::vector<uint32_t>> adj_;
    std::vector<uint32_t> indegree_;
    std::vector<uint32_t> order_;
    uint32_t frame_index_ = 0;
    VkQueryPool timestamp_pool_ = VK_NULL_HANDLE;
    uint32_t timestamp_base_ = 0;

    friend class ResourceBuilder;
    friend class RecordContext;
};

} // namespace vkengine
