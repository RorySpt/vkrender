#pragma once

#include "core/vk_types.hpp"
#include "graph/access.hpp"
#include "graph/subresource.hpp"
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

using BufferHandle = uint32_t;
inline constexpr BufferHandle kInvalidBufferHandle = UINT32_MAX;

// Given to a pass's declare lambda. add_image creates a transient resource owned
// by the graph; read_image/write_image reference a resource created earlier.
// add_buffer registers an externally-owned buffer with the graph so its
// pass-to-pass synchronization is derived and barriered automatically.
class ResourceBuilder
{
public:
    ResourceHandle add_image(std::string_view name, const ImageDesc& desc, ResourceUsage usage);
    ResourceHandle add_external_image(std::string_view name, VkImage image, VkImageView view, const ImageDesc& desc,
                                      VkImageLayout initialLayout, ResourceUsage usage);
    void read_image(ResourceHandle handle, ResourceUsage usage, ImageSubresourceRange range = {});
    void write_image(ResourceHandle handle, ResourceUsage usage, ImageSubresourceRange range = {});

    BufferHandle add_buffer(std::string_view name, VkBuffer buffer, BufferUsage usage);
    void read_buffer(VkBuffer buffer, BufferUsage usage);
    void write_buffer(VkBuffer buffer, BufferUsage usage);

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
    VkImage image(ResourceHandle handle) const;
    VkImageView image_view(ResourceHandle handle) const;
    VkImageLayout layout(ResourceHandle handle) const;
    VkImageLayout layout(ResourceHandle handle, uint32_t mip, uint32_t layer = 0) const;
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
// synchronization (VK_KHR_synchronization2 image + buffer barriers) between
// them. Transient images are placed into per-frame alias heaps so images whose
// lifetimes do not overlap share physical memory.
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
    // Also computes per-resource lifetimes, packs transient images into the
    // alias heaps and binds their memory.
    void build();

    // Debug accessors.
    VkImage image(ResourceHandle handle) const { return resources_[handle].image; }
    VkImageView image_view(ResourceHandle handle) const { return resources_[handle].view; }
    const std::vector<uint32_t>& execution_order() const { return order_; }
    const std::vector<uint32_t>& successors(uint32_t pass) const { return adj_[pass]; }
    std::string_view pass_name(uint32_t pass) const { return passes_[pass].name; }
    size_t pass_count() const { return passes_.size(); }
    std::string to_dot() const;

    // Inserts barriers and records all passes in topological order. presentResource
    // (optional) receives the final transition to VK_IMAGE_LAYOUT_PRESENT_SRC_KHR.
    // Requires build() to have been called.
    void execute(VkCommandBuffer cmd, ResourceHandle presentResource = kInvalidHandle);

private:
    struct ResourceRecord
    {
        struct SubresourceState
        {
            VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
            VkPipelineStageFlags2 last_stage = 0;
            VkAccessFlags2 last_access = 0;
            bool last_was_write = false;
        };

        std::string name;
        ImageDesc desc;
        bool external = false;
        VkImage image = VK_NULL_HANDLE;
        VkImageView view = VK_NULL_HANDLE;
        // pass indices (in declaration order) of every use
        std::vector<std::pair<uint32_t, UsageSpec>> used_by;
        // Recording-time state, independently tracked for every mip/layer.
        std::vector<SubresourceState> states;
        // Last-use passes of earlier images that reuse an overlapping range in
        // the same alias heap. Their accesses must happen before our first use.
        std::vector<uint32_t> alias_predecessors;
        // transient pool slot (set in build(); UINT32_MAX for external images)
        uint32_t pool_slot = UINT32_MAX;
    };

    struct BufferRecord
    {
        std::string name;
        VkBuffer buffer = VK_NULL_HANDLE;
        std::vector<std::pair<uint32_t, UsageSpec>> used_by;
        VkPipelineStageFlags2 last_stage = 0;
        VkAccessFlags2 last_access = 0;
        bool last_was_write = false;
    };

    struct Use
    {
        bool is_buffer = false;
        uint32_t index = 0;
        UsageSpec spec;
        ImageSubresourceRange range;
    };

    struct PassRecord
    {
        std::string name;
        DeclareFn declare;
        RecordFn record;
        std::vector<Use> uses;
    };

    ResourceHandle create_image(std::string_view name, const ImageDesc& desc, bool external, VkImage image,
                                VkImageView view, VkImageLayout initialLayout);
    BufferHandle find_or_create_buffer(std::string_view name, VkBuffer buffer);
    void record_image_use(uint32_t passIndex, ResourceHandle handle, UsageSpec spec, ImageSubresourceRange range = {});
    void record_buffer_use(uint32_t passIndex, BufferHandle handle, UsageSpec spec);
    void compute_alias_placement();
    void compile_dependencies();
    void insert_barriers(const PassRecord& pass, VkCommandBuffer cmd);
    void insert_present_barrier(VkCommandBuffer cmd, ResourceHandle handle);

    Context& ctx_;
    ResourcePool& pool_;
    std::vector<ResourceRecord> resources_;
    std::vector<BufferRecord> buffers_;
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
