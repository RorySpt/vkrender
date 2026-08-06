#include "graph/render_graph.hpp"

#include "core/log.hpp"
#include "core/vk_context.hpp"
#include "core/vk_helpers.hpp"

#include <algorithm>
#include <cassert>
#include <functional>
#include <queue>
#include <string_view>

namespace vkengine
{

// ---------------------------------------------------------------------------
// ResourceBuilder
// ---------------------------------------------------------------------------

ResourceBuilder::ResourceBuilder(RenderGraph& graph, uint32_t passIndex) : graph_(graph), pass_index_(passIndex) {}

ResourceHandle ResourceBuilder::add_image(std::string_view name, const ImageDesc& desc, ResourceUsage usage)
{
    ResourceHandle handle =
        graph_.create_image(name, desc, /*external=*/false, VK_NULL_HANDLE, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED);
    graph_.record_use(pass_index_, handle, usage_spec(usage));
    return handle;
}

ResourceHandle ResourceBuilder::add_external_image(std::string_view name, VkImage image, VkImageView view,
                                                   const ImageDesc& desc, VkImageLayout initialLayout,
                                                   ResourceUsage usage)
{
    ResourceHandle handle = graph_.create_image(name, desc, /*external=*/true, image, view, initialLayout);
    graph_.record_use(pass_index_, handle, usage_spec(usage));
    return handle;
}

void ResourceBuilder::read_image(ResourceHandle handle, ResourceUsage usage)
{
    graph_.record_use(pass_index_, handle, usage_spec(usage));
}

void ResourceBuilder::write_image(ResourceHandle handle, ResourceUsage usage)
{
    graph_.record_use(pass_index_, handle, usage_spec(usage));
}

// ---------------------------------------------------------------------------
// RecordContext
// ---------------------------------------------------------------------------

RecordContext::RecordContext(RenderGraph& graph, VkCommandBuffer cmd, uint32_t passIndex)
    : graph_(graph), cmd_(cmd), pass_index_(passIndex)
{
}

VkImageView RecordContext::image_view(ResourceHandle handle) const { return graph_.resources_[handle].view; }

VkImageLayout RecordContext::layout(ResourceHandle handle) const { return graph_.resources_[handle].cur_layout; }

VkExtent2D RecordContext::extent(ResourceHandle handle) const { return graph_.resources_[handle].desc.extent; }

VkFormat RecordContext::format(ResourceHandle handle) const { return graph_.resources_[handle].desc.format; }

// ---------------------------------------------------------------------------
// RenderGraph
// ---------------------------------------------------------------------------

RenderGraph::RenderGraph(Context& ctx, ResourcePool& pool) : ctx_(ctx), pool_(pool) {}

RenderGraph::~RenderGraph() = default;

void RenderGraph::clear()
{
    passes_.clear();
    resources_.clear();
    adj_.clear();
    indegree_.clear();
    order_.clear();
}

void RenderGraph::add_pass(std::string_view name, DeclareFn declare, RecordFn record)
{
    PassRecord pass;
    pass.name = name;
    pass.declare = std::move(declare);
    pass.record = std::move(record);
    passes_.push_back(std::move(pass));
}

ResourceHandle RenderGraph::create_image(std::string_view name, const ImageDesc& desc, bool external, VkImage image,
                                         VkImageView view, VkImageLayout initialLayout)
{
    ResourceRecord r;
    r.name = name;
    r.desc = desc;
    r.external = external;
    r.image = image;
    r.view = view;
    r.cur_layout = initialLayout;
    if (!external)
    {
        uint32_t slot = pool_.acquire(desc, frame_index_);
        r.image = pool_.image(slot);
        r.view = pool_.view(slot);
    }
    resources_.push_back(std::move(r));
    return static_cast<ResourceHandle>(resources_.size() - 1);
}

void RenderGraph::record_use(uint32_t passIndex, ResourceHandle handle, UsageSpec spec)
{
    passes_[passIndex].uses.emplace_back(handle, spec);
    resources_[handle].used_by.emplace_back(passIndex, spec);
}

void RenderGraph::build_edges()
{
    adj_.assign(passes_.size(), {});
    indegree_.assign(passes_.size(), 0);

    // For every resource impose the declaration order of its users as a total
    // order (reader-before-writer, writer-before-reader, writer-before-writer).
    // This is always safe: each use depends on the state left by the previous use.
    for (const ResourceRecord& r : resources_)
    {
        for (size_t i = 0; i < r.used_by.size(); ++i)
        {
            for (size_t j = i + 1; j < r.used_by.size(); ++j)
            {
                uint32_t a = r.used_by[i].first;
                uint32_t b = r.used_by[j].first;
                if (a == b)
                    continue; // in-place use handled by the pass itself
                adj_[a].push_back(b);
                ++indegree_[b];
            }
        }
    }
}

void RenderGraph::topological_sort()
{
    std::priority_queue<uint32_t, std::vector<uint32_t>, std::greater<uint32_t>> ready;
    for (uint32_t i = 0; i < passes_.size(); ++i)
    {
        if (indegree_[i] == 0)
            ready.push(i);
    }
    order_.clear();
    while (!ready.empty())
    {
        uint32_t u = ready.top();
        ready.pop();
        order_.push_back(u);
        for (uint32_t v : adj_[u])
        {
            if (--indegree_[v] == 0)
                ready.push(v);
        }
    }
    if (order_.size() != passes_.size())
    {
        spdlog::error("Render graph contains a cycle ({} of {} passes ordered)", order_.size(), passes_.size());
        assert(false);
    }
}

void RenderGraph::insert_barriers(const PassRecord& pass, VkCommandBuffer cmd)
{
    std::vector<VkImageMemoryBarrier2> barriers;
    barriers.reserve(pass.uses.size());

    for (const auto& [handle, spec] : pass.uses)
    {
        ResourceRecord& r = resources_[handle];

        VkPipelineStageFlags2 src_stage = r.last_stage;
        VkAccessFlags2 src_access = r.last_access;
        VkImageLayout old_layout = r.cur_layout;
        bool needs_barrier = false;

        if (r.cur_layout == VK_IMAGE_LAYOUT_UNDEFINED)
        {
            // First touch: contents are discarded, only the layout transition matters.
            src_stage = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
            src_access = 0;
            old_layout = VK_IMAGE_LAYOUT_UNDEFINED;
            needs_barrier = true;
        }
        else if (r.cur_layout != spec.layout || r.last_access != spec.access)
        {
            needs_barrier = true;
        }

        if (needs_barrier)
        {
            VkImageMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
            barrier.srcStageMask = src_stage;
            barrier.srcAccessMask = src_access;
            barrier.dstStageMask = spec.stage;
            barrier.dstAccessMask = spec.access;
            barrier.oldLayout = old_layout;
            barrier.newLayout = spec.layout;
            barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barrier.image = r.image;
            barrier.subresourceRange = {image_aspect(r.desc.format), 0, r.desc.mips, 0, r.desc.layers};
            barriers.push_back(barrier);
        }

        r.cur_layout = spec.layout;
        r.last_stage = spec.stage;
        r.last_access = spec.access;
    }

    if (!barriers.empty())
    {
        VkDependencyInfo dependency_info{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dependency_info.imageMemoryBarrierCount = static_cast<uint32_t>(barriers.size());
        dependency_info.pImageMemoryBarriers = barriers.data();
        vkCmdPipelineBarrier2(cmd, &dependency_info);
    }
}

void RenderGraph::insert_present_barrier(VkCommandBuffer cmd, ResourceHandle handle)
{
    ResourceRecord& r = resources_[handle];

    VkImageMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    barrier.srcStageMask = r.last_stage;
    barrier.srcAccessMask = r.last_access;
    barrier.dstStageMask = VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT;
    barrier.dstAccessMask = 0;
    barrier.oldLayout = r.cur_layout;
    barrier.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = r.image;
    barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};

    VkDependencyInfo dependency_info{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dependency_info.imageMemoryBarrierCount = 1;
    dependency_info.pImageMemoryBarriers = &barrier;
    vkCmdPipelineBarrier2(cmd, &dependency_info);

    r.cur_layout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
}

void RenderGraph::build()
{
    for (uint32_t i = 0; i < passes_.size(); ++i)
    {
        ResourceBuilder builder(*this, i);
        passes_[i].declare(builder);
    }
}

void RenderGraph::set_timestamp_pool(VkQueryPool pool, uint32_t baseOffset)
{
    timestamp_pool_ = pool;
    timestamp_base_ = baseOffset;
}

void RenderGraph::execute(VkCommandBuffer cmd, ResourceHandle presentResource)
{
    // 1. Derive the dependency DAG and sort it.
    build_edges();
    topological_sort();

    // 2. Record passes in topological order, inserting barriers first.
    if (timestamp_pool_)
    {
        vkCmdResetQueryPool(cmd, timestamp_pool_, timestamp_base_, static_cast<uint32_t>(passes_.size()) * 2);
    }
    uint32_t query = 0;
    for (uint32_t pass_index : order_)
    {
        if (timestamp_pool_)
        {
            vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, timestamp_pool_,
                                 timestamp_base_ + query * 2);
        }
        const PassRecord& pass = passes_[pass_index];
        insert_barriers(pass, cmd);
        RecordContext ctx(*this, cmd, pass_index);
        pass.record(ctx);
        if (timestamp_pool_)
        {
            vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, timestamp_pool_,
                                 timestamp_base_ + query * 2 + 1);
        }
        ++query;
    }

    // 3. Transition the presentation image out of the rendering layout.
    if (presentResource != kInvalidHandle)
    {
        insert_present_barrier(cmd, presentResource);
    }
}

} // namespace vkengine
