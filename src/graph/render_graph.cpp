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

ResourceBuilder::ResourceBuilder(RenderGraph& graph, uint32_t passIndex) : m_graph(graph), m_passIndex(passIndex) {}

ResourceHandle ResourceBuilder::addImage(std::string_view name, const ImageDesc& desc, ResourceUsage usage)
{
    ResourceHandle handle =
        m_graph.createImage(name, desc, /*external=*/false, VK_NULL_HANDLE, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED);
    m_graph.recordUse(m_passIndex, handle, usageSpec(usage));
    return handle;
}

ResourceHandle ResourceBuilder::addExternalImage(std::string_view name, VkImage image, VkImageView view,
                                                 const ImageDesc& desc, VkImageLayout initialLayout,
                                                 ResourceUsage usage)
{
    ResourceHandle handle = m_graph.createImage(name, desc, /*external=*/true, image, view, initialLayout);
    m_graph.recordUse(m_passIndex, handle, usageSpec(usage));
    return handle;
}

void ResourceBuilder::readImage(ResourceHandle handle, ResourceUsage usage)
{
    m_graph.recordUse(m_passIndex, handle, usageSpec(usage));
}

void ResourceBuilder::writeImage(ResourceHandle handle, ResourceUsage usage)
{
    m_graph.recordUse(m_passIndex, handle, usageSpec(usage));
}

// ---------------------------------------------------------------------------
// RecordContext
// ---------------------------------------------------------------------------

RecordContext::RecordContext(RenderGraph& graph, VkCommandBuffer cmd, uint32_t passIndex)
    : m_graph(graph), m_cmd(cmd), m_passIndex(passIndex)
{
}

VkImageView RecordContext::imageView(ResourceHandle handle) const { return m_graph.m_resources[handle].view; }

VkImageLayout RecordContext::layout(ResourceHandle handle) const { return m_graph.m_resources[handle].curLayout; }

VkExtent2D RecordContext::extent(ResourceHandle handle) const { return m_graph.m_resources[handle].desc.extent; }

VkFormat RecordContext::format(ResourceHandle handle) const { return m_graph.m_resources[handle].desc.format; }

// ---------------------------------------------------------------------------
// RenderGraph
// ---------------------------------------------------------------------------

RenderGraph::RenderGraph(Context& ctx, ResourcePool& pool) : m_ctx(ctx), m_pool(pool) {}

RenderGraph::~RenderGraph() = default;

void RenderGraph::clear()
{
    m_passes.clear();
    m_resources.clear();
    m_adj.clear();
    m_indegree.clear();
    m_order.clear();
}

void RenderGraph::addPass(std::string_view name, DeclareFn declare, RecordFn record)
{
    PassRecord pass;
    pass.name = name;
    pass.declare = std::move(declare);
    pass.record = std::move(record);
    m_passes.push_back(std::move(pass));
}

ResourceHandle RenderGraph::createImage(std::string_view name, const ImageDesc& desc, bool external, VkImage image,
                                        VkImageView view, VkImageLayout initialLayout)
{
    ResourceRecord r;
    r.name = name;
    r.desc = desc;
    r.external = external;
    r.image = image;
    r.view = view;
    r.curLayout = initialLayout;
    if (!external)
    {
        uint32_t slot = m_pool.acquire(desc, m_frameIndex);
        r.image = m_pool.image(slot);
        r.view = m_pool.view(slot);
    }
    m_resources.push_back(std::move(r));
    return static_cast<ResourceHandle>(m_resources.size() - 1);
}

void RenderGraph::recordUse(uint32_t passIndex, ResourceHandle handle, UsageSpec spec)
{
    m_passes[passIndex].uses.emplace_back(handle, spec);
    m_resources[handle].usedBy.emplace_back(passIndex, spec);
}

void RenderGraph::buildEdges()
{
    m_adj.assign(m_passes.size(), {});
    m_indegree.assign(m_passes.size(), 0);

    // For every resource impose the declaration order of its users as a total
    // order (reader-before-writer, writer-before-reader, writer-before-writer).
    // This is always safe: each use depends on the state left by the previous use.
    for (const ResourceRecord& r : m_resources)
    {
        for (size_t i = 0; i < r.usedBy.size(); ++i)
        {
            for (size_t j = i + 1; j < r.usedBy.size(); ++j)
            {
                uint32_t a = r.usedBy[i].first;
                uint32_t b = r.usedBy[j].first;
                if (a == b)
                    continue; // in-place use handled by the pass itself
                m_adj[a].push_back(b);
                ++m_indegree[b];
            }
        }
    }
}

void RenderGraph::topologicalSort()
{
    std::priority_queue<uint32_t, std::vector<uint32_t>, std::greater<uint32_t>> ready;
    for (uint32_t i = 0; i < m_passes.size(); ++i)
    {
        if (m_indegree[i] == 0)
            ready.push(i);
    }
    m_order.clear();
    while (!ready.empty())
    {
        uint32_t u = ready.top();
        ready.pop();
        m_order.push_back(u);
        for (uint32_t v : m_adj[u])
        {
            if (--m_indegree[v] == 0)
                ready.push(v);
        }
    }
    if (m_order.size() != m_passes.size())
    {
        spdlog::error("Render graph contains a cycle ({} of {} passes ordered)", m_order.size(), m_passes.size());
        assert(false);
    }
}

void RenderGraph::insertBarriers(const PassRecord& pass, VkCommandBuffer cmd)
{
    std::vector<VkImageMemoryBarrier2> barriers;
    barriers.reserve(pass.uses.size());

    for (const auto& [handle, spec] : pass.uses)
    {
        ResourceRecord& r = m_resources[handle];

        VkPipelineStageFlags2 srcStage = r.lastStage;
        VkAccessFlags2 srcAccess = r.lastAccess;
        VkImageLayout oldLayout = r.curLayout;
        bool needsBarrier = false;

        if (r.curLayout == VK_IMAGE_LAYOUT_UNDEFINED)
        {
            // First touch: contents are discarded, only the layout transition matters.
            srcStage = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
            srcAccess = 0;
            oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            needsBarrier = true;
        }
        else if (r.curLayout != spec.layout || r.lastAccess != spec.access)
        {
            needsBarrier = true;
        }

        if (needsBarrier)
        {
            VkImageMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
            barrier.srcStageMask = srcStage;
            barrier.srcAccessMask = srcAccess;
            barrier.dstStageMask = spec.stage;
            barrier.dstAccessMask = spec.access;
            barrier.oldLayout = oldLayout;
            barrier.newLayout = spec.layout;
            barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barrier.image = r.image;
            barrier.subresourceRange = {imageAspect(r.desc.format), 0, r.desc.mips, 0, r.desc.layers};
            barriers.push_back(barrier);
        }

        r.curLayout = spec.layout;
        r.lastStage = spec.stage;
        r.lastAccess = spec.access;
    }

    if (!barriers.empty())
    {
        VkDependencyInfo dependencyInfo{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dependencyInfo.imageMemoryBarrierCount = static_cast<uint32_t>(barriers.size());
        dependencyInfo.pImageMemoryBarriers = barriers.data();
        vkCmdPipelineBarrier2(cmd, &dependencyInfo);
    }
}

void RenderGraph::insertPresentBarrier(VkCommandBuffer cmd, ResourceHandle handle)
{
    ResourceRecord& r = m_resources[handle];

    VkImageMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    barrier.srcStageMask = r.lastStage;
    barrier.srcAccessMask = r.lastAccess;
    barrier.dstStageMask = VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT;
    barrier.dstAccessMask = 0;
    barrier.oldLayout = r.curLayout;
    barrier.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = r.image;
    barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};

    VkDependencyInfo dependencyInfo{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dependencyInfo.imageMemoryBarrierCount = 1;
    dependencyInfo.pImageMemoryBarriers = &barrier;
    vkCmdPipelineBarrier2(cmd, &dependencyInfo);

    r.curLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
}

void RenderGraph::build()
{
    for (uint32_t i = 0; i < m_passes.size(); ++i)
    {
        ResourceBuilder builder(*this, i);
        m_passes[i].declare(builder);
    }
}

void RenderGraph::setTimestampPool(VkQueryPool pool, uint32_t baseOffset)
{
    m_timestampPool = pool;
    m_timestampBase = baseOffset;
}

void RenderGraph::execute(VkCommandBuffer cmd, ResourceHandle presentResource)
{
    // 1. Derive the dependency DAG and sort it.
    buildEdges();
    topologicalSort();

    // 2. Record passes in topological order, inserting barriers first.
    if (m_timestampPool)
    {
        vkCmdResetQueryPool(cmd, m_timestampPool, m_timestampBase, static_cast<uint32_t>(m_passes.size()) * 2);
    }
    uint32_t query = 0;
    for (uint32_t passIndex : m_order)
    {
        if (m_timestampPool)
        {
            vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, m_timestampPool,
                                 m_timestampBase + query * 2);
        }
        const PassRecord& pass = m_passes[passIndex];
        insertBarriers(pass, cmd);
        RecordContext ctx(*this, cmd, passIndex);
        pass.record(ctx);
        if (m_timestampPool)
        {
            vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, m_timestampPool,
                                 m_timestampBase + query * 2 + 1);
        }
        ++query;
    }

    // 3. Transition the presentation image out of the rendering layout.
    if (presentResource != kInvalidHandle)
    {
        insertPresentBarrier(cmd, presentResource);
    }
}

} // namespace vkengine
