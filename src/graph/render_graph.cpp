#include "graph/render_graph.hpp"

#include "core/log.hpp"
#include "core/vk_context.hpp"
#include "core/vk_helpers.hpp"
#include "graph/aliasing.hpp"
#include "graph/graph_compiler.hpp"

#include <algorithm>
#include <cstdlib>
#include <sstream>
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
    graph_.record_image_use(pass_index_, handle, usage_spec(usage));
    return handle;
}

ResourceHandle ResourceBuilder::add_external_image(std::string_view name, VkImage image, VkImageView view,
                                                   const ImageDesc& desc, VkImageLayout initialLayout,
                                                   ResourceUsage usage)
{
    ResourceHandle handle = graph_.create_image(name, desc, /*external=*/true, image, view, initialLayout);
    graph_.record_image_use(pass_index_, handle, usage_spec(usage));
    return handle;
}

void ResourceBuilder::read_image(ResourceHandle handle, ResourceUsage usage, ImageSubresourceRange range)
{
    graph_.record_image_use(pass_index_, handle, usage_spec(usage), range);
}

void ResourceBuilder::write_image(ResourceHandle handle, ResourceUsage usage, ImageSubresourceRange range)
{
    graph_.record_image_use(pass_index_, handle, usage_spec(usage), range);
}

BufferHandle ResourceBuilder::add_buffer(std::string_view name, VkBuffer buffer, BufferUsage usage)
{
    BufferHandle handle = graph_.find_or_create_buffer(name, buffer);
    graph_.record_buffer_use(pass_index_, handle, usage_spec_buffer(usage));
    return handle;
}

void ResourceBuilder::read_buffer(VkBuffer buffer, BufferUsage usage)
{
    graph_.record_buffer_use(pass_index_, graph_.find_or_create_buffer({}, buffer), usage_spec_buffer(usage));
}

void ResourceBuilder::write_buffer(VkBuffer buffer, BufferUsage usage)
{
    graph_.record_buffer_use(pass_index_, graph_.find_or_create_buffer({}, buffer), usage_spec_buffer(usage));
}

// ---------------------------------------------------------------------------
// RecordContext
// ---------------------------------------------------------------------------

RecordContext::RecordContext(RenderGraph& graph, VkCommandBuffer cmd, uint32_t passIndex)
    : graph_(graph), cmd_(cmd), pass_index_(passIndex)
{
}

VkImage RecordContext::image(ResourceHandle handle) const { return graph_.resources_[handle].image; }

VkImageView RecordContext::image_view(ResourceHandle handle) const { return graph_.resources_[handle].view; }

VkImageLayout RecordContext::layout(ResourceHandle handle) const
{
    for (const RenderGraph::Use& use : graph_.passes_[pass_index_].uses)
    {
        if (!use.is_buffer && use.index == handle)
            return layout(handle, use.range.base_mip, use.range.base_layer);
    }
    return layout(handle, 0, 0);
}

VkImageLayout RecordContext::layout(ResourceHandle handle, uint32_t mip, uint32_t layer) const
{
    const RenderGraph::ResourceRecord& resource = graph_.resources_[handle];
    if (mip >= resource.desc.mips || layer >= resource.desc.layers)
    {
        spdlog::critical("Subresource layout query is out of bounds for '{}' (mip {}, layer {})", resource.name,
                         mip, layer);
        std::abort();
    }
    return resource.states[layer * resource.desc.mips + mip].layout;
}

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
    buffers_.clear();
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
    r.states.resize(static_cast<size_t>(desc.mips) * desc.layers);
    for (ResourceRecord::SubresourceState& state : r.states)
        state.layout = initialLayout;
    resources_.push_back(std::move(r));
    return static_cast<ResourceHandle>(resources_.size() - 1);
}

BufferHandle RenderGraph::find_or_create_buffer(std::string_view name, VkBuffer buffer)
{
    for (size_t i = 0; i < buffers_.size(); ++i)
    {
        if (buffers_[i].buffer == buffer)
            return static_cast<BufferHandle>(i);
    }
    BufferRecord r;
    r.name = name;
    r.buffer = buffer;
    buffers_.push_back(std::move(r));
    return static_cast<BufferHandle>(buffers_.size() - 1);
}

void RenderGraph::record_image_use(uint32_t passIndex, ResourceHandle handle, UsageSpec spec,
                                   ImageSubresourceRange range)
{
    if (handle >= resources_.size())
    {
        spdlog::critical("Render graph pass {} references invalid image handle {}", passIndex, handle);
        std::abort();
    }
    const ResourceRecord& resource = resources_[handle];
    ImageSubresourceRange normalized;
    if (!normalize_subresource_range(range, resource.desc.mips, resource.desc.layers, normalized))
    {
        spdlog::critical("Render graph pass {} uses an invalid subresource range for '{}'", passIndex,
                         resource.name);
        std::abort();
    }
    passes_[passIndex].uses.push_back(Use{false, handle, spec, normalized});
    resources_[handle].used_by.emplace_back(passIndex, spec);
}

void RenderGraph::record_buffer_use(uint32_t passIndex, BufferHandle handle, UsageSpec spec)
{
    passes_[passIndex].uses.push_back(Use{true, handle, spec});
    buffers_[handle].used_by.emplace_back(passIndex, spec);
}

// ---------------------------------------------------------------------------
// Transient memory placement (aliasing)
// ---------------------------------------------------------------------------
//
// Every transient image gets a [first, last] lifetime measured in pass indices.
// Images whose lifetimes do not overlap may share physical memory, so they are
// packed greedily (largest first) into per-frame-in-flight alias heaps. The
// graph is static per frame, so the packing is recomputed each build() and is
// deterministic; pool slots created in earlier frames keep their offsets, and
// slot hits simply verify the schedule has not changed.

namespace
{

    struct PlacedRange
    {
        uint32_t first;
        uint32_t last;
        VkDeviceSize offset;
        VkDeviceSize size;
    };

    VkDeviceSize align_up(VkDeviceSize value, VkDeviceSize alignment)
    {
        return (value + alignment - 1) / alignment * alignment;
    }

} // namespace

void RenderGraph::compute_alias_placement()
{
    // Acquire (or reuse) a pool slot for every transient image, in creation
    // order so the pool's desc-hit bookkeeping stays deterministic.
    std::vector<uint32_t> transients;
    for (size_t i = 0; i < resources_.size(); ++i)
    {
        if (resources_[i].external)
            continue;
        ResourceRecord& r = resources_[i];
        r.pool_slot = pool_.acquire(r.desc, frame_index_);
        transients.push_back(static_cast<uint32_t>(i));
    }
    if (transients.empty())
        return;

    // Exact per-slot requirements (the image objects exist by now).
    std::vector<VkMemoryRequirements> reqs(transients.size());
    std::vector<bool> aliasable(transients.size(), true);
    std::vector<std::pair<uint32_t, uint32_t>> intervals(transients.size());
    for (size_t k = 0; k < transients.size(); ++k)
    {
        uint32_t i = transients[k];
        reqs[k] = pool_.slot_requirements(resources_[i].pool_slot);
        // Images that need dedicated memory, or that cannot legally share a
        // bufferImageGranularity page with the optimal-tiling images packed
        // around them, are excluded from the alias packing.
        aliasable[k] = !pool_.slot_requires_dedicated(resources_[i].pool_slot) &&
            !pool_.slot_needs_isolated_memory(resources_[i].pool_slot);
        uint32_t first = UINT32_MAX;
        uint32_t last = 0;
        for (const auto& [pass, spec] : resources_[i].used_by)
        {
            first = std::min(first, pass);
            last = std::max(last, pass);
        }
        intervals[k] = {first, last};
    }

    // Greedy packing: largest images first, first offset that fits without
    // overlapping (in pass-index time) any already placed range.
    std::vector<uint32_t> order;
    order.reserve(transients.size());
    for (size_t k = 0; k < transients.size(); ++k)
    {
        if (aliasable[k])
            order.push_back(static_cast<uint32_t>(k));
    }
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b)
              { return reqs[a].size > reqs[b].size || (reqs[a].size == reqs[b].size && a < b); });

    std::vector<VkDeviceSize> offsets(transients.size(), 0);
    std::vector<PlacedRange> placed;
    placed.reserve(transients.size());
    VkDeviceSize block_end = 0;

    for (uint32_t k : order)
    {
        VkDeviceSize size = reqs[k].size;
        // Candidate offsets: heap start plus every placed range's end.
        std::vector<VkDeviceSize> candidates = {0};
        for (const PlacedRange& p : placed)
            candidates.push_back(p.offset + p.size);
        std::sort(candidates.begin(), candidates.end());
        candidates.erase(std::unique(candidates.begin(), candidates.end()), candidates.end());

        VkDeviceSize chosen = 0;
        bool found = false;
        for (VkDeviceSize c : candidates)
        {
            VkDeviceSize start = align_up(c, reqs[k].alignment);
            bool ok = true;
            for (const PlacedRange& p : placed)
            {
                bool time_overlap =
                    lifetimes_overlap(intervals[k].first, intervals[k].second, p.first, p.last);
                bool mem_overlap = memory_ranges_overlap(start, size, p.offset, p.size);
                if (time_overlap && mem_overlap)
                {
                    ok = false;
                    break;
                }
            }
            if (ok)
            {
                chosen = start;
                found = true;
                break;
            }
        }
        if (!found)
        {
            // Cannot happen: appending a non-overlapping range at the end is
            // always a valid placement.
            spdlog::critical("Alias placement failed for transient resource");
            std::abort();
        }
        offsets[k] = chosen;
        block_end = std::max(block_end, chosen + size);
        placed.push_back(PlacedRange{intervals[k].first, intervals[k].second, chosen, size});
    }

    VkMemoryRequirements block_requirements{};
    block_requirements.size = block_end;
    block_requirements.alignment = 1;
    block_requirements.memoryTypeBits = UINT32_MAX;
    for (size_t k = 0; k < reqs.size(); ++k)
    {
        if (!aliasable[k])
            continue;
        const VkMemoryRequirements& req = reqs[k];
        block_requirements.alignment = std::max(block_requirements.alignment, req.alignment);
        block_requirements.memoryTypeBits &= req.memoryTypeBits;
    }
    if (block_requirements.memoryTypeBits == 0)
    {
        spdlog::critical("Transient images have no common Vulkan memory type and cannot share one alias heap");
        std::abort();
    }

    // Record temporal hand-offs for every pair that actually shares bytes.
    // These become both graph edges and first-use memory barriers below.
    for (size_t current = 0; current < transients.size(); ++current)
    {
        ResourceRecord& resource = resources_[transients[current]];
        for (size_t previous = 0; previous < transients.size(); ++previous)
        {
            if (previous == current)
                continue;
            if (!aliasable[previous] || !aliasable[current])
                continue;
            if (requires_alias_handoff(intervals[previous].first, intervals[previous].second, offsets[previous],
                                       reqs[previous].size, intervals[current].first, intervals[current].second,
                                       offsets[current], reqs[current].size))
            {
                resource.alias_predecessors.push_back(intervals[previous].second);
            }
        }
        std::sort(resource.alias_predecessors.begin(), resource.alias_predecessors.end());
        resource.alias_predecessors.erase(
            std::unique(resource.alias_predecessors.begin(), resource.alias_predecessors.end()),
            resource.alias_predecessors.end());
    }

    bool schedule_changed = false;
    for (size_t k = 0; k < transients.size(); ++k)
    {
        const uint32_t slot = resources_[transients[k]].pool_slot;
        if (aliasable[k] && pool_.slot_bound(slot) && pool_.slot_offset(slot) != offsets[k])
        {
            schedule_changed = true;
            break;
        }
    }
    if (schedule_changed)
        pool_.reset_frame(frame_index_);

    pool_.prepare_block(frame_index_, block_requirements);

    for (size_t k = 0; k < transients.size(); ++k)
    {
        ResourceRecord& r = resources_[transients[k]];
        if (!pool_.slot_bound(r.pool_slot))
        {
            pool_.bind_slot(r.pool_slot, offsets[k]);
        }
    }

    // Memory (and the views that require it) exist now.
    for (uint32_t i : transients)
    {
        resources_[i].image = pool_.image(resources_[i].pool_slot);
        resources_[i].view = pool_.view(resources_[i].pool_slot);
    }
}

void RenderGraph::compile_dependencies()
{
    std::vector<std::vector<GraphResourceUse>> pass_uses(passes_.size());
    for (uint32_t pass = 0; pass < passes_.size(); ++pass)
    {
        pass_uses[pass].reserve(passes_[pass].uses.size());
        for (const Use& use : passes_[pass].uses)
        {
            if (use.is_buffer)
            {
                pass_uses[pass].push_back({graph_buffer_resource_id(use.index), use.spec.is_write});
                continue;
            }

            for (uint32_t layer = use.range.base_layer; layer < use.range.base_layer + use.range.layer_count;
                 ++layer)
            {
                for (uint32_t mip = use.range.base_mip; mip < use.range.base_mip + use.range.mip_count; ++mip)
                {
                    pass_uses[pass].push_back(
                        {graph_image_subresource_id(use.index, mip, layer), use.spec.is_write});
                }
            }
        }
    }

    // Distinct resources that share bytes still form a dependency even though
    // they never appear in each other's used_by list.
    std::vector<GraphEdge> alias_edges;
    for (const ResourceRecord& r : resources_)
    {
        if (r.alias_predecessors.empty() || r.used_by.empty())
            continue;
        const uint32_t first_use = r.used_by.front().first;
        for (uint32_t predecessor : r.alias_predecessors)
            alias_edges.push_back({predecessor, first_use});
    }

    GraphCompileResult compiled = compile_graph(pass_uses, alias_edges);
    adj_ = std::move(compiled.adjacency);
    indegree_ = std::move(compiled.indegree);
    order_ = std::move(compiled.order);
    if (compiled.has_cycle)
    {
        spdlog::error("Render graph contains a cycle ({} of {} passes ordered)", order_.size(), passes_.size());
        std::abort();
    }
}

std::string RenderGraph::to_dot() const
{
    auto escape = [](std::string_view value)
    {
        std::string result;
        result.reserve(value.size());
        for (char c : value)
        {
            if (c == '"' || c == '\\')
                result.push_back('\\');
            result.push_back(c);
        }
        return result;
    };

    std::ostringstream dot;
    dot << "digraph RenderGraph {\n  rankdir=LR;\n  node [fontname=\"sans-serif\"];\n";
    for (uint32_t pass = 0; pass < passes_.size(); ++pass)
        dot << "  p" << pass << " [shape=box,label=\"" << pass << ": " << escape(passes_[pass].name) << "\"];\n";
    for (uint32_t image = 0; image < resources_.size(); ++image)
        dot << "  i" << image << " [shape=ellipse,label=\"image: " << escape(resources_[image].name) << "\"];\n";
    for (uint32_t buffer = 0; buffer < buffers_.size(); ++buffer)
    {
        const std::string label = buffers_[buffer].name.empty() ? "#" + std::to_string(buffer) : buffers_[buffer].name;
        dot << "  b" << buffer << " [shape=ellipse,label=\"buffer: " << escape(label) << "\"];\n";
    }

    for (uint32_t pass = 0; pass < passes_.size(); ++pass)
    {
        for (const Use& use : passes_[pass].uses)
        {
            const char prefix = use.is_buffer ? 'b' : 'i';
            if (use.spec.is_write)
                dot << "  p" << pass << " -> " << prefix << use.index << " [color=\"#d95f02\"];\n";
            else
                dot << "  " << prefix << use.index << " -> p" << pass << " [color=\"#1b9e77\"];\n";
        }
    }
    for (uint32_t pass = 0; pass < adj_.size(); ++pass)
    {
        for (uint32_t successor : adj_[pass])
            dot << "  p" << pass << " -> p" << successor << " [style=dashed,color=\"#7570b3\"];\n";
    }
    dot << "}\n";
    return dot.str();
}

void RenderGraph::insert_barriers(const PassRecord& pass, VkCommandBuffer cmd)
{
    std::vector<VkImageMemoryBarrier2> image_barriers;
    std::vector<VkBufferMemoryBarrier2> buffer_barriers;
    image_barriers.reserve(pass.uses.size());
    buffer_barriers.reserve(pass.uses.size());

    for (const Use& use : pass.uses)
    {
        if (use.is_buffer)
        {
            BufferRecord& r = buffers_[use.index];
            VkPipelineStageFlags2 src_stage = r.last_stage;
            VkAccessFlags2 src_access = r.last_access;
            bool needs_barrier = false;

            if (r.last_stage == 0 && r.last_access == 0)
            {
                // First touch: nothing to wait for.
            }
            else if (r.last_stage != use.spec.stage || r.last_access != use.spec.access || r.last_was_write ||
                     use.spec.is_write)
            {
                // Layout is irrelevant for buffers; a barrier is required on any
                // stage/access change and whenever a write is involved (WAR/WAW).
                needs_barrier = true;
            }

            if (needs_barrier)
            {
                VkBufferMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2};
                barrier.srcStageMask = src_stage;
                barrier.srcAccessMask = src_access;
                barrier.dstStageMask = use.spec.stage;
                barrier.dstAccessMask = use.spec.access;
                barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                barrier.buffer = r.buffer;
                barrier.offset = 0;
                barrier.size = VK_WHOLE_SIZE;
                buffer_barriers.push_back(barrier);
            }

            r.last_stage = use.spec.stage;
            r.last_access = use.spec.access;
            r.last_was_write = use.spec.is_write;
        }
        else
        {
            ResourceRecord& r = resources_[use.index];
            for (uint32_t layer = use.range.base_layer; layer < use.range.base_layer + use.range.layer_count;
                 ++layer)
            {
                for (uint32_t mip = use.range.base_mip; mip < use.range.base_mip + use.range.mip_count; ++mip)
                {
                    ResourceRecord::SubresourceState& state = r.states[layer * r.desc.mips + mip];
                    VkPipelineStageFlags2 src_stage = state.last_stage;
                    VkAccessFlags2 src_access = state.last_access;
                    VkImageLayout old_layout = state.layout;
                    bool needs_barrier = false;

                    if (state.layout == VK_IMAGE_LAYOUT_UNDEFINED)
                    {
                        // A first touch normally only needs a layout transition. If
                        // this range was occupied by an earlier transient, Vulkan also
                        // requires a memory dependency between the alias lifetimes.
                        if (!r.alias_predecessors.empty())
                        {
                            src_stage = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
                            src_access = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
                        }
                        else
                        {
                            src_stage = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
                            src_access = 0;
                        }
                        old_layout = VK_IMAGE_LAYOUT_UNDEFINED;
                        needs_barrier = true;
                    }
                    else if (state.layout != use.spec.layout || state.last_access != use.spec.access ||
                             state.last_was_write || use.spec.is_write)
                    {
                        // Barrier on any layout/access change and on every write so that
                        // write->write and read->write hazards are synchronized.
                        needs_barrier = true;
                    }

                    if (needs_barrier)
                    {
                        VkImageMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
                        barrier.srcStageMask = src_stage;
                        barrier.srcAccessMask = src_access;
                        barrier.dstStageMask = use.spec.stage;
                        barrier.dstAccessMask = use.spec.access;
                        barrier.oldLayout = old_layout;
                        barrier.newLayout = use.spec.layout;
                        barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                        barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                        barrier.image = r.image;
                        barrier.subresourceRange = {image_aspect(r.desc.format), mip, 1, layer, 1};
                        image_barriers.push_back(barrier);
                    }

                    state.layout = use.spec.layout;
                    state.last_stage = use.spec.stage;
                    state.last_access = use.spec.access;
                    state.last_was_write = use.spec.is_write;
                }
            }
        }
    }

    if (!image_barriers.empty() || !buffer_barriers.empty())
    {
        VkDependencyInfo dependency_info{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dependency_info.imageMemoryBarrierCount = static_cast<uint32_t>(image_barriers.size());
        dependency_info.pImageMemoryBarriers = image_barriers.data();
        dependency_info.bufferMemoryBarrierCount = static_cast<uint32_t>(buffer_barriers.size());
        dependency_info.pBufferMemoryBarriers = buffer_barriers.data();
        vkCmdPipelineBarrier2(cmd, &dependency_info);
    }
}

void RenderGraph::insert_present_barrier(VkCommandBuffer cmd, ResourceHandle handle)
{
    ResourceRecord& r = resources_[handle];
    ResourceRecord::SubresourceState& state = r.states[0];

    VkImageMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    barrier.srcStageMask = state.last_stage;
    barrier.srcAccessMask = state.last_access;
    barrier.dstStageMask = VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT;
    barrier.dstAccessMask = 0;
    barrier.oldLayout = state.layout;
    barrier.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = r.image;
    barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};

    VkDependencyInfo dependency_info{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dependency_info.imageMemoryBarrierCount = 1;
    dependency_info.pImageMemoryBarriers = &barrier;
    vkCmdPipelineBarrier2(cmd, &dependency_info);

    state.layout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
}

void RenderGraph::build()
{
    for (uint32_t i = 0; i < passes_.size(); ++i)
    {
        ResourceBuilder builder(*this, i);
        passes_[i].declare(builder);
    }
    compute_alias_placement();
}

void RenderGraph::set_timestamp_pool(VkQueryPool pool, uint32_t baseOffset)
{
    timestamp_pool_ = pool;
    timestamp_base_ = baseOffset;
}

void RenderGraph::execute(VkCommandBuffer cmd, ResourceHandle presentResource)
{
    // 1. Derive the dependency DAG and sort it.
    compile_dependencies();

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
