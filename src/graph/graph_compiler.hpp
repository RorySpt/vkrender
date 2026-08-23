#pragma once

#include <algorithm>
#include <cstdint>
#include <functional>
#include <queue>
#include <unordered_map>
#include <vector>

namespace vkengine
{

// Backend-independent input for dependency compilation. Resources only need a
// stable identity; images and buffers may share the same compiler.
struct GraphResourceUse
{
    uint64_t resource = 0;
    bool write = false;
};

struct GraphEdge
{
    uint32_t from = 0;
    uint32_t to = 0;
};

struct GraphCompileResult
{
    std::vector<std::vector<uint32_t>> adjacency;
    std::vector<uint32_t> indegree;
    std::vector<uint32_t> order;
    bool has_cycle = false;
};

inline constexpr uint64_t graph_image_subresource_id(uint32_t image, uint32_t mip, uint32_t layer)
{
    return (static_cast<uint64_t>(image) << 32) | (static_cast<uint64_t>(layer) << 16) | mip;
}

inline constexpr uint64_t graph_buffer_resource_id(uint32_t buffer)
{
    return (uint64_t{1} << 63) | buffer;
}

// Derives the minimal ordering required by resource hazards, then performs a
// stable topological sort. Uses of one resource in a pass are folded together;
// a write dominates reads in that same pass.
inline GraphCompileResult compile_graph(const std::vector<std::vector<GraphResourceUse>>& pass_uses,
                                        const std::vector<GraphEdge>& extra_edges = {})
{
    GraphCompileResult result;
    const uint32_t pass_count = static_cast<uint32_t>(pass_uses.size());
    result.adjacency.resize(pass_count);
    result.indegree.assign(pass_count, 0);

    auto add_edge = [&result, pass_count](uint32_t from, uint32_t to)
    {
        if (from >= pass_count || to >= pass_count)
            return;
        std::vector<uint32_t>& successors = result.adjacency[from];
        if (std::find(successors.begin(), successors.end(), to) == successors.end())
        {
            successors.push_back(to);
            ++result.indegree[to];
        }
    };

    struct ResourceState
    {
        uint32_t last_writer = UINT32_MAX;
        std::vector<uint32_t> readers;
    };
    std::unordered_map<uint64_t, ResourceState> states;

    for (uint32_t pass = 0; pass < pass_count; ++pass)
    {
        std::unordered_map<uint64_t, bool> normalized_uses;
        for (const GraphResourceUse& use : pass_uses[pass])
            normalized_uses[use.resource] = normalized_uses[use.resource] || use.write;

        for (const auto& [resource, write] : normalized_uses)
        {
            ResourceState& state = states[resource];
            if (state.last_writer != UINT32_MAX)
                add_edge(state.last_writer, pass); // RAW or WAW

            if (write)
            {
                for (uint32_t reader : state.readers)
                    add_edge(reader, pass); // WAR
                state.readers.clear();
                state.last_writer = pass;
            }
            else
            {
                state.readers.push_back(pass);
            }
        }
    }

    for (const GraphEdge& edge : extra_edges)
        add_edge(edge.from, edge.to);

    for (std::vector<uint32_t>& successors : result.adjacency)
        std::sort(successors.begin(), successors.end());

    std::vector<uint32_t> remaining_indegree = result.indegree;
    std::priority_queue<uint32_t, std::vector<uint32_t>, std::greater<uint32_t>> ready;
    for (uint32_t pass = 0; pass < pass_count; ++pass)
    {
        if (remaining_indegree[pass] == 0)
            ready.push(pass);
    }

    result.order.reserve(pass_count);
    while (!ready.empty())
    {
        const uint32_t pass = ready.top();
        ready.pop();
        result.order.push_back(pass);
        for (uint32_t successor : result.adjacency[pass])
        {
            if (--remaining_indegree[successor] == 0)
                ready.push(successor);
        }
    }
    result.has_cycle = result.order.size() != pass_count;
    return result;
}

} // namespace vkengine
