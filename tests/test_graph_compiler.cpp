#include "graph/graph_compiler.hpp"

#include <cstdio>
#include <initializer_list>
#include <vector>

using namespace vkengine;

static int failures = 0;

#define CHECK(cond)                                                                                                    \
    do                                                                                                                 \
    {                                                                                                                  \
        if (!(cond))                                                                                                   \
        {                                                                                                              \
            ++failures;                                                                                                \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                                                \
        }                                                                                                              \
    } while (0)

static bool equals(const std::vector<uint32_t>& actual, std::initializer_list<uint32_t> expected)
{
    return actual == std::vector<uint32_t>(expected);
}

static void test_independent_and_read_only_passes()
{
    const GraphCompileResult independent = compile_graph({{{1, false}}, {{2, true}}, {}});
    CHECK(!independent.has_cycle);
    CHECK(equals(independent.order, {0, 1, 2}));
    CHECK(independent.adjacency[0].empty());
    CHECK(independent.adjacency[1].empty());

    const GraphCompileResult read_only = compile_graph({{{7, false}}, {{7, false}}});
    CHECK(!read_only.has_cycle);
    CHECK(read_only.adjacency[0].empty());
    CHECK(read_only.adjacency[1].empty());
}

static void test_raw_war_and_waw()
{
    const GraphCompileResult raw = compile_graph({{{1, true}}, {{1, false}}});
    CHECK(equals(raw.adjacency[0], {1}));

    const GraphCompileResult war = compile_graph({{{1, false}}, {{1, true}}});
    CHECK(equals(war.adjacency[0], {1}));

    const GraphCompileResult waw = compile_graph({{{1, true}}, {{1, true}}});
    CHECK(equals(waw.adjacency[0], {1}));

    const GraphCompileResult readers_then_writer =
        compile_graph({{{1, false}}, {{1, false}}, {{1, true}}});
    CHECK(equals(readers_then_writer.adjacency[0], {2}));
    CHECK(equals(readers_then_writer.adjacency[1], {2}));
}

static void test_duplicate_uses_are_folded()
{
    const GraphCompileResult graph =
        compile_graph({{{4, true}}, {{4, false}, {4, false}, {4, true}}, {{4, false}}});
    CHECK(equals(graph.adjacency[0], {1}));
    CHECK(equals(graph.adjacency[1], {2}));
    CHECK(graph.indegree[1] == 1);
    CHECK(graph.indegree[2] == 1);
}

static void test_extra_edges_and_stable_order()
{
    const GraphCompileResult graph = compile_graph({{}, {}, {}, {}}, {{2, 0}, {2, 0}, {3, 1}});
    CHECK(!graph.has_cycle);
    CHECK(equals(graph.adjacency[2], {0}));
    CHECK(equals(graph.adjacency[3], {1}));
    CHECK(equals(graph.order, {2, 0, 3, 1}));
}

static void test_image_subresources_are_independent()
{
    const uint64_t mip0 = graph_image_subresource_id(3, 0, 0);
    const uint64_t mip1 = graph_image_subresource_id(3, 1, 0);
    const GraphCompileResult graph = compile_graph({{{mip0, true}}, {{mip1, false}}, {{mip0, false}}});
    CHECK(graph.adjacency[0].size() == 1);
    CHECK(equals(graph.adjacency[0], {2}));
    CHECK(graph.adjacency[1].empty());
    CHECK(graph_buffer_resource_id(3) != mip0);
}

static void test_cycle_detection()
{
    const GraphCompileResult graph = compile_graph({{{9, true}}, {{9, false}}}, {{1, 0}});
    CHECK(graph.has_cycle);
    CHECK(graph.order.empty());
}

int main()
{
    test_independent_and_read_only_passes();
    test_raw_war_and_waw();
    test_duplicate_uses_are_folded();
    test_extra_edges_and_stable_order();
    test_image_subresources_are_independent();
    test_cycle_detection();

    if (failures == 0)
    {
        std::printf("All graph compiler tests passed\n");
        return 0;
    }
    std::printf("%d test check(s) failed\n", failures);
    return 1;
}
