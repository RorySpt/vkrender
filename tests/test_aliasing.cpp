// Unit tests for the pure alias-lifetime predicates (no GPU/Vulkan required).
#include "graph/aliasing.hpp"
#include "rhi/frame_reuse.hpp"

#include <cstdio>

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

static void test_lifetime_overlap()
{
    CHECK(lifetimes_overlap(0, 0, 0, 0));
    CHECK(lifetimes_overlap(0, 2, 2, 4));
    CHECK(!lifetimes_overlap(0, 1, 2, 3));
    CHECK(!lifetimes_overlap(5, 7, 1, 4));
}

static void test_memory_overlap()
{
    CHECK(memory_ranges_overlap(0, 64, 32, 64));
    CHECK(memory_ranges_overlap(32, 64, 0, 64));
    CHECK(!memory_ranges_overlap(0, 64, 64, 64));
    CHECK(!memory_ranges_overlap(128, 32, 0, 64));
}

static void test_alias_handoff()
{
    CHECK(requires_alias_handoff(0, 1, 0, 128, 2, 3, 64, 128));
    CHECK(!requires_alias_handoff(0, 2, 0, 128, 2, 3, 64, 128)); // lifetimes overlap at pass 2
    CHECK(!requires_alias_handoff(0, 1, 0, 64, 2, 3, 64, 64));   // adjacent memory ranges
    CHECK(!requires_alias_handoff(2, 3, 0, 128, 0, 1, 64, 128)); // wrong temporal direction
}

static void test_frame_reuse()
{
    CHECK(frame_slot_reusable(0, 0, 2, 2));
    CHECK(frame_slot_reusable(1, 1, 3, 2));
    CHECK(!frame_slot_reusable(0, 0, 1, 2)); // wrong parity and still in flight
    CHECK(!frame_slot_reusable(1, 3, 1, 2)); // counter underflow is rejected
    CHECK(!frame_slot_reusable(0, 0, 2, 0));
}

int main()
{
    test_lifetime_overlap();
    test_memory_overlap();
    test_alias_handoff();
    test_frame_reuse();

    if (failures == 0)
    {
        std::printf("All aliasing tests passed\n");
        return 0;
    }
    std::printf("%d test check(s) failed\n", failures);
    return 1;
}
