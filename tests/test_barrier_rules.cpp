// Barrier-decision tests. These cover the logic that used to live inside
// RenderGraph::insert_barriers() and had no coverage at all: whether a use needs a
// barrier, against which state it orders, and how the tracked state advances. A
// regression here is a synchronization bug that validation reports as a hazard at
// runtime, which is a slow and indirect way to find it.

#include "graph/barrier_rules.hpp"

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

namespace
{

const UsageSpec k_color_write = usage_spec(ResourceUsage::ColorWrite);
const UsageSpec k_shader_read = usage_spec(ResourceUsage::ShaderRead);

} // namespace

// A first touch has undefined contents, so only the layout transition is required
// and it must order from the top of the pipe.
static void test_first_touch_needs_layout_transition_only()
{
    ImageState state;
    const ImageBarrierDecision d = decide_image_barrier(state, k_color_write, false);
    CHECK(d.needed);
    CHECK(d.old_layout == VK_IMAGE_LAYOUT_UNDEFINED);
    CHECK(d.src_stage == VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT);
    CHECK(d.src_access == 0);
}

// An alias handoff is not a plain first touch: the previous lifetime wrote to the
// same memory, so the dependency has to cover all prior commands and both read and
// write access.
static void test_first_touch_with_alias_predecessor_orders_against_everything()
{
    ImageState state;
    const ImageBarrierDecision d = decide_image_barrier(state, k_color_write, true);
    CHECK(d.needed);
    CHECK(d.src_stage == VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
    CHECK((d.src_access & VK_ACCESS_2_MEMORY_WRITE_BIT) != 0);
    CHECK((d.src_access & VK_ACCESS_2_MEMORY_READ_BIT) != 0);
}

// A layout change needs a barrier even when nothing wrote and the access masks
// happen to match.
static void test_layout_change_needs_barrier()
{
    ImageState state;
    apply_image_use(state, k_shader_read); // SHADER_READ_ONLY_OPTIMAL
    UsageSpec depth_read = usage_spec(ResourceUsage::DepthRead);
    const ImageBarrierDecision d = decide_image_barrier(state, depth_read, false);
    CHECK(d.needed);
    CHECK(d.old_layout == k_shader_read.layout);
    CHECK(d.src_stage == k_shader_read.stage);
    CHECK(d.src_access == k_shader_read.access);
}

// read -> read with identical layout, stage and access is the one case that must
// stay barrier-free, otherwise every additional reader costs a pipeline stall.
static void test_identical_read_needs_no_barrier()
{
    ImageState state;
    apply_image_use(state, k_shader_read);
    const ImageBarrierDecision d = decide_image_barrier(state, k_shader_read, false);
    CHECK(!d.needed);
}

// read -> write is a WAR hazard: the write must wait for the readers.
static void test_read_then_write_needs_barrier()
{
    ImageState state;
    apply_image_use(state, k_shader_read);
    const ImageBarrierDecision d = decide_image_barrier(state, k_color_write, false);
    CHECK(d.needed);
    CHECK(d.src_stage == k_shader_read.stage);
    CHECK(d.src_access == k_shader_read.access);
}

// write -> write (two passes rendering into the same target) must be ordered even
// though layout, stage and access are identical.
static void test_write_then_write_needs_barrier()
{
    ImageState state;
    apply_image_use(state, k_color_write);
    const ImageBarrierDecision d = decide_image_barrier(state, k_color_write, false);
    CHECK(d.needed);
    CHECK(d.src_stage == k_color_write.stage);
    CHECK(d.src_access == k_color_write.access);
}

// write -> read needs the write to be visible to the reader.
static void test_write_then_read_needs_barrier()
{
    ImageState state;
    apply_image_use(state, k_color_write);
    const ImageBarrierDecision d = decide_image_barrier(state, k_shader_read, false);
    CHECK(d.needed);
    CHECK(d.src_access == k_color_write.access);
}

// apply_image_use is what the second pass of a frame sees; it must record the
// layout, the access and that the use was a write.
static void test_state_advances_after_a_use()
{
    ImageState state;
    apply_image_use(state, k_shader_read);
    CHECK(state.layout == k_shader_read.layout);
    CHECK(state.stage == k_shader_read.stage);
    CHECK(state.access == k_shader_read.access);
    CHECK(!state.was_write);

    apply_image_use(state, k_color_write);
    CHECK(state.layout == k_color_write.layout);
    CHECK(state.was_write);

    // With the state now holding a write, the next identical read must still be
    // barred (it is a read-after-write).
    const ImageBarrierDecision d = decide_image_barrier(state, k_color_write, false);
    CHECK(d.needed);
}

// Buffers have no layout, so the decision is stage/access plus the write flags.
static void test_buffer_first_touch_and_steady_state()
{
    const UsageSpec storage_read = usage_spec_buffer(BufferUsage::StorageRead);
    const UsageSpec storage_write = usage_spec_buffer(BufferUsage::StorageWrite);
    const UsageSpec indirect_read = usage_spec_buffer(BufferUsage::IndirectRead);

    BufferState state;
    CHECK(!decide_buffer_barrier(state, storage_write)); // first touch: nothing to order against

    apply_buffer_use(state, storage_read);
    CHECK(!decide_buffer_barrier(state, storage_read)); // read -> read, identical

    // StorageRead is deliberately wide (all graphics + compute) so that a chain of
    // readers across passes needs no barrier; changing to IndirectRead must still
    // be detected.
    CHECK(decide_buffer_barrier(state, indirect_read));

    apply_buffer_use(state, storage_write);
    CHECK(decide_buffer_barrier(state, storage_write)); // write -> write
    CHECK(decide_buffer_barrier(state, storage_read));  // write -> read
}

int main()
{
    test_first_touch_needs_layout_transition_only();
    test_first_touch_with_alias_predecessor_orders_against_everything();
    test_layout_change_needs_barrier();
    test_identical_read_needs_no_barrier();
    test_read_then_write_needs_barrier();
    test_write_then_write_needs_barrier();
    test_write_then_read_needs_barrier();
    test_state_advances_after_a_use();
    test_buffer_first_touch_and_steady_state();

    if (failures == 0)
    {
        std::printf("All barrier rule tests passed\n");
        return 0;
    }
    std::printf("%d test check(s) failed\n", failures);
    return 1;
}
