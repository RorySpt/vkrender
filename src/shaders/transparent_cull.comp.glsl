#version 450

// Applies the camera's occlusion decisions to the transparent draw list.
//
// The list is built on the CPU: every instance with color.a < 1, sorted back to front against
// the current eye, because alpha blending only composes correctly in that order. That is also
// why the cull pass cannot handle these instances the way it handles the opaque ones -- the
// opaque list is compacted with an atomic counter, which produces whatever order the atomics
// happened to run in, and for a blended list that order *is* the result.
//
// So this pass does not compact anything. It walks the list in place and, for the entries a
// decision proved hidden, sets instanceCount to zero: an indirect command with no instances
// draws nothing, the surviving entries keep their positions, and the order the CPU established
// is untouched. No prefix sum, no second buffer, and the draw call downstream is unchanged.
//
// The decision applied here is the camera view's, made by the *previous* frame against its own
// depth, and it is applied under the same containment rule the opaque path uses: the instance
// must still be inside the sphere the decision was proved about. Anything else -- a decision
// about another view, a stale decision, an instance that moved out of its certified region --
// leaves the entry alone and the instance is drawn.
//
// One thing this cannot do: an instance whose rectangle does not intersect the viewport has no
// valid query and is therefore never decided, so the transparent list keeps its off-screen
// entries. That is a frustum question, and on this list it is the CPU's list to filter.

layout(local_size_x = 64) in;

#include "scene_types.glsl"

layout(set = 0, binding = 0) readonly buffer ObjectBuffer { ObjectData objects[]; };
layout(set = 0, binding = 7) buffer StatsBuffer { uint cullStats[]; };

// One set per frame in flight: this slot's transparent list (read and written) and the
// decisions the previous frame with this slot left for it.
layout(set = 1, binding = 0) buffer TransparentBuffer { DrawCommand commands[]; };
layout(set = 1, binding = 1) readonly buffer DecisionBuffer { HizDecision decisions[]; };

layout(push_constant, std430) uniform TransparentCullPC {
    uint count;      // entries in the list this frame
    uint stats_base; // first counter of the camera view's block, or 0xffffffff when collecting none
    uint use_hiz;    // 0 = leave the list alone, 1 = apply the decision, 2 = count but keep drawing
    uint pad;
} pc;

void main() {
    const uint i = gl_GlobalInvocationID.x;
    if (i >= pc.count || pc.use_hiz == 0u) {
        return;
    }

    const DrawCommand command = commands[i];
    // firstInstance is the storage slot of the instance this entry draws; the CPU writes the
    // same index the vertex shader will read the transform from.
    const ObjectData obj = objects[command.firstInstance];
    const HizDecision decision = decisions[command.firstInstance];
    if ((decision.bits.x & (1u << kCameraCullView)) == 0u) {
        return;
    }

    // The same containment test the opaque path applies, for the same reason: the decision is
    // a statement about a region, and it transfers to the instance while the instance is still
    // inside that region. `objects[...].bounds` is the world sphere the CPU computed for this
    // frame, so a moving instance fails this test exactly when it has left the certified sphere.
    const float drift = distance(obj.bounds.xyz, decision.sphere.xyz);
    if (drift + obj.bounds.w > decision.sphere.w) {
        return; // it left the region it was certified in: draw it
    }

    if (pc.stats_base != 0xffffffffu) {
        // [10] of the camera view's block: transparent entries a decision emptied this frame.
        atomicAdd(cullStats[pc.stats_base + 10u], 1u);
    }
    // Mode 2 counts without applying, which is how the cost of the decision is measured apart
    // from the drawing it saves.
    if (pc.use_hiz == 1u) {
        commands[i].instanceCount = 0u;
    }
}
