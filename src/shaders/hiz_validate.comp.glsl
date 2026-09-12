#version 450

// Re-tests this frame's Hi-Z rejections against this frame's own pyramid.
//
// The cull pass decides with the depth of the frame before it, because the current frame's
// depth does not exist yet. That is the whole point of the technique and also its only
// failure mode, so every rejection is checked afterwards against what the current frame
// actually rendered: an instance the cull removed whose current footprint is *not*
// completely covered by nearer geometry was removed wrongly. The check runs after the
// Hi-Z build in the same frame, so it reads a pyramid made from the very depth buffer the
// instance should have been drawn into.
//
// It uses the same test as the cull pass (hiz_common.glsl) with the current frame's
// matrices, so it cannot agree with the rejection by sharing a mistake: it shares the
// code and disagrees by construction when the input frame differs.
//
// A rejection can be "wrong" here for a legitimate reason -- the instance moved, or the
// camera did, or the frame the decision was made from has been replaced by one where a
// *moving* occluder is no longer in the way -- so the counters separate them: [8] counts
// every re-test that says "visible now", [9] counts only the ones whose transform is
// unchanged from the previous frame *and* whose own current footprint is not covered
// either. With a still camera and a still scene, [9] is the number that has to be zero,
// and a nonzero [9] has no explanation left.
//
// One dispatch per cull view, each against that view's own pyramid and its own segment of
// the reject list. The cascades need this as much as the camera does: a caster wrongly
// dropped from a shadow map does not show up as a missing object but as light leaking
// through the geometry it should have shadowed.

#extension GL_EXT_nonuniform_qualifier : require

layout(local_size_x = 64) in;

#include "scene_types.glsl"

layout(set = 0, binding = 0) readonly buffer ObjectBuffer { ObjectData objects[]; };
layout(set = 0, binding = 1) readonly buffer MeshBuffer { MeshData meshes[]; };
layout(set = 0, binding = 7) buffer StatsBuffer { uint cullStats[]; };
layout(set = 0, binding = 8) readonly buffer CullViewBuffer { CullViewData views[]; };

layout(set = 1, binding = 0) uniform sampler2D hiz;
// Storage slots the cull pass rejected for this view, in the order it rejected them. The
// count is cullStats[stats_base + 6], which the same atomicAdd produced.
layout(set = 1, binding = 1) readonly buffer RejectBuffer { uint rejected[]; };

layout(push_constant, std430) uniform HiZValidatePC {
    int view_index;
    float near_plane;
    float bias_ratio;
    uint stats_base;  // first counter of this view's block, in cullStats
    uint reject_base; // first slot of this view's reject segment
} pc;

#include "hiz_common.glsl"

void main()
{
    const uint i = gl_GlobalInvocationID.x;
    const uint rejected_count = cullStats[pc.stats_base + 6u];
    if (i >= rejected_count)
    {
        return;
    }

    const uint slot = rejected[pc.reject_base + i];
    const ObjectData obj = objects[slot];
    const MeshData mesh = meshes[obj.mesh_id];
    const CullViewData view = views[pc.view_index];
    // The denominator of the false-reject rate: how many decisions were re-tested. This
    // whole shader only runs when the check was asked for, so there is nothing to gate.
    atomicAdd(cullStats[pc.stats_base + 7u], 1u);

    // Two re-tests, because they fail for different reasons. The first repeats the cull's
    // own query -- both frames' footprints, both frames' matrices -- against this frame's
    // pyramid: a failure here means the pyramid itself moved under the decision, which is
    // the temporal half of the technique. The second tests only the current footprint: a
    // failure here with the first succeeding means the conservative union of footprints
    // reached geometry the instance does not occupy, which is the spatial half.
    const HiZQuery as_cull = hiz_query(view.view_proj, view.prev_view_proj, view.proj, obj.prev_model,
                                       mesh.bounds.xyz, obj.bounds.xyz, obj.bounds.w, pc.near_plane, view.viewport.xy);
    const HiZQuery current = hiz_query(view.view_proj, view.view_proj, view.proj, obj.model, mesh.bounds.xyz,
                                       obj.bounds.xyz, obj.bounds.w, pc.near_plane, view.viewport.xy);
    if (hiz_occluded(hiz, as_cull, pc.bias_ratio))
    {
        return; // still fully occluded under the cull's own query: nothing to report
    }
    atomicAdd(cullStats[pc.stats_base + 8u], 1u);

    // [9] is the subset that has no innocent explanation: the instance stood exactly where
    // the decision put it (so motion cannot account for the disagreement) and even its own
    // current footprint is not covered (so the union rectangle cannot either). This is the
    // counter that has to be zero for a still scene, and it is the one the docs quote: an
    // instance that neither moved nor was mis-bounded, rejected by a frame that disagrees.
    if (obj.model != obj.prev_model)
    {
        return;
    }
    if (hiz_occluded(hiz, current, pc.bias_ratio))
    {
        return; // fine under its own footprint: the union was the difference
    }

    atomicAdd(cullStats[pc.stats_base + 9u], 1u);
}
