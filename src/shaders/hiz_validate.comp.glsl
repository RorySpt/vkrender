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
// camera did -- so the counters separate the two: [8] counts every re-test that says
// "visible now", [9] counts only the ones whose transform is unchanged from the previous
// frame. With a still camera, [9] is the number that has to be zero.

#extension GL_EXT_nonuniform_qualifier : require

layout(local_size_x = 64) in;

#include "scene_types.glsl"

layout(set = 0, binding = 0) readonly buffer ObjectBuffer { ObjectData objects[]; };
layout(set = 0, binding = 1) readonly buffer MeshBuffer { MeshData meshes[]; };
layout(set = 0, binding = 7) buffer StatsBuffer { uint cullStats[]; };
layout(set = 0, binding = 8) readonly buffer CullViewBuffer { CullViewData views[]; };

layout(set = 1, binding = 0) uniform sampler2D hiz;
// Storage slots the cull pass rejected, in the order it rejected them. The count is
// cullStats[6], which the same atomicAdd produced.
layout(set = 1, binding = 1) readonly buffer RejectBuffer { uint rejected[]; };

layout(push_constant, std430) uniform HiZValidatePC {
    int view_index;
    float proj_scale; // largest axis scale of the projection, for the screen radius bound
    float near_plane;
    float bias_ratio;
} pc;

#include "hiz_common.glsl"

void main()
{
    const uint i = gl_GlobalInvocationID.x;
    const uint rejected_count = cullStats[6];
    if (i >= rejected_count)
    {
        return;
    }

    const uint slot = rejected[i];
    const ObjectData obj = objects[slot];
    const MeshData mesh = meshes[obj.mesh_id];
    const CullViewData view = views[pc.view_index];
    // The denominator of the false-reject rate: how many decisions were re-tested. This
    // whole shader only runs when the check was asked for, so there is nothing to gate.
    atomicAdd(cullStats[7], 1u);

    // Two re-tests, because they fail for different reasons. The first repeats the cull's
    // own query -- both frames' footprints, both frames' matrices -- against this frame's
    // pyramid: a failure here means the pyramid itself moved under the decision, which is
    // the temporal half of the technique. The second tests only the current footprint: a
    // failure here with the first succeeding means the conservative union of footprints
    // reached geometry the instance does not occupy, which is the spatial half.
    const HiZQuery as_cull = hiz_query(view.view_proj, view.prev_view_proj, obj.prev_model, mesh.bounds.xyz,
                                       obj.bounds.xyz, obj.bounds.w, pc.proj_scale, pc.near_plane, view.viewport.xy);
    const HiZQuery current = hiz_query(view.view_proj, view.view_proj, obj.model, mesh.bounds.xyz, obj.bounds.xyz,
                                       obj.bounds.w, pc.proj_scale, pc.near_plane, view.viewport.xy);
    if (hiz_occluded(hiz, as_cull, pc.bias_ratio))
    {
        return; // still fully occluded under the cull's own query: nothing to report
    }
    atomicAdd(cullStats[8], 1u);
    if (hiz_occluded(hiz, current, pc.bias_ratio))
    {
        return; // fine under its own footprint: the union was the difference
    }

    atomicAdd(cullStats[9], 1u);
}
