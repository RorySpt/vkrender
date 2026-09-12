#version 450

// Decides, once per instance and cull view, whether the instance is completely hidden --
// from the depth buffer this frame has just finished rendering.
//
// This is the whole of the occlusion test: it runs at the end of the frame, against the
// frame's own depth, with the frame's own matrices. The cull pass of the next frame to use
// this frame slot reads the bits and drops what was decided about. Moving the test to the
// end of the frame is what makes it a proof instead of a prediction:
//
//   * the pyramid it reads was built from the depth this frame produced, so the screen
//     rectangle it computes and the texels it compares against are in the same space;
//   * an instance that was drawn this frame has its own pixels in that depth, and its own
//     front is farther than its nearest point, so the test cannot reject it -- visible
//     instances are kept by construction, every frame, which is what removes the flicker
//     that came from testing a frame's depth against a decision that had thinned it;
//   * a rejection here means every depth pixel under the rectangle is nearer than the
//     instance's nearest point, i.e. drawing the instance would not have changed a single
//     depth value. That is a statement about the buffer it was decided from -- the cull pass
//     applies it one frame later, and the certified region written alongside the bits is
//     what keeps that application honest.
//
// The cost is the timing of the decision: it is one frame old when applied, so an instance
// that moves out from behind its occluder in that frame would be dropped for one frame. The
// certified region closes that hole for instances (the cull pass drops the bit when the
// instance is no longer inside the sphere the decision was proved about, and draws it
// instead), which leaves camera motion as the remaining approximation -- see
// docs/scene_architecture.md stages 7 and 8 for what it measures.

layout(local_size_x = 64) in;

#include "scene_types.glsl"

layout(set = 0, binding = 0) readonly buffer ObjectBuffer { ObjectData objects[]; };
layout(set = 0, binding = 1) readonly buffer MeshBuffer { MeshData meshes[]; };
layout(set = 0, binding = 7) buffer StatsBuffer { uint cullStats[]; };
layout(set = 0, binding = 8) readonly buffer CullViewBuffer { CullViewData views[]; };

// One pyramid per cull view: the camera's from its depth, each cascade's from its shadow map
// layer. Bound as an array because one dispatch walks every view, and indexed by a loop
// counter -- a dynamically uniform index, so an array of samplers is what this needs.
layout(set = 1, binding = 0) uniform sampler2D view_hiz[kCullViewCount];
// This frame's decisions, for the next frame that uses this slot to apply.
layout(set = 1, binding = 1) writeonly buffer DecisionBuffer { HizDecision decisions[]; };

layout(push_constant, std430) uniform HiZDecidePC {
    int view_count;     // how many views this frame has (1 + cascades rendered)
    int view_mask;      // bit v set = view v takes part (cascades can be switched off)
    float near_plane;   // the camera's near plane, for the perspective radius bound
    uint stats_base;    // first counter of view 0's block in cullStats
    uint stats_stride;  // counters per view block (= kCullStatCount on the CPU side)
    float motion_margin; // sphere growth per unit of observed displacement (2.0 by default)
} pc;

#include "hiz_common.glsl"

void main()
{
    const uint i = gl_GlobalInvocationID.x;
    const ObjectData obj = objects[i];
    const MeshData mesh = meshes[obj.mesh_id];

    // Transparent objects are drawn by the transparent pass, so they are not part of the
    // opaque draw list this decides about -- but they are drawn, and the same test answers
    // the same question about them: if every depth texel under their rectangle is nearer
    // than their nearest point, blending them in cannot change a pixel. They are therefore
    // decided too, and only for the camera view, because that is the only view the
    // transparent list is drawn in; a cascade bit for them would be a proof nothing reads.
    //
    // Note what is *not* claimed for them: an opaque instance's own pixels are in the depth
    // buffer, which is why drawing it can never be rejected. A transparent instance writes no
    // depth, so that argument does not apply -- what covers it is that the buffer it is tested
    // against is this frame's and its own contribution is not in it.
    const bool opaque = obj.color.a >= 1.0;

    // What the certificate covers. The instance is certified at a slightly larger radius than
    // it has, by a multiple of how far it moved since the previous frame: the decision is
    // applied one frame later, and by then the instance may be another *motion* along. A
    // multiple rather than the exact displacement because a constant-speed mover lands
    // exactly on the boundary and any jitter puts it outside; twice the observed step leaves
    // room for the step to double. (pc.motion_margin, 2.0 unless the diagnostic overrides it:
    // at 0 the certificate covers the instance's current sphere only, which is how the cull
    // pass's "left the region" branch is exercised rather than merely written.)
    //
    // The price falls on the other side and is real: a larger sphere is a larger screen
    // rectangle, and a larger rectangle is harder to prove fully covered. An instance that
    // moves a lot relative to its own size is therefore less likely to be culled -- which is
    // the honest version of what the previous, exact-transform guard did by refusing to cull
    // moving instances at all.
    const vec3 centre = obj.bounds.xyz;
    const vec3 previous_centre = (obj.prev_model * vec4(mesh.bounds.xyz, 1.0)).xyz;
    const float motion = length(centre - previous_centre);
    const float certified_radius = obj.bounds.w + pc.motion_margin * motion;

    uint bits = 0u;
    for (int view = 0; view < pc.view_count; ++view)
    {
        if ((pc.view_mask & (1 << view)) == 0)
        {
            continue;
        }
        if (!opaque && view != kCameraCullView)
        {
            continue; // the transparent list is camera-only; see above
        }
        const CullViewData view_data = views[view];
        // One frame, one matrix: the query covers the instance where it is now, in the space
        // the pyramid was built in. There is no second frame to bound for, which is exactly
        // the simplification this design buys -- and the reason the previous-frame matrix is
        // no longer part of CullViewData.
        const HiZQuery query = hiz_query(view_data.view_proj, view_data.proj, obj.model, mesh.bounds.xyz,
                                         obj.bounds.xyz, certified_radius, pc.near_plane, view_data.viewport.xy);
        if (hiz_occluded(view_hiz[view], query, view_data.viewport.w))
        {
            bits |= 1u << view;
            if (pc.stats_base != 0xffffffffu)
            {
                // [7] of this view's block: what this frame decided about the opaque list,
                // which the next frame with this slot applies. Reported next to the count of
                // what was actually applied, so "the test and its application disagree" is
                // visible. Transparent decisions go to [9] instead, for the same reason the
                // two lists are separate: they are applied by different passes.
                atomicAdd(cullStats[pc.stats_base + uint(view) * pc.stats_stride + (opaque ? 7u : 9u)], 1u);
            }
        }
    }

    // The decision is written whole, for every instance: the bits, and the sphere they were
    // proved about. Writing the certified region here rather than reading it at apply time is
    // what makes the pair atomic -- a cull pass that saw new bits with a stale sphere would
    // drop an instance the decision never looked at.
    HizDecision decision;
    decision.bits = uvec4(bits, 0u, 0u, 0u);
    decision.sphere = vec4(centre, certified_radius);
    decisions[i] = decision;
}
