#version 450

// Indexing a descriptor array (the per-view indirect/count buffers) with a
// non-constant index requires the non-uniform qualifier.
#extension GL_EXT_nonuniform_qualifier : require

layout(local_size_x = 64) in;

#include "scene_types.glsl"

layout(set = 0, binding = 0) readonly buffer ObjectBuffer { ObjectData objects[]; };
layout(set = 0, binding = 1) readonly buffer MeshBuffer { MeshData meshes[]; };
// Per-view command buffers: one entry per cull view (0 = camera, 1..3 = shadow
// cascades). The render graph declares a use for every element, so writes are
// synchronized before any consumer reads them.
layout(set = 0, binding = 2) writeonly buffer IndirectBuffer { DrawCommand commands[]; } indirects[];
layout(set = 0, binding = 3) buffer CountBuffer { uint drawCount; } counts[];
// Instance index -> storage slot. The object array is ordered static-first so the
// prefix that never changes can be uploaded once, which means a storage slot is no
// longer the instance index. This invocation's slot is what the draw command has to
// carry as firstInstance, because the vertex shader indexes the same array with
// gl_InstanceIndex.
layout(set = 0, binding = 4) readonly buffer SlotBuffer { uint instanceSlots[]; };
// The coarse level: one bounds record per spatial chunk, and the chunk each storage slot
// belongs to. Testing the cell first rejects a whole region with one box test, which is a
// granularity the per-object test cannot provide.
layout(set = 0, binding = 5) readonly buffer ChunkBuffer { vec4 chunkBounds[]; }; // min,max per chunk
layout(set = 0, binding = 6) readonly buffer InstanceChunkBuffer { uint instanceChunk[]; };
// Diagnostic counters, written only when pc.collect_stats is set. One block of
// kCullStatCount counters per cull view, at pc.stats_base (which the CPU sets to
// view * kCullStatCount), so every view's funnel can be read separately instead of the
// per-view dispatches overwriting each other. Layout within the block:
//   [0] slots considered   [1] rejected by the coarse chunk test
//   [2] rejected by the per-object sphere test   [3] rejected as transparent   [4] emitted
//   [5] occluded, by the depth estimate below (camera view only)
//   [6] dropped by an occlusion decision (this view's, applied here)
//   [7] decided by this frame's decision pass (written there, not here)
//   [8] decisions withheld because the instance moved since they were made (written here)
//   [9] decisions made about the transparent list (written by the decision pass, camera only)
//   [10] transparent entries the transparent cull emptied with those decisions (written there)
layout(set = 0, binding = 7) buffer StatsBuffer { uint cullStats[]; };
layout(set = 0, binding = 8) readonly buffer CullViewBuffer { CullViewData views[]; };
// The previous frame's resolved depth (one copy per frame in flight, so the copy read
// here is the one this frame slot wrote last time it was used). Depth is 0 at the near
// plane and 1 at the far plane, matching the projection; the sky leaves the clear value.
// It is read for the diagnostic estimate below, not for the rejection any more.
layout(set = 1, binding = 0) uniform sampler2D prevDepth;
// The occlusion decisions the previous frame made for this one. See HizDecision: one bit
// per view, plus the transform the decision was made with.
layout(set = 1, binding = 1) readonly buffer DecisionBuffer { HizDecision decisions[]; };

// One dispatch culls the scene against a single view. The planes are extracted on
// the CPU so the shader does not have to redo it per invocation, and so the
// camera view can use its jittered matrix while the cascades use the light ones.
layout(push_constant, std430) uniform CullPC {
    vec4 camera_pos;  // xyz = eye position, used for the LOD distance
    int  use_lod;     // 1 = pick LOD from angular size; 0 = force mesh_id (LOD0)
    float lod_threshold;
    int  view_index;  // which indirect/count buffer this dispatch writes
    int  collect_stats; // 1 = accumulate the diagnostic counters of this view's block
    int  use_chunk_cull; // 1 = test the spatial cell before the object
    int  use_hiz;     // 0 = ignore the decisions, 1 = apply them, 2 = count without applying,
                      // 3 = apply them to moved instances too (a diagnostic)
    int  count_hiz;   // 1 = count this view's applied decisions in cullStats[stats_base + 6]
    uint stats_base;  // first counter of this view's block in cullStats
    // 1 = write every instance's command at its own slot and let the draw count say how many
    // slots to read, instead of compacting with an atomic counter. The draw order is then
    // fixed by the instance order rather than by whichever thread reached the counter first,
    // which is what makes the frame reproducible: the visible-surface decision at two
    // instances of *exactly* equal depth is made by draw order, so an order that depends on a
    // race makes the colour depend on one too. Rejected instances write an empty command
    // instead of leaving the slot alone.
    int  deterministic;
    uint object_count; // instances in the object array: the dispatch's tail is padded to a
                       // multiple of the workgroup, and those invocations must not run
    // 56 bytes of members, 14 words. The C++ side has a static_assert on the same number.
} pc;

// An indirect command that draws nothing. In deterministic mode every rejected instance
// writes one, so the slot it owns holds a decision rather than last frame's command.
void emitEmpty(uint i) {
    DrawCommand empty;
    empty.indexCount = 0u;
    empty.instanceCount = 0u;
    empty.firstIndex = 0u;
    empty.vertexOffset = 0;
    empty.firstInstance = i;
    indirects[nonuniformEXT(pc.view_index)].commands[i] = empty;
}

bool sphereVisible(vec3 center, float radius) {
    for (int i = 0; i < 6; ++i) {
        // Plane equation n.x + d = 0; inside when >= 0. Cull when the whole
        // sphere is on the outside (signed distance < -radius).
        if (dot(views[pc.view_index].planes[i].xyz, center) + views[pc.view_index].planes[i].w < -radius) {
            return false;
        }
    }
    return true;
}

// The coarse test: a box against the same six planes. The box is on the outside of a
// plane when its most-positive corner along the plane normal is still behind it.
bool boxVisible(vec3 lo, vec3 hi) {
    for (int i = 0; i < 6; ++i) {
        vec3 normal = views[pc.view_index].planes[i].xyz;
        vec3 positive = mix(lo, hi, greaterThan(normal, vec3(0.0)));
        if (dot(normal, positive) + views[pc.view_index].planes[i].w < 0.0) {
            return false;
        }
    }
    return true;
}

// Turns a depth value back into the axial distance it stands for. Under a right-handed
// zero-to-one perspective projection clip.z = a * z_view + b and clip.w = -z_view, with
// a = proj[2][2] and b = proj[3][2], so a depth d = clip.z / clip.w satisfies
// d = -a + b / distance and therefore distance = b / (d + a).
//
// a and b have to come from the projection itself, not from view_proj: the product's
// element [3][2] is a * view[3][2] + b, so reading it there folds the camera's own
// translation into the constant. Comparing depths directly is not an option either: an
// instance's extent is a world-space length, and the same NDC offset is a different
// length at every distance.
float depthToDistance(float depth, float a, float b) {
    return b / (depth + a);
}

// Occlusion estimate for one instance, camera view only.
//
// The instance is counted as occluded when the previous frame's depth at its projected
// centre is nearer than the front of its bounding sphere. That is an *upper bound* on how
// many instances a real occlusion test could remove: an instance that is completely
// hidden necessarily has its centre pixel behind something nearer than its own front
// surface, so it is always counted, while a partially visible instance whose centre
// happens to be covered is counted too. Single-point sampling over-counts, deliberately:
// the question this measurement answers is whether the prize is big enough to justify a
// Hi-Z pyramid, and for that an over-estimate is the honest direction to err in.
//
// Two things make this an estimate rather than the truth, both documented with the
// measured numbers: the depth is the previous frame's (the current one does not exist
// yet, and the camera moves), and outside the viewport there is nothing to compare
// against, so an instance whose centre projects off-screen is not counted.
bool centreOccluded(vec3 centre, float radius, out float centre_distance) {
    mat4 vp = views[pc.view_index].view_proj;
    vec4 clip = vp * vec4(centre, 1.0);
    centre_distance = clip.w;
    if (clip.w <= 0.0) {
        return false; // behind the eye: the sphere test would have rejected it
    }
    vec2 uv = (clip.xy / clip.w) * 0.5 + 0.5;
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) {
        return false;
    }
    float front = centre_distance - radius;
    // A relative bias (viewport.w, default 1%), so it scales with the depth precision the
    // projection gives at that range instead of being an absolute length that is far too
    // large up close and far too small far away. The measurement's sensitivity to it is
    // in the docs: VKENGINE_OCCLUSION_BIAS reruns it at another value.
    float bias = views[pc.view_index].viewport.w * centre_distance;
    float stored = depthToDistance(textureLod(prevDepth, uv, 0.0).r, views[pc.view_index].proj[2][2],
                                   views[pc.view_index].proj[3][2]);
    return stored < front - bias;
}

void main() {
    uint i = gl_GlobalInvocationID.x;
    // The dispatch is rounded up to a whole workgroup, so the last one can name slots past
    // the object array. Those slots hold whatever the capacity slack holds -- and the guard
    // is not cosmetic: the slack is zero-initialised, which reads as an instance at the
    // origin with color.a == 0, and until this guard existed those invocations were counted
    // in the funnel's `transparent` bucket instead of not being counted at all.
    if (i >= pc.object_count) {
        return;
    }
    ObjectData obj = objects[i];

    if (pc.collect_stats != 0) {
        atomicAdd(cullStats[pc.stats_base + 0u], 1u);
    }

    // Coarse level: one box test rejects every instance in a cell that the view cannot
    // see. `instanceChunk[i]` is 0xffffffff for an instance too large to belong to a
    // cell (a ground plane spans the whole scene), and those are always tested
    // individually.
    if (pc.use_chunk_cull != 0) {
        uint chunk = instanceChunk[i];
        if (chunk != 0xffffffffu) {
            vec3 lo = chunkBounds[chunk * 2u].xyz;
            vec3 hi = chunkBounds[chunk * 2u + 1u].xyz;
            if (!boxVisible(lo, hi)) {
                if (pc.collect_stats != 0) {
                    atomicAdd(cullStats[pc.stats_base + 1u], 1u);
                }
                if (pc.deterministic != 0) { emitEmpty(i); }
                return;
            }
        }
    }

    // Skip transparent objects: they are drawn separately (alpha-blended,
    // back-to-front) in the transparent pass, not in the opaque indirect draw.
    if (obj.color.a < 1.0) {
        if (pc.collect_stats != 0) {
            atomicAdd(cullStats[pc.stats_base + 3u], 1u);
        }
        if (pc.deterministic != 0) { emitEmpty(i); }
        return;
    }
    if (!sphereVisible(obj.bounds.xyz, obj.bounds.w)) {
        if (pc.collect_stats != 0) {
            atomicAdd(cullStats[pc.stats_base + 2u], 1u);
        }
        if (pc.deterministic != 0) { emitEmpty(i); }
        return;
    }

    // The occlusion measurement, after the exact frustum test so its denominator is the
    // instance that reach the draw list. Single-point and deliberately over-counting: it
    // answers "how much is there to win", not "what should be drawn".
    if (pc.collect_stats != 0 && views[pc.view_index].viewport.z > 0.5) {
        float centre_distance;
        if (centreOccluded(obj.bounds.xyz, obj.bounds.w, centre_distance)) {
            atomicAdd(cullStats[pc.stats_base + 5u], 1u);
        }
    }

    // The occlusion decision, made by the previous frame against *its* depth and applied
    // here. Two things have to hold for a bit to be honoured:
    //
    //   * the instance is still inside the sphere the decision certified: the decision is a
    //     statement about a region ("everything under this sphere's rectangle is in front of
    //     it"), so it transfers to the instance exactly while the instance's current sphere
    //     is contained in the certified one. That is one comparison, and it is what lets a
    //     smoothly moving instance keep its decision: the certified radius already carries a
    //     margin for the next frame's step (see hiz_decide.comp.glsl).
    //   * the view is the one that was tested: view_index selects the bit, so the camera's
    //     decisions and each cascade's are separate, and a view whose test is switched off
    //     has no bit set to begin with.
    //
    // There is no test here any more. This pass used to compute the occlusion test itself
    // against the depth of three slots back, which is what made a visible instance able to
    // be dropped: the buffer it tested against was one its own rejections had thinned.
    if (pc.use_hiz != 0) {
        const HizDecision decision = decisions[i];
        if ((decision.bits.x & (1u << pc.view_index)) != 0u) {
            const float drift = distance(obj.bounds.xyz, decision.sphere.xyz);
            const bool inside = drift + obj.bounds.w <= decision.sphere.w;
            if (inside || pc.use_hiz == 3) {
                if (pc.count_hiz != 0) {
                    atomicAdd(cullStats[pc.stats_base + 6u], 1u);
                }
                // Mode 2 counts without applying: the instance is still drawn, which is how
                // the cost of a decision is measured apart from the decision itself. Mode 3
                // applies it outside the certified sphere as well, which is the diagnostic
                // the containment check is measured against.
                if (pc.use_hiz == 1 || pc.use_hiz == 3) {
                    if (pc.deterministic != 0) { emitEmpty(i); }
                    return;
                }
            } else if (pc.collect_stats != 0) {
                // [8]: a decision the instance has left behind -- it moved further than the
                // certified margin allowed for, so the proof no longer covers it.
                atomicAdd(cullStats[pc.stats_base + 8u], 1u);
            }
        }
    }

    // The slot this command goes in: the instance's own in deterministic mode, and the next
    // free one from the atomic counter otherwise. Both are valid; the difference is whether
    // the order the draws end up in is a function of the scene or a function of the race.
    uint slot = i;
    if (pc.deterministic == 0) {
        slot = atomicAdd(counts[nonuniformEXT(pc.view_index)].drawCount, 1);
    }
    MeshData mesh = meshes[obj.mesh_id];
    if (pc.use_lod != 0 && mesh.counts.w != 0xffffffffu) {
        float angularRadius = obj.bounds.w / max(length(pc.camera_pos.xyz - obj.bounds.xyz), 0.001);
        if (angularRadius < pc.lod_threshold) {
            mesh = meshes[mesh.counts.w];
        }
    }
    DrawCommand cmd;
    cmd.indexCount = mesh.counts.x;
    cmd.instanceCount = 1;
    cmd.firstIndex = mesh.counts.y;
    cmd.vertexOffset = int(mesh.counts.z);
    // The invocation index *is* the storage slot, because this dispatch walks the object
    // array in the order it is written (static prefix first, then the dynamic tail). It
    // used to look the slot up in the instance -> slot table, which is keyed by *content*
    // index: in any scene whose content is not already static-first that returned a
    // different instance's slot, so the mesh chosen here and the transform the vertex
    // shader read came from two different instances. The stress scene's content is not
    // static-first (its transparent and oversized instances are authored after the orbiting
    // ones), so it was drawing roughly 40% of its objects with someone else's transform.
    cmd.firstInstance = i;
    indirects[nonuniformEXT(pc.view_index)].commands[slot] = cmd;
    if (pc.collect_stats != 0) {
        atomicAdd(cullStats[pc.stats_base + 4u], 1u);
    }

}
