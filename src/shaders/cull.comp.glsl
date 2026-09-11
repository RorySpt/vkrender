#version 450

// Indexing a descriptor array (the per-view indirect/count buffers) with a
// non-constant index requires the non-uniform qualifier.
#extension GL_EXT_nonuniform_qualifier : require

layout(local_size_x = 64) in;

struct ObjectData {
    mat4 model;
    mat4 prev_model;
    vec4 color;
    vec4 params;
    vec4 material;
    vec4 bounds;  // xyz = world center, w = world radius
    uint mesh_id;
    uint pad0;
    uint pad1;
    uint pad2;
};

struct MeshData {
    uvec4 counts;  // xyz = draw range, w = optional LOD mesh id
    vec4 bounds;
};

struct DrawCommand {
    uint indexCount;
    uint instanceCount;
    uint firstIndex;
    int vertexOffset;
    uint firstInstance;
};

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
// Diagnostic counters, written only when pc.collect_stats is set. Layout:
//   [0] slots considered   [1] rejected by the coarse chunk test
//   [2] rejected by the per-object sphere test   [3] rejected as transparent   [4] emitted
//   [5] occluded, by the depth estimate below (camera view only)
layout(set = 0, binding = 7) buffer StatsBuffer { uint cullStats[]; };
// Per-view cull data: the six frustum planes, the view-projection and the viewport
// extent, one record per cull view (0 = camera, then the cascades). A storage buffer
// rather than a push constant so the block stays inside the guaranteed 128-byte limit.
struct CullViewData {
    vec4 planes[6];   // world space, xyz = inward normal, w = distance
    mat4 view_proj;   // the matrix the planes came from, for the occlusion estimate
    mat4 proj;        // the projection alone: its Z coefficients turn depth into distance
    vec4 viewport;    // xy = extent in pixels, z = 1 to run the occlusion estimate
};
layout(set = 0, binding = 8) readonly buffer CullViewBuffer { CullViewData views[]; };
// The previous frame's resolved depth (one copy per frame in flight, so the copy read
// here is the one this frame slot wrote last time it was used). Depth is 0 at the near
// plane and 1 at the far plane, matching the projection; the sky leaves the clear value.
layout(set = 1, binding = 0) uniform sampler2D prevDepth;

// One dispatch culls the scene against a single view. The planes are extracted on
// the CPU so the shader does not have to redo it per invocation, and so the
// camera view can use its jittered matrix while the cascades use the light ones.
layout(push_constant, std430) uniform CullPC {
    vec4 camera_pos;  // xyz = eye position, used for the LOD distance
    int  use_lod;     // 1 = pick LOD from angular size; 0 = force mesh_id (LOD0)
    float lod_threshold;
    int  view_index;  // which indirect/count buffer this dispatch writes
    int  collect_stats; // 1 = accumulate the diagnostic counters
    int  use_chunk_cull; // 1 = test the spatial cell before the object
    // Written out because std430 rounds the block up to 48 and the C++ side has to
    // agree byte for byte -- an implicit tail is how the two layouts drifted apart
    // before (the driver read 140 bytes where C++ said 48).
    int pad[3];
} pc;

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
    ObjectData obj = objects[i];

    if (pc.collect_stats != 0) {
        atomicAdd(cullStats[0], 1u);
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
                    atomicAdd(cullStats[1], 1u);
                }
                return;
            }
        }
    }

    // Skip transparent objects: they are drawn separately (alpha-blended,
    // back-to-front) in the transparent pass, not in the opaque indirect draw.
    if (obj.color.a < 1.0) {
        if (pc.collect_stats != 0) {
            atomicAdd(cullStats[3], 1u);
        }
        return;
    }
    if (!sphereVisible(obj.bounds.xyz, obj.bounds.w)) {
        if (pc.collect_stats != 0) {
            atomicAdd(cullStats[2], 1u);
        }
        return;
    }

    // The occlusion measurement, after the exact frustum test so its denominator is the
    // instance that reach the draw list. It counts and does not reject: deciding whether
    // to spend a Hi-Z pyramid on this is the point of measuring first.
    if (pc.collect_stats != 0 && views[pc.view_index].viewport.z > 0.5) {
        float centre_distance;
        if (centreOccluded(obj.bounds.xyz, obj.bounds.w, centre_distance)) {
            atomicAdd(cullStats[5], 1u);
        }
    }

    uint slot = atomicAdd(counts[nonuniformEXT(pc.view_index)].drawCount, 1);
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
    // The storage slot, not the invocation index: the object array is in storage
    // order.
    cmd.firstInstance = instanceSlots[i];
    indirects[nonuniformEXT(pc.view_index)].commands[slot] = cmd;
    if (pc.collect_stats != 0) {
        atomicAdd(cullStats[4], 1u);
    }

}
