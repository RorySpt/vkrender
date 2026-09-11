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
// A sixth counter, for instances whose centre is occluded, is not implemented: it would
// need a depth copy independent of the scene pass's depth, which the graph sees as a cycle.
layout(set = 0, binding = 7) buffer StatsBuffer { uint cullStats[]; };
// Per-view cull data: the six frustum planes, the projection and the viewport extent,
// one record per cull view (0 = camera, then the cascades). A storage buffer rather than
// a push constant so the block stays inside the guaranteed 128-byte limit.
struct CullViewData {
    vec4 planes[6];   // world space, xyz = inward normal, w = distance
    mat4 proj;        // projection, for the occlusion measurement
    vec4 viewport;    // xy = extent in pixels, z = 1 to sample occlusion
};
layout(set = 0, binding = 8) readonly buffer CullViewBuffer { CullViewData views[]; };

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
    // projected to a screen position, whose depth is then compared with what the
    // previous frame left in the depth buffer -- that comparison is what the "how much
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
