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

// One dispatch culls the scene against a single view. The planes are extracted on
// the CPU so the shader does not have to redo it per invocation, and so the
// camera view can use its jittered matrix while the cascades use the light ones.
layout(push_constant, std430) uniform CullPC {
    vec4 planes[6];   // world space, xyz = inward normal, w = distance
    vec4 camera_pos;  // xyz = eye position, used for the LOD distance
    int  use_lod;     // 1 = pick LOD from angular size; 0 = force mesh_id (LOD0)
    float lod_threshold;
    int  view_index;  // which indirect/count buffer this dispatch writes
    int  pad;
} pc;

bool sphereVisible(vec3 center, float radius) {
    for (int i = 0; i < 6; ++i) {
        // Plane equation n.x + d = 0; inside when >= 0. Cull when the whole
        // sphere is on the outside (signed distance < -radius).
        if (dot(pc.planes[i].xyz, center) + pc.planes[i].w < -radius) {
            return false;
        }
    }
    return true;
}

void main() {
    uint i = gl_GlobalInvocationID.x;
    ObjectData obj = objects[i];
    // Skip transparent objects: they are drawn separately (alpha-blended,
    // back-to-front) in the transparent pass, not in the opaque indirect draw.
    if (obj.color.a < 1.0 || !sphereVisible(obj.bounds.xyz, obj.bounds.w)) return;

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
}
