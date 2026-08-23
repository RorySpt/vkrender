#version 450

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

layout(set = 0, binding = 0) uniform SceneUBO {
    mat4 view_proj;
    mat4 prev_view_proj;
    vec4 jitter;       // xy = current NDC jitter (TAA)
    vec4 prev_jitter;   // xy = previous frame's NDC jitter
    mat4 light_vp;
    vec4 camera_pos;
    vec4 light_dir;
    vec4 light_color;
    vec4 ambient;
    mat4 light_vp1;
    mat4 light_vp2;
    vec4 cascade_splits;
    vec4 misc;  // x = object count, y = point light count
} ubo;

layout(set = 1, binding = 0) readonly buffer ObjectBuffer { ObjectData objects[]; };
layout(set = 1, binding = 1) readonly buffer MeshBuffer { MeshData meshes[]; };
layout(set = 1, binding = 2) writeonly buffer IndirectBuffer { DrawCommand commands[]; };
layout(set = 1, binding = 3) buffer CountBuffer { uint drawCount; };

// Frustum planes (inward normals) extracted from the clip matrix.
vec4 planes[6];

void extractPlanes(mat4 m) {
    vec4 row0 = vec4(m[0].x, m[1].x, m[2].x, m[3].x);
    vec4 row1 = vec4(m[0].y, m[1].y, m[2].y, m[3].y);
    vec4 row2 = vec4(m[0].z, m[1].z, m[2].z, m[3].z);
    vec4 row3 = vec4(m[0].w, m[1].w, m[2].w, m[3].w);
    planes[0] = row3 + row0; // left:  clip.x + clip.w >= 0
    planes[1] = row3 - row0; // right: clip.w - clip.x >= 0
    planes[2] = row3 + row1; // bottom: clip.y + clip.w >= 0
    planes[3] = row3 - row1; // top:    clip.w - clip.y >= 0
    planes[4] = row2;        // near:   clip.z >= 0
    planes[5] = row3 - row2; // far:    clip.w - clip.z >= 0
}

bool sphereVisible(vec3 center, float radius) {
    for (int i = 0; i < 6; ++i) {
        // Plane equation n.x + d = 0; inside when >= 0. Cull when the whole
        // sphere is on the outside (signed distance < -radius).
        if (dot(planes[i].xyz, center) + planes[i].w < -radius) {
            return false;
        }
    }
    return true;
}

void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i >= uint(ubo.misc.x)) return;
    extractPlanes(ubo.view_proj);

    ObjectData obj = objects[i];
    // Skip transparent objects: they are drawn separately (alpha-blended,
    // back-to-front) in the transparent pass, not in the opaque indirect draw.
    if (obj.color.a >= 1.0 && sphereVisible(obj.bounds.xyz, obj.bounds.w)) {
        uint slot = atomicAdd(drawCount, 1);
        MeshData mesh = meshes[obj.mesh_id];
        float angularRadius = obj.bounds.w / max(length(ubo.camera_pos.xyz - obj.bounds.xyz), 0.001);
        if (mesh.counts.w != 0xffffffffu && angularRadius < 0.045) {
            mesh = meshes[mesh.counts.w];
        }
        DrawCommand cmd;
        cmd.indexCount = mesh.counts.x;
        cmd.instanceCount = 1;
        cmd.firstIndex = mesh.counts.y;
        cmd.vertexOffset = int(mesh.counts.z);
        cmd.firstInstance = i;
        commands[slot] = cmd;
    }
}
