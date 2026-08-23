#version 450

layout(location = 0) in vec3 inPos;      // half-float position
layout(location = 1) in vec2 inOctNormal; // octahedral-encoded normal
layout(location = 2) in vec2 inUv;        // half-float uv

struct ObjectData {
    mat4 model;
    mat4 prev_model;
    vec4 color;
    vec4 params;  // x = texture index, y = metallic, z = roughness
    vec4 bounds;
    uint mesh_id;
    uint pad0;
    uint pad1;
    uint pad2;
};

layout(set = 1, binding = 0) uniform SceneUBO {
    mat4 view_proj;
    mat4 prev_view_proj;
    vec4 jitter;       // xy = current NDC jitter (TAA)
    vec4 prev_jitter;   // xy = previous frame's NDC jitter
    mat4 light_vp;
    vec4 camera_pos;
    vec4 light_dir;   // normalized direction toward the directional light
    vec4 light_color;
    vec4 ambient;
    mat4 light_vp1;
    mat4 light_vp2;
    vec4 cascade_splits;
    vec4 misc;       // x = object count, y = point light count
} ubo;

layout(set = 2, binding = 0) readonly buffer ObjectBuffer {
    ObjectData objects[];
} objectBuffer;

layout(location = 0) out vec2 outUv;
layout(location = 1) out vec3 outWorldPos;
layout(location = 2) out vec3 outWorldNormal;
layout(location = 3) out vec4 outColor;
layout(location = 4) out flat uint outTexIndex;
layout(location = 5) out vec3 outMaterial; // metallic, roughness, emissive
layout(location = 6) out vec2 outVelocity; // screen-space motion (UV units)

// Decode an octahedral-encoded unit normal back to a 3D vector.
vec3 decodeOctahedral(vec2 o) {
    vec3 v = vec3(o, 1.0 - abs(o.x) - abs(o.y));
    if (v.z < 0.0) {
        float tx = (1.0 - abs(v.y)) * (v.x >= 0.0 ? 1.0 : -1.0);
        float ty = (1.0 - abs(v.x)) * (v.y >= 0.0 ? 1.0 : -1.0);
        v.x = tx;
        v.y = ty;
    }
    return normalize(v);
}

void main() {
    ObjectData obj = objectBuffer.objects[gl_InstanceIndex];
    vec4 world = obj.model * vec4(inPos, 1.0);
    vec4 prevWorld = obj.prev_model * vec4(inPos, 1.0);

    vec4 curClip = ubo.view_proj * world;
    gl_Position = curClip;

    // Motion vector in UV space with the subpixel jitter cancelled, so static
    // geometry has zero velocity and the TAA history accumulates cleanly.
    // The TAA pass samples history at (uv - velocity), so velocity must point
    // from the current position back to the previous frame's position:
    // velocity = currentUV - previousUV.
    // Camera::proj applies proj[2][0/1] += jitter, so NDC = base + jitter and
    // the jitter-free motion is (curNd - jitter) - (prevNd - prevJitter).
    vec4 prevClip = ubo.prev_view_proj * prevWorld;
    vec2 curNd = curClip.xy / curClip.w;
    vec2 prevNd = prevClip.xy / prevClip.w;
    outVelocity = (curNd - prevNd + (ubo.prev_jitter.xy - ubo.jitter.xy)) * 0.5;

    outWorldPos = world.xyz;
    outWorldNormal = mat3(obj.model) * decodeOctahedral(inOctNormal);
    outUv = inUv;
    outColor = obj.color;
    outTexIndex = uint(obj.params.x);
    outMaterial = obj.params.yzw;
}
