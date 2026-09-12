#version 450

// The shared geometry stage of every pass that draws scene geometry.
//
// One vertex shader for the G-Buffer, the forward colour pass and the depth prepass: those
// three have to agree about the world position, the normal convention and the motion vector
// of a vertex, and three copies of this code is three chances for them not to.

#include "scene_object.glsl"
#include "scene_ubo.glsl"

layout(location = 0) in vec3 inPos;       // half-float position
layout(location = 1) in vec2 inOctNormal; // octahedral-encoded normal
layout(location = 2) in vec2 inUv;        // half-float uv

layout(location = 0) out vec2 outUv;
layout(location = 1) out vec3 outWorldPos;
layout(location = 2) out vec3 outWorldNormal;
layout(location = 3) out vec4 outColor;
layout(location = 4) out flat uint outTexIndex;
layout(location = 5) out flat vec4 outParams;   // x = texture slot, y = metallic, z = roughness, w = emissive
layout(location = 6) out flat vec4 outMaterial; // x = normal strength, y = alpha cutoff, z = alpha mode
layout(location = 7) out vec2 outVelocity;

// Decode an octahedral-encoded unit normal back to a 3D vector.
vec3 decode_octahedral(vec2 o)
{
    vec3 v = vec3(o, 1.0 - abs(o.x) - abs(o.y));
    if (v.z < 0.0) {
        float tx = (1.0 - abs(v.y)) * (v.x >= 0.0 ? 1.0 : -1.0);
        float ty = (1.0 - abs(v.x)) * (v.y >= 0.0 ? 1.0 : -1.0);
        v.x = tx;
        v.y = ty;
    }
    return normalize(v);
}

void main()
{
    ObjectData obj = objectBuffer.objects[gl_InstanceIndex];
    vec4 world = obj.model * vec4(inPos, 1.0);
    vec4 prev_world = obj.prev_model * vec4(inPos, 1.0);

    vec4 cur_clip = ubo.view_proj * world;
    gl_Position = cur_clip;

    // Keep the projection-jitter delta in the motion vector. TAA samples the previous
    // history at currentUv - velocity, so a static surface must still move by the
    // difference between the current and previous subpixel samples.
    vec4 prev_clip = ubo.prev_view_proj * prev_world;
    vec2 cur_nd = cur_clip.xy / cur_clip.w;
    vec2 prev_nd = prev_clip.xy / prev_clip.w;
    outVelocity = (cur_nd - prev_nd) * 0.5;

    // The inverse transpose of the model's linear part, not the linear part itself.
    //
    // Under a non-uniform scale the two differ: scaling x by 4 and y by 1 turns a 45-degree
    // normal into something that is no longer perpendicular to its surface, so the lighting
    // is wrong in a way that looks like a shading bug rather than a transform bug. The 3x3
    // inverse is a few dozen instructions per vertex against a shader whose real cost is
    // memory, which is why it is computed here rather than carried in the instance record
    // (a mat3 would add 48 bytes to every one of tens of thousands of records).
    mat3 normal_matrix = transpose(inverse(mat3(obj.model)));
    outWorldNormal = normal_matrix * decode_octahedral(inOctNormal);

    outWorldPos = world.xyz;
    outUv = inUv;
    outColor = obj.color;
    // Flat: these are per-instance constants, and interpolating them would blend two
    // instances' materials across any triangle that spanned both.
    outTexIndex = uint(obj.params.x);
    outParams = obj.params;
    outMaterial = obj.material;
}
