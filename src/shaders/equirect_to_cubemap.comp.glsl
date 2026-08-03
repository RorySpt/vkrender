#version 450

layout(local_size_x = 16, local_size_y = 16) in;

layout(set = 0, binding = 0, rgba16f) uniform imageCube outCube;
layout(set = 0, binding = 1) uniform sampler2D equirect;

const float PI = 3.14159265359;

// Maps a cubemap face + uv to a physical direction. The sampler path applies
// the Vulkan image-space Y convention when looking this data up.
vec3 faceDirection(int face, vec2 uv) {
    if (face == 0) return vec3(1.0, -uv.y, -uv.x);     // +X
    if (face == 1) return vec3(-1.0, -uv.y, uv.x);     // -X
    if (face == 2) return vec3(uv.x, 1.0, uv.y);       // +Y
    if (face == 3) return vec3(uv.x, -1.0, -uv.y);     // -Y
    if (face == 4) return vec3(uv.x, -uv.y, 1.0);      // +Z
    return vec3(-uv.x, -uv.y, -1.0);                   // -Z
}

vec2 directionToEquirect(vec3 dir) {
    vec2 uv;
    uv.y = acos(clamp(dir.y, -1.0, 1.0)) / PI;
    uv.x = atan(dir.z, dir.x) / (2.0 * PI) + 0.5;
    return uv;
}

void main() {
    ivec3 id = ivec3(gl_GlobalInvocationID.xyz);
    ivec2 dim = imageSize(outCube);
    vec2 uv = (vec2(id.xy) + 0.5) / vec2(dim) * 2.0 - 1.0;
    vec3 dir = normalize(faceDirection(id.z, uv));

    vec3 color = texture(equirect, directionToEquirect(dir)).rgb;
    imageStore(outCube, id, vec4(color, 1.0));
}
