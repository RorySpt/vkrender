#version 450

layout(local_size_x = 16, local_size_y = 16) in;

layout(set = 0, binding = 0, rgba16f) uniform imageCube outPrefilter;
layout(set = 0, binding = 1) uniform samplerCube environment;

layout(push_constant) uniform PushConstants {
    vec4 params; // x = roughness, y = sample count
} pc;

const float PI = 3.14159265359;

vec3 faceDirection(int face, vec2 uv) {
    if (face == 0) return vec3(1.0, -uv.y, -uv.x);
    if (face == 1) return vec3(-1.0, -uv.y, uv.x);
    if (face == 2) return vec3(uv.x, 1.0, uv.y);
    if (face == 3) return vec3(uv.x, -1.0, -uv.y);
    if (face == 4) return vec3(uv.x, -uv.y, 1.0);
    return vec3(-uv.x, -uv.y, -1.0);
}

float radicalInverseVdC(uint bits) {
    bits = (bits << 16u) | (bits >> 16u);
    bits = ((bits & 0x55555555u) << 1u) | ((bits & 0xAAAAAAAAu) >> 1u);
    bits = ((bits & 0x33333333u) << 2u) | ((bits & 0xCCCCCCCCu) >> 2u);
    bits = ((bits & 0x0F0F0F0Fu) << 4u) | ((bits & 0xF0F0F0F0u) >> 4u);
    bits = ((bits & 0x00FF00FFu) << 8u) | ((bits & 0xFF00FF00u) >> 8u);
    return float(bits) * 2.3283064365386963e-10;
}

vec2 hammersley(uint i, uint n) {
    return vec2(float(i) / float(n), radicalInverseVdC(i));
}

vec3 importanceSampleGGX(vec2 xi, vec3 n, float roughness) {
    float a = roughness * roughness;
    float phi = 2.0 * PI * xi.x;
    float cosTheta = sqrt((1.0 - xi.y) / (1.0 + (a * a - 1.0) * xi.y));
    float sinTheta = sqrt(1.0 - cosTheta * cosTheta);
    vec3 h = vec3(cos(phi) * sinTheta, cosTheta, sin(phi) * sinTheta);
    vec3 up = abs(n.z) < 0.999 ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0);
    vec3 tangent = normalize(cross(up, n));
    vec3 bitangent = cross(n, tangent);
    return normalize(tangent * h.x + bitangent * h.y + n * h.z);
}

void main() {
    ivec3 id = ivec3(gl_GlobalInvocationID.xyz);
    ivec2 dim = imageSize(outPrefilter);
    if (any(greaterThanEqual(id.xy, dim))) return;
    vec2 uv = (vec2(id.xy) + 0.5) / vec2(dim) * 2.0 - 1.0;
    vec3 normal = normalize(faceDirection(id.z, uv));
    vec3 view = normal; // prefiltered around the reflection direction (N == V)

    float roughness = pc.params.x;
    uint sampleCount = uint(pc.params.y);

    vec3 prefiltered = vec3(0.0);
    float totalWeight = 0.0;
    for (uint i = 0u; i < sampleCount; ++i) {
        vec2 xi = hammersley(i, sampleCount);
        vec3 h = importanceSampleGGX(xi, normal, roughness);
        vec3 light = normalize(2.0 * dot(view, h) * h - view);
        float ndotl = max(dot(normal, light), 0.0);
        if (ndotl > 0.0) {
            vec3 sampleDir = vec3(light.x, -light.y, light.z);
            prefiltered += texture(environment, sampleDir).rgb * ndotl;
            totalWeight += ndotl;
        }
    }
    prefiltered /= max(totalWeight, 1e-4);

    imageStore(outPrefilter, id, vec4(prefiltered, 1.0));
}
