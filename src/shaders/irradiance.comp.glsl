#version 450

layout(local_size_x = 16, local_size_y = 16) in;

layout(set = 0, binding = 0, rgba16f) uniform imageCube outIrradiance;
layout(set = 0, binding = 1) uniform samplerCube environment;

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

vec3 cosineSampleHemisphere(vec2 xi) {
    float phi = 2.0 * PI * xi.x;
    float cosTheta = sqrt(1.0 - xi.y);
    float sinTheta = sqrt(xi.y);
    return vec3(cos(phi) * sinTheta, cosTheta, sin(phi) * sinTheta);
}

void main() {
    ivec3 id = ivec3(gl_GlobalInvocationID.xyz);
    ivec2 dim = imageSize(outIrradiance);
    vec2 uv = (vec2(id.xy) + 0.5) / vec2(dim) * 2.0 - 1.0;
    vec3 normal = normalize(faceDirection(id.z, uv));

    vec3 up = abs(normal.y) < 0.999 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
    vec3 right = normalize(cross(up, normal));
    vec3 tangent = cross(normal, right);

    const uint samples = 1024;
    vec3 irradiance = vec3(0.0);
    for (uint i = 0u; i < samples; ++i) {
        vec2 xi = hammersley(i, samples);
        vec3 localDir = cosineSampleHemisphere(xi);
        vec3 worldDir = right * localDir.x + normal * localDir.y + tangent * localDir.z;
        vec3 sampleDir = vec3(worldDir.x, -worldDir.y, worldDir.z);
        // cosineSampleHemisphere has PDF = cos(theta) / PI, so the cosine
        // term in the irradiance integral is already accounted for by the PDF.
        irradiance += texture(environment, sampleDir).rgb;
    }
    irradiance *= PI / float(samples);

    imageStore(outIrradiance, id, vec4(irradiance, 1.0));
}
