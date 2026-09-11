#version 450

layout(local_size_x = 16, local_size_y = 16) in;

layout(set = 0, binding = 0, rgba16f) uniform imageCube outPrefilter;
layout(set = 0, binding = 1) uniform samplerCube environment;

layout(push_constant) uniform PushConstants {
    vec4 params; // x = roughness, y = sample count
} pc;

const float PI = 3.14159265359;

// Luminance ceiling applied to individual environment samples and to the
// prefiltered result. The procedural sky's sun disc is orders of magnitude
// brighter than the rest of the sky; without this the disc either dominates a
// whole roughness level or, at lower roughness, aliases between texels and reads
// as a speck that never converges (the prefilter only runs once, at startup).
const float kMaxSampleLuminance = 64.0;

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

// Fetches the environment along a direction, treating very bright texels as
// outliers. A single texel holding the sun disc carries hundreds of times the
// energy of its neighbours, so without a clamp one sample can dominate a whole
// prefiltered level and show up as a bright speck that never converges (the
// prefilter runs once at startup).
vec3 sampleEnvironment(vec3 dir, float lod) {
    vec3 c = textureLod(environment, dir, lod).rgb;
    float peak = max(max(c.r, c.g), c.b);
    if (peak > kMaxSampleLuminance) {
        c *= kMaxSampleLuminance / peak;
    }
    return c;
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

    // Solid angle of one environment texel, used to derive the mip level whose
    // footprint matches the sample density. At high roughness the GGX lobe spans
    // well over a texel, and point sampling it aliases.
    float env_face = float(textureSize(environment, 0).x);
    float sa_texel = 4.0 * PI / (6.0 * env_face * env_face);

    vec3 prefiltered = vec3(0.0);
    float totalWeight = 0.0;
    for (uint i = 0u; i < sampleCount; ++i) {
        vec2 xi = hammersley(i, sampleCount);
        vec3 h = importanceSampleGGX(xi, normal, roughness);
        vec3 light = normalize(2.0 * dot(view, h) * h - view);
        float ndotl = max(dot(normal, light), 0.0);
        if (ndotl > 0.0) {
            // Karis' mip selection: pdf of the sampled half-vector, converted to a
            // linear sample spacing and compared against the texel solid angle.
            float ndoth = max(dot(normal, h), 0.0);
            float hdotv = max(dot(h, view), 0.0);
            float a = roughness * roughness;
            float a2 = a * a;
            float d = (ndoth * ndoth * (a2 - 1.0) + 1.0);
            float pdf = (a2 / max(PI * d * d, 1e-6)) * ndoth / max(4.0 * hdotv, 1e-4);
            float sa_sample = 1.0 / max(float(sampleCount) * pdf, 1e-8);
            float lod = roughness <= 0.0 ? 0.0 : max(0.5 * log2(sa_sample / sa_texel), 0.0);

            vec3 sampleDir = vec3(light.x, -light.y, light.z);
            prefiltered += sampleEnvironment(sampleDir, lod) * ndotl;
            totalWeight += ndotl;
        }
    }
    prefiltered /= max(totalWeight, 1e-4);

    // Final guard on the averaged result as well: the sum of many clamped samples
    // can still be large enough to read as a speck in a rough reflection.
    float out_peak = max(max(prefiltered.r, prefiltered.g), prefiltered.b);
    if (out_peak > kMaxSampleLuminance) {
        prefiltered *= kMaxSampleLuminance / out_peak;
    }

    imageStore(outPrefilter, id, vec4(prefiltered, 1.0));
}
