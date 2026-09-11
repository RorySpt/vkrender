#version 450

layout(location = 0) in vec2 inUv;
layout(location = 0) out float outAo;

layout(set = 0, binding = 0) uniform sampler2D uAo;    // raw AO factor
layout(set = 0, binding = 1) uniform sampler2D uDepth; // window depth (non-linear)

// The depth stored in the attachment is window depth, not linear distance. A
// fixed threshold on it (the previous exp(-|d| * 64)) is not a distance test at
// all: the same weight means wildly different world-space separations near and
// far from the camera, which is why silhouettes bled at range. Convert to linear
// view distance first and scale the falloff by it.
layout(push_constant) uniform PushConstants {
    vec4 proj; // x = near, y = far, zw = unused
} pc;

float linearizeDepth(float d) {
    float near = pc.proj.x;
    float far = pc.proj.y;
    return (near * far) / (far - d * (far - near));
}

void main() {
    vec2 texel = 1.0 / vec2(textureSize(uAo, 0));
    float centerLinear = linearizeDepth(texture(uDepth, inUv).r);
    float sum = 0.0;
    float weightSum = 0.0;
    // 5x5 bilateral: depth-similarity weighting keeps the blur from bleeding
    // across depth discontinuities (silhouette halos).
    const int kRadius = 2;
    // Falloff in world units, expressed so that the accepted depth delta stays a
    // roughly constant fraction of the distance to the surface.
    const float kWorldFalloff = 0.35;
    for (int y = -kRadius; y <= kRadius; ++y) {
        for (int x = -kRadius; x <= kRadius; ++x) {
            vec2 uv = inUv + vec2(float(x), float(y)) * texel;
            float d = linearizeDepth(texture(uDepth, uv).r);
            float depthWeight = exp(-abs(d - centerLinear) / max(centerLinear * kWorldFalloff, 1e-3));
            float spatialWeight = exp(-float(x * x + y * y) * 0.35);
            float w = depthWeight * spatialWeight;
            sum += texture(uAo, uv).r * w;
            weightSum += w;
        }
    }
    outAo = sum / max(weightSum, 1e-4);
}
