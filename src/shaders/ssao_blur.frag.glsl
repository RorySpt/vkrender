#version 450

layout(location = 0) in vec2 inUv;
layout(location = 0) out float outAo;

layout(set = 0, binding = 0) uniform sampler2D uAo;    // raw AO factor
layout(set = 0, binding = 1) uniform sampler2D uDepth; // resolved linear depth

void main() {
    vec2 texel = 1.0 / vec2(textureSize(uAo, 0));
    float centerDepth = texture(uDepth, inUv).r;
    float sum = 0.0;
    float weightSum = 0.0;
    // 5x5 bilateral: depth-similarity weighting keeps the blur from bleeding
    // across depth discontinuities (silhouette halos).
    const int kRadius = 2;
    for (int y = -kRadius; y <= kRadius; ++y) {
        for (int x = -kRadius; x <= kRadius; ++x) {
            vec2 uv = inUv + vec2(float(x), float(y)) * texel;
            float d = texture(uDepth, uv).r;
            float depthWeight = exp(-abs(d - centerDepth) * 64.0);
            float spatialWeight = exp(-float(x * x + y * y) * 0.35);
            float w = depthWeight * spatialWeight;
            sum += texture(uAo, uv).r * w;
            weightSum += w;
        }
    }
    outAo = sum / max(weightSum, 1e-4);
}
