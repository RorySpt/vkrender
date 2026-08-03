#version 450

layout(location = 0) in vec2 inUv;
layout(location = 0) out vec4 outColor;   // composited TAA output (read by post)
layout(location = 1) out vec4 outHistory; // written to the next history buffer

layout(set = 0, binding = 0) uniform sampler2D uCurrent;  // resolved HDR color
layout(set = 0, binding = 1) uniform sampler2D uVelocity; // screen-space motion (UV)
layout(set = 0, binding = 2) uniform sampler2D uHistory;  // previous TAA result

void main() {
    vec2 texel = 1.0 / vec2(textureSize(uCurrent, 0));
    vec3 cur = texture(uCurrent, inUv).rgb;

    // Neighborhood clamp: reprojected history is clamped to the min/max of the
    // current 3x3 so stale/ghosted pixels are rejected when content changes.
    vec3 mn = cur;
    vec3 mx = cur;
    for (int y = -1; y <= 1; ++y) {
        for (int x = -1; x <= 1; ++x) {
            vec3 c = texture(uCurrent, inUv + vec2(float(x), float(y)) * texel).rgb;
            mn = min(mn, c);
            mx = max(mx, c);
        }
    }

    vec2 vel = texture(uVelocity, inUv).xy;
    vec3 hist = texture(uHistory, inUv - vel).rgb;
    vec3 clamped = clamp(hist, mn, mx);

    // Blend: keep most of the accumulated history, inject the current sample.
    const float feedback = 0.9;
    vec3 result = mix(clamped, cur, 1.0 - feedback);
    outColor = vec4(result, 1.0);
    outHistory = vec4(result, 1.0);
}
