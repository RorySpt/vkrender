#version 450

layout(location = 0) in vec2 inUv;
layout(location = 0) out vec4 outColor;

layout(set = 0, binding = 0) uniform sampler2D uSceneColor;
layout(set = 0, binding = 1) uniform sampler2D uAo;

layout(push_constant) uniform PushConstants {
    vec4 params; // x = exposure, y = bloom intensity, z = bloom threshold, w = ao strength
    vec4 grade;  // x = contrast, y = saturation, z = bloom radius (in pixels)
    vec4 sharpen; // x = sharpen amount, yzw = unused
} pc;

// Narkowicz ACES filmic approximation. Outputs linear color; the sRGB
// swapchain applies the display curve.
vec3 acesFilmic(vec3 x) {
    const float a = 2.51f;
    const float b = 0.03f;
    const float c = 2.43f;
    const float d = 0.59f;
    const float e = 0.14f;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

vec3 brightPass(vec3 c, float threshold) {
    float luma = dot(c, vec3(0.2126, 0.7152, 0.0722));
    return max(c - vec3(threshold), vec3(0.0)) * smoothstep(threshold, threshold * 1.2, luma);
}

// Single-pass Gaussian bloom: bright-pass the HDR then blur with a few taps at
// the given radius (in UV space). Good enough for a bloom glow without a
// separate down/up-sample ping-pong.
vec3 bloom(vec3 hdr, float threshold, float radiusPx) {
    vec2 texel = 1.0 / vec2(textureSize(uSceneColor, 0));
    // Bright-pass each sample then blur so only bright regions spread a glow.
    vec3 acc = brightPass(hdr, threshold);
    float total = 1.0;
    const int kTaps = 3;
    for (int i = 1; i <= kTaps; ++i) {
        float o = float(i) * radiusPx * texel.x;
        float w = 1.0 / (float(i) * float(i) + 1.0);
        acc += brightPass(texture(uSceneColor, inUv + vec2(o, 0.0)).rgb, threshold) * w;
        acc += brightPass(texture(uSceneColor, inUv - vec2(o, 0.0)).rgb, threshold) * w;
        acc += brightPass(texture(uSceneColor, inUv + vec2(0.0, o)).rgb, threshold) * w;
        acc += brightPass(texture(uSceneColor, inUv - vec2(0.0, o)).rgb, threshold) * w;
        total += 4.0 * w;
    }
    return acc / total;
}

void main() {
    vec2 texel = 1.0 / vec2(textureSize(uSceneColor, 0));
    vec3 hdr = texture(uSceneColor, inUv).rgb * pc.params.x;

    // Bloom: bright-passed, blurred glow added back to the HDR.
    vec3 bloomLight = bloom(hdr, pc.params.z, pc.grade.z);
    vec3 withBloom = hdr + bloomLight * pc.params.y;

    vec3 mapped = acesFilmic(withBloom);

    // Ambient occlusion: darken the image by the SSAO factor. The AO buffer
    // holds 1.0 = fully lit, 0.0 = fully occluded; strength lerps toward no-op.
    float ao = texture(uAo, inUv).r;
    float aoFactor = mix(1.0, ao, pc.params.w);
    mapped *= aoFactor;

    // Color grading: contrast + saturation on the tonemapped result.
    vec3 c = mapped;
    c = (c - 0.5) * pc.grade.x + 0.5; // contrast
    float luma = dot(c, vec3(0.2126, 0.7152, 0.0722));
    c = mix(vec3(luma), c, pc.grade.y); // saturation

    // Sharpen: unsharp mask using a 3x3 neighborhood (amount in pc.sharpen.x).
    if (pc.sharpen.x > 0.0) {
        vec3 sum = vec3(0.0);
        for (int dy = -1; dy <= 1; ++dy)
            for (int dx = -1; dx <= 1; ++dx)
                sum += texture(uSceneColor, inUv + vec2(dx, dy) * texel).rgb * pc.params.x;
        vec3 blurred = sum / 9.0;
        c += (mapped - blurred) * pc.sharpen.x;
    }

    outColor = vec4(max(c, 0.0), 1.0);
}
