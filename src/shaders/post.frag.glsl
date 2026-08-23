#version 450

layout(location = 0) in vec2 inUv;
layout(location = 0) out vec4 outColor;

layout(set = 0, binding = 0) uniform sampler2D uSceneColor;
layout(set = 0, binding = 1) uniform sampler2D uAo;
layout(set = 0, binding = 2) uniform sampler2D uBloom; // half-res bloom result (bilinear)

layout(push_constant) uniform PushConstants {
    vec4 params; // x = exposure, y = bloom intensity, w = ao strength
    vec4 grade;  // x = contrast, y = saturation
    vec4 sharpen; // x = sharpen amount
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

void main() {
    vec2 texel = 1.0 / vec2(textureSize(uSceneColor, 0));
    vec3 hdr = texture(uSceneColor, inUv).rgb * pc.params.x;

    // Bloom: pre-filtered by the bloom pass at half resolution; bilinear
    // sampling upsamples it here.
    vec3 withBloom = hdr + texture(uBloom, inUv).rgb * pc.params.y;

    vec3 mapped = acesFilmic(withBloom);

    // Ambient occlusion: darken the image by the SSAO factor. The AO buffer
    // holds 1.0 = fully lit, 0.0 = fully occluded; strength lerps toward no-op.
    float ao = texture(uAo, inUv).r;
    mapped *= mix(1.0, ao, pc.params.w);

    // Color grading: contrast + saturation on the tonemapped result.
    vec3 c = mapped;
    c = (c - 0.5) * pc.grade.x + 0.5; // contrast
    float luma = dot(c, vec3(0.2126, 0.7152, 0.0722));
    c = mix(vec3(luma), c, pc.grade.y); // saturation

    // Sharpen: unsharp mask in the same (tonemapped) domain as the image, so
    // the high-pass detail is computed against what is actually displayed.
    if (pc.sharpen.x > 0.0) {
        vec3 sum = vec3(0.0);
        for (int dy = -1; dy <= 1; ++dy)
            for (int dx = -1; dx <= 1; ++dx)
                sum += acesFilmic(texture(uSceneColor, inUv + vec2(dx, dy) * texel).rgb * pc.params.x) *
                       mix(1.0, texture(uAo, inUv + vec2(dx, dy) * texel).r, pc.params.w);
        vec3 blurred = sum / 9.0;
        c += (mapped - blurred) * pc.sharpen.x;
    }

    outColor = vec4(max(c, 0.0), 1.0);
}
