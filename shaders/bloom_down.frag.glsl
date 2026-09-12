#version 450

layout(location = 0) in vec2 inUv;
layout(location = 0) out vec4 outColor;

layout(set = 0, binding = 0) uniform sampler2D uSrc;

layout(push_constant) uniform PushConstants {
    vec4 params; // x = exposure, y = threshold, z = soft knee, w = prefilter enabled
} pc;

// Soft-knee highlight extraction, applied per source texel BEFORE filtering.
// Thresholding after the tent filter let a single very bright texel leak energy
// into (and dominate) its whole 6x6 footprint, so isolated highlights produced
// hard-edged rings that moved with the camera.
vec3 extract_highlight(vec3 c) {
    float brightness = max(max(c.r, c.g), c.b);
    float knee = max(pc.params.z, 1e-4);
    float soft = clamp(brightness - pc.params.y + knee, 0.0, 2.0 * knee);
    soft = soft * soft / (4.0 * knee + 1e-4);
    float contribution = max(brightness - pc.params.y, soft) / max(brightness, 1e-4);
    return c * contribution;
}

void main() {
    vec2 texel = 1.0 / vec2(textureSize(uSrc, 0));
    // Exposure is applied here, before the threshold, so the user's exposure
    // setting actually changes what counts as a highlight. It is applied exactly
    // once in the whole chain.
    float exposure = pc.params.x;
    bool prefilter = pc.params.w > 0.5;

    // 9-tap tent filter over the source texel grid; combined with the 2x
    // downscale it covers a 6x6 source footprint, giving a wide soft glow. Later
    // levels preserve the already-prefiltered energy instead of re-thresholding.
    vec3 acc = vec3(0.0);
    float weight_sum = 0.0;
    const float kWeights[9] = float[9](4.0, 2.0, 2.0, 2.0, 2.0, 1.0, 1.0, 1.0, 1.0);
    const vec2 kOffsets[9] = vec2[9](
        vec2(0.0, 0.0), vec2(1.0, 0.0), vec2(-1.0, 0.0), vec2(0.0, 1.0), vec2(0.0, -1.0),
        vec2(1.0, 1.0), vec2(-1.0, 1.0), vec2(1.0, -1.0), vec2(-1.0, -1.0));
    for (int i = 0; i < 9; ++i) {
        vec3 c = texture(uSrc, inUv + kOffsets[i] * texel).rgb * exposure;
        if (prefilter)
            c = extract_highlight(c);
        acc += c * kWeights[i];
        weight_sum += kWeights[i];
    }
    vec3 bloom = acc / max(weight_sum, 1e-4);

    // Suppress fireflies: a single extreme texel (a specular highlight, or the sun
    // disc in the environment) would otherwise flicker as it lands on different
    // mip levels of the tent filter.
    bloom = min(bloom, vec3(32.0));
    outColor = vec4(max(bloom, vec3(0.0)), 1.0);
}
