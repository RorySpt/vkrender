#version 450

layout(location = 0) in vec2 inUv;
layout(location = 0) out vec4 outColor;

layout(set = 0, binding = 0) uniform sampler2D uSrc;

layout(push_constant) uniform PushConstants {
    vec4 params; // x = exposure, y = threshold, z = soft knee, w = prefilter enabled
} pc;

void main() {
    vec2 texel = 1.0 / vec2(textureSize(uSrc, 0));
    // 9-tap tent filter over the source texel grid; combined with the 2x
    // downscale it covers a 6x6 source footprint, giving a wide soft glow.
    vec3 acc = texture(uSrc, inUv).rgb * 4.0;
    acc += texture(uSrc, inUv + vec2( texel.x, 0.0)).rgb * 2.0;
    acc += texture(uSrc, inUv + vec2(-texel.x, 0.0)).rgb * 2.0;
    acc += texture(uSrc, inUv + vec2(0.0,  texel.y)).rgb * 2.0;
    acc += texture(uSrc, inUv + vec2(0.0, -texel.y)).rgb * 2.0;
    acc += texture(uSrc, inUv + vec2( texel.x,  texel.y)).rgb;
    acc += texture(uSrc, inUv + vec2(-texel.x,  texel.y)).rgb;
    acc += texture(uSrc, inUv + vec2( texel.x, -texel.y)).rgb;
    acc += texture(uSrc, inUv + vec2(-texel.x, -texel.y)).rgb;
    vec3 bloom = acc * (pc.params.x / 16.0);

    // Only the first downsample extracts highlights. Later levels preserve the
    // already-prefiltered energy instead of repeatedly applying the threshold.
    if (pc.params.w > 0.5) {
        float brightness = max(max(bloom.r, bloom.g), bloom.b);
        float knee = max(pc.params.z, 1e-4);
        float soft = clamp(brightness - pc.params.y + knee, 0.0, 2.0 * knee);
        soft = soft * soft / (4.0 * knee + 1e-4);
        float contribution = max(brightness - pc.params.y, soft) / max(brightness, 1e-4);
        bloom *= contribution;
    }
    outColor = vec4(bloom, 1.0);
}
