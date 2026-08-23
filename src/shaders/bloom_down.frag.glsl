#version 450

layout(location = 0) in vec2 inUv;
layout(location = 0) out vec4 outColor;

layout(set = 0, binding = 0) uniform sampler2D uSrc;

layout(push_constant) uniform PushConstants {
    vec4 params; // x = exposure scale (1.0 after the first stage)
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
    outColor = vec4(acc * (pc.params.x / 16.0), 1.0);
}
