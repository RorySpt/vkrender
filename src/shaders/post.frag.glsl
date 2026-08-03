#version 450

layout(location = 0) in vec2 inUv;
layout(location = 0) out vec4 outColor;

layout(set = 0, binding = 0) uniform sampler2D uSceneColor;

layout(push_constant) uniform PushConstants {
    vec4 params; // x = exposure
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
    vec3 hdr = texture(uSceneColor, inUv).rgb * pc.params.x;
    vec3 mapped = acesFilmic(hdr);
    outColor = vec4(mapped, 1.0);
}
