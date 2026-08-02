#version 450

layout(location = 0) in vec2 inUv;
layout(location = 0) out vec4 outColor;

layout(set = 0, binding = 0) uniform sampler2D uSceneColor;

layout(push_constant) uniform PushConstants {
    vec4 params; // x = exposure
} pc;

void main() {
    vec3 hdr = texture(uSceneColor, inUv).rgb * pc.params.x;
    // Reinhard tonemap; the sRGB swapchain applies the display curve.
    vec3 mapped = hdr / (hdr + vec3(1.0));
    outColor = vec4(mapped, 1.0);
}
