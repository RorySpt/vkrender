#version 450

layout(location = 0) in vec2 inUv;
layout(location = 0) out vec4 outColor;

layout(binding = 0) uniform sampler2D uSceneColor;

void main() {
    vec3 hdr = texture(uSceneColor, inUv).rgb;
    // Reinhard tonemap; the sRGB swapchain applies the display curve.
    vec3 mapped = hdr / (hdr + vec3(1.0));
    outColor = vec4(mapped, 1.0);
}
