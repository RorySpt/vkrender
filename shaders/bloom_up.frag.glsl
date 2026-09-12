#version 450

layout(location = 0) in vec2 inUv;
layout(location = 0) out vec4 outColor;

layout(set = 0, binding = 0) uniform sampler2D uCoarse; // finer level, bilinear upsampled
layout(set = 0, binding = 1) uniform sampler2D uAdd;    // level at the target resolution

void main() {
    vec3 c = texture(uCoarse, inUv).rgb;
    vec3 a = texture(uAdd, inUv).rgb;
    outColor = vec4(c + a * 0.7, 1.0);
}
