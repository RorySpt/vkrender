#version 450

layout(location = 0) in vec2 inUv;
layout(location = 0) out vec4 outColor;

layout(binding = 0) uniform sampler2D uTexture;

void main() {
    vec3 albedo = texture(uTexture, inUv).rgb;
    outColor = vec4(albedo, 1.0);
}
