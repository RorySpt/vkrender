#version 450

layout(location = 0) in vec2 inUv;
layout(location = 1) in vec3 inWorldPos;
layout(location = 2) in vec3 inWorldNormal;
layout(location = 3) in vec4 inColor;
layout(location = 0) out vec4 outColor;

layout(set = 0, binding = 0) uniform sampler2D uTexture;
layout(set = 1, binding = 0) uniform SceneUBO {
    mat4 viewProj;
    vec4 cameraPos;
    vec4 lightDir;   // normalized direction toward the directional light
    vec4 lightColor;
    vec4 ambient;
} ubo;

void main() {
    vec3 n = normalize(inWorldNormal);
    vec3 toLight = normalize(ubo.lightDir.xyz);
    float ndotl = max(dot(n, toLight), 0.0);
    vec3 base = texture(uTexture, inUv).rgb * inColor.rgb;
    vec3 color = base * (ubo.ambient.rgb + ubo.lightColor.rgb * ndotl);
    outColor = vec4(color, 1.0);
}
