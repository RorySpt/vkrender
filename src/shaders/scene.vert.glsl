#version 450

layout(location = 0) in vec3 inPos;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec2 inUv;
layout(location = 3) in mat4 inModel;   // consumes locations 3..6
layout(location = 7) in vec4 inColor;

layout(set = 1, binding = 0) uniform SceneUBO {
    mat4 viewProj;
    vec4 cameraPos;
    vec4 lightDir;   // normalized direction toward the directional light
    vec4 lightColor;
    vec4 ambient;
} ubo;

layout(location = 0) out vec2 outUv;
layout(location = 1) out vec3 outWorldPos;
layout(location = 2) out vec3 outWorldNormal;
layout(location = 3) out vec4 outColor;

void main() {
    vec4 world = inModel * vec4(inPos, 1.0);
    gl_Position = ubo.viewProj * world;
    outWorldPos = world.xyz;
    outWorldNormal = mat3(inModel) * inNormal;
    outUv = inUv;
    outColor = inColor;
}
