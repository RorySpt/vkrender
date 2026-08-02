#version 450

layout(location = 0) in vec3 inPos;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec2 inUv;

struct ObjectData {
    mat4 model;
    vec4 color;
    vec4 params;  // x = texture index, y = metallic, z = roughness
    vec4 bounds;
    uint meshId;
    uint pad0;
    uint pad1;
    uint pad2;
};

layout(set = 1, binding = 0) uniform SceneUBO {
    mat4 viewProj;
    mat4 lightVP;
    vec4 cameraPos;
    vec4 lightDir;   // normalized direction toward the directional light
    vec4 lightColor;
    vec4 ambient;
    vec4 misc;       // x = object count
} ubo;

layout(set = 2, binding = 0) readonly buffer ObjectBuffer {
    ObjectData objects[];
} objectBuffer;

layout(location = 0) out vec2 outUv;
layout(location = 1) out vec3 outWorldPos;
layout(location = 2) out vec3 outWorldNormal;
layout(location = 3) out vec4 outColor;
layout(location = 4) out flat uint outTexIndex;
layout(location = 5) out vec2 outMaterial; // metallic, roughness

void main() {
    ObjectData obj = objectBuffer.objects[gl_InstanceIndex];
    vec4 world = obj.model * vec4(inPos, 1.0);
    gl_Position = ubo.viewProj * world;
    outWorldPos = world.xyz;
    outWorldNormal = mat3(obj.model) * inNormal;
    outUv = inUv;
    outColor = obj.color;
    outTexIndex = uint(obj.params.x);
    outMaterial = obj.params.yz;
}
