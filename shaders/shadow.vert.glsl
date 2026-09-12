#version 450
#extension GL_EXT_nonuniform_qualifier : require

// The cascade depth stage. It is the geometry stage's transform with the light's matrix
// instead of the camera's, and it carries the material fields the alpha test needs so a
// masked fragment is cut out of the shadow map exactly as it is cut out of the image.

#include "material.glsl"
#include "scene_object.glsl"

layout(location = 0) in vec3 inPos;
layout(location = 1) in vec2 inOctNormal;
layout(location = 2) in vec2 inUv;

layout(location = 0) out vec2 outUv;
layout(location = 3) out vec4 outColor;
layout(location = 4) out flat uint outTexIndex;
layout(location = 5) out flat vec4 outParams;
layout(location = 6) out flat vec4 outMaterial;

layout(push_constant) uniform PushConstants {
    mat4 light_vp;
} pc;

void main()
{
    ObjectData obj = objectBuffer.objects[gl_InstanceIndex];
    gl_Position = pc.light_vp * obj.model * vec4(inPos, 1.0);

    outUv = inUv;
    outColor = obj.color;
    outTexIndex = uint(obj.params.x);
    outParams = obj.params;
    outMaterial = obj.material;
}
