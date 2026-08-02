#version 450

layout(location = 0) in vec3 inPos;
layout(location = 1) in vec2 inUv;

layout(push_constant) uniform PushConstants {
    mat4 mvp;
} pc;

layout(location = 0) out vec2 outUv;

void main() {
    gl_Position = pc.mvp * vec4(inPos, 1.0);
    outUv = inUv;
}
