#version 450

layout(location = 0) in vec3 inPos;
layout(location = 3) in mat4 inModel;   // consumes locations 3..6

layout(push_constant) uniform PushConstants {
    mat4 lightVP;
} pc;

void main() {
    gl_Position = pc.lightVP * inModel * vec4(inPos, 1.0);
}
