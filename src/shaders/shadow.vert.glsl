#version 450

layout(location = 0) in vec3 inPos;

struct ObjectData {
    mat4 model;
    mat4 prev_model;
    vec4 color;
    vec4 params;
    vec4 material;
    vec4 bounds;
    uint mesh_id;
    uint pad0;
    uint pad1;
    uint pad2;
};

layout(set = 0, binding = 0) readonly buffer ObjectBuffer {
    ObjectData objects[];
} objectBuffer;

layout(push_constant) uniform PushConstants {
    mat4 light_vp;
} pc;

void main() {
    ObjectData obj = objectBuffer.objects[gl_InstanceIndex];
    gl_Position = pc.light_vp * obj.model * vec4(inPos, 1.0);
}
