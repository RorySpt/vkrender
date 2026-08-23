#version 450

layout(location = 0) out vec2 outUv;

// Fullscreen triangle (no vertex buffer): clip positions from the vertex index.
void main() {
    vec2 pos = vec2(float((gl_VertexIndex << 1) & 2), float(gl_VertexIndex & 2));
    outUv = pos;
    gl_Position = vec4(pos * 2.0 - 1.0, 0.0, 1.0);
}
