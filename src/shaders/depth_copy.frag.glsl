#version 450

// Copies the resolved scene depth into a persistent image, verbatim.
//
// The copy exists so the cull pass on the *next* frame can compare an instance's depth
// against what the previous frame actually left on screen -- the occlusion estimate. A
// pass is used rather than vkCmdCopyImage because the source is a depth image and the
// destination is a colour image sampled with textureLod: a shader avoids relying on
// depth-to-colour copy support, at the cost of one full-screen draw.

layout(location = 0) in vec2 inUv;
layout(location = 0) out float outDepth;

layout(set = 0, binding = 0) uniform sampler2D sceneDepth;

void main() {
    outDepth = textureLod(sceneDepth, inUv, 0.0).r;
}
