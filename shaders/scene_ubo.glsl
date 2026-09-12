#ifndef VKENGINE_SCENE_UBO_GLSL
#define VKENGINE_SCENE_UBO_GLSL

// The per-frame uniform block and the point-light array, declared once for every stage that
// reads them.
//
// This file exists because the two stages of the forward pass had *different* copies of the
// same block: the fragment stage declared texture_slots and the vertex stage stopped at
// misc. That happens to be harmless while the vertex stage only touches the first two
// matrices, and stops being harmless the moment anything reads a field past the point where
// the two declarations diverge -- and the hybrid path added exactly such a field. One
// declaration removes the question.

layout(set = 1, binding = 0) uniform SceneUBO {
    mat4 view_proj;
    mat4 prev_view_proj;
    vec4 jitter;        // xy = current NDC jitter (TAA)
    vec4 prev_jitter;   // xy = previous frame's NDC jitter
    mat4 light_vp;      // cascade 0 light view-projection
    vec4 camera_pos;
    vec4 light_dir;     // normalized direction toward the directional light
    vec4 light_color;
    vec4 ambient;
    mat4 light_vp1;     // cascade 1
    mat4 light_vp2;     // cascade 2
    vec4 cascade_splits; // xyz = cascade far-plane depths, w = 1/shadowMapSize
    vec4 misc;           // x = object count, y = point light count, z = tile size px, w = tiles_x
    vec4 texture_slots;  // x = the normal map's bindless slot (kProceduralTextureSlots)
    // The inverse of view_proj, jitter included.
    //
    // The deferred resolve turns a depth and a screen coordinate back into a world position
    // with it. It is carried rather than derived because inverting a matrix per pixel costs
    // more than the lighting that needs the answer, and because it has to be the *jittered*
    // matrix: the depth it inverts was produced with that jitter, so reconstructing with the
    // unjittered one would place every surface half a pixel away from where it was drawn.
    mat4 inv_view_proj;
    // x = how many shadow texels the cascade edge takes to fade out.
    //
    // It is a parameter rather than a literal in lighting.glsl because it has to be tuned against
    // the cascade it applies to, and one constant cannot serve all three. The value it replaced --
    // 32 texels -- was reasonable for the near cascade, whose texels cover centimetres; at the far
    // cascade a texel covers tens of centimetres, so the same 32 texels is a band a few pixels
    // wide on screen, and the cascade's square edge reads as a hard line ruled across the ground
    // instead of as the gradient it was meant to be.
    vec4 shadow_params;
} ubo;

struct PointLight {
    vec4 pos;   // xyz = world position, w = influence radius
    vec4 color; // rgb = color, w = intensity
};

// Runtime-sized rather than a fixed array bound.
//
// The length is the number of lights that were actually uploaded, so no invocation can read
// past what the CPU wrote, and .length() is the only answer to "how many lights are there".
// Both halves of that matter: the upload used to clamp the scene to a constant while the
// shaders looped over the scene's own count from the UBO, so a scene with more lights than
// the constant had every invocation read whatever happened to follow the buffer.
layout(set = 3, binding = 0) readonly buffer LightsBuffer {
    PointLight lights[];
} lightsBuf;

#endif // VKENGINE_SCENE_UBO_GLSL
