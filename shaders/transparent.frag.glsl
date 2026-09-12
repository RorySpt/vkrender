#version 450
#extension GL_EXT_nonuniform_qualifier : require

// The forward path's transparent draw, shaded with the same lighting as everything else.
//
// It is its own fragment stage rather than a flag on the opaque one because it writes a
// different attachment set: one colour target, no motion vectors. The motion-vector target
// belongs to the opaque image, and a blended draw that wrote it would be recording the
// vector of a surface whose colour is only partly there -- which the temporal pass would
// then reproject as if it were the visible one.
//
// The alpha it outputs is the material's opacity, and the blend state accumulates it into
// the target's alpha channel with the standard over rule. That accumulated coverage is what
// tells the temporal pass how much of a pixel came from a blended surface; it is a weight,
// not a substitute for a motion vector.

#include "lighting.glsl"

layout(location = 0) in vec2 inUv;
layout(location = 1) in vec3 inWorldPos;
layout(location = 2) in vec3 inWorldNormal;
layout(location = 3) in vec4 inColor;
layout(location = 4) in flat uint inTexIndex;
layout(location = 5) in flat vec4 inParams;
layout(location = 6) in flat vec4 inMaterial;
layout(location = 7) in vec2 inVelocity;

layout(location = 0) out vec4 outColor;

layout(set = 4, binding = 0) uniform sampler2D uAo;

void main()
{
    MaterialSample material = sample_material(inUv, inTexIndex, inColor, inParams, inMaterial);
    vec3 N = perturb_normal(normalize(inWorldNormal), inWorldPos, inUv, material.normal_strength);
    vec3 V = normalize(ubo.camera_pos.xyz - inWorldPos);

    Surface surface;
    surface.position = inWorldPos;
    surface.normal = N;
    surface.base_color = material.base_color;
    surface.f0 = mix(vec3(0.04), material.base_color, material.metallic);
    surface.diffuse = material.base_color;
    surface.metallic = material.metallic;
    surface.roughness = material.roughness;
    surface.ao = texture(uAo, inUv).r;
    surface.unlit = material.emissive > 0.0;
    surface.unlit_radiance = inColor.rgb * material.emissive;

    outColor = vec4(shade_surface(surface, V), material.alpha);
}
