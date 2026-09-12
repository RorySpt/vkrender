#version 450
#extension GL_EXT_nonuniform_qualifier : require

// The forward colour pass: opaque (and masked) geometry shaded in place.
//
// It shares every lighting function with the deferred resolve -- the BRDF, the cascade
// lookup, the point-light cluster walk and the IBL are all in lighting.glsl -- so the two
// paths differ in *when* a surface is shaded, not in how. That is what makes the forward
// path a usable reference for the deferred one instead of a second implementation.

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
layout(location = 1) out vec2 outVelocity;

// The ambient occlusion the screen-space pass produced, applied to the indirect term only.
layout(set = 4, binding = 0) uniform sampler2D uAo;

void main()
{
    MaterialSample material = sample_material(inUv, inTexIndex, inColor, inParams, inMaterial);
    if (!alpha_survives(material)) {
        discard;
    }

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
    // An emitter is rendered unlit at its own radiance, from the instance colour rather
    // than the albedo: light markers carry their value in the colour and their texture is
    // incidental.
    surface.unlit = material.emissive > 0.0;
    surface.unlit_radiance = inColor.rgb * material.emissive;

    outColor = vec4(shade_surface(surface, V), 0.0);
    outVelocity = inVelocity;
}
