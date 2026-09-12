#ifndef VKENGINE_MATERIAL_GLSL
#define VKENGINE_MATERIAL_GLSL

#include "bindless.glsl"
#include "scene_ubo.glsl"

// Alpha modes, mirroring AlphaMode in scene/scene_data.hpp. The values are the ones the
// runtime writes into the object record, so the two sides cannot disagree about which
// number means "mask".
const uint kAlphaOpaque = 0u;
const uint kAlphaMask = 1u;
const uint kAlphaBlend = 2u;

// One material's parameters for one fragment, as both the forward and the deferred path
// read them. The point of the struct is that the *alpha test and the normal perturbation
// are the same code* in every pass that draws geometry: the G-Buffer, the forward colour
// pass, the depth prepass and the shadow pass all have to agree, because a masked fragment
// kept in one and dropped in another either leaves a hole where its depth was written or
// shadows a surface it is not part of.
struct MaterialSample {
    vec3 base_color;
    float alpha;
    float metallic;
    float roughness;
    float normal_strength;
    float alpha_cutoff;
    uint alpha_mode;
    float emissive;
};

MaterialSample sample_material(vec2 uv, uint tex_index, vec4 color, vec4 params, vec4 material_params)
{
    MaterialSample material;
    vec4 albedo = texture(uTextures[nonuniformEXT(tex_index)], uv) * color;
    material.base_color = albedo.rgb;
    material.alpha = albedo.a;
    material.metallic = clamp(params.y, 0.0, 1.0);
    // A perfectly smooth surface produces a specular lobe narrower than a pixel, which
    // reads as fireflies rather than as a highlight; the same 0.04 floor the direct
    // lighting has always applied.
    material.roughness = clamp(params.z, 0.04, 1.0);
    material.emissive = params.w;
    material.normal_strength = material_params.x;
    material.alpha_cutoff = material_params.y;
    // Rounded rather than truncated: the value arrived as a float in an interpolated-free
    // (flat) varying, but a float-to-uint cast of 1.9999999 is 1.
    material.alpha_mode = uint(material_params.z + 0.5);
    return material;
}

// Whether this fragment survives the material's alpha test.
//
// Only Mask discards: an opaque material's alpha is not part of its appearance, and a
// blended one is not drawn by any pass that calls this.
bool alpha_survives(MaterialSample material)
{
    return material.alpha_mode != kAlphaMask || material.alpha >= material.alpha_cutoff;
}

#endif // VKENGINE_MATERIAL_GLSL
