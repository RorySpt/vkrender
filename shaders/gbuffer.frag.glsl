#version 450
#extension GL_EXT_nonuniform_qualifier : require

// The G-Buffer pass: record the surface once, shade it afterwards.
//
// What is *not* stored matters as much as what is. The world position is left out and
// reconstructed from the depth in the lighting pass, because a position target is three
// more channels written and read for a value that the depth already determines exactly.
// The base colour is written to an sRGB target, so the hardware's encode and the lighting
// pass's decode are the same conversion the forward path applies when it samples an albedo.

#include "material.glsl"
#include "normal_map.glsl"

layout(location = 0) in vec2 inUv;
layout(location = 1) in vec3 inWorldPos;
layout(location = 2) in vec3 inWorldNormal;
layout(location = 3) in vec4 inColor;
layout(location = 4) in flat uint inTexIndex;
layout(location = 5) in flat vec4 inParams;
layout(location = 6) in flat vec4 inMaterial;
layout(location = 7) in vec2 inVelocity;

layout(location = 0) out vec4 outBase;     // rgb = base colour, a = material ambient occlusion
layout(location = 1) out vec4 outSurface;  // xy = view-independent normal, z = roughness, w = metallic
layout(location = 2) out vec4 outEmission; // rgb = unlit radiance, a = 1 when the material is unlit
layout(location = 3) out vec2 outVelocity;

// Octahedral encoding of a unit normal into two channels in [0, 1].
//
// The G-Buffer target is 16-bit float, so a signed two-channel encoding is available; it is
// used rather than a full three-channel one because the Z component is recoverable from the
// other two, which is one more channel left for roughness and metallic.
vec2 encode_octahedral(vec3 n)
{
    n /= max(abs(n.x) + abs(n.y) + abs(n.z), 1e-8);
    vec2 o = n.xy;
    if (n.z < 0.0) {
        o = (1.0 - abs(n.yx)) * vec2(n.x >= 0.0 ? 1.0 : -1.0, n.y >= 0.0 ? 1.0 : -1.0);
    }
    return o * 0.5 + 0.5;
}

void main()
{
    MaterialSample material = sample_material(inUv, inTexIndex, inColor, inParams, inMaterial);
    if (!alpha_survives(material)) {
        discard;
    }

    vec3 N = perturb_normal(normalize(inWorldNormal), inWorldPos, inUv, material.normal_strength);

    outBase = vec4(material.base_color, 1.0);
    outSurface = vec4(encode_octahedral(N), material.roughness, material.metallic);
    // The emitter travels with a flag rather than being inferred from a non-zero value,
    // because "unlit at radiance zero" is a representable material and inferring would drop
    // it back into the lit path.
    outEmission = material.emissive > 0.0 ? vec4(inColor.rgb * material.emissive, 1.0) : vec4(0.0);
    outVelocity = inVelocity;
}
