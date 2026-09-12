#version 450
#extension GL_EXT_nonuniform_qualifier : require

// The fragment stage of the depth-only passes, whose whole job is the alpha test.
//
// Masked materials have to be cut out identically everywhere their depth is used: the
// depth prepass the deferred lighting reads, the shadow cascades, and the G-Buffer. A
// fragment kept in one of those and dropped in another either leaves a hole where its
// depth was written or casts a shadow it is not part of -- the classic masked-foliage
// artifact. Sharing this shader is how they agree.
//
// It declares only the inputs the alpha test needs, at the locations the geometry stage
// puts them; the other varyings a full shading pass would carry are simply not read here.

#include "material.glsl"

layout(location = 0) in vec2 inUv;
layout(location = 3) in vec4 inColor;
layout(location = 4) in flat uint inTexIndex;
layout(location = 5) in flat vec4 inParams;
layout(location = 6) in flat vec4 inMaterial;

void main()
{
    MaterialSample material = sample_material(inUv, inTexIndex, inColor, inParams, inMaterial);
    if (!alpha_survives(material)) {
        discard;
    }
}
