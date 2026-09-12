#ifndef VKENGINE_NORMAL_MAP_GLSL
#define VKENGINE_NORMAL_MAP_GLSL

// Tangent-space normal perturbation, fragment stage only.
//
// It lives apart from material.glsl because it uses screen-space derivatives: the vertex
// stage includes the material header for the alpha test, and a single dFdx there is a
// compile error rather than an unused function -- GLSL resolves the overloads in every
// shader that includes the source.

#include "material.glsl"

// Perturb the surface normal with the material's tangent-space normal map.
//
// The tangent frame comes from screen-space derivatives rather than from a vertex tangent
// attribute, which is what the geometry format supports. Three degenerate cases are handled
// explicitly instead of being left to produce a NaN or a wrong answer:
//
//   * a quad that straddles a geometric silhouette. Derivatives are taken over a 2x2 quad, so on
//     an edge they describe two different surfaces at once -- the position derivative contains a
//     depth jump, the tangent frame it builds has nothing to do with either surface, and the
//     sampled normal can point anywhere. In the image that is a bright outline pixel: the normal
//     swings toward the light or the sky while its neighbours do not, and because the temporal
//     pass jitters which pixel lands on the edge, the outline sparkles. The test is whether the
//     plane the derivatives span still agrees with the interpolated normal;
//   * zero-area UV derivatives (a UV seam, or a face seen exactly edge-on) make the tangent
//     unbounded, so the unperturbed normal is returned;
//   * a tangent parallel to the normal makes B zero, which the cross product already collapses --
//     the normalize below would divide by zero on the *result* rather than the input, so the
//     length is checked.
vec3 perturb_normal(vec3 N, vec3 world_pos, vec2 uv, float strength)
{
    if (strength <= 0.0) {
        return N;
    }
    vec2 duv1 = dFdx(uv);
    vec2 duv2 = dFdy(uv);
    float determinant = duv1.x * duv2.y - duv2.x * duv1.y;
    if (abs(determinant) < 1e-12) {
        return N;
    }
    vec3 dp1 = dFdx(world_pos);
    vec3 dp2 = dFdy(world_pos);

    // Does this quad describe one surface?
    //
    // On a smooth patch the two position derivatives span the tangent plane, so their cross
    // product is parallel to the normal -- however the surface is oriented and whichever way the
    // screen axes happen to run across it. Across a silhouette the depth step tilts that plane,
    // and the cross product falls away from the normal instead. The comparison uses the absolute
    // dot product because the sign depends on the winding and the screen orientation, neither of
    // which is what is being tested.
    vec3 derived = cross(dp1, dp2);
    float derived_length = length(derived);
    if (derived_length > 1e-20) {
        if (abs(dot(derived / derived_length, N)) < 0.25) {
            return N;
        }
    }

    vec3 T = dp1 * duv2.y - dp2 * duv1.y;
    if (dot(T, T) < 1e-16) {
        return N;
    }
    T = normalize(T);
    vec3 B = cross(N, T);
    if (dot(B, B) < 1e-16) {
        return N;
    }
    B = normalize(B);
    // The normal map's bindless slot comes from the UBO instead of a literal: the slot
    // order lives in kProceduralTextureSlots, and a literal in a shader is a second copy
    // of that table, which went stale once already.
    vec3 tn = texture(uTextures[int(ubo.texture_slots.x)], uv).xyz * 2.0 - 1.0;
    tn.xy *= strength;
    if (dot(tn, tn) < 1e-12) {
        return N;
    }
    tn = normalize(tn);
    return normalize(T * tn.x + B * tn.y + N * tn.z);
}


#endif // VKENGINE_NORMAL_MAP_GLSL
