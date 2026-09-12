#ifndef VKENGINE_LIGHTING_GLSL
#define VKENGINE_LIGHTING_GLSL

#include "light_tiles.glsl"
#include "material.glsl"
#include "normal_map.glsl"

// The image-based lighting resources, at the bindings the renderer writes them to.
layout(set = 0, binding = 1) uniform sampler2DArrayShadow uShadowMap;
layout(set = 0, binding = 2) uniform samplerCube uIrradiance;
layout(set = 0, binding = 3) uniform samplerCube uPrefilter;
layout(set = 0, binding = 4) uniform sampler2D uBrdfLut;

const float kPi = 3.14159265359;
const float kMaxReflectionLod = 7.0;

vec3 fresnel_schlick(float cos_theta, vec3 f0)
{
    return f0 + (1.0 - f0) * pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
}

// The same term with the reflectance a rough surface can actually reach.
//
// The plain Schlick form takes every surface to full reflectance at grazing angles. That is right
// for a mirror and wrong for everything else, and the difference is not subtle: this scene's ground
// is a dielectric at roughness 0.92, and with the plain form its grazing reflection was computed as
// if it were polished -- a sheet of white sky across the horizon, with the surface's own colour
// left underneath it. Capping the grazing term at 1 - roughness is the standard correction, and it
// is what keeps what a surface reflects from outshining what it is.
//
// It applies to the *indirect* term only. A direct light's reflection genuinely does approach one
// at grazing incidence whatever the roughness is, because the microfacets facing that light are the
// ones that reflect it; the environment arrives from every direction at once, so a rough surface
// averages over facets that do not.
vec3 fresnel_schlick_roughness(float cos_theta, vec3 f0, float roughness)
{
    return f0 + (max(vec3(1.0 - roughness), f0) - f0) * pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
}

float distribution_ggx(vec3 N, vec3 H, float roughness)
{
    float a = roughness * roughness;
    float a2 = a * a;
    float ndoth = max(dot(N, H), 0.0);
    float denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
    return a2 / max(kPi * denom * denom, 1e-8);
}

float geometry_schlick_ggx(float ndotv, float roughness)
{
    float r = roughness + 1.0;
    float k = (r * r) / 8.0;
    return ndotv / max(ndotv * (1.0 - k) + k, 1e-8);
}

float geometry_smith(vec3 N, vec3 V, vec3 L, float roughness)
{
    return geometry_schlick_ggx(max(dot(N, V), 0.0), roughness) *
           geometry_schlick_ggx(max(dot(N, L), 0.0), roughness);
}

// The material's response to one light direction, without the incident radiance or the
// cosine term: the caller multiplies by both. Written once so the forward and the deferred
// path evaluate the same BRDF rather than two copies of it that agree until one is edited.
vec3 evaluate_brdf(vec3 N, vec3 V, vec3 L, vec3 f0, vec3 diffuse, float metallic, float roughness)
{
    vec3 H = normalize(V + L);
    float ndotl = max(dot(N, L), 0.0);
    float ndotv = max(dot(N, V), 0.0);
    vec3 F = fresnel_schlick(max(dot(H, V), 0.0), f0);
    float ndf = distribution_ggx(N, H, roughness);
    float g = geometry_smith(N, V, L, roughness);
    vec3 specular = (ndf * g * F) / max(4.0 * ndotv * ndotl, 0.001);
    vec3 kd = (1.0 - F) * (1.0 - metallic);
    return kd * diffuse + specular;
}

// One cascade's shadow lookup: 4-tap PCF over the depth-array layer, faded out at the edge
// of the cascade's shadow volume.
//
// That volume is the light-space box the cascade was fitted to, and it is fitted to a slice
// of the *camera's* frustum -- so its edge is a property of where the camera stands, not of
// the scene. Outside it there is no depth to compare against, and returning "fully lit"
// there is right in value; what was wrong is the shape: the ground plane is far larger than
// any cascade, so a shadow that reaches the box edge stops along a hard line across the
// floor that belongs to the frustum. Fading the lookup out over the last few texels of the
// box turns the line into a gradient, measured in the shadow map's own texels so it is the
// same amount of penumbra whatever the cascade covers.
float sample_cascade(vec3 world_pos, mat4 lvp, int layer, mat2 tap_rotation)
{
    vec4 light_pos = lvp * vec4(world_pos, 1.0);
    vec3 ndc = light_pos.xyz / light_pos.w;
    vec3 uvz = vec3(ndc.xy * 0.5 + 0.5, ndc.z);
    float texel = ubo.cascade_splits.w;
    vec3 to_edge = min(uvz, 1.0 - uvz);
    float edge = min(min(to_edge.x, to_edge.y), to_edge.z);
    if (edge <= 0.0) {
        return 1.0;
    }
    const vec2 kOffsets[4] = vec2[4](vec2(-1.0, -1.0), vec2(1.0, -1.0), vec2(-1.0, 1.0), vec2(1.0, 1.0));
    float sum = 0.0;
    for (int i = 0; i < 4; ++i) {
        // The tap pattern is rotated per frame; see the rotation's construction in
        // compute_shadow for why.
        sum += texture(uShadowMap, vec4(uvz.xy + (tap_rotation * kOffsets[i]) * texel * 0.5, float(layer), uvz.z));
    }
    // The fade is measured in shadow texels, so it is the same amount of penumbra whatever the
    // cascade covers -- but "the same in texels" is a very different number of *pixels* for the
    // near cascade than for the far one. See ubo.shadow_params.
    float fade_texels = max(ubo.shadow_params.x, 1.0);
    float fade = smoothstep(0.0, fade_texels * texel, edge);
    return mix(1.0, sum * 0.25, fade);
}

// Cascade selection by camera-space depth, blending the last ~15% of each cascade into the
// next so the split seams are invisible.
//
// The depth is the camera-space forward distance rather than the Euclidean distance to the
// eye: under a perspective projection clip.w == -viewZ, which is the quantity the split
// distances were computed from. The Euclidean length diverges toward the screen edges and
// mis-selects the cascade at the seams.
float compute_shadow(vec3 world_pos)
{
    // Rotate this frame's four taps by an angle derived from the frame's own subpixel jitter.
    //
    // A fixed tap pattern gives a shadow edge a fixed stair, and the temporal accumulator
    // converges to whatever it is fed: with the same stair every frame it converges to the stair.
    // Rotating the pattern turns the four taps into a sequence of stencils whose average is the
    // edge, which is what the accumulator can then resolve -- the same argument as the camera
    // jitter one level up, applied to the shadow lookup instead of the geometry.
    //
    // It also covers the one discontinuity cascades cannot avoid. The light matrix is snapped to
    // whole shadow texels so that the map does not swim while the camera moves, which means it
    // changes in steps; a tap pattern that moves every frame smooths those steps out instead of
    // replaying them, and a step is exactly what a cascade boundary crossing looks like when the
    // camera pulls back.
    //
    // The jitter is a Halton point in NDC, so it is different every frame and deterministic given
    // the frame count -- which is what makes this reproducible as well as smooth.
    float angle = (ubo.jitter.x * 127.1 + ubo.jitter.y * 311.7) * 6.2831853;
    float ca = cos(angle);
    float sa = sin(angle);
    mat2 tap_rotation = mat2(ca, -sa, sa, ca);

    float view_depth = (ubo.view_proj * vec4(world_pos, 1.0)).w;
    if (view_depth < ubo.cascade_splits.x) {
        float blend = smoothstep(ubo.cascade_splits.x * 0.85, ubo.cascade_splits.x, view_depth);
        return mix(sample_cascade(world_pos, ubo.light_vp, 0, tap_rotation),
                   sample_cascade(world_pos, ubo.light_vp1, 1, tap_rotation), blend);
    }
    if (view_depth < ubo.cascade_splits.y) {
        float blend = smoothstep(ubo.cascade_splits.y * 0.85, ubo.cascade_splits.y, view_depth);
        return mix(sample_cascade(world_pos, ubo.light_vp1, 1, tap_rotation),
                   sample_cascade(world_pos, ubo.light_vp2, 2, tap_rotation), blend);
    }
    return sample_cascade(world_pos, ubo.light_vp2, 2, tap_rotation);
}

// Ambient occlusion scales the indirect term only.
//
// It used to be multiplied into the finished image, which darkened sunlight, point lights,
// emissive geometry and the sky backdrop along with the ambient light -- the opposite of
// what an occlusion term means. The environment cubemaps are sampled with the coordinate
// convention the IBL builder wrote them in (y negated), which is why the two lookups
// negate the normal's y and the reflection's y rather than using them directly.
vec3 evaluate_ibl(vec3 N, vec3 V, vec3 f0, vec3 diffuse, float metallic, float roughness, float ao)
{
    // The roughness-aware term, not the plain one: see fresnel_schlick_roughness.
    vec3 F = fresnel_schlick_roughness(max(dot(N, V), 0.0), f0, roughness);
    vec3 kd = (1.0 - F) * (1.0 - metallic);
    vec3 irradiance = max(texture(uIrradiance, vec3(N.x, -N.y, N.z)).rgb, vec3(0.0));
    vec3 R = reflect(-V, N);
    vec3 prefiltered =
        max(textureLod(uPrefilter, vec3(R.x, -R.y, R.z), roughness * kMaxReflectionLod).rgb, vec3(0.0));
    vec2 brdf = max(texture(uBrdfLut, vec2(max(dot(N, V), 0.0), roughness)).rg, vec2(0.0));
    vec3 specular = prefiltered * (F * brdf.x + brdf.y);
    return max((kd * irradiance * diffuse + specular) * ubo.ambient.rgb, vec3(0.0)) * ao;
}

// The surface a shading evaluation works on, filled from the G-Buffer by the deferred path
// and from interpolated varyings by the forward one.
struct Surface {
    vec3 position;
    vec3 normal;
    vec3 base_color;
    vec3 f0;
    vec3 diffuse;
    float metallic;
    float roughness;
    float ao;
    // A material that carries an HDR emitter is rendered unlit at that radiance: light
    // markers and translucent accents are authored this way, and shading them as diffuse
    // surfaces would make them depend on the scene's lighting instead of on their own value.
    bool unlit;
    vec3 unlit_radiance;
};

vec3 point_light_contribution(Surface s, vec3 V, PointLight light)
{
    vec3 to_light = light.pos.xyz - s.position;
    float dist = length(to_light);
    float radius = max(light.pos.w, 1e-4);
    float normalized_dist = dist / radius;
    if (normalized_dist >= 1.0) {
        return vec3(0.0);
    }
    vec3 L = to_light / max(dist, 1e-4);
    float ndotl = max(dot(s.normal, L), 0.0);
    if (ndotl <= 0.0) {
        return vec3(0.0);
    }
    // The cluster treats the radius as a finite influence boundary. Fading to zero before
    // it means entering or leaving a screen tile can never expose the rectangular footprint
    // of the light list.
    float range_fade = 1.0 - smoothstep(0.75, 1.0, normalized_dist);
    float attenuation = range_fade / (1.0 + normalized_dist * normalized_dist);
    vec3 brdf = evaluate_brdf(s.normal, V, L, s.f0, s.base_color, s.metallic, s.roughness);
    return brdf * light.color.rgb * light.color.w * attenuation * ndotl;
}

vec3 shade_point_lights(Surface s, vec3 V)
{
    const uint light_total = uint(lightsBuf.lights.length());
    if (light_total == 0u) {
        return vec3(0.0);
    }

    uint count = 0u;
    uint start = 0u;
    bool overflow = false;
    tile_lights(count, start, overflow);

    vec3 sum = vec3(0.0);
    if (overflow) {
        // This tile held more lights than its list can carry, so the list is not the whole
        // story and every light is tested instead. Slower for that tile, identical image.
        for (uint i = 0u; i < light_total; ++i) {
            sum += point_light_contribution(s, V, lightsBuf.lights[i]);
        }
        return sum;
    }
    for (uint k = 0u; k < count; ++k) {
        uint index = lightIndices[start + k];
        if (index >= light_total) {
            continue;
        }
        sum += point_light_contribution(s, V, lightsBuf.lights[index]);
    }
    return sum;
}

// Direct + point + indirect lighting for one surface, with the ambient occlusion applied
// where it belongs. Both paths end here.
vec3 shade_surface(Surface s, vec3 V)
{
    if (s.unlit) {
        return s.unlit_radiance;
    }
    vec3 L = normalize(ubo.light_dir.xyz);
    float ndotl = max(dot(s.normal, L), 0.0);
    float shadow = compute_shadow(s.position);
    vec3 sunlight =
        evaluate_brdf(s.normal, V, L, s.f0, s.base_color, s.metallic, s.roughness) * ubo.light_color.rgb * ndotl * shadow;
    vec3 points = shade_point_lights(s, V);
    vec3 indirect = evaluate_ibl(s.normal, V, s.f0, s.base_color, s.metallic, s.roughness, s.ao);
    return max(sunlight + points + indirect, vec3(0.0));
}

#endif // VKENGINE_LIGHTING_GLSL
