#version 450
#extension GL_EXT_nonuniform_qualifier : require

// The deferred resolve: one fullscreen pass that shades every pixel the G-Buffer recorded.
//
// It runs the same lighting.glsl functions the forward pass runs, on a surface rebuilt from
// the G-Buffer instead of from interpolated varyings. The one thing it cannot recover by
// itself is where the surface is, which is why the camera's *inverse* view-projection is in
// the UBO: inverting the matrix per pixel would cost more than the lighting it feeds.

#include "lighting.glsl"

layout(location = 0) in vec2 inUv;
layout(location = 0) out vec4 outColor;

layout(set = 5, binding = 0) uniform sampler2D uBase;
layout(set = 5, binding = 1) uniform sampler2D uSurface;
layout(set = 5, binding = 2) uniform sampler2D uEmission;
layout(set = 5, binding = 3) uniform sampler2D uDepth;
layout(set = 5, binding = 4) uniform sampler2D uAo;

layout(push_constant) uniform PushConstants {
    // 0 shades; anything else selects one G-Buffer channel to display instead. The numbering
    // matches DebugView in renderer_config.hpp, and the two are the same list.
    int debug_view;
} pc;

vec3 decode_octahedral(vec2 o)
{
    vec3 v = vec3(o * 2.0 - 1.0, 0.0);
    v.z = 1.0 - abs(v.x) - abs(v.y);
    if (v.z < 0.0) {
        float tx = (1.0 - abs(v.y)) * (v.x >= 0.0 ? 1.0 : -1.0);
        float ty = (1.0 - abs(v.x)) * (v.y >= 0.0 ? 1.0 : -1.0);
        v.x = tx;
        v.y = ty;
    }
    return normalize(v);
}

// The world position of a pixel, from its depth and its screen coordinate.
//
// The matrix is the jittered one the frame was rendered with, and the coordinate is the
// pixel's own, so the jitter cancels exactly: no correction term is needed here, unlike a
// reconstruction that starts from a view-space ray.
vec3 reconstruct_world(vec2 uv, float depth)
{
    vec4 clip = vec4(uv * 2.0 - 1.0, depth, 1.0);
    vec4 world = ubo.inv_view_proj * clip;
    // A perspective projection gives a strictly positive w in front of the camera; the
    // guard is for the background, which is discarded above anyway but would otherwise
    // divide by zero on a driver that still runs the interpolation.
    return world.w != 0.0 ? world.xyz / world.w : world.xyz;
}

// One channel of the G-Buffer, as something a person can look at.
//
// Two of these need a decision rather than a copy: the normal is encoded in [0,1] and has to be
// expanded back to a direction before it can be shown as a colour, and a single scalar channel
// is written to all three so it reads as a grey value instead of as a red or a green image.
vec3 debug_channel(int view, vec4 surface_sample, vec4 emission, float depth, float ao)
{
    if (view == 1) {
        return texture(uBase, inUv).rgb;
    }
    if (view == 2) {
        return decode_octahedral(surface_sample.xy) * 0.5 + 0.5;
    }
    if (view == 3) {
        return vec3(surface_sample.z);
    }
    if (view == 4) {
        return vec3(surface_sample.w);
    }
    if (view == 5) {
        return emission.rgb;
    }
    if (view == 6) {
        // Window depth rather than a linear distance: it needs no extra uniform, and the thing
        // this view is asked about is almost always "is anything written here at all".
        return vec3(depth);
    }
    return vec3(ao);
}

void main()
{
    float depth = texture(uDepth, inUv).r;
    // The sky is drawn by its own pass, against exactly these pixels; a background pixel has
    // no surface to shade.
    if (depth >= 1.0) {
        discard;
    }

    vec4 surface_sample = texture(uSurface, inUv);
    vec4 emission = texture(uEmission, inUv);
    vec3 world = reconstruct_world(inUv, depth);
    vec3 V = normalize(ubo.camera_pos.xyz - world);

    if (pc.debug_view != 0) {
        outColor = vec4(debug_channel(pc.debug_view, surface_sample, emission, depth, texture(uAo, inUv).r), 1.0);
        return;
    }

    Surface surface;
    surface.position = world;
    surface.normal = decode_octahedral(surface_sample.xy);
    surface.base_color = texture(uBase, inUv).rgb;
    surface.roughness = clamp(surface_sample.z, 0.04, 1.0);
    surface.metallic = clamp(surface_sample.w, 0.0, 1.0);
    surface.diffuse = surface.base_color;
    surface.f0 = mix(vec3(0.04), surface.base_color, surface.metallic);
    surface.ao = texture(uAo, inUv).r;
    surface.unlit = emission.a > 0.5;
    surface.unlit_radiance = emission.rgb;

    outColor = vec4(shade_surface(surface, V), 0.0);
}
