#version 450

layout(location = 0) in vec2 inUv;
layout(location = 0) out vec4 outColor;

layout(set = 0, binding = 0) uniform sampler2D uSceneColor;
layout(set = 0, binding = 1) uniform sampler2D uBloom; // half-res bloom result (bilinear)

layout(push_constant) uniform PushConstants {
    vec4 params; // x = exposure, y = bloom intensity
    vec4 grade;  // x = contrast, y = saturation
    vec4 sharpen; // x = sharpen amount
} pc;

// Narkowicz ACES filmic approximation. Outputs linear color; the sRGB
// swapchain applies the display curve.
vec3 acesFilmic(vec3 x) {
    const float a = 2.51f;
    const float b = 0.03f;
    const float c = 2.43f;
    const float d = 0.59f;
    const float e = 0.14f;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

// Linear HDR (exposed) -> the value this pixel will present: bloom compositing,
// tonemapping and the sharpening reference all have to agree on one signal, which
// is why this is a function rather than inlined twice. Previously the unsharp mask
// compared a bloom-inclusive `mapped` against a bloom-free blur, which added the
// bloom a second time along every edge.
vec3 present_color(vec2 uv) {
    vec3 hdr = texture(uSceneColor, uv).rgb * pc.params.x;
    vec3 withBloom = hdr + texture(uBloom, uv).rgb * pc.params.y;
    return acesFilmic(withBloom);
}

// Ordered dither, +/- 1/255, applied after everything else. The swapchain is
// 8-bit sRGB, so smooth gradients (the sky) band without it.
float dither(vec2 position) {
    return fract(52.9829189 * fract(dot(position, vec2(0.06711056, 0.00583715))));
}

// Color grading: contrast + saturation on the tonemapped result.
//
// A function rather than inline code because the sharpening below needs it too: what it clips
// against has to be in the same domain as the value being clipped, and grading only one of the two
// would leave the clip either inert or over-tight by exactly the contrast factor.
vec3 grade(vec3 mapped) {
    vec3 c = (mapped - 0.5) * pc.grade.x + 0.5; // contrast
    float luma = dot(c, vec3(0.2126, 0.7152, 0.0722));
    return mix(vec3(luma), c, pc.grade.y); // saturation
}

void main() {
    vec2 texel = 1.0 / vec2(textureSize(uSceneColor, 0));
    vec3 c = grade(present_color(inUv));

    // Sharpen: unsharp mask in the same (tonemapped) domain as the image, so the high-pass
    // detail is computed against what is actually displayed.
    //
    // The result is clipped to the range its own neighborhood actually contains. An unsharp mask
    // overshoots at a step edge by construction -- that is what makes it read as sharp -- and a
    // silhouette *is* a step, so the overshoot there is a bright line on one side of the edge and
    // a dark one on the other. That is the black-and-white hatching along outlines: not detail
    // being restored, but the edge ringing.
    if (pc.sharpen.x > 0.0) {
        vec3 sum = vec3(0.0);
        vec3 lo = c;
        vec3 hi = c;
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                vec3 neighbor = grade(present_color(inUv + vec2(dx, dy) * texel));
                sum += neighbor;
                lo = min(lo, neighbor);
                hi = max(hi, neighbor);
            }
        }
        vec3 blurred = sum / 9.0;
        c = clamp(c + (c - blurred) * pc.sharpen.x, lo, hi);
    }

    c = max(c, 0.0);
    c += (dither(gl_FragCoord.xy) - 0.5) / 255.0;
    outColor = vec4(c, 1.0);
}
