#version 450

layout(location = 0) in vec2 inUv;
layout(location = 0) out vec4 outColor;

layout(set = 0, binding = 0) uniform sampler2D uSceneColor;
layout(set = 0, binding = 1) uniform sampler2D uBloom; // half-res bloom result (bilinear)

layout(push_constant) uniform PushConstants {
    vec4 params; // x = exposure, y = bloom intensity
    vec4 grade;  // x = contrast, y = saturation
    vec4 sharpen; // x = sharpen amount
    vec4 aa;     // x = FXAA amount, 0 leaves the filter off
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

// --- FXAA (console variant) ---------------------------------------------------
//
// The temporal accumulator is what resolves a sub-pixel edge, and it can only do
// that where it is allowed to accumulate: a moving object keeps 0.72 of what is
// effectively a 3.6-frame average and a freshly disoccluded pixel keeps nothing, so
// their silhouettes stay at MSAA quality. Measured across a sphere's silhouette
// against the wall (the largest single-pixel step as a fraction of the edge's own
// contrast), MSAA alone gives 0.80 at 1x and 1.09 at 4x -- above 1 because the
// unsharp mask overshoots -- while MSAA plus a converged TAA gives 0.39. This filter
// is per frame, so it works on exactly the pixels the accumulator cannot reach.
//
// It runs on the tonemapped, graded, sharpened image, last before the dither. The
// neighbourhood taps go through the tonemap and the grade but not the sharpen: the
// sharpen is itself a 3x3 of present_color, so including it would make this 81 taps
// a pixel instead of 9.
float lumaOf(vec3 c) {
    return dot(c, vec3(0.299, 0.587, 0.114));
}

vec3 gradedAt(vec2 uv) {
    vec3 c = present_color(uv);
    c = (c - 0.5) * pc.grade.x + 0.5;
    float l = dot(c, vec3(0.2126, 0.7152, 0.0722));
    return mix(vec3(l), c, pc.grade.y);
}

vec3 applyFxaa(vec2 uv, vec3 center, vec2 texel) {
    float lM = lumaOf(center);
    float lNW = lumaOf(gradedAt(uv + vec2(-1.0, -1.0) * texel));
    float lNE = lumaOf(gradedAt(uv + vec2(1.0, -1.0) * texel));
    float lSW = lumaOf(gradedAt(uv + vec2(-1.0, 1.0) * texel));
    float lSE = lumaOf(gradedAt(uv + vec2(1.0, 1.0) * texel));
    float lN = lumaOf(gradedAt(uv + vec2(0.0, -1.0) * texel));
    float lS = lumaOf(gradedAt(uv + vec2(0.0, 1.0) * texel));
    float lW = lumaOf(gradedAt(uv + vec2(-1.0, 0.0) * texel));
    float lE = lumaOf(gradedAt(uv + vec2(1.0, 0.0) * texel));

    float lMin = min(lM, min(min(lN, lS), min(lW, lE)));
    float lMax = max(lM, max(max(lN, lS), max(lW, lE)));
    // A flat neighbourhood -- most of the sky and the middle of every tile -- has
    // nothing to resolve. The threshold is also what keeps the filter from smearing
    // the dither and the bloom's own gradient.
    if (lMax - lMin < 0.06) {
        return center;
    }

    // The edge direction from the corner lumas, then a blur along it. The amount is
    // the distance to walk, in texels, clamped to 8 so a hard edge cannot reach
    // across a whole feature.
    vec2 dir = vec2(-((lNW + lNE) - (lSW + lSE)), (lNW + lSW) - (lNE + lSE));
    float dirReduce = max((lNW + lNE + lSW + lSE) * (0.25 * 0.125), 1.0 / 128.0);
    float rcpDirMin = 1.0 / (min(abs(dir.x), abs(dir.y)) + dirReduce);
    dir = clamp(dir * rcpDirMin, vec2(-8.0), vec2(8.0)) * texel * pc.aa.x;

    vec3 blurred = 0.5 * (gradedAt(uv + dir * (1.0 / 3.0 - 0.5)) + gradedAt(uv + dir * (2.0 / 3.0 - 0.5)));
    vec3 wider =
        blurred * 0.5 + 0.25 * (gradedAt(uv + dir * -0.5) + gradedAt(uv + dir * 0.5));
    // The wider blend can overshoot past the range the neighbourhood actually has;
    // when it does, the narrower one is the answer. This is the whole reason the
    // filter can sit in front of a sharpening pass without smearing detail.
    float lumaWide = lumaOf(wider);
    return (lumaWide < lMin || lumaWide > lMax) ? blurred : wider;
}

void main() {
    vec2 texel = 1.0 / vec2(textureSize(uSceneColor, 0));
    vec3 mapped = present_color(inUv);

    // Color grading: contrast + saturation on the tonemapped result.
    vec3 c = mapped;
    c = (c - 0.5) * pc.grade.x + 0.5; // contrast
    float luma = dot(c, vec3(0.2126, 0.7152, 0.0722));
    c = mix(vec3(luma), c, pc.grade.y); // saturation

    // Sharpen: unsharp mask in the same (tonemapped) domain as the image, so
    // the high-pass detail is computed against what is actually displayed.
    if (pc.sharpen.x > 0.0) {
        vec3 sum = vec3(0.0);
        for (int dy = -1; dy <= 1; ++dy)
            for (int dx = -1; dx <= 1; ++dx)
                sum += present_color(inUv + vec2(dx, dy) * texel);
        vec3 blurred = sum / 9.0;
        c += (mapped - blurred) * pc.sharpen.x;
    }

    c = max(c, 0.0);
    if (pc.aa.x > 0.0) {
        c = applyFxaa(inUv, c, texel);
    }
    c += (dither(gl_FragCoord.xy) - 0.5) / 255.0;
    outColor = vec4(c, 1.0);
}
