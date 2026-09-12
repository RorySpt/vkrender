#version 450

layout(location = 0) in vec2 inUv;
layout(location = 0) out vec4 outColor;   // composited TAA output (read by post)
layout(location = 1) out vec4 outHistory; // written to the next history buffer

layout(set = 0, binding = 0) uniform sampler2D uCurrent;  // resolved HDR colour; alpha = transparent coverage
layout(set = 0, binding = 1) uniform sampler2D uVelocity; // screen-space motion (UV)
layout(set = 0, binding = 2) uniform sampler2D uHistory;  // previous TAA result; alpha = its linear depth
layout(set = 0, binding = 3) uniform sampler2D uDepth;    // resolved (single-sample) scene depth

layout(push_constant) uniform PushConstants {
    vec4 params; // x = static feedback, y = transparent coverage weight, zw = static-pixel jitter velocity (UV)
    vec4 proj;   // x = near plane, y = far plane, zw = unused
} pc;

// Window depth -> positive view distance.
//
// The frame is rendered with an ordinary right-handed zero-to-one projection (clear 1.0,
// compare less), so a larger window depth is farther away and this mapping is monotone in the
// same direction. The comment here used to call it reverse-Z, which it never was.
float linearDepth(float d) {
    float near = pc.proj.x;
    float far = pc.proj.y;
    return (near * far) / max(far - d * (far - near), 1e-6);
}

vec3 currentSample(vec2 uv) {
    return texture(uCurrent, uv).rgb;
}

// The depth buffer must never be filtered.
//
// texture() interpolates, and on a silhouette the four texels around the sample belong to
// different surfaces: the interpolated value is a depth no surface has. Compared against the
// current pixel's depth it then reads as "a different surface", the history is rejected, and the
// pixel falls back to a single sample per frame -- which on the deferred path is a hard geometric
// edge with no MSAA behind it, so it crawls. That is what the flicker along edges was: not
// overlapping faces, but the disocclusion test failing on interpolated depth.
float depthAt(ivec2 pixel) {
    return texelFetch(uDepth, pixel, 0).r;
}

void main() {
    ivec2 size = textureSize(uCurrent, 0);
    vec2 texel = 1.0 / vec2(size);
    ivec2 pixel = ivec2(inUv * vec2(size));
    vec3 cur = currentSample(inUv);
    vec3 result = cur;
    float current_linear = linearDepth(depthAt(pixel));

    // A newly created or resized history has undefined contents. Bypass all history reads for
    // that first frame and seed it from the current image.
    if (pc.params.x > 0.0) {
        // Neighborhood statistics for the history clamp. A plain min/max box is fitted to the
        // extremes of the 3x3, so on a high-contrast edge it accepts a stale history value that
        // happens to sit anywhere inside a very wide range (ghosting), while on flat but noisy
        // areas it clips valid history to the observed extremes (detail loss). Variance clipping
        // instead bounds the history to mean +/- k standard deviations, which needs no extra
        // taps: the same loop accumulates the first and second moments.
        vec3 sum = vec3(0.0);
        vec3 sum_sq = vec3(0.0);
        const float kNeighborhoodSize = 9.0;
        for (int y = -1; y <= 1; ++y) {
            for (int x = -1; x <= 1; ++x) {
                vec3 c = currentSample(inUv + vec2(float(x), float(y)) * texel);
                sum += c;
                sum_sq += c * c;
            }
        }
        vec3 mean = sum / kNeighborhoodSize;
        vec3 variance = max(sum_sq / kNeighborhoodSize - mean * mean, vec3(0.0));
        vec3 sigma = max(sqrt(variance), vec3(0.002));
        const float kSigmaScale = 1.5;
        vec3 lower_bound = mean - sigma * kSigmaScale;
        vec3 upper_bound = mean + sigma * kSigmaScale;

        // Reproject by the *motion*, not by the velocity buffer's raw value: for a static pixel
        // that value is the projection jitter's own frame-to-frame shift (up to 0.95 of a pixel),
        // because the jitter is in the matrix the velocity is computed from. Subtracting it is
        // what makes the history land on the same surface; leaving it in moved the fetch nearly a
        // pixel sideways, which on thin or high-frequency content is a different value entirely.
        // Fetched, not sampled, for the same reason as the depth: an interpolated motion vector
        // across a silhouette is the average of two different motions, so the reprojection lands
        // somewhere neither surface was.
        vec2 vel = texelFetch(uVelocity, pixel, 0).xy;
        vec2 historyUv = inUv - (vel - pc.params.zw);

        // Sample the history inside the viewport. A reprojected coordinate that falls outside has
        // no real predecessor, and letting the sampler clamp it to the border pulls the previous
        // frame's edge pixels inward -- that is what smears the outer band of the image while the
        // camera moves.
        bool inside = all(greaterThanEqual(historyUv, vec2(0.0))) && all(lessThanEqual(historyUv, vec2(1.0)));
        vec4 history_sample = texture(uHistory, clamp(historyUv, vec2(0.0), vec2(1.0)));
        vec3 hist = history_sample.rgb;
        vec3 clamped = clamp(hist, lower_bound, upper_bound);

        // Remove the known projection-jitter component before classifying motion. Static pixels
        // retain more history; genuinely moving content becomes responsive enough to avoid trails.
        float motionPixels = length((vel - pc.params.zw) / texel);
        float feedback = mix(pc.params.x, 0.72, smoothstep(0.3, 6.0, motionPixels));
        if (!inside) {
            feedback = 0.0;
        }

        // Disocclusion test, against the depth the history *itself* recorded.
        //
        // The vector points at where this pixel's surface was in the previous frame, so the
        // question is whether that previous pixel held the same surface -- and that is a property
        // of the previous frame. The test used to compare two samples of the *current* depth
        // buffer, at the current and the reprojected coordinate, which answers a different
        // question: where a surface at the reprojected position is *now*, not what was there
        // before. For a moving object that is precisely the case the test exists for, and it was
        // the one it could not see.
        if (inside) {
            ivec2 history_pixel = ivec2(clamp(historyUv, vec2(0.0), vec2(1.0)) * vec2(size));
            float history_linear = texelFetch(uHistory, history_pixel, 0).a;
            // The tolerance is relative to distance, and deliberately loose: it exists to catch a
            // reprojection that landed on a *different surface*, not to police the rounding of a
            // half-float depth channel. Tightening it rejects history on curved and sloped
            // geometry, where the same surface legitimately reprojects to a slightly different
            // depth.
            float depth_tolerance = max(0.05 * current_linear, 0.02);

            // A depth mismatch means a different surface *only when something moved*.
            //
            // On a silhouette the previous frame's pixel may have held the background while this
            // one holds the object -- not because either moved, but because the subpixel jitter
            // changed which side of the edge this pixel samples. Treating that as a disocclusion
            // switched the history off at precisely the pixels that need it most, and a silhouette
            // is a step function: with no history the edge is recomputed from a single sample
            // every frame, at a different subpixel position each time, which is a hard staircase
            // that never resolves however long the camera stands still.
            //
            // Real disocclusion -- a moving surface uncovering what was behind it -- comes with a
            // motion vector, so the vector is what the decision keys on.
            const float kMotionPixelsForDisocclusion = 0.5;
            if (motionPixels > kMotionPixelsForDisocclusion &&
                abs(history_linear - current_linear) > depth_tolerance) {
                feedback = 0.0;
            }
        }

        // Blended surfaces: the HDR target's alpha carries how much of this pixel came from
        // geometry that is not in the depth buffer the reprojection is based on. There is no
        // motion vector for it, so the history is worth less here -- a weight, not a proof.
        float coverage = clamp(texture(uCurrent, inUv).a, 0.0, 1.0);
        feedback *= 1.0 - coverage * clamp(pc.params.y, 0.0, 1.0);

        result = mix(cur, clamped, feedback);
    }
    outColor = vec4(result, 1.0);
    // The alpha channel carries this pixel's linear depth into the next frame's disocclusion
    // test. Colour alpha is unused -- the resolved image is opaque by this point.
    outHistory = vec4(result, current_linear);
}
