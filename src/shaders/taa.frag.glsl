#version 450

layout(location = 0) in vec2 inUv;
layout(location = 0) out vec4 outColor;   // composited TAA output (read by post)
layout(location = 1) out vec4 outHistory; // written to the next history buffer

layout(set = 0, binding = 0) uniform sampler2D uCurrent;  // resolved HDR color
layout(set = 0, binding = 1) uniform sampler2D uVelocity; // screen-space motion (UV)
layout(set = 0, binding = 2) uniform sampler2D uHistory;  // previous TAA result
layout(set = 0, binding = 3) uniform sampler2D uAo;       // current-frame ambient occlusion
layout(set = 0, binding = 4) uniform sampler2D uDepth;    // resolved (single-sample) scene depth

layout(push_constant) uniform PushConstants {
    vec4 params; // x = static feedback, y = AO strength, zw = static-pixel jitter velocity (UV)
    vec4 proj;   // x = near plane, y = far plane, zw = unused
} pc;

// Window depth -> positive view distance (reverse-Z, zero-to-one depth range).
float linearDepth(float d) {
    float near = pc.proj.x;
    float far = pc.proj.y;
    return (near * far) / max(far - d * (far - near), 1e-6);
}

vec3 currentSample(vec2 uv) {
    float ao = mix(1.0, texture(uAo, uv).r, pc.params.y);
    return texture(uCurrent, uv).rgb * ao;
}

void main() {
    vec2 texel = 1.0 / vec2(textureSize(uCurrent, 0));
    vec3 cur = currentSample(inUv);
    vec3 result = cur;

    // A newly created or resized history has undefined contents. Bypass all
    // history reads for that first frame and seed it from the current image.
    if (pc.params.x > 0.0) {
        // Neighborhood statistics for the history clamp. A plain min/max box is
        // fitted to the extremes of the 3x3, so on a high-contrast edge it accepts
        // a stale history value that happens to sit anywhere inside a very wide
        // range (ghosting), while on flat but noisy areas it clips valid history to
        // the observed extremes (detail loss). Variance clipping instead bounds the
        // history to mean +/- k standard deviations, which is the current standard
        // for this stage and needs no extra taps: the same loop accumulates the
        // first and second moments.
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
        // A small floor keeps the bounds from collapsing to a single value on a
        // perfectly flat neighborhood, where the history would otherwise be
        // replaced by the current frame every pixel.
        vec3 sigma = max(sqrt(variance), vec3(0.002));
        const float kSigmaScale = 1.5;
        vec3 lower_bound = mean - sigma * kSigmaScale;
        vec3 upper_bound = mean + sigma * kSigmaScale;

        // Reproject by the *motion*, not by the velocity buffer's raw value: for a
        // static pixel that value is the projection jitter's own frame-to-frame shift
        // (up to 0.95 of a pixel), because the jitter is in the matrix the velocity is
        // computed from. Subtracting it is what makes the history land on the same
        // surface; leaving it in moved the fetch nearly a pixel sideways, which on thin
        // or high-frequency content is a different value entirely -- a tile line's
        // neighbour is the floor -- and the accumulator degenerated into "current frame
        // mixed with a random nearby sample" instead of averaging the jitter phases.
        // Measured over two consecutive frames of the animated scene, as the share of
        // edge pixels changing by more than 8/255, with the classification below (which
        // already removed the jitter term) unchanged:
        //
        //     historyUv = inUv - vel                  40.06%, 90th percentile 18.9
        //     historyUv = inUv - (vel - jitter)        0.91%, 90th percentile  1.9
        //
        // The same term offsets the depth the disocclusion test compares against, and
        // the fetch for genuinely moving pixels, so those are corrected by this too.
        vec2 vel = texture(uVelocity, inUv).xy;
        vec2 historyUv = inUv - (vel - pc.params.zw);
        // Sample the history inside the viewport. A reprojected coordinate that
        // falls outside has no real predecessor, and letting the sampler clamp it
        // to the border pulls the previous frame's edge pixels inward - that is
        // what smears the outer band of the image while the camera moves.
        vec3 hist = texture(uHistory, clamp(historyUv, vec2(0.0), vec2(1.0))).rgb;
        vec3 clamped = clamp(hist, lower_bound, upper_bound);

        // Remove the known projection-jitter component before classifying
        // motion. Static pixels retain more history; genuinely moving content
        // becomes responsive enough to avoid trails.
        float motionPixels = length((vel - pc.params.zw) / texel);
        // Blend with motion, but keep the history worth having. A pixel resolved
        // with the current jitter alone is a single sample: the 4x MSAA already
        // antialiases the geometry, but everything the temporal accumulation was
        // supposed to add on top - the sub-pixel jitter coverage on
        // high-contrast edges and thin features - collapses back into shimmer. The
        // floor was dropped to 0.55 to stop the smearing of a fast camera and that
        // over-corrected: at 0.55 a moving edge took nearly half of its value from
        // the current frame, which reads as crawling jaggies.
        float feedback = mix(pc.params.x, 0.72, smoothstep(0.3, 6.0, motionPixels));
        if (any(lessThan(historyUv, vec2(0.0))) || any(greaterThan(historyUv, vec2(1.0))))
            feedback = 0.0;

        // Disocclusion test. The motion vector is derived from the previous
        // transforms, so it is only meaningful for geometry that was already
        // visible: where the reprojected position was a different surface (a
        // moving object uncovering the background, a thin silhouette, or a
        // rotating view whose screen-space motion the vector does not fully
        // describe), the history holds unrelated color and the neighborhood clamp
        // can only bake it in. Compare the current depth against the depth at the
        // reprojected position and drop the history when they disagree.
        float current_linear = linearDepth(texture(uDepth, inUv).r);
        float history_linear = linearDepth(texture(uDepth, clamp(historyUv, vec2(0.0), vec2(1.0))).r);
        // Scale the tolerance with distance: a fixed world-space epsilon is too
        // tight close up and too loose far away.
        float depth_tolerance = max(0.05 * current_linear, 0.02);
        if (abs(history_linear - current_linear) > depth_tolerance)
            feedback = 0.0;

        result = mix(cur, clamped, feedback);
    }
    outColor = vec4(result, 1.0);
    outHistory = vec4(result, 1.0);
}
