#ifndef VKENGINE_HIZ_COMMON_GLSL
#define VKENGINE_HIZ_COMMON_GLSL

// The conservative occlusion test, shared between the pass that uses it to reject
// (cull.comp.glsl) and the pass that re-tests every rejection against the current frame
// (hiz_validate.comp.glsl). One copy on purpose: a validation that re-implements the thing
// it validates agrees with it by construction and proves nothing.
//
// The pyramid holds *distances*, not depths. Distance is what makes the test expressible:
// an instance's extent is a world-space length, and the same NDC depth offset means a
// different length at every distance. hiz_build.comp.glsl does the conversion once per
// pixel, so the comparison here is a plain number against a plain number.

// Conservative screen-space rectangle (in pixels) covered by a bounding sphere, plus the
// distance to its nearest point along the view axis. Both are upper bounds: the rectangle
// is enlarged, and the distance is the farthest of the candidates, so any error in this
// function makes the test *less* likely to reject -- the safe direction.
struct HiZQuery
{
    vec2 lo;           // pixels, inclusive
    vec2 hi;           // pixels, inclusive
    float near_dist;   // axial distance of the nearest point of the sphere, conservative
    bool valid;        // false when the instance must not be rejected (near plane, behind)
};

// Screen-space half extent in pixels of a sphere of `radius` at axial distance `axial`,
// under a projection whose largest axis scale is `proj_scale`. The true projected radius
// is bounded by radius * proj_scale / (axial - radius) for a perspective projection, which
// is the smallest denominator the sphere can produce.
//
// An orthographic projection -- the shadow cascades -- has no such division: its
// world-to-NDC scale is constant, so the projected radius is radius * proj_scale and
// dividing by the distance there would shrink the rectangle with range, which is exactly
// the direction that loses geometry. The two cases are told apart by proj[2][3], which is
// -1 for a right-handed perspective matrix and 0 for an orthographic one.
float hiz_screen_radius(float radius, float axial, mat4 proj, float near_plane, float viewport_max)
{
    const float scale = max(abs(proj[0][0]), abs(proj[1][1]));
    const float extent = proj[2][3] != 0.0 ? radius * scale / max(axial - radius, near_plane) : radius * scale;
    return extent * 0.5 * viewport_max;
}

// Axial distance of a point under this view, from its clip-space position.
//
// A perspective projection hands it over: clip.w is -z_view. An orthographic one has
// clip.w == 1, so the distance is recovered from the NDC depth with the projection's own
// coefficients (ndc = -a * distance + b, hence distance = (b - ndc) / a).
float hiz_axial_distance(vec4 clip, mat4 proj)
{
    return proj[2][3] != 0.0 ? clip.w : (proj[3][2] - clip.z / clip.w) / proj[2][2];
}

// Projects one bounding sphere and accumulates it into the query. `valid` becomes false if
// the sphere cannot be bounded on screen, which the caller must treat as "visible".
void hiz_accumulate(inout HiZQuery q, mat4 view_proj, mat4 proj, vec3 centre, float radius, float near_plane,
                    vec2 viewport)
{
    vec4 clip = view_proj * vec4(centre, 1.0);
    const float axial = hiz_axial_distance(clip, proj);
    if (clip.w <= 0.0 || axial <= radius) // straddles or sits behind the eye: no usable projection
    {
        q.valid = false;
        return;
    }
    const vec2 uv = (clip.xy / clip.w) * 0.5 + 0.5;
    const vec2 pixel = uv * viewport;
    const float extent = hiz_screen_radius(radius, axial, proj, near_plane, max(viewport.x, viewport.y));
    q.lo = min(q.lo, pixel - extent);
    q.hi = max(q.hi, pixel + extent);
    q.near_dist = max(q.near_dist, axial - radius);
}

// The whole query for one instance: the sphere in the current frame and the sphere in the
// previous frame. The second one is what makes camera motion and instance motion safe --
// the pyramid was built from the previous frame's depth, in which this instance stood
// where the previous model matrix put it. Testing only the current footprint would compare
// a moved instance against its own stale pixels.
HiZQuery hiz_query(mat4 view_proj, mat4 prev_view_proj, mat4 proj, mat4 prev_model, vec3 local_centre,
                   vec3 world_centre, float radius, float near_plane, vec2 viewport)
{
    HiZQuery q;
    q.lo = vec2(1e30);
    q.hi = vec2(-1e30);
    q.near_dist = 0.0;
    q.valid = true;
    hiz_accumulate(q, view_proj, proj, world_centre, radius, near_plane, viewport);
    hiz_accumulate(q, prev_view_proj, proj, (prev_model * vec4(local_centre, 1.0)).xyz, radius, near_plane, viewport);
    // A rectangle that does not intersect the viewport has nothing to test against, and an
    // instance whose centre projects off screen but whose sphere still touches the frustum
    // must not be rejected on the strength of pixels it does not occupy.
    const vec2 clamped_lo = max(q.lo, vec2(0.0));
    const vec2 clamped_hi = min(q.hi, viewport - 1.0);
    q.valid = q.valid && clamped_lo.x <= clamped_hi.x && clamped_lo.y <= clamped_hi.y;
    q.lo = clamped_lo;
    q.hi = clamped_hi;
    return q;
}

// True when every texel the rectangle touches is farther than the instance's nearest
// point, i.e. the instance is completely behind what the previous frame left on screen.
//
// The mip level is chosen so the rectangle spans at most two texels per axis. Coarser
// levels mean larger texels and therefore a larger (more conservative) maximum, so the
// rounding of the level choice always errs toward keeping geometry.
bool hiz_occluded(sampler2D hiz, HiZQuery q, float bias_ratio)
{
    if (!q.valid)
    {
        return false;
    }
    const vec2 vo = vec2(textureSize(hiz, 0)); // level 0: 2x2 depth pixels per texel
    const int level_count = textureQueryLevels(hiz);
    if (level_count <= 0 || vo.x < 1.0)
    {
        return false;
    }

    const vec2 span = q.hi - q.lo + 1.0;
    // One texel at level L covers 2^(L+1) pixels (level 0 is already half resolution), so
    // covering the rectangle with two texels per axis needs 2^(L+1) >= span/2.
    int level = int(ceil(log2(max(max(span.x, span.y), 1.0)))) - 2;
    level = clamp(level, 0, level_count - 1);

    const float tile = float(2 << level); // pixels per texel at this level
    // The size the driver actually gave this level, not a recomputation: the levels are
    // mips of one image, so the last texel of a level can cover a partial block, and a
    // size that disagreed with the image would sample outside it.
    const vec2 level_size = vec2(textureSize(hiz, level));
    const ivec2 last = ivec2(level_size) - 1;
    const ivec2 lo_texel = clamp(ivec2(floor(q.lo / tile)), ivec2(0), last);
    const ivec2 hi_texel = clamp(ivec2(floor(q.hi / tile)), ivec2(0), last);

    const float threshold = q.near_dist - bias_ratio * q.near_dist;
    for (int y = lo_texel.y; y <= hi_texel.y; ++y)
    {
        for (int x = lo_texel.x; x <= hi_texel.x; ++x)
        {
            const vec2 uv = (vec2(x, y) + 0.5) / level_size;
            // The farthest surface in this texel; if anything here is not in front of the
            // instance's nearest point, the instance is not fully covered by it.
            if (textureLod(hiz, uv, float(level)).r > threshold)
            {
                return false;
            }
        }
    }
    return true;
}

#endif // VKENGINE_HIZ_COMMON_GLSL
