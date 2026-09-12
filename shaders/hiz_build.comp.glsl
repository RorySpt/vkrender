#version 450

// Builds the Hi-Z pyramid the cull pass tests against.
//
// Level 0 is half resolution and holds, per texel, the *farthest* of the 2x2 depth pixels
// it covers, converted from depth to distance. Every level after that is the farthest of
// its four children, so a texel answers "how far is the most distant surface in this
// region" -- the value that lets a test say "everything here is in front of that object"
// and nothing weaker.
//
// Distances, not depths: the comparison in hiz_common.glsl is against a world-space
// distance, and doing the conversion here means it happens once per pixel instead of once
// per test. The coefficients come from the projection of the frame the depth was rendered
// in (the depth copy this reads is that frame's own depth, copied before the pyramid was
// built).
//
// Two kinds of source, with two depth-to-distance mappings: the camera's perspective depth
// copy, and one layer of the shadow map, whose cascades are orthographic. The flag comes
// from the CPU, which knows which of the two it is building, and the two formulas are the
// inverses of the two projections:
//
//   perspective    ndc = -a + b / d        ->  d = b / (ndc + a)
//   orthographic   ndc = -a * d + b        ->  d = (b - ndc) / a
//
// Using the wrong one is not a small error but a meaningless one: the two projections'
// coefficients are of completely different magnitude, so the results are not distances at
// all and the test that consumes them either rejects everything or nothing. That failure
// has already been seen here once, in the other half of the pipeline -- a projection that
// was never uploaded made every distance collapse to zero and the run reported 98% of the
// scene occluded. Hence the flag rather than a guess from the coefficients.
//
// One dispatch per level: level 0 reads the depth copy, every other level reads its
// parent. The dispatches are separated by barriers the pass records, because writing a
// level while reading its parent is a hazard the graph cannot see -- it is one pass.

layout(local_size_x = 8, local_size_y = 8) in;

layout(set = 0, binding = 0) uniform sampler2D scene_depth; // this pyramid's source depth
layout(set = 0, binding = 1) uniform sampler2D hiz_parent;  // this pyramid, previous level
// One storage view per level: imageStore needs a view whose mip is the one being written.
layout(set = 0, binding = 2, r32f) uniform image2D hiz_levels[kMaxHiZLevels];

layout(push_constant) uniform HiZBuildPC {
    // The projection's Z coefficients, as the source's own frame wrote them.
    float proj_a;
    float proj_b;
    int level;      // which level this dispatch writes
    int ortho;      // 1 = orthographic source (a shadow cascade), 0 = the camera
} pc;

void main()
{
    const ivec2 dst = ivec2(gl_GlobalInvocationID.xy);
    const ivec2 size = imageSize(hiz_levels[pc.level]);
    if (dst.x >= size.x || dst.y >= size.y)
    {
        return;
    }

    const ivec2 base = dst * 2;
    float farthest = 0.0;
    if (pc.level == 0)
    {
        const ivec2 depth_size = textureSize(scene_depth, 0);
        for (int y = 0; y < 2; ++y)
        {
            for (int x = 0; x < 2; ++x)
            {
                const ivec2 p = base + ivec2(x, y);
                if (p.x >= depth_size.x || p.y >= depth_size.y)
                {
                    continue; // odd-sized source: the last texel covers what exists
                }
                const float depth = texelFetch(scene_depth, p, 0).r;
                // Depth 0 is the near plane and 1 the far plane, so the conversion is
                // finite over the whole range (its denominator never reaches zero).
                farthest = max(farthest, pc.ortho != 0 ? (pc.proj_b - depth) / pc.proj_a
                                                       : pc.proj_b / (depth + pc.proj_a));
            }
        }
    }
    else
    {
        // A level with an odd parent has one child whose second column or row does not
        // exist; clamping the read makes that child cover the parent's last texel twice,
        // which keeps every pixel inside some texel of the coarser level. Skipping it
        // would leave the edge of the screen untested, and the test reads "nothing here is
        // nearer than the object" as "reject the object".
        const ivec2 parent_size = textureSize(hiz_parent, pc.level - 1);
        for (int y = 0; y < 2; ++y)
        {
            for (int x = 0; x < 2; ++x)
            {
                const ivec2 p = min(base + ivec2(x, y), parent_size - ivec2(1));
                farthest = max(farthest, texelFetch(hiz_parent, p, pc.level - 1).r);
            }
        }
    }
    imageStore(hiz_levels[pc.level], dst, vec4(farthest));
}
