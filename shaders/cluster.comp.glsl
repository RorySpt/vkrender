#version 450

layout(local_size_x = 8, local_size_y = 8) in;

#include "scene_ubo.glsl"

// The same two buffers the shading stages read (see light_tiles.glsl), declared here as
// writeonly instead. The access qualifier is part of the declaration, so one header cannot
// hold both; what matters is that the shapes agree, which they do because both come from
// this pair.

layout(set = 3, binding = 1) writeonly buffer TileLightList {
    uint lightIndices[];
};
layout(set = 3, binding = 2) writeonly buffer TileGridBuffer {
    uint grid[];
};

layout(push_constant) uniform PushConstants {
    vec4 screen; // xy = render target size, zw = tile size px
    vec4 proj;   // x = tan(vertical fov/2), y = tan(horizontal fov/2)
    // 1 marks every tile as overflowed, so the shading loop takes the path it takes when a tile
    // really did hold more lights than its list can carry.
    //
    // The flag exists because that path is otherwise unreachable on demand: it needs a tile with
    // more than kMaxLightsPerTile intersecting lights, which a scene either happens to have or
    // does not. With it, "the fallback produces the same image as the list" is a comparison of two
    // runs rather than a claim about code nobody exercised.
    uint force_overflow;
    uint pad0;
    uint pad1;
    uint pad2;
} pc;

uint grid_dim_x() { return uint(ceil(pc.screen.x / pc.screen.z)); }
uint grid_dim_y() { return uint(ceil(pc.screen.y / pc.screen.w)); }

void main()
{
    ivec2 gid = ivec2(gl_GlobalInvocationID.xy);
    uint tx = uint(gid.x);
    uint ty = uint(gid.y);
    uint gx = grid_dim_x();
    uint gy = grid_dim_y();
    if (tx >= gx || ty >= gy) {
        return;
    }

    uint tile_id = ty * gx + tx;
    uint count = 0;
    uint start = tile_id * kMaxLightsPerTile;

    // The light count is the buffer's own length, not a number from the UBO. The two used
    // to disagree -- the upload clamped the scene to a constant while this loop ran to the
    // scene's count -- so a scene with more lights than the constant had every invocation
    // read past the end of the buffer it was given.
    const uint light_total = uint(lightsBuf.lights.length());
    uint intersecting = 0;

    for (uint i = 0; i < light_total; ++i) {
        PointLight pl = lightsBuf.lights[i];
        vec3 lp = pl.pos.xyz;
        float radius = max(pl.pos.w, 0.001);

        vec4 c = ubo.view_proj * vec4(lp, 1.0);
        ivec2 min_tile;
        ivec2 max_tile;
        if (c.w <= radius) {
            // A sphere intersecting the eye/near plane can cover any part of the viewport;
            // keep the test conservative instead of dividing by a tiny or negative
            // projection W.
            if (c.w <= -radius) {
                continue;
            }
            min_tile = ivec2(0);
            max_tile = ivec2(gx, gy);
        } else {
            vec2 centerUv = (c.xy / c.w) * 0.5 + 0.5;

            // Project the sphere independently on X/Y. Use its nearest depth and add one
            // tile of guard space so the fragment shader reaches zero attenuation before a
            // light ever leaves a tile list.
            float nearDepth = max(c.w - radius, 0.001);
            vec2 radiusUv = vec2(radius / (2.0 * nearDepth * pc.proj.y),
                                 radius / (2.0 * nearDepth * pc.proj.x));
            radiusUv += vec2(pc.screen.z / pc.screen.x, pc.screen.w / pc.screen.y);

            vec2 tileDims = vec2(gx, gy);
            min_tile = clamp(ivec2(floor((centerUv - radiusUv) * tileDims)), ivec2(0), ivec2(gx, gy));
            max_tile = clamp(ivec2(ceil((centerUv + radiusUv) * tileDims)), ivec2(0), ivec2(gx, gy));
        }

        if (int(tx) >= min_tile.x && int(tx) < max_tile.x && int(ty) >= min_tile.y && int(ty) < max_tile.y) {
            ++intersecting;
            if (count < kMaxLightsPerTile) {
                lightIndices[start + count] = i;
                ++count;
            }
        }
    }

    // [0] is how many lights actually intersect the tile, which can exceed what the list
    // holds; [2] records that it did, and the shading loop then falls back to testing every
    // light. Storing the *stored* count instead would make an overflowing tile look
    // complete, and the missing lights would simply not be drawn.
    grid[tile_id * 3u] = intersecting;
    grid[tile_id * 3u + 1u] = start;
    grid[tile_id * 3u + 2u] = (intersecting > count || pc.force_overflow != 0u) ? 1u : 0u;
}
