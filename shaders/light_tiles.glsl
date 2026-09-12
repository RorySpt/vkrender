#ifndef VKENGINE_LIGHT_TILES_GLSL
#define VKENGINE_LIGHT_TILES_GLSL

#include "scene_ubo.glsl"

// The per-tile light list and its header, as the *shading* stages read them. The compute
// pass that fills them declares the same buffers as writeonly instead, which is why these
// two declarations live in their own file rather than alongside the light array.

layout(set = 3, binding = 1) readonly buffer TileLightList {
    uint lightIndices[];
};

// Per tile, three words: how many lights intersect it, where its list starts, and whether
// that list was too short to hold them all.
layout(set = 3, binding = 2) readonly buffer TileGridBuffer {
    uint grid[];
};

// The light list of the tile this fragment falls in.
//
// `overflow` says the tile had more intersecting lights than its slice can hold; the
// shading loop then tests every light instead of the list. A truncated tile list is a cost
// optimisation that failed, not a licence to drop light: leaving the extra lights out is
// exactly the silent difference this flag exists to prevent.
void tile_lights(out uint count, out uint start, out bool overflow)
{
    const int tile_px = int(ubo.misc.z);
    const int tiles_x = int(ubo.misc.w);
    const ivec2 coord = ivec2(gl_FragCoord.xy);
    const uint tile_id = uint((coord.y / tile_px) * tiles_x + (coord.x / tile_px));
    count = grid[tile_id * 3u];
    start = grid[tile_id * 3u + 1u];
    overflow = grid[tile_id * 3u + 2u] != 0u;
}

#endif // VKENGINE_LIGHT_TILES_GLSL
