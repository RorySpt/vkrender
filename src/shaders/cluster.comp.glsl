#version 450

layout(local_size_x = 8, local_size_y = 8) in;

struct PointLight {
    vec4 pos;   // xyz = world position, w = influence radius
    vec4 color; // rgb = color, w = intensity
};

layout(set = 0, binding = 0) uniform SceneUBO {
    mat4 view_proj;
    mat4 prev_view_proj;
    vec4 jitter;
    vec4 prev_jitter;
    mat4 light_vp;
    vec4 camera_pos;
    vec4 light_dir;
    vec4 light_color;
    vec4 ambient;
    mat4 light_vp1;
    mat4 light_vp2;
    vec4 cascade_splits;
    vec4 misc;
} ubo;

layout(set = 1, binding = 0) readonly buffer LightsBuffer {
    PointLight lights[64];
};
layout(set = 1, binding = 1) writeonly buffer TileLightList {
    uint lightIndices[];
};
layout(set = 1, binding = 2) writeonly buffer TileGridBuffer {
    uint grid[];
};

layout(push_constant) uniform PushConstants {
    vec4 screen; // xy = render target size, zw = tile size px
    vec4 proj;   // unused (kept to match the C++ ClusterPC push constant)
} pc;

const uint kMaxLightsPerTile = 32;

uint grid_dim_x() { return uint(ceil(pc.screen.x / pc.screen.z)); }
uint grid_dim_y() { return uint(ceil(pc.screen.y / pc.screen.w)); }

void main() {
    ivec2 gid = ivec2(gl_GlobalInvocationID.xy);
    uint tx = uint(gid.x);
    uint ty = uint(gid.y);
    uint gx = grid_dim_x();
    uint gy = grid_dim_y();
    if (tx >= gx || ty >= gy) return;

    uint tile_id = ty * gx + tx;
    uint count = 0;
    uint start = tile_id * kMaxLightsPerTile;

    for (uint i = 0; i < uint(ubo.misc.y); ++i) {
        PointLight pl = lights[i];
        vec3 lp = pl.pos.xyz;
        float radius = max(pl.pos.w, 0.001);

        vec4 c = ubo.view_proj * vec4(lp, 1.0);
        if (c.w <= 0.001) continue;

        vec2 ndc = c.xy / c.w;
        vec2 c01 = clamp(ndc * 0.5 + 0.5, -1.0, 2.0);

        float rUv = radius / length(lp - ubo.camera_pos.xyz) * 0.5f;
        ivec2 min_tile = ivec2(floor((c01 - vec2(rUv)) * vec2(gx, gy)));
        ivec2 max_tile = ivec2(ceil((c01 + vec2(rUv)) * vec2(gx, gy)));

        if (int(tx) >= min_tile.x && int(tx) < max_tile.x && int(ty) >= min_tile.y && int(ty) < max_tile.y) {
            if (count < kMaxLightsPerTile) {
                lightIndices[start + count] = i;
                count++;
            }
        }
    }

    grid[tile_id * 2] = count;
    grid[tile_id * 2 + 1] = start;
}
