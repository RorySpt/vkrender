#pragma once

#include <cstdint>

namespace vkengine
{

// The deepest Hi-Z chain the descriptor set has room for.
//
// The chain is one level per halving down to 1x1, so 12 levels cover a 4096-wide render
// target (level 0 is already half resolution: 2048 -> 1). The limit exists because the
// storage-image views are a fixed-size descriptor array; a larger target is reported at
// creation rather than silently truncated, because a truncated chain would mean the
// coarsest levels the test relies on are missing.
inline constexpr uint32_t kMaxHiZLevels = 12;

// The constant is also a shader macro, so the GLSL array bound and the C++ array bound are
// the same number. Both compilation paths (the renderer's and the build-time validation
// tool's) add it from here.
inline constexpr const char* kHiZLevelMacro = "kMaxHiZLevels";

// Number of directional-light shadow cascades (matches the renderer's kMaxShadowCascades),
// and the cull views that follow from it: view 0 is the camera, 1.. are the cascades.
//
// These are here rather than in frame_state.hpp because the decision pass declares one
// sampler per view and indexes them in a loop, so the count is a GLSL array bound that the
// C++ side has to size its descriptor pool with -- and because the build-time shader checker
// must be able to see it without depending on the whole rendering state.
inline constexpr uint32_t kVkShadowCascades = 3;
inline constexpr uint32_t kVkCullViewCount = 1 + kVkShadowCascades;
inline constexpr uint32_t kVkCameraCullView = 0;
inline constexpr const char* kCullViewMacro = "kCullViewCount";
// The camera's view index as a shader macro as well. The transparent draw list is culled
// through the camera's decisions alone -- that list is only ever drawn by the camera -- so a
// shader that tested another view's bit would be applying a cascade's proof to the wrong depth.
inline constexpr const char* kCameraViewMacro = "kCameraCullView";

// Side of the pyramid's level 0, given the full render extent: half resolution, rounded
// up so an odd extent still covers its last column and row.
inline constexpr uint32_t hiz_level0_dimension(uint32_t full) { return full > 1 ? (full + 1u) / 2u : 1u; }

// Side of one level, given the full render extent.
//
// This is Vulkan's own mip rule (floor, never below one) applied to the level-0 size, not
// a second rounding: the levels are mips of one image, so their sizes are whatever the
// driver says they are, and a dispatch that wrote a different size would either leave
// texels uninitialized or write out of range. The cost is that the last texel of a level
// covers a partial block, which the build shader handles by clamping its reads.
inline constexpr uint32_t hiz_level_dimension(uint32_t full, uint32_t level)
{
    const uint32_t base = hiz_level0_dimension(full);
    const uint32_t shifted = level < 32 ? base >> level : 0u;
    return shifted > 0 ? shifted : 1u;
}

// How many levels the chain has: the mip count Vulkan allows for the level-0 image, capped
// at what the descriptor array can hold. Reaching one texel needs floor(log2(base)) + 1.
inline constexpr uint32_t hiz_level_count(uint32_t width, uint32_t height)
{
    const uint32_t base = hiz_level0_dimension(width) > hiz_level0_dimension(height) ? hiz_level0_dimension(width)
                                                                                     : hiz_level0_dimension(height);
    uint32_t levels = 1;
    while (levels < kMaxHiZLevels && (base >> levels) > 0)
    {
        ++levels;
    }
    return levels;
}

} // namespace vkengine
