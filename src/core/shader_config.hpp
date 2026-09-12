#pragma once

#include <cstdint>

// The constants the C++ side and the GLSL side both need, because each of them is an array
// bound in a shader *and* a size the renderer allocates or a descriptor count it declares.
//
// Every one of these travels as a shader macro: both compilation paths (the renderer's in
// backend/pipeline.cpp and the build-time validation tool in tools/shader_check.cpp) add
// them from here, so the GLSL bound cannot drift from the C++ number. The alternative is
// what the bindless texture array did -- `uniform sampler2D uTextures[16]` against a
// `kBindlessTextureCount` in another file, two copies of one number with nothing tying
// them together.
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

// The bindless sampler array: one entry per texture the renderer can address, and the GLSL
// bound of scene.frag.glsl's uTextures. The scene's procedural textures and the loaded
// model's have to fit inside it; create_descriptors() refuses a scene that does not, because
// the descriptor write has no bound of its own.
inline constexpr uint32_t kBindlessTextureCount = 16;
inline constexpr const char* kBindlessTextureMacro = "kBindlessTextureCount";

// The ceiling on how many point lights this renderer will upload.
//
// It is no longer a shader array bound: the light buffer is declared with a runtime length and
// the shaders iterate over lightsBuf.lights.length(), so the count they see is the count that
// was written. What remains here is a bound on the CPU side -- per frame in flight the buffer
// is light_capacity_ * sizeof(RuntimePointLight) bytes, and a scene that declares more lights
// than this is reported rather than silently truncated.
//
// 4096 lights is 128 KiB per frame in flight, which is far below any device's
// maxStorageBufferRange; the number is chosen so a malformed scene cannot ask for an allocation
// that fails at creation with a less useful message.
inline constexpr uint32_t kMaxPointLights = 4096;
inline constexpr const char* kMaxPointLightsMacro = "kMaxPointLights";

// Lights one cluster tile can hold. The per-tile list is sized from this on the CPU and the
// cluster shader stops appending at the same number, so a tile cannot overrun its slice.
inline constexpr uint32_t kMaxLightsPerTile = 32;
inline constexpr const char* kMaxLightsPerTileMacro = "kMaxLightsPerTile";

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
