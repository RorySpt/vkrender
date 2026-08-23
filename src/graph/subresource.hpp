#pragma once

#include <cstdint>

namespace vkengine
{

inline constexpr uint32_t kRemainingSubresources = UINT32_MAX;

struct ImageSubresourceRange
{
    uint32_t base_mip = 0;
    uint32_t mip_count = kRemainingSubresources;
    uint32_t base_layer = 0;
    uint32_t layer_count = kRemainingSubresources;
};

// Resolves "remaining" counts and rejects empty or out-of-bounds ranges.
inline bool normalize_subresource_range(ImageSubresourceRange range, uint32_t total_mips, uint32_t total_layers,
                                        ImageSubresourceRange& normalized)
{
    if (total_mips == 0 || total_layers == 0 || range.base_mip >= total_mips || range.base_layer >= total_layers)
        return false;

    if (range.mip_count == kRemainingSubresources)
        range.mip_count = total_mips - range.base_mip;
    if (range.layer_count == kRemainingSubresources)
        range.layer_count = total_layers - range.base_layer;

    if (range.mip_count == 0 || range.layer_count == 0 || range.mip_count > total_mips - range.base_mip ||
        range.layer_count > total_layers - range.base_layer)
        return false;

    normalized = range;
    return true;
}

} // namespace vkengine
