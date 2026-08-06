#pragma once

// Pure math helpers for the compressed vertex format, kept free of any Vulkan
// dependencies so they can be unit-tested standalone.
//
//   - `encode_octahedral`: packs an octahedral-halved unit vector into 2 floats.
//   - `decode_octahedral`: inverts it (used by the vertex shader).
//   - `pack_half`/`unpack_half`: float <-> half-float via GLM.

#include <glm/glm.hpp>
#include <glm/gtc/packing.hpp>

#include <cmath>
#include <cstdint>

namespace vkengine
{

// Octahedral encoding of a unit vector into 2 floats in [-1,1].
inline glm::vec2 encode_octahedral(const glm::vec3& n)
{
    const float l1 = std::abs(n.x) + std::abs(n.y) + std::abs(n.z);
    glm::vec3 v(n.x / l1, n.y / l1, n.z / l1);
    glm::vec2 o(v.x, v.y);
    if (v.z < 0.0f)
    {
        o.x = (1.0f - std::abs(v.y)) * (v.x >= 0.0f ? 1.0f : -1.0f);
        o.y = (1.0f - std::abs(v.x)) * (v.y >= 0.0f ? 1.0f : -1.0f);
    }
    return o;
}

inline glm::vec3 decode_octahedral(const glm::vec2& o)
{
    glm::vec3 v(o.x, o.y, 1.0f - std::abs(o.x) - std::abs(o.y));
    if (v.z < 0.0f)
    {
        float tx = (1.0f - std::abs(v.y)) * (v.x >= 0.0f ? 1.0f : -1.0f);
        float ty = (1.0f - std::abs(v.x)) * (v.y >= 0.0f ? 1.0f : -1.0f);
        v.x = tx;
        v.y = ty;
    }
    return glm::normalize(v);
}

inline std::uint16_t pack_half(float v) { return glm::packHalf1x16(v); }
inline float unpack_half(std::uint16_t v) { return glm::unpackHalf1x16(v); }

} // namespace vkengine
