#pragma once

#include <cstdint>

namespace vkengine
{

// Pass lifetimes are inclusive: two resources used by the same pass cannot
// alias even if one is only read and the other is only written there.
constexpr bool lifetimes_overlap(uint32_t firstA, uint32_t lastA, uint32_t firstB, uint32_t lastB)
{
    return !(lastA < firstB || lastB < firstA);
}

// Memory ranges are half-open [offset, offset + size), so adjacent placements
// do not alias.
constexpr bool memory_ranges_overlap(uint64_t offsetA, uint64_t sizeA, uint64_t offsetB, uint64_t sizeB)
{
    return offsetA < offsetB + sizeB && offsetB < offsetA + sizeA;
}

// True when the second resource reuses memory previously occupied by the
// first. Vulkan requires a memory dependency between the two lifetimes.
constexpr bool requires_alias_handoff(uint32_t firstA, uint32_t lastA, uint64_t offsetA, uint64_t sizeA,
                                      uint32_t firstB, uint32_t lastB, uint64_t offsetB, uint64_t sizeB)
{
    return lastA < firstB && !lifetimes_overlap(firstA, lastA, firstB, lastB) &&
        memory_ranges_overlap(offsetA, sizeA, offsetB, sizeB);
}

} // namespace vkengine
