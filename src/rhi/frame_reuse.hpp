#pragma once

#include <cstdint>

namespace vkengine
{

inline bool frame_slot_reusable(uint32_t slot_parity, uint32_t last_used, uint32_t current_frame,
                                uint32_t frames_in_flight)
{
    return frames_in_flight > 0 && slot_parity == current_frame % frames_in_flight && current_frame >= last_used &&
        current_frame - last_used >= frames_in_flight;
}

} // namespace vkengine
