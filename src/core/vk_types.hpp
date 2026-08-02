#pragma once

#ifdef _WIN32
#  define VK_USE_PLATFORM_WIN32_KHR
#endif

#include <vulkan/vulkan.h>
#include <vk_mem_alloc.h>

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>

#include <cstdint>
#include <array>
#include <string>
#include <vector>

namespace vkengine {

constexpr uint32_t kMaxFramesInFlight = 2;

} // namespace vkengine
