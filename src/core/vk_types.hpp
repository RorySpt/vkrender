#pragma once

#ifdef _WIN32
#define VK_USE_PLATFORM_WIN32_KHR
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

namespace vkengine
{

// Frames the CPU may have in flight while the GPU works on earlier ones. The
// swapchain is created with minImageCount + 1 images, so with a FIFO swapchain
// (3 images) three frames keeps the GPU fed without the CPU ever waiting on an
// image the GPU has not released. Raising it costs one more transient alias heap
// (see the "Alias heap N allocated" log line) plus one more copy of every
// per-frame descriptor set and timestamp range.
constexpr uint32_t kMaxFramesInFlight = 3;

} // namespace vkengine
