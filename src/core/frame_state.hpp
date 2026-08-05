#pragma once

#include "core/vk_types.hpp"
#include "backend/scene.hpp"
#include "graph/render_graph.hpp"

namespace vkengine
{

// Per-frame GPU resources: command buffer, semaphores/fence, and the host-visible
// UBO + object/indirect/draw-count buffers with their descriptor sets.
struct Frame
{
    VkCommandPool cmdPool = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkSemaphore imageAvailable = VK_NULL_HANDLE;
    VkFence inFlight = VK_NULL_HANDLE;
    VkBuffer uboBuffer = VK_NULL_HANDLE;
    VmaAllocation uboAlloc = VK_NULL_HANDLE;
    void* uboMapped = nullptr;
    VkDescriptorSet uboSet = VK_NULL_HANDLE;
    VkBuffer objectBuffer = VK_NULL_HANDLE; // ObjectData[] SSBO (host-visible)
    VmaAllocation objectAlloc = VK_NULL_HANDLE;
    void* objectMapped = nullptr;
    VkBuffer indirectBuffer = VK_NULL_HANDLE; // VkDrawIndexedIndirectCommand[] (GPU)
    VmaAllocation indirectAlloc = VK_NULL_HANDLE;
    VkBuffer drawCountBuffer = VK_NULL_HANDLE; // uint32 draw count (GPU)
    VmaAllocation drawCountAlloc = VK_NULL_HANDLE;
    VkDescriptorSet objectSet = VK_NULL_HANDLE; // set 2
};

// Shared state handed to every pass: persistent resources (created once at init)
// plus per-frame data. Passes read what they need; they never touch the Renderer.
struct RenderState
{
    // persistent shared descriptors / layouts (filled at init)
    VkDescriptorSetLayout sceneSetLayout = VK_NULL_HANDLE;
    VkDescriptorSetLayout sceneUboLayout = VK_NULL_HANDLE;
    VkDescriptorSetLayout sceneObjectLayout = VK_NULL_HANDLE;
    VkDescriptorSetLayout lightsLayout = VK_NULL_HANDLE;
    VkDescriptorSet sceneSet = VK_NULL_HANDLE;
    VkDescriptorSet lightsSet = VK_NULL_HANDLE;
    VkBuffer geometryVertexBuffer = VK_NULL_HANDLE;
    VkBuffer geometryIndexBuffer = VK_NULL_HANDLE;
    VkFormat colorFormat = VK_FORMAT_UNDEFINED;
    VkFormat depthFormat = VK_FORMAT_UNDEFINED;
    VkFormat velocityFormat = VK_FORMAT_UNDEFINED;
    VkFormat swapFormat = VK_FORMAT_UNDEFINED; // present format (stable across resize)
    VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT;
    VkExtent2D extent{};
    VkSampler linearSampler = VK_NULL_HANDLE; // generic linear + clamp sampler

    // Directional-light shadow map (shared by the shadow pass and the scene
    // bindless descriptor set).
    VkImage shadowImage = VK_NULL_HANDLE;
    VmaAllocation shadowAlloc = VK_NULL_HANDLE;
    VkImageView shadowView = VK_NULL_HANDLE;
    VkSampler shadowSampler = VK_NULL_HANDLE;

    // per-frame
    Frame* frame = nullptr;
    const Camera* camera = nullptr;
    glm::mat4 lightVP = glm::mat4(1.0f);
    float exposure = 1.0f;
    uint32_t objectCount = 0;
    uint32_t frameIndex = 0;

    // Cross-pass graph wiring: each pass writes its output handle here in its
    // declare() (add order), and downstream passes read the inputs they need.
    ResourceHandle shadowHandle = kInvalidHandle;
    ResourceHandle sceneResolveHandle = kInvalidHandle;
    ResourceHandle sceneVelocityHandle = kInvalidHandle;
    ResourceHandle taaOutputHandle = kInvalidHandle;
    ResourceHandle presentHandle = kInvalidHandle;
};

} // namespace vkengine
