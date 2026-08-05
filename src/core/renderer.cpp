#include "core/renderer.hpp"

#include "core/log.hpp"
#include "core/vk_context.hpp"
#include "core/vk_helpers.hpp"

#include <imgui.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_vulkan.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <filesystem>

constexpr const char* kPassNames[] = {"cull", "shadow", "scene", "taa", "post", "ui"};

constexpr const char* kShaderFiles[] = {"scene.vert.glsl", "scene.frag.glsl", "shadow.vert.glsl", "shadow.frag.glsl",
                                        "post.vert.glsl",  "post.frag.glsl",  "cull.comp.glsl",   "sky.vert.glsl",
                                        "sky.frag.glsl",   "taa.vert.glsl",   "taa.frag.glsl"};

namespace vkengine
{

Renderer::Renderer(Context& ctx) : m_ctx(ctx), m_graph(ctx, m_pool) {}

Renderer::~Renderer() { destroy(); }

bool Renderer::init(App& app)
{
    m_app = &app;
    m_state.colorFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
    m_state.depthFormat = VK_FORMAT_D32_SFLOAT;
    m_state.velocityFormat = VK_FORMAT_R16G16_SFLOAT;
    m_state.samples = VK_SAMPLE_COUNT_4_BIT;
    m_state.exposure = 0.62f;
    createSwapchain();
    createPresentSemaphores();
    m_pool.init(m_ctx);
    if (!m_scene.init(m_ctx))
        return false;
    if (!m_model.loadFromFile(m_ctx, std::string(VKENGINE_ASSET_DIR) + "/sphere.glb"))
    {
        return false;
    }
    m_ibl.init(m_ctx);
    createShadowMap();
    createDescriptors();
    createDynamicBuffers();
    buildGeometry();
    buildMeshData();
    m_scene.buildDemoScene(m_model, m_groundMeshId);
    createObjectBuffers();
    createPasses();
    createFrames();
    initImGui();
    return true;
}

void Renderer::destroy()
{
    if (!m_app)
        return; // already destroyed (idempotent for the destructor path)
    vkDeviceWaitIdle(m_ctx.device());
    destroyImGui();
    destroyFrames();
    destroyPasses();
    destroyGeometry();
    destroyObjectBuffers();
    destroyDynamicBuffers();
    destroyDescriptors();
    m_ibl.destroy(m_ctx);
    m_model.destroy(m_ctx);
    m_scene.destroy(m_ctx);
    m_pool.destroy();
    destroyPresentSemaphores();
    destroyShadowMap();
    if (m_timestampPool)
    {
        vkDestroyQueryPool(m_ctx.device(), m_timestampPool, nullptr);
        m_timestampPool = VK_NULL_HANDLE;
    }
    m_swap.destroy(m_ctx);
    m_app = nullptr;
}

void Renderer::createShadowMap()
{
    VkDevice device = m_ctx.device();
    VkImageCreateInfo imageInfo = imageCI(m_state.depthFormat, {kShadowMapSize, kShadowMapSize},
                                          VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
    VmaAllocationCreateInfo allocInfo{};
    allocInfo.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    vmaCreateImage(m_ctx.allocator(), &imageInfo, &allocInfo, &m_state.shadowImage, &m_state.shadowAlloc, nullptr);

    VkImageViewCreateInfo viewInfo = imageViewCI(m_state.shadowImage, m_state.depthFormat, VK_IMAGE_ASPECT_DEPTH_BIT);
    vkCreateImageView(device, &viewInfo, nullptr, &m_state.shadowView);

    VkSamplerCreateInfo samplerInfo = samplerCI(VK_FILTER_LINEAR, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER, 1.0f);
    samplerInfo.compareEnable = VK_TRUE;
    samplerInfo.compareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
    samplerInfo.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;
    vkCreateSampler(device, &samplerInfo, nullptr, &m_state.shadowSampler);
    spdlog::info("Shadow map created ({}x{} {})", kShadowMapSize, kShadowMapSize,
                 static_cast<int>(m_state.depthFormat));
}

void Renderer::destroyShadowMap()
{
    VkDevice device = m_ctx.device();
    if (m_state.shadowSampler)
    {
        vkDestroySampler(device, m_state.shadowSampler, nullptr);
        m_state.shadowSampler = VK_NULL_HANDLE;
    }
    if (m_state.shadowView)
    {
        vkDestroyImageView(device, m_state.shadowView, nullptr);
        m_state.shadowView = VK_NULL_HANDLE;
    }
    if (m_state.shadowImage)
    {
        vkDestroyImage(device, m_state.shadowImage, nullptr);
        vmaFreeMemory(m_ctx.allocator(), m_state.shadowAlloc);
        m_state.shadowImage = VK_NULL_HANDLE;
    }
}

void Renderer::createSwapchain()
{
    VkExtent2D size = m_app->framebufferSize();
    m_swap.create(m_ctx, size.width, size.height);
    m_state.extent = m_swap.extent();
    m_state.swapFormat = m_swap.format();
}

void Renderer::recreateSwapchain()
{
    vkDeviceWaitIdle(m_ctx.device());
    // If the surface has collapsed to zero size (e.g. during minimize), keep the
    // existing swapchain; creating one with a 0x0 extent would fail.
    VkExtent2D fbSize = m_app->framebufferSize();
    if (fbSize.width == 0 || fbSize.height == 0)
    {
        spdlog::info("Swapchain recreate deferred (surface size is zero)");
        return;
    }
    m_pool.reset(); // old-size transient attachments no longer needed
    destroyPasses(); // rebuild pipelines + swapchain-sized TAA history
    destroyPresentSemaphores();
    m_swap.destroy(m_ctx);
    createSwapchain(); // updates m_state.extent/swapFormat
    createPasses();
    createPresentSemaphores();
    spdlog::info("Swapchain recreated: {}x{}", m_swap.extent().width, m_swap.extent().height);
}

void Renderer::createPresentSemaphores()
{
    m_presentSemaphores.resize(m_swap.images().size());
    VkSemaphoreCreateInfo semaphoreCI{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    for (VkSemaphore& semaphore : m_presentSemaphores)
    {
        vkCreateSemaphore(m_ctx.device(), &semaphoreCI, nullptr, &semaphore);
    }
}

void Renderer::destroyPresentSemaphores()
{
    for (VkSemaphore semaphore : m_presentSemaphores)
    {
        vkDestroySemaphore(m_ctx.device(), semaphore, nullptr);
    }
    m_presentSemaphores.clear();
}

void Renderer::initImGui()
{
    VkDevice device = m_ctx.device();

    // GPU timestamp queries: 2 queries per pass, per frame in flight.
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(m_ctx.physicalDevice(), &props);
    m_timestampPeriod = props.limits.timestampPeriod;
    VkQueryPoolCreateInfo queryCI{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    queryCI.queryType = VK_QUERY_TYPE_TIMESTAMP;
    queryCI.queryCount = kMaxPasses * 2 * kMaxFramesInFlight;
    vkCreateQueryPool(device, &queryCI, nullptr, &m_timestampPool);

    // ImGui descriptor pool (standard example sizes).
    VkDescriptorPoolSize poolSizes[] = {
        {VK_DESCRIPTOR_TYPE_SAMPLER, 1000},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1000},
        {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1000},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1000},
        {VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 1000},
        {VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, 1000},
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1000},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1000},
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1000},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC, 1000},
        {VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT, 1000},
    };
    VkDescriptorPoolCreateInfo poolCI{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    poolCI.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
    poolCI.maxSets = 1000 * IM_ARRAYSIZE(poolSizes);
    poolCI.poolSizeCount = IM_ARRAYSIZE(poolSizes);
    poolCI.pPoolSizes = poolSizes;
    vkCreateDescriptorPool(device, &poolCI, nullptr, &m_imguiPool);

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGui::StyleColorsDark();
    ImGui::GetIO().FontGlobalScale = 1.3f; // readable debug overlay
    ImGui_ImplGlfw_InitForVulkan(m_app->window(), true);

    VkFormat swapFormat = m_swap.format();
    ImGui_ImplVulkan_InitInfo info{};
    info.ApiVersion = VK_API_VERSION_1_3;
    info.Instance = m_ctx.instance();
    info.PhysicalDevice = m_ctx.physicalDevice();
    info.Device = device;
    info.QueueFamily = m_ctx.queueFamily();
    info.Queue = m_ctx.graphicsQueue();
    info.DescriptorPool = m_imguiPool;
    info.MinImageCount = kMaxFramesInFlight;
    info.ImageCount = kMaxFramesInFlight;
    info.PipelineInfoMain.RenderPass = VK_NULL_HANDLE;
    info.PipelineInfoMain.Subpass = 0;
    info.PipelineInfoMain.MSAASamples = VK_SAMPLE_COUNT_1_BIT;
    info.PipelineInfoMain.PipelineRenderingCreateInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO_KHR;
    info.PipelineInfoMain.PipelineRenderingCreateInfo.colorAttachmentCount = 1;
    info.PipelineInfoMain.PipelineRenderingCreateInfo.pColorAttachmentFormats = &swapFormat;
    info.UseDynamicRendering = true;
    ImGui_ImplVulkan_Init(&info);
    spdlog::info("ImGui initialized (dynamic rendering, {} passes timestamped)", kMaxPasses);
}

void Renderer::destroyImGui()
{
    if (!m_imguiPool)
        return;
    ImGui_ImplVulkan_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();
    vkDestroyDescriptorPool(m_ctx.device(), m_imguiPool, nullptr);
    m_imguiPool = VK_NULL_HANDLE;
}

void Renderer::beginImGuiFrame()
{
    ImGui_ImplVulkan_NewFrame();
    ImGui_ImplGlfw_NewFrame();
    ImGui::NewFrame();

    ImGui::SetNextWindowPos(ImVec2(12.0f, 12.0f), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSize(ImVec2(360.0f, 280.0f), ImGuiCond_FirstUseEver);
    ImGui::Begin("vkengine");
    float fps = ImGui::GetIO().Framerate;
    ImGui::Text("FPS: %.1f  (%.3f ms/frame)", fps, 1000.0f / std::max(fps, 0.001f));
    ImGui::Separator();
    for (uint32_t i = 0; i < kMaxPasses; ++i)
    {
        ImGui::Text("%s pass: %.3f ms", kPassNames[i], m_passTimesMs[i]);
    }
    ImGui::Separator();
    ImGui::Text("Draw objects: %u", objectCount());
    ImGui::Text("Point lights: %zu", m_scene.lights().size());
    uint64_t hits = m_pool.hits();
    uint64_t misses = m_pool.misses();
    float hitRate = (hits + misses) > 0 ? 100.0f * static_cast<float>(hits) / static_cast<float>(hits + misses) : 0.0f;
    ImGui::Text("Transient images: %zu (hit %.1f%%)", m_pool.size(), hitRate);
    ImGui::End();

    ImGui::Render();
}

void Renderer::readbackTimestamps()
{
    if (!m_timestampPool)
        return;
    std::array<uint64_t, kMaxPasses * 2> timestamps{};
    VkResult result =
        vkGetQueryPoolResults(m_ctx.device(), m_timestampPool, m_frameIndex * kMaxPasses * 2, kMaxPasses * 2,
                              sizeof(timestamps), timestamps.data(), sizeof(uint64_t), VK_QUERY_RESULT_64_BIT);
    if (result != VK_SUCCESS)
        return;
    for (uint32_t i = 0; i < kMaxPasses; ++i)
    {
        uint64_t start = timestamps[i * 2];
        uint64_t end = timestamps[i * 2 + 1];
        m_passTimesMs[i] = (end > start) ? static_cast<float>((end - start) * m_timestampPeriod / 1e6) : 0.0f;
    }
}

void Renderer::createFrames()
{
    VkDevice device = m_ctx.device();
    for (Frame& frame : m_frames)
    {
        VkCommandPoolCreateInfo poolCI = cmdPoolCI(m_ctx.queueFamily());
        vkCreateCommandPool(device, &poolCI, nullptr, &frame.cmdPool);

        VkCommandBufferAllocateInfo allocInfo = cmdBufferACI(frame.cmdPool);
        vkAllocateCommandBuffers(device, &allocInfo, &frame.cmd);

        VkSemaphoreCreateInfo semaphoreCI{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        vkCreateSemaphore(device, &semaphoreCI, nullptr, &frame.imageAvailable);

        VkFenceCreateInfo fenceCI{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        fenceCI.flags = VK_FENCE_CREATE_SIGNALED_BIT; // first wait returns immediately
        vkCreateFence(device, &fenceCI, nullptr, &frame.inFlight);
    }
    spdlog::info("{} frames in flight created", kMaxFramesInFlight);
}

void Renderer::destroyFrames()
{
    VkDevice device = m_ctx.device();
    for (Frame& frame : m_frames)
    {
        if (frame.inFlight)
            vkDestroyFence(device, frame.inFlight, nullptr);
        if (frame.imageAvailable)
            vkDestroySemaphore(device, frame.imageAvailable, nullptr);
        if (frame.cmdPool)
            vkDestroyCommandPool(device, frame.cmdPool, nullptr);
    }
}

namespace
{

    // Halton radical-inverse sequence for the TAA subpixel jitter.
    float halton(uint32_t index, uint32_t base)
    {
        float result = 0.0f;
        float f = 1.0f / static_cast<float>(base);
        uint32_t i = index;
        while (i > 0)
        {
            result += f * static_cast<float>(i % base);
            i /= base;
            f /= static_cast<float>(base);
        }
        return result;
    }

    void createHostBuffer(VmaAllocator allocator, VkDeviceSize size, VkBufferUsageFlags usage, VkBuffer& buffer,
                          VmaAllocation& allocation, void*& mapped)
    {
        VkBufferCreateInfo bufferInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bufferInfo.size = size;
        bufferInfo.usage = usage;
        bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

        VmaAllocationCreateInfo allocInfo{};
        allocInfo.usage = VMA_MEMORY_USAGE_AUTO;
        allocInfo.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
        vmaCreateBuffer(allocator, &bufferInfo, &allocInfo, &buffer, &allocation, nullptr);
        VmaAllocationInfo info{};
        vmaGetAllocationInfo(allocator, allocation, &info);
        mapped = info.pMappedData;
    }

    VkBuffer createDeviceBuffer(Context& ctx, VkDeviceSize size, VkBufferUsageFlags usage, const void* data,
                                VmaAllocation& outAllocation)
    {
        VkBufferCreateInfo bufferInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bufferInfo.size = size;
        bufferInfo.usage = usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

        VmaAllocationCreateInfo deviceAllocInfo{};
        deviceAllocInfo.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
        VkBuffer buffer = VK_NULL_HANDLE;
        vmaCreateBuffer(ctx.allocator(), &bufferInfo, &deviceAllocInfo, &buffer, &outAllocation, nullptr);

        VkBufferCreateInfo stagingInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        stagingInfo.size = size;
        stagingInfo.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        VkBuffer staging = VK_NULL_HANDLE;
        VmaAllocation stagingAlloc = VK_NULL_HANDLE;
        VmaAllocationCreateInfo stagingAllocInfo{};
        stagingAllocInfo.usage = VMA_MEMORY_USAGE_AUTO;
        stagingAllocInfo.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT;
        vmaCreateBuffer(ctx.allocator(), &stagingInfo, &stagingAllocInfo, &staging, &stagingAlloc, nullptr);

        void* mapped = nullptr;
        vmaMapMemory(ctx.allocator(), stagingAlloc, &mapped);
        std::memcpy(mapped, data, size);
        vmaUnmapMemory(ctx.allocator(), stagingAlloc);

        ctx.immediateSubmit(
            [&](VkCommandBuffer cmd)
            {
                VkBufferCopy copy{0, 0, size};
                vkCmdCopyBuffer(cmd, staging, buffer, 1, &copy);
            });

        vmaDestroyBuffer(ctx.allocator(), staging, stagingAlloc);
        return buffer;
    }

} // namespace

void Renderer::createDynamicBuffers()
{
    for (Frame& frame : m_frames)
    {
        createHostBuffer(m_ctx.allocator(), sizeof(SceneUBO), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, frame.uboBuffer,
                         frame.uboAlloc, frame.uboMapped);

        VkDescriptorBufferInfo bufferInfo{frame.uboBuffer, 0, sizeof(SceneUBO)};
        VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        write.dstSet = frame.uboSet;
        write.dstBinding = 0;
        write.descriptorCount = 1;
        write.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        write.pBufferInfo = &bufferInfo;
        vkUpdateDescriptorSets(m_ctx.device(), 1, &write, 0, nullptr);
    }
    spdlog::info("Dynamic UBO buffers created");
}

void Renderer::createObjectBuffers()
{
    for (Frame& frame : m_frames)
    {
        // ObjectData[] SSBO (host-visible, filled per frame).
        createHostBuffer(m_ctx.allocator(), objectCount() * sizeof(ObjectData), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                         frame.objectBuffer, frame.objectAlloc, frame.objectMapped);
        // GPU-written indirect command + draw count buffers.
        VkBufferCreateInfo indirectCI{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        indirectCI.size = objectCount() * sizeof(VkDrawIndexedIndirectCommand);
        indirectCI.usage = VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        VmaAllocationCreateInfo indirectAllocInfo{};
        indirectAllocInfo.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
        vmaCreateBuffer(m_ctx.allocator(), &indirectCI, &indirectAllocInfo, &frame.indirectBuffer, &frame.indirectAlloc,
                        nullptr);
        VkBufferCreateInfo countCI{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        countCI.size = sizeof(uint32_t);
        countCI.usage =
            VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        VmaAllocationCreateInfo countAllocInfo{};
        countAllocInfo.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
        vmaCreateBuffer(m_ctx.allocator(), &countCI, &countAllocInfo, &frame.drawCountBuffer, &frame.drawCountAlloc,
                        nullptr);

        VkDescriptorBufferInfo objectsInfo{frame.objectBuffer, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo meshesInfo{m_meshDataBuffer, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo indirectInfo{frame.indirectBuffer, 0, VK_WHOLE_SIZE};
        VkDescriptorBufferInfo countInfo{frame.drawCountBuffer, 0, VK_WHOLE_SIZE};
        VkWriteDescriptorSet writes[4] = {
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, frame.objectSet, 0, 0, 1,
             VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &objectsInfo, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, frame.objectSet, 1, 0, 1,
             VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &meshesInfo, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, frame.objectSet, 2, 0, 1,
             VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &indirectInfo, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, frame.objectSet, 3, 0, 1,
             VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &countInfo, nullptr},
        };
        vkUpdateDescriptorSets(m_ctx.device(), 4, writes, 0, nullptr);
    }
    spdlog::info("Object/indirect buffers + set 2 created ({} objects)", objectCount());
}

void Renderer::destroyObjectBuffers()
{
    for (Frame& frame : m_frames)
    {
        if (frame.drawCountBuffer)
        {
            vkDestroyBuffer(m_ctx.device(), frame.drawCountBuffer, nullptr);
            vmaFreeMemory(m_ctx.allocator(), frame.drawCountAlloc);
            frame.drawCountBuffer = VK_NULL_HANDLE;
        }
        if (frame.indirectBuffer)
        {
            vkDestroyBuffer(m_ctx.device(), frame.indirectBuffer, nullptr);
            vmaFreeMemory(m_ctx.allocator(), frame.indirectAlloc);
            frame.indirectBuffer = VK_NULL_HANDLE;
        }
        if (frame.objectBuffer)
        {
            vkDestroyBuffer(m_ctx.device(), frame.objectBuffer, nullptr);
            vmaFreeMemory(m_ctx.allocator(), frame.objectAlloc);
            frame.objectBuffer = VK_NULL_HANDLE;
        }
    }
}

void Renderer::destroyDynamicBuffers()
{
    for (Frame& frame : m_frames)
    {
        if (frame.uboBuffer)
        {
            vkDestroyBuffer(m_ctx.device(), frame.uboBuffer, nullptr);
            vmaFreeMemory(m_ctx.allocator(), frame.uboAlloc);
            frame.uboBuffer = VK_NULL_HANDLE;
        }
    }
    if (m_lightsBuffer)
    {
        vkDestroyBuffer(m_ctx.device(), m_lightsBuffer, nullptr);
        vmaFreeMemory(m_ctx.allocator(), m_lightsAlloc);
        m_lightsBuffer = VK_NULL_HANDLE;
    }
}

void Renderer::createDescriptors()
{
    VkDevice device = m_ctx.device();

    m_state.colorFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
    m_state.depthFormat = VK_FORMAT_D32_SFLOAT;
    m_state.velocityFormat = VK_FORMAT_R16G16_SFLOAT;
    m_state.samples = VK_SAMPLE_COUNT_4_BIT;
    m_state.exposure = 0.62f;

    // Point-light SSBO must exist before the set-3 descriptor below is written.
    createHostBuffer(m_ctx.allocator(), kMaxPointLights * sizeof(PointLight), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                     m_lightsBuffer, m_lightsAlloc, m_lightsMapped);

    // scene pass: per-frame camera/light UBO (set 1), also read by the cull compute
    VkDescriptorSetLayoutBinding uboBinding =
        descSetLayoutBinding(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                             VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT);
    VkDescriptorSetLayoutCreateInfo uboLayoutCI{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    uboLayoutCI.bindingCount = 1;
    uboLayoutCI.pBindings = &uboBinding;
    vkCreateDescriptorSetLayout(device, &uboLayoutCI, nullptr, &m_state.sceneUboLayout);

    VkDescriptorPoolSize uboPoolSize{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, kMaxFramesInFlight};
    VkDescriptorPoolCreateInfo uboPoolCI{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    uboPoolCI.maxSets = kMaxFramesInFlight;
    uboPoolCI.poolSizeCount = 1;
    uboPoolCI.pPoolSizes = &uboPoolSize;
    vkCreateDescriptorPool(device, &uboPoolCI, nullptr, &m_sceneUboPool);

    VkDescriptorSetAllocateInfo allocInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    allocInfo.descriptorPool = m_sceneUboPool;
    allocInfo.descriptorSetCount = 1;
    allocInfo.pSetLayouts = &m_state.sceneUboLayout;
    for (Frame& frame : m_frames)
    {
        vkAllocateDescriptorSets(device, &allocInfo, &frame.uboSet);
    }

    // Bindless scene set 0: texture array (PARTIALLY_BOUND), shadow map, IBL.
    VkDescriptorSetLayoutBinding textureBinding = descSetLayoutBinding(
        0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT, kBindlessTextureCount);
    VkDescriptorSetLayoutBinding shadowBinding =
        descSetLayoutBinding(1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT);
    VkDescriptorSetLayoutBinding irradianceBinding =
        descSetLayoutBinding(2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT);
    VkDescriptorSetLayoutBinding prefilterBinding =
        descSetLayoutBinding(3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT);
    VkDescriptorSetLayoutBinding brdfBinding =
        descSetLayoutBinding(4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT);
    VkDescriptorSetLayoutBinding envBinding =
        descSetLayoutBinding(5, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT);
    VkDescriptorSetLayoutBinding bindings[6] = {textureBinding,   shadowBinding, irradianceBinding,
                                                prefilterBinding, brdfBinding,   envBinding};
    VkDescriptorBindingFlags bindingFlags[6] = {VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT, 0, 0, 0, 0, 0};
    VkDescriptorSetLayoutBindingFlagsCreateInfo flagsCI{
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO};
    flagsCI.bindingCount = 6;
    flagsCI.pBindingFlags = bindingFlags;
    VkDescriptorSetLayoutCreateInfo sceneSetLayoutCI{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    sceneSetLayoutCI.pNext = &flagsCI;
    sceneSetLayoutCI.bindingCount = 6;
    sceneSetLayoutCI.pBindings = bindings;
    vkCreateDescriptorSetLayout(device, &sceneSetLayoutCI, nullptr, &m_state.sceneSetLayout);

    VkDescriptorPoolSize scenePoolSize{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, kBindlessTextureCount + 5};
    VkDescriptorPoolCreateInfo scenePoolCI{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    scenePoolCI.maxSets = 1;
    scenePoolCI.poolSizeCount = 1;
    scenePoolCI.pPoolSizes = &scenePoolSize;
    vkCreateDescriptorPool(device, &scenePoolCI, nullptr, &m_sceneSetPool);

    allocInfo.descriptorPool = m_sceneSetPool;
    allocInfo.descriptorSetCount = 1;
    allocInfo.pSetLayouts = &m_state.sceneSetLayout;
    vkAllocateDescriptorSets(device, &allocInfo, &m_state.sceneSet);

    std::vector<VkDescriptorImageInfo> textureInfos;
    textureInfos.reserve(m_scene.textureCount() + m_model.textures().size());
    for (size_t i = 0; i < m_scene.textureCount(); ++i)
    {
        textureInfos.push_back(
            {m_scene.textureSampler(i), m_scene.textureView(i), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL});
    }
    m_modelTexBase = static_cast<uint32_t>(textureInfos.size());
    for (const Texture& tex : m_model.textures())
    {
        textureInfos.push_back({tex.sampler(), tex.view(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL});
    }
    VkWriteDescriptorSet writes[6];
    writes[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    writes[0].dstSet = m_state.sceneSet;
    writes[0].dstBinding = 0;
    writes[0].descriptorCount = static_cast<uint32_t>(textureInfos.size());
    writes[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    writes[0].pImageInfo = textureInfos.data();
    VkDescriptorImageInfo shadowInfo{m_state.shadowSampler, m_state.shadowView,
                                     VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo irradianceInfo{m_ibl.irradianceSampler(), m_ibl.irradianceView(),
                                         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo prefilterInfo{m_ibl.prefilterSampler(), m_ibl.prefilterView(),
                                        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo brdfInfo{m_ibl.brdfSampler(), m_ibl.brdfView(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo envInfo{m_ibl.envSampler(), m_ibl.envView(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    writes[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    writes[1].dstSet = m_state.sceneSet;
    writes[1].dstBinding = 1;
    writes[1].descriptorCount = 1;
    writes[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    writes[1].pImageInfo = &shadowInfo;
    writes[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    writes[2].dstSet = m_state.sceneSet;
    writes[2].dstBinding = 2;
    writes[2].descriptorCount = 1;
    writes[2].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    writes[2].pImageInfo = &irradianceInfo;
    writes[3] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    writes[3].dstSet = m_state.sceneSet;
    writes[3].dstBinding = 3;
    writes[3].descriptorCount = 1;
    writes[3].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    writes[3].pImageInfo = &prefilterInfo;
    writes[4] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    writes[4].dstSet = m_state.sceneSet;
    writes[4].dstBinding = 4;
    writes[4].descriptorCount = 1;
    writes[4].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    writes[4].pImageInfo = &brdfInfo;
    writes[5] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    writes[5].dstSet = m_state.sceneSet;
    writes[5].dstBinding = 5;
    writes[5].descriptorCount = 1;
    writes[5].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    writes[5].pImageInfo = &envInfo;
    vkUpdateDescriptorSets(device, 6, writes, 0, nullptr);

    // Set 2: per-frame object/mesh/indirect SSBOs, shared by culling compute,
    // scene and shadow passes.
    VkDescriptorSetLayoutBinding objectBinding = descSetLayoutBinding(
        0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_COMPUTE_BIT);
    VkDescriptorSetLayoutBinding meshBinding = descSetLayoutBinding(
        1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_COMPUTE_BIT);
    VkDescriptorSetLayoutBinding indirectBinding =
        descSetLayoutBinding(2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT);
    VkDescriptorSetLayoutBinding countBinding =
        descSetLayoutBinding(3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT);
    VkDescriptorSetLayoutBinding objectBindings[4] = {objectBinding, meshBinding, indirectBinding, countBinding};
    VkDescriptorSetLayoutCreateInfo objectLayoutCI{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    objectLayoutCI.bindingCount = 4;
    objectLayoutCI.pBindings = objectBindings;
    vkCreateDescriptorSetLayout(device, &objectLayoutCI, nullptr, &m_state.sceneObjectLayout);

    VkDescriptorPoolSize objectPoolSize{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, kMaxFramesInFlight * 4};
    VkDescriptorPoolCreateInfo objectPoolCI{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    objectPoolCI.maxSets = kMaxFramesInFlight;
    objectPoolCI.poolSizeCount = 1;
    objectPoolCI.pPoolSizes = &objectPoolSize;
    vkCreateDescriptorPool(device, &objectPoolCI, nullptr, &m_sceneObjectPool);

    allocInfo.descriptorPool = m_sceneObjectPool;
    allocInfo.descriptorSetCount = 1;
    allocInfo.pSetLayouts = &m_state.sceneObjectLayout;
    for (Frame& frame : m_frames)
    {
        vkAllocateDescriptorSets(device, &allocInfo, &frame.objectSet);
    }

    // Set 3: point-light SSBO (read by the scene fragment shader).
    VkDescriptorSetLayoutBinding lightBinding =
        descSetLayoutBinding(0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_FRAGMENT_BIT);
    VkDescriptorSetLayoutCreateInfo lightLayoutCI{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    lightLayoutCI.bindingCount = 1;
    lightLayoutCI.pBindings = &lightBinding;
    vkCreateDescriptorSetLayout(device, &lightLayoutCI, nullptr, &m_state.lightsLayout);

    VkDescriptorPoolSize lightPoolSize{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1};
    VkDescriptorPoolCreateInfo lightPoolCI{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    lightPoolCI.maxSets = 1;
    lightPoolCI.poolSizeCount = 1;
    lightPoolCI.pPoolSizes = &lightPoolSize;
    vkCreateDescriptorPool(device, &lightPoolCI, nullptr, &m_lightsPool);

    VkDescriptorSetAllocateInfo lightAllocInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    lightAllocInfo.descriptorPool = m_lightsPool;
    lightAllocInfo.descriptorSetCount = 1;
    lightAllocInfo.pSetLayouts = &m_state.lightsLayout;
    vkAllocateDescriptorSets(device, &lightAllocInfo, &m_state.lightsSet);

    VkDescriptorBufferInfo lightsInfo{m_lightsBuffer, 0, VK_WHOLE_SIZE};
    VkWriteDescriptorSet lightWrite{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    lightWrite.dstSet = m_state.lightsSet;
    lightWrite.dstBinding = 0;
    lightWrite.descriptorCount = 1;
    lightWrite.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    lightWrite.pBufferInfo = &lightsInfo;
    vkUpdateDescriptorSets(device, 1, &lightWrite, 0, nullptr);
}

void Renderer::destroyDescriptors()
{
    VkDevice device = m_ctx.device();
    if (m_lightsPool)
    {
        vkDestroyDescriptorPool(device, m_lightsPool, nullptr);
        m_lightsPool = VK_NULL_HANDLE;
    }
    if (m_state.lightsLayout)
    {
        vkDestroyDescriptorSetLayout(device, m_state.lightsLayout, nullptr);
        m_state.lightsLayout = VK_NULL_HANDLE;
    }
    if (m_sceneObjectPool)
    {
        vkDestroyDescriptorPool(device, m_sceneObjectPool, nullptr);
        m_sceneObjectPool = VK_NULL_HANDLE;
    }
    if (m_state.sceneObjectLayout)
    {
        vkDestroyDescriptorSetLayout(device, m_state.sceneObjectLayout, nullptr);
        m_state.sceneObjectLayout = VK_NULL_HANDLE;
    }
    if (m_sceneSetPool)
    {
        vkDestroyDescriptorPool(device, m_sceneSetPool, nullptr);
        m_sceneSetPool = VK_NULL_HANDLE;
    }
    if (m_state.sceneSetLayout)
    {
        vkDestroyDescriptorSetLayout(device, m_state.sceneSetLayout, nullptr);
        m_state.sceneSetLayout = VK_NULL_HANDLE;
    }
    if (m_sceneUboPool)
    {
        vkDestroyDescriptorPool(device, m_sceneUboPool, nullptr);
        m_sceneUboPool = VK_NULL_HANDLE;
    }
    if (m_state.sceneUboLayout)
    {
        vkDestroyDescriptorSetLayout(device, m_state.sceneUboLayout, nullptr);
        m_state.sceneUboLayout = VK_NULL_HANDLE;
    }
}

void Renderer::checkShaderHotReload()
{
    bool changed = false;
    for (const char* name : kShaderFiles)
    {
        std::error_code ec;
        auto mtime = std::filesystem::last_write_time(std::filesystem::path(VKENGINE_SHADER_DIR) / name, ec);
        if (ec)
            continue;
        auto& last = m_shaderMtimes[name];
        if (last != mtime)
        {
            last = mtime;
            changed = true;
        }
    }
    if (changed)
    {
        spdlog::info("Shader change detected, rebuilding pipelines");
        vkDeviceWaitIdle(m_ctx.device());
        destroyPasses();
        createPasses();
        spdlog::info("Pipelines rebuilt");
    }
}

void Renderer::createPasses()
{
    // Record current shader mtimes so the first hot-reload check is a no-op.
    for (const char* name : kShaderFiles)
    {
        std::error_code ec;
        auto mtime = std::filesystem::last_write_time(std::filesystem::path(VKENGINE_SHADER_DIR) / name, ec);
        if (!ec)
            m_shaderMtimes[name] = mtime;
    }
    m_cullPass.create(m_ctx, m_state);
    m_shadowPass.create(m_ctx, m_state);
    m_scenePass.create(m_ctx, m_state);
    m_taaPass.create(m_ctx, m_state);
    m_postPass.create(m_ctx, m_state);
    m_uiPass.create(m_ctx, m_state);
}

void Renderer::destroyPasses()
{
    m_uiPass.destroy(m_ctx);
    m_postPass.destroy(m_ctx);
    m_taaPass.destroy(m_ctx);
    m_scenePass.destroy(m_ctx);
    m_shadowPass.destroy(m_ctx);
    m_cullPass.destroy(m_ctx);
}

void Renderer::updateCamera(const App::Input& input)
{
    if (input.leftButton)
    {
        m_camera.orbit(static_cast<float>(input.cursorDelta.x) * 0.01f,
                       static_cast<float>(input.cursorDelta.y) * 0.01f);
    }
    if (input.scroll != 0.0)
    {
        m_camera.dolly(static_cast<float>(input.scroll));
    }
}

void Renderer::fillObjects(float time, ObjectData* out)
{
    auto writeObject = [&](uint32_t idx, const glm::mat4& model, const glm::mat4& prevModel, const glm::vec4& color,
                           const glm::vec4& params, uint32_t meshId)
    {
        float maxScale = std::max(
            {glm::length(glm::vec3(model[0])), glm::length(glm::vec3(model[1])), glm::length(glm::vec3(model[2]))});
        float radius = maxScale * m_meshes[meshId].bounds.w;
        out[idx] = {model, prevModel, color, params, glm::vec4(glm::vec3(model[3]), radius), meshId};
    };

    // Point lights are static; copy them into the host-visible SSBO each frame.
    const std::vector<PointLight>& lights = m_scene.lights();
    uint32_t lightCount = static_cast<uint32_t>(lights.size());
    for (uint32_t i = 0; i < kMaxPointLights; ++i)
    {
        PointLight& dst = static_cast<PointLight*>(m_lightsMapped)[i];
        if (i < lightCount)
        {
            dst = lights[i];
        }
        else
        {
            dst.pos = glm::vec4(0.0f, -1000.0f, 0.0f, 1.0f); // far away, zero contribution
            dst.color = glm::vec4(0.0f);
        }
    }

    const std::vector<SceneObject>& sceneObjects = m_scene.objects();
    if (m_prevModels.size() != sceneObjects.size())
    {
        m_prevModels.assign(sceneObjects.size(), glm::mat4(1.0f));
    }

    const glm::mat4 cubeGroupRot = glm::rotate(glm::mat4(1.0f), time * 0.4f, glm::vec3(0.0f, 1.0f, 0.0f));
    const glm::mat4 sphereGroupRot = glm::rotate(glm::mat4(1.0f), time * 0.2f, glm::vec3(0.0f, 1.0f, 0.0f));

    uint32_t idx = 0;
    for (size_t i = 0; i < sceneObjects.size(); ++i)
    {
        const SceneObject& o = sceneObjects[i];
        glm::mat4 model = glm::translate(glm::mat4(1.0f), o.pos) *
            glm::rotate(glm::mat4(1.0f), o.rot.y, glm::vec3(0.0f, 1.0f, 0.0f)) * glm::scale(glm::mat4(1.0f), o.scale);
        if (o.group == 0)
            model = cubeGroupRot * model;
        else if (o.group == 1)
            model = sphereGroupRot * model;
        writeObject(idx++, model, m_prevModels[i], o.color,
                    glm::vec4(static_cast<float>(o.texIndex), o.metallic, o.roughness, o.emissive), o.meshId);
        m_prevModels[i] = model;
    }
}

void Renderer::buildGeometry()
{
    std::vector<Vertex> vertices = m_scene.cpuVertices();
    const uint32_t baseVertex = static_cast<uint32_t>(vertices.size());
    vertices.insert(vertices.end(), m_model.cpuVertices().begin(), m_model.cpuVertices().end());

    std::vector<uint32_t> indices = m_scene.cpuIndices();
    std::vector<uint32_t> modelIndices = m_model.cpuIndices();
    for (uint32_t& index : modelIndices) index += baseVertex;
    indices.insert(indices.end(), modelIndices.begin(), modelIndices.end());

    m_geometryVertexBuffer =
        createDeviceBuffer(m_ctx, vertices.size() * sizeof(Vertex), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, vertices.data(),
                           m_geometryVertexAlloc);
    m_geometryIndexBuffer = createDeviceBuffer(m_ctx, indices.size() * sizeof(uint32_t),
                                               VK_BUFFER_USAGE_INDEX_BUFFER_BIT, indices.data(), m_geometryIndexAlloc);
    m_state.geometryVertexBuffer = m_geometryVertexBuffer;
    m_state.geometryIndexBuffer = m_geometryIndexBuffer;
    spdlog::info("Concatenated geometry: {} verts, {} indices", vertices.size(), indices.size());
}

void Renderer::buildMeshData()
{
    m_meshes.clear();
    // mesh 0 = cube
    MeshData cube{};
    cube.counts = glm::uvec4(m_scene.cubeIndexCount(), 0, 0, 0);
    cube.bounds = glm::vec4(0.0f, 0.0f, 0.0f, 0.866f);
    m_meshes.push_back(cube);
    // model meshes, offset by the full scene geometry in the concatenated buffers.
    // The model's indices are pre-offset by the scene vertex count in
    // buildGeometry, so the vertex offset here is only the model's local
    // baseVertex (adding the scene count again would double-count).
    const uint32_t firstIndex = m_scene.totalIndexCount();
    for (const MeshData& mesh : m_model.meshes())
    {
        MeshData md{};
        md.counts = glm::uvec4(mesh.counts.x, mesh.counts.y + firstIndex, mesh.counts.z, 0);
        md.bounds = mesh.bounds;
        m_meshes.push_back(md);
    }
    // ground plane quad (appended last; its meshId is m_meshes.size() - 1)
    m_groundMeshId = static_cast<uint32_t>(m_meshes.size());
    MeshData plane{};
    // The plane's indices are already absolute in the concatenated buffer, so the
    // vertex offset must be 0 (adding it would double-count).
    plane.counts = glm::uvec4(m_scene.planeIndexCount(), m_scene.planeIndexOffset(), 0, 0);
    plane.bounds = glm::vec4(0.0f, 0.0f, 0.0f, 22.0f); // half-diagonal of the 30x30 plane
    m_meshes.push_back(plane);
    m_meshDataBuffer = createDeviceBuffer(m_ctx, m_meshes.size() * sizeof(MeshData), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                          m_meshes.data(), m_meshDataAlloc);
    spdlog::info("{} mesh records in SSBO", m_meshes.size());
}

void Renderer::destroyGeometry()
{
    if (m_meshDataBuffer)
    {
        vkDestroyBuffer(m_ctx.device(), m_meshDataBuffer, nullptr);
        vmaFreeMemory(m_ctx.allocator(), m_meshDataAlloc);
        m_meshDataBuffer = VK_NULL_HANDLE;
    }
    if (m_geometryIndexBuffer)
    {
        vkDestroyBuffer(m_ctx.device(), m_geometryIndexBuffer, nullptr);
        vmaFreeMemory(m_ctx.allocator(), m_geometryIndexAlloc);
        m_geometryIndexBuffer = VK_NULL_HANDLE;
    }
    if (m_geometryVertexBuffer)
    {
        vkDestroyBuffer(m_ctx.device(), m_geometryVertexBuffer, nullptr);
        vmaFreeMemory(m_ctx.allocator(), m_geometryVertexAlloc);
        m_geometryVertexBuffer = VK_NULL_HANDLE;
    }
}

void Renderer::updateSceneUniforms(Frame& frame, float aspect, const glm::vec3& eye)
{
    const glm::vec3 lightDir = glm::normalize(glm::vec3(0.5f, 1.0f, 0.3f));
    // lightDir is the vector from a shaded point toward the sun, so the shadow
    // camera must look at the scene from that same side.
    glm::vec3 lightPos = lightDir * 25.0f;
    glm::mat4 lightView = glm::lookAt(lightPos, glm::vec3(0.0f), glm::vec3(0.0f, 1.0f, 0.0f));
    glm::mat4 lightProj = glm::orthoRH_ZO(-15.0f, 15.0f, -15.0f, 15.0f, 0.1f, 60.0f);
    lightProj[1][1] *= -1.0f;
    m_state.lightVP = lightProj * lightView;

    // TAA subpixel jitter: Halton(2,3) over a 1-pixel span (±0.5px), in NDC units.
    glm::vec2 jitterNDC((halton(m_frameCounter + 1, 2) - 0.5f) * 2.0f / static_cast<float>(m_swap.extent().width),
                        (halton(m_frameCounter + 1, 3) - 0.5f) * 2.0f / static_cast<float>(m_swap.extent().height));
    m_camera.setJitter(jitterNDC);

    SceneUBO* ubo = static_cast<SceneUBO*>(frame.uboMapped);
    ubo->viewProj = m_camera.proj(aspect) * m_camera.view();
    ubo->prevViewProj = m_prevViewProj;
    ubo->jitter = glm::vec4(jitterNDC, 0.0f, 0.0f);
    ubo->prevJitter = glm::vec4(m_prevJitter, 0.0f, 0.0f);
    ubo->lightVP = m_state.lightVP;
    ubo->cameraPos = glm::vec4(eye, 1.0f);
    ubo->lightDir = glm::vec4(lightDir, 0.0f);
    ubo->lightColor = glm::vec4(1.6f, 1.35f, 1.05f, 1.0f); // HDR intensity (warm sunlight)
    ubo->ambient = glm::vec4(1.0f, 1.0f, 1.0f, 1.0f); // IBL intensity scale
    ubo->misc = glm::vec4(static_cast<float>(objectCount()), static_cast<float>(m_scene.lights().size()), 0.0f, 0.0f);

    m_prevViewProj = ubo->viewProj;
    m_prevJitter = jitterNDC;
}

void Renderer::drawFrame()
{
    checkShaderHotReload();
    // Minimized or zero-size surface: there is nothing to render to. Wait for a
    // window event (restore/resize) instead of spinning or rebuilding the
    // swapchain with an invalid 0x0 extent.
    VkExtent2D fbSize = m_app->framebufferSize();
    if (m_app->iconified() || fbSize.width == 0 || fbSize.height == 0 || m_swap.handle() == VK_NULL_HANDLE)
    {
        glfwWaitEvents();
        return;
    }

    VkDevice device = m_ctx.device();
    Frame& frame = m_frames[m_frameIndex];
    vkWaitForFences(device, 1, &frame.inFlight, VK_TRUE, UINT64_MAX);
    // The query range for this frame is first written by an earlier frame; skip the
    // readback until every range has been used at least once.
    if (m_frameCounter >= kMaxFramesInFlight)
        readbackTimestamps();

    VkResult result =
        vkAcquireNextImageKHR(device, m_swap.handle(), UINT64_MAX, frame.imageAvailable, VK_NULL_HANDLE, &m_imageIndex);
    if (result == VK_ERROR_OUT_OF_DATE_KHR)
    {
        recreateSwapchain();
        return;
    }
    if (result != VK_SUCCESS && result != VK_SUBOPTIMAL_KHR)
    {
        spdlog::error("vkAcquireNextImageKHR returned {}", static_cast<int>(result));
    }

    vkResetFences(device, 1, &frame.inFlight);
    vkResetCommandPool(device, frame.cmdPool, 0);

    VkCommandBuffer cmd = frame.cmd;
    VkCommandBufferBeginInfo beginInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &beginInfo);

    float aspect = static_cast<float>(m_swap.extent().width) / static_cast<float>(std::max(1u, m_swap.extent().height));
    updateSceneUniforms(frame, aspect, m_camera.eye());
    fillObjects(m_app->time(), static_cast<ObjectData*>(frame.objectMapped));
    beginImGuiFrame();

    // Fill the per-frame render state handed to every pass.
    m_state.frame = &frame;
    m_state.camera = &m_camera;
    m_state.objectCount = objectCount();
    m_state.frameIndex = m_frameIndex;

    ResourceHandle present = buildGraph(m_swap.images()[m_imageIndex], m_swap.views()[m_imageIndex]);
    m_graph.setTimestampPool(m_timestampPool, m_frameIndex * kMaxPasses * 2);
    m_graph.execute(cmd, present);
    m_taaPass.advance(); // next frame reads the history this frame wrote

    vkEndCommandBuffer(cmd);

    VkSemaphoreSubmitInfo waitInfo{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
    waitInfo.semaphore = frame.imageAvailable;
    waitInfo.stageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
    VkSemaphoreSubmitInfo signalInfo{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
    signalInfo.semaphore = m_presentSemaphores[m_imageIndex];
    signalInfo.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    VkCommandBufferSubmitInfo cmdInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
    cmdInfo.commandBuffer = cmd;

    VkSubmitInfo2 submitInfo{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
    submitInfo.waitSemaphoreInfoCount = 1;
    submitInfo.pWaitSemaphoreInfos = &waitInfo;
    submitInfo.signalSemaphoreInfoCount = 1;
    submitInfo.pSignalSemaphoreInfos = &signalInfo;
    submitInfo.commandBufferInfoCount = 1;
    submitInfo.pCommandBufferInfos = &cmdInfo;
    VkResult submitResult = vkQueueSubmit2(m_ctx.graphicsQueue(), 1, &submitInfo, frame.inFlight);
    if (submitResult != VK_SUCCESS)
    {
        spdlog::error("vkQueueSubmit2 failed: {}", static_cast<int>(submitResult));
    }

    VkSwapchainKHR swapchain = m_swap.handle();
    VkPresentInfoKHR presentInfo{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
    presentInfo.waitSemaphoreCount = 1;
    presentInfo.pWaitSemaphores = &m_presentSemaphores[m_imageIndex];
    presentInfo.swapchainCount = 1;
    presentInfo.pSwapchains = &swapchain;
    presentInfo.pImageIndices = &m_imageIndex;
    result = vkQueuePresentKHR(m_ctx.graphicsQueue(), &presentInfo);
    if (result != VK_SUCCESS && result != VK_ERROR_OUT_OF_DATE_KHR && result != VK_SUBOPTIMAL_KHR)
    {
        spdlog::error("vkQueuePresentKHR failed: {}", static_cast<int>(result));
    }

    if (result == VK_ERROR_OUT_OF_DATE_KHR || result == VK_SUBOPTIMAL_KHR || m_app->wasResized())
    {
        m_app->clearResized();
        recreateSwapchain();
    }
    m_app->clearScroll();

    m_frameIndex = (m_frameIndex + 1) % kMaxFramesInFlight;
    ++m_frameCounter;
}

ResourceHandle Renderer::buildGraph(VkImage swapImage, VkImageView swapView)
{
    m_graph.clear();
    m_graph.setFrameIndex(static_cast<uint32_t>(m_frameCounter));

    // The swapchain image/view arrive per frame (after acquire).
    m_postPass.setSwapchain(swapImage, swapView);

    // Passes declare in add order; each writes its output handle into RenderState
    // so downstream passes can read the input they depend on.
    auto add = [this](Pass& pass)
    {
        m_graph.addPass(
            pass.name(), [this, &pass](ResourceBuilder& b) { pass.declare(b, m_state); },
            [this, &pass](RecordContext& c) { pass.record(c, m_state); });
    };
    add(m_cullPass);
    add(m_shadowPass);
    add(m_scenePass);
    add(m_taaPass);
    add(m_postPass);
    add(m_uiPass);

    m_graph.build();
    return m_state.presentHandle;
}

} // namespace vkengine
