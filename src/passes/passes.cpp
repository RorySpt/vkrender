#include "passes/passes.hpp"

#include "core/log.hpp"
#include "core/vk_context.hpp"
#include "core/vk_helpers.hpp"

#include <imgui.h>
#include <imgui_impl_vulkan.h>

#include <algorithm>

namespace vkengine
{

// ---------------------------------------------------------------------------
// CullPass
// ---------------------------------------------------------------------------

void CullPass::create(Context& ctx, RenderState& state)
{
    auto cs = compileGlsl(loadShaderFile("cull.comp.glsl"), VK_SHADER_STAGE_COMPUTE_BIT, "cull.comp.glsl");
    if (cs.empty())
    {
        spdlog::critical("Failed to compile cull shader");
        std::abort();
    }
    m_pipeline = Pipeline::createCompute(ctx, cs, {state.sceneUboLayout, state.sceneObjectLayout});
}

void CullPass::destroy(Context& ctx) { m_pipeline.destroy(ctx.device()); }

void CullPass::declare(ResourceBuilder&, RenderState&) {}

void CullPass::record(RecordContext& ctx, RenderState& state)
{
    Frame& frame = *state.frame;
    // Reset the draw count before the culling pass accumulates into it.
    vkCmdFillBuffer(ctx.cmd(), frame.drawCountBuffer, 0, sizeof(uint32_t), 0);
    VkBufferMemoryBarrier2 resetBarrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2};
    resetBarrier.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    resetBarrier.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    resetBarrier.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    resetBarrier.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    resetBarrier.buffer = frame.drawCountBuffer;
    resetBarrier.offset = 0;
    resetBarrier.size = VK_WHOLE_SIZE;
    VkDependencyInfo resetDep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    resetDep.bufferMemoryBarrierCount = 1;
    resetDep.pBufferMemoryBarriers = &resetBarrier;
    vkCmdPipelineBarrier2(ctx.cmd(), &resetDep);

    vkCmdBindPipeline(ctx.cmd(), VK_PIPELINE_BIND_POINT_COMPUTE, m_pipeline.pipeline());
    VkDescriptorSet sets[2] = {frame.uboSet, frame.objectSet};
    vkCmdBindDescriptorSets(ctx.cmd(), VK_PIPELINE_BIND_POINT_COMPUTE, m_pipeline.layout(), 0, 2, sets, 0, nullptr);
    vkCmdDispatch(ctx.cmd(), (state.objectCount + kWorkgroup - 1) / kWorkgroup, 1, 1);
}

// ---------------------------------------------------------------------------
// ShadowPass
// ---------------------------------------------------------------------------

void ShadowPass::create(Context& ctx, RenderState& state)
{
    auto vs = compileGlsl(loadShaderFile("shadow.vert.glsl"), VK_SHADER_STAGE_VERTEX_BIT, "shadow.vert.glsl");
    auto fs = compileGlsl(loadShaderFile("shadow.frag.glsl"), VK_SHADER_STAGE_FRAGMENT_BIT, "shadow.frag.glsl");
    if (vs.empty() || fs.empty())
    {
        spdlog::critical("Failed to compile shadow shaders");
        std::abort();
    }
    VkPushConstantRange pushConstant{VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(glm::mat4)};
    VertexLayout vertexLayout;
    vertexLayout.bindings = {{0, sizeof(Vertex), VK_VERTEX_INPUT_RATE_VERTEX}};
    vertexLayout.attributes = {{0, 0, VK_FORMAT_R16G16B16_SFLOAT, offsetof(Vertex, pos)}};
    m_pipeline = Pipeline::create(ctx, vs, fs, vertexLayout, {state.sceneObjectLayout}, &pushConstant, 1, {},
                                  state.depthFormat, VK_SAMPLE_COUNT_1_BIT, 1.0f, 1.0f);
}

void ShadowPass::destroy(Context& ctx) { m_pipeline.destroy(ctx.device()); }

void ShadowPass::declare(ResourceBuilder& b, RenderState& state)
{
    ImageDesc desc{
        state.depthFormat, {kSize, kSize}, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT};
    m_shadowHandle = b.addExternalImage("shadowMap", state.shadowImage, state.shadowView, desc,
                                        VK_IMAGE_LAYOUT_UNDEFINED, ResourceUsage::DepthWrite);
    state.shadowHandle = m_shadowHandle;
}

void ShadowPass::record(RecordContext& ctx, RenderState& state)
{
    Frame& frame = *state.frame;
    // Make the culling pass's buffer writes visible to the indirect draw.
    VkBufferMemoryBarrier2 barriers[2]{};
    for (VkBufferMemoryBarrier2& b : barriers)
    {
        b.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2;
        b.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        b.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        b.dstStageMask = VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT;
        b.dstAccessMask = VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
        b.offset = 0;
        b.size = VK_WHOLE_SIZE;
    }
    barriers[0].buffer = frame.indirectBuffer;
    barriers[1].buffer = frame.drawCountBuffer;
    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.bufferMemoryBarrierCount = 2;
    dep.pBufferMemoryBarriers = barriers;
    vkCmdPipelineBarrier2(ctx.cmd(), &dep);

    VkClearValue clearDepth;
    clearDepth.depthStencil = {1.0f, 0u};
    VkRenderingAttachmentInfo depthAtt =
        renderingAttachment(ctx.imageView(m_shadowHandle), ctx.layout(m_shadowHandle), VK_ATTACHMENT_LOAD_OP_CLEAR,
                            VK_ATTACHMENT_STORE_OP_STORE, clearDepth);
    VkRenderingInfo renderingInfo = renderingCI(ctx.extent(m_shadowHandle), nullptr, 0, &depthAtt);
    vkCmdBeginRendering(ctx.cmd(), &renderingInfo);
    setViewportAndScissor(ctx.cmd(), ctx.extent(m_shadowHandle));

    vkCmdBindPipeline(ctx.cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS, m_pipeline.pipeline());
    vkCmdPushConstants(ctx.cmd(), m_pipeline.layout(), VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(glm::mat4),
                       &state.lightVP);
    VkDescriptorSet shadowSet = frame.objectSet;
    vkCmdBindDescriptorSets(ctx.cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS, m_pipeline.layout(), 0, 1, &shadowSet, 0,
                            nullptr);
    VkDeviceSize zero = 0;
    vkCmdBindVertexBuffers(ctx.cmd(), 0, 1, &state.geometryVertexBuffer, &zero);
    vkCmdBindIndexBuffer(ctx.cmd(), state.geometryIndexBuffer, 0, VK_INDEX_TYPE_UINT32);
    vkCmdDrawIndexedIndirectCount(ctx.cmd(), frame.indirectBuffer, 0, frame.drawCountBuffer, 0, state.objectCount,
                                  sizeof(VkDrawIndexedIndirectCommand));
    vkCmdEndRendering(ctx.cmd());
}

// ---------------------------------------------------------------------------
// ScenePass
// ---------------------------------------------------------------------------

void ScenePass::create(Context& ctx, RenderState& state)
{
    auto vs = compileGlsl(loadShaderFile("scene.vert.glsl"), VK_SHADER_STAGE_VERTEX_BIT, "scene.vert.glsl");
    auto fs = compileGlsl(loadShaderFile("scene.frag.glsl"), VK_SHADER_STAGE_FRAGMENT_BIT, "scene.frag.glsl");
    if (vs.empty() || fs.empty())
    {
        spdlog::critical("Failed to compile scene shaders");
        std::abort();
    }
    VertexLayout vertexLayout;
    vertexLayout.bindings = {{0, sizeof(Vertex), VK_VERTEX_INPUT_RATE_VERTEX}};
    vertexLayout.attributes = {
        {0, 0, VK_FORMAT_R16G16B16_SFLOAT, offsetof(Vertex, pos)},
        {1, 0, VK_FORMAT_R16G16_SFLOAT, offsetof(Vertex, oct)},
        {2, 0, VK_FORMAT_R16G16_SFLOAT, offsetof(Vertex, uv)},
    };
    std::vector<VkDescriptorSetLayout> setLayouts = {state.sceneSetLayout, state.sceneUboLayout,
                                                     state.sceneObjectLayout, state.lightsLayout};
    m_pipeline = Pipeline::create(ctx, vs, fs, vertexLayout, setLayouts, nullptr, 0,
                                  std::vector<VkFormat>{state.colorFormat, state.velocityFormat}, state.depthFormat,
                                  state.samples);

    // Sky background: fullscreen triangle sampling the environment cubemap.
    auto skyVs = compileGlsl(loadShaderFile("sky.vert.glsl"), VK_SHADER_STAGE_VERTEX_BIT, "sky.vert.glsl");
    auto skyFs = compileGlsl(loadShaderFile("sky.frag.glsl"), VK_SHADER_STAGE_FRAGMENT_BIT, "sky.frag.glsl");
    if (skyVs.empty() || skyFs.empty())
    {
        spdlog::critical("Failed to compile sky shaders");
        std::abort();
    }
    VertexLayout emptyLayout;
    VkPushConstantRange skyPushConstant{VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(SkyPC)};
    m_skyPipeline = Pipeline::create(ctx, skyVs, skyFs, emptyLayout, {state.sceneSetLayout}, &skyPushConstant, 1,
                                     std::vector<VkFormat>{state.colorFormat, state.velocityFormat}, state.depthFormat,
                                     state.samples, 0.0f, 0.0f,
                                     /*depthTest=*/false);
}

void ScenePass::destroy(Context& ctx)
{
    VkDevice device = ctx.device();
    m_skyPipeline.destroy(device);
    m_pipeline.destroy(device);
}

void ScenePass::declare(ResourceBuilder& b, RenderState& state)
{
    m_colorHandle =
        b.addImage("sceneColor", {state.colorFormat, state.extent, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, state.samples},
                   ResourceUsage::ColorWrite);
    m_resolveHandle =
        b.addImage("sceneResolve",
                   {state.colorFormat, state.extent, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                    VK_SAMPLE_COUNT_1_BIT},
                   ResourceUsage::ColorWrite);
    m_velocityColorHandle = b.addImage(
        "velocityColor", {state.velocityFormat, state.extent, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, state.samples},
        ResourceUsage::ColorWrite);
    m_velocityHandle =
        b.addImage("velocityResolve",
                   {state.velocityFormat, state.extent,
                    VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, VK_SAMPLE_COUNT_1_BIT},
                   ResourceUsage::ColorWrite);
    m_depthHandle = b.addImage(
        "sceneDepth", {state.depthFormat, state.extent, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, state.samples},
        ResourceUsage::DepthWrite);
    b.readImage(state.shadowHandle, ResourceUsage::DepthRead);
    state.sceneResolveHandle = m_resolveHandle;
    state.sceneVelocityHandle = m_velocityHandle;
}

void ScenePass::record(RecordContext& ctx, RenderState& state)
{
    Frame& frame = *state.frame;
    VkClearValue clearColor;
    clearColor.color = {{0.02f, 0.02f, 0.05f, 1.0f}};
    VkClearValue clearVelocity;
    clearVelocity.color = {{0.0f, 0.0f, 0.0f, 0.0f}};
    VkClearValue clearDepth;
    clearDepth.depthStencil = {1.0f, 0u};
    VkRenderingAttachmentInfo colorAtt =
        renderingAttachment(ctx.imageView(m_colorHandle), ctx.layout(m_colorHandle), VK_ATTACHMENT_LOAD_OP_CLEAR,
                            VK_ATTACHMENT_STORE_OP_DONT_CARE, clearColor);
    colorAtt.resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
    colorAtt.resolveImageView = ctx.imageView(m_resolveHandle);
    colorAtt.resolveImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    VkRenderingAttachmentInfo velocityAtt =
        renderingAttachment(ctx.imageView(m_velocityColorHandle), ctx.layout(m_velocityColorHandle),
                            VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_DONT_CARE, clearVelocity);
    velocityAtt.resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
    velocityAtt.resolveImageView = ctx.imageView(m_velocityHandle);
    velocityAtt.resolveImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    VkRenderingAttachmentInfo depthAtt =
        renderingAttachment(ctx.imageView(m_depthHandle), ctx.layout(m_depthHandle), VK_ATTACHMENT_LOAD_OP_CLEAR,
                            VK_ATTACHMENT_STORE_OP_DONT_CARE, clearDepth);
    VkRenderingAttachmentInfo attachments[2] = {colorAtt, velocityAtt};
    VkRenderingInfo renderingInfo = renderingCI(ctx.extent(m_colorHandle), attachments, 2, &depthAtt);
    vkCmdBeginRendering(ctx.cmd(), &renderingInfo);
    setViewportAndScissor(ctx.cmd(), ctx.extent(m_colorHandle));

    // Sky background first: fullscreen triangle, no depth test/write.
    float aspect = static_cast<float>(state.extent.width) / static_cast<float>(std::max(1u, state.extent.height));
    glm::mat4 invViewProj = glm::inverse(state.camera->proj(aspect) * state.camera->view());
    SkyPC skyPc{invViewProj, glm::vec4(state.camera->eye(), 1.0f),
                glm::vec4(static_cast<float>(state.extent.width), static_cast<float>(state.extent.height), 0.0f, 0.0f)};
    vkCmdBindPipeline(ctx.cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS, m_skyPipeline.pipeline());
    vkCmdPushConstants(ctx.cmd(), m_skyPipeline.layout(), VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(skyPc), &skyPc);
    VkDescriptorSet skySet = state.sceneSet;
    vkCmdBindDescriptorSets(ctx.cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS, m_skyPipeline.layout(), 0, 1, &skySet, 0,
                            nullptr);
    vkCmdDraw(ctx.cmd(), 3, 1, 0, 0);

    vkCmdBindPipeline(ctx.cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS, m_pipeline.pipeline());
    VkDescriptorSet sceneSets[4] = {state.sceneSet, frame.uboSet, frame.objectSet, state.lightsSet};
    vkCmdBindDescriptorSets(ctx.cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS, m_pipeline.layout(), 0, 4, sceneSets, 0,
                            nullptr);
    VkDeviceSize zero = 0;
    vkCmdBindVertexBuffers(ctx.cmd(), 0, 1, &state.geometryVertexBuffer, &zero);
    vkCmdBindIndexBuffer(ctx.cmd(), state.geometryIndexBuffer, 0, VK_INDEX_TYPE_UINT32);
    vkCmdDrawIndexedIndirectCount(ctx.cmd(), frame.indirectBuffer, 0, frame.drawCountBuffer, 0, state.objectCount,
                                  sizeof(VkDrawIndexedIndirectCommand));
    vkCmdEndRendering(ctx.cmd());
}

// ---------------------------------------------------------------------------
// TaaPass
// ---------------------------------------------------------------------------

void TaaPass::create(Context& ctx, RenderState& state)
{
    VkDevice device = ctx.device();
    m_ctx = &ctx;

    VkDescriptorSetLayoutBinding bindings[3] = {
        descSetLayoutBinding(0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT),
        descSetLayoutBinding(1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT),
        descSetLayoutBinding(2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT),
    };
    VkDescriptorSetLayoutCreateInfo layoutCI{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    layoutCI.bindingCount = 3;
    layoutCI.pBindings = bindings;
    vkCreateDescriptorSetLayout(device, &layoutCI, nullptr, &m_setLayout);
    VkDescriptorPoolSize poolSize{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, kMaxFramesInFlight * 3};
    VkDescriptorPoolCreateInfo poolCI{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    poolCI.maxSets = kMaxFramesInFlight;
    poolCI.poolSizeCount = 1;
    poolCI.pPoolSizes = &poolSize;
    vkCreateDescriptorPool(device, &poolCI, nullptr, &m_pool);
    VkDescriptorSetAllocateInfo allocInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    allocInfo.descriptorPool = m_pool;
    allocInfo.descriptorSetCount = 1;
    allocInfo.pSetLayouts = &m_setLayout;
    for (uint32_t i = 0; i < kMaxFramesInFlight; ++i)
    {
        vkAllocateDescriptorSets(device, &allocInfo, &m_sets[i]);
    }

    auto vs = compileGlsl(loadShaderFile("taa.vert.glsl"), VK_SHADER_STAGE_VERTEX_BIT, "taa.vert.glsl");
    auto fs = compileGlsl(loadShaderFile("taa.frag.glsl"), VK_SHADER_STAGE_FRAGMENT_BIT, "taa.frag.glsl");
    if (vs.empty() || fs.empty())
    {
        spdlog::critical("Failed to compile taa shaders");
        std::abort();
    }
    VertexLayout emptyLayout;
    m_pipeline = Pipeline::create(ctx, vs, fs, emptyLayout, {m_setLayout}, nullptr, 0,
                                  std::vector<VkFormat>{state.colorFormat, state.colorFormat}, VK_FORMAT_UNDEFINED,
                                  VK_SAMPLE_COUNT_1_BIT);

    VkSamplerCreateInfo samplerInfo = samplerCI(VK_FILTER_LINEAR, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, 1.0f);
    vkCreateSampler(device, &samplerInfo, nullptr, &m_sampler);

    // Ping-pong history images, presented in the layouts the first frame expects:
    // history[0] is read first (COLOR_ATTACHMENT), history[1] is written first.
    for (int i = 0; i < 2; ++i)
    {
        VkImageCreateInfo imageInfo =
            imageCI(state.colorFormat, state.extent, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
        VmaAllocationCreateInfo imageAllocInfo{};
        imageAllocInfo.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
        vmaCreateImage(ctx.allocator(), &imageInfo, &imageAllocInfo, &m_history[i], &m_historyAlloc[i], nullptr);
        VkImageViewCreateInfo viewInfo = imageViewCI(m_history[i], state.colorFormat, VK_IMAGE_ASPECT_COLOR_BIT);
        vkCreateImageView(device, &viewInfo, nullptr, &m_historyView[i]);
    }
    ctx.immediateSubmit(
        [&](VkCommandBuffer cmd)
        {
            VkImageMemoryBarrier2 barriers[2]{};
            for (VkImageMemoryBarrier2& b : barriers)
            {
                b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
                b.srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
                b.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
                b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            }
            barriers[0].image = m_history[0];
            barriers[0].newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            barriers[1].image = m_history[1];
            barriers[1].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            dep.imageMemoryBarrierCount = 2;
            dep.pImageMemoryBarriers = barriers;
            vkCmdPipelineBarrier2(cmd, &dep);
        });
    m_historyIndex = 0;
}

void TaaPass::destroy(Context& ctx)
{
    VkDevice device = ctx.device();
    for (int i = 0; i < 2; ++i)
    {
        if (m_historyView[i])
            vkDestroyImageView(device, m_historyView[i], nullptr);
        if (m_history[i])
        {
            vkDestroyImage(device, m_history[i], nullptr);
            vmaFreeMemory(ctx.allocator(), m_historyAlloc[i]);
        }
    }
    if (m_pool)
        vkDestroyDescriptorPool(device, m_pool, nullptr);
    if (m_setLayout)
        vkDestroyDescriptorSetLayout(device, m_setLayout, nullptr);
    if (m_sampler)
        vkDestroySampler(device, m_sampler, nullptr);
    m_pipeline.destroy(device);
}

void TaaPass::declare(ResourceBuilder& b, RenderState& state)
{
    b.readImage(state.sceneResolveHandle, ResourceUsage::ShaderRead);
    b.readImage(state.sceneVelocityHandle, ResourceUsage::ShaderRead);
    ImageDesc historyDesc{state.colorFormat, state.extent,
                          VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT};
    m_historyRead =
        b.addExternalImage("taaHistoryRead", m_history[m_historyIndex], m_historyView[m_historyIndex], historyDesc,
                           VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, ResourceUsage::ShaderRead);
    m_historyWrite =
        b.addExternalImage("taaHistoryWrite", m_history[1 - m_historyIndex], m_historyView[1 - m_historyIndex],
                           historyDesc, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, ResourceUsage::ColorWrite);
    m_outputHandle =
        b.addImage("taaOutput",
                   {state.colorFormat, state.extent, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                    VK_SAMPLE_COUNT_1_BIT},
                   ResourceUsage::ColorWrite);
    state.taaOutputHandle = m_outputHandle;
}

void TaaPass::record(RecordContext& ctx, RenderState& state)
{
    VkDescriptorImageInfo currentInfo{m_sampler, ctx.imageView(state.sceneResolveHandle),
                                      ctx.layout(state.sceneResolveHandle)};
    VkDescriptorImageInfo velocityInfo{m_sampler, ctx.imageView(state.sceneVelocityHandle),
                                       ctx.layout(state.sceneVelocityHandle)};
    VkDescriptorImageInfo historyInfo{m_sampler, ctx.imageView(m_historyRead), ctx.layout(m_historyRead)};
    VkDescriptorImageInfo imageInfos[3] = {currentInfo, velocityInfo, historyInfo};
    VkWriteDescriptorSet writes[3]{};
    for (int i = 0; i < 3; ++i)
    {
        writes[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        writes[i].dstSet = m_sets[state.frameIndex];
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        writes[i].pImageInfo = &imageInfos[i];
    }
    vkUpdateDescriptorSets(m_ctx->device(), 3, writes, 0, nullptr);

    VkClearValue clearColor;
    clearColor.color = {{0.0f, 0.0f, 0.0f, 1.0f}};
    VkRenderingAttachmentInfo colorAtt =
        renderingAttachment(ctx.imageView(m_outputHandle), ctx.layout(m_outputHandle), VK_ATTACHMENT_LOAD_OP_CLEAR,
                            VK_ATTACHMENT_STORE_OP_STORE, clearColor);
    VkRenderingAttachmentInfo historyAtt =
        renderingAttachment(ctx.imageView(m_historyWrite), ctx.layout(m_historyWrite), VK_ATTACHMENT_LOAD_OP_CLEAR,
                            VK_ATTACHMENT_STORE_OP_STORE, clearColor);
    VkRenderingAttachmentInfo attachments[2] = {colorAtt, historyAtt};
    VkRenderingInfo renderingInfo = renderingCI(ctx.extent(m_outputHandle), attachments, 2, nullptr);
    vkCmdBeginRendering(ctx.cmd(), &renderingInfo);
    setViewportAndScissor(ctx.cmd(), ctx.extent(m_outputHandle));
    vkCmdBindPipeline(ctx.cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS, m_pipeline.pipeline());
    vkCmdBindDescriptorSets(ctx.cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS, m_pipeline.layout(), 0, 1,
                            &m_sets[state.frameIndex], 0, nullptr);
    vkCmdDraw(ctx.cmd(), 3, 1, 0, 0);
    vkCmdEndRendering(ctx.cmd());
}

// ---------------------------------------------------------------------------
// PostPass
// ---------------------------------------------------------------------------

void PostPass::create(Context& ctx, RenderState& state)
{
    VkDevice device = ctx.device();
    m_ctx = &ctx;

    VkDescriptorSetLayoutBinding binding =
        descSetLayoutBinding(0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT);
    VkDescriptorSetLayoutCreateInfo layoutCI{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    layoutCI.bindingCount = 1;
    layoutCI.pBindings = &binding;
    vkCreateDescriptorSetLayout(device, &layoutCI, nullptr, &m_setLayout);
    VkDescriptorPoolSize poolSize{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, kMaxFramesInFlight};
    VkDescriptorPoolCreateInfo poolCI{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    poolCI.maxSets = kMaxFramesInFlight;
    poolCI.poolSizeCount = 1;
    poolCI.pPoolSizes = &poolSize;
    vkCreateDescriptorPool(device, &poolCI, nullptr, &m_pool);
    VkDescriptorSetAllocateInfo allocInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    allocInfo.descriptorPool = m_pool;
    allocInfo.descriptorSetCount = 1;
    allocInfo.pSetLayouts = &m_setLayout;
    for (uint32_t i = 0; i < kMaxFramesInFlight; ++i)
    {
        vkAllocateDescriptorSets(device, &allocInfo, &m_sets[i]);
    }

    auto vs = compileGlsl(loadShaderFile("post.vert.glsl"), VK_SHADER_STAGE_VERTEX_BIT, "post.vert.glsl");
    auto fs = compileGlsl(loadShaderFile("post.frag.glsl"), VK_SHADER_STAGE_FRAGMENT_BIT, "post.frag.glsl");
    if (vs.empty() || fs.empty())
    {
        spdlog::critical("Failed to compile post shaders");
        std::abort();
    }
    VertexLayout emptyLayout;
    VkPushConstantRange pushConstant{VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(glm::vec4)};
    m_pipeline = Pipeline::create(ctx, vs, fs, emptyLayout, {m_setLayout}, &pushConstant, 1,
                                  std::vector<VkFormat>{state.swapFormat}, VK_FORMAT_UNDEFINED, VK_SAMPLE_COUNT_1_BIT);

    VkSamplerCreateInfo samplerInfo = samplerCI(VK_FILTER_LINEAR, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, 1.0f);
    vkCreateSampler(device, &samplerInfo, nullptr, &m_sampler);
}

void PostPass::destroy(Context& ctx)
{
    VkDevice device = ctx.device();
    if (m_pool)
        vkDestroyDescriptorPool(device, m_pool, nullptr);
    if (m_setLayout)
        vkDestroyDescriptorSetLayout(device, m_setLayout, nullptr);
    if (m_sampler)
        vkDestroySampler(device, m_sampler, nullptr);
    m_pipeline.destroy(device);
}

void PostPass::declare(ResourceBuilder& b, RenderState& state)
{
    b.readImage(state.taaOutputHandle, ResourceUsage::ShaderRead);
    ImageDesc swapDesc{state.swapFormat, state.extent, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT};
    m_presentHandle = b.addExternalImage("swapchain", m_swapImage, m_swapView, swapDesc, VK_IMAGE_LAYOUT_UNDEFINED,
                                         ResourceUsage::ColorWrite);
    state.presentHandle = m_presentHandle;
}

void PostPass::record(RecordContext& ctx, RenderState& state)
{
    VkDescriptorImageInfo imageInfo{m_sampler, ctx.imageView(state.taaOutputHandle), ctx.layout(state.taaOutputHandle)};
    VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    write.dstSet = m_sets[state.frameIndex];
    write.dstBinding = 0;
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    write.pImageInfo = &imageInfo;
    vkUpdateDescriptorSets(m_ctx->device(), 1, &write, 0, nullptr);

    VkClearValue clearColor;
    clearColor.color = {{0.0f, 0.0f, 0.0f, 1.0f}};
    VkRenderingAttachmentInfo colorAtt =
        renderingAttachment(ctx.imageView(m_presentHandle), ctx.layout(m_presentHandle), VK_ATTACHMENT_LOAD_OP_CLEAR,
                            VK_ATTACHMENT_STORE_OP_STORE, clearColor);
    VkRenderingInfo renderingInfo = renderingCI(ctx.extent(m_presentHandle), &colorAtt, 1, nullptr);
    vkCmdBeginRendering(ctx.cmd(), &renderingInfo);
    setViewportAndScissor(ctx.cmd(), ctx.extent(m_presentHandle));
    vkCmdBindPipeline(ctx.cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS, m_pipeline.pipeline());
    vkCmdBindDescriptorSets(ctx.cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS, m_pipeline.layout(), 0, 1,
                            &m_sets[state.frameIndex], 0, nullptr);
    glm::vec4 params(state.exposure, 0.0f, 0.0f, 0.0f);
    vkCmdPushConstants(ctx.cmd(), m_pipeline.layout(), VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(params), &params);
    vkCmdDraw(ctx.cmd(), 3, 1, 0, 0);
    vkCmdEndRendering(ctx.cmd());
}

// ---------------------------------------------------------------------------
// UiPass
// ---------------------------------------------------------------------------

void UiPass::create(Context&, RenderState&) {}
void UiPass::destroy(Context&) {}
void UiPass::declare(ResourceBuilder& b, RenderState& state)
{
    b.writeImage(state.presentHandle, ResourceUsage::ColorWrite);
}
void UiPass::record(RecordContext& ctx, RenderState& state)
{
    VkClearValue clearColor;
    clearColor.color = {{0.0f, 0.0f, 0.0f, 1.0f}};
    VkRenderingAttachmentInfo colorAtt =
        renderingAttachment(ctx.imageView(state.presentHandle), ctx.layout(state.presentHandle),
                            VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE, clearColor);
    VkRenderingInfo renderingInfo = renderingCI(ctx.extent(state.presentHandle), &colorAtt, 1, nullptr);
    vkCmdBeginRendering(ctx.cmd(), &renderingInfo);
    ImGui_ImplVulkan_RenderDrawData(ImGui::GetDrawData(), ctx.cmd());
    vkCmdEndRendering(ctx.cmd());
}

} // namespace vkengine
